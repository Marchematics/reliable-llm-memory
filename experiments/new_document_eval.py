"""KIVI-quantized 4-variable inference-memory distortion L(N, M, b, L) on real multi-domain documents."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import hashlib
from datetime import datetime, timezone
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


from common_documents import load_selected, write_json_atomic
from native_control import fp32_full_check
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import avg_pool1d
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, forward_accepts, observation_scores, prefill_capture, prune_cache,
)

DOMAINS = ("narrativeqa", "gov_report", "qasper", "hotpotqa")


def load_real_documents(data_dir: Path, tokenizer, ctx_len: int, eval_len: int, docs_per_domain: int, domains=DOMAINS) -> list[dict]:
    need = ctx_len + eval_len
    docs = []
    for dom in domains:
        path = data_dir / f"{dom}.jsonl"
        if not path.exists():
            continue
        taken = 0
        with path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                ex = json.loads(line)
                text = ex.get("context", "")
                if len(text) < need * 2:
                    continue
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) < need:
                    continue
                if tokenizer.bos_token_id is not None and ids[0] != tokenizer.bos_token_id:
                    ids = [tokenizer.bos_token_id] + ids
                ctx_ids = ids[:ctx_len]
                eval_ids = ids[ctx_len:ctx_len + eval_len]
                eval_bytes = max(1, len(tokenizer.decode(eval_ids[1:], skip_special_tokens=True).encode("utf-8")))
                docs.append({"domain": dom, "doc_idx": idx, "ctx_ids": ctx_ids, "eval_ids": eval_ids, "eval_bytes": eval_bytes})
                taken += 1
                if taken >= docs_per_domain:
                    break
    return docs


def clone_cache(cache) -> DynamicCache:
    out = DynamicCache()
    for i, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), i)
    return out


def state_bytes_bf16(cache) -> int:
    seen = {}
    for layer in cache.layers:
        for t in (layer.keys, layer.values):
            st = t.untyped_storage()
            seen[st.data_ptr()] = st.nbytes()
    return sum(seen.values()) + 8


def quantize_cache_kivi(cache, bits: int, group_size: int = 64, mode: str = "kivi") -> int:
    """KIVI quantization: per-channel (grouped over seq) Keys + per-token Values; returns exact charged bytes."""
    if bits == 16:
        return state_bytes_bf16(cache)
    qmax = (1 << bits) - 1
    charged = 8
    for layer in cache.layers:
        # Keys: [1, H, S, D]
        k = layer.keys
        _, h, s, d = k.shape
        if mode == "kivi":
            pad = (-s) % group_size
            k_pad = torch.cat((k, k[:, :, -1:, :].expand(1, h, pad, d)), dim=2) if pad else k
            ng = k_pad.shape[2] // group_size
            k_g = k_pad.view(1, h, ng, group_size, d)
            kmin = k_g.amin(dim=-2, keepdim=True)
            kmax = k_g.amax(dim=-2, keepdim=True)
            ks = ((kmax - kmin) / qmax).clamp(min=1e-4).to(torch.float16)
            kz = kmin.to(torch.float16)
            kq = torch.clamp(torch.round((k_g - kz.to(k.dtype)) / ks.to(k.dtype).clamp(min=1e-6)), 0, qmax)
            layer.keys = (kq * ks.to(k.dtype) + kz.to(k.dtype)).view(1, h, ng * group_size, d)[:, :, :s, :].contiguous()
            charged += math.ceil(k.numel() * bits / 8) + ng * h * d * 4
        else:
            kmin, kmax = k.amin(dim=-1, keepdim=True), k.amax(dim=-1, keepdim=True)
            ks = ((kmax - kmin) / qmax).clamp(min=1e-4).to(torch.float16)
            kz = kmin.to(torch.float16)
            kq = torch.clamp(torch.round((k - kz.to(k.dtype)) / ks.to(k.dtype).clamp(min=1e-6)), 0, qmax)
            layer.keys = kq * ks.to(k.dtype) + kz.to(k.dtype)
            charged += math.ceil(k.numel() * bits / 8) + s * h * 4

        # Values: always per-token along head_dim
        v = layer.values
        vmin, vmax = v.amin(dim=-1, keepdim=True), v.amax(dim=-1, keepdim=True)
        vs = ((vmax - vmin) / qmax).clamp(min=1e-4).to(torch.float16)
        vz = vmin.to(torch.float16)
        vq = torch.clamp(torch.round((v - vz.to(v.dtype)) / vs.to(v.dtype).clamp(min=1e-6)), 0, qmax)
        layer.values = vq * vs.to(v.dtype) + vz.to(v.dtype)
        charged += math.ceil(v.numel() * bits / 8) + s * h * 4
    return charged


def select_method_indices(selector: str, obs_mean, obs_last, length: int, cap: int, device) -> list[torch.Tensor]:
    if cap >= length:
        all_idx = torch.arange(length, device=device)
        return [all_idx.expand(layer.shape[0], -1) for layer in obs_mean]
    sinks = min(4, cap // 4)
    recent_w = min(32, max(4, (cap - sinks) // 4))
    keep_top = cap - sinks - recent_w
    sink_idx = torch.arange(sinks, device=device)
    rec_idx = torch.arange(length - recent_w, length, device=device)
    if selector == "recent":
        comb = torch.cat((sink_idx, torch.arange(length - (cap - sinks), length, device=device)))
        return [comb.expand(layer.shape[0], -1) for layer in obs_mean]
    src = obs_mean if selector == "snapkv" else obs_last
    indices = []
    for layer in src:
        mid = layer[:, sinks:length - recent_w]
        pooled = avg_pool1d(mid[None], 5 if selector == "snapkv" else 7, stride=1, padding=2 if selector == "snapkv" else 3)[0]
        top = pooled.topk(keep_top, dim=-1).indices + sinks
        comb = torch.cat((sink_idx.expand(layer.shape[0], -1), top, rec_idx.expand(layer.shape[0], -1)), dim=-1)
        indices.append(comb.sort(dim=-1).values)
    return indices


@torch.inference_mode()
def eval_logits(model, cache, ctx_len: int, eval_tensor: torch.Tensor) -> torch.Tensor:
    arch = clone_cache(cache)
    arch_len = arch.get_seq_length()
    ev_len = eval_tensor.shape[1]
    pos = torch.arange(ctx_len, ctx_len + ev_len, device="cuda", dtype=torch.long)[None]
    mask = torch.ones((1, arch_len + ev_len), device="cuda", dtype=torch.long)
    out = model(input_ids=eval_tensor, position_ids=pos, attention_mask=mask, past_key_values=arch, use_cache=True)
    logits = out.logits[0, :-1].float()
    del arch
    return logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--role", choices=("q05b", "q3b", "llama1b"), required=True)
    p.add_argument("--documents", type=Path, required=True)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ctx-len", type=int, default=8192)
    p.add_argument("--eval-len", type=int, default=256)
    p.add_argument("--quant-mode", choices=("kivi", "per_token"), default="kivi")
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    p.add_argument("--native-nll-tolerance", type=float, default=1e-3)
    p.add_argument("--native-top1-min", type=float, default=.99)
    args = p.parse_args()
    if args.native_nll_tolerance != 1e-3 or args.native_top1_min != .99:
        p.error("Keep the native Full consistency thresholds fixed for this handoff.")
    if args.ctx_len != 8192 or args.eval_len != 256 or args.quant_mode != "kivi":
        p.error("This handoff fixes 8K prompts, 256 continuation tokens and grouped KIVI quantization.")
    if not Path(args.model).is_dir():
        p.error("Use an existing local BF16 model snapshot on the server.")
    if not args.documents.is_file():
        p.error("Prepare the shared document manifest before GPU evaluation.")
    if args.predictions is None or not args.predictions.is_file():
        p.error("Freeze the comparison curves before any new GPU evaluation.")
    predictions = json.loads(args.predictions.read_text())
    if predictions["documents_sha256"][args.role] != hashlib.sha256(args.documents.read_bytes()).hexdigest():
        p.error("The frozen comparisons refer to a different source manifest.")
    if predictions.get("target_outcomes_used"):
        p.error("The predictions must be frozen without these new target outcomes.")
    predictions_digest = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    control_protocol = Path(__file__).resolve().parents[1] / "data/new_documents/study.json"
    control_spec = json.loads(control_protocol.read_text())
    if control_spec["native_control_precision"] != "float32" or control_spec["main_weight_precision"] != "bfloat16":
        p.error("Keep the FP32 arithmetic control and BF16 measurement weights fixed.")
    if args.role not in predictions["roles"]:
        p.error("Missing frozen curves for this model role.")
    if not torch.cuda.is_available():
        p.error("CUDA is required.")
    if torch.cuda.get_device_capability(0)[0] < 8:
        p.error("Use an Ampere-or-newer GPU with native BF16 support.")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    minimum_free_gib = {"q05b": 12, "q3b": 16, "llama1b": 12}[args.role]
    if free_bytes < minimum_free_gib * 2**30:
        p.error(f"Need at least {minimum_free_gib} GiB free on the selected card; existing processes are left untouched.")


    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    if rows_path.exists():
        raise FileExistsError(f"refusing to overwrite {rows_path}")

    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    is_local = Path(args.model).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=is_local)
    docs = load_selected(args.data_dir, tokenizer, args.documents, args.ctx_len, args.eval_len)
    if not docs:
        raise RuntimeError(f"no documents >= {args.ctx_len + args.eval_len} found in {args.data_dir}")

    cfg = AutoConfig.from_pretrained(args.model, local_files_only=is_local)
    if getattr(cfg, "quantization_config", None):
        p.error("The paired comparison requires unquantized BF16 model weights.")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=is_local,
    ).eval().to("cuda")
    if forward_accepts(model, "cache_position"):
        p.error("requires Transformers v5")

    n_params = sum(par.numel() for par in model.parameters())
    if n_params != {"q05b":494032768, "q3b":3085938688, "llama1b":1235814400}[args.role]:
        raise ValueError("Parameter count differs from the specified small-model checkpoint.")
    import transformers
    write_json_atomic(args.out / "run_metadata.json", {
        "started_utc":datetime.now(timezone.utc).isoformat(),
        "frozen_predictions_sha256":predictions_digest,
        "role": args.role, "model_snapshot_name": Path(args.model).name,
        "expected_model_id": {"q05b":"Qwen/Qwen2.5-0.5B-Instruct", "q3b":"Qwen/Qwen2.5-3B-Instruct", "llama1b":"meta-llama/Llama-3.2-1B-Instruct"}[args.role],
        "n_params": n_params, "weight_dtype": "bfloat16", "context_tokens":8192,
        "target_tokens":255, "padding":False, "batch_size":1,
        "device": torch.cuda.get_device_name(0), "total_memory_bytes":total_bytes,
        "free_memory_before_load_bytes":free_bytes,
        "torch":torch.__version__, "transformers":transformers.__version__, "cuda":torch.version.cuda,
        "documents_sha256":hashlib.sha256(args.documents.read_bytes()).hexdigest(),
        "driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "measurement_protocol_sha256":hashlib.sha256(control_protocol.read_bytes()).hexdigest(),
        "native_control_precision":"float32", "native_bf16_comparison_recorded":True,
        "native_gate":{"nll_absolute_difference_max":args.native_nll_tolerance,"top1_agreement_min":args.native_top1_min},
    })
    cfg_mean = RetentionConfig(observation_window=32, key_chunk=1024, pool=5, dilate=1, scoring="mean", lex_cap_auto=False)

    slots_full = [s for s in (64, 128, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 16384) if s < args.ctx_len] + [args.ctx_len]
    bits_full = (16, 8, 4, 3, 2)

    all_rows = []
    with torch.inference_mode():
        for d_i, doc in enumerate(docs):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            ctx_t = torch.tensor([doc["ctx_ids"]], device="cuda", dtype=torch.long)
            ev_t = torch.tensor([doc["eval_ids"]], device="cuda", dtype=torch.long)
            targets = ev_t[0, 1:]
            n_tok = int(targets.numel())
            ev_bytes = doc["eval_bytes"]

            with fixed_rope_length(model, args.ctx_len + args.eval_len):
                full, _, tail = prefill_capture(model, ctx_t, 32, args.chunk)
                obs_mean = observation_scores(model, tail, full, args.ctx_len, cfg_mean)
                del tail

                full_logits = eval_logits(model, full, args.ctx_len, ev_t)
                full_logp = F.log_softmax(full_logits, dim=-1)
                full_p = full_logp.exp()
                full_nll = float(F.nll_loss(full_logp, targets, reduction="mean").item())
                full_bpb = full_nll * n_tok / (ev_bytes * math.log(2.0))
                full_bytes = state_bytes_bf16(full)
                if not forward_accepts(model, "logits_to_keep"):
                    raise RuntimeError("Native full-path verification requires logits_to_keep support.")
                native_input = torch.cat((ctx_t, ev_t), dim=1)
                native_out = model(input_ids=native_input, attention_mask=torch.ones_like(native_input),
                                   use_cache=False, logits_to_keep=args.eval_len)
                native_logits = native_out.logits[0, :-1].float()
                if native_logits.shape != full_logits.shape:
                    raise RuntimeError("Native and chunked target slices differ.")
                native_nll = float(F.cross_entropy(native_logits, targets).item())
                top1_agreement = float((native_logits.argmax(-1) == full_logits.argmax(-1)).float().mean().item())
                control = {"domain":doc["domain"], "doc_idx":doc["doc_idx"],
                           "native_nll":native_nll, "chunked_nll":full_nll,
                           "nll_absolute_difference":abs(native_nll-full_nll), "top1_agreement":top1_agreement,
                           "mean_absolute_logit_difference":float((native_logits-full_logits).abs().mean().item()),
                           "max_absolute_logit_difference":float((native_logits-full_logits).abs().max().item())}
                control["bf16_pass"] = control["nll_absolute_difference"] <= args.native_nll_tolerance and top1_agreement >= args.native_top1_min
                control["fp32"] = fp32_full_check(model, ctx_t, ev_t, args.chunk, eval_logits)
                control["pass"] = control["fp32"]["nll_absolute_difference"] <= args.native_nll_tolerance and control["fp32"]["top1_agreement"] >= args.native_top1_min
                with (args.out / "native_full_checks.jsonl").open("a") as stream:
                    stream.write(json.dumps(control,sort_keys=True)+"\n");stream.flush();os.fsync(stream.fileno())
                del native_input, native_out, native_logits
                if not control["pass"]:
                    raise RuntimeError("Native full-path consistency gate failed; measurements stopped.")
                del full_logits

                row = {
                    "doc_i": d_i, "domain": doc["domain"], "doc_idx": doc["doc_idx"],
                    "ctx_len": args.ctx_len, "eval_tokens": n_tok, "eval_bytes": ev_bytes,
                    "full_nll": full_nll, "full_bpb": full_bpb, "full_bytes": full_bytes, "arms": [],
                }
                specs = [("snapkv", m, b) for m in slots_full for b in bits_full]

                for sel, cap, bits in specs:
                    arch = clone_cache(full)
                    if cap < args.ctx_len:
                        idx = select_method_indices(sel, obs_mean, obs_mean, args.ctx_len, cap, full.layers[0].keys.device)
                        prune_cache(arch, idx)
                    kv_b = quantize_cache_kivi(arch, bits, group_size=64, mode=args.quant_mode)
                    logits = eval_logits(model, arch, args.ctx_len, ev_t)
                    logp = F.log_softmax(logits, dim=-1)
                    nll = float(F.nll_loss(logp, targets, reduction="mean").item())
                    kl_nats = float((full_p * (full_logp - logp)).sum(dim=-1).mean().clamp(min=0.0).item())
                    bpb = nll * n_tok / (ev_bytes * math.log(2.0))
                    kl_bpb = kl_nats * n_tok / (ev_bytes * math.log(2.0))
                    row["arms"].append({
                        "selector": sel, "slots": cap, "bits": bits, "kv_bytes": kv_b,
                        "nll": nll, "bpb": bpb, "delta_nll": nll - full_nll, "delta_bpb": bpb - full_bpb,
                        "kl_nats": kl_nats, "kl_bpb": kl_bpb,
                    })
                    del arch, logits, logp
                del full, obs_mean, full_logp, full_p

            torch.cuda.synchronize()
            row["wall_seconds"] = time.monotonic()-t0
            row["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            row["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            all_rows.append(row)
            with rows_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n"); fh.flush(); os.fsync(fh.fileno())
            print(f"[v2 {Path(args.model).name} L={args.ctx_len}] doc={d_i+1}/{len(docs)} full_nll={full_nll:.3f} dt={time.monotonic()-t0:.1f}s", flush=True)

    by = defaultdict(list)
    for r in all_rows:
        for a in r["arms"]:
            by[(a["selector"], a["slots"], a["bits"])].append(a)
    summary_arms = [
        {"selector": sel, "slots": cap, "bits": bits, "n": len(items),
         "mean_kv_bytes": float(np.mean([x["kv_bytes"] for x in items])),
         "mean_nll": float(np.mean([x["nll"] for x in items])),
         "mean_bpb": float(np.mean([x["bpb"] for x in items])),
         "mean_delta_nll": float(np.mean([x["delta_nll"] for x in items])),
         "mean_delta_bpb": float(np.mean([x["delta_bpb"] for x in items])),
         "mean_kl_nats": float(np.mean([x["kl_nats"] for x in items])),
         "mean_kl_bpb": float(np.mean([x["kl_bpb"] for x in items]))}
        for (sel, cap, bits), items in sorted(by.items())
    ]
    summary = {
        "schema": "qcc-chinchilla-v2",
        "model": Path(args.model).name,
        "quant_mode": args.quant_mode,
        "n_params": int(n_params),
        "ctx_len": args.ctx_len,
        "eval_len": args.eval_len,
        "n_docs": len(all_rows),
        "mean_full_nll": float(np.mean([r["full_nll"] for r in all_rows])),
        "mean_full_bpb": float(np.mean([r["full_bpb"] for r in all_rows])),
        "mean_full_bytes": float(np.mean([r["full_bytes"] for r in all_rows])),
        "arms": summary_arms,
    }
    summary["native_full_checks_passed"] = len(all_rows)
    summary["document_manifest"] = args.documents.name
    write_json_atomic(args.out / "summary.json", summary)
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE v2 ({Path(args.model).name}, L={args.ctx_len})", flush=True)


if __name__ == "__main__":
    main()
