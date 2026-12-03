"""KIVI-quantized 4-variable inference-memory distortion L(N, M, b, L) on real multi-domain documents."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ctx-len", type=int, default=8192)
    p.add_argument("--eval-len", type=int, default=256)
    p.add_argument("--docs-per-domain", type=int, default=6)
    p.add_argument("--quant-mode", choices=("kivi", "per_token"), default="kivi")
    p.add_argument("--domains", nargs="+", default=list(DOMAINS))
    p.add_argument("--rope-yarn-factor", type=float, default=None)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    if rows_path.exists():
        raise FileExistsError(f"refusing to overwrite {rows_path}")

    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    is_local = Path(args.model).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=is_local)
    docs = load_real_documents(args.data_dir, tokenizer, args.ctx_len, args.eval_len, args.docs_per_domain, args.domains)
    if not docs:
        raise RuntimeError(f"no documents >= {args.ctx_len + args.eval_len} found in {args.data_dir}")

    cfg = AutoConfig.from_pretrained(args.model, local_files_only=is_local)
    if args.rope_yarn_factor is not None:
        cfg.rope_scaling = {"type": "yarn", "factor": float(args.rope_yarn_factor), "original_max_position_embeddings": 32768}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=is_local,
    ).eval().to("cuda")
    if forward_accepts(model, "cache_position"):
        p.error("requires Transformers v5")

    n_params = sum(par.numel() for par in model.parameters())
    cfg_mean = RetentionConfig(observation_window=32, key_chunk=1024, pool=5, dilate=1, scoring="mean", lex_cap_auto=False)
    cfg_last = RetentionConfig(observation_window=32, key_chunk=1024, pool=7, dilate=9, scoring="last", lex_cap_auto=False)

    slots_full = [s for s in (64, 128, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 16384) if s < args.ctx_len] + [args.ctx_len]
    slots_aux = [s for s in (128, 256, 512, 1024, 2048, 4096) if s < args.ctx_len]
    bits_full = (16, 8, 4, 3, 2)
    bits_aux = (16, 4)

    all_rows = []
    with torch.inference_mode():
        for d_i, doc in enumerate(docs):
            t0 = time.monotonic()
            ctx_t = torch.tensor([doc["ctx_ids"]], device="cuda", dtype=torch.long)
            ev_t = torch.tensor([doc["eval_ids"]], device="cuda", dtype=torch.long)
            targets = ev_t[0, 1:]
            n_tok = int(targets.numel())
            ev_bytes = doc["eval_bytes"]

            with fixed_rope_length(model, args.ctx_len + args.eval_len):
                full, _, tail = prefill_capture(model, ctx_t, 32, args.chunk)
                obs_mean = observation_scores(model, tail, full, args.ctx_len, cfg_mean)
                obs_last = observation_scores(model, tail, full, args.ctx_len, cfg_last)
                del tail

                full_logits = eval_logits(model, full, args.ctx_len, ev_t)
                full_logp = F.log_softmax(full_logits, dim=-1)
                full_p = full_logp.exp()
                full_nll = float(F.nll_loss(full_logp, targets, reduction="mean").item())
                full_bpb = full_nll * n_tok / (ev_bytes * math.log(2.0))
                full_bytes = state_bytes_bf16(full)
                del full_logits

                row = {
                    "doc_i": d_i, "domain": doc["domain"], "doc_idx": doc["doc_idx"],
                    "ctx_len": args.ctx_len, "eval_tokens": n_tok, "eval_bytes": ev_bytes,
                    "full_nll": full_nll, "full_bpb": full_bpb, "full_bytes": full_bytes, "arms": [],
                }
                specs = [("snapkv", m, b) for m in slots_full for b in bits_full]
                specs += [(sel, m, b) for sel in ("attn_last", "recent") for m in slots_aux for b in bits_aux]

                for sel, cap, bits in specs:
                    arch = clone_cache(full)
                    if cap < args.ctx_len:
                        idx = select_method_indices(sel, obs_mean, obs_last, args.ctx_len, cap, full.layers[0].keys.device)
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
                del full, obs_mean, obs_last, full_logp, full_p

            all_rows.append(row)
            with rows_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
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
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE v2 ({Path(args.model).name}, L={args.ctx_len})", flush=True)


if __name__ == "__main__":
    main()
