"""LongMemEval multi-session memory benchmark under KV budgets (Full, QCC, QCC-INT8, SnapKV)."""
from __future__ import annotations

import argparse
import json
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.nn.functional import avg_pool1d
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, lexical_anchors, observation_scores,
    prefill_capture, prune_cache, select_indices,
)


def norm_text(s: str) -> str:
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    pt, gt = norm_text(pred).split(), norm_text(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pt), common / len(gt)
    return 2.0 * p * r / (p + r)


def score_lme(pred: str, gold: str) -> float:
    p = pred.strip().splitlines()[0].strip() if pred.strip() else ""
    em_sub = 1.0 if norm_text(gold) in norm_text(p) and norm_text(gold) else 0.0
    return max(f1_score(p, gold), em_sub)


def state_bytes(cache) -> int:
    seen = {}
    for layer in cache.layers:
        for t in (layer.keys, layer.values):
            st = t.untyped_storage()
            seen[st.data_ptr()] = st.nbytes()
    return sum(seen.values()) + 8


def clone_cache(cache) -> DynamicCache:
    out = DynamicCache()
    for i, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), i)
    return out


def quantize_int8_inplace(cache) -> int:
    charged = 8
    for layer in cache.layers:
        for name in ("keys", "values"):
            t = getattr(layer, name)
            amax = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = (amax / 127.0).to(torch.float16)
            q = torch.clamp(torch.round(t / scale.to(t.dtype)), -127, 127).to(torch.int8)
            setattr(layer, name, q.to(t.dtype) * scale.to(t.dtype))
            charged += q.numel() + scale.numel() * 2
    return charged


@torch.inference_mode()
def greedy_decode(model, tokenizer, cache, prompt_len: int, first_logits: torch.Tensor, max_new: int, eos: set[int]):
    working = clone_cache(cache)
    peak = state_bytes(working)
    gen, logits, pos = [], first_logits, prompt_len
    for _ in range(max_new):
        tok = int(logits.argmax(dim=-1).item())
        gen.append(tok)
        if tok in eos or "\n" in tokenizer.decode(gen).lstrip():
            break
        out = model(
            input_ids=torch.tensor([[tok]], device="cuda"),
            position_ids=torch.tensor([[pos]], device="cuda"),
            past_key_values=working, use_cache=True,
        )
        logits = out.logits[:, -1]
        pos += 1
        peak = max(peak, state_bytes(working))
    del working
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), len(gen), peak


def format_example(ex: dict) -> str:
    parts = ["Read the following multi-session conversation history carefully and answer the final question concisely.\n"]
    for s_idx, sess in enumerate(ex.get("haystack_sessions", []), 1):
        parts.append(f"--- Session {s_idx} ---")
        for turn in sess:
            role = turn.get("role", "user").upper()
            parts.append(f"{role}: {turn.get('content', '')}")
    parts.append(f"\nQuestion: {ex['question']}\nAnswer concisely in one short line:\nAnswer:")
    return "\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--max-new", type=int, default=32)
    p.add_argument("--memory-fraction", type=float, default=0.92)
    p.add_argument("--lme-file", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    done_ids = set()
    all_rows = []
    if rows_path.exists():
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite {rows_path}; pass --resume")
        for l in rows_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done_ids.add(r["idx"])
                all_rows.append(r)

    lme_path = str(args.lme_file) if args.lme_file else hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
    data = json.loads(Path(lme_path).read_text())[:args.count]

    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    is_local = Path(args.model).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=is_local)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=is_local).eval().to("cuda")
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)

    cfg_base = RetentionConfig(observation_window=64, fuse_blend=False, key_chunk=1024,
                               pool=7, dilate=1, scoring="last", lex_cap=512, lex_cap_auto=True)

    with torch.inference_mode():
        for idx, ex in enumerate(data):
            if idx in done_ids:
                continue
            t0 = time.monotonic()
            prompt = format_example(ex)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) > args.max_length:
                h = args.max_length // 2
                ids = ids[:h] + ids[-(args.max_length - h):]
            if tokenizer.bos_token_id is not None and (not ids or ids[0] != tokenizer.bos_token_id):
                ids = [tokenizer.bos_token_id] + ids[:args.max_length - 1]
            length = len(ids)
            tensor = torch.tensor([ids], device="cuda")

            with fixed_rope_length(model, length):
                full, first_logits, tail = prefill_capture(model, tensor, cfg_base.observation_window, args.chunk)
                obs_last = observation_scores(model, tail, full, length, cfg_base)
                obs_mean = observation_scores(model, tail, full, length,
                                              RetentionConfig(observation_window=64, fuse_blend=False, key_chunk=1024,
                                                              pool=7, dilate=1, scoring="mean"))
                del tail
                anchors = lexical_anchors(tokenizer, tokenizer.decode(ids, skip_special_tokens=False), cfg_base)
                row = {"idx": idx, "qtype": ex.get("question_type"), "length": length, "answer": str(ex["answer"]), "arms": []}

                txt, ngen, peak = greedy_decode(model, tokenizer, full, length, first_logits, args.max_new, eos)
                row["arms"].append({"selector": "full", "slots": None, "quant": "bf16", "score": score_lme(txt, str(ex["answer"])), "pred": txt, "peak_bytes": peak})

                for cap in args.budgets:
                    if cap >= length:
                        continue
                    for sel, use_int8 in (("qcc", False), ("qcc_int8", True), ("snapkv_native", False)):
                        eff_cap = min(length, int((cap * 1.88) // 2) * 2) if use_int8 else cap
                        arch = clone_cache(full)
                        if sel.startswith("qcc"):
                            cfg = RetentionConfig(budget=eff_cap, observation_window=cfg_base.observation_window,
                                                  fuse_blend=False, pool=cfg_base.pool, dilate=cfg_base.dilate,
                                                  scoring="last", lex_cap=min(len(anchors), max(64, eff_cap // 2)), lex_cap_auto=False)
                            indices = select_indices(obs_last, arch, length, cfg, anchors=anchors)
                        else:
                            win = min(32, eff_cap // 2)
                            recent = torch.arange(length - win, length, device="cuda")
                            indices = []
                            for layer in obs_mean:
                                pooled = avg_pool1d(layer[:, :length - win][None], 5, stride=1, padding=2)[0]
                                top = pooled.topk(eff_cap - win, dim=-1).indices
                                indices.append(torch.cat((top, recent.expand(layer.shape[0], -1)), dim=-1).sort(dim=-1).values)
                        prune_cache(arch, indices)
                        if use_int8:
                            int8_b = quantize_int8_inplace(arch)
                            txt, ngen, _ = greedy_decode(model, tokenizer, arch, length, first_logits, args.max_new, eos)
                            peak_b = int8_b
                        else:
                            txt, ngen, peak_b = greedy_decode(model, tokenizer, arch, length, first_logits, args.max_new, eos)
                        del arch
                        row["arms"].append({"selector": sel, "slots": cap, "eff_slots": eff_cap,
                                            "quant": "int8" if use_int8 else "bf16",
                                            "score": score_lme(txt, str(ex["answer"])), "pred": txt, "peak_bytes": peak_b})
                del full, obs_last, obs_mean
            all_rows.append(row)
            with rows_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
            print(f"[lme] {idx+1}/{len(data)} L={length} dt={time.monotonic()-t0:.1f}s", flush=True)

    by_arm = defaultdict(list)
    for r in all_rows:
        fs = next(a["score"] for a in r["arms"] if a["selector"] == "full")
        for a in r["arms"]:
            by_arm[(a["selector"], a["slots"])].append((a["score"], fs, a["peak_bytes"]))
    summary_arms = []
    for (sel, cap), vals in sorted(by_arm.items(), key=lambda x: (x[0][0], x[0][1] or -1)):
        ms, mf = float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))
        summary_arms.append({"selector": sel, "slots": cap, "n": len(vals), "mean_score": ms,
                             "retention_vs_full": ms / max(1e-9, mf), "mean_mb": float(np.mean([v[2] for v in vals]) / 2**20)})
    (args.out / "summary.json").write_text(json.dumps({"schema": "qcc-longmemeval-v1", "model": args.model, "n": len(all_rows), "arms": summary_arms}, indent=2))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE longmemeval ({args.model})", flush=True)


if __name__ == "__main__":
    main()
