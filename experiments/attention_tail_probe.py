"""Prefill-only attention-tail probe for Gate 1: gamma_tail, W_ent, W_pr, residual_mass, M_tau."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, forward_accepts, observation_scores, prefill_capture,
)
from run import document, session


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def extract_tail_stats(scores: list[torch.Tensor], length: int, obs_win: int) -> dict:
    end = max(5, length - obs_win)
    # observation_scores(scoring="last") returns raw pre-softmax logits; apply per-(layer, head) softmax first.
    probs = [torch.softmax(layer[:, 4:end].float(), dim=-1) for layer in scores]
    s = torch.stack([pr.mean(dim=0) for pr in probs], dim=0).mean(dim=0)
    n_body = int(s.numel())
    total = float(s.sum().item())
    if total <= 0.0:
        p = np.full(n_body, 1.0 / max(1, n_body), dtype=np.float64)
    else:
        p = (s / total).detach().cpu().numpy().astype(np.float64)
    p_sorted = np.sort(p)[::-1]

    r_min = min(32, max(2, n_body // 8))
    r_max = min(2048, max(r_min + 8, n_body // 2))
    r = np.arange(r_min, r_max + 1, dtype=np.float64)
    y = np.log(np.maximum(p_sorted[r_min - 1:r_max], 1e-12))
    x_log = np.log(r)
    coef_p = np.polyfit(x_log, y, 1)
    r2_power = _r2(y, np.polyval(coef_p, x_log))
    coef_e = np.polyfit(r, y, 1)
    r2_exp = _r2(y, np.polyval(coef_e, r))

    p_pos = p[p > 0.0]
    w_ent = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    w_pr = float(1.0 / max(1e-12, np.sum(p ** 2)))
    residual_mass = {
        str(m): (float(p_sorted[m:].sum()) if m < len(p_sorted) else 0.0)
        for m in (128, 256, 384, 512, 768, 1024, 1536, 2048)
    }
    csum = np.cumsum(p_sorted)
    m_tau = {
        str(tau): int(min(len(p_sorted), np.searchsorted(csum, 1.0 - tau) + 1))
        for tau in (0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
    }
    return {
        "n_body": n_body,
        "gamma_tail": float(-coef_p[0]),
        "r2_power": float(r2_power),
        "r2_exp": float(r2_exp),
        "W_ent": w_ent,
        "W_pr": w_pr,
        "residual_mass": residual_mass,
        "M_tau": m_tau,
    }


def prepare_prompt_ids(tokenizer, prompt_text: str, max_len: int) -> list[int]:
    ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(ids) > max_len:
        half = max_len // 2
        ids = ids[:half] + ids[-(max_len - half):]
    if tokenizer.bos_token_id is not None and (not ids or ids[0] != tokenizer.bos_token_id):
        ids = [tokenizer.bos_token_id] + ids[:max_len - 1]
    return ids


@torch.inference_mode()
def run_synthetic(model, tokenizer, args):
    cfg = RetentionConfig(observation_window=32, fuse_blend=False, key_chunk=1024,
                          pool=7, dilate=9, scoring="last", lex_cap_auto=False)
    cells = [(w, 8192) for w in args.records_list] + [(4, l) for l in args.lengths_list if l != 8192]
    rows_path = args.out / "rows.jsonl"
    by_cell = defaultdict(list)
    for w, length in cells:
        for seed in range(args.start, args.start + args.count):
            t0 = time.monotonic()
            initial, _ = session(seed, w, 16)
            ids, _ = document(tokenizer, initial, length, seed, "known", "tail", args.distractor)
            tensor = torch.tensor([ids], device="cuda")
            with fixed_rope_length(model, length):
                full, _, tail = prefill_capture(model, tensor, cfg.observation_window, args.chunk)
                scores = observation_scores(model, tail, full, length, cfg)
                del full, tail
            stats = extract_tail_stats(scores, length, cfg.observation_window)
            del scores
            rec = {"model": Path(args.model).name, "W": w, "length": length, "seed": seed,
                   "distractor": args.distractor, **stats}
            by_cell[(w, length)].append(rec)
            with rows_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            print(f"[syn W={w} L={length}] seed={seed} gamma={stats['gamma_tail']:.3f} r2p={stats['r2_power']:.3f} r2e={stats['r2_exp']:.3f} Went={stats['W_ent']:.1f} dt={time.monotonic()-t0:.1f}s", flush=True)

    summary_cells = []
    for (w, length), items in sorted(by_cell.items()):
        summary_cells.append({
            "W": w, "length": length, "n": len(items),
            "gamma_mean": float(np.mean([x["gamma_tail"] for x in items])),
            "gamma_std": float(np.std([x["gamma_tail"] for x in items])),
            "r2_power_mean": float(np.mean([x["r2_power"] for x in items])),
            "r2_exp_mean": float(np.mean([x["r2_exp"] for x in items])),
            "W_ent_mean": float(np.mean([x["W_ent"] for x in items])),
            "W_pr_mean": float(np.mean([x["W_pr"] for x in items])),
            "M_tau_mean": {tau: float(np.mean([x["M_tau"][tau] for x in items])) for items_0 in [items[0]] for tau in items_0["M_tau"]},
        })
    (args.out / "summary.json").write_text(json.dumps({
        "schema": "qcc-tail-probe-syn-v1", "model": Path(args.model).name,
        "distractor": args.distractor, "cells": summary_cells,
    }, indent=2, sort_keys=True))


@torch.inference_mode()
def run_longbench(model, tokenizer, args):
    cfg = RetentionConfig(observation_window=64, fuse_blend=False, key_chunk=1024,
                          pool=7, dilate=1, scoring="last", lex_cap=512, lex_cap_auto=True)
    prompts_map = json.loads((args.data_dir.parent / "dataset2prompt.json").read_text())
    for task in args.tasks:
        template = prompts_map[task]
        raw_rows = [json.loads(l) for l in (args.data_dir / f"{task}.jsonl").read_text().splitlines() if l.strip()]
        samples = raw_rows[:args.count]
        feat_path = args.out / f"{task}_features.jsonl"
        for idx, ex in enumerate(samples):
            t0 = time.monotonic()
            prompt_text = template.format(context=ex["context"], input=ex["input"])
            ids = prepare_prompt_ids(tokenizer, prompt_text, args.max_length)
            length = len(ids)
            tensor = torch.tensor([ids], device="cuda")
            with fixed_rope_length(model, length):
                full, _, tail = prefill_capture(model, tensor, cfg.observation_window, args.chunk)
                scores = observation_scores(model, tail, full, length, cfg)
                del full, tail
            stats = extract_tail_stats(scores, length, cfg.observation_window)
            del scores
            rec = {"idx": idx, "task": task, "length": length, "model": Path(args.model).name, **stats}
            with feat_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            if (idx + 1) % 16 == 0 or idx == 0:
                print(f"[lb {task}] {idx+1}/{len(samples)} L={length} gamma={stats['gamma_tail']:.3f} Went={stats['W_ent']:.1f} dt={time.monotonic()-t0:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["synthetic", "longbench"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--tasks", nargs="+", default=["hotpotqa", "2wikimqa", "qasper", "passage_retrieval_en"])
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--start", type=int, default=21000)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--records-list", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--lengths-list", type=int, nargs="+", default=[8192, 16384, 32768])
    p.add_argument("--distractor", choices=["neutral", "similar"], default="neutral")
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--memory-fraction", type=float, default=0.35)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval().to("cuda")
    if forward_accepts(model, "cache_position"):
        p.error("requires Transformers v5")

    if args.mode == "synthetic":
        run_synthetic(model, tokenizer, args)
    else:
        if args.data_dir is None:
            p.error("--data-dir required for longbench mode")
        run_longbench(model, tokenizer, args)
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE probe {args.mode} ({Path(args.model).name})", flush=True)


if __name__ == "__main__":
    main()
