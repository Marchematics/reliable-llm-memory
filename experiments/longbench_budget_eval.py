"""Natural-task (LongBench) state-budget curves and 4-way budget allocator benchmark."""
from __future__ import annotations

import argparse
import json
import os
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.nn.functional import avg_pool1d
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, forward_accepts, lexical_anchors,
    observation_scores, prefill_capture, prune_cache, select_indices,
)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def retrieval_score(prediction: str, ground_truth: str) -> float:
    m_gold = re.search(r"Paragraph\s+(\d+)", ground_truth, re.I)
    m_pred = re.search(r"Paragraph\s+(\d+)", prediction, re.I)
    if m_gold and m_pred:
        return float(m_gold.group(1) == m_pred.group(1))
    # Fallback: standalone number at start
    m_num = re.search(r"\b(\d+)\b", prediction)
    if m_gold and m_num:
        return float(m_gold.group(1) == m_num.group(1))
    return 0.0


def score_example(task: str, prediction: str, answers: list[str]) -> float:
    pred = prediction.strip().splitlines()[0].strip() if prediction.strip() else ""
    if task == "passage_retrieval_en":
        return max((retrieval_score(pred, a) for a in answers), default=0.0)
    return max((qa_f1_score(pred, a) for a in answers), default=0.0)


def clone_cache(cache) -> DynamicCache:
    out = DynamicCache()
    for i, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), i)
    return out


def state_bytes(cache) -> int:
    sizes = {}
    for layer in cache.layers:
        for t in (layer.keys, layer.values):
            st = t.untyped_storage()
            sizes[st.data_ptr()] = st.nbytes()
    return sum(sizes.values()) + 8


@torch.inference_mode()
def greedy_decode(model, tokenizer, cache, prompt_len: int, first_logits: torch.Tensor,
                  max_new: int, eos: set[int]) -> tuple[str, int, int]:
    """Decode greedily starting from cached prompt state; returns (text, n_gen, peak_bytes)."""
    working = clone_cache(cache)
    peak = state_bytes(working)
    has_last = forward_accepts(model, "logits_to_keep")
    tok_id = int(first_logits[:, -1, :].argmax(dim=-1).item())
    generated = []
    cur_pos = prompt_len
    for step in range(max_new):
        generated.append(tok_id)
        if tok_id in eos or step + 1 == max_new:
            break
        w = working.get_seq_length()
        kw = {"logits_to_keep": 1} if has_last else {}
        out = model(
            torch.tensor([[tok_id]], device="cuda"),
            past_key_values=working,
            attention_mask=torch.ones((1, w + 1), device="cuda", dtype=torch.long),
            position_ids=torch.tensor([[cur_pos]], device="cuda", dtype=torch.long),
            use_cache=True,
            **kw,
        )
        cur_pos += 1
        peak = max(peak, state_bytes(working))
        tok_id = int(out.logits[:, -1, :].argmax(dim=-1).item())
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    del working
    return text, len(generated), peak


def compile_arm(full, obs_last, obs_mean, length: int, cap: int, selector: str,
                anchors: list[int], cfg_base: RetentionConfig):
    if selector == "full":
        return full
    archive = clone_cache(full)
    width = min(cap, length)
    device = full.layers[0].keys.device
    if selector == "qcc":
        cfg = RetentionConfig(
            budget=width, observation_window=cfg_base.observation_window,
            fuse_blend=False, pool=cfg_base.pool, dilate=cfg_base.dilate,
            scoring="last", lex_cap=min(len(anchors), max(64, width // 2)), lex_cap_auto=False,
        )
        indices = select_indices(obs_last, archive, length, cfg, anchors=anchors)
    elif selector == "snapkv_native":
        win = min(32, width // 2)
        recent = torch.arange(length - win, length, device=device)
        indices = []
        for layer in obs_mean:
            prefix = layer[:, :length - win]
            pooled = avg_pool1d(prefix[None], 5, stride=1, padding=2)[0]
            top = pooled.topk(width - win, dim=-1).indices
            indices.append(torch.cat((top, recent.expand(layer.shape[0], -1)), dim=-1).sort(dim=-1).values)
    elif selector == "recent":
        sinks = min(4, width // 2)
        ids = torch.cat((torch.arange(sinks, device=device),
                         torch.arange(length - (width - sinks), length, device=device)))
        indices = [ids.expand(layer.keys.shape[1], -1) for layer in full.layers]
    else:
        raise ValueError(selector)
    prune_cache(archive, indices)
    return archive


def prepare_prompt_ids(tokenizer, prompt_text: str, max_len: int) -> list[int]:
    ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(ids) > max_len:
        half = max_len // 2
        ids = ids[:half] + ids[-(max_len - half):]
    if tokenizer.bos_token_id is not None and (not ids or ids[0] != tokenizer.bos_token_id):
        ids = [tokenizer.bos_token_id] + ids[:max_len - 1]
    return ids


def summarize_and_allocate(rows: list[dict], budgets: list[int], target_retention: float = 0.90) -> dict:
    """Summarize per-arm quality & bytes and run split-half 4-way budget allocator benchmark."""
    by_arm = defaultdict(list)
    for r in rows:
        full_score = next(a["score"] for a in r["arms"] if a["selector"] == "full")
        for a in r["arms"]:
            by_arm[(a["selector"], a["slots"])].append((a["score"], full_score, a["peak_bytes"], r["length"]))

    summary_arms = []
    for (sel, cap), vals in sorted(by_arm.items(), key=lambda x: (x[0][0], -1 if x[0][1] is None else x[0][1])):
        scores = [v[0] for v in vals]
        fulls = [v[1] for v in vals]
        peaks = [v[2] for v in vals]
        mean_s = float(np.mean(scores))
        mean_f = float(np.mean(fulls))
        summary_arms.append({
            "selector": sel, "slots": cap, "n": len(vals),
            "mean_score": mean_s, "mean_full_score": mean_f,
            "retention_vs_full": (mean_s / mean_f) if mean_f > 0 else None,
            "peak_bytes": int(max(peaks)), "mean_bytes": float(np.mean(peaks)),
        })

    # 4-way allocator on split-half (first half calibration, second half test)
    mid = len(rows) // 2
    cal, tst = rows[:mid], rows[mid:]
    if not cal or not tst:
        return {"arms": summary_arms, "allocator": None}

    def retention_at(split_rows, sel, cap):
        s = [a["score"] for r in split_rows for a in r["arms"] if a["selector"] == sel and a["slots"] == cap]
        f = [a["score"] for r in split_rows for a in r["arms"] if a["selector"] == "full"]
        return float(np.mean(s) / max(1e-9, np.mean(f)))

    def bytes_at(split_rows, sel, cap):
        return float(np.mean([a["peak_bytes"] for r in split_rows for a in r["arms"] if a["selector"] == sel and a["slots"] == cap]))

    full_bytes_tst = bytes_at(tst, "full", None)
    sorted_b = sorted(b for b in budgets)
    qcc_pick = next((b for b in sorted_b if retention_at(cal, "qcc", b) >= target_retention), sorted_b[-1])
    oracle_pick = next((b for b in sorted_b if retention_at(tst, "qcc", b) >= target_retention), sorted_b[-1])
    fixed_pick = 1024 if 1024 in sorted_b else sorted_b[len(sorted_b) // 2]
    mean_len = float(np.mean([r["length"] for r in tst]))
    len_target = max(sorted_b[0], int(round(mean_len * 0.125)))
    len_pick = next((b for b in sorted_b if b >= len_target), sorted_b[-1])

    alloc = {"target_retention": target_retention, "cal_n": len(cal), "tst_n": len(tst), "policies": {}}
    for name, b in (("fixed_1024", fixed_pick), ("length_prop_12_5pct", len_pick),
                    ("qcc_predictor", qcc_pick), ("oracle", oracle_pick)):
        ret = retention_at(tst, "qcc", b)
        b_used = bytes_at(tst, "qcc", b)
        alloc["policies"][name] = {
            "chosen_slots": b,
            "test_retention": ret,
            "target_met": ret >= target_retention,
            "mean_bytes": b_used,
            "savings_vs_full": 1.0 - b_used / full_bytes_tst,
            "over_alloc_vs_oracle": b / oracle_pick,
        }
    return {"arms": summary_arms, "allocator": alloc}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True, choices=("hotpotqa", "2wikimqa", "qasper", "passage_retrieval_en"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    if rows_path.exists():
        raise FileExistsError(f"refusing to overwrite {rows_path}")

    prompts_map = json.loads((args.data_dir.parent / "dataset2prompt.json").read_text())
    maxlen_map = json.loads((args.data_dir.parent / "dataset2maxlen.json").read_text())
    template = prompts_map[args.task]
    max_new = min(48, int(maxlen_map[args.task]))

    raw_rows = [json.loads(l) for l in (args.data_dir / f"{args.task}.jsonl").read_text().splitlines() if l.strip()]
    samples = raw_rows[:args.count]

    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval().to("cuda")
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)

    cfg_base = RetentionConfig(observation_window=64, fuse_blend=False, key_chunk=1024,
                               pool=7, dilate=1, scoring="last", lex_cap=512, lex_cap_auto=True)

    (args.out / "run.jsonl").write_text(json.dumps({
        **vars(args), "data_dir": str(args.data_dir), "out": str(args.out),
        "model_name": Path(args.model).name, "max_new": max_new,
    }, sort_keys=True) + "\n")

    all_rows = []
    with torch.inference_mode():
        for idx, ex in enumerate(samples):
            prompt_text = template.format(context=ex["context"], input=ex["input"])
            ids = prepare_prompt_ids(tokenizer, prompt_text, args.max_length)
            length = len(ids)
            tensor = torch.tensor([ids], device="cuda")
            t0 = time.monotonic()
            with fixed_rope_length(model, length):
                full, first_logits, tail = prefill_capture(model, tensor, cfg_base.observation_window, args.chunk)
                obs_last = observation_scores(model, tail, full, length, cfg_base)
                obs_mean = observation_scores(model, tail, full, length,
                                              RetentionConfig(observation_window=64, fuse_blend=False,
                                                              key_chunk=1024, pool=7, dilate=1, scoring="mean"))
                del tail
                decoded_prompt = tokenizer.decode(ids, skip_special_tokens=False)
                anchors = lexical_anchors(tokenizer, decoded_prompt, cfg_base)

                row = {"idx": idx, "task": args.task, "length": length, "answers": ex["answers"], "arms": []}
                # Full-KV first
                text, ngen, peak = greedy_decode(model, tokenizer, full, length, first_logits, max_new, eos)
                row["arms"].append({
                    "selector": "full", "slots": None, "score": score_example(args.task, text, ex["answers"]),
                    "pred": text, "gen_tokens": ngen, "peak_bytes": peak,
                })
                for sel in ("qcc", "snapkv_native", "recent"):
                    for cap in args.budgets:
                        if cap >= length:
                            continue
                        arch = compile_arm(full, obs_last, obs_mean, length, cap, sel, anchors, cfg_base)
                        text, ngen, peak = greedy_decode(model, tokenizer, arch, length, first_logits, max_new, eos)
                        row["arms"].append({
                            "selector": sel, "slots": cap, "score": score_example(args.task, text, ex["answers"]),
                            "pred": text, "gen_tokens": ngen, "peak_bytes": peak,
                        })
                        del arch
                del full, obs_last, obs_mean
            row["elapsed_s"] = round(time.monotonic() - t0, 2)
            all_rows.append(row)
            with rows_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
            print(f"[{args.task}] {idx+1}/{len(samples)} len={length} dt={row['elapsed_s']}s", flush=True)

    summary = {
        "schema": "qcc-longbench-budget-v1",
        "model": Path(args.model).name,
        "task": args.task,
        "n": len(all_rows),
        **summarize_and_allocate(all_rows, args.budgets),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE {args.task} ({Path(args.model).name}): wrote {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
