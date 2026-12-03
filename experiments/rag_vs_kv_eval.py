"""Compare External Re-read / RAG (BM25 over text blocks + GPU re-prefill) vs QCC KV Selection."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, forward_accepts, observation_scores, prefill_capture,
)
from run import (
    QUERIES, compile_state, discovered_positions, document,
    encode, interleave, session, state_bytes, trajectory, transient,
)

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
CODE_RE = re.compile(r"(?:code\s*[:=]\s*)?(\d{3})\.?", re.I)


class BM25Blocks:
    """Lightweight Okapi BM25 retriever over fixed-size token blocks of the source document."""

    def __init__(self, tokenizer, doc_ids: list[int], block_tokens: int = 128, k1: float = 1.5, b: float = 0.75):
        self.blocks_ids = [doc_ids[i:i + block_tokens] for i in range(0, len(doc_ids), block_tokens)]
        self.blocks_text = [tokenizer.decode(blk, skip_special_tokens=True) for blk in self.blocks_ids]
        self.tfs = [Counter(WORD_RE.findall(txt.lower())) for txt in self.blocks_text]
        self.lens = [sum(tf.values()) or 1 for tf in self.tfs]
        self.avgdl = sum(self.lens) / max(1, len(self.lens))
        self.k1 = k1
        self.b = b
        df = Counter()
        for tf in self.tfs:
            for tok in tf:
                df[tok] += 1
        n_docs = len(self.tfs)
        self.idf = {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def retrieve(self, query_text: str, top_k: int) -> list[int]:
        q_terms = WORD_RE.findall(query_text.lower())
        scores = []
        for idx, tf in enumerate(self.tfs):
            dl = self.lens[idx]
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                s += idf * (f * (self.k1 + 1.0)) / denom
            scores.append((s, -idx, idx))
        scores.sort(reverse=True)
        chosen = sorted(item[2] for item in scores[:min(top_k, len(self.blocks_ids))])
        out: list[int] = []
        for idx in chosen:
            out.extend(self.blocks_ids[idx])
        return out


@torch.inference_mode()
def rag_answer(model, tokenizer, context_ids: list[int], question_ids: list[int], eos: set[int], max_new: int):
    """Stateless external re-read: prefill retrieved blocks + question from scratch, decode answer."""
    inp_ids = context_ids + question_ids
    inp = torch.tensor([inp_ids], device="cuda", dtype=torch.long)
    cache = DynamicCache()
    pos = torch.arange(len(inp_ids), device="cuda", dtype=torch.long)[None]
    out = model(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
    logits = out.logits[:, -1]
    peak_bytes = state_bytes(cache)
    generated = []
    next_pos = len(inp_ids)
    for step in range(max_new):
        token = int(logits.argmax(dim=-1).item())
        generated.append(token)
        done = token in eos or "\n" in tokenizer.decode(generated).lstrip()
        tok_t = torch.tensor([[token]], device="cuda", dtype=torch.long)
        pos_t = torch.tensor([[next_pos]], device="cuda", dtype=torch.long)
        next_pos += 1
        out = model(input_ids=tok_t, position_ids=pos_t, past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1]
        peak_bytes = max(peak_bytes, state_bytes(cache))
        if done or step + 1 == max_new:
            break
    lines = tokenizer.decode(generated, skip_special_tokens=True).strip().splitlines()
    ans = lines[0].strip() if lines else ""
    return ans, len(generated), peak_bytes, len(inp_ids)


@torch.inference_mode()
def evaluate_session(model, tokenizer, args, seed: int):
    initial, events = session(seed, args.records, args.horizon)
    ids, spans = document(tokenizer, initial, args.length, seed, "known", "tail", args.distractor)
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)

    raw_text_bytes = len(tokenizer.decode(ids, skip_special_tokens=True).encode("utf-8"))
    token_store_bytes = len(ids) * 4
    header_ids = ids[:32]
    retriever = BM25Blocks(tokenizer, ids[32:], block_tokens=args.block_tokens)

    row = {
        "session": seed,
        "records": args.records,
        "length": args.length,
        "distractor": args.distractor,
        "raw_text_bytes": raw_text_bytes,
        "token_store_bytes": token_store_bytes,
        "arms": [],
    }

    # 1. External Re-read / BM25 RAG across top-k retrieved chunks
    for k in args.top_k:
        outcomes = []
        relaxed_outcomes = []
        peak_gpu_bytes = 0
        total_prefill_tokens = 0
        total_gen_tokens = 0
        for ev in events:
            q_core = QUERIES[ev.variant].format(key=ev.key)
            q_full = f"\nQ: {q_core} Code only.\nA:"
            ctx_ids = header_ids + retriever.retrieve(ev.key, top_k=k)
            q_ids = encode(tokenizer, q_full)
            ans, gen_n, p_bytes, pre_n = rag_answer(model, tokenizer, ctx_ids, q_ids, eos, args.max_new)
            match = CODE_RE.fullmatch(ans)
            ok = match is not None and match[1] == initial[ev.key]
            m_rel = re.search(r"\b(\d{3})\b", ans)
            ok_rel = m_rel is not None and m_rel[1] == initial[ev.key]
            outcomes.append("1" if ok else "0")
            relaxed_outcomes.append("1" if ok_rel else "0")
            peak_gpu_bytes = max(peak_gpu_bytes, p_bytes)
            total_prefill_tokens += pre_n
            total_gen_tokens += gen_n
        row["arms"].append({
            "label": f"rag_bm25_k{k}",
            "paradigm": "external_rag",
            "protocol": "stateless_reread",
            "capacity": k * args.block_tokens,
            "outcomes": "".join(outcomes),
            "relaxed_outcomes": "".join(relaxed_outcomes),
            "peak_gpu_kv_bytes": peak_gpu_bytes,
            "external_text_bytes": raw_text_bytes,
            "total_system_bytes": peak_gpu_bytes + raw_text_bytes,
            "total_prefill_tokens": total_prefill_tokens,
            "model_generated_tokens": total_gen_tokens,
        })

    # 2. On-GPU QCC KV Selection (same sessions, reset and continuous)
    cfg = RetentionConfig(observation_window=32, fuse_blend=False, key_chunk=1024,
                          pool=7, dilate=9, scoring="last", lex_cap_auto=False)
    tensor = torch.tensor([ids], device="cuda")
    with fixed_rope_length(model, args.length):
        full, _, tail = prefill_capture(model, tensor, cfg.observation_window, args.chunk)
        scores = observation_scores(model, tail, full, args.length, cfg)
        del tail
        cues = discovered_positions(tokenizer, ids, initial)
        ref = interleave([spans[k] for k in sorted(spans)])

        for cap in args.qcc_budgets:
            archive = compile_state(full, scores, cap, "qcc", cues, ref, cfg)
            for mode in ("reset", "continuous"):
                res = trajectory(model, tokenizer, archive, args.length, cap, mode,
                                 events, initial, eos, args.max_new, False)
                row["arms"].append({
                    "label": f"qcc@{cap}",
                    "paradigm": "kv_selection",
                    "protocol": mode,
                    "capacity": cap,
                    "outcomes": res["outcomes"],
                    "peak_gpu_kv_bytes": res["peak_postcompile_bytes"],
                    "external_text_bytes": 0,
                    "total_system_bytes": res["peak_postcompile_bytes"],
                    "total_prefill_tokens": args.length + res["appended_input_tokens"],
                    "model_generated_tokens": res["model_generated_tokens"],
                })
            del archive
        del full, scores
    return row


def summarize(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for r in rows:
        for arm in r["arms"]:
            grouped[(arm["label"], arm["paradigm"], arm["protocol"], arm["capacity"])].append(arm)
    summary = {}
    for (label, paradigm, proto, cap), items in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][2], x[0][3])):
        key = f"{label}__{proto}"
        outs = [x["outcomes"] for x in items]
        h = len(outs[0])
        mean_acc = float(np.mean([sum(c == "1" for c in o) / h for o in outs]))
        s_all = float(np.mean([all(c == "1" for c in o) for o in outs]))
        summary[key] = {
            "label": label,
            "paradigm": paradigm,
            "protocol": proto,
            "capacity": cap,
            "n": len(items),
            "horizon": h,
            "mean_step_acc": mean_acc,
            "S1": float(np.mean([o[0] == "1" for o in outs])),
            "S_end": s_all,
            "mean_gpu_kv_mb": float(np.mean([x["peak_gpu_kv_bytes"] / (1024 ** 2) for x in items])),
            "mean_ext_kb": float(np.mean([x["external_text_bytes"] / 1024.0 for x in items])),
            "mean_total_sys_mb": float(np.mean([x["total_system_bytes"] / (1024 ** 2) for x in items])),
            "mean_total_prefill_tok": float(np.mean([x["total_prefill_tokens"] for x in items])),
        }
    return {"arms": summary}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=21000)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--records", type=int, default=4)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--distractor", choices=["neutral", "similar"], default="neutral")
    p.add_argument("--block-tokens", type=int, default=128)
    p.add_argument("--top-k", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--qcc-budgets", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--max-new", type=int, default=6)
    p.add_argument("--memory-fraction", type=float, default=0.35)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    if rows_path.exists():
        raise FileExistsError(f"refusing to overwrite {rows_path}")

    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval().to("cuda")
    if forward_accepts(model, "cache_position"):
        p.error("requires Transformers v5")

    all_rows = []
    for seed in range(args.start, args.start + args.count):
        t0 = time.monotonic()
        r = evaluate_session(model, tokenizer, args, seed)
        all_rows.append(r)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
            fh.flush()
        print(f"[rag W={args.records} {args.distractor}] session={seed} dt={time.monotonic()-t0:.1f}s", flush=True)

    summary = {
        "schema": "qcc-rag-vs-kv-v1",
        "model": Path(args.model).name,
        "records": args.records,
        "length": args.length,
        "horizon": args.horizon,
        "distractor": args.distractor,
        "n": len(all_rows),
        **summarize(all_rows),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE rag_vs_kv ({Path(args.model).name}, W={args.records}, {args.distractor})", flush=True)


if __name__ == "__main__":
    main()
