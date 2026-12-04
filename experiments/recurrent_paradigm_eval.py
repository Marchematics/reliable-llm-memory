"""Evaluate recurrent / hybrid-recurrent architectures (e.g. Falcon-Mamba, Zamba2) on the exact QCC horizon task."""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import QUERIES, document, encode, session

STRICT_RE = re.compile(r"(?:code\s*[:=]\s*)?(\d{3})\.?", re.I)


def generic_state_bytes(obj) -> int:
    """Measure exact unique GPU tensor storage bytes for MambaCache, HybridCache, or DynamicCache."""
    seen: dict[int, int] = {}

    def walk(x):
        if x is None:
            return
        if torch.is_tensor(x):
            st = x.untyped_storage()
            seen[st.data_ptr()] = st.nbytes()
            return
        if isinstance(x, (list, tuple)):
            for item in x:
                walk(item)
            return
        if isinstance(x, dict):
            for item in x.values():
                walk(item)
            return
        for attr in ("conv_states", "ssm_states", "key_cache", "value_cache", "layers"):
            if hasattr(x, attr):
                walk(getattr(x, attr))
        if hasattr(x, "keys") and not callable(getattr(x, "keys")):
            walk(x.keys)
        if hasattr(x, "values") and not callable(getattr(x, "values")):
            walk(x.values)

    walk(obj)
    return sum(seen.values()) + 8


@torch.inference_mode()
def prefill_and_rollout(model, tokenizer, ids: list[int], events, initial: dict[str, str],
                        eos: set[int], max_new: int, chunk: int):
    # Chunked prefill
    cache = None
    logits = None
    for start in range(0, len(ids), chunk):
        part = torch.tensor([ids[start:start + chunk]], device="cuda", dtype=torch.long)
        kw = {"use_cache": True}
        if cache is not None:
            if hasattr(cache, "conv_states"):
                kw["cache_params"] = cache
            else:
                kw["past_key_values"] = cache
        out = model(input_ids=part, **kw)
        cache = getattr(out, "cache_params", None) or getattr(out, "past_key_values", None)
        logits = out.logits[:, -1]

    init_bytes = generic_state_bytes(cache)
    peak_bytes = init_bytes
    outcomes = []
    gen_total = 0

    for ev in events:
        q_ids = encode(tokenizer, "\nQ: " + QUERIES[ev.variant].format(key=ev.key) + " Code only.\nA:")
        q_t = torch.tensor([q_ids], device="cuda", dtype=torch.long)
        kw = {"use_cache": True}
        if cache is not None:
            if hasattr(cache, "conv_states"):
                kw["cache_params"] = cache
            else:
                kw["past_key_values"] = cache
        out = model(input_ids=q_t, **kw)
        cache = getattr(out, "cache_params", None) or getattr(out, "past_key_values", None)
        logits = out.logits[:, -1]
        peak_bytes = max(peak_bytes, generic_state_bytes(cache))

        gen = []
        for _ in range(max_new):
            tok = int(logits.argmax(dim=-1).item())
            gen.append(tok)
            done = tok in eos or "\n" in tokenizer.decode(gen).lstrip()
            tok_t = torch.tensor([[tok]], device="cuda", dtype=torch.long)
            kw = {"use_cache": True}
            if hasattr(cache, "conv_states"):
                kw["cache_params"] = cache
            else:
                kw["past_key_values"] = cache
            out = model(input_ids=tok_t, **kw)
            cache = getattr(out, "cache_params", None) or getattr(out, "past_key_values", None)
            logits = out.logits[:, -1]
            peak_bytes = max(peak_bytes, generic_state_bytes(cache))
            if done:
                break
        lines = tokenizer.decode(gen, skip_special_tokens=True).strip().splitlines()
        ans = lines[0].strip() if lines else ""
        m = STRICT_RE.fullmatch(ans)
        outcomes.append("1" if (m is not None and m[1] == initial[ev.key]) else "0")
        gen_total += len(gen)

    return {
        "outcomes": "".join(outcomes),
        "init_state_bytes": init_bytes,
        "peak_state_bytes": peak_bytes,
        "model_generated_tokens": gen_total,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=21000)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--records", type=int, default=4)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--max-new", type=int, default=6)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    done = set()
    all_rows = []
    if rows_path.exists():
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite {rows_path}")
        for l in rows_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add(r["session"])
                all_rows.append(r)

    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    is_local = Path(args.model).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=is_local)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=is_local,
    ).eval().to("cuda")
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)

    for seed in range(args.start, args.start + args.count):
        if seed in done:
            continue
        t0 = time.monotonic()
        initial, events = session(seed, args.records, args.horizon)
        ids, _ = document(tokenizer, initial, args.length, seed, "known", "tail", "neutral")
        res = prefill_and_rollout(model, tokenizer, ids, events, initial, eos, args.max_new, args.chunk)
        row = {"session": seed, "records": args.records, "length": args.length, **res}
        all_rows.append(row)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
        print(f"[recurrent W={args.records}] session={seed} S1={row['outcomes'][0]} peak={row['peak_state_bytes']/2**20:.1f}MB dt={time.monotonic()-t0:.1f}s", flush=True)

    outs = [r["outcomes"] for r in all_rows]
    summary = {
        "schema": "qcc-recurrent-v1",
        "model": args.model,
        "records": args.records,
        "length": args.length,
        "horizon": args.horizon,
        "n": len(all_rows),
        "S1": float(np.mean([o[0] == "1" for o in outs])),
        "S32": float(np.mean([all(c == "1" for c in o[:32]) for o in outs])),
        "S_end": float(np.mean([all(c == "1" for c in o) for o in outs])),
        "per_event_acc": float(np.mean([sum(c == "1" for c in o) / len(o) for o in outs])),
        "mean_init_mb": float(np.mean([r["init_state_bytes"] / 2**20 for r in all_rows])),
        "mean_peak_mb": float(np.mean([r["peak_state_bytes"] / 2**20 for r in all_rows])),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE recurrent ({args.model}, W={args.records})", flush=True)


if __name__ == "__main__":
    main()
