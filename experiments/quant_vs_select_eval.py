"""Compare INT8 prompt archives and BF16 selection with separately charged BF16 history."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, forward_accepts, observation_scores, prefill_capture,
)
from run import (
    compile_control, compile_state, discovered_positions, document,
    interleave, session, state_bytes, trajectory, transient,
)


def quantize_dequantize_int8(cache) -> int:
    """
    Apply per-(head, token) symmetric INT8 quantization + FP16 scale to every layer's K and V
    in-place, reconstruct the values in BF16 for attention, and return the encoded
    archive bytes, including INT8 values, FP16 scales, and position metadata.
    """
    charged = 8  # scalar position metadata
    for layer in cache.layers:
        for name in ("keys", "values"):
            t = getattr(layer, name)  # [1, H, S, D] in bf16
            amax = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = (amax / 127.0).to(torch.float16)
            q = torch.clamp(torch.round(t / scale.to(t.dtype)), -127, 127).to(torch.int8)
            dq = q.to(t.dtype) * scale.to(t.dtype)
            setattr(layer, name, dq)
            charged += q.numel() * 1 + scale.numel() * 2
    return charged


@torch.inference_mode()
def evaluate_session(model, tokenizer, args, seed: int):
    initial, events = session(seed, args.records, args.horizon)
    ids, spans = document(tokenizer, initial, args.length, seed, "known", "tail", "neutral")
    tensor = torch.tensor([ids], device="cuda")
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)

    cfg = RetentionConfig(observation_window=32, fuse_blend=False, key_chunk=1024,
                          pool=7, dilate=9, scoring="last", lex_cap_auto=False)
    row = {"session": seed, "records": args.records, "length": args.length, "arms": []}
    with fixed_rope_length(model, args.length):
        full, _, tail = prefill_capture(model, tensor, cfg.observation_window, args.chunk)
        scores = observation_scores(model, tail, full, args.length, cfg)
        snap = observation_scores(model, tail, full, args.length,
                                  RetentionConfig(observation_window=32, fuse_blend=False, key_chunk=1024,
                                                  pool=7, dilate=9, scoring="mean", lex_cap_auto=False))
        del tail
        cues = discovered_positions(tokenizer, ids, initial)
        ref = interleave([spans[k] for k in sorted(spans)])

        # The INT8 grid retains more prompt positions. Total encoded peaks also
        # include unquantized history and are measured separately for every arm.
        arms_spec = [("full_bf16", "full", None, False, None),
                     ("full_int8", "full", None, True, None)]
        for b in args.budgets:
            b_int8 = int((b * 1.88) // 2) * 2
            b_int8 = min(2 * args.length, max(b, b_int8))
            arms_spec.extend([
                (f"qcc_bf16@{b}", "qcc", b, False, b),
                (f"qcc_int8@{b_int8}s(ref{b})", "qcc", b_int8, True, b),
                (f"snapkv_bf16@{b}", "snapkv_native", b, False, b),
            ])

        for label, sel, cap, use_int8, reference_bf16_slots in arms_spec:
            if cap is None:
                archive = transient(full)
            elif sel in ("qcc", "support"):
                archive = compile_state(full, scores, cap, sel, cues, ref, cfg)
            else:
                archive = compile_control(full, snap, cap, sel)

            if use_int8:
                arch_bytes = quantize_dequantize_int8(archive)
            else:
                arch_bytes = state_bytes(archive)

            for mode in ("reset", "continuous"):
                res = trajectory(model, tokenizer, archive, args.length, cap, mode,
                                 events, initial, eos, args.max_new, False)
                # Only the pinned archive was quantized. Newly appended query
                # and answer KV remains BF16 throughout the trajectory.
                raw_peak = res["peak_postcompile_bytes"]
                history_bytes = raw_peak - state_bytes(archive)
                if history_bytes < 0:
                    raise ValueError("trajectory peak is smaller than its pinned archive")
                charged_peak = arch_bytes + history_bytes
                row["arms"].append({
                    "label": label, "selector": sel, "quant": "int8" if use_int8 else "bf16",
                    "slots": cap, "reference_bf16_slots": reference_bf16_slots,
                    "archive_bits": 8 if use_int8 else 16, "history_bits": 16,
                    "protocol": mode, "outcomes": res["outcomes"],
                    "archive_bytes": arch_bytes, "charged_peak_bytes": charged_peak,
                    "peak_postcompile_bytes": raw_peak,
                })
            del archive
        del full, scores, snap
    return row


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        for a in r["arms"]:
            reference = a.get("reference_bf16_slots", a.get("matched_bf16_slots"))
            by[(a["protocol"], a["label"], a["quant"], a["slots"], reference)].append(a)
    table = []
    for (proto, label, quant, cap, reference), arms in sorted(by.items(), key=lambda x: (x[0][0], x[0][4] or 999999, x[0][1])):
        s32 = float(np.mean(["0" not in a["outcomes"][:32] for a in arms]))
        s128 = float(np.mean(["0" not in a["outcomes"][:128] for a in arms]))
        acc = float(np.mean([a["outcomes"].count("1") / len(a["outcomes"]) for a in arms]))
        peak = int(max(a["charged_peak_bytes"] for a in arms))
        table.append({
            "protocol": proto, "label": label, "quant": quant, "slots": cap,
            "reference_bf16_slots": reference, "n": len(arms),
            "archive_bits": 8 if quant == "int8" else 16, "history_bits": 16,
            "S32": s32, "S128": s128, "per_event_acc": acc,
            "archive_bytes": max(a["archive_bytes"] for a in arms),
            "charged_peak_bytes": peak, "encoded_peak_bytes": peak,
            "peak_postcompile_bytes": max(a["peak_postcompile_bytes"] for a in arms),
        })
    return {"arms": table}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=21000)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--records", type=int, default=4)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--max-new", type=int, default=6)
    p.add_argument("--memory-fraction", type=float, default=0.90)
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
        print(f"[quant W={args.records}] session={seed} dt={time.monotonic()-t0:.1f}s", flush=True)

    summary = {
        "schema": "qcc-quant-vs-select-v2",
        "model": Path(args.model).name,
        "records": args.records,
        "length": args.length,
        "horizon": args.horizon,
        "n": len(all_rows),
        **summarize(all_rows),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE quant ({Path(args.model).name}, W={args.records})", flush=True)


if __name__ == "__main__":
    main()
