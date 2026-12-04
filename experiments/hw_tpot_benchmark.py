"""Measure real GPU TPOT (ms/tok), max feasible batch size, and KIVI quantization overhead on RTX 6000D."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chinchilla_kv_v2_eval import quantize_cache_kivi
from qcc_transformer.retention import forward_accepts


def make_synthetic_cache(model, batch_size: int, seq_len: int, device: str = "cuda") -> DynamicCache:
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    cache = DynamicCache()
    for i in range(n_layers):
        k = torch.randn((batch_size, n_kv, seq_len, head_dim), dtype=torch.bfloat16, device=device)
        v = torch.randn((batch_size, n_kv, seq_len, head_dim), dtype=torch.bfloat16, device=device)
        cache.update(k, v, i)
    return cache


@torch.inference_mode()
def bench_decode(model, cache_kwarg: str, batch_size: int, kv_slots: int, decode_steps: int) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cache = make_synthetic_cache(model, batch_size, kv_slots)
    x = torch.ones((batch_size, 1), dtype=torch.long, device="cuda")

    # Warmup
    for s in range(3):
        pos = torch.full((batch_size, 1), kv_slots + s, dtype=torch.long, device="cuda")
        mask = torch.ones((batch_size, kv_slots + s + 1), dtype=torch.long, device="cuda")
        _ = model(input_ids=x, position_ids=pos, attention_mask=mask, **{cache_kwarg: cache}, use_cache=True)
    torch.cuda.synchronize()

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for s in range(3, 3 + decode_steps):
        pos = torch.full((batch_size, 1), kv_slots + s, dtype=torch.long, device="cuda")
        mask = torch.ones((batch_size, kv_slots + s + 1), dtype=torch.long, device="cuda")
        _ = model(input_ids=x, position_ids=pos, attention_mask=mask, **{cache_kwarg: cache}, use_cache=True)
    ev_end.record()
    torch.cuda.synchronize()

    total_ms = float(ev_start.elapsed_time(ev_end))
    tpot_ms = total_ms / decode_steps
    tok_s = (batch_size * decode_steps) / (total_ms / 1000.0)
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    del cache, x
    torch.cuda.empty_cache()
    return {"tpot_ms": round(tpot_ms, 3), "throughput_tok_s": round(tok_s, 2), "peak_vram_mb": round(peak_mb, 1)}


@torch.inference_mode()
def bench_kivi_overhead(model, kv_slots: int) -> dict:
    out = {}
    for bits in (8, 4, 3, 2):
        cache = make_synthetic_cache(model, 1, kv_slots)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        charged = quantize_cache_kivi(cache, bits, group_size=64, mode="kivi")
        torch.cuda.synchronize()
        dt_ms = (time.monotonic() - t0) * 1000.0
        out[str(bits)] = {"quant_ms": round(dt_ms, 2), "charged_mb": round(charged / (1024 ** 2), 2)}
        del cache
        torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ctx-len", type=int, default=8192)
    p.add_argument("--decode-steps", type=int, default=32)
    p.add_argument("--memory-fraction", type=float, default=0.94)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)

    results = []
    for m_path in args.models:
        is_local = Path(m_path).exists()
        _ = AutoTokenizer.from_pretrained(m_path, local_files_only=is_local)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=is_local,
        ).eval().to("cuda")
        cache_kwarg = "cache" if (not forward_accepts(model, "past_key_values") and forward_accepts(model, "cache")) else "past_key_values"
        n_params = sum(par.numel() for par in model.parameters())
        print(f"[hw_tpot] Loaded {Path(m_path).name} ({n_params/1e9:.2f}B), cache_kwarg={cache_kwarg}", flush=True)

        grid = []
        for slots in (512, 1024, 2048, args.ctx_len):
            max_b = 0
            for bs in (1, 4, 8, 16, 32, 64):
                try:
                    m = bench_decode(model, cache_kwarg, bs, slots, args.decode_steps)
                    max_b = bs
                    grid.append({"slots": slots, "batch_size": bs, "status": "ok", **m})
                    print(f"  slots={slots:4d} bs={bs:2d} -> TPOT={m['tpot_ms']:.2f}ms tok/s={m['throughput_tok_s']:.1f} peak={m['peak_vram_mb']:.0f}MB", flush=True)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    grid.append({"slots": slots, "batch_size": bs, "status": "oom"})
                    print(f"  slots={slots:4d} bs={bs:2d} -> OOM", flush=True)
                    break
            print(f"  [max_feasible_batch @ slots={slots}] = {max_b}", flush=True)

        kivi_ov = bench_kivi_overhead(model, args.ctx_len)
        results.append({
            "model": Path(m_path).name,
            "n_params": int(n_params),
            "grid": grid,
            "kivi_overhead_at_ctx": kivi_ov,
        })
        del model
        gc.collect()
        torch.cuda.empty_cache()

    (args.out / "summary.json").write_text(json.dumps({"schema": "qcc-hw-tpot-v1", "results": results}, indent=2))
    (args.out / "exit_status").write_text("0\n")
    print("DONE hw_tpot_benchmark", flush=True)


if __name__ == "__main__":
    main()
