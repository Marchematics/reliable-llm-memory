"""Evaluate continuous NLL/BPB and constant GPU state bytes for recurrent/SSM models on real documents."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from chinchilla_kv_v2_eval import DOMAINS, load_real_documents
from recurrent_paradigm_eval import generic_state_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ctx-len", type=int, default=8192)
    p.add_argument("--eval-len", type=int, default=256)
    p.add_argument("--docs-per-domain", type=int, default=6)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--memory-fraction", type=float, default=0.92)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    is_local = Path(args.model).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=is_local)
    docs = load_real_documents(args.data_dir, tokenizer, args.ctx_len, args.eval_len, args.docs_per_domain, DOMAINS)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=is_local).eval().to("cuda")
    n_params = sum(par.numel() for par in model.parameters())

    rows = []
    with torch.inference_mode():
        for d_i, doc in enumerate(docs):
            t0 = time.monotonic()
            ids = doc["ctx_ids"]
            cache = None
            for start in range(0, len(ids), args.chunk):
                part = torch.tensor([ids[start:start + args.chunk]], device="cuda", dtype=torch.long)
                kw = {"use_cache": True}
                if cache is not None:
                    if hasattr(cache, "conv_states"):
                        kw["cache_params"] = cache
                    else:
                        kw["past_key_values"] = cache
                out = model(input_ids=part, **kw)
                cache = getattr(out, "cache_params", None) or getattr(out, "past_key_values", None)
            state_b = generic_state_bytes(cache)
            ev_t = torch.tensor([doc["eval_ids"]], device="cuda", dtype=torch.long)
            kw = {"use_cache": True}
            if cache is not None:
                if hasattr(cache, "conv_states"):
                    kw["cache_params"] = cache
                else:
                    kw["past_key_values"] = cache
            out = model(input_ids=ev_t, **kw)
            lp = F.log_softmax(out.logits[0, :-1].float(), dim=-1)
            targets = ev_t[0, 1:]
            nll = float(F.nll_loss(lp, targets, reduction="mean").item())
            bpb = nll * int(targets.numel()) / (doc["eval_bytes"] * math.log(2.0))
            rows.append({"doc_i": d_i, "domain": doc["domain"], "nll": nll, "bpb": bpb, "state_bytes": state_b})
            del cache, out, lp
            print(f"[rec_bpb L={args.ctx_len}] doc={d_i+1}/{len(docs)} nll={nll:.3f} bpb={bpb:.3f} state={state_b/2**20:.1f}MB dt={time.monotonic()-t0:.1f}s", flush=True)

    summary = {
        "schema": "qcc-recurrent-bpb-v1",
        "model": args.model,
        "n_params": int(n_params),
        "ctx_len": args.ctx_len,
        "n_docs": len(rows),
        "mean_nll": float(np.mean([r["nll"] for r in rows])),
        "mean_bpb": float(np.mean([r["bpb"] for r in rows])),
        "mean_state_mb": float(np.mean([r["state_bytes"] / 2**20 for r in rows])),
    }
    (args.out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE rec_bpb ({args.model}, L={args.ctx_len})", flush=True)


if __name__ == "__main__":
    main()
