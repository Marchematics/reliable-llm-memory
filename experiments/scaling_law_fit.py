"""Estimate capacity exponents, held-out hazard error, and length allocation."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

H_FLOOR = 1.0 / 8192  # half of one failure in 32 sessions x 128 steps


# ----------------------------------------------------------------------------- hazard law
def load_cells(paths):
    cells = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        for c in d["census_pairs"]:
            arms = []
            full_risk = None
            for a in c["arms"]:
                cont = a["protocols"].get("continuous", {}).get("horizons", {})
                h128 = cont.get("128")
                if not h128:
                    continue
                if a["selector"] == "full":
                    full_risk = h128["obs_risk"]
                    continue
                if a["selector"] != "qcc" or a["slots"] is None:
                    continue
                arms.append({"slots": a["slots"], "risk": h128["obs_risk"],
                             "hazard": h128.get("post_sweep_hazard"),
                             "bytes": a.get("capacity_bytes")})
            if arms:
                cells.append({"src": Path(p).stem, "model": c["model"], "length": c["length"],
                              "records": c["records"], "distractor": c["distractor"],
                              "reveal": c["reveal"], "full_risk": full_risk,
                              "arms": sorted(arms, key=lambda x: x["slots"])})
    return cells


def _fit_predict(kind, x_tr, y_tr, x_te):
    if kind == "plateau":
        return np.full_like(x_te, y_tr.mean(), dtype=float)
    X = np.c_[np.ones_like(x_tr), x_tr]
    coef, *_ = np.linalg.lstsq(X, y_tr, rcond=None)
    return coef[0] + coef[1] * x_te


def hazard_verdict(cells):
    """Leave-one-budget-out log-hazard prediction inside each cell.

    z = slots / W (archive slots per live record). Models:
      exp     : log h = a - b z            (h ~ c e^{-z/z0})
      power   : log h = a - zeta log z     (h ~ c z^{-zeta})
      plateau : log h = const              (budget-independent update hazard)
    """
    errs = {k: [] for k in ("exp", "power", "plateau")}
    per_cell = []
    for c in cells:
        pts = [(a["slots"] / c["records"], max(a["hazard"] or 0.0, H_FLOOR))
               for a in c["arms"] if a["hazard"] is not None]
        if len(pts) < 3 or sum(h > H_FLOOR for _, h in pts) < 2:
            continue
        z = np.array([p[0] for p in pts], float)
        y = np.log(np.array([p[1] for p in pts], float))
        cell_err = {}
        for kind in errs:
            e = []
            for i in range(len(z)):
                m = np.arange(len(z)) != i
                xt = z if kind != "power" else np.log(z)
                pred = _fit_predict(kind, xt[m], y[m], xt[i:i + 1])[0]
                e.append(abs(pred - y[i]))
            errs[kind].extend(e)
            cell_err[kind] = float(np.mean(e))
        slope = np.polyfit(np.log(z), y, 1)[0]
        per_cell.append({"model": c["model"], "length": c["length"], "W": c["records"],
                         "distractor": c["distractor"], "n_budgets": len(z),
                         "loo_abs_log_err": cell_err, "power_zeta": float(-slope)})
    agg = {k: {"mean_abs_log_err": float(np.mean(v)) if v else None,
               "median_abs_log_err": float(np.median(v)) if v else None, "n": len(v)}
           for k, v in errs.items()}
    best = min((k for k in agg if agg[k]["n"]), key=lambda k: agg[k]["mean_abs_log_err"], default=None)
    wins = defaultdict(int)
    for pc in per_cell:
        wins[min(pc["loo_abs_log_err"], key=pc["loo_abs_log_err"].get)] += 1
    return {"aggregate": agg, "verdict": best, "cell_wins": dict(wins),
            "n_cells": len(per_cell), "cells": per_cell}


# ----------------------------------------------------------------------------- alpha / beta
def min_qualifying(cells, tol):
    """Smallest QCC budget whose T=128 continuous risk is within `tol` of the best arm in its cell."""
    out = []
    for c in cells:
        if c["reveal"] != "known" or c["distractor"] != "neutral":
            continue
        best = min(a["risk"] for a in c["arms"])
        if c["full_risk"] is not None:
            best = min(best, c["full_risk"])
        q = [a for a in c["arms"] if a["risk"] <= best + tol]
        if not q:
            continue
        a = q[0]
        out.append({"model": c["model"], "W": c["records"], "L": c["length"],
                    "slots": a["slots"], "risk": a["risk"], "best_risk": best})
    # de-duplicate repeated cells (keep max slots: conservative)
    dedup = {}
    for r in out:
        k = (r["model"], r["W"], r["L"])
        if k not in dedup or r["slots"] > dedup[k]["slots"]:
            dedup[k] = r
    return list(dedup.values())


def fit_alpha_beta(rows):
    models = sorted({r["model"] for r in rows})
    X = []
    for r in rows:
        X.append([math.log(r["W"]), math.log(r["L"])] + [1.0 if r["model"] == m else 0.0 for m in models])
    X = np.array(X)
    y = np.log(np.array([r["slots"] for r in rows], float))
    keep = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0 or j >= 2]
    coef, *_ = np.linalg.lstsq(X[:, keep], y, rcond=None)
    full = np.zeros(X.shape[1]); full[keep] = coef
    return float(full[0]), float(full[1])


def bootstrap_alpha_beta(rows, n_boot, seed):
    rng = np.random.default_rng(seed)
    a0, b0 = fit_alpha_beta(rows)
    As, Bs = [], []
    for _ in range(n_boot):
        s = [rows[i] for i in rng.integers(0, len(rows), len(rows))]
        if len({r["W"] for r in s}) < 2 or len({r["L"] for r in s}) < 2:
            continue
        a, b = fit_alpha_beta(s)
        As.append(a); Bs.append(b)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
    return {"alpha": a0, "alpha_ci95": ci(As), "beta": b0, "beta_ci95": ci(Bs),
            "n_cells": len(rows), "n_boot_valid": len(As), "cells": rows}


# ----------------------------------------------------------------------------- LongBench proxy
def longbench_proxy(lb_root: Path, ret_target: float, cal_n: int):
    out = {}
    for rows_path in sorted(lb_root.glob("*_lb_*/rows.jsonl")):
        rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
        if len(rows) <= cal_n:
            continue
        budgets = sorted({a["slots"] for r in rows for a in r["arms"] if a["slots"] is not None})

        def score(r, s):
            for a in r["arms"]:
                if a["slots"] == s:
                    return a["score"], a["peak_bytes"]
            f = next(a for a in r["arms"] if a["selector"] == "full")  # budget >= length: no compression
            return f["score"], f["peak_bytes"]

        full = lambda r: next(a for a in r["arms"] if a["selector"] == "full")
        cal, test = rows[:cal_n], rows[cal_n:]
        full_cal = sum(full(r)["score"] for r in cal)
        full_test = sum(full(r)["score"] for r in test)
        full_bytes = float(np.mean([full(r)["peak_bytes"] for r in test]))

        def evaluate(pick):
            sc, by = 0.0, []
            for r in test:
                s = pick(r)
                v, b = (full(r)["score"], full(r)["peak_bytes"]) if s is None else score(r, s)
                sc += v; by.append(b)
            return {"retention": sc / full_test if full_test else None,
                    "mean_bytes": float(np.mean(by)),
                    "savings_vs_full": 1.0 - float(np.mean(by)) / full_bytes}

        # fixed: smallest single budget meeting target on cal
        fixed = next((s for s in budgets if full_cal and sum(score(r, s)[0] for r in cal) / full_cal >= ret_target), None)
        # W-hat proxy: tokens-per-slot ratio length/s; choose smallest compression ratio c on cal
        ratios = sorted({2 ** k for k in range(1, 8)})
        def pick_ratio(c):
            def f(r):
                need = r["length"] / c
                return next((s for s in budgets if s >= need), None)
            return f
        chosen_c = None
        for c in sorted(ratios, reverse=True):
            sc = 0.0
            for r in cal:
                s = pick_ratio(c)(r)
                sc += full(r)["score"] if s is None else score(r, s)[0]
            if full_cal and sc / full_cal >= ret_target:
                chosen_c = c
                break
        res = {"n_cal": len(cal), "n_test": len(test), "budgets": budgets, "target": ret_target,
               "fixed": {"slots": fixed, **evaluate(lambda r: fixed)},
               "length_ratio_proxy": {"compression": chosen_c,
                                      **evaluate(pick_ratio(chosen_c) if chosen_c else (lambda r: None))}}
        out[rows_path.parent.name] = res
    return out


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--census", nargs="+", required=True)
    p.add_argument("--lb-root", type=Path, default=here.parent / "results/longbench")
    p.add_argument("--tol", type=float, default=0.0625)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--ret-target", type=float, default=0.95)
    p.add_argument("--cal-n", type=int, default=32)
    p.add_argument("--out", type=Path, default=here.parent / "results/scaling_law_fit.json")
    args = p.parse_args()

    cells = load_cells(args.census)
    hv = hazard_verdict(cells)
    ab = bootstrap_alpha_beta(min_qualifying(cells, args.tol), args.n_boot, 0)
    lb = longbench_proxy(args.lb_root, args.ret_target, args.cal_n) if args.lb_root.exists() else {}
    result = {"schema": "qcc-scaling-law-fit-v1", "tol": args.tol, "hazard_law": hv,
              "alpha_beta": ab, "longbench_proxy": lb}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True))

    print("== hazard law (LOO |log h| error) n_cells=", hv["n_cells"], "verdict=", hv["verdict"], "wins=", hv["cell_wins"])
    for k, v in hv["aggregate"].items():
        print(f"  {k:8s} mean={v['mean_abs_log_err']} median={v['median_abs_log_err']} n={v['n']}")
    print(f"== alpha={ab['alpha']:.3f} CI95={ab['alpha_ci95']}  beta={ab['beta']:.3f} CI95={ab['beta_ci95']}  cells={ab['n_cells']}")
    for name, r in lb.items():
        print(f"== {name}: fixed={r['fixed']}  proxy={r['length_ratio_proxy']}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
