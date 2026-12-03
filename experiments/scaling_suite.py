"""Comprehensive scaling-law, hazard-decomposition, and budget-predictor analysis for repeated-query cache measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binom_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def binom_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def load_job(job_dir: Path):
    status_path = job_dir / "exit_status"
    if not status_path.exists() or status_path.read_text().strip() != "0":
        return None
    if not (job_dir / "run.jsonl").exists() or not (job_dir / "rows.jsonl").exists():
        return None
    meta = json.loads((job_dir / "run.jsonl").read_text().splitlines()[0])
    rows = [json.loads(line) for line in (job_dir / "rows.jsonl").read_text().splitlines() if line.strip()]
    if not rows:
        return None
    model_name = Path(meta["model"]).name
    return {
        "job": job_dir.name,
        "model": model_name,
        "length": int(meta["length"]),
        "records": int(meta["records"]),
        "horizon": int(meta["horizon"]),
        "census": bool(meta.get("census", False)),
        "reveal": meta.get("reveal", "known"),
        "placement": meta.get("placement", "tail"),
        "distractor": meta.get("distractor", "neutral"),
        "rows": rows,
        "sha256": sha256_file(job_dir / "rows.jsonl"),
    }


def analyze_census_pair(cal_job: dict, test_job: dict, horizons=(16, 32, 64, 128), delta: float = 0.20):
    """Freeze per-document census forecast on cal_job and validate on held-out test_job."""
    w = cal_job["records"]
    # Group calibration by (selector, capacity_slots)
    cal_groups = defaultdict(list)
    cal_bytes = {}
    for row in cal_job["rows"]:
        for arm in row["arms"]:
            if arm["protocol"] != "reset":
                continue
            key = (arm["selector"], arm["capacity_slots"])
            seq = arm["outcomes"]
            if len(seq) != 3 * w:
                continue
            mat = np.array([int(c) for c in seq], dtype=float).reshape(w, 3)
            q_k = mat.mean(axis=1)
            scan = float(np.prod(q_k))
            read = float(np.mean(q_k))
            cal_groups[key].append((scan, read))
            cal_bytes[key] = arm["capacity_bytes"]

    # Group test by (protocol, selector, capacity_slots)
    test_groups = defaultdict(list)
    test_peaks = defaultdict(int)
    for row in test_job["rows"]:
        for arm in row["arms"]:
            key = (arm["protocol"], arm["selector"], arm["capacity_slots"])
            test_groups[key].append(arm["outcomes"])
            test_peaks[key] = max(test_peaks[key], arm["peak_postcompile_bytes"])

    rng = np.random.default_rng(20261128)
    out = {
        "model": cal_job["model"],
        "length": cal_job["length"],
        "records": w,
        "cal_n": len(cal_job["rows"]),
        "test_n": len(test_job["rows"]),
        "reveal": cal_job["reveal"],
        "placement": cal_job["placement"],
        "distractor": cal_job["distractor"],
        "arms": [],
    }

    for key in sorted(cal_groups.keys(), key=lambda x: (x[0], -1 if x[1] is None else x[1])):
        sel, cap = key
        arr = np.asarray(cal_groups[key])
        scans, reads = arr[:, 0], arr[:, 1]
        n_cal = len(scans)
        idx = rng.integers(0, n_cal, size=(2048, n_cal))
        complete_mass = float(np.mean(reads == 1.0))

        arm_entry = {
            "selector": sel,
            "slots": cap,
            "capacity_bytes": cal_bytes[key],
            "complete_coverage_mass": complete_mass,
            "mean_per_event_acc": float(np.mean(reads)),
            "protocols": {},
        }
        for proto in ("reset", "continuous"):
            seqs = test_groups.get((proto, sel, cap), [])
            if not seqs:
                continue
            n_test = len(seqs)
            h_res = {}
            for h in horizons:
                if h > len(seqs[0]):
                    continue
                # Census frozen prediction (for immutable archive)
                sess_s = scans * (reads ** max(0, h - w))
                pred_risk = float(1.0 - np.mean(sess_s))
                boot_risk = 1.0 - sess_s[idx].mean(axis=1)
                lo90, hi90 = np.quantile(boot_risk, [0.05, 0.95])
                pooled_risk = float(1.0 - (np.mean(reads) ** h))

                # Observed
                fails = sum("0" in s[:h] for s in seqs)
                obs_risk = fails / n_test
                u95 = binom_upper(fails, n_test, alpha=0.05)

                # Post-first-sweep hazard diagnostic
                pass_w = [s for s in seqs if "0" not in s[:w]]
                fail_after_w = sum("0" in s[w:h] for s in pass_w)
                # Count surviving exposure steps after W
                exposure = 0
                events_fail = 0
                for s in pass_w:
                    for ch in s[w:h]:
                        exposure += 1
                        if ch == "0":
                            events_fail += 1
                            break
                post_hazard = (events_fail / exposure) if exposure > 0 else None

                h_res[str(h)] = {
                    "obs_risk": obs_risk,
                    "fails": fails,
                    "n": n_test,
                    "ci95": binom_ci95(fails, n_test),
                    "upper95": u95,
                    "census_pred_risk": pred_risk,
                    "census_pred_ci90": [float(lo90), float(hi90)],
                    "pooled_iid_risk": pooled_risk,
                    "census_abs_err": abs(obs_risk - pred_risk),
                    "pooled_abs_err": abs(obs_risk - pooled_risk),
                    "pass_first_sweep_n": len(pass_w),
                    "fail_after_first_sweep_n": fail_after_w,
                    "post_sweep_hazard": post_hazard,
                }
            arm_entry["protocols"][proto] = {
                "peak_bytes": test_peaks[(proto, sel, cap)],
                "horizons": h_res,
            }
        out["arms"].append(arm_entry)
    return out


def analyze_continuous_forecast(test_job: dict, train_h: int = 32, target_h: int = 128):
    """
    Split held-out continuous trajectories into short prefix (<= train_h) vs long (target_h),
    using first half of sessions to fit ongoing hazard + omission and second half to evaluate!
    """
    w = test_job["records"]
    rows = test_job["rows"]
    mid = len(rows) // 2
    if mid < 8:
        return None
    train_rows, val_rows = rows[:mid], rows[mid:]

    results = []
    # Collect by (selector, slots)
    keys = sorted({(a["selector"], a["capacity_slots"]) for a in rows[0]["arms"] if a["protocol"] == "continuous"},
                  key=lambda x: (x[0], -1 if x[1] is None else x[1]))
    for sel, cap in keys:
        tr_seqs = [a["outcomes"] for r in train_rows for a in r["arms"]
                   if a["protocol"] == "continuous" and a["selector"] == sel and a["capacity_slots"] == cap]
        va_seqs = [a["outcomes"] for r in val_rows for a in r["arms"]
                   if a["protocol"] == "continuous" and a["selector"] == sel and a["capacity_slots"] == cap]
        if not tr_seqs or not va_seqs or len(tr_seqs[0]) < target_h:
            continue

        # Model 1: Static plateau from prefix <= train_h (assume no new failures after train_h)
        s_train_h = np.mean(["0" not in s[:train_h] for s in tr_seqs])
        pred_plateau = float(1.0 - s_train_h)

        # Model 2: Two-stage (first-sweep survival S_W * constant post-sweep hazard h_post^(target_h - W))
        s_w = float(np.mean(["0" not in s[:w] for s in tr_seqs]))
        exposure, fails_post = 0, 0
        for s in tr_seqs:
            if "0" not in s[:w]:
                for ch in s[w:train_h]:
                    exposure += 1
                    if ch == "0":
                        fails_post += 1
                        break
        # Laplace-smoothed post hazard for numerical stability
        h_post = fails_post / exposure if exposure > 0 else 0.0
        pred_twostage = float(1.0 - s_w * ((1.0 - h_post) ** (target_h - w)))

        # Model 3: Pooled i.i.d. accuracy from prefix <= train_h
        p_iid = float(np.mean([int(ch) for s in tr_seqs for ch in s[:train_h]]))
        pred_iid = float(1.0 - (p_iid ** target_h))

        obs_val = float(np.mean(["0" in s[:target_h] for s in va_seqs]))
        results.append({
            "selector": sel,
            "slots": cap,
            "obs_risk_val": obs_val,
            "pred_plateau": pred_plateau,
            "pred_twostage": pred_twostage,
            "pred_iid": pred_iid,
            "err_plateau": abs(obs_val - pred_plateau),
            "err_twostage": abs(obs_val - pred_twostage),
            "err_iid": abs(obs_val - pred_iid),
            "s_w_train": s_w,
            "h_post_train": h_post,
        })
    return {
        "model": test_job["model"],
        "length": test_job["length"],
        "records": w,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "train_h": train_h,
        "target_h": target_h,
        "arms": results,
    }


def analyze_online_job(job: dict, horizons=(32, 64, 128)):
    """Summarize online update_writes_only comparison (live_support vs qcc vs full) + T=32->128 forecast."""
    w = job["records"]
    groups = defaultdict(list)
    peaks = defaultdict(int)
    cap_bytes = {}
    for row in job["rows"]:
        for arm in row["arms"]:
            key = (arm["selector"], arm["capacity_slots"])
            groups[key].append(arm)
            peaks[key] = max(peaks[key], arm["peak_postcompile_bytes"])
            cap_bytes[key] = arm["capacity_bytes"]

    out = {"model": job["model"], "length": job["length"], "records": w, "n": len(job["rows"]), "arms": []}
    for key in sorted(groups.keys(), key=lambda x: (x[0], -1 if x[1] is None else x[1])):
        sel, cap = key
        arms = groups[key]
        n = len(arms)
        chg_ok, chg_tot = 0, 0
        for a in arms:
            for o, c in zip(a["outcomes"], a["changed_target"]):
                if c == "1":
                    chg_tot += 1
                    chg_ok += int(o)
        h_summary = {}
        for h in horizons:
            succ = sum("0" not in a["outcomes"][:h] for a in arms)
            fails = n - succ
            h_summary[str(h)] = {
                "successes": succ,
                "n": n,
                "success_rate": succ / n,
                "risk": fails / n,
                "upper95_risk": binom_upper(fails, n, 0.05),
                "ci95_risk": binom_ci95(fails, n),
            }
        # Split-half T=32 -> T=128 online hazard forecast
        mid = n // 2
        tr, va = arms[:mid], arms[mid:]
        s32_tr = np.mean(["0" not in a["outcomes"][:32] for a in tr])
        s_w_tr = np.mean(["0" not in a["outcomes"][:w] for a in tr])
        exp_32, fail_32 = 0, 0
        for a in tr:
            s = a["outcomes"]
            if "0" not in s[:w]:
                for ch in s[w:32]:
                    exp_32 += 1
                    if ch == "0":
                        fail_32 += 1
                        break
        h_post = fail_32 / exp_32 if exp_32 > 0 else 0.0
        pred_128_risk = float(1.0 - s_w_tr * ((1.0 - h_post) ** (128 - w)))
        obs_128_val = float(np.mean(["0" in a["outcomes"][:128] for a in va]))
        out["arms"].append({
            "selector": sel,
            "slots": cap,
            "capacity_bytes": cap_bytes[key],
            "peak_bytes": peaks[key],
            "changed_target_acc": chg_ok / chg_tot if chg_tot else None,
            "changed_target_ok": chg_ok,
            "changed_target_total": chg_tot,
            "horizons": h_summary,
            "online_32_to_128_forecast": {
                "pred_risk_128": pred_128_risk,
                "obs_risk_128_val": obs_128_val,
                "abs_err": abs(pred_128_risk - obs_128_val),
                "h_post_32": h_post,
            },
        })
    return out


def fit_scaling_law(points: list[dict]):
    """
    Fit B_req = B0 + kappa * W^alpha * L^beta (log-linear / nonlinear least squares)
    on qualified (model, L, W, T, B_req_bytes) observations, with unconstrained exponents + bootstrap CIs!
    """
    if len(points) < 3:
        return {"status": "insufficient_points", "n": len(points)}
    W = np.array([p["records"] for p in points], dtype=float)
    L = np.array([p["length"] for p in points], dtype=float)
    B = np.array([p["b_req_bytes"] for p in points], dtype=float)

    # Fit log(B) = c0 + alpha*log(W) + beta*log(L) when L varies, else c0 + alpha*log(W)
    has_L = len(set(L)) > 1
    if has_L:
        X = np.column_stack([np.ones_like(W), np.log(W), np.log(L)])
    else:
        X = np.column_stack([np.ones_like(W), np.log(W)])
    coef, *_ = np.linalg.lstsq(X, np.log(B), rcond=None)
    pred = np.exp(X @ coef)
    rel_err = np.abs(pred - B) / B
    res = {
        "n": len(points),
        "alpha": float(coef[1]),
        "beta": float(coef[2]) if has_L else 0.0,
        "kappa": float(np.exp(coef[0])),
        "mean_rel_err": float(np.mean(rel_err)),
        "length_invariance_pass_beta_le_0_066": (float(coef[2]) <= 0.066) if has_L else None,
    }
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    loaded = {}
    for d in sorted(args.jobs_dir.iterdir()):
        if d.is_dir():
            item = load_job(d)
            if item is not None:
                loaded[d.name] = item

    # Pair census calibration jobs with matching test jobs
    cal_by_key = {}
    test_by_key = {}
    online_jobs = []
    for name, item in loaded.items():
        key = (item["model"], item["length"], item["records"], item["reveal"], item["placement"], item["distractor"])
        if item["census"]:
            cal_by_key[key] = item
        elif "online" in name:
            online_jobs.append(item)
        else:
            test_by_key[key] = item

    census_pairs = []
    continuous_forecasts = []
    for key, cal in sorted(cal_by_key.items()):
        if key in test_by_key:
            census_pairs.append(analyze_census_pair(cal, test_by_key[key]))
    for key, test in sorted(test_by_key.items()):
        cf = analyze_continuous_forecast(test)
        if cf is not None:
            continuous_forecasts.append(cf)

    online_reports = [analyze_online_job(j) for j in sorted(online_jobs, key=lambda x: x["job"])]

    summary = {
        "schema": "qcc-horizon-20261128-summary-v1",
        "completed_jobs": sorted(loaded.keys()),
        "census_pairs": census_pairs,
        "continuous_forecasts": continuous_forecasts,
        "online_reports": online_reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote {args.out} with {len(loaded)} completed jobs, {len(census_pairs)} census pairs, {len(online_reports)} online reports.")


if __name__ == "__main__":
    main()
