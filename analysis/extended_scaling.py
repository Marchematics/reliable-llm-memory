"""Loss-curve fitting and retrospective scale holdouts for the extended scalar grid."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_surfaces(path=None):
    path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "data/extended_surfaces.json"
    return json.loads(path.read_text())

def fit_finite_context_2d(arms: list[dict], ctx_len: int) -> dict:
    """Fit Delta KL(M, b) = C * (M^-aM - L^-aM) + Q * 2^(-2*ab*b) across all 5 bitwidths (16,8,4,3,2)."""
    pts = [a for a in arms if a["selector"] == "snapkv" and not (a["slots"] == ctx_len and a["bits"] == 16)]
    M = np.array([a["slots"] for a in pts], dtype=np.float64)
    b = np.array([a["bits"] for a in pts], dtype=np.float64)
    y = np.maximum(np.array([a["mean_kl_nats"] for a in pts], dtype=np.float64), 1e-6)
    log_y = np.log(y)

    best_loss, best_p = float("inf"), None
    for aM in np.linspace(0.15, 1.40, 26):
        ev = np.maximum(0.0, M ** (-aM) - ctx_len ** (-aM))
        for ab in np.linspace(0.40, 1.50, 23):
            X = np.c_[ev, 2.0 ** (-2.0 * ab * b)]
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            C0, Q0 = max(1e-7, float(coef[0])), max(1e-7, float(coef[1]))
            pred = np.log(np.maximum(1e-8, C0 * ev + Q0 * X[:, 1]))
            loss = float(np.mean((pred - log_y) ** 2))
            if loss < best_loss:
                best_loss = loss
                best_p = np.array([math.log(C0), math.log(Q0), aM, ab])

    p = best_p.copy()
    for _ in range(100):
        C, Q, aM, ab = math.exp(p[0]), math.exp(p[1]), p[2], p[3]
        m_pow = M ** (-aM)
        l_pow = ctx_len ** (-aM)
        ev = np.maximum(1e-12, m_pow - l_pow)
        dev_daM = -m_pow * np.log(M) + l_pow * math.log(ctx_len)
        t1 = C * ev
        t2 = Q * (2.0 ** (-2.0 * ab * b))
        s = t1 + t2
        res = np.log(s) - log_y
        J = np.c_[t1 / s, t2 / s, (C * dev_daM) / s, -(t2 / s) * (2.0 * math.log(2.0) * b)]
        step, *_ = np.linalg.lstsq(J.T @ J + 1e-6 * np.eye(4), -J.T @ res, rcond=None)
        p2 = p + 0.5 * step
        C2, Q2, aM2, ab2 = math.exp(p2[0]), math.exp(p2[1]), p2[2], p2[3]
        if aM2 <= 0.02 or ab2 <= 0.05:
            break
        ev2 = np.maximum(1e-12, M ** (-aM2) - ctx_len ** (-aM2))
        res2 = np.log(C2 * ev2 + Q2 * (2.0 ** (-2.0 * ab2 * b))) - log_y
        if float(np.mean(res2 ** 2)) < float(np.mean(res ** 2)):
            p = p2
        if np.linalg.norm(step) < 1e-6:
            break

    C, Q, aM, ab = math.exp(p[0]), math.exp(p[1]), float(p[2]), float(p[3])
    ev = np.maximum(1e-12, M ** (-aM) - ctx_len ** (-aM))
    pred_log = np.log(C * ev + Q * (2.0 ** (-2.0 * ab * b)))
    ss_res = float(np.sum((log_y - pred_log) ** 2))
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2))
    return {"C": C, "Q": Q, "alpha_M": aM, "alpha_b": ab, "r2_log": 1.0 - ss_res / ss_tot, "rmse_log": float(np.sqrt(np.mean((log_y - pred_log) ** 2))), "n_pts": len(pts)}

def fit_joint_4d_qwen(surfaces: list[dict]) -> dict | None:
    """Fit L(N, M, b, L) = L_inf + A N^-aN + C L^gL (M^-aM - L^-aM) + Q 2^(-2*ab*b) across Qwen 0.5B-7B & 4K-32K."""
    qwen = [s for s in surfaces if s["model"].startswith("Qwen2.5-")]
    if len(qwen) < 4:
        return None
    N_l, M_l, b_l, L_l, y_l = [], [], [], [], []
    for s in qwen:
        for a in s["arms"]:
            if a["selector"] == "snapkv":
                N_l.append(s["n_params"] / 1e9)
                M_l.append(a["slots"])
                b_l.append(a["bits"])
                L_l.append(s["ctx_len"])
                y_l.append(a["mean_nll"])
    N, M, b, L_ctx, y = map(np.array, (N_l, M_l, b_l, L_l, y_l))

    # Compare 3 length-scaling hypotheses: gL=0 (absolute slots), gL=aM (compression ratio), free gL
    results = {}
    for mode in ("abs_slots", "ratio_M_over_L", "free_gamma_L"):
        best_loss, best_p = float("inf"), None
        gL_grid = [0.0] if mode == "abs_slots" else ([None] if mode == "ratio_M_over_L" else np.linspace(-0.6, 0.8, 15))
        for aN in np.linspace(0.05, 0.70, 14):
            for aM in np.linspace(0.05, 0.85, 17):
                for ab in np.linspace(0.35, 1.55, 13):
                    for gL in gL_grid:
                        g_eff = aM if gL is None else gL
                        ev = (L_ctx ** g_eff) * np.maximum(0.0, M ** (-aM) - L_ctx ** (-aM))
                        X = np.c_[np.ones_like(N), N ** (-aN), ev, 2.0 ** (-2.0 * ab * b)]
                        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                        if np.any(coef < 0):
                            continue
                        loss = float(np.mean((X @ coef - y) ** 2))
                        if loss < best_loss:
                            best_loss = loss
                            best_p = (coef, aN, aM, ab, g_eff)
        if best_p:
            coef, aN, aM, ab, g_eff = best_p
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            results[mode] = {
                "L_inf": float(coef[0]), "A": float(coef[1]), "alpha_N": float(aN),
                "C": float(coef[2]), "alpha_M": float(aM), "gamma_L": float(g_eff),
                "Q": float(coef[3]), "alpha_b": float(ab),
                "r2_nll": 1.0 - best_loss * len(y) / ss_tot,
                "rmse_nats": float(math.sqrt(best_loss)), "n_pts": len(y),
            }
    return results

def fit_6scale_kv_width(surfaces: list[dict]) -> dict:
    """Fit 6-scale (0.5B-32B) 8K 4-domain law with KV-width (KB/slot) coupling."""
    target_jobs = {"v2_q05b_8k", "v2_q15b_8k", "v2_q3b_8k", "v2_q7b_8k", "v2_q14b_8k", "v2_q32b_8k"}
    N, M, b, L, kb, y = [], [], [], [], [], []
    for s in surfaces:
        if s["job"] not in target_jobs:
            continue
        kb_slot = s["mean_full_bytes"] / s["ctx_len"] / 1024.0
        for a in s["arms"]:
            if a["selector"] != "snapkv":
                continue
            N.append(s["n_params"] / 1e9)
            M.append(a["slots"])
            b.append(a["bits"])
            L.append(s["ctx_len"])
            kb.append(kb_slot)
            y.append(a["mean_nll"])
    N, M, b, L, kb, y = map(np.array, (N, M, b, L, kb, y))

    best = (1e9, None)
    for aN in np.linspace(0.10, 0.45, 8):
        for aM in np.linspace(0.10, 0.50, 9):
            for gkv in np.linspace(0.05, 0.50, 10):
                for gnb in np.linspace(0.0, 0.60, 7):
                    for ab in (0.75, 1.0, 1.25, 1.45, 1.5):
                        ev = (kb ** (-gkv)) * np.maximum(0.0, M ** (-aM) - L ** (-aM))
                        qt = (N ** (-gnb)) * (2.0 ** (-2.0 * ab * b))
                        X = np.c_[np.ones_like(N), N ** (-aN), ev, qt]
                        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                        if np.any(coef < 0):
                            continue
                        mse = float(np.mean((X @ coef - y) ** 2))
                        if mse < best[0]:
                            best = (mse, (coef, float(aN), float(aM), float(gkv), float(gnb), float(ab)))
    mse, (coef, aN, aM, gkv, gnb, ab) = best
    return {
        "n_pts": int(len(y)),
        "L_inf": float(coef[0]), "A": float(coef[1]), "C": float(coef[2]), "Q": float(coef[3]),
        "alpha_N": aN, "alpha_M": aM, "gamma_kv": gkv, "gamma_Nb": gnb, "alpha_b": ab,
        "r2": float(1.0 - mse / np.var(y)), "rmse_nats": float(np.sqrt(mse)),
    }

def extract_8k_qwen(surfaces: list[dict]):
    jobs = ["v2_q05b_8k", "v2_q15b_8k", "v2_q3b_8k", "v2_q7b_8k", "v2_q14b_8k", "v2_q32b_8k"]
    by_job = {s["job"]: s for s in surfaces if s["job"] in jobs}
    rows = []
    for j in jobs:
        s = by_job[j]
        kb = s["mean_full_bytes"] / s["ctx_len"] / 1024.0
        for a in s["arms"]:
            if a["selector"] == "snapkv":
                rows.append((j, s["n_params"] / 1e9, a["slots"], a["bits"], s["ctx_len"], kb, a["mean_nll"]))
    return rows

def fit_kv_width_law(pts):
    N = np.array([x[1] for x in pts])
    M = np.array([x[2] for x in pts])
    b = np.array([x[3] for x in pts])
    L = np.array([x[4] for x in pts])
    kb = np.array([x[5] for x in pts])
    y = np.array([x[6] for x in pts])

    best = (1e9, None)
    for aN in (0.12, 0.15, 0.18, 0.22, 0.28):
        for aM in (0.12, 0.15, 0.20, 0.25):
            for gkv in (0.10, 0.15, 0.20, 0.25):
                for gnb in (0.25, 0.35, 0.40, 0.50):
                    for ab in (1.25, 1.45, 1.55):
                        ev = (kb ** (-gkv)) * np.maximum(0.0, M ** (-aM) - L ** (-aM))
                        qt = (N ** (-gnb)) * (2.0 ** (-2.0 * ab * b))
                        X = np.c_[np.ones_like(N), N ** (-aN), ev, qt]
                        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                        if np.any(coef < 0):
                            continue
                        mse = float(np.mean((X @ coef - y) ** 2))
                        if mse < best[0]:
                            best = (mse, (coef, aN, aM, gkv, gnb, ab))
    mse, (coef, aN, aM, gkv, gnb, ab) = best
    return {
        "L_inf": float(coef[0]), "A": float(coef[1]), "C": float(coef[2]), "Q": float(coef[3]),
        "alpha_N": float(aN), "alpha_M": float(aM), "gamma_kv": float(gkv),
        "gamma_Nb": float(gnb), "alpha_b": float(ab),
        "r2": float(1.0 - mse / np.var(y)), "rmse": float(np.sqrt(mse)),
    }

def predict_kv_width_law(p: dict, pts) -> np.ndarray:
    N = np.array([x[1] for x in pts])
    M = np.array([x[2] for x in pts])
    b = np.array([x[3] for x in pts])
    L = np.array([x[4] for x in pts])
    kb = np.array([x[5] for x in pts])
    ev = (kb ** (-p["gamma_kv"])) * np.maximum(0.0, M ** (-p["alpha_M"]) - L ** (-p["alpha_M"]))
    qt = (N ** (-p["gamma_Nb"])) * (2.0 ** (-2.0 * p["alpha_b"] * b))
    return p["L_inf"] + p["A"] * (N ** -p["alpha_N"]) + p["C"] * ev + p["Q"] * qt
