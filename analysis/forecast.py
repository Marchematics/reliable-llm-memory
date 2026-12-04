"""Frozen 32B forecast errors and original smaller-model fitting procedures."""
import json
import math
from pathlib import Path

import numpy as np

MODELS = ("uncoupled", "width_aware")

def metrics(rows, model):
    observed = [r["observed"] for r in rows]
    residual = [r[model] - r["observed"] for r in rows]
    mean = sum(observed) / len(rows)
    sse = sum(e * e for e in residual)
    return dict(n=len(rows), mae=sum(abs(e) for e in residual) / len(rows),
                rmse=math.sqrt(sse / len(rows)),
                r2=1 - sse / sum((y - mean) ** 2 for y in observed))

def contrast(row, anchor, models=MODELS):
    return {"slots": row["slots"], "bits": row["bits"],
            **{key: row[key] - anchor[key] for key in ("observed", *models)}}

def summarize(evidence, reference=None):
    points = evidence["points"]
    models = MODELS
    if reference is not None:
        curve = {(a["slots"], a["bits"]): a["mean_nll"] for a in reference["arms"] if a["selector"] == "snapkv"}
        full_prediction = next(row["width_aware"] for row in points if (row["slots"], row["bits"]) == (evidence["prompt_tokens"], 16))
        full_reference = curve[(evidence["prompt_tokens"], 16)]
        points = [dict(row, copy14b=curve[(row["slots"], row["bits"])],
                       hybrid14b=full_prediction + curve[(row["slots"], row["bits"])] - full_reference) for row in points]
        models = (*MODELS, "copy14b", "hybrid14b")
    by_arm = {(r["slots"], r["bits"]): r for r in points}
    full = by_arm[(evidence["prompt_tokens"], 16)]
    penalty = [contrast(r, full, models) for r in points if r is not full]
    coverage = [contrast(r, full, models) for r in points if r["bits"] == 16 and r is not full]
    quantization = [contrast(r, by_arm[(r["slots"], 16)], models) for r in points if r["bits"] < 16]
    groups = {"complete_nll": points, "compression_penalty": penalty,
              "coverage": coverage, "quantization": quantization}
    scores = {name: {m: metrics(rows, m) for m in models} for name, rows in groups.items()}
    for model in models:
        scores["complete_nll"][model]["mre_pct"] = 100 * sum(abs(r[model]-r["observed"])/r["observed"] for r in points) / len(points)
    assert [len(groups[k]) for k in groups] == [50, 49, 9, 40]
    return {"schema": "frozen32b-components-v1", "n_train": evidence["n_train"],
            "n_docs": evidence["n_docs"], "prompt_tokens": evidence["prompt_tokens"],
            "targets_per_document": evidence["targets"], "full": full,
            "full_signed_errors": {m: full[m] - full["observed"] for m in models},
            "scores": scores, "penalty_points": penalty,
            "penalty_by_bit": {str(b): {m: metrics([r for r in penalty if r["bits"] == b], m)
                                        for m in models} for b in (2, 3, 4, 8, 16)},
            "quantization_by_bit": {str(b): {m: metrics([r for r in quantization if r["bits"] == b], m)
                                             for m in models} for b in (2, 3, 4, 8)},
            "quantization_rmse_reduction_vs_copy": 1 - scores["quantization"]["width_aware"]["rmse"] / scores["quantization"]["copy14b"]["rmse"] if reference is not None else None,
            "penalty_rmse_reduction": 1 - scores["compression_penalty"]["width_aware"]["rmse"]
            / scores["compression_penalty"]["uncoupled"]["rmse"],
            "method": "Subtract each forecast's own Full BF16 prediction; observed contrasts use measured Full. Original four-decimal predictions remain fixed.",
            "operations": "Stored-scalar arithmetic only; no model evaluation, fitting, resampling or new budget sweep."}

def rank_configurations(candidates):
    """Sort the existing measured byte charges; introduce no new budget grid."""
    candidates = sorted(candidates, key=lambda r: r["bytes"])
    models = (*MODELS, "copy14b", "hybrid14b") if "copy14b" in candidates[0] else MODELS
    records = []
    for candidate in candidates:
        feasible = [r for r in candidates if r["bytes"] <= candidate["bytes"]]
        choices = {key: min(feasible, key=lambda r: (r[key], r["bytes"], r["bits"], r["slots"]))
                   for key in ("observed", *models)}
        oracle = choices["observed"]
        record = dict(ceiling_bytes=candidate["bytes"], oracle=[oracle["slots"], oracle["bits"]])
        for model in models:
            selected = choices[model]
            record[model] = dict(selected=[selected["slots"], selected["bits"]],
                                 regret=selected["observed"] - oracle["observed"])
        records.append(record)
    scores = {}
    for model in models:
        regrets = [r[model]["regret"] for r in records]
        scores[model] = dict(n=len(records), exact=sum(r[model]["selected"] == r["oracle"] for r in records),
                             mean_regret=sum(regrets) / len(regrets), max_regret=max(regrets))
    return dict(candidates=candidates, records=records, scores=scores,
                tie_break="Predicted loss, encoded bytes, bitwidth, retained width.")

def fit_model_a(N, M, b, L, y):
    best = (1e9, None)
    for aN in np.linspace(0.10, 0.50, 17):
        for aM in np.linspace(0.10, 0.60, 21):
            for ab in np.linspace(0.50, 1.55, 22):
                ev = np.maximum(0.0, M ** (-aM) - L ** (-aM))
                X = np.c_[np.ones_like(N), N ** (-aN), ev, 2.0 ** (-2.0 * ab * b)]
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                if np.any(coef < 0):
                    continue
                mse = float(np.mean((X @ coef - y) ** 2))
                if mse < best[0]:
                    best = (mse, (coef, float(aN), float(aM), float(ab)))
    mse, (coef, aN, aM, ab) = best
    return {
        "L_inf": float(coef[0]), "A": float(coef[1]), "C": float(coef[2]), "Q": float(coef[3]),
        "alpha_N": aN, "alpha_M": aM, "alpha_b": ab,
        "r2_train": float(1.0 - mse / np.var(y)), "rmse_train": float(np.sqrt(mse)),
    }

def fit_model_b(N, M, b, L, kb, y):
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
        "L_inf": float(coef[0]), "A": float(coef[1]), "C": float(coef[2]), "Q": float(coef[3]),
        "alpha_N": aN, "alpha_M": aM, "gamma_kv": gkv, "gamma_Nb": gnb, "alpha_b": ab,
        "r2_train": float(1.0 - mse / np.var(y)), "rmse_train": float(np.sqrt(mse)),
    }

def main():
    data = Path(__file__).resolve().parents[1] / "data"
    evidence = json.loads((data / "frozen32b.json").read_text())
    surfaces = json.loads((data / "extended_surfaces.json").read_text())
    reference = next(s for s in surfaces if s["job"] == "v2_q14b_8k")
    report = summarize(evidence, reference)
    components = json.loads((data / "forecast_components.json").read_text())
    output = {key: report[key] for key in ("full_signed_errors", "scores", "penalty_rmse_reduction")}
    output["allocation"] = rank_configurations(components["allocation"]["candidates"])["scores"]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
