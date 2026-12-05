"""Retrospective corpus calibration: new 0.5B measurements, held-out 3B sources."""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path


import numpy as np
from scipy.optimize import lsq_linear
from common_documents import digest_file, write_json_atomic
from matched_scale_controls import design, evaluate, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(); root = args.root
    out = args.out or root / "corpus_transfer"
    if out.exists():
        raise FileExistsError(out)
    frozen = json.loads((root / "gpu_inputs/frozen_predictions.json").read_text())
    protocol = json.loads((root / "study.json").read_text())
    rows = {role: [json.loads(x) for x in (root / f"gpu_verified/{role}/rows.jsonl").read_text().splitlines()]
            for role in ("q05b", "q3b")}
    identities = lambda records: [(r["domain"], r["doc_idx"]) for r in records]
    assert identities(rows["q05b"]) == identities(rows["q3b"])
    assert len(rows["q05b"]) == 16
    configurations = frozen["roles"]["q3b"]["configurations"]
    matrices = {}
    for role in rows:
        matrices[role] = np.array([[{(a["slots"], a["bits"]): a["nll"] for a in row["arms"]}[(c["M"], c["b"])]
                                   for c in configurations] for row in rows[role]])
    source_points = frozen["roles"]["q05b"]["configurations"]
    target_points = configurations
    models = frozen["roles"]["q3b"]["models"]
    prepared = {}
    for name, model in models.items():
        x = design(source_points, model["parameters"], name)
        z = design(target_points, model["parameters"], name)
        amplitudes = np.array(model["amplitudes"])
        prepared[name] = dict(source_base=x[:, :2] @ amplitudes[:2],
                              target_base=z[:, :2] @ amplitudes[:2],
                              source_features=x[:, [0, 2, 3]], target_features=z[:, [0, 2, 3]])
    full = next(i for i, c in enumerate(configurations) if (c["M"], c["b"]) == (8192, 16))
    quant = [i for i, c in enumerate(configurations) if c["b"] < 16]
    indexed = {(c["M"], c["b"]): i for i, c in enumerate(configurations)}
    anchors = [indexed[(configurations[i]["M"], 16)] for i in quant]

    def calibrated_predictions(mean):
        predictions = {}; coefficients = {}
        for name, data in prepared.items():
            fit = lsq_linear(data["source_features"], mean - data["source_base"],
                             bounds=([-np.inf, 0, 0], [np.inf, np.inf, np.inf]), tol=1e-10)
            if not fit.success:
                raise RuntimeError(f"Calibration solver failed: {name}: {fit.message}")
            predictions[name] = data["target_base"] + data["target_features"] @ fit.x
            coefficients[name] = dict(corpus_offset=float(fit.x[0]), C=float(fit.x[1]), Q=float(fit.x[2]))
        predictions["copy_calibration_curve"] = mean
        predictions["hybrid_calibration_curve"] = predictions["coupled"][full] + mean - mean[full]
        return predictions, coefficients

    groups = [[i for i, row in enumerate(rows["q05b"]) if row["domain"] == domain] for domain in protocol["domains"]]
    assert all(len(group) == 4 for group in groups)
    result = dict(retrospective=True, target_refitting=False, exponents="previously frozen 3B-checkpoint holdout; no original 3B scale in training",
                  fitted_parameters_per_variant=3, parameter_constraints="unbounded corpus offset; nonnegative coverage and quantization amplitudes",
                  input_rows_sha256={r: digest_file(root / f"gpu_verified/{r}/rows.jsonl") for r in rows},
                  frozen_predictions_sha256=digest_file(root / "gpu_inputs/frozen_predictions.json"), bootstrap_draws=1000, seed=20261206, splits={})
    lines = ["# Small-model calibration on new documents", "", "Frozen exponents, common three-parameter calibration, 0.5B training and 3B evaluation.", ""]
    for split in ("held_out_sources", "shared_sources"):
        train_groups = [g[:2] if split == "held_out_sources" else g for g in groups]
        test_groups = [g[2:] if split == "held_out_sources" else g for g in groups]
        train_ids = np.concatenate(train_groups); test_ids = np.concatenate(test_groups)
        predictions, coefficients = calibrated_predictions(matrices["q05b"][train_ids].mean(axis=0))
        observed = matrices["q3b"][test_ids].mean(axis=0)
        charges = {(a["slots"], a["bits"]): a["kv_bytes"] for a in rows["q3b"][0]["arms"]}
        test = [dict(c, y=float(observed[i]), bytes=charges[(c["M"], c["b"])]) for i, c in enumerate(configurations)]
        scored = evaluate(test, {k: v.tolist() for k, v in predictions.items()})
        rng = np.random.default_rng(20261206); draws = {name: [] for name in predictions}
        for _ in range(1000):
            train = np.concatenate([rng.choice(g, len(g), replace=True) for g in train_groups])
            test_draw = train if split == "shared_sources" else np.concatenate([rng.choice(g, len(g), replace=True) for g in test_groups])
            pred, _ = calibrated_predictions(matrices["q05b"][train].mean(axis=0))
            mean = matrices["q3b"][test_draw].mean(axis=0)
            target = mean[quant] - mean[anchors]
            for name, values in pred.items():
                draws[name].append(metrics(target, values[quant] - values[anchors])["rmse"])
        result["splits"][split] = dict(n_calibration_sources=len(train_ids), n_test_sources=len(test_ids),
            calibration_identities=[identities(rows["q05b"])[i] for i in train_ids],
            test_identities=[identities(rows["q3b"])[i] for i in test_ids], coefficients=coefficients,
            predictions={k: v.tolist() for k, v in predictions.items()}, metrics=scored,
            quant_rmse_95ci={k: np.quantile(v, [.025,.975]).tolist() for k, v in draws.items()},
            coupled_minus_baseline_quant_rmse_95ci={k: np.quantile(np.array(draws["coupled"])-np.array(v), [.025,.975]).tolist()
                                                  for k, v in draws.items() if k != "coupled"})
        lines += [f"## {split}", "", "| Predictor | NLL RMSE | Compression RMSE | Quantization RMSE | Choices |", "|---|---:|---:|---:|---:|"]
        for name, value in scored.items():
            lines.append(f"| {name} | {value['complete_nll']['rmse']:.6f} | {value['compression_penalty']['rmse']:.6f} | {value['same_width_quantization']['rmse']:.6f} | {value['budget']['exact']}/{value['budget']['n']} |")
        lines += [""]
    out.mkdir()
    write_json_atomic(out / "summary.json", result)
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
