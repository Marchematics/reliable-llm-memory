"""Combine measured smaller-model context costs with frozen precision forecasts.

Read existing scalar measurements only. Run scientific analysis on the authorized
remote server; no model evaluation, coefficient fitting or parameter search.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compose(smaller, precision_curve, full_prediction, keys):
    """Use only smaller-model measurements and a fixed larger-model forecast."""
    index = {key: i for i, key in enumerate(keys)}
    full = index[(8192, 16)]
    anchors = np.array([index[(width, 16)] for width, _ in keys])
    context = smaller[anchors] - smaller[full]
    precision = precision_curve - precision_curve[anchors]
    return full_prediction + context + precision


def load_reference(path):
    spec = importlib.util.spec_from_file_location("frozen_large_transfer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference-analysis", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    reference = load_reference(args.reference_analysis)
    previous = json.loads(args.reference_report.read_text())
    inputs = json.loads((args.root / "analysis/inputs.json").read_text())
    for item in inputs:
        path = args.root / item["path"]
        assert path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]
    raw = args.root / "results_newdocs_20261206"
    documents = json.loads((raw / "documents.json").read_text())["documents"]
    frozen = json.loads((raw / "frozen_comparisons.json").read_text())["points"]
    keys = [(row["slots"], row["bits"]) for row in frozen]
    assert len(keys) == len(set(keys)) == 50
    identities = [(row["domain"], row["doc_idx"]) for row in documents]
    matrices, all_rows = {}, {}
    for role in ("14b", "32b"):
        rows = [json.loads(line) for line in (raw / role / "rows.jsonl").read_text().splitlines()]
        by_identity = {(row["domain"], row["doc_idx"]): row for row in rows}
        assert set(by_identity) == set(identities)
        all_rows[role] = by_identity
        matrices[role] = np.array([[{(arm["slots"], arm["bits"]): arm["nll"]
                                     for arm in by_identity[identity]["arms"]
                                     if arm["selector"] == "snapkv"}[key]
                                    for key in keys] for identity in identities])
    charges = []
    for key in keys:
        values = {arm["kv_bytes"] for row in all_rows["32b"].values() for arm in row["arms"]
                  if arm["selector"] == "snapkv" and (arm["slots"], arm["bits"]) == key}
        assert len(values) == 1
        charges.append(values.pop())
    groups = defaultdict(list)
    for i, row in enumerate(documents):
        groups[row["context_sha256"]].append(i)
    old_hashes = {r["context_sha256"] for r in previous["old_source_hashes"]}
    old_prefixes = {r["token_prefix_sha256"] for r in previous["old_source_hashes"]}
    unique = list(groups.values())
    new = [g for g in unique if documents[g[0]]["context_sha256"] not in old_hashes
           and documents[g[0]]["token_prefix_sha256"] not in old_prefixes]
    cohorts = dict(declared_rows=[[i] for i in range(28)], unique_sources=unique,
                   new_unique_sources=new)
    assert [len(g) for g in cohorts.values()] == [28, 26, 24]
    report = dict(schema="qcc-component-transfer-v1", retrospective=True,
                  context_tokens=8192, target_tokens=255, local_experiments=False,
                  predictor_inputs="14B scalar curve and frozen 32B forecasts only",
                  target_use="32B values used for scoring and paired uncertainty only",
                  fitting=False, reference_report_sha256=digest(args.reference_report),
                  reference_analysis_sha256=digest(args.reference_analysis),
                  input_files=inputs, cohorts={})
    full = keys.index((8192, 16))
    for name, members in cohorts.items():
        small = np.array([matrices["14b"][g].mean(axis=0) for g in members])
        large = np.array([matrices["32b"][g].mean(axis=0) for g in members])
        smaller = small.mean(axis=0)
        curves = reference.forecasts(frozen, smaller, keys, name != "declared_rows")
        base_scores = reference.evaluate(curves, large.mean(axis=0), keys, charges)
        # A byte-identical repeat of every previously reported metric is required.
        assert json.loads(json.dumps(base_scores)) == previous["cohorts"][name]["metrics"], name
        curves["composed_coupled"] = compose(smaller, curves["width_aware"], curves["width_aware"][full], keys)
        curves["composed_uncoupled"] = compose(smaller, curves["uncoupled"], curves["width_aware"][full], keys)
        scores = reference.evaluate(curves, large.mean(axis=0), keys, charges)
        result = dict(n_sources=len(members), metrics=scores,
                      source_ids=[{k: documents[g[0]][k] for k in ("domain", "doc_idx")} for g in members],
                      components={k: curves[k].tolist() for k in ("composed_coupled", "composed_uncoupled")})
        if name == "new_unique_sources":
            rng = np.random.default_rng(20261207)
            strata = [[i for i, g in enumerate(members) if documents[g[0]]["domain"] == domain]
                      for domain in sorted({row["domain"] for row in documents})]
            draws = {label: {"penalty_rmse_difference": [], "regret_difference_millinats": []}
                     for label in ("copy14b_matched", "composed_uncoupled")}
            for _ in range(1000):
                selected = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata if s])
                smean, target = small[selected].mean(axis=0), large[selected].mean(axis=0)
                c = {"composed_coupled": compose(smean, curves["width_aware"], curves["width_aware"][full], keys),
                     "composed_uncoupled": compose(smean, curves["uncoupled"], curves["width_aware"][full], keys),
                     "copy14b_matched": smean}
                evaluated = reference.evaluate(c, target, keys, charges)
                proposed = evaluated["composed_coupled"]
                for label, store in draws.items():
                    store["penalty_rmse_difference"].append(proposed["penalty"]["rmse"] - evaluated[label]["penalty"]["rmse"])
                    store["regret_difference_millinats"].append(proposed["budget"]["mean_regret_millinats"] - evaluated[label]["budget"]["mean_regret_millinats"])
            result["paired_bootstrap"] = dict(draws=1000, seed=20261207,
                unit="Distinct source text, stratified by domain; same draw at 14B and 32B",
                contrasts={label: {metric: np.quantile(values, [.025, .975]).tolist()
                                   for metric, values in store.items()} for label, store in draws.items()})
        report["cohorts"][name] = result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"primary": {k: {"penalty": v["penalty"], "quantization": v["quantization"],
                                     "budget": {j: x for j, x in v["budget"].items() if j != "choices"}}
                                   for k, v in report["cohorts"]["new_unique_sources"]["metrics"].items()},
                      "bootstrap": report["cohorts"]["new_unique_sources"]["paired_bootstrap"]}, indent=2))


if __name__ == "__main__":
    main()
