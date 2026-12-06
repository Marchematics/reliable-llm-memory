"""Verify returned scalars and compare frozen forecasts on unique source texts.

Run only on the authorized experiment server. No model inference or fitting.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform

import numpy as np

VARIANTS = ("uncoupled", "width_aware", "copy14b_prior", "hybrid14b_prior",
            "copy14b_matched", "hybrid14b_matched")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metric(pred, observed):
    residual = np.asarray(pred) - observed
    variance = np.sum((observed - np.mean(observed)) ** 2)
    return dict(n=len(observed), mae=float(np.mean(np.abs(residual))),
                rmse=float(np.sqrt(np.mean(residual ** 2))),
                r2=float(1 - np.sum(residual ** 2) / variance) if variance else None)


def responses(curve, keys):
    lookup = {key: index for index, key in enumerate(keys)}
    full = lookup[(8192, 16)]
    coverage = np.array([i for i, (m, b) in enumerate(keys) if b == 16 and m < 8192])
    compressed = np.array([i for i in range(len(keys)) if i != full])
    low = np.array([i for i, (m, b) in enumerate(keys) if b < 16])
    quant = curve[low] - curve[[lookup[(keys[i][0], 16)] for i in low]]
    return dict(nll=curve, context=curve[coverage] - curve[full],
                penalty=curve[compressed] - curve[full], quantization=quant)


def forecasts(frozen, smaller, keys, matched):
    curves = {name: np.array([row[name] for row in frozen]) for name in VARIANTS}
    if matched:
        index = keys.index((8192, 16))
        curves["copy14b_matched"] = smaller
        curves["hybrid14b_matched"] = curves["width_aware"][index] + smaller - smaller[index]
    return curves


def evaluate(curves, target, keys, charges):
    observed = responses(target, keys)
    result = {}
    for name, curve in curves.items():
        predictions = responses(curve, keys)
        result[name] = {label: metric(predictions[label], values) for label, values in observed.items()}
        result[name]["nll"]["mre_pct"] = float(100 * np.mean(np.abs(curve - target) / target))
        regrets, exact, selected = [], 0, []
        for ceiling in sorted(set(charges)):
            eligible = [i for i, charge in enumerate(charges) if charge <= ceiling]
            choice = min(eligible, key=lambda i: (curve[i], charges[i], keys[i][1], keys[i][0]))
            oracle = min(eligible, key=lambda i: (target[i], charges[i], keys[i][1], keys[i][0]))
            regrets.append(target[choice] - target[oracle])
            exact += choice == oracle
            selected.append(dict(bytes=int(ceiling), choice=keys[choice], oracle=keys[oracle]))
        result[name]["budget"] = dict(n=len(regrets), exact=exact,
            mean_regret_millinats=float(1000 * np.mean(regrets)),
            max_regret_millinats=float(1000 * np.max(regrets)), choices=selected)
        result[name]["quantization_by_bit"] = {}
        for b in (2, 3, 4, 8):
            positions = [i for i, (_, bit) in enumerate(keys) if bit == b]
            anchors = [keys.index((keys[i][0], 16)) for i in positions]
            result[name]["quantization_by_bit"][str(b)] = metric(
                curve[positions] - curve[anchors], target[positions] - target[anchors])
    return result


def main():
    if platform.system() != "Linux":
        raise RuntimeError("Scientific analysis runs on the remote experiment server.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    for row in json.loads((args.root / "analysis/inputs.json").read_text()):
        p = args.root / row["path"]
        assert p.stat().st_size == row["bytes"] and digest(p) == row["sha256"], row["path"]
    raw = args.root / "results_newdocs_20261206"
    manifest = json.loads((raw / "documents.json").read_text())
    frozen_record = json.loads((raw / "frozen_comparisons.json").read_text())
    frozen = frozen_record["points"]
    keys = [(row["slots"], row["bits"]) for row in frozen]
    assert len(keys) == len(set(keys)) == 50
    documents = manifest["documents"]
    ids = [(r["domain"], r["doc_idx"]) for r in documents]
    groups = defaultdict(list)
    for i, row in enumerate(documents):
        groups[row["context_sha256"]].append(i)
    excluded = {(r["domain"], r["doc_idx"]) for r in json.loads(
        (args.root / "frozen/excluded_documents.json").read_text())["documents"]}
    assert len(ids) == len(set(ids)) == 28 and not set(ids) & excluded
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def token_digest(text):
        values = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.bos_token_id is not None and values and values[0] != tokenizer.bos_token_id:
            values = [tokenizer.bos_token_id, *values]
        return hashlib.sha256(json.dumps(values[:8448], separators=(",", ":")).encode()).hexdigest()

    old_hashes, old_prefixes, old_rows = set(), set(), []
    wanted = {identity: documents[i] for i, identity in enumerate(ids)}
    for domain, expected in manifest["source_file_sha256"].items():
        source = args.data_dir / f"{domain}.jsonl"
        assert digest(source) == expected, domain
        with source.open() as stream:
            for i, line in enumerate(stream):
                identity = domain, i
                if identity not in excluded and identity not in wanted:
                    continue
                text = json.loads(line)["context"]
                context_hash = hashlib.sha256(text.encode()).hexdigest()
                prefix = token_digest(text)
                if identity in excluded:
                    old_hashes.add(context_hash)
                    old_prefixes.add(prefix)
                    old_rows.append(dict(domain=domain, doc_idx=i, context_sha256=context_hash,
                                         token_prefix_sha256=prefix))
                if identity in wanted:
                    assert context_hash == wanted[identity]["context_sha256"]
                    assert prefix == wanted[identity]["token_prefix_sha256"]
    rows, matrices, native = {}, {}, {}
    for role in ("14b", "32b"):
        assert (raw / role / "exit_status").read_text().strip() == "0"
        metadata = json.loads((raw / role / "run_metadata.json").read_text())
        assert metadata["documents_sha256"] == digest(raw / "documents.json")
        if role == "32b":
            assert metadata["frozen_predictions_sha256"] == digest(raw / "frozen_comparisons.json")
            assert frozen_record["created_utc"] < metadata["started_utc"]
        measurements = [json.loads(line) for line in (raw / role / "rows.jsonl").read_text().splitlines()]
        rows[role] = {(r["domain"], r["doc_idx"]): r for r in measurements}
        assert set(rows[role]) == set(ids)
        matrices[role] = np.array([[{(a["slots"], a["bits"]): a["nll"] for a in rows[role][identity]["arms"]
                                    if a["selector"] == "snapkv"}[key] for key in keys] for identity in ids])
        checks = [json.loads(line) for line in (raw / role / "native_full_checks.jsonl").read_text().splitlines()]
        native[role] = dict(n=len(checks), mean_abs_nll=float(np.mean([c["nll_absolute_difference"] for c in checks])),
            max_abs_nll=max(c["nll_absolute_difference"] for c in checks),
            mean_top1=float(np.mean([c["top1_agreement"] for c in checks])),
            min_top1=min(c["top1_agreement"] for c in checks), gate=metadata["native_gate"])
    charges = [next(a["kv_bytes"] for a in rows["32b"][ids[0]]["arms"]
                    if (a["slots"], a["bits"]) == key and a["selector"] == "snapkv") for key in keys]
    unique_groups = list(groups.values())
    new_groups = [g for g in unique_groups if documents[g[0]]["context_sha256"] not in old_hashes
                  and documents[g[0]]["token_prefix_sha256"] not in old_prefixes]
    definitions = dict(declared_rows=[[i] for i in range(28)], unique_sources=unique_groups,
                       new_unique_sources=new_groups)
    report = dict(schema="qcc-large-return-analysis-v1", frozen_created_utc=frozen_record["created_utc"],
        context_tokens=8192, target_tokens=255, variants=VARIANTS, native=native,
        old_source_hashes=old_rows,
        duplicate_groups=[[dict(domain=documents[i]["domain"], doc_idx=documents[i]["doc_idx"]) for i in g]
                          for g in unique_groups if len(g) > 1],
        old_source_overlap=[r for r in documents if r["context_sha256"] in old_hashes
                            or r["token_prefix_sha256"] in old_prefixes], cohorts={})
    for name, members in definitions.items():
        small = np.array([matrices["14b"][g].mean(axis=0) for g in members])
        large = np.array([matrices["32b"][g].mean(axis=0) for g in members])
        curves = forecasts(frozen, small.mean(axis=0), keys, name != "declared_rows")
        result = dict(n_sources=len(members), domain_counts={d: sum(documents[g[0]]["domain"] == d for g in members)
                      for d in manifest["source_file_sha256"]},
                      weighting="One weight per declared row" if name == "declared_rows" else "One weight per distinct text; average identical-row replicates first",
                      matched_curve="Original frozen 28-row mean" if name == "declared_rows" else "Same-source 14B mean from scalar rows; no target values",
                      metrics=evaluate(curves, large.mean(axis=0), keys, charges))
        report["cohorts"][name] = result
        if name == "new_unique_sources":
            rng = np.random.default_rng(20261206)
            strata = [[i for i, g in enumerate(members) if documents[g[0]]["domain"] == d]
                      for d in manifest["source_file_sha256"]]
            differences, ratios = [], []
            for _ in range(1000):
                selected = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata if s])
                target = responses(large[selected].mean(axis=0), keys)["quantization"]
                law = responses(curves["width_aware"], keys)["quantization"]
                copied = responses(small[selected].mean(axis=0), keys)["quantization"]
                law_rmse, copy_rmse = metric(law, target)["rmse"], metric(copied, target)["rmse"]
                differences.append(law_rmse - copy_rmse)
                ratios.append(copy_rmse / law_rmse)
            result["paired_bootstrap"] = dict(draws=1000, seed=20261206, unit="Distinct source text; same draw at 14B and 32B, within domain",
                coupled_minus_matched_rmse_ci95=np.quantile(differences, [.025, .975]).tolist(),
                matched_over_coupled_rmse_ci95=np.quantile(ratios, [.025, .975]).tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cohorts": {k: {"n_sources": v["n_sources"], "quantization": {m: r["quantization"] for m, r in v["metrics"].items()}}
                                 for k, v in report["cohorts"].items()}, "overlap": len(report["old_source_overlap"]), "native": native}, indent=2))


if __name__ == "__main__":
    main()
