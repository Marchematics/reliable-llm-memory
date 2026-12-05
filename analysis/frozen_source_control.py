"""Compare unchanged old-data forecasts on the exact eight calibration-test sources."""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path


import numpy as np
from matched_scale_controls import evaluate
from common_documents import write_json_atomic


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(); root = args.root
    frozen = json.loads((root / "gpu_inputs/frozen_predictions.json").read_text())
    rows = [json.loads(x) for x in (root / "gpu_verified/q3b/rows.jsonl").read_text().splitlines()]
    counts = {}; selected = []
    for row in rows:
        ordinal = counts.get(row["domain"], 0); counts[row["domain"]] = ordinal + 1
        if ordinal >= 2:
            selected.append(row)
    assert len(selected) == 8 and sorted(counts.values()) == [4, 4, 4, 4]
    spec = frozen["roles"]["q3b"]
    points = []
    for c in spec["configurations"]:
        arms = [next(a for a in row["arms"] if (a["slots"], a["bits"]) == (c["M"], c["b"])) for row in selected]
        points.append(dict(c, y=float(np.mean([a["nll"] for a in arms])), bytes=arms[0]["kv_bytes"]))
    write_json_atomic(args.out, dict(n_test_sources=8,
        test_identities=sorted((row["domain"], row["doc_idx"]) for row in selected),
        fitting=False, metrics=evaluate(points, spec["predictions"])))


if __name__ == "__main__":
    main()
