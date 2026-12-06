"""Freeze existing laws and smaller-checkpoint transfer curves before the new 32B evaluation."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from large_source_documents import write_json_atomic

ROOT = Path(__file__).resolve().parents[1] / "data/large_checkpoints"


def main():
    if platform.system() == "Darwin":
        raise RuntimeError("Experiment preparation runs on the experiment server.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--smaller", type=Path, required=True)
    parser.add_argument("--future-result-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.future_result_dir.exists():
        raise FileExistsError("Freeze comparisons before creating the new 32B result directory.")
    summary = json.loads((args.smaller / "summary.json").read_text())
    metadata = json.loads((args.smaller / "run_metadata.json").read_text())
    document_hash = hashlib.sha256(args.documents.read_bytes()).hexdigest()
    if metadata["role"] != "14b" or metadata["documents_sha256"] != document_hash:
        raise ValueError("Smaller-checkpoint measurement used a different source manifest.")
    if summary.get("n_docs") != 28 or summary.get("native_full_checks_passed") != 28:
        raise ValueError("Complete the 14B measurement and native Full controls before freezing comparisons.")
    manifest = json.loads(args.documents.read_text())
    expected_ids = {(r["domain"],r["doc_idx"]) for r in manifest["documents"]}
    rows = [json.loads(line) for line in (args.smaller / "rows.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != 28 or {(r["domain"],r["doc_idx"]) for r in rows} != expected_ids:
        raise ValueError("Smaller-checkpoint source rows differ from the declaration.")
    checks = [json.loads(line) for line in (args.smaller / "native_full_checks.jsonl").read_text().splitlines() if line.strip()]
    if len(checks) != 28 or not all(r["pass"] for r in checks):
        raise ValueError("Native Full controls are incomplete or failed.")
    original = json.loads((ROOT / "frozen/original_predictions32b.json").read_text())
    prior = json.loads((ROOT / "frozen/prior14b_curve.json").read_text())
    older_curve = {(r["slots"],r["bits"]):r["mean_nll"] for r in prior["arms"]}
    matched_curve = {(r["slots"],r["bits"]):r["mean_nll"] for r in summary["arms"] if r["selector"] == "snapkv"}
    keys = {(r["slots"],r["bits"]) for r in original["points"]}
    if len(keys) != 50 or set(older_curve) != keys or set(matched_curve) != keys:
        raise ValueError("Expected the same fifty width/precision configurations.")
    full = (8192,16)
    predicted_full = next(r["width_aware"] for r in original["points"] if (r["slots"],r["bits"]) == full)
    predictions = []
    for point in original["points"]:
        key = point["slots"], point["bits"]
        predictions.append(dict(point,copy14b_prior=older_curve[key],
                                hybrid14b_prior=predicted_full+older_curve[key]-older_curve[full],
                                copy14b_matched=matched_curve[key],
                                hybrid14b_matched=predicted_full+matched_curve[key]-matched_curve[full]))
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(),target_model="Qwen/Qwen2.5-32B-Instruct",context_tokens=8192,target_tokens=255,
                  documents_sha256=document_hash,smaller_summary_sha256=hashlib.sha256((args.smaller/"summary.json").read_bytes()).hexdigest(),
                  target_outcomes_used=False,refitting=False,
                  baseline_information={"prior":"Published smaller-model cohort and original frozen laws.",
                                        "matched":"Additional 14B measurements on the new shared source documents; no new 32B outcomes."},
                  points=predictions)
    write_json_atomic(args.out,result)
    print(f"Frozen six prediction variants for fifty 32B configurations: {args.out}")


if __name__ == "__main__":
    main()
