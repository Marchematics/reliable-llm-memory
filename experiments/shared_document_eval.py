"""Question-blind multi-question evaluation on shared LongBench documents."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from shared_runtime import Arm, Journal, assert_complete, digest, evaluate, frozen_json, load, tokenizer_for
from longmemeval_budget_eval import f1_score, norm_text
from run import encode

TRAILER = "\n\nDocument ends. Answer each upcoming question concisely using only the document above.\n"
EXPECTED = {
    "narrativeqa": [19, 13, 12, 12, 11, 11, 11, 11, 11, 10, 10, 9, 9, 9, 8, 8, 8, 7, 6, 5],
    "qasper": [3] * 9 + [2] * 34,
}
MODES = ("reset", "continuous")


def groups(path, task):
    docs = defaultdict(list)
    for index, line in enumerate(path.read_text().splitlines()):
        r = json.loads(line)
        q_id = r.get("_id", str(index))
        docs[r["context"]].append((q_id, r["input"], r["answers"]))
    docs = [(c, questions) for c, questions in docs.items() if len(questions) >= 2]
    sizes = sorted((len(q) for _, q in docs), reverse=True)
    if sizes != EXPECTED[task] or len({qid for _, qs in docs for qid, _, _ in qs}) != sum(sizes):
        raise RuntimeError(f"{task}: shared-document cohort differs from the frozen plan: {sizes}")
    return docs


def prepare(tokenizer, context, questions, task, trailer):
    ids = encode(tokenizer, context) + trailer
    if len(ids) > 8192:
        ids = ids[:4096] + ids[-4096:]
    bos = tokenizer.bos_token_id
    if bos is not None and ids[0] != bos:
        # Preserve the entire fixed trailer after reserving one slot for BOS.
        ids = [bos] + (ids[:4095] + ids[-4096:] if len(ids) == 8192 else ids)
    qid, qtext, gold = zip(*questions)
    query = [encode(tokenizer, "\nQ: " + q + "\nA:") for q in qtext]
    d_id = hashlib.sha256(context.encode()).hexdigest()
    return d_id, ids, query, gold, {
        "dataset": task, "document_id": d_id, "question_ids": list(qid), "horizon": len(qid),
        "input_sha256": digest((ids, list(zip(qid, query, gold)))),
        "preprocess": "8192-head-tail-including-bos-trailer",
    }


def score(answers, gold):
    f1, sub = [], []
    for answer, targets in zip(answers, gold, strict=True):
        line = answer.split("\n", 1)[0].strip()
        f1.append(max(f1_score(line, g) for g in targets))
        text = norm_text(line)
        sub.append(int(any(g and g in text for g in map(norm_text, targets))))
    return {"answers": answers, "f1": f1, "substring": sub,
            "outcomes": "".join("1" if max(f, s) >= .30 else "0" for f, s in zip(f1, sub))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=EXPECTED, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    docs = groups(args.data / (args.task + ".jsonl"), args.task)
    # Exercise the longest session first in smoke and full without changing
    # document-internal question order; manifest records the dataset order.
    token = tokenizer_for(args.model)
    trailer = encode(token, TRAILER)
    cooked = [prepare(token, c, q, args.task, trailer) for c, q in docs]
    if args.smoke:
        cooked = [max(cooked, key=lambda r: (len(r[1]), len(r[2])))]
    specs = [(arm, protocol) for arm in (
        Arm("full", None, None),
        *(Arm("snapkv", m // 2, m // 2) for m in (512, 1024, 2048, 4096)),
        *(Arm("snapkv", m * 128 // 130, m // 2, 8) for m in (1024, 2048)),
    ) for protocol in MODES]
    for _, _, qs, _, inp in cooked:
        inp["model"] = args.model.name
        if any(len(q) + 32 > 256 for q in qs):
            raise ValueError("a query does not fit the smallest planned history cap")
    args.out.mkdir(parents=True, exist_ok=True)
    frozen_json(args.out / "inputs.json", {
        "documents": [{**r[-1], "prompt_length": len(r[1])} for r in cooked],
        "arms": [{"label": a.label, "protocol": m} for a, m in specs],
        "trailer": TRAILER, "trailer_tokens": len(trailer), "max_new_tokens": 32,
    })
    if args.prepare:
        return
    journal = Journal(args.out)
    model = load(args.model)
    for d_id, ids, qs, gold, inp in cooked:
        evaluate(model, token, journal, d_id, ids, qs, inp, specs,
                 lambda answers: score(answers, gold), 32, obs_window=len(trailer),
                 mass_tail=len(trailer), whole_turns=True)
    assert_complete(journal, (f"{d}/{a.label}/{m}" for d, *_ in cooked for a, m in specs))


if __name__ == "__main__":
    main()
