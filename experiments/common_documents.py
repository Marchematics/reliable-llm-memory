"""Shared document identities and atomic scalar records for remote evaluation."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path

DOMAINS = ("narrativeqa", "gov_report", "qasper", "hotpotqa")


def write_json_atomic(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def digest_file(path: Path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_ids(text, tokenizer, ctx_len, eval_len):
    need = ctx_len + eval_len
    if len(text) < 2*need:
        return None
    values = tokenizer.encode(text, add_special_tokens=False)
    if len(values) < need:
        return None
    if tokenizer.bos_token_id is not None and values[0] != tokenizer.bos_token_id:
        values = [tokenizer.bos_token_id, *values]
    return values[:need]


def token_digest(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def exclusions():
    path = Path(__file__).resolve().parents[1] / "data/new_documents/frozen/excluded_documents.json"
    data = json.loads(path.read_text())
    return {(row["domain"], row["doc_idx"]) for row in data["documents"]}


def load_selected(data_dir, tokenizer, manifest_path, ctx_len, eval_len):
    manifest = json.loads(Path(manifest_path).read_text())
    if (manifest["ctx_len"], manifest["eval_len"]) != (ctx_len, eval_len):
        raise ValueError("Document lengths differ from the declared protocol.")
    records = manifest["documents"]
    identities = [(x["domain"], x["doc_idx"]) for x in records]
    excluded = exclusions() | {(r["domain"],r["doc_idx"]) for r in manifest["excluded_source_identities"]}
    if len(set(identities)) != len(identities) or set(identities) & excluded:
        raise ValueError("Repeated or previously used source identities.")
    if len(records) != 16 or any(sum(x["domain"] == domain for x in records) != 4 for domain in DOMAINS):
        raise ValueError("Expected four unique new sources in each of four domains.")
    if len({r["context_sha256"] for r in records}) != 16 or len({r["token_prefix_sha256"] for r in records}) != 16:
        raise ValueError("Repeated context or token prefix in the new source manifest.")
    wanted = {(x["domain"], x["doc_idx"]): x for x in records}
    loaded = {}
    for domain in DOMAINS:
        source = Path(data_dir) / f"{domain}.jsonl"
        if digest_file(source) != manifest["source_file_sha256"][domain]:
            raise ValueError(f"Dataset bytes changed for {domain}.")
        with source.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                key = (domain, index)
                if key not in wanted:
                    continue
                text = json.loads(line).get("context", "")
                record = wanted[key]
                if hashlib.sha256(text.encode()).hexdigest() != record["context_sha256"]:
                    raise ValueError(f"Context changed for {key}.")
                values = token_ids(text, tokenizer, ctx_len, eval_len)
                if values is None or token_digest(values) != record["token_prefix_sha256"]:
                    raise ValueError(f"Tokenizer or token prefix changed for {key}.")
                targets = values[ctx_len:ctx_len+eval_len]
                loaded[key] = dict(domain=domain, doc_idx=index, ctx_ids=values[:ctx_len],
                                   eval_ids=targets, eval_bytes=max(1,len(tokenizer.decode(targets[1:],skip_special_tokens=True).encode())))
    if set(loaded) != set(identities):
        raise ValueError("The dataset is missing selected documents.")
    return [loaded[key] for key in identities]
