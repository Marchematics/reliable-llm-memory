"""Paired complete-session evaluation with exact prefill and bounded KV."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import struct
import time
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, forward_accepts, observation_scores,
    prefill_capture, prune_cache, select_indices,
)

KEYS = (
    "Alder", "Basil", "Cedar", "Dahlia", "Elm", "Flax", "Ginger", "Hazel",
    "Iris", "Juniper", "Kelp", "Laurel", "Maple", "Nettle", "Oak", "Pine",
    "Quartz", "Reed", "Sage", "Thyme", "Umber", "Violet", "Willow", "Yarrow",
    "Aster", "Birch", "Clover", "Drift", "Fennel", "Grove", "Holly", "Indigo",
)
QUERIES = (
    "What is the current code for {key}?",
    "Give the latest code for {key}.",
    "Read key {key} and return its current code.",
)
PROTOCOLS = ("reset", "continuous", "update")
EXTENSION_PROTOCOLS = (*PROTOCOLS, "update_writes_only")
SCHEMA = "qcc-session-horizon-v1"


@dataclass(frozen=True)
class Event:
    key: str
    variant: int
    target: str
    update_key: str | None
    new_value: str | None


def session(seed, count, horizon):
    rng = random.Random(seed)
    keys = rng.sample(KEYS, count)
    values = random.Random(seed ^ 0x4263FBC).sample(range(100, 1000), 900)
    initial = dict(zip(keys, map(str, values)))
    current = dict(initial)
    first = rng.sample(keys, count)
    out = []
    for i in range(horizon):
        key = first[i] if i < count else rng.choice(keys)
        variant = rng.randrange(len(QUERIES))
        update_key = keys[((i - count) // 2) % count] if i >= count and (i - count) % 2 == 0 else None
        new = str(values[count + i]) if update_key is not None else None
        if update_key is not None:
            current[update_key] = new
        out.append(Event(key, variant, current[key], update_key, new))
    return initial, out


def session_for_args(seed, args):
    initial, events = session(seed, args.records, args.horizon)
    if args.census:
        events = [Event(key, variant, value, None, None)
                  for key, value in sorted(initial.items()) for variant in range(len(QUERIES))]
    return initial, events


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def document(tokenizer, initial, size, seed, reveal, placement, distractor):
    rng = random.Random(seed ^ 0x5AEA12)
    first = encode(tokenizer, "Registry reference. ENTRY lines assign three-digit codes. "
                              "Use the latest ENTRY for each key. NOTE lines are unrelated.\n")
    if tokenizer.bos_token_id is not None:
        first.insert(0, tokenizer.bos_token_id)
    known = encode(tokenizer, "\nPotential read keys: " + ", ".join(sorted(initial)) + ".\n")
    blind = encode(tokenizer, "\nRegistry reference ends.\n")
    suffix_size = max(len(known), len(blind))
    suffix = known if reveal == "known" else blind
    filler = encode(tokenizer, " Moss")
    neutral = [
        encode(tokenizer, f"\nNOTE: Survey {i} followed a hillside path past a {word} marker.\n")
        for i, word in enumerate(("blue", "red", "green", "grey", "white", "black", "yellow"))
    ]
    if distractor == "similar":
        neutral += [
            encode(tokenizer, f"\nNOTE: Archived sample for {key} Branch held code {rng.randrange(100,1000)}.\n")
            for key in initial
        ]

    def pad(n, part):
        local = random.Random(seed ^ 0x5AEA12 ^ part)
        out = []
        while len(out) < n:
            seq = local.choice(neutral)
            remain = n - len(out)
            if len(seq) > remain:
                out.extend((filler * (remain // len(filler) + 1))[:remain])
                break
            out.extend(seq)
        return out

    span = min(2048, size - len(first) - suffix_size - 32)
    if span < len(initial) * 32:
        raise ValueError("document too short for spaced records")
    lo = size - suffix_size - span if placement == "tail" else len(first) + 16
    body = list(first)
    gold = {}
    items = list(initial.items())
    rng.shuffle(items)
    for index, (key, value) in enumerate(items):
        location = lo + (index * span // len(items))
        body.extend(pad(location - len(body), 100 + index))
        record = encode(tokenizer, f"\nENTRY: {key} = {value}.\n")
        gold[key] = list(range(len(body), len(body) + len(record)))
        body.extend(record)
    body.extend(pad(size - suffix_size - len(body), 200))
    body.extend(pad(suffix_size - len(suffix), 201))
    body.extend(suffix)
    if len(body) != size:
        raise ValueError("document length mismatch")
    return body, gold


def input_hash(ids, initial, events):
    packed = struct.pack(f"<{len(ids)}I", *ids)
    rest = json.dumps([initial, [vars(event) for event in events]], sort_keys=True).encode()
    return hashlib.sha256(packed + rest).hexdigest()


def discovered_positions(tokenizer, ids, disclosed_keys):
    per_key = []
    for key in sorted(disclosed_keys):
        cue = encode(tokenizer, " " + key)
        offsets = (0, 1, 2, 3, 4, 5, -1, -2, 6, 7, 8, 9, -3, -4, 10, 11)
        starts = [i for i, k in enumerate(ids)
                  if k == cue[0] and ids[i:i + len(cue)] == cue]
        per_key.append([i + off for off in offsets for i in starts if 0 <= i + off < len(ids)])
    return interleave(per_key)


def interleave(rows):
    seen = set()
    ordered = []
    for i in range(max(map(len, rows), default=0)):
        for row in rows:
            if i < len(row) and row[i] not in seen:
                seen.add(row[i])
                ordered.append(row[i])
    return ordered


def transient(static):
    cache = DynamicCache()
    for i, layer in enumerate(static.layers):
        cache.update(layer.keys, layer.values, i)
    return cache


def state_bytes(cache):
    sizes = {}
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            store = tensor.untyped_storage()
            sizes[store.data_ptr()] = store.nbytes()
    return sum(sizes.values()) + 8


def keep_recent(cache, fixed, tail):
    width = cache.get_seq_length()
    if width - fixed <= tail:
        return
    for layer in cache.layers:
        for name in ("keys", "values"):
            value = getattr(layer, name)
            if tail:
                retained = torch.cat((value[:, :, :fixed], value[:, :, -tail:]), dim=2)
            else:
                retained = value[:, :, :fixed].clone()
            setattr(layer, name, retained)


class Rollout:
    def __init__(self, model, static, length, cap):
        self.model = model
        self.cache = transient(static)
        self.position = length
        self.fixed = int(static.get_seq_length())
        self.cap = cap
        self.peak = state_bytes(self.cache)
        self.has_last_logits = forward_accepts(model, "logits_to_keep")

    def add(self, ids):
        n = len(ids)
        if not n:
            return None
        if self.cap:
            free = self.cap - self.fixed - n
            if free < 0:
                raise ValueError(f"append of {n} tokens exceeds rolling capacity at {self.cap=}")
            keep_recent(self.cache, self.fixed, free)
        width = self.cache.get_seq_length()
        storage = torch.arange(width, width + n, device="cuda")
        pos = storage + (self.position - width)
        kw = {}
        if self.has_last_logits:
            kw["logits_to_keep"] = 1
        out = self.model(
            torch.tensor([ids], device="cuda"), past_key_values=self.cache,
            attention_mask=torch.ones((1, width + n), device="cuda", dtype=torch.long),
            position_ids=pos[None], use_cache=True, **kw,
        )
        self.position += n
        self.peak = max(self.peak, state_bytes(self.cache))
        return out.logits[:, -1, :]

    def answer(self, tokenizer, question, eos, max_new):
        logits = self.add(question)
        generated = []
        for step in range(max_new):
            token = int(logits.argmax(dim=-1).item())
            generated.append(token)
            done = token in eos or "\n" in tokenizer.decode(generated).lstrip()
            logits = self.add([token])
            if done or step + 1 == max_new:
                break
        lines = tokenizer.decode(generated, skip_special_tokens=True).strip().splitlines()
        return (lines[0].strip() if lines else ""), len(generated)

    def discard_appended(self, inserted):
        """Forget a previously generated interaction while preserving absolute time."""
        width = self.cache.get_seq_length()
        retained = max(self.fixed, width - inserted)
        for layer in self.cache.layers:
            layer.keys = layer.keys[:, :, :retained].clone()
            layer.values = layer.values[:, :, :retained].clone()


def compile_state(full, scores, total, selector, key_cues, gold, cfg):
    archive = transient(full)
    width = total // 2
    anchors = gold if selector == "support" else key_cues[:width // 2]
    n = min(len(anchors), width)
    if n == width:
        idx = torch.tensor(sorted(anchors[:width]), device=scores[0].device, dtype=torch.long)
        indices = [idx.expand(layer.shape[0], -1) for layer in scores]
    else:
        cfg = replace(cfg, budget=width - n, lex_cap=n)
        indices = select_indices(scores, full, full.get_seq_length(), cfg, anchors=anchors)
    prune_cache(archive, indices)
    if archive.get_seq_length() != width:
        raise RuntimeError("archive width mismatch")
    return archive


def compile_control(full, scores, total, selector):
    from torch.nn.functional import avg_pool1d

    archive = transient(full)
    width = total // 2
    length = full.get_seq_length()
    device = full.layers[0].keys.device
    if selector == "recent":
        ids = torch.cat((torch.arange(4, device=device),
                         torch.arange(length - width + 4, length, device=device)))
        indices = [ids.expand(layer.keys.shape[1], -1) for layer in full.layers]
    elif selector == "snapkv_native":
        # Group-mean observation scores are computed against exact prefill.
        # Keep the final 32 positions and pool old scores at native KV heads.
        window = 32
        recent = torch.arange(length - window, length, device=device)
        indices = []
        for layer in scores:
            prefix = layer[:, :length - window]
            pooled = avg_pool1d(prefix[None], 5, stride=1, padding=2)[0]
            top = pooled.topk(width - window, dim=-1).indices
            indices.append(torch.cat((top, recent.expand(layer.shape[0], -1)), dim=-1).sort(dim=-1).values)
    else:
        raise ValueError(f"unsupported control: {selector}")
    prune_cache(archive, indices)
    return archive


def live_support_trajectory(model, tokenizer, full, length, capacity, spans,
                            examples, initial, eos, max_new, keep_prior=False, dual_index=False):
    """Annotated latest-record policy; no stored values or external history reads."""
    device = full.layers[0].keys.device
    prefix = 32
    positions = list(range(prefix))
    # Positions are unnecessary to decode rotary-encoded keys. This table
    # only locates the original span of a key when an overwrite invalidates it.
    index = torch.zeros((len(KEYS), 2), dtype=torch.int64, device="cpu")
    previous = torch.zeros_like(index) if dual_index else None
    for key, span in sorted(spans.items(), key=lambda item: item[1][0]):
        index[KEYS.index(key)] = torch.tensor([len(positions), len(span)])
        positions.extend(span)
    slots = torch.tensor(positions, dtype=torch.long, device=device)
    archive = transient(full)
    prune_cache(archive, [slots.expand(layer.keys.shape[1], -1) for layer in full.layers])
    r = Rollout(model, archive, length, None)
    table_bytes = index.untyped_storage().nbytes() * (2 if dual_index else 1)
    bytes_per_slot = (state_bytes(full) - 8) // length
    effective_slots = capacity - (table_bytes + bytes_per_slot - 1) // bytes_per_slot
    initial_bytes = state_bytes(archive) + table_bytes
    del archive

    def require(incoming):
        if r.cache.get_seq_length() + incoming > effective_slots:
            raise ValueError("budget cannot hold the annotated live records and the current interaction")

    def erase(start, size):
        for layer in r.cache.layers:
            for name in ("keys", "values"):
                v = getattr(layer, name)
                setattr(layer, name, torch.cat((v[:, :, :start], v[:, :, start + size:]), dim=2))
        index[index[:, 0] > start, 0] -= size
        if previous is not None:
            previous[previous[:, 0] > start, 0] -= size

    results, changed, positions = [], [], []
    writes = generated = inputs = 0
    for event in examples:
        if event.update_key is not None:
            k = KEYS.index(event.update_key)
            if keep_prior and int(previous[k, 1]) > 0:
                erase(*map(int, previous[k]))
            start, size = map(int, index[k])
            if size <= 0:
                raise ValueError(f"invalid or missing live key: {event.update_key}")
            if keep_prior:
                previous[k] = index[k]
            else:
                erase(start, size)
            start = r.cache.get_seq_length()
            update = encode(tokenizer, f"\nENTRY: {event.update_key} = {event.new_value}.\n")
            require(len(update))
            r.add(update)
            index[k] = torch.tensor([start, len(update)])
            writes += 1
            inputs += len(update)
        question = encode(tokenizer, "\nQ: " + QUERIES[event.variant].format(key=event.key) + " Code only.\nA:")
        positions.append(r.position)
        require(len(question) + max_new)
        r.fixed = r.cache.get_seq_length()
        ans, count = r.answer(tokenizer, question, eos, max_new)
        r.discard_appended(len(question) + count)
        match = re.fullmatch(r"(?:code\s*[:=]\s*)?(\d{3})\.?", ans, re.I)
        results.append(match is not None and match[1] == event.target)
        changed.append("1" if event.target != initial[event.key] else "0")
        generated += count
        inputs += len(question)
    return {
        "protocol": "update_writes_only", "outcomes": "".join("1" if x else "0" for x in results),
        "first_failure": next((i for i, x in enumerate(results, 1) if not x), None),
        "archive_bytes": initial_bytes, "peak_postcompile_bytes": r.peak + table_bytes,
        "auxiliary_index_bytes": table_bytes, "model_generated_tokens": generated,
        "appended_input_tokens": inputs, "max_question_position": max(positions),
        "overwrite_events": writes, "changed_target": "".join(changed),
    }


def trajectory(model, tokenizer, archive, length, capacity, protocol, examples, initial, eos, max_new,
               structured_writes=False):
    r = None if protocol == "reset" else Rollout(model, archive, length, capacity)
    peak = state_bytes(archive)
    results, exposed, generated, input_tokens, updates, positions = [], [], 0, 0, 0, []
    online = protocol in ("update", "update_writes_only")
    for event in examples:
        if protocol == "reset":
            r = Rollout(model, archive, length, capacity)
        if online and event.update_key is not None:
            statement = f"\nENTRY: {event.update_key} = {event.new_value}.\n"
            if structured_writes:
                statement = (f"\nRegistry update for {event.update_key}. "
                             f"Ignore earlier entries for {event.update_key}. "
                             f"ENTRY: {event.update_key} = {event.new_value}.\n")
            write = encode(tokenizer, statement)
            r.add(write)
            input_tokens += len(write)
            updates += 1
        question = encode(tokenizer, "\nQ: " + QUERIES[event.variant].format(key=event.key) + " Code only.\nA:")
        positions.append(r.position)
        ans, count = r.answer(tokenizer, question, eos, max_new)
        if protocol == "update_writes_only":
            r.discard_appended(len(question) + count)
        target = event.target if online else initial[event.key]
        match = re.fullmatch(r"(?:code\s*[:=]\s*)?(\d{3})\.?", ans, re.I)
        results.append(match is not None and match[1] == target)
        exposed.append("1" if target != initial[event.key] else "0")
        generated += count
        input_tokens += len(question)
        peak = max(peak, r.peak)
    return {
        "protocol": protocol, "outcomes": "".join("1" if x else "0" for x in results),
        "first_failure": next((i for i, x in enumerate(results, 1) if not x), None),
        "archive_bytes": state_bytes(archive), "peak_postcompile_bytes": peak,
        "model_generated_tokens": generated, "appended_input_tokens": input_tokens,
        "max_question_position": max(positions), "overwrite_events": updates,
        "changed_target": "".join(exposed),
    }


@torch.inference_mode()
def evaluate(model, tokenizer, args, seed, expected):
    initial, events = session_for_args(seed, args)
    ids, spans = document(tokenizer, initial, args.length, seed, args.reveal, args.placement, args.distractor)
    digest = input_hash(ids, initial, events)
    if digest != expected:
        raise RuntimeError(f"prepared input changed for session {seed}")
    tensor = torch.tensor([ids], device="cuda")
    eos_config = model.generation_config.eos_token_id
    eos = set(eos_config if isinstance(eos_config, list) else [eos_config])
    eos.add(tokenizer.eos_token_id)
    cfg = RetentionConfig(observation_window=32, fuse_blend=False, key_chunk=1024,
                          pool=7, dilate=9, scoring="last", lex_cap_auto=False)
    state = {"schema": SCHEMA, "session": seed, "input_sha256": digest, "arms": []}
    with fixed_rope_length(model, args.length):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        full, _, tail = prefill_capture(model, tensor, cfg.observation_window, args.chunk)
        state["prefill_seconds"] = time.monotonic() - t0
        prefill_bytes = state_bytes(full)
        slot_bytes = (prefill_bytes - 8) // args.length
        state["prefill_kv_bytes"] = prefill_bytes
        state["prefill_allocator_peak_bytes"] = torch.cuda.max_memory_allocated()
        scores = observation_scores(model, tail, full, args.length, cfg) if args.budgets or args.support else None
        snap = (observation_scores(model, tail, full, args.length, replace(cfg, scoring="mean"))
                if args.snapkv_native else None)
        del tail
        known = initial if args.reveal == "known" else {}
        cues = discovered_positions(tokenizer, ids, known)
        reference = interleave([spans[key] for key in sorted(spans)])
        for selector, widths in (("full", [None] if args.full else []),
                                 ("qcc", args.budgets), ("support", args.support),
                                 ("snapkv_native", args.snapkv_native), ("recent", args.recent)):
            for cap in widths:
                if cap is None:
                    archive = full
                elif selector in ("qcc", "support"):
                    archive = compile_state(full, scores, cap, selector, cues, reference, cfg)
                else:
                    archive = compile_control(full, snap, cap, selector)
                for mode in args.protocols:
                    t0 = time.monotonic()
                    result = trajectory(model, tokenizer, archive, args.length, cap, mode,
                                        events, initial, eos, args.max_new, args.structured_writes)
                    capacity_bytes = cap * slot_bytes + 8 if cap else None
                    if capacity_bytes is not None and result["peak_postcompile_bytes"] > capacity_bytes:
                        raise RuntimeError("state budget exceeded")
                    result.update(selector=selector, capacity_slots=cap, capacity_bytes=capacity_bytes,
                                  elapsed_seconds=time.monotonic() - t0)
                    state["arms"].append(result)
                del archive
        for policy, widths in (("live_support", args.live_support), ("live_keep_prior", args.live_keep_prior)):
            for cap in widths:
                t0 = time.monotonic()
                result = live_support_trajectory(model, tokenizer, full, args.length, cap, spans,
                                                 events, initial, eos, args.max_new,
                                                 keep_prior=(policy == "live_keep_prior"),
                                                 dual_index=bool(args.live_keep_prior))
                limit = cap * slot_bytes + 8
                if result["peak_postcompile_bytes"] > limit:
                    raise RuntimeError("live support state budget exceeded")
                result.update(selector=policy, capacity_slots=cap, capacity_bytes=limit,
                              elapsed_seconds=time.monotonic() - t0)
                state["arms"].append(result)
    return state


def append_json(path, item):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--records", type=int, choices=(4, 8, 16, 32), default=4)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--budgets", type=int, nargs="*", default=[64, 128, 256, 512, 1024, 2048])
    p.add_argument("--support", type=int, nargs="*", default=[])
    p.add_argument("--protocols", nargs="+", choices=EXTENSION_PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument("--snapkv-native", type=int, nargs="*", default=[])
    p.add_argument("--recent", type=int, nargs="*", default=[])
    p.add_argument("--live-support", type=int, nargs="*", default=[])
    p.add_argument("--live-keep-prior", type=int, nargs="*", default=[])
    p.add_argument("--structured-writes", action="store_true")
    p.add_argument("--census", action="store_true", help="One reset probe for each declared key and query form.")
    p.add_argument("--full", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--placement", choices=("tail", "early"), default="tail")
    p.add_argument("--reveal", choices=("known", "blind"), default="known")
    p.add_argument("--distractor", choices=("neutral", "similar"), default="neutral")
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--max-new", type=int, default=6)
    p.add_argument("--memory-fraction", type=float, default=0.50)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    grids = (args.budgets, args.support, args.snapkv_native, args.recent, args.live_support, args.live_keep_prior)
    if (not 1 <= args.horizon <= 900 - args.records or args.count < 1
            or args.chunk < 32 or args.max_new < 1 or not 0 < args.memory_fraction <= 1
            or any(len(set(grid)) != len(grid) for grid in grids)
            or any(b < 64 or b % 2 != 0 or b > 2 * args.length for grid in grids for b in grid)
            or not (any(grids) or args.full)
            or args.structured_writes and any(64 in grid for grid in grids)):
        p.error("invalid count, horizon, memory fraction, chunk or state budget")
    if args.census and (args.horizon != args.records * len(QUERIES) or args.protocols != ["reset"]):
        p.error("a census uses reset only and exactly three query forms for every distinct key")
    if (args.live_support or args.live_keep_prior) and (args.protocols != ["update_writes_only"] or args.structured_writes):
        p.error("live-support requires update_writes_only and the original overwrite format")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "rows.jsonl"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.prepare:
        if args.input_manifest.exists():
            raise FileExistsError(args.input_manifest)
        hashes = {}
        for seed in range(args.start, args.start + args.count):
            initial, events = session_for_args(seed, args)
            ids, _ = document(tokenizer, initial, args.length, seed, args.reveal, args.placement, args.distractor)
            hashes[str(seed)] = input_hash(ids, initial, events)
        tmp = args.input_manifest.with_suffix(".tmp")
        append_json(tmp, hashes)
        tmp.replace(args.input_manifest)
        return
    hashes = json.loads(args.input_manifest.read_text())
    if set(hashes) != {str(seed) for seed in range(args.start, args.start + args.count)}:
        p.error("input manifest does not match the requested session interval")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval().to("cuda")
    if forward_accepts(model, "cache_position"):
        p.error("requires a Transformers v5 causal LM without an explicit cache_position argument")
    append_json(args.out / "run.jsonl", {
        **vars(args), "out": str(args.out), "input_manifest": str(args.input_manifest),
        "schema": SCHEMA, "model_type": model.config.model_type,
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
    })
    for seed in range(args.start, args.start + args.count):
        result = evaluate(model, tokenizer, args, seed, hashes[str(seed)])
        append_json(path, result)
        print(f"session={seed} arms={len(result['arms'])}", flush=True)


if __name__ == "__main__":
    main()
