"""Frozen inputs, per-arm durable records, and single-device session execution."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_transformer.retention import (
    RetentionConfig, fixed_rope_length, forward_accepts, observation_scores, prefill_capture,
)
from quant_vs_select_eval import quantize_dequantize_int8
from run import Rollout, compile_control, compile_state, keep_recent, state_bytes, transient

LIMIT = 22 * (1 << 30)
CHUNK = 1024
CFG = RetentionConfig(observation_window=32, fuse_blend=False, key_chunk=1024,
                      pool=7, dilate=9, scoring="last", lex_cap_auto=False)


@dataclass(frozen=True)
class Arm:
    selector: str
    mp: int | None
    mh: int | None
    bits: int = 16

    @property
    def label(self):
        return "full_bf16" if self.mp is None else f"{self.selector}_{self.bits}b_p{self.mp}_h{self.mh}"

    def width(self, length):
        return length if self.mp is None else min(length, self.mp)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def frozen_json(path, value):
    """Write once; on resume verify that the same inputs were prepared."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"frozen input changed: {path}")
        return
    write_json(path, value)


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".tmp-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
            sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


class Journal:
    """Resume even after a torn final record; intermediate corruption is fatal."""
    def __init__(self, out):
        out.mkdir(parents=True, exist_ok=True)
        self.lock = (out / ".rows.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.stream = (out / "rows.jsonl").open("a+b")
        sync_dir(out)
        self.stream.seek(0)
        self.rows = {}
        while True:
            start = self.stream.tell()
            raw = self.stream.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                self.stream.truncate(start)
                self.stream.flush()
                os.fsync(self.stream.fileno())
                break
            row = json.loads(raw)
            key = row["row_id"]
            if key in self.rows:
                raise ValueError(f"duplicate row: {key}")
            self.rows[key] = row

    def append(self, row):
        key = row["row_id"]
        if key in self.rows:
            raise ValueError(f"duplicate row: {key}")
        self.stream.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.rows[key] = row


def tokenizer_for(model_path):
    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def load(model_path, memory_fraction=0.90):
    if (os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != os.environ.get("ACCEPT_GPU_UUID")
            or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")):
        raise RuntimeError("launch through the single-GPU gate")
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("exactly one RTX 4090 must be visible")
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval().to("cuda")
    if forward_accepts(model, "cache_position"):
        raise RuntimeError("requires Transformers v5")
    return model


def transfer(cache, device):
    copied = DynamicCache()
    for i, layer in enumerate(cache.layers):
        copied.update(layer.keys.to(device), layer.values.to(device), i)
    return copied


def synchronize():
    torch.cuda.synchronize()
    return time.monotonic()


def peak():
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if max(allocated, reserved) >= LIMIT:
        raise MemoryError(f"22 GiB smoke/runtime limit: allocated={allocated} reserved={reserved}")
    return allocated, reserved


def attention_mass(scores, end):
    # Same grouped-head last-query work as the saved LongBench M_tau probe.
    probs = [torch.softmax(layer[:, 4:end].float(), dim=-1).mean(0) for layer in scores]
    weights = torch.stack(probs).mean(0).double()
    ordered = (weights / weights.sum()).sort(descending=True).values.cumsum(0)
    return {str(t): min(ordered.numel(), int(torch.searchsorted(ordered, 1 - t)) + 1)
            for t in (0.1, 0.2, 0.3, 0.4, 0.5)}


def prefill(model, ids, arms, cues, obs_window=32, mass_tail=0):
    length = len(ids)
    archs = {}
    for arm in arms:
        if arm.width(length) < min(32, length) or arm.mh is not None and arm.mh <= 0:
            raise ValueError(f"invalid archive/history capacity {arm}")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = synchronize()
    tensor = torch.tensor([ids], device="cuda")
    full, _, tail = prefill_capture(model, tensor, obs_window, CHUNK)
    t1 = synchronize()
    prefill_alloc, prefill_reserved = peak()
    layer = full.layers[0].keys
    d, heads, layers = int(layer.shape[-1]), int(layer.shape[1]), len(full.layers)
    del layer
    b16, b8 = 4 * layers * heads * d, 2 * layers * heads * (d + 2)
    if state_bytes(full) != length * b16 + 8:
        raise RuntimeError("Full KV does not match its exact native-head BF16 charge")
    score_cfg = replace(CFG, observation_window=obs_window)
    score_t0 = synchronize()
    last = observation_scores(model, tail, full, length, score_cfg) if (
        mass_tail or any(a.selector == "qcc" for a in arms)) else None
    mean = observation_scores(model, tail, full, length, replace(score_cfg, scoring="mean")) if (
        any(a.selector == "snapkv" for a in arms)) else None
    mass = attention_mass(last, length - mass_tail) if mass_tail else {}
    del tail
    score_seconds = synchronize() - score_t0
    score_alloc, score_reserved = peak()
    for arm in arms:
        mp = arm.width(length)
        started = synchronize()
        if mp == length:
            a = transient(full)
        elif arm.selector == "qcc":
            a = compile_state(full, last, 2 * mp, "qcc", cues, [], score_cfg)
        elif arm.selector == "snapkv":
            a = compile_control(full, mean, 2 * mp, "snapkv_native")
        else:
            raise ValueError(arm)
        charged = quantize_dequantize_int8(a) if arm.bits == 8 else state_bytes(a)
        if charged != mp * (b8 if arm.bits == 8 else b16) + 8:
            raise RuntimeError(f"invalid encoded archive bytes for {arm}")
        if state_bytes(a) != mp * b16 + 8:
            raise RuntimeError("invalid reconstructed archive bytes")
        compile_seconds = synchronize() - started
        # Keep the caches across protocol arms, off GPU between rollouts, so
        # neither Full nor another arm contaminates a rollout allocator peak.
        archs[arm] = (transfer(a, "cpu"), charged, compile_seconds)
        del a
        peak()
    del full, last, mean, tensor
    return archs, mass, {
        "b16": b16, "b8": b8, "prefill_seconds": t1 - t0, "scoring_seconds": score_seconds,
        "prefill_allocator_peak_bytes": prefill_alloc, "prefill_reserved_peak_bytes": prefill_reserved,
        "prefill_scoring_peak_bytes": score_alloc, "prefill_scoring_reserved_peak_bytes": score_reserved,
    }


def check_row(row, expected):
    if row["input_sha256"] != expected["input_sha256"]:
        raise RuntimeError(f"input changed for {row['row_id']}")
    if row["encoded_peak_bytes"] != row["archive_bytes"] + row["history_peak_slots"] * row["b16"]:
        raise RuntimeError("encoded byte invariant failed")
    if row["peak_postcompile_bytes"] != 8 + row["peak_slots"] * row["b16"]:
        raise RuntimeError("reconstructed byte invariant failed")
    if row["peak_slots"] != row["prompt_slots"] + row["history_peak_slots"]:
        raise RuntimeError("slot invariant failed")
    if row["history_cap"] is not None and row["history_peak_slots"] > row["history_cap"]:
        raise RuntimeError("history cap exceeded")
    if max(row[field] for field in (
        "prefill_allocator_peak_bytes", "rollout_allocator_peak_bytes", "prefill_reserved_peak_bytes",
        "rollout_reserved_peak_bytes", "prefill_scoring_reserved_peak_bytes",
    )) >= LIMIT:
        raise RuntimeError("peak exceeds 22 GiB")


class TurnRollout(Rollout):
    """Evict complete prior turns without splitting the current question/answer."""

    def __init__(self, *args):
        super().__init__(*args)
        self.turns = deque()
        self.pending = 0

    def add(self, ids):
        if self.cap is not None:
            history = self.cache.get_seq_length() - self.fixed
            while self.fixed + history + len(ids) > self.cap:
                if not self.turns:
                    raise RuntimeError("current turn exceeds history capacity")
                history -= self.turns.popleft()
            keep_recent(self.cache, self.fixed, history)
        out = super().add(ids)
        self.pending += len(ids)
        return out

    def answer(self, tokenizer, question, eos, max_new):
        logits = self.add(question)
        generated = []
        for _ in range(max_new):
            token = int(logits.argmax(dim=-1).item())
            generated.append(token)
            done = token in eos or "\n" in tokenizer.decode(generated)
            logits = self.add([token])
            if done:
                break
        self.turns.append(self.pending)
        self.pending = 0
        text = tokenizer.decode(generated, skip_special_tokens=True)
        return text, len(generated)


def play(model, tokenizer, archive, length, arm, protocol, questions, max_new,
         real=None, filler=None, whole_turns=False):
    eos_config = model.generation_config.eos_token_id
    eos = set(eos_config if isinstance(eos_config, list) else [eos_config])
    eos.add(tokenizer.eos_token_id)
    mp = arm.width(length)
    cap = mp + arm.mh if arm.mh is not None else None
    rollout = TurnRollout if whole_turns else Rollout
    r = rollout(model, archive, length, cap)
    peak_bytes = r.peak
    answers, positions, turn_tokens, occupancy = [], [], [], []
    for i, q in enumerate(questions):
        if protocol in ("reset", "reset_advancing_pos"):
            r = rollout(model, archive, length, cap)
        if protocol == "reset_advancing_pos":
            r.position = real["query_positions"][i]
        if protocol == "continuous_placeholder":
            if (r.position != real["query_positions"][i]
                    or r.cache.get_seq_length() - mp != real["pre_query_history_slots"][i]):
                raise RuntimeError("placeholder positions or occupancy differ from continuous_real")
            previous = transient(r.cache)
        positions.append(r.position)
        occupancy.append(r.cache.get_seq_length() - mp)
        ans, count = r.answer(tokenizer, q, eos, max_new)
        answers.append(ans)
        turn_tokens.append(len(q) + count)
        peak_bytes = max(peak_bytes, r.peak)
        if protocol == "continuous_placeholder":
            total = real["turn_tokens"][i]
            # Roll back the actual generated turn. Replay precisely the real
            # turn's length in neutral tokens, at those exact rotary positions.
            r.cache = previous
            del previous
            r.position = positions[-1]
            neutral = (filler * ((total + len(filler) - 1) // len(filler)))[:total]
            r.add(neutral[:len(q)])
            for token in neutral[len(q):]:
                r.add([token])
            peak_bytes = max(peak_bytes, r.peak)
    return answers, peak_bytes, {
        "query_positions": positions, "turn_tokens": turn_tokens, "pre_query_history_slots": occupancy,
    }


@torch.inference_mode()
def evaluate(model, tokenizer, journal, session_id, ids, questions, inp, specs, score,
             max_new, cues=(), obs_window=32, mass_tail=0, filler=None, whole_turns=False):
    keys = {f"{session_id}/{arm.label}/{p}": (arm, p) for arm, p in specs}
    if len(keys) != len(specs):
        raise ValueError("duplicate arm")
    for key in keys.keys() & journal.rows.keys():
        check_row(journal.rows[key], inp)
    pending = {k: v for k, v in keys.items() if k not in journal.rows}
    if not pending:
        return
    length = len(ids)
    with fixed_rope_length(model, length):
        arms = list(dict.fromkeys(arm for arm, _ in pending.values()))
        archs, mass, pre = prefill(model, ids, arms, cues, obs_window, mass_tail)
        for key, (arm, protocol) in pending.items():
            real = None
            if protocol in ("reset_advancing_pos", "continuous_placeholder"):
                real = journal.rows[f"{session_id}/{arm.label}/continuous_real"]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            archive_cpu, charged, compile_seconds = archs[arm]
            archive = transfer(archive_cpu, "cuda")
            t0 = synchronize()
            answers, decoded, details = play(model, tokenizer, archive, length, arm, protocol,
                                            questions, max_new, real=real, filler=filler, whole_turns=whole_turns)
            elapsed = synchronize() - t0
            alloc, reserved = peak()
            del archive
            slots = (decoded - 8) // pre["b16"]
            mp = arm.width(length)
            row = {
                **inp, **pre, **details, "row_id": key, "session": session_id,
                "label": arm.label, "selector": arm.selector, "protocol": protocol,
                "archive_bits": arm.bits, "history_bits": 16, "prompt_length": length,
                "prompt_slots": mp, "history_cap": arm.mh, "peak_slots": slots, "history_peak_slots": slots - mp,
                "archive_bytes": charged, "peak_postcompile_bytes": decoded,
                "encoded_peak_bytes": charged + (slots - mp) * pre["b16"],
                "encoded_capacity_bytes": None if arm.mh is None else charged + arm.mh * pre["b16"],
                "compile_seconds": compile_seconds, "rollout_seconds": elapsed,
                "ms_per_query": elapsed * 1000 / len(questions),
                "rollout_allocator_peak_bytes": alloc, "rollout_reserved_peak_bytes": reserved,
                "M_tau": mass, "M_tau_excluded_prefix": 4 if mass else 0, "M_tau_excluded_tail": mass_tail,
                "max_new_tokens": max_new, "padding_factor": 1.0,
                **score(answers),
            }
            check_row(row, inp)
            journal.append(row)
    print(f"{session_id}: {len(keys)} arms, T={len(questions)}", flush=True)


def assert_complete(journal, expected_ids):
    if journal.rows.keys() != set(expected_ids):
        raise RuntimeError("completed journal differs from the planned row set")


def codes(answers, targets):
    matches = [re.fullmatch(r"(?:code\s*[:=]\s*)?(\d{3})\.?", text, re.I) for text in answers]
    return {"outcomes": "".join("1" if m is not None and m[1] == target else "0"
                                for m, target in zip(matches, targets, strict=True))}
