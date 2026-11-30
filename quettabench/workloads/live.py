"""Recorded traces (replay JSONL, Mooncake), real-text sources and the profile registry."""

import dataclasses
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from .base import DrawnTrace, Request, Trace, sha256_file, synth_ids

BLOCK_SIZE = 512

# Avoids low special token ids and stays under small vocabs.
TOKEN_ID_LOW = 1000
TOKEN_ID_HIGH = 20000


@dataclass(frozen=True)
class MooncakeRecord:
    index: int
    input_length: int
    output_length: int | None
    hash_ids: tuple[int, ...]
    timestamp: float | None = None  # ms, as the trace writes it


def jsonl_rows(path):
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{i + 1}: {e.msg}") from None
                yield i, row


def mooncake_record(row, index):
    """output_length, hash_ids and timestamp may be absent."""
    out, ts = row.get("output_length"), row.get("timestamp")
    return MooncakeRecord(
        index=index,
        input_length=int(row["input_length"]),
        output_length=None if out is None else int(out),
        hash_ids=tuple(int(h) for h in row.get("hash_ids") or ()),
        timestamp=None if ts is None else float(ts),
    )


def parse_mooncake_trace(path, limit=0):
    records = []
    for i, row in jsonl_rows(path):
        rec = mooncake_record(row, i)
        if rec.output_length is None:
            raise ValueError(f"{path}:{i + 1}: Mooncake line needs output_length")
        records.append(rec)
        if limit and len(records) >= limit:
            break
    if not records:
        raise ValueError(f"No records parsed from {path}")
    return records


def expand_block(hash_id, seed):
    rng = random.Random(f"{seed}:{hash_id}")
    return [rng.randrange(TOKEN_ID_LOW, TOKEN_ID_HIGH) for _ in range(BLOCK_SIZE)]


def fill_tail(record_index, length, seed):
    rng = random.Random(f"{seed}:tail:{record_index}")
    return [rng.randrange(TOKEN_ID_LOW, TOKEN_ID_HIGH) for _ in range(length)]


def mooncake_prompt_ids(record, seed=42, block_cache=None):
    """No hash_ids gives synth_ids(input_length, line index)."""
    if not record.hash_ids:
        return synth_ids(record.input_length, record.index)
    tokens: list[int] = []
    for hash_id in record.hash_ids:
        if len(tokens) >= record.input_length:
            break
        if block_cache is None:
            block = expand_block(hash_id, seed)
        else:
            block = block_cache.get(hash_id)
            if block is None:
                block = block_cache[hash_id] = expand_block(hash_id, seed)
        tokens.extend(block)
    if len(tokens) < record.input_length:
        tokens.extend(fill_tail(record.index, record.input_length - len(tokens), seed))
    return tokens[: record.input_length]


def _carry_meta(req, row):
    """Mooncake timestamp is ms."""
    if row.get("arrival_ts") is not None:
        req.arrival_ts = float(row["arrival_ts"])
    elif row.get("timestamp") is not None:
        req.arrival_ts = float(row["timestamp"]) / 1e3
    for k in ("session_id", "turn", "image_tokens", "seed", "source"):
        if row.get(k) is not None:
            setattr(req, k, row[k])
    return req


def _mooncake_request(row, index, seed, block_cache):
    """Keeps its own output_length, even 0."""
    rec = mooncake_record(row, index)
    ids = mooncake_prompt_ids(rec, seed, block_cache)
    req = Request(ids, rec.input_length, order=index, output_length=rec.output_length)
    return _carry_meta(req, row)


def _line_request(row, index, seed, block_cache, require_token_ids):
    """order is the line index, a hash input."""
    if not isinstance(row, dict):
        raise ValueError("not a request: a jsonl trace row is a JSON object")
    for key in ("prompt_token_ids", "output_token_ids"):
        ids = row.get(key)
        if ids is not None and (not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids)):
            raise ValueError(f"invalid {key}: expected a list of nonnegative token IDs")
    for key in ("prompt_len", "input_length", "output_length"):
        value = row.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"invalid {key}: expected a nonnegative integer")
    if require_token_ids and not row.get("prompt_token_ids"):
        raise ValueError("a trace grid needs recorded prompt_token_ids")
    if ids := row.get("prompt_token_ids"):
        req = Request(ids, len(ids), order=index, output_token_ids=row.get("output_token_ids") or None)
    elif length := row.get("prompt_len"):
        req = Request(synth_ids(length, index), length, order=index)
    elif row.get("input_length"):
        hashes = row.get("hash_ids")
        if hashes is not None and (not isinstance(hashes, list) or any(type(h) is not int for h in hashes)):
            raise ValueError("invalid hash_ids: expected a list of integer block hashes")
        return _mooncake_request(row, index, seed, block_cache)
    else:
        raise ValueError("need prompt_token_ids, prompt_len, or input_length")
    req.output_length = row.get("output_length")
    return _carry_meta(req, row)


class RealTrace(Trace):
    def __init__(self, requests, path, reader):
        if not requests:
            raise ValueError(f"{path}: no requests")
        self._requests = requests
        self.path = str(path)
        self.reader = reader
        self.supports_spec = any(r.output_token_ids for r in requests)
        if self.file_sha256 is None and os.path.isfile(self.path):
            self.file_sha256 = sha256_file(self.path)

    @classmethod
    def from_jsonl(cls, path, seed=42, require_token_ids=False):
        """seed only matters for Mooncake hash blocks; require_token_ids refuses a row whose ids would be synthetic."""
        cache: dict = {}
        reqs = []
        for i, row in jsonl_rows(path):
            try:
                reqs.append(_line_request(row, i, seed, cache, require_token_ids))
            except (TypeError, ValueError, OverflowError) as e:
                raise ValueError(f"{path}:{i + 1}: {e}") from None
        return cls(reqs, path, "jsonl")

    def requests(self):
        return self._requests

    def source_meta(self):
        return {
            "path": self.path,
            "file_sha256": self.file_sha256,
            "reader": self.reader,
            "reqs": len(self._requests),
            "sources": sorted({"?" if r.source is None else str(r.source) for r in self._requests}),
            "text_mode": "real" if self.supports_spec else "synthetic",
        }


class MooncakeTrace(DrawnTrace):
    rewinds = True

    def __init__(self, path, seed=42, limit=0):
        super().__init__()
        self.records = parse_mooncake_trace(path, limit)
        stamps = [r.timestamp for r in self.records if r.timestamp is not None]
        span = (
            max(stamps) - min(stamps) if stamps else 0
        )  # 0 has no pace; build_trace refuses such a wrap under arrival=trace.
        self.lap_ms = span + (span / (len(stamps) - 1) if len(stamps) > 1 else 0)
        self.seed = seed
        self._cursor = 0
        self._block_cache = {}

    def reset(self):
        self._cursor = 0

    def get_next_request(self):
        lap, i = divmod(self._cursor, len(self.records))
        record = self.records[i]
        self._cursor += 1
        ids = mooncake_prompt_ids(record, self.seed, self._block_cache)
        arrival = None if record.timestamp is None else (record.timestamp + lap * self.lap_ms) / 1e3
        return Request(
            ids,
            len(ids),
            output_length=record.output_length,
            arrival_ts=arrival,
            messages=[],
            metadata={
                "prompt_token_ids": ids,
                "request_index": record.index,
                "num_hash_blocks": len(record.hash_ids),
            },
        )


def reshuffled(samples, rng):
    """When used up they are refilled and reshuffled with rng."""
    available = list(samples)
    while True:
        if not available:
            available = list(samples)
            rng.shuffle(available)
        yield available.pop()


class SampledChatTrace(DrawnTrace):
    def __init__(self, samples, seed):
        super().__init__()
        self.samples = samples
        self._stream = reshuffled(samples, random.Random(seed))

    def draw(self, num_requests, warmup=0, profile=None):
        """Refuses more draws than rows: a repeated prompt hits the prefix cache its first send left."""
        if warmup + num_requests > len(self.samples):
            raise ValueError(
                f"{num_requests} requests and {warmup} warmup from {len(self.samples)} rows would repeat prompts; "
                f"ask for at most {len(self.samples) - warmup} requests"
            )
        return super().draw(num_requests, warmup, profile)

    def get_next_request(self):
        messages, max_tokens = next(self._stream)
        return Request([], 0, output_length=max_tokens, messages=messages, metadata={})


class PromptJsonlTrace(SampledChatTrace):
    """{"system", "user", "osl_tokens"}; osl_tokens is the max tokens."""

    def __init__(self, path, seed=42):
        samples = []
        for _, entry in jsonl_rows(path):
            messages = [{"role": "system", "content": entry["system"]}, {"role": "user", "content": entry["user"]}]
            samples.append((messages, entry["osl_tokens"]))
        random.Random(seed).shuffle(samples)
        super().__init__(samples, seed)


def est_tokens(text):
    """1.35 tokens per word."""
    return int(len(text.split()) * 1.35)


def load_sharegpt():
    import datasets as hf_datasets  # imported here: slow to load, only ShareGPT profiles need it

    return hf_datasets.load_dataset("Aeala/ShareGPT_Vicuna_unfiltered", split="train")


def prompt_token_count(tokenizer, messages):
    try:
        return len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))
    except Exception:
        text = "\n".join(str(message.get("content", "")) for message in messages)
        return len(tokenizer.encode(text, add_special_tokens=True))


def load_chat_tokenizer(name):
    """None without a name; raises if it fails to load."""
    if not name:
        return None
    from transformers import AutoTokenizer  # imported here: slow to load

    return AutoTokenizer.from_pretrained(name)


class ShareGPTTrace(SampledChatTrace):
    """Max tokens is the estimated reply length."""

    def __init__(
        self,
        num_prompts=1000,
        seed=42,
        system_prompt="You are a helpful assistant.",
        max_isl_tokens=8192,
        max_osl_tokens=2048,
        min_osl_tokens=50,
        max_total_tokens=None,
        context_safety_margin_tokens=0,
        tokenizer_name="",
    ):
        ds = load_sharegpt()
        tokenizer = load_chat_tokenizer(tokenizer_name) if max_total_tokens is not None else None
        samples = []
        for item in ds:
            convs = item["conversations"]
            if len(convs) < 2:
                continue
            user_msg = assistant_msg = None
            for turn in convs:
                if turn.get("from") == "human" and user_msg is None:
                    user_msg = turn.get("value", "")
                elif turn.get("from") == "gpt" and user_msg is not None:
                    assistant_msg = turn.get("value", "")
                    break
            if not user_msg or not assistant_msg:
                continue
            isl_est, osl_est = est_tokens(user_msg), est_tokens(assistant_msg)
            if isl_est > max_isl_tokens or osl_est > max_osl_tokens or osl_est < min_osl_tokens:
                continue
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            messages.append({"role": "user", "content": user_msg})
            if max_total_tokens is not None:
                prompt_tokens = prompt_token_count(tokenizer, messages) if tokenizer is not None else isl_est
                if prompt_tokens + osl_est + context_safety_margin_tokens > max_total_tokens:
                    continue
            samples.append((messages, osl_est))
            if len(samples) >= num_prompts * 3:
                break
        random.Random(seed).shuffle(samples)
        super().__init__(samples[:num_prompts], seed)


class SmokeTrace(DrawnTrace):
    def __init__(self, prompt="Say hello in one word."):
        super().__init__()
        self.prompt = prompt

    def get_next_request(self):
        return Request([], 0, output_length=20, messages=[{"role": "user", "content": self.prompt}], metadata={})


# An unknown key fails at import.
WORKLOADS = Path(__file__).resolve().parents[2] / "configs" / "workloads.yaml"


# Agent traces whose turns carry the output length the engine recorded.
TRAJECTORY_DATASETS = (
    "swebench-multi-turn",
    "terminalbench-multi-turn",
    "deepresearch-multi-turn",
    "agentx",
)


@dataclass
class WorkloadProfile:
    name: str
    isl_tokens: int
    osl_tokens: int
    dataset: str
    file_path: str = ""
    system_prompt: str = "You are a helpful assistant."
    mode: str = "single-turn"
    prefix_caching_required: bool = False  # server needs --enable-prefix-caching
    min_turns: int = 1
    max_turns: int = 1
    num_sessions: int | None = None  # None: every eligible session; a number is the same sample at every point
    active: bool = True  # False: runnable but hidden from default listings
    # Why the profile cannot run, until its file carries what is missing; empty when it can.
    refused: str = ""
    # AgentX only: a gap between request starts in a session longer than this is cut to it; None keeps them all.
    idle_gap_cap_s: float | None = None

    @property
    def recorded_lengths(self) -> bool:
        """Its turns carry recorded output lengths, which a replay reproduces exactly or fails the turn."""
        return self.dataset in TRAJECTORY_DATASETS


def load_profiles(path=WORKLOADS):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found: qbench reads configs/ beside its package, "
            "so install it from a checkout with pip install -e ."
        )
    keys = {f.name for f in dataclasses.fields(WorkloadProfile)} - {"name"}
    profiles = {}
    for name, data in yaml.safe_load(Path(path).read_text()).items():
        unknown = sorted(set(data) - keys)
        if unknown:
            raise ValueError(f"{path}: {name}: unknown profile key(s) {unknown}; allowed: {sorted(keys)}")
        try:
            profiles[name] = WorkloadProfile(name=name, **data)
        except TypeError as e:
            raise ValueError(f"{path}: {name}: {e}") from None
    return profiles


PROFILES: dict[str, WorkloadProfile] = load_profiles()


def active_profiles() -> list[str]:
    return sorted(name for name, p in PROFILES.items() if p.active)


def get_profile(name: str) -> WorkloadProfile:
    if name in PROFILES:
        return PROFILES[name]
    raise ValueError(f"Unknown profile '{name}'. Available: {active_profiles()} (inactive profiles are not listed)")
