"""Request, the Trace base class and workload_hash."""

import hashlib
import json
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, replace

VOCAB = 100_000


def synth_ids(n, seed):
    """A different seed gives different routing."""
    a = 1103515245 * (seed + 1) + 12345
    return [((a + i * (2 * seed + 7)) % (VOCAB - 1)) + 1 for i in range(n)]


@dataclass
class Request:
    """None means absent from the line, which the hash treats differently from zero."""

    prompt_token_ids: list
    prompt_len: int
    order: int | None = None
    output_length: int | None = None
    output_token_ids: list | None = None
    arrival_ts: float | None = None
    session_id: object = None
    turn: int | None = None
    seed: int | None = None
    image_tokens: int | None = None
    source: str | None = None
    # Not in the replay schema; hashed only without token ids.
    messages: list | None = None
    # The tool schema an agent sent with its messages; not in the replay schema, hashed like messages.
    tools: list | None = None
    metadata: dict | None = None
    # vLLM's cache_salt field, set on a recycled play under workload.salt=cache_salt; not in the replay schema.
    cache_salt: str | None = None
    # The request's tool_choice and chat_template_kwargs fields, sent as they are; not in the replay schema.
    tool_choice: str | None = None
    chat_template_kwargs: dict | None = None

    @property
    def max_tokens(self):
        return self.output_length

    def to_dict(self):
        plain = replace(
            self, messages=None, tools=None, metadata=None, cache_salt=None, tool_choice=None, chat_template_kwargs=None
        )
        return {k: v for k, v in asdict(plain).items() if v is not None}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def messages_digest(messages, live_replies=False):
    """Everything sent. With live_replies the assistant content is left out, because the run writes the engine's
    replies there before later turns go out."""
    plain = [
        {k: v for k, v in m.items() if not (live_replies and m.get("role") == "assistant" and k == "content")}
        for m in messages
    ]
    return hashlib.sha256(json.dumps(plain, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def chat_fields(r) -> dict:
    """The tool_choice and chat_template_kwargs a request sends; empty when it sends neither, so a request without
    them hashes as it did before they existed."""
    out = {"tool_choice": r.tool_choice, "chat_template_kwargs": r.chat_template_kwargs}
    return {k: v for k, v in out.items() if v is not None}


def request_digest(r, live_replies=False):
    """Never generated tokens or timings."""
    messages = r.messages if isinstance(r, Request) else r.get("messages")
    tools = r.tools if isinstance(r, Request) else r.get("tools")
    fields = chat_fields(r) if isinstance(r, Request) else {}
    if isinstance(r, Request):
        r = r.to_dict()
    ids = r.get("prompt_token_ids") or []
    parts = [
        str(r.get("seed", "")),
        str(r.get("order", "")),
        f"{float(r.get('arrival_ts', 0.0)):.6f}",
        str(r.get("prompt_len", len(ids))),
        ",".join(map(str, ids)),
        str(r.get("output_length", "")),
        str(r.get("session_id", "")),
        str(r.get("turn", "")),
    ]
    if not ids and messages:
        parts.append(messages_digest(messages, live_replies))
    if not ids and tools:
        parts.append(hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    if fields:
        parts.append(hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def workload_hash(reqs, live_replies=False):
    """Independent of order."""
    digs = sorted(request_digest(r, live_replies) for r in reqs)
    h = hashlib.sha256()
    h.update(str(len(digs)).encode())
    for d in digs:
        h.update(b"\n")
        h.update(d.encode())
    return h.hexdigest()[:16]


class Trace(ABC):
    """supports_spec: requests carry real assistant tokens to score acceptance against."""

    supports_spec: bool = False
    # True when the run splices the engine's replies into later turns, so assistant content is not part of
    # what the trace sends.
    live_replies: bool = False
    # The replayed file against its manifest (runner.manifest_check); None for a trace from no profile file.
    manifest: dict | None = None
    # The replayed file's sha256, the one data/MANIFEST.json lists; None when the source is not a file.
    file_sha256: str | None = None

    @abstractmethod
    def requests(self) -> list[Request]:
        """Every request, in submission order."""

    @abstractmethod
    def source_meta(self) -> dict:
        """Provenance for the results file: path, reader, sources."""

    def workload_hash(self) -> str:
        return workload_hash(self.requests(), self.live_replies)

    def warmup_requests(self, n) -> list[Request]:
        """The trace's own, cycled."""
        reqs = self.requests()
        return [reqs[i % len(reqs)] for i in range(n)] if reqs else []


class DrawnTrace(Trace):
    """draw() takes `warmup` draws, then `num_requests` draws."""

    rewinds = False

    def __init__(self):
        self._warmup, self._requests, self.profile = [], [], None

    @abstractmethod
    def get_next_request(self) -> Request:
        """The next request; the source wraps around at its end."""

    def reset(self):
        """Only sources that rewind override it."""

    def draw(self, num_requests, warmup=0, profile=None):
        self.profile = profile
        if profile is not None and profile.file_path and os.path.isfile(profile.file_path):
            self.file_sha256 = sha256_file(profile.file_path)
        self._warmup = [replace(self.get_next_request(), order=i) for i in range(warmup)]
        if warmup and self.rewinds:
            self.reset()
        self._requests = [replace(self.get_next_request(), order=i) for i in range(num_requests)]
        return self

    def requests(self):
        return self._requests

    def warmup_requests(self, n):
        return self._warmup[:n]

    def source_meta(self):
        p = self.profile
        meta = {"profile": p.name, "dataset": p.dataset, "path": p.file_path} if p else {"reader": type(self).__name__}
        return {**meta, "file_sha256": self.file_sha256, "reqs": len(self._requests)}
