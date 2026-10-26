"""AgentX traces: Claude Code sessions recorded as 64-token hash blocks, replayed as token-id prompts with their
subagents, timed as AIPerf's agentx scenario times them (dataset/loader/weka_trace.py)."""

import asyncio
import hashlib
import json

import numpy as np

from .base import Request
from .live import TOKEN_ID_HIGH, TOKEN_ID_LOW, fill_tail
from .sessions import LoadedSessionTrace, MultiTurnSession, Subagent, cut_subagents

# Tokens per hash block in the AgentX corpus (its rows say block_size 64).
BLOCK_TOKENS = 64

# splitmix64's constants: its finalizer turns a (scope, hash id) pair into a block seed.
MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
MIX_2 = np.uint64(0x94D049BB133111EB)
# Golden-ratio steps put each position of a block on its own point of the seed's sequence.
POSITION_STEPS = np.arange(1, BLOCK_TOKENS + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)


def mix64(values):
    """splitmix64's finalizer over a uint64 array."""
    values = (values ^ (values >> np.uint64(30))) * MIX_1
    values = (values ^ (values >> np.uint64(27))) * MIX_2
    return values ^ (values >> np.uint64(31))


def scope_seed(scope: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.sha256(scope.encode()).digest()[:8], "little"))


def block_tokens(scope: str, ids_bytes: bytes, prompt_len: int) -> np.ndarray:
    """The prompt a request's hash blocks stand for: one hash id gives the same 64 tokens wherever it appears in its
    scope, and another scope gives other tokens. Past the last block the prompt is filled by fill_tail's rule, seeded
    by the scope and the block count; short of it, the last block is cut."""
    ids = np.frombuffer(ids_bytes, np.int32).astype(np.uint64)
    seeds = mix64(ids ^ scope_seed(scope))
    # One xorshift-multiply round per position, not a full mix: three times faster, and a cold 100K-token turn
    # must expand well inside the client loop's 5 ms.
    grid = seeds[:, None] + POSITION_STEPS
    grid = (grid ^ (grid >> np.uint64(29))) * MIX_1
    tokens = (np.uint64(TOKEN_ID_LOW) + (grid >> np.uint64(32)) % np.uint64(TOKEN_ID_HIGH - TOKEN_ID_LOW)).ravel()
    tokens = tokens.astype(np.int32)[:prompt_len]
    if prompt_len > tokens.size:
        tail = fill_tail(len(ids), prompt_len - tokens.size, scope)
        tokens = np.concatenate([tokens, np.asarray(tail, np.int32)])
    return tokens


TOKEN_WIDTH = len(str(TOKEN_ID_HIGH - 1))
# Each token id as JSON text, right-aligned to one width with a comma after it, so formatting a block is one lookup;
# the leading spaces are JSON whitespace and parse away.
TOKEN_TEXT = np.frombuffer("".join(f"{v:>{TOKEN_WIDTH}}," for v in range(TOKEN_ID_HIGH)).encode(), np.uint8)
TOKEN_TEXT = TOKEN_TEXT.reshape(TOKEN_ID_HIGH, TOKEN_WIDTH + 1)


# New blocks formatted between two yields to the event loop: 256 take about 0.45 ms, so a cold 1M-token turn (15,625
# blocks, about 40 ms in one piece) never holds the loop near the 5 ms stall that voids latency.
COLD_BLOCKS_PER_SLICE = 256


class BlockBodies:
    """One play's prompts as JSON arrays, block by block: a block is formatted the first time a turn of the play
    sends it, and a turn's prompt is the list of its blocks' texts, sent one after another and never joined (joining
    a 1M-token prompt is a 6 MB copy into fresh pages, 4 to 7 ms of the event loop). New blocks are formatted
    COLD_BLOCKS_PER_SLICE at a time with the loop given back after each slice, and a chain's prompt that extends its
    last one reuses that one's list, so only the new blocks are looked up. The session dispatcher holds one per open
    play and drops it when the play ends."""

    def __init__(self):
        self.scope: str | None = None
        # Hash id -> the block's text with its trailing comma; the last block of a prompt is sent with it cut.
        self.blocks: dict[int, bytes] = {}
        # Chain (session id) -> its last prompt's block ids and texts, the opening bracket first.
        self.last: dict = {}

    async def prompt_parts(self, request) -> list:
        """The prompt as JSON text in parts whose concatenation is the array."""
        if request.block_scope != self.scope:
            self.scope, self.blocks, self.last = request.block_scope, {}, {}
        blocks = self.blocks
        ids = np.frombuffer(request.block_ids, np.int32)
        if request.prompt_len != len(ids) * BLOCK_TOKENS:
            text = TOKEN_TEXT[block_tokens(request.block_scope, request.block_ids, request.prompt_len)]
            return [b"[", text.tobytes()[:-1], b"]"]
        last_ids, last_texts = self.last.get(request.session_id, (ids[:0], [b"["]))
        extends = 0 < len(last_ids) <= len(ids) and np.array_equal(ids[: len(last_ids)], last_ids)
        keys = ids[len(last_ids) :].tolist() if extends else ids.tolist()
        cold = list(dict.fromkeys(k for k in keys if k not in blocks))
        for start in range(0, len(cold), COLD_BLOCKS_PER_SLICE):
            piece = cold[start : start + COLD_BLOCKS_PER_SLICE]
            tokens = block_tokens(request.block_scope, np.asarray(piece, np.int32).tobytes(), len(piece) * BLOCK_TOKENS)
            for key, row in zip(piece, TOKEN_TEXT[tokens].reshape(len(piece), -1)):
                blocks[key] = row.tobytes()
            await asyncio.sleep(0)
        texts = [*(last_texts if extends else [b"["]), *(blocks[k] for k in keys)]
        self.last[request.session_id] = (ids, texts)
        if len(texts) == 1:
            return [b"[", b"]"]
        return [*texts[:-1], texts[-1][:-1], b"]"]


# AIPerf joins a subagent to a root turn starting this close after its end (_JOIN_EPSILON_SECONDS).
JOIN_EPSILON_S = 1e-6


class IdleGapWarp:
    """AIPerf's _IdleGapTimeWarp over one row: a gap between consecutive request starts longer than cap_s is cut to
    cap_s and everything after it moves left by the cut; a time inside the cut part lands on the cap's edge. A cap
    of None keeps the recorded times."""

    def __init__(self, starts, cap_s):
        self.cap_s = cap_s
        # (raw start, raw end, shift before it, the part cut)
        self.gaps: list[tuple[float, float, float, float]] = []
        shift = 0.0
        ordered = sorted(starts)
        for before, after in zip(ordered, ordered[1:]):
            if cap_s is not None and after - before > cap_s:
                self.gaps.append((before, after, shift, after - before - cap_s))
                shift += after - before - cap_s

    def __call__(self, t: float) -> float:
        shift = 0.0
        for start, end, before, cut in self.gaps:
            if t < start:
                return t - before
            if t < end:
                return t - before if t - start <= self.cap_s else start - before + self.cap_s
            shift = before + cut
        return t - shift


def sent_output(request) -> int:
    """max_tokens as AgentX sends it: a recorded 0 goes out as 1 (AIPerf _cap_output)."""
    return max(1, int(request["out"]))


def peak_context(entries) -> int:
    """AIPerf's _trace_peak_context_length: the largest prompt plus output sent anywhere in the row."""
    peak = 0
    for entry in entries:
        for r in entry["requests"] if entry.get("type") == "subagent" else (entry,):
            peak = max(peak, int(r["in"]) + sent_output(r))
    return peak


def chain_turns(row, chain, warp, **meta) -> list:
    """One chain's requests as turns, each carrying the idle time before the next as its recorded wait: the next
    start less this one's end on the warped timeline (AIPerf _end_to_start_delay_ms), never below 0."""
    starts = [warp(r["t"]) for r in chain]
    turns = []
    for k, r in enumerate(chain):
        api_s = float(r.get("api_time") or 0.0)
        wait_ms = max(0.0, starts[k + 1] - starts[k] - api_s) * 1000 if k + 1 < len(chain) else 0.0
        ids = r.get("hash_ids") or []
        metadata = {
            "source_session_id": row["id"],
            "source_turn_index": k,
            "source_model": r.get("model"),
            "num_hash_blocks": len(ids),
            "planned_total_context_tokens": int(r["in"]),
            "planned_output_tokens": int(r["out"]),
            "tool_wait_after_ms": wait_ms,
            **meta,
        }
        turns.append(
            Request(
                [],
                int(r["in"]),
                output_length=sent_output(r),
                block_ids=np.asarray(ids, np.int32).tobytes(),
                block_scope=row["id"],
                metadata=metadata,
            )
        )
    return turns


def subagent_end_s(entry) -> float:
    """AIPerf _sa_end_seconds: the spawn plus duration_ms, else its requests' last end, else the spawn."""
    if entry.get("duration_ms") is not None:
        return entry["t"] + max(0.0, entry["duration_ms"] / 1000)
    ends = [r["t"] + max(0.0, r.get("api_time") or 0.0) for r in entry["requests"]]
    return max(ends, default=entry["t"])


def row_tree(row, cap_s) -> tuple[list, list, int]:
    """A row's root turns and subagents, and how many subagents were dropped. A subagent spawns off the last root
    turn listed before it, joins the first later root turn starting at or after its end, else runs in the
    background; one listed before every root turn, or with no requests, is dropped (AIPerf _reconstruct_serial)."""
    entries = row["requests"]
    roots = [(i, e) for i, e in enumerate(entries) if e.get("type") != "subagent"]
    spawned = [(i, e) for i, e in enumerate(entries) if e.get("type") == "subagent"]
    kept = [(i, e) for i, e in spawned if roots and i > roots[0][0] and e.get("requests")]
    warp = IdleGapWarp([e["t"] for _, e in roots] + [r["t"] for _, e in kept for r in e["requests"]], cap_s)
    root_starts = [warp(e["t"]) for _, e in roots]
    groups: dict = {}
    for i, entry in kept:
        spawn_turn = max(k for k, (j, _) in enumerate(roots) if j < i)
        end = warp(subagent_end_s(entry))
        later = (k for k, (j, _) in enumerate(roots) if j > i and root_starts[k] + JOIN_EPSILON_S >= end)
        groups.setdefault((spawn_turn, next(later, None)), []).append(entry)
    subagents = []
    for (spawn_turn, join_turn), group in groups.items():
        # AIPerf times a group from its first spawn, and starts it with its spawning turn's send when that spawn
        # falls before the turn's recorded end (branch_orchestrator.py on_credit_issued).
        branch_start = min(warp(e["t"]) for e in group)
        api_s = float(roots[spawn_turn][1].get("api_time") or 0.0)
        on_send = api_s > 0 and branch_start < root_starts[spawn_turn] + api_s
        origin = root_starts[spawn_turn] if on_send else branch_start
        for entry in group:
            chain = sorted(entry["requests"], key=lambda r: r["t"])
            meta = {"source_agent_id": entry.get("agent_id"), "subagent_type": entry.get("subagent_type")}
            turns = chain_turns(row, chain, warp, **meta)
            delay_ms = max(0.0, warp(chain[0]["t"]) - origin) * 1000
            subagents.append(
                Subagent(tuple(turns), spawn_turn, join_turn, delay_ms, str(entry.get("agent_id")), on_send)
            )
    root_turns = chain_turns(row, [e for _, e in roots], warp)
    return root_turns, subagents, len(spawned) - len(kept)


class AgentxSessionTrace(LoadedSessionTrace):
    """The AgentX corpus, one session per row with its subagents. A row whose peak prompt plus output passes
    max_context_tokens is dropped before sampling, as AIPerf drops it under --max-context-length; a row with fewer
    root turns than min_turns is dropped too, and one with more than max_turns is cut. The file is read one row at a
    time: a row can hold 150 MB of JSON."""

    def __init__(
        self,
        path,
        max_context_tokens,
        idle_gap_cap_s=None,
        min_turns=1,
        max_turns=None,
        num_sessions=None,
        seed=42,
        **trace_kw,
    ):
        sessions: list[MultiTurnSession] = []
        self.sessions_dropped_context = self.sessions_dropped = self.subagents_dropped = 0
        self.idle_gap_cap_s = idle_gap_cap_s
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("block_size", BLOCK_TOKENS) != BLOCK_TOKENS:
                    raise ValueError(f"{path}: row {row['id']} has block_size {row['block_size']}, not {BLOCK_TOKENS}")
                if peak_context(row["requests"]) > max_context_tokens:
                    self.sessions_dropped_context += 1
                    continue
                turns, subagents, dropped = row_tree(row, idle_gap_cap_s)
                if len(turns) < min_turns:
                    self.sessions_dropped += 1
                    continue
                if max_turns is not None and len(turns) > max_turns:
                    turns, subagents = turns[:max_turns], cut_subagents(subagents, max_turns - 1)
                self.subagents_dropped += dropped
                sessions.append(MultiTurnSession(len(sessions), turns, subagents=subagents))
        super().__init__(sessions, path, "agentx", seed=seed, num_sessions=num_sessions, **trace_kw)

    def source_meta(self):
        return {
            **super().source_meta(),
            "subagents": sum(len(subs) for subs in self.subagents.values()),
            "sessions_dropped_context": self.sessions_dropped_context,
            "sessions_dropped": self.sessions_dropped,
            "subagents_dropped": self.subagents_dropped,
            "idle_gap_cap_s": self.idle_gap_cap_s,
        }
