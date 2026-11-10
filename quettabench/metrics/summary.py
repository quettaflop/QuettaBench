"""Aggregate request results into BenchmarkSummary; failures are counted apart."""

import math
import random
import re
import statistics
from array import array
from dataclasses import dataclass, field, fields

# Every latency mean and percentile of a BenchmarkSummary or TurnSummary.
LATENCY_FIELD = re.compile(r"^(steady_)?(mean|median|p\d+)_(ttft|tpot|itl|e2el)_ms$")
# Under this a gap is two tokens stamped by one event-loop wakeup, not a decode step.
ITL_COALESCED_MS = 0.05
# Above this share of gaps the client, not the server, shaped the ITL tail.
ITL_COALESCED_WARN_FRAC = 0.01
# A chunk_tokens entry for a chunk the server sent no count on; the series is an array, which holds no None.
NO_COUNT = -1


@dataclass
class RequestResult:
    """The per-chunk series (itl, chunk_chars, chunk_tokens) are arrays, not lists: gc walks every item of a
    list, and a run keeps a result per request. They become lists only in the row written to requests.jsonl."""

    success: bool
    ttft: float | None = None
    itl: array = field(default_factory=lambda: array("d"))
    e2el: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    # The prompt tokens the recording reported for this turn; served input_tokens over it shows tokenizer drift.
    recorded_input_tokens: int | None = None
    error: str | None = None
    # A timeout means the client cut the stream: the slowest requests are missing from the tail.
    error_kind: str | None = None  # "timeout" | "http_error" | "connection_error" | "client_error" | ...
    # Without a usage block token counts are 0 and throughputs are meaningless.
    usage_reported: bool = False
    # usage.prompt_tokens_details.cached_tokens: billed cached prompt tokens; None unless the server reports
    # them (vLLM: --enable-prompt-tokens-details). Not the cache estimate below.
    server_cached_tokens: int | None = None
    # Seconds to the stream's close: e2el ends at the last token chunk, this after the usage chunk and [DONE].
    stream_closed_s: float | None = None
    # perf_counter when the driver started the request's clock, just before the POST; not written. sent_at_s is
    # the same instant on the run clock, the base of ttft, e2el and stream_closed_s.
    sent_perf_s: float | None = None
    sent_at_s: float | None = None
    # One entry per token event (ttft, then each itl gap): the delta characters it carried, and the server's
    # cumulative completion_tokens on it under mode.chunk_usage (NO_COUNT on a chunk without one).
    chunk_chars: array | None = None
    chunk_tokens: array | None = None
    # The request's digest in the plan frozen before the run, and the one taken just before its send; they differ
    # only where the identity check fails, so a reader checks identity row by row.
    planned_digest: str | None = None
    sent_digest: str | None = None
    # Seconds of the request's send to last chunk the client spent in a loop stall or gc pause over 5 ms.
    client_stall_s: float | None = None
    client_stall_ttft_s: float | None = None
    # Held out of the summary by --discard-first; still kept in per_request.
    excluded_from_summary: bool = False

    # Captured only on request, to splice the reply into later turns; not written to run.json.
    generated_text: str | None = None
    # "first_payload_chunk" (chat) or "first_nonempty_text" (completions).
    ttft_rule: str | None = None
    # "slot" (closed loop, concurrency slot grant) or "arrival" (open loop, scheduled arrival).
    ttft_basis: str | None = None
    # Leading tokens equal to the trace's reference reply; None without returned tokens.
    accepted_tokens: int | None = None
    # Not written to run.json.
    generated_token_ids: list | None = None
    # None outside grid runs.
    cell: dict | None = None
    # Every row of the batch carries the wall time of the one generate().
    batch_wall_s: float | None = None
    # mode.return_outputs=logits; entry i scores prompt token i + 1.
    logits: dict | None = None

    request_index: int | None = None
    max_tokens_requested: int | None = None
    message_count: int | None = None
    prompt_chars: int | None = None
    scheduled_at_s: float | None = None
    dispatch_started_at_s: float | None = None
    semaphore_acquired_at_s: float | None = None
    completed_at_s: float | None = None
    client_schedule_delay_s: float | None = None
    client_queue_wait_s: float | None = None
    client_request_wall_s: float | None = None

    turn_index: int | None = None
    session_id: int | None = None

    # From per-session prompt-token deltas: an upper bound on what a cache that kept every earlier token of the
    # session could hit, never the engine's hit. The engine's count is server_cached_tokens above.
    previous_context_tokens: int | None = None
    total_context_tokens: int | None = None
    new_prefill_tokens: int | None = None
    cached_context_tokens: int | None = None
    cache_hit_rate: float | None = None
    cache_estimate_source: str | None = None
    cache_block_size: int | None = None
    block_aligned_cached_context_tokens: int | None = None
    block_aligned_new_prefill_tokens: int | None = None
    block_aligned_cache_hit_rate: float | None = None
    uncached_prefix_tail_tokens: int | None = None
    total_context_blocks: int | None = None
    cached_context_blocks: int | None = None
    new_prefill_blocks: int | None = None
    request_metadata: dict = field(default_factory=dict)

    @property
    def tpot(self) -> float | None:
        """(e2el - ttft) / (output_tokens - 1): decode time per generated token, the same whatever the server's
        chunking; None without a first token or a second output token. Chunk gaps are in itl, not here."""
        if self.e2el is None or self.ttft is None or self.output_tokens < 2:
            return None
        return (self.e2el - self.ttft) / (self.output_tokens - 1)


def annotate_request_observability(
    result: RequestResult,
    *,
    request_index: int | None,
    request,
    scheduled_at_s: float | None,
    dispatch_started_at_s: float,
    semaphore_acquired_at_s: float,
    completed_at_s: float,
    run_start: float | None = None,
) -> RequestResult:
    """Put the driver's send times on the run clock that rows and the steady window share, and stamp the request's
    planned facts on its row."""
    result.request_index = request_index
    if run_start is not None and result.sent_perf_s is not None:
        result.sent_at_s = result.sent_perf_s - run_start
    result.max_tokens_requested = int(getattr(request, "max_tokens", 0) or 0)
    # A trajectory turn keeps its recorded count in metadata; a token-id request has it as prompt_len.
    recorded = (getattr(request, "metadata", None) or {}).get("planned_total_context_tokens")
    result.recorded_input_tokens = int(recorded or getattr(request, "prompt_len", 0) or 0) or None
    messages = getattr(request, "messages", None) or ()
    result.message_count = len(messages)
    result.prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
    result.scheduled_at_s = scheduled_at_s
    result.dispatch_started_at_s = dispatch_started_at_s
    result.semaphore_acquired_at_s = semaphore_acquired_at_s
    result.completed_at_s = completed_at_s
    result.client_schedule_delay_s = dispatch_started_at_s - scheduled_at_s if scheduled_at_s is not None else None
    result.client_queue_wait_s = max(0.0, semaphore_acquired_at_s - dispatch_started_at_s)
    result.client_request_wall_s = max(0.0, completed_at_s - semaphore_acquired_at_s)

    metadata = getattr(request, "metadata", None)
    if metadata:
        result.request_metadata = dict(metadata)

    return result


def annotate_multi_turn_cache_estimate(
    result: RequestResult,
    session_id: int,
    turn_index: int,
    previous_context_tokens: int,
    cache_block_size: int | None = None,
    previous_output_tokens: int = 0,
    reply_in_cache: bool = False,
) -> RequestResult:
    """With reply_in_cache the previous output counts as reusable prefix."""
    result.session_id = session_id
    result.turn_index = turn_index
    result.previous_context_tokens = max(0, int(previous_context_tokens or 0))

    if not result.success or result.input_tokens <= 0:
        result.cache_estimate_source = "unavailable"
        return result

    total_context = int(result.input_tokens)
    reusable = result.previous_context_tokens
    if reply_in_cache:
        reusable += max(0, int(previous_output_tokens or 0))
    cached_context = min(reusable, total_context)
    new_prefill = max(0, total_context - cached_context)

    result.total_context_tokens = total_context
    result.cached_context_tokens = cached_context
    result.new_prefill_tokens = new_prefill
    result.cache_hit_rate = cached_context / total_context if total_context > 0 else 0.0
    result.cache_estimate_source = "previous_prompt_and_reply_tokens" if reply_in_cache else "previous_prompt_tokens"

    if cache_block_size is not None and cache_block_size > 0:
        block_size = int(cache_block_size)
        aligned_cached = (cached_context // block_size) * block_size
        aligned_new_prefill = max(0, total_context - aligned_cached)
        result.cache_block_size = block_size
        result.block_aligned_cached_context_tokens = aligned_cached
        result.block_aligned_new_prefill_tokens = aligned_new_prefill
        result.block_aligned_cache_hit_rate = aligned_cached / total_context if total_context > 0 else 0.0
        result.uncached_prefix_tail_tokens = cached_context - aligned_cached
        result.total_context_blocks = (total_context + block_size - 1) // block_size
        result.cached_context_blocks = aligned_cached // block_size
        result.new_prefill_blocks = (
            (aligned_new_prefill + block_size - 1) // block_size if aligned_new_prefill > 0 else 0
        )
    return result


@dataclass
class BenchmarkSummary:
    model: str = ""
    profile: str = ""
    concurrency: int = 0
    # Closed loop caps in flight at `concurrency`; open loop only sizes warmup with it.
    load_mode: str = ""
    # Sessions/s for multi-turn, requests/s for single-turn.
    target_rate: float = 0.0
    # A session completes when its last planned turn succeeded; a failed or cut-short session counts as failed.
    sessions_completed: int = 0
    sessions_failed: int = 0
    session_throughput: float = 0.0
    warmup_concurrency: int = 0
    num_requests: int = 0
    duration_s: float = 0.0

    # What every whole-run rate divides by, and what it is: the kept requests' first send to last completion.
    measured_window_s: float = 0.0
    measured_window: str = ""
    excluded_requests: int = 0

    successful_requests: int = 0
    failed_requests: int = 0
    # Above 0 the latency tail is censored and in no percentile.
    timeout_requests: int = 0
    error_kinds: dict = field(default_factory=dict)
    failed_with_partial_ttft: int = 0
    # 0 means token counts and throughputs are zero-filled, not measured.
    usage_reported_requests: int = 0

    # Over total wall clock; below saturation this is the offered rate.
    request_throughput: float = 0.0  # req/s
    input_token_throughput: float = 0.0  # tok/s
    output_token_throughput: float = 0.0  # tok/s
    total_token_throughput: float = 0.0  # tok/s

    # Over busy time (union of in-flight intervals), excluding idle wall clock.
    busy_time_s: float = 0.0
    busy_request_throughput: float = 0.0
    busy_input_token_throughput: float = 0.0
    busy_output_token_throughput: float = 0.0
    busy_total_token_throughput: float = 0.0

    # Far below concurrency means the run mostly drained.
    mean_inflight_requests: float = 0.0
    max_inflight_requests: int = 0
    # Rising means the queue is growing.
    mean_inflight_first_half: float = 0.0
    mean_inflight_second_half: float = 0.0

    total_input_tokens: int = 0
    total_output_tokens: int = 0
    # The engine's own prefix-cache count summed over the requests that reported one, and that sum over their
    # prompt tokens; None when the server reported nothing. The per-turn estimate is an upper bound, not this.
    server_cached_tokens: int | None = None
    server_cache_hit_rate: float | None = None

    mean_ttft_ms: float = 0.0
    median_ttft_ms: float = 0.0
    p90_ttft_ms: float = 0.0
    p99_ttft_ms: float = 0.0
    # Closed loop only: drops the first `concurrency` requests, which start together and queue.
    steady_median_ttft_ms: float | None = None
    steady_p99_ttft_ms: float | None = None

    mean_tpot_ms: float = 0.0
    median_tpot_ms: float = 0.0
    p90_tpot_ms: float = 0.0
    p99_tpot_ms: float = 0.0

    mean_itl_ms: float = 0.0
    median_itl_ms: float = 0.0
    p90_itl_ms: float = 0.0
    p99_itl_ms: float = 0.0
    itl_coalesced_frac: float = 0.0

    mean_e2el_ms: float = 0.0
    median_e2el_ms: float = 0.0
    p90_e2el_ms: float = 0.0
    p99_e2el_ms: float = 0.0

    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "errors"}
        d["errors"] = self.errors[:10]
        return d


def _sent_intervals(results) -> list[tuple[float, float]]:
    """Each request's [send, completion] on the run clock; failed requests count, they occupied the server."""
    timed = [(sent_at(r), r.completed_at_s) for r in results]
    return [(a, b) for a, b in timed if a is not None and b is not None and b > a]


def _busy_time_and_load(results) -> tuple[float, float, int]:
    """Busy time and load for the whole-run rates; idle stretches count toward the mean in flight."""
    intervals = _sent_intervals(results)
    if not intervals:
        return 0.0, 0.0, 0

    intervals.sort()
    busy = 0.0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start > cur_end:
            busy += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    busy += cur_end - cur_start

    total_request_time = sum(end - start for start, end in intervals)
    span = max(e for _, e in intervals) - min(s for s, _ in intervals)
    mean_inflight = total_request_time / span if span > 0 else 0.0

    events = [(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals]
    events.sort(key=lambda ev: (ev[0], ev[1]))
    inflight = 0
    max_inflight = 0
    for _, delta in events:
        inflight += delta
        max_inflight = max(max_inflight, inflight)

    return busy, mean_inflight, max_inflight


def _inflight_halves(results) -> tuple[float, float]:
    """Falling means drain dominates."""
    intervals = _sent_intervals(results)
    if len(intervals) < 2:
        return 0.0, 0.0

    t0 = min(s for s, _ in intervals)
    t1 = max(e for _, e in intervals)
    if t1 <= t0:
        return 0.0, 0.0
    tm = (t0 + t1) / 2.0

    def mean_over(a: float, b: float) -> float:
        span = b - a
        if span <= 0:
            return 0.0
        area = sum(max(0.0, min(e, b) - max(s, a)) for s, e in intervals)
        return area / span

    return mean_over(t0, tm), mean_over(tm, t1)


# floor_rank is the recorded Kimi swarm client's rule: the int(p / 100 * n)-th value counting from 0.
PERCENTILE_METHODS = ("nearest", "linear", "floor_rank")


def percentile(values, p: float, method: str) -> float:
    """Percentile by nearest rank (what the summary publishes) or by linear interpolation."""
    if method not in PERCENTILE_METHODS:
        raise ValueError(f"unknown percentile method {method!r}; expected one of {PERCENTILE_METHODS}")
    sorted_data = sorted(values)
    n = len(sorted_data)
    if method in ("nearest", "floor_rank"):
        if not n:
            raise ValueError(f"{'nearest-rank' if method == 'nearest' else method} percentile of no values")
        rank = math.ceil(p * n / 100) - 1 if method == "nearest" else int(p / 100 * n)
        return sorted_data[min(n - 1, max(0, rank))]
    if not n:
        return 0.0
    idx = (p / 100) * (n - 1)
    lo = int(idx)
    hi = lo + 1
    if hi >= n:
        return sorted_data[-1]
    frac = idx - lo
    return sorted_data[lo] * (1 - frac) + sorted_data[hi] * frac


def content_span_s(row) -> tuple[float, float] | None:
    """(first, last) token event whose delta carried characters, in seconds from the send, from a requests.jsonl row:
    the recorded Kimi swarm client timed a reply from its first to its last chunk with content, reasoning or a tool
    call, so an empty role or finish chunk is not in it. Every event counts when the row has no chunk_chars; None
    without a first chunk."""
    if row.get("ttft_ms") is None:
        return None
    times = [row["ttft_ms"]]
    for gap in row.get("itl_ms") or ():
        times.append(times[-1] + gap)
    chars = row.get("chunk_chars")
    content = [t for t, c in zip(times, chars) if c > 0] if chars and len(chars) == len(times) else times
    return (content[0] / 1000, content[-1] / 1000) if content else None


def swarm_records(rows) -> list:
    """The recorded Kimi swarm client's per-request record (kimi_replay_swarm.py's results) for each successful row:
    agent and n from the request's metadata, start on the run clock, ttft and decode_s between content chunks, e2e
    to the stream's close, and the served and recorded token counts."""
    out = []
    for row in rows:
        if not row.get("success") or row.get("sent_at_ms") is None:
            continue
        meta = row.get("request_metadata") or {}
        span = content_span_s(row)
        start = row["sent_at_ms"] / 1000
        closed = row.get("stream_closed_ms")
        e2e = (closed / 1000 - start) if closed is not None else (row.get("e2el_ms") or 0) / 1000
        out.append(
            {
                "agent": meta.get("agent", row.get("session_id")),
                "n": meta.get("n", row.get("turn_index")),
                "start": start,
                "ttft": span[0] if span else e2e,
                "decode_s": span[1] - span[0] if span else None,
                "e2e": e2e,
                "out": row.get("output_tokens") or 0,
                "out_rec": row.get("max_tokens_requested"),
                "in": row.get("input_tokens") or 0,
                "in_rec": meta.get("planned_total_context_tokens"),
                "cached": row.get("server_cached_tokens") or 0,
            }
        )
    return out


def _floor_ranks(values, ps) -> dict:
    return {f"p{p}": percentile(values, p, "floor_rank") if values else None for p in ps}


def swarm_windows(records, wall_s, windows) -> dict:
    """The recorded Kimi swarm client's numbers (kimi_replay_swarm.py's line and swarm_steady.py's windows), from
    swarm_records. Per window [lo, hi] s of the run: reply tok/s counts each request's first token where it arrived
    and spreads the rest evenly over its decode span, so a request straddling an edge counts in part; per-request
    decode tok/s ((out - 1) / decode_s) and TTFT over the requests sent inside it. Percentiles by floor_rank, the
    client's rule. whole_run covers every request over the wall time, ramp and drain included."""
    decode = [(r["out"] - 1) / r["decode_s"] for r in records if r["out"] > 1 and r["decode_s"]]
    fidelity = [abs(r["in"] - r["in_rec"]) / r["in_rec"] for r in records if r["in_rec"]]
    served_in = sum(r["in"] for r in records)
    whole = {
        "requests": len(records),
        "wall_s": wall_s,
        "reply_tok_s": sum(r["out"] for r in records) / wall_s if wall_s else None,
        "ttft_s": _floor_ranks([r["ttft"] for r in records], (50, 90)),
        "decode_tok_s": _floor_ranks(decode, (50, 10)),
        "short_outputs": sum(1 for r in records if r["out"] != r["out_rec"]),
        "cached_share": sum(r["cached"] for r in records) / served_in if served_in else None,
        "prompt_tokens_off_recorded": _floor_ranks(fidelity, (50, 90)),
    }
    out = []
    for lo, hi in windows:
        tokens, ttft, dec = 0.0, [], []
        for r in records:
            first = r["start"] + r["ttft"]
            if lo <= first <= hi:
                tokens += 1
            if r["out"] > 1 and r["decode_s"]:
                # The rate over the span as the client computed it, end - first, to its last bit.
                end = first + r["decode_s"]
                tokens += (r["out"] - 1) / (end - first) * max(0.0, min(end, hi) - max(first, lo))
            if lo <= r["start"] <= hi:
                ttft.append(r["ttft"])
                if r["out"] > 1 and r["decode_s"]:
                    dec.append((r["out"] - 1) / r["decode_s"])
        out.append(
            {
                "lo_s": lo,
                "hi_s": hi,
                "reply_tok_s": tokens / (hi - lo),
                "requests_started": len(ttft),
                "decode_tok_s": _floor_ranks(dec, (50, 10)),
                "ttft_s": _floor_ranks(ttft, (50, 90)),
            }
        )
    return {"whole_run": whole, "windows": out, "percentile_method": "floor_rank"}


def matched_decode_ratios(a, b, before_s=300.0) -> dict:
    """swarm_match.py's comparison of two runs' swarm_records: requests matched by (agent, n) with the same output
    length of at least 2 tokens, both sent before before_s, and each one's decode time B over A; under 1, B decoded
    that request faster. p10 and p90 by floor_rank, the median interpolated (statistics.median)."""
    by_key = {(r["agent"], r["n"]): r for r in b}
    ratios = []
    for ra in a:
        rb = by_key.get((ra["agent"], ra["n"]))
        if rb is None or ra["out"] != rb["out"] or ra["out"] < 2:
            continue
        if ra["start"] >= before_s or rb["start"] >= before_s:
            continue
        if not ra["decode_s"] or not rb["decode_s"] or ra["decode_s"] <= 0 or rb["decode_s"] <= 0:
            continue
        ratios.append(rb["decode_s"] / ra["decode_s"])
    if not ratios:
        return {"matched": 0, "before_s": before_s}
    return {
        "matched": len(ratios),
        "before_s": before_s,
        "p10": percentile(ratios, 10, "floor_rank"),
        "median": percentile(ratios, 50, "linear"),
        "p90": percentile(ratios, 90, "floor_rank"),
    }


def pcts(values, method: str) -> dict:
    return {f"p{q}": percentile(values, q, method) for q in (50, 90, 95, 99)}


# Idle longer than this inside the window means an agent waited for an arrival, not a handover between sessions.
HANDOVER_S = 0.05
# Shortest recycled window whose steady numbers are published: several session turnovers at the sweeps' agent counts.
MIN_RECYCLED_WINDOW_S = 300.0


def first_plays(session_times: dict, concurrency: int, agent_of: dict | None) -> dict:
    """Each agent's first session, keyed by agent, for the window's opening and the cold-start sample: the
    earliest session the dispatcher says it played, or, without that map, the first C admissions, which is the
    per-session dispatcher's own order (its agents hand over first in, first out, so those are distinct agents)."""
    by_admission = sorted(session_times.items(), key=lambda kv: kv[1][1])
    if agent_of and all(sid in agent_of for sid in session_times):
        firsts: dict = {}
        for sid, _ in by_admission:
            firsts.setdefault(agent_of[sid], sid)
        return firsts
    return {agent: sid for agent, (sid, _) in enumerate(by_admission[:concurrency])}


def steady_window(
    session_times: dict,
    concurrency: int,
    end_s: float | None = None,
    min_window_s: float = MIN_RECYCLED_WINDOW_S,
    agent_of: dict | None = None,
) -> dict:
    """Find the span where every agent is busy, the only span steady numbers come from; an invalid window says why
    in reason. agent_of (session id to agent) is the dispatcher's record of who played what (first_plays)."""
    n, c = len(session_times), max(1, concurrency)
    recycled = end_s is not None
    out: dict = {"valid": False, "sessions": n, "agents": c}
    # With 2C sessions or fewer the window is mostly the synchronized start; a recycled run is judged by length instead.
    if (not recycled and n <= 2 * c) or n == 0:
        out["reason"] = f"{n} sessions for {c} agents; a steady window needs more than {2 * c}"
        return out
    times = sorted(session_times.values(), key=lambda t: t[1])
    last_admitted = times[-1][1]
    firsts = first_plays(session_times, c, agent_of)
    if len(firsts) < c:
        out["reason"] = f"{c - len(firsts)} of {c} agents never finished a first session"
        return out
    # The window opens when the last agent finishes its own first play, a cold start on an empty cache.
    start = max(session_times[sid][2] for sid in firsts.values())
    if recycled and start >= end_s:
        out["reason"] = f"the first plays end at {start:.1f} s, after the {end_s:g} s deadline"
        return out
    end = end_s if recycled else min(fin for _, adm, fin in times if fin > last_admitted)
    if end <= start:
        out["reason"] = "the window closed before it opened"
        return out
    # Idle past HANDOVER_S inside the window voids it; infinity closes the drain's open spell.
    open_now, idle_since = 0, None
    events = sorted([(adm, 1) for _, adm, _ in times] + [(fin, -1) for _, _, fin in times])
    for t, d in events + [(math.inf, 0)]:
        open_now += d
        if open_now < c and idle_since is None:
            idle_since = t
        elif (open_now >= c or t == math.inf) and idle_since is not None:
            lo, hi = max(idle_since, start), min(t, end)
            if hi - lo > HANDOVER_S:
                out["reason"] = f"an agent was idle {hi - lo:.3f} s from {lo:.3f} s inside the window"
                return out
            idle_since = None
    out.update(start_s=start, end_s=end, window_s=end - start)
    if recycled and end - start < min_window_s:
        out["reason"] = f"the window lasts {end - start:.1f} s; a recycled window needs at least {min_window_s:g} s"
        return out
    out["valid"] = True
    return out


def sent_at(r) -> float | None:
    """When the driver sent r, on the run clock; the slot grant for a driver that stamps no send."""
    return r.sent_at_s if r.sent_at_s is not None else r.semaphore_acquired_at_s


def chunk_times(r) -> list[float]:
    """Arrival time of each chunk on the run clock, for counting tokens by arrival."""
    sent = sent_at(r)
    if sent is None or r.ttft is None:
        return []
    t = sent + r.ttft
    out = [t]
    for gap in r.itl or []:
        t += gap
        out.append(t)
    return out


def chunk_shares(r, n: int) -> list[float]:
    """Split a request's output tokens across its chunks: server counts, else one per chunk, else by characters;
    never negative."""
    counts = r.chunk_tokens
    if counts and len(counts) == n and all(c != NO_COUNT for c in counts):
        return [max(0, c - prev) for prev, c in zip([0, *counts[:-1]], counts)]
    chars = r.chunk_chars if r.chunk_chars and len(r.chunk_chars) == n else []
    if chars and sum(1 for c in chars if c > 0) == r.output_tokens:
        return [1.0 if c > 0 else 0.0 for c in chars]
    total = sum(chars)
    if total > 0:
        return [r.output_tokens * c / total for c in chars]
    return [0.0] * (n - 1) + [float(r.output_tokens)]


def tokens_by_arrival(ok, start: float, end: float, widths: list[float]) -> tuple[float, float, list[float]]:
    """Count tokens that arrived inside the window, so a request straddling its edge counts only its share."""
    bin_s, out_tok, in_tok, bins = widths[0], 0.0, 0.0, [0.0] * len(widths)
    for r in ok:
        chunks = chunk_times(r)
        if chunks and start <= chunks[0] <= end:
            in_tok += r.input_tokens
        for t, share in zip(chunks, chunk_shares(r, len(chunks))):
            if start <= t <= end:
                out_tok += share
                bins[min(len(bins) - 1, int((t - start) // bin_s))] += share
    return out_tok, in_tok, bins


def bin_widths(span: float, bin_s: float) -> list[float]:
    """bin_s bins over span seconds; a last bin shorter than half of bin_s folds into the one before it, so no sliver
    of a bin stands as a rate of its own. Every bin but the last is bin_s wide."""
    widths = [min(bin_s, span - i * bin_s) for i in range(max(1, math.ceil(span / bin_s)))]
    if len(widths) > 1 and widths[-1] < bin_s / 2:
        tail = widths.pop()
        widths[-1] += tail
    return widths


def width_weighted(values: list[float], widths: list[float]) -> dict:
    """Summarize per-bin rates so a short last bin weighs less."""
    total = sum(widths)
    mean = sum(v * w for v, w in zip(values, widths)) / total
    sd = math.sqrt(sum(w * (v - mean) ** 2 for v, w in zip(values, widths)) / total)
    return {"min": min(values), "mean": mean, "max": max(values), "cv": sd / mean if mean > 0 else None}


def in_flight_by_bin(results, start: float, widths: list[float]) -> list[float]:
    """Mean requests in flight per bin: each request, failed ones too, adds the share of the bin it spent between
    its send and its completion."""
    bin_s, inflight = widths[0], [0.0] * len(widths)
    for r in results:
        sent, b = sent_at(r), r.completed_at_s
        if sent is None or b is None:
            continue
        a = max(sent, start)
        first = min(len(widths) - 1, max(0, int((a - start) // bin_s)))
        for i in range(first, min(len(widths), int((b - start) // bin_s) + 1)):
            lo = start + i * bin_s
            inflight[i] += max(0.0, min(b, lo + widths[i]) - max(a, lo)) / widths[i]
    return inflight


def ttft_ms_summary(results) -> dict | None:
    """TTFT percentiles for the console and run.json."""
    ttfts = [r.ttft * 1000 for r in results if r.success and r.ttft is not None]
    if not ttfts:
        return None
    return {"n": len(ttfts), **{p: percentile(ttfts, p, "nearest") for p in (50, 90, 99)}}


def mix_stats(values) -> dict | None:
    """Summarize one workload-mix field."""
    if not values:
        return None
    return {**{f"p{p}": percentile(values, p, "nearest") for p in (10, 50, 90)}, "mean": sum(values) / len(values)}


def workload_mix(results, inside, done_ids, stratum_of=None) -> dict:
    """What the window asked of the server, so compare can withhold ratios between runs with different mixes."""
    inside_ids = {id(r) for r in inside}
    by_session: dict = {}
    for r in results:
        if r is not None and r.session_id is not None:
            by_session.setdefault(r.session_id, []).append(r)
    waits = []
    for rows in by_session.values():
        rows.sort(key=lambda r: r.turn_index or 0)
        for this, after in zip(rows, rows[1:]):
            sent = sent_at(after)
            if id(this) in inside_ids and sent is not None and this.completed_at_s is not None:
                waits.append(sent - this.completed_at_s)
    strata: dict = {}
    for sid in done_ids if stratum_of else ():
        key = stratum_of[int(str(sid).split("#")[0])]
        strata[key] = strata.get(key, 0) + 1
    return {
        "requests": len(inside),
        "input_tokens": mix_stats([r.input_tokens for r in inside]),
        "input_tokens_served_over_recorded": mix_stats(
            [r.input_tokens / r.recorded_input_tokens for r in inside if r.recorded_input_tokens]
        ),
        "output_tokens": mix_stats([r.output_tokens for r in inside]),
        "uncached_prefill_tokens": mix_stats(
            [r.input_tokens - r.server_cached_tokens for r in inside if r.server_cached_tokens is not None]
        ),
        "tool_wait_s": mix_stats(waits),
        "session_turns": mix_stats([len(by_session.get(sid, ())) for sid in done_ids]),
        "plays_by_stratum": strata or None,
    }


# Past this drift in the halves' cache hit share the cache was still filling or had begun evicting.
CACHE_DRIFT_LIMIT = 0.05
# A data-parallel server hits or misses almost per play, so the limit widens to this many SDs of resampled drift.
CACHE_DRIFT_NOISE_SDS = 2.0
# Fewer plays than this in a half make the resampled noise itself unreliable, so the halves are not judged.
CACHE_PLAYS_PER_HALF = 30
# Resamples for the drift's noise: enough for its SD to settle within about 5%.
CACHE_DRIFT_DRAWS = 200
# Turn index at which each depth bucket starts: a deeper turn caches more of its prompt by construction.
TURN_DEPTH_BUCKETS = (0, 1, 4, 10, 20)


def turn_depth_bucket(turn_index) -> int:
    """The depth bucket of a turn, so the halves are compared at one turn-depth mix."""
    return sum(1 for first in TURN_DEPTH_BUCKETS[1:] if (turn_index or 0) >= first)


def hit_share_at_mix(plays: list[dict], weights: dict) -> float:
    """One half's cache hit share weighted to the window's turn-depth mix; a bucket the half lacks drops out."""
    totals: dict = {}
    for buckets in plays:
        for bucket, (cached, prompt) in buckets.items():
            cell = totals.setdefault(bucket, [0, 0])
            cell[0] += cached
            cell[1] += prompt
    present = {b: w for b, w in weights.items() if totals.get(b, [0, 0])[1] > 0}
    norm = sum(present.values())
    return sum(w / norm * totals[b][0] / totals[b][1] for b, w in present.items()) if norm else 0.0


def cache_steady(inside, start: float, end: float) -> dict | None:
    """Compare the server's cache hit share between the window's halves, so a window the cache had not settled in
    is not published as steady. None when the server reported no cached counts or a half is empty; steady None when
    a half holds too few plays to judge, with the shares still reported."""
    halves: list[dict] = [{}, {}]
    prompt_tokens_by_depth: dict = {}
    for r in inside:
        sent = sent_at(r)
        if sent is None or r.server_cached_tokens is None or r.input_tokens <= 0:
            continue
        bucket = turn_depth_bucket(r.turn_index)
        cell = halves[int(sent >= (start + end) / 2)].setdefault(r.session_id, {}).setdefault(bucket, [0, 0])
        cell[0] += r.server_cached_tokens
        cell[1] += r.input_tokens
        prompt_tokens_by_depth[bucket] = prompt_tokens_by_depth.get(bucket, 0) + r.input_tokens
    if not halves[0] or not halves[1]:
        return None
    total = sum(prompt_tokens_by_depth.values())
    weights = {b: n / total for b, n in prompt_tokens_by_depth.items()}
    plays = [list(h.values()) for h in halves]
    first, second = (hit_share_at_mix(p, weights) for p in plays)
    draw = random.Random(0)
    drifts = []
    for _ in range(CACHE_DRIFT_DRAWS):
        resampled = [[p[draw.randrange(len(p))] for _ in p] for p in plays]
        drifts.append(hit_share_at_mix(resampled[1], weights) - hit_share_at_mix(resampled[0], weights))
    noise = statistics.pstdev(drifts)
    limit = max(CACHE_DRIFT_LIMIT, CACHE_DRIFT_NOISE_SDS * noise)
    judged = min(len(plays[0]), len(plays[1])) >= CACHE_PLAYS_PER_HALF
    return {
        "hit_first_half": first,
        "hit_second_half": second,
        "drift": second - first,
        "noise_sd": noise,
        "limit": limit,
        "plays_per_half": [len(plays[0]), len(plays[1])],
        "steady": abs(second - first) <= limit if judged else None,
    }


def steady_section(
    results,
    session_times: dict,
    concurrency: int,
    bin_s: float = 10.0,
    end_s: float | None = None,
    min_window_s: float = MIN_RECYCLED_WINDOW_S,
    stratum_of: dict | None = None,
    agent_of: dict | None = None,
) -> dict:
    """Steady-window throughput and latency for run.json; the cold start is reported beside it, not dropped."""
    w = steady_window(session_times, concurrency, end_s, min_window_s, agent_of)
    first_sessions = set(first_plays(session_times, max(1, concurrency), agent_of).values())
    w["first_turn_ttft_ms"] = ttft_ms_summary(
        r for r in results if r is not None and r.session_id in first_sessions and r.turn_index == 0
    )
    failed = {r.session_id for r in results if r is not None and not r.success}
    if "start_s" in w:
        # Every play that finished inside the window with each turn successful; reported when too short as well. The
        # opening is exclusive: the play whose finish opened the window was a cold first play.
        start, end = w["start_s"], w["end_s"]
        done_ids = [sid for sid, (_, _, fin) in session_times.items() if start < fin <= end and sid not in failed]
        if end_s is not None:
            w["plays_completed"] = len(done_ids)
    if not w["valid"]:
        return w
    start, end, span = w["start_s"], w["end_s"], w["window_s"]
    w["ramp"] = {
        "ttft_ms": ttft_ms_summary(
            r for r in results if r is not None and sent_at(r) is not None and sent_at(r) < start
        )
    }
    ok = [r for r in results if r is not None and r.success and r.completed_at_s is not None]
    done = [r for r in ok if start < r.completed_at_s <= end]
    inside = [r for r in done if sent_at(r) is not None and sent_at(r) >= start]
    cache = w["cache"] = cache_steady(inside, start, end)
    if cache is not None and cache["steady"] is False:
        w["valid"] = False
        w["reason"] = (
            f"the cache hit share moved from {cache['hit_first_half']:.3f} in the window's first half to "
            f"{cache['hit_second_half']:.3f} in its second at the window's mix of turn depths, over "
            f"{cache['limit']:.3f}: the cache had not settled"
        )
        return w
    sessions_done = len(done_ids)
    widths = bin_widths(span, bin_s)
    out_tok, in_tok, bins = tokens_by_arrival(ok, start, end, widths)
    inflight = in_flight_by_bin([r for r in results if r is not None], start, widths)
    rates = [x / wd for x, wd in zip(bins, widths)]
    w.update(
        requests_completed=len(done),
        requests_inside=len(inside),
        sessions_completed=sessions_done,
        request_throughput=len(done) / span,
        sessions_per_hour=3600 * sessions_done / span,
        output_token_throughput=out_tok / span,
        input_token_throughput=in_tok / span,
        total_token_throughput=(in_tok + out_tok) / span,
        timeline={
            "bin_s": bin_s,
            "bins": len(rates),
            "output_tok_s": width_weighted(rates, widths),
            "requests_in_flight": {k: v for k, v in width_weighted(inflight, widths).items() if k != "cv"},
        },
        percentile_method="nearest",
    )
    series = {
        "ttft_ms": [r.ttft * 1000 for r in inside if r.ttft is not None],
        # (E2E - TTFT) / (output tokens - 1) per request: AIPerf's and AgentX's inter-token latency.
        "tpot_ms": [
            (r.e2el - r.ttft) * 1000 / (r.output_tokens - 1)
            for r in inside
            if r.e2el is not None and r.ttft is not None and r.output_tokens > 1
        ],
        # Gaps between streamed chunks, pooled: AIPerf's inter-chunk latency, not its ITL.
        "chunk_gap_ms": [t * 1000 for r in inside for t in (r.itl or [])],
    }
    for name, values in series.items():
        w[name] = {p: percentile(values, p, "nearest") for p in (50, 90, 99)} if values else None
    # AgentX's interactivity: 1 / its p90 inter-token latency, which is per request.
    tpot = w["tpot_ms"]
    w["interactivity_p90_tok_s"] = 1000 / tpot[90] if tpot and tpot[90] > 0 else None
    w["workload_mix"] = workload_mix(results, inside, done_ids, stratum_of)
    return w


def steady_ttfts(indexed_ttfts, concurrency: int) -> list | None:
    """Steady TTFT for single-turn runs: skip the first `concurrency` requests as ramp; None when too few remain."""
    rest = [t for i, t in indexed_ttfts if i >= concurrency]
    return rest if len(rest) >= concurrency else None


def summarize_serve(records, wall_s: float, method: str, closed_concurrency: int = 0) -> dict:
    """closed_concurrency > 0 adds steady-state TTFT percentiles; records then carry their dispatch index."""
    if not records:
        raise ValueError("no completed requests")
    ttft = [r["ttft_ms"] for r in records]
    tpot = [r["tpot_ms"] for r in records if r["tpot_ms"] is not None]
    toks = sum(r["out_tokens"] for r in records)
    out = {
        "n": len(records),
        "percentile_method": method,
        "ttft_ms": pcts(ttft, method),
        "tpot_ms": pcts(tpot, method) if tpot else None,
        "req_s": len(records) / wall_s if wall_s > 0 else 0.0,
        "tok_s": toks / wall_s if wall_s > 0 else 0.0,
    }
    if closed_concurrency:
        steady = steady_ttfts(((r["index"], r["ttft_ms"]) for r in records), closed_concurrency)
        out["steady_ttft_ms"] = pcts(steady, method) if steady else None
    return out


def withhold_latency(*summaries) -> None:
    """Sets every latency mean and percentile of the given summaries to None: over the survivors of a run with
    failed requests they leave out the slowest, so they are withheld, not footnoted."""
    for summary in summaries:
        for f in fields(summary):
            if LATENCY_FIELD.match(f.name):
                setattr(summary, f.name, None)


def sla_verdict(summary: dict, sla_ttft_ms, sla_tpot_ms, failed: int = 0) -> list[str]:
    """Pass or fail a run against its SLA bounds; any failed request fails it."""
    if failed:
        return ["failed_requests"]
    bound = []
    if sla_ttft_ms and summary["ttft_ms"]["p99"] > sla_ttft_ms:
        bound.append("ttft_p99")
    tp = summary["tpot_ms"]
    if sla_tpot_ms and tp and tp["p99"] > sla_tpot_ms:
        bound.append("tpot_p99")
    return bound


def acceptance(reference_ids, generated_ids) -> tuple[int, float]:
    n = 0
    for a, b in zip(reference_ids, generated_ids):
        if a != b:
            break
        n += 1
    return n, (n / len(reference_ids) if reference_ids else 0.0)


def burst_recovery(records, sla_ttft_ms, window_s: float = 5.0):
    """recovery_s is the time from the worst bucket back under the SLA, else None."""
    if not records or sla_ttft_ms is None:
        return None, None
    rs = sorted(records, key=lambda r: r["arrival_s"])
    t0 = rs[0]["arrival_s"]
    buckets: dict[int, list[float]] = {}
    for r in rs:
        buckets.setdefault(int((r["arrival_s"] - t0) // window_s), []).append(r["ttft_ms"])
    p99 = {w: percentile(v, 99, "nearest") for w, v in buckets.items()}
    peak_w = max(p99, key=lambda w: p99[w])
    for w in sorted(p99):
        if w > peak_w and p99[w] <= sla_ttft_ms:
            return (w - peak_w) * window_s, p99[peak_w]
    return None, p99[peak_w]


def aggregate(
    results,
    duration_s: float,
    model: str = "",
    profile: str = "",
    concurrency: int = 0,
    load_mode: str = "",
    target_rate: float = 0.0,
    warmup_concurrency: int = 0,
    planned_turns: dict | None = None,
) -> BenchmarkSummary:
    """Summarize a run's rows; requests held out by --discard-first are in no statistic, and planned_turns says
    which sessions ran every turn."""
    excluded = sum(1 for r in results if r.excluded_from_summary)
    results = [r for r in results if not r.excluded_from_summary]
    # The whole run, from the rows: the first send to the last completion; the run's wall time only without one.
    every = _sent_intervals(results)
    if every:
        duration_s = max(e for _, e in every) - min(a for a, _ in every)

    summary = BenchmarkSummary(
        model=model,
        profile=profile,
        concurrency=concurrency,
        num_requests=len(results),
        duration_s=duration_s,
        excluded_requests=excluded,
        load_mode=load_mode,
        target_rate=target_rate,
        warmup_concurrency=warmup_concurrency,
    )

    ttfts = []
    steady_pairs = []
    tpots = []
    itls: list[float] = []
    e2els = []

    reported_cached, reported_input = 0, 0
    for pos, r in enumerate(results):
        if r.success:
            summary.successful_requests += 1
            summary.total_input_tokens += r.input_tokens
            summary.total_output_tokens += r.output_tokens
            if r.usage_reported:
                summary.usage_reported_requests += 1
            if r.server_cached_tokens is not None:
                reported_cached += r.server_cached_tokens
                reported_input += r.input_tokens

            if r.ttft is not None:
                ttfts.append(r.ttft * 1000)
                steady_pairs.append((r.request_index if r.request_index is not None else pos, r.ttft * 1000))
            if r.tpot is not None:
                tpots.append(r.tpot * 1000)
            if r.itl:
                itls.extend(t * 1000 for t in r.itl)
            if r.e2el is not None:
                e2els.append(r.e2el * 1000)
        else:
            # Failed requests stay out of percentiles; counted by kind so a censored tail shows.
            summary.failed_requests += 1
            kind = r.error_kind or "unknown"
            summary.error_kinds[kind] = summary.error_kinds.get(kind, 0) + 1
            if kind == "timeout":
                summary.timeout_requests += 1
            if r.ttft is not None:
                summary.failed_with_partial_ttft += 1
            if r.error:
                summary.errors.append(r.error)

    window_s, summary.measured_window = duration_s, "run wall time"
    timed = [(sent_at(r), r.completed_at_s) for r in results]
    spans = [(a, b) for a, b in timed if a is not None and b is not None]
    if spans:
        window_s = max(e for _, e in spans) - min(s for s, _ in spans)
        summary.measured_window = "first send to last completion"
    summary.measured_window_s = window_s

    # The served rate counts sessions that ran every planned turn successfully, not sessions that sent something.
    by_session: dict = {}
    for r in results:
        if r.session_id is not None:
            by_session.setdefault(r.session_id, []).append(r)
    completed = [
        sid
        for sid, rs in by_session.items()
        if all(r.success for r in rs) and (planned_turns is None or len(rs) == planned_turns.get(sid))
    ]
    summary.sessions_completed = len(completed)
    summary.sessions_failed = len(by_session) - len(completed)
    if completed and window_s > 0:
        summary.session_throughput = len(completed) / window_s

    if window_s > 0:
        summary.request_throughput = summary.successful_requests / window_s
        summary.input_token_throughput = summary.total_input_tokens / window_s
        summary.output_token_throughput = summary.total_output_tokens / window_s
        summary.total_token_throughput = (summary.total_input_tokens + summary.total_output_tokens) / window_s

    busy_s, mean_inflight, max_inflight = _busy_time_and_load(results)
    summary.busy_time_s = busy_s
    summary.mean_inflight_requests = mean_inflight
    summary.max_inflight_requests = max_inflight
    first_half, second_half = _inflight_halves(results)
    summary.mean_inflight_first_half = first_half
    summary.mean_inflight_second_half = second_half
    if busy_s > 0:
        summary.busy_request_throughput = summary.successful_requests / busy_s
        summary.busy_input_token_throughput = summary.total_input_tokens / busy_s
        summary.busy_output_token_throughput = summary.total_output_tokens / busy_s
        summary.busy_total_token_throughput = (summary.total_input_tokens + summary.total_output_tokens) / busy_s

    if ttfts:
        summary.mean_ttft_ms = statistics.mean(ttfts)
        summary.median_ttft_ms = statistics.median(ttfts)
        summary.p90_ttft_ms = percentile(ttfts, 90, "linear")
        summary.p99_ttft_ms = percentile(ttfts, 99, "linear")
        # Single-turn runs only: a session run's request index is session-major, not dispatch order, and its
        # steady numbers come from steady_section.
        steady = steady_ttfts(steady_pairs, concurrency) if load_mode == "closed-loop" and not by_session else None
        if steady:
            summary.steady_median_ttft_ms = statistics.median(steady)
            summary.steady_p99_ttft_ms = percentile(steady, 99, "linear")

    if tpots:
        summary.mean_tpot_ms = statistics.mean(tpots)
        summary.median_tpot_ms = statistics.median(tpots)
        summary.p90_tpot_ms = percentile(tpots, 90, "linear")
        summary.p99_tpot_ms = percentile(tpots, 99, "linear")

    if itls:
        summary.mean_itl_ms = statistics.mean(itls)
        summary.median_itl_ms = statistics.median(itls)
        summary.p90_itl_ms = percentile(itls, 90, "linear")
        summary.p99_itl_ms = percentile(itls, 99, "linear")
        summary.itl_coalesced_frac = sum(t < ITL_COALESCED_MS for t in itls) / len(itls)

    if e2els:
        summary.mean_e2el_ms = statistics.mean(e2els)
        summary.median_e2el_ms = statistics.median(e2els)
        summary.p90_e2el_ms = percentile(e2els, 90, "linear")
        summary.p99_e2el_ms = percentile(e2els, 99, "linear")

    if reported_input > 0:
        summary.server_cached_tokens = reported_cached
        summary.server_cache_hit_rate = reported_cached / reported_input

    return summary


@dataclass
class TurnSummary:
    turn_index: int
    num_requests: int = 0
    successful: int = 0
    mean_ttft_ms: float = 0.0
    median_ttft_ms: float = 0.0
    p90_ttft_ms: float = 0.0
    p99_ttft_ms: float = 0.0
    mean_tpot_ms: float = 0.0
    median_tpot_ms: float = 0.0
    mean_e2el_ms: float = 0.0
    median_e2el_ms: float = 0.0
    avg_input_tokens: float = 0.0
    avg_output_tokens: float = 0.0
    median_input_tokens: float = 0.0
    median_output_tokens: float = 0.0
    avg_new_prefill_tokens: float = 0.0
    median_new_prefill_tokens: float = 0.0
    avg_cached_context_tokens: float = 0.0
    median_cached_context_tokens: float = 0.0
    avg_cache_hit_rate: float = 0.0
    median_cache_hit_rate: float = 0.0
    avg_block_aligned_new_prefill_tokens: float = 0.0
    median_block_aligned_new_prefill_tokens: float = 0.0
    avg_block_aligned_cached_context_tokens: float = 0.0
    median_block_aligned_cached_context_tokens: float = 0.0
    avg_block_aligned_cache_hit_rate: float = 0.0
    median_block_aligned_cache_hit_rate: float = 0.0
    avg_uncached_prefix_tail_tokens: float = 0.0
    median_uncached_prefix_tail_tokens: float = 0.0
    # Engine-reported cached share of the prompt; None when the server reported nothing for this turn.
    median_server_cache_hit_rate: float | None = None
    median_client_queue_wait_ms: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def aggregate_per_turn(results_by_turn: dict[int, list]) -> list[TurnSummary]:
    summaries = []
    for turn_idx in sorted(results_by_turn.keys()):
        results = results_by_turn[turn_idx]
        if not results:
            continue

        ts = TurnSummary(turn_index=turn_idx)
        ts.num_requests = len(results)

        ttfts = []
        tpots = []
        e2els = []
        input_toks = []
        output_toks = []
        new_prefill_toks = []
        cached_context_toks = []
        cache_hit_rates = []
        block_new_prefill_toks = []
        block_cached_context_toks = []
        block_cache_hit_rates = []
        uncached_prefix_tail_toks = []
        server_hit_rates = []
        client_queue_waits = []

        for r in results:
            if r.success:
                if r.server_cached_tokens is not None and r.input_tokens > 0:
                    server_hit_rates.append(r.server_cached_tokens / r.input_tokens)
                ts.successful += 1
                if r.ttft is not None:
                    ttfts.append(r.ttft * 1000)
                if r.tpot is not None:
                    tpots.append(r.tpot * 1000)
                if r.e2el is not None:
                    e2els.append(r.e2el * 1000)
                input_toks.append(r.input_tokens)
                output_toks.append(r.output_tokens)
                if r.new_prefill_tokens is not None:
                    new_prefill_toks.append(r.new_prefill_tokens)
                if r.cached_context_tokens is not None:
                    cached_context_toks.append(r.cached_context_tokens)
                if r.cache_hit_rate is not None:
                    cache_hit_rates.append(r.cache_hit_rate)
                if r.block_aligned_new_prefill_tokens is not None:
                    block_new_prefill_toks.append(r.block_aligned_new_prefill_tokens)
                if r.block_aligned_cached_context_tokens is not None:
                    block_cached_context_toks.append(r.block_aligned_cached_context_tokens)
                if r.block_aligned_cache_hit_rate is not None:
                    block_cache_hit_rates.append(r.block_aligned_cache_hit_rate)
                if r.uncached_prefix_tail_tokens is not None:
                    uncached_prefix_tail_toks.append(r.uncached_prefix_tail_tokens)
                if r.client_queue_wait_s is not None:
                    client_queue_waits.append(r.client_queue_wait_s * 1000)

        if ttfts:
            ts.mean_ttft_ms = statistics.mean(ttfts)
            ts.median_ttft_ms = statistics.median(ttfts)
            ts.p90_ttft_ms = percentile(ttfts, 90, "linear")
            ts.p99_ttft_ms = percentile(ttfts, 99, "linear")
        if tpots:
            ts.mean_tpot_ms = statistics.mean(tpots)
            ts.median_tpot_ms = statistics.median(tpots)
        if e2els:
            ts.mean_e2el_ms = statistics.mean(e2els)
            ts.median_e2el_ms = statistics.median(e2els)
        if input_toks:
            ts.avg_input_tokens = statistics.mean(input_toks)
            ts.median_input_tokens = statistics.median(input_toks)
        if output_toks:
            ts.avg_output_tokens = statistics.mean(output_toks)
            ts.median_output_tokens = statistics.median(output_toks)
        if new_prefill_toks:
            ts.avg_new_prefill_tokens = statistics.mean(new_prefill_toks)
            ts.median_new_prefill_tokens = statistics.median(new_prefill_toks)
        if cached_context_toks:
            ts.avg_cached_context_tokens = statistics.mean(cached_context_toks)
            ts.median_cached_context_tokens = statistics.median(cached_context_toks)
        if cache_hit_rates:
            ts.avg_cache_hit_rate = statistics.mean(cache_hit_rates)
            ts.median_cache_hit_rate = statistics.median(cache_hit_rates)
        if block_new_prefill_toks:
            ts.avg_block_aligned_new_prefill_tokens = statistics.mean(block_new_prefill_toks)
            ts.median_block_aligned_new_prefill_tokens = statistics.median(block_new_prefill_toks)
        if block_cached_context_toks:
            ts.avg_block_aligned_cached_context_tokens = statistics.mean(block_cached_context_toks)
            ts.median_block_aligned_cached_context_tokens = statistics.median(block_cached_context_toks)
        if block_cache_hit_rates:
            ts.avg_block_aligned_cache_hit_rate = statistics.mean(block_cache_hit_rates)
            ts.median_block_aligned_cache_hit_rate = statistics.median(block_cache_hit_rates)
        if uncached_prefix_tail_toks:
            ts.avg_uncached_prefix_tail_tokens = statistics.mean(uncached_prefix_tail_toks)
            ts.median_uncached_prefix_tail_tokens = statistics.median(uncached_prefix_tail_toks)
        if server_hit_rates:
            ts.median_server_cache_hit_rate = statistics.median(server_hit_rates)
        if client_queue_waits:
            ts.median_client_queue_wait_ms = statistics.median(client_queue_waits)

        summaries.append(ts)
    return summaries


# Gates return (verdict, message): "pass", "warn" or "abort"; message None on pass.


def success_rate_gate(summary, min_rate: float, not_sent: int = 0) -> tuple[str, str | None]:
    """Abort a run whose success rate over planned turns is under the floor; unsent turns count as failed."""
    if summary.num_requests == 0:
        return "abort", f"ABORT: No requests completed. Minimum success rate: {min_rate:.0%}"
    planned = summary.num_requests + not_sent
    rate = summary.successful_requests / planned
    if rate < min_rate:
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(summary.error_kinds.items()))
        return "abort", (
            f"ABORT: Success rate {rate:.1%} below minimum {min_rate:.0%} "
            f"({summary.successful_requests}/{planned}); failures: {kinds}"
        )
    return "pass", None


def usage_gate(summary, allow_missing: bool) -> tuple[str, str | None]:
    """Every successful response must carry a usage block with prompt_tokens and completion_tokens: a token count
    not from the server is a guess, and throughputs built on a zero are understated."""
    missing = summary.successful_requests - summary.usage_reported_requests
    if summary.successful_requests == 0 or missing == 0:
        return "pass", None
    what = (
        f"{missing} of {summary.successful_requests} successful responses carried no usage block "
        "with both prompt_tokens and completion_tokens"
    )
    if allow_missing:
        return "warn", (
            f"WARNING: {what}; their token counts are zero-filled and every throughput "
            "is understated. Continuing because --allow-missing-usage was passed."
        )
    return "abort", (
        f"ABORT: {what}, so their token counts and every throughput built on them "
        "would be 0 rather than measured. The server must honour stream_options.include_usage. "
        "Pass --allow-missing-usage to record the run anyway."
    )


def transient_gate(num_requests: int, concurrency: int) -> tuple[str, str | None]:
    """It is all startup wave and drain."""
    if concurrency <= 1 or num_requests <= 0:
        return "pass", None
    per_slot = num_requests / concurrency
    if per_slot >= 4:
        return "pass", None
    return "warn", "\n".join(
        [
            f"WARNING: only {per_slot:.1f} requests per concurrency slot "
            f"({num_requests} requests at concurrency {concurrency}).",
            "         The run is dominated by the startup wave and the drain tail, with no",
            "         steady-state middle. --discard-first cannot recover it; raise --num-requests",
            f"         to at least {concurrency * 8} for a settled measurement.",
        ]
    )


def first_error(results) -> str:
    for r in results:
        if r is not None and not r.success and r.error:
            return str(r.error)
    return "no error text recorded"


def _ms_cell(value) -> str:
    return f"{'withheld':>10}" if value is None else f"{value:>8.1f}ms"


def print_multi_turn_summary(turn_summaries: list, overall: BenchmarkSummary) -> None:
    print_summary(overall)
    print(f"{'=' * 98}")
    print(" Per-Turn Breakdown (Max hit: the prompt share an ideal cache could reuse; Server hit: what it did)")
    print(f"{'=' * 98}")
    print(
        f" {'Turn':>4}  {'Reqs':>5}  {'Avg ISL':>8}  {'New p50':>8}  {'Max hit':>7}  {'Srv hit':>7}  "
        f"{'TTFT p50':>9}  {'TTFT p90':>9}  {'TPOT p50':>9}  {'E2EL p50':>9}"
    )
    print(
        f" {'─' * 4}  {'─' * 5}  {'─' * 8}  {'─' * 8}  {'─' * 7}  {'─' * 7}  {'─' * 9}  {'─' * 9}  {'─' * 9}  {'─' * 9}"
    )
    for ts in turn_summaries:
        server = (
            "    n/a" if ts.median_server_cache_hit_rate is None else f"{ts.median_server_cache_hit_rate * 100:>6.0f}%"
        )
        print(
            f" {ts.turn_index + 1:>4}  {ts.successful:>5}  {ts.avg_input_tokens:>8.0f}  "
            f"{ts.median_new_prefill_tokens:>8.0f}  {ts.median_cache_hit_rate * 100:>6.0f}%  {server}  "
            f"{_ms_cell(ts.median_ttft_ms)}  {_ms_cell(ts.p90_ttft_ms)}  "
            f"{_ms_cell(ts.median_tpot_ms)}  {_ms_cell(ts.median_e2el_ms)}"
        )
    print(f"{'=' * 98}\n")


def print_summary(s: BenchmarkSummary) -> None:
    print(f"\n{'=' * 52}")
    print(f" Benchmark Results: {s.profile} | concurrency={s.concurrency}")
    print(f"{'=' * 52}")
    print(f" Model:                    {s.model}")
    print(f" Duration:                 {s.duration_s:.2f}s")
    print(f" Rates over:               {s.measured_window_s:.2f}s, {s.measured_window}")
    print(f" Requests:                 {s.successful_requests} ok / {s.failed_requests} failed")
    if s.excluded_requests:
        print(f" Held out (--discard-first): {s.excluded_requests} request(s); window {s.measured_window_s:.2f}s")
    busy_pct = f" ({100.0 * s.busy_time_s / s.measured_window_s:.1f}% of window)" if s.measured_window_s > 0 else ""
    print(f" Busy time:                {s.busy_time_s:.2f}s{busy_pct}")
    print(
        f" Mean in-flight requests:  {s.mean_inflight_requests:.1f} "
        f"(peak {s.max_inflight_requests}; "
        f"1st half {s.mean_inflight_first_half:.1f} -> "
        f"2nd half {s.mean_inflight_second_half:.1f})"
    )
    print(f" Request throughput:       {s.request_throughput:.2f} req/s (busy: {s.busy_request_throughput:.2f})")
    print(
        f" Input token throughput:   {s.input_token_throughput:.0f} tok/s (busy: {s.busy_input_token_throughput:.0f})"
    )
    print(
        f" Output token throughput:  {s.output_token_throughput:.0f} tok/s (busy: {s.busy_output_token_throughput:.0f})"
    )
    print(
        f" Total token throughput:   {s.total_token_throughput:.0f} tok/s (busy: {s.busy_total_token_throughput:.0f})"
    )
    if s.load_mode == "open-loop" and s.target_rate > 0:
        if s.sessions_completed:
            served, unit = s.session_throughput, "sess/s"
        else:
            served, unit = s.request_throughput, "req/s"
        # Overload shows as in-flight growth or served under 0.75x offered.
        growing = s.mean_inflight_first_half > 0.5 and s.mean_inflight_second_half > 1.5 * s.mean_inflight_first_half
        rate_short = served < 0.75 * s.target_rate
        print(
            f" NOTE: offered {s.target_rate:.2f} {unit}, served {served:.2f} {unit} "
            f"({served / s.target_rate * 100:.0f}% of offered; mean in-flight "
            f"{s.mean_inflight_requests:.1f})."
        )
        if rate_short or growing:
            why = []
            if rate_short:
                why.append("served rate fell short of offered")
            if growing:
                why.append("in-flight grew through the run")
            print(f"       The server did NOT keep up ({'; '.join(why)}).")
            print("       Arrivals queued and the latency figures include that backlog.")
            print("       This is a saturation point, not a steady-state latency figure.")
        else:
            print("       In-flight stayed bounded, so the run is arrival-limited: this")
            print("       measures latency at that rate, NOT capacity. Raise")
            print("       --target-rate to find saturation.")
    elif s.concurrency and s.mean_inflight_requests < 0.7 * s.concurrency:
        print(f" NOTE: mean in-flight ({s.mean_inflight_requests:.1f}) is well below concurrency ({s.concurrency}).")
        print("       The server was idle or draining for much of the run, so the")
        print("       throughput above reflects the schedule, not its capacity.")

    # Growing in-flight means arrivals outran departures.
    _f, _s2 = s.mean_inflight_first_half, s.mean_inflight_second_half
    if _f > 0.5 and _s2 > 1.5 * _f:
        print(f" WARNING: in-flight grew {_f:.1f} -> {_s2:.1f} across the run ({_s2 / _f:.1f}x).")
        print("          The queue never stabilised, so these averages depend on run")
        print("          length and are not a steady-state measurement. Lower the")
        print("          offered load, or run long enough to reach equilibrium.")

    # Steady decode has TPOT mean near median; a higher mean means stalls.
    if s.median_tpot_ms and s.mean_tpot_ms and s.mean_tpot_ms > 2.0 * s.median_tpot_ms:
        print(
            f" WARNING: TPOT mean ({s.mean_tpot_ms:.1f} ms) is "
            f"{s.mean_tpot_ms / s.median_tpot_ms:.1f}x its median "
            f"({s.median_tpot_ms:.1f} ms)."
        )
        print("          Decode was intermittently stalled rather than uniformly slow.")
        print("          Usual causes: kernel JIT at an unwarmed batch shape, scheduler")
        print("          preemption, or host stalls. The median is the reliable figure.")

    # Kernel JIT compiles per batch shape: a width beyond warmup compiles during measurement.
    if s.warmup_concurrency and s.max_inflight_requests > s.warmup_concurrency:
        print(
            f" WARNING: peak in-flight ({s.max_inflight_requests}) exceeded the warmup width ({s.warmup_concurrency})."
        )
        print("          Batch shapes past the warmup width may have compiled during")
        print(f"          measurement. Re-run with --warmup-concurrency >= {s.max_inflight_requests}.")
    print(f"{'─' * 52}")
    if s.mean_ttft_ms is None:
        print(" Latency:                  withheld (failed requests; the survivors leave out the slowest)")
    else:
        for label, name in (("TTFT ", "ttft"), ("TPOT ", "tpot"), ("ITL  ", "itl"), ("E2EL ", "e2el")):
            values = [getattr(s, f"{k}_{name}_ms") for k in ("mean", "median", "p90", "p99")]
            print(f" {label} mean/p50/p90/p99:   {' / '.join(f'{v:.1f}' for v in values)} ms")
            if name == "ttft" and s.steady_median_ttft_ms is not None:
                print(f" TTFT  steady p50/p99:     {s.steady_median_ttft_ms:.1f} / {s.steady_p99_ttft_ms:.1f} ms")
    print(f"{'=' * 52}\n")
    if s.itl_coalesced_frac > ITL_COALESCED_WARN_FRAC:
        print(f" WARNING: {s.itl_coalesced_frac:.1%} of inter-token gaps are under {ITL_COALESCED_MS} ms.")
        print("          The client event loop fell behind and stamped several tokens together,")
        print("          so ITL and TPOT are distorted. Lower the concurrency or add client processes.\n")
    if s.timeout_requests:
        pct = 100.0 * s.timeout_requests / s.num_requests if s.num_requests else 0.0
        print(f" WARNING: {s.timeout_requests} request(s) ({pct:.1f}%) hit the client timeout and were cut off.")
        print("          The percentiles above EXCLUDE them, so the latency tail is")
        print("          censored and biased low. Raise --timeout or lower the load")
        print("          before treating this cell as ground truth.\n")
    if s.successful_requests and not s.usage_reported_requests:
        print(" WARNING: no successful request carried a usage block. Token counts")
        print("          and all throughput figures above are zero-filled, not measured.\n")
    if s.error_kinds:
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(s.error_kinds.items()))
        print(f" Failure kinds: {kinds}")
        if s.failed_with_partial_ttft:
            print(
                f" ({s.failed_with_partial_ttft} failed request(s) recorded a partial "
                f"TTFT; see per_request in the result JSON)"
            )
    if s.errors:
        print(f" Errors ({len(s.errors)} total, first {min(3, len(s.errors))}):")
        for e in s.errors[:3]:
            print(f"   {e}")
        print()


# Only on a server with spec decoding. QuettaServe's api names DeepSeek-V4.1's drafts as vLLM does, under its own
# namespace; the first namespace with all three counters is the server's.
SPEC_COUNTERS = {
    "accepted_tokens": "spec_decode_num_accepted_tokens",
    "draft_tokens": "spec_decode_num_draft_tokens",
    "drafts": "spec_decode_num_drafts",
}
SPEC_NAMESPACES = ("vllm:", "quettaserve:")

# name{labels} value [timestamp]; label values may hold escaped quotes.
SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text):
    """Unparsable lines are skipped."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = SAMPLE.match(line)
        if not m:
            continue
        name, labels, value = m.groups()
        try:
            value = float(value)
        except ValueError:
            continue
        key = (name, tuple(sorted(LABEL.findall(labels)))) if labels else name
        out[key] = value
    return out


def counter_total(metrics, name):
    """Counts both X and X_total."""
    names = (name, name + "_total")
    vals = [v for k, v in metrics.items() if (k[0] if isinstance(k, tuple) else k) in names]
    return sum(vals) if vals else None


def spec_decode_counts(metrics):
    for namespace in SPEC_NAMESPACES:
        counts = {key: counter_total(metrics, namespace + name) for key, name in SPEC_COUNTERS.items()}
        if None not in counts.values():
            return counts
    return None


# Event k>0 arrives at t_first_wall + sum(deltas_ms[:k])/1e3.
def summarize_cell(records: list[dict], min_samples: int = 64, lag_limit_ms: float = 2.0) -> dict:
    if not records:
        raise ValueError("empty cell")
    b = len(records)
    firsts, lasts, ev_walls = [], [], []
    for r in records:
        ts = [r["t_first_wall"]]
        for d in r["deltas_ms"]:
            ts.append(ts[-1] + d / 1e3)
        ev_walls.append(ts)
        firsts.append(ts[0])
        lasts.append(ts[-1])
    w_lo, w_hi = max(firsts), min(lasts)
    steady_window_s = w_hi - w_lo

    per_req_p50, per_req_progress, per_req_n = [], [], []
    coalesced = total_deltas = 0
    for ts in ev_walls:
        # Delta k (event k to k+1) is in the window only if both ends are.
        din = [(ts[k + 1] - ts[k]) * 1e3 for k in range(len(ts) - 1) if ts[k] >= w_lo and ts[k + 1] <= w_hi]
        idx_in = [k + 1 for k in range(len(ts)) if w_lo <= ts[k] <= w_hi]  # 1-based token index
        per_req_n.append(len(din))
        if din:
            per_req_p50.append(statistics.median(din))
            coalesced += sum(1 for d in din if d < 0.5)
            total_deltas += len(din)
        if idx_in:
            per_req_progress.append(statistics.median(idx_in))

    lag_p99 = max((float(r.get("lag_p99_ms") or 0.0) for r in records), default=0.0)
    status = "ok"
    if steady_window_s <= 0 or len(per_req_p50) < b or min(per_req_n) < min_samples:
        status = "check"
    if lag_p99 > lag_limit_ms:
        status = "check"

    prompt = int(records[0]["prompt_tokens"])
    progress = statistics.median(per_req_progress) if per_req_progress else 0.0
    return {
        "batch_size": b,
        "context_len": int(round(prompt + progress)),  # effective context, the grid axis
        "decode_step_ms": round(statistics.median(per_req_p50), 4) if per_req_p50 else 0.0,
        "validation_status": status,
        "nominal_T": int(records[0].get("nominal_T", 0)),
        "prompt_tokens": prompt,
        "osl": int(records[0]["osl"]),
        "n_samples": min(per_req_n) if per_req_n else 0,  # min in-window deltas per request
        "steady_window_s": round(steady_window_s, 3),
        "median_inwindow_progress": round(progress, 1),
        "p99_loop_lag_ms": round(lag_p99, 3),
        "coalesce_frac": round(coalesced / total_deltas, 4) if total_deltas else 0.0,
        "itl_p50_spread_ms": round(max(per_req_p50) - min(per_req_p50), 4) if per_req_p50 else 0.0,
    }


SUMMARY_FIELDS = [
    "batch_size",
    "context_len",
    "decode_step_ms",
    "validation_status",
    "nominal_T",
    "prompt_tokens",
    "osl",
    "n_samples",
    "steady_window_s",
    "median_inwindow_progress",
    "p99_loop_lag_ms",
    "coalesce_frac",
    "itl_p50_spread_ms",
]
