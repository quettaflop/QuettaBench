"""Send a Trace's requests through a Driver; one RequestResult row per request."""

import asyncio
import collections
import ctypes
import dataclasses
import gc
import hashlib
import itertools
import json
import math
import os
import secrets
import sys
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from huggingface_hub import snapshot_download, try_to_load_from_cache
from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

from ..config.schema import ConfigError, WorkloadCfg
from ..engines.checkpoint import WEIGHT_SUFFIXES, hub_cache_dir
from ..engines.drivers import HttpDriver, PrefixCacheResetError
from ..metrics.results import goodput_probe_line, grid_event_line, print_grid_tag_lines, print_summary_tag_lines
from ..metrics.step_fit import GIB, fit, fit_run
from ..metrics.summary import (
    MIN_RECYCLED_WINDOW_S,
    PERCENTILE_METHOD,
    SPEC_NOT_TOTALLED,
    BenchmarkSummary,
    RequestResult,
    acceptance,
    aggregate,
    aggregate_per_turn,
    annotate_multi_turn_cache_estimate,
    annotate_request_observability,
    burst_recovery,
    first_error,
    first_plays,
    percentile,
    print_multi_turn_summary,
    print_summary,
    sla_verdict,
    steady_section,
    success_rate_gate,
    summarize_serve,
    tpot_ms,
    transient_gate,
    ttft_activity,
    usage_gate,
    window_requests,
    withhold_latency,
    withhold_throughput,
)
from ..workloads.arrival import offered_rate, parse_arrival, rebase_arrivals
from ..workloads.base import Request
from ..workloads.plan import freeze, sent_digest, spliced_at
from ..workloads.sessions import PLAY_RULES, SessionTrace, inter_turn_wait_s, play, sleep_until_elapsed

TRACE_REQUEST_ID_PREFIX = "agenticbench"
IDENTITY_EXIT = 3
DEFAULT_WORKLOAD = WorkloadCfg()
RESERVE_GIB = 5.0  # Per GPU, held back from the KV budget for activations and graphs.
TEXT_TOKENS = 64
# A recycled replay ends after this many failures in a row (the agent count when larger): a failed play returns at
# once, so a dead server would pile up failed plays; 8 is past any blip and under a second of a dead server.
DEAD_SERVER_STREAK = 8


class RunAborted(Exception):
    """The message is the ABORT line; status is the run's run_status."""

    status = "aborted"


class ServerStalled(RunAborted):
    """Requests were in flight and the server sent nothing on any of them for mode.stall_abort_s."""

    status = "failed"


@asynccontextmanager
async def no_limit():
    yield


@dataclass
class Summary:
    core: BenchmarkSummary | None
    rows: list
    turns: list = field(default_factory=list)
    sections: dict = field(default_factory=dict)
    status: str = "ok"
    reason: str | None = None

    def to_dict(self):
        out = {**(self.core.to_dict() if self.core else {}), **self.sections}
        if self.turns:
            out["per_turn"] = [t.to_dict() for t in self.turns]
        return out


def make_trace_request_id(
    *,
    profile_name: str,
    concurrency: int,
    session_id: int,
    turn_index: int,
    request_index: int,
) -> str:
    return (
        f"{TRACE_REQUEST_ID_PREFIX}__p={profile_name}"
        f"__c={concurrency}"
        f"__t={turn_index}"
        f"__s={session_id}"
        f"__i={request_index}"
    )


def trace_name(trace) -> str:
    meta = trace.source_meta()
    return getattr(trace, "named", None) or meta.get("profile") or meta.get("path", "")


def sampling(mode, request) -> dict:
    """Sampling params for the driver; min_tokens enforces exact output length."""
    out = {
        "ignore_eos": mode.ignore_eos or mode.exact_output_length,
        "temperature": mode.temperature,
        "seed": mode.sampling_seed,
        "min_tokens": (request.max_tokens or 0) if mode.exact_output_length else 0,
    }
    if mode.pin_sampling:
        out["pin_sampling"] = True
    return {**out, "chunk_usage": True} if mode.chunk_usage else out


def stamp_arrivals(trace, workload):
    """Stamp an injected schedule on arrival_ts before the plan is frozen, so it joins the workload hash."""
    reqs = trace.requests()
    injected = parse_arrival(workload.arrival, len(reqs), workload.seed)
    for r, t in zip(reqs, injected or ()):
        r.arrival_ts = round(t, 6)
    return injected


def arrival_offsets(trace, workload) -> list:
    """Send offsets for an open-loop run: the injected schedule or the trace's arrivals, scaled by speed."""
    injected = stamp_arrivals(trace, workload)
    if injected is None:
        return rebase_arrivals([r.arrival_ts for r in trace.requests()], workload.speed)
    return [t / workload.speed for t in injected]


def note_client_stall(result, stall):
    """Record how much client stall overlaps a request, to bound its ttft and e2el."""
    if stall is not None and result.sent_perf_s is not None and result.e2el is not None:
        result.client_stall_s = stall(result.sent_perf_s, result.sent_perf_s + result.e2el)
        if result.ttft is not None:
            result.client_stall_ttft_s = stall(result.sent_perf_s, result.sent_perf_s + result.ttft)


def enforce_first_chunk(result):
    """A reply with no token chunk (none its endpoint's ttft_rule counts) has no TTFT and no token timing: a failed
    request, not one timed by its e2el, as vllm bench serve fails it."""
    if result.success and result.ttft is None:
        result.success = False
        result.error = "the reply carried no token chunk"
        result.error_kind = "empty_reply"


def enforce_usage(mode, result):
    """A reply that did not report both prompt_tokens and completion_tokens in a usage block is a failed request,
    unless mode.allow_missing_usage records it with each missing count as 0."""
    if result.success and not result.usage_reported and not mode.allow_missing_usage:
        result.success = False
        result.error = "the reply did not report both prompt_tokens and completion_tokens in a usage block"
        result.error_kind = "missing_usage"


def enforce_output_length(mode, request, result):
    """exact_output_length: a reply shorter than planned is a failed request, not a faster one."""
    if mode.exact_output_length and result.success and result.output_tokens != request.max_tokens:
        result.success = False
        result.error = f"{result.output_tokens} output tokens, {request.max_tokens} planned"
        result.error_kind = "short_output"


async def gather_cancel_on_error(*aws):
    """asyncio.gather, except that the first error cancels the others: a run that stops sends nothing more."""
    tasks = [asyncio.ensure_future(a) for a in aws]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def abort_on_client_error(result):
    """A client_error is qbench failing its own request, which no server causes: the run stops at the first one
    rather than measure on with a broken client."""
    if result.error_kind == "client_error":
        raise RunAborted(f"ABORT: the client failed a request: {result.error}")


async def unless_server_stalls(work, driver, limit_s):
    """Await work, unless requests are in flight and the server has sent nothing on any of them for limit_s: a hung
    engine behind a live HTTP front end holds every stream open, and each would wait out mode.timeout."""
    task = asyncio.ensure_future(work)
    try:
        while not task.done():
            quiet = driver.quiet_s()
            if quiet >= limit_s:
                raise ServerStalled(
                    f"ABORT: the server stalled: {driver.in_flight} requests in flight and nothing from it for "
                    f"{quiet:.1f} s (mode.stall_abort_s={limit_s:g})"
                )
            await asyncio.wait({task}, timeout=limit_s - quiet)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def warmup(trace, driver, mode, count, multi_turn):
    """So connections exist before timing; abort when none succeeds."""
    if multi_turn and not mode.reset_prefix_cache:
        # Multi-turn warmup duplicates measured prompts rather than consuming them.
        print("WARNING: multi-turn warmup replays prompts the measured run will also send,")
        print("         so the cache starts warm and turn-1 TTFT is understated. For a cold first")
        print("         turn, --set mode.reset_prefix_cache=true empties the cache after warmup;")
        print("         --set mode.warmup=0 sends no warmup but keeps what earlier runs cached.")
    width = mode.warmup_concurrency or mode.concurrency
    print(f"Warming up with {count} profile requests at concurrency {width}...")
    slots = asyncio.Semaphore(width)

    async def one(request):
        async with slots:
            return await driver.send(request, **sampling(mode, request))

    results = await asyncio.gather(*(one(r) for r in trace.warmup_requests(count)), return_exceptions=True)
    if raised := [r for r in results if isinstance(r, BaseException)]:
        # A driver turns what the server does into a failed result, so what raises is the client's own error.
        for error in dict.fromkeys(f"{type(e).__name__}: {e}" for e in raised):
            print(f"Warmup request raised {error}")
        raise raised[0]
    for r in results:
        if isinstance(r, RequestResult):
            abort_on_client_error(r)
    ok = sum(1 for r in results if not isinstance(r, BaseException) and r is not None and r.success)
    print(f"Warmup done: {ok}/{len(results)} succeeded.")
    if ok == 0:
        raise RunAborted(
            "ABORT: every warmup request failed. The server is not serving "
            "this profile; check the server log before benchmarking."
        )


def emitter(mode, writer, probe=None):
    basis = "arrival" if mode.load == "open" else "slot"
    tag = {} if probe is None else {"probe": probe}

    def emit(request, result):
        result.ttft_basis = basis
        if request.output_token_ids and result.generated_token_ids is not None:
            result.accepted_tokens = acceptance(request.output_token_ids, result.generated_token_ids)[0]
        writer.append(result, **tag)

    return emit


def completed_at(result, run_start):
    """Time the reply finished on the run clock, before an HTTP driver drains its connection for reuse."""
    if result.sent_perf_s is not None and result.stream_closed_s is not None:
        return result.sent_perf_s - run_start + result.stream_closed_s
    return time.perf_counter() - run_start


async def replay(trace, driver, mode, emit, offsets, request_id, executed, replay_rows, plan=None, stall=None):
    """Replay a single-turn trace; fills executed with each sent digest for the identity check."""
    open_loop = mode.load == "open"
    slots = asyncio.Semaphore(mode.concurrency)
    reqs = trace.requests()
    rows: list = [None] * len(reqs)
    replay_rows["served"] = rows
    start = time.perf_counter()

    async def dispatch(i, request, at):
        delay = at - (time.perf_counter() - start)
        if delay > 0:
            await asyncio.sleep(delay)
        dispatched = time.perf_counter() - start
        async with no_limit() if open_loop else slots:
            granted = time.perf_counter() - start
            executed[i] = sent_digest(request)
            result = await driver.send(request, request_id=request_id(i, 0, i), **sampling(mode, request))
        result.sent_digest = executed[i]
        annotate_request_observability(
            result,
            request_index=i,
            request=request,
            scheduled_at_s=at,
            dispatch_started_at_s=dispatched,
            semaphore_acquired_at_s=granted,
            completed_at_s=completed_at(result, start),
            run_start=start,
        )
        note_client_stall(result, stall)
        enforce_first_chunk(result)
        enforce_usage(mode, result)
        enforce_output_length(mode, request, result)
        if i < mode.discard_first:
            result.excluded_from_summary = True
        emit(request, result)
        rows[i] = (request, result)
        abort_on_client_error(result)

    await gather_cancel_on_error(*(dispatch(i, r, t) for i, (r, t) in enumerate(zip(reqs, offsets))))
    fail = sum(1 for _, r in rows if not r.success)
    if fail > 0 and fail >= len(reqs) * 0.9:
        raise RunAborted(
            f"ABORT: {fail}/{len(reqs)} requests failed "
            f"({fail / len(reqs) * 100:.0f}%). "
            f"Server may not be functional. Check server logs."
        )
    return rows, start


def server_counters(driver):
    counters = getattr(driver, "spec_decode_counters", None)
    return counters() if counters else None


# Sampling period for loop lag; fine enough to catch a 5 ms stall.
LOOP_LAG_INTERVAL_S = 0.01
# Steady TTFT is withheld above this window p99 loop lag: every timestamp in the window is read off that loop.
LOOP_LAG_LIMIT_MS = 5.0
# A run freezes what has survived every this many seconds, so a full gc pass scans only what was allocated since.
GC_FREEZE_INTERVAL_S = 1.0


# Loop-lag percentiles are not linear: each is the first sample, in order, whose wall time brings the total to that
# share. The lag gates' limits were set on them.
LOOP_LAG_METHOD = "time-weighted upper rank"


def loop_lag_ms(samples) -> dict | None:
    """Loop lag percentiles for the client section and the window gates, each sample weighted by the wall time it
    spans so a 1 s stall weighs 1 s rather than one sample."""
    if not samples:
        return None
    spans = sorted((lag, LOOP_LAG_INTERVAL_S + lag) for _, lag in samples)
    total = sum(w for _, w in spans)

    def at(q):
        acc = 0.0
        for lag, w in spans:
            acc += w
            if acc >= q * total:
                return lag * 1000
        return spans[-1][0] * 1000

    mean = sum(lag * w for lag, w in spans) / total * 1000
    return {"50": at(0.5), "99": at(0.99), "max": spans[-1][0] * 1000, "mean": mean, "method": LOOP_LAG_METHOD}


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


class _Itimerspec(ctypes.Structure):
    _fields_ = [("it_interval", _Timespec), ("it_value", _Timespec)]


TFD_TIMER_ABSTIME = 1


def periodic_timerfd(first_due: float, interval_s: float) -> int | None:
    """A non-blocking CLOCK_MONOTONIC timerfd, readable at first_due and every interval_s after; None off Linux.
    perf_counter reads CLOCK_MONOTONIC on Linux, so first_due is a perf_counter time."""
    if sys.platform != "linux":
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.timerfd_create(time.CLOCK_MONOTONIC, os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "timerfd_create failed")

    def spec(s):
        return _Timespec(*divmod(round(s * 1_000_000_000), 1_000_000_000))

    timer = _Itimerspec(spec(interval_s), spec(first_due))
    if libc.timerfd_settime(fd, TFD_TIMER_ABSTIME, ctypes.byref(timer), None) < 0:
        err = ctypes.get_errno()
        os.close(fd)
        raise OSError(err, "timerfd_settime failed")
    return fd


class ClientHealth:
    """Watch the client's event loop and gc during a run, so latency the client caused can be withheld: start()
    before the pass, stop() after, section() for run.json, stall_s() for a request's or the steady window's share of
    the stalls."""

    def __init__(self):
        self.samples: list[tuple[float, float]] = []
        self.gc_s: list[tuple[int, float]] = []
        self.stalls: list[tuple[float, float]] = []
        self.freezes = 0
        self.frozen_final: int | None = None
        self._gc_start: float | None = None
        self._task: asyncio.Task | None = None
        self._freezer: asyncio.Task | None = None
        self._fd: int | None = None
        self._due = math.inf  # the first tick not yet read; none while the sampler is stopped

    def _gc(self, phase, info):
        if phase == "start":
            self._gc_start = time.perf_counter()
        elif self._gc_start is not None:
            end = time.perf_counter()
            self.gc_s.append((info["generation"], end - self._gc_start))
            if (end - self._gc_start) * 1000 > LOOP_LAG_LIMIT_MS:
                self.stalls.append((self._gc_start, end))
            self._gc_start = None

    def _record(self, now, lag):
        self.samples.append((now, lag))
        if lag * 1000 > LOOP_LAG_LIMIT_MS:
            span = (now - lag, now)
            self.stalls.append(span)
            # A GC callback during sampling may already have recorded a later end.
            if len(self.stalls) > 1 and self.stalls[-2][1] > now:
                self.stalls.sort(key=lambda stall: stall[1])

    def _read_ticks(self, fd: int):
        """A tick is late by as long as a stream chunk arriving at its due time would wait: both wake the loop as
        a readable file descriptor. Ticks missed in a stall are read at once, the stall timed from the first."""
        now = time.perf_counter()
        try:
            ticks = int.from_bytes(os.read(fd, 8), sys.byteorder)
        except BlockingIOError:
            return
        lag = max(0.0, now - self._due)
        self._due += ticks * LOOP_LAG_INTERVAL_S
        self._record(now, lag)

    async def _sleep_ticks(self):
        """Without a timerfd the selector is kqueue or select, which do not round a timeout up to a millisecond as
        epoll does, so a sleep's overshoot is the loop's lateness."""
        while True:
            self._due = time.perf_counter() + LOOP_LAG_INTERVAL_S
            await asyncio.sleep(LOOP_LAG_INTERVAL_S)
            now = time.perf_counter()
            self._record(now, max(0.0, now - self._due))

    def freeze_survivors(self):
        """Moves every object gc tracks to the permanent generation; run() thaws them after the run."""
        gc.freeze()
        self.freezes += 1

    async def _freeze_every_interval(self):
        while True:
            await asyncio.sleep(GC_FREEZE_INTERVAL_S)
            self.freeze_survivors()

    def stall_s(self, a, b) -> float:
        """Seconds of [a, b] (perf_counter) the client spent stalled, a stall the sampler has not yet woken from
        included; overlapping stalls count once."""
        spans = []
        due, now = self._due, time.perf_counter()
        if (now - due) * 1000 > LOOP_LAG_LIMIT_MS:
            spans.append((due, now))
        for start, end in reversed(self.stalls):
            if end <= a:
                break
            spans.append((start, end))
        cut = sorted((max(a, s), min(b, e)) for s, e in spans if min(b, e) > max(a, s))
        total, reach = 0.0, a
        for s, e in cut:
            total += max(0.0, e - max(s, reach))
            reach = max(reach, e)
        return total

    def start(self):
        loop = asyncio.get_running_loop()
        self._due = time.perf_counter() + LOOP_LAG_INTERVAL_S
        self._fd = periodic_timerfd(self._due, LOOP_LAG_INTERVAL_S)
        if self._fd is None:
            self._task = loop.create_task(self._sleep_ticks())
        else:
            loop.add_reader(self._fd, self._read_ticks, self._fd)
        self._freezer = loop.create_task(self._freeze_every_interval())
        gc.callbacks.append(self._gc)

    async def stop(self):
        if self._gc in gc.callbacks:
            gc.callbacks.remove(self._gc)
        if self._fd is not None:
            asyncio.get_running_loop().remove_reader(self._fd)
            self._read_ticks(self._fd)
            os.close(self._fd)
            self._fd = None
        elif self._task is not None and (now := time.perf_counter()) >= self._due:
            self._record(now, now - self._due)
        self._due = math.inf
        for task in (self._task, self._freezer):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self.frozen_final = gc.get_freeze_count()

    def section(self) -> dict:
        out: dict = {"loop_lag_samples": len(self.samples), "loop_lag_ms": loop_lag_ms(self.samples)}
        pauses = [s * 1000 for _, s in self.gc_s]
        out.update(
            gc_passes=len(pauses),
            gc_gen2_passes=sum(1 for g, _ in self.gc_s if g == 2),
            gc_pause_ms={"max": max(pauses, default=0.0), "total": sum(pauses)},
            gc_freezes=self.freezes,
            gc_frozen_objects_final=self.frozen_final,
        )
        return out


# A client stall may move a published latency percentile by this share at most; past it, latency is withheld. 1% is
# under the spread of repeated runs, so a client within it cannot reorder a ranking.
LATENCY_BIAS_LIMIT = 0.01
# The percentiles the bound is read at, the ones the summary publishes.
BOUND_PERCENTILES = (50, 90, 99)
# Agents start their first sessions this far apart, at most; 256 agents spread over about 2 s. Each start costs the
# loop a few milliseconds (the play, its digest, the body, a connection), and 256 at one instant block it for seconds.
FIRST_START_STAGGER_S = 0.01
FIRST_START_SPREAD_S = 2.0


def first_start_stagger_s(agents: int) -> float:
    """Seconds between two agents' first starts: FIRST_START_STAGGER_S, or less so all fit FIRST_START_SPREAD_S."""
    return min(FIRST_START_STAGGER_S, FIRST_START_SPREAD_S / max(1, agents))


def latency_bounds(results) -> dict:
    """Each latency as measured and with the client's stall over its span taken off, in ms per request, so the
    two percentiles bracket the server's value: ttft, tpot and e2el over the successful requests with a first chunk."""
    out: dict = {"ttft": ([], []), "tpot": ([], []), "e2el": ([], [])}
    for r in results:
        if r.ttft is None or r.e2el is None:
            continue
        stall, stall_ttft = r.client_stall_s or 0.0, r.client_stall_ttft_s or 0.0
        out["ttft"][0].append(r.ttft * 1000)
        out["ttft"][1].append((r.ttft - stall_ttft) * 1000)
        out["e2el"][0].append(r.e2el * 1000)
        out["e2el"][1].append((r.e2el - stall) * 1000)
        if (tpot := tpot_ms(r)) is not None:
            decode = r.e2el - r.ttft
            out["tpot"][0].append(tpot)
            out["tpot"][1].append(max(0.0, decode - (stall - stall_ttft)) / (r.output_tokens - 1) * 1000)
    return out


def client_stall_reasons(pairs, client) -> list[str]:
    """Withhold a pass's latency when the client itself could have moved a published percentile: a stall bound over
    LATENCY_BIAS_LIMIT, or a mean loop lag over that share of TTFT p50."""
    ok = [r for _, r in pairs if r.success and not r.excluded_from_summary]
    bounds = latency_bounds(ok)
    worst = None
    for name, (measured, corrected) in bounds.items():
        for p in BOUND_PERCENTILES:
            m, c = percentile(measured, p), percentile(corrected, p)
            share = (m - c) / m if m > 0 else 0.0
            if share > LATENCY_BIAS_LIMIT and (worst is None or share > worst[0]):
                worst = (share, name, p, m, c)
    if worst is None:
        return mean_lag_reasons((client or {}).get("loop_lag_ms"), bounds["ttft"][0])
    share, name, p, m, c = worst
    return [
        f"client stalls could have moved {name} p{p} by {share:.1%}, over {LATENCY_BIAS_LIMIT:.0%}: "
        f"{m:.1f} ms measured, at least {c:.1f} ms without them"
    ]


def mean_lag_reasons(lag, ttfts_ms) -> list[str]:
    """Withhold a pass's latency when the loop's mean lag is over LATENCY_BIAS_LIMIT of TTFT p50: stalls under
    LOOP_LAG_LIMIT_MS never enter the stall bound, yet a loop late by a little on every chunk reads every first
    chunk late by that."""
    if not lag or not ttfts_ms:
        return []
    p50, mean = percentile(ttfts_ms, 50), lag.get("mean")
    if p50 > 0 and mean is not None and mean > LATENCY_BIAS_LIMIT * p50:
        return [
            f"client event loop late by {lag['mean']:.2f} ms on average, over {LATENCY_BIAS_LIMIT:.0%} of TTFT p50 "
            f"{p50:.1f} ms"
        ]
    return []


# The share of their requests' time client stalls may cover before a pass's or a window's rates are withheld. A
# closed loop's next request waits out each stall, so the rate reads low by about this share at most; 1% for the
# reason LATENCY_BIAS_LIMIT gives.
RATE_BIAS_LIMIT = 0.01


def stalled_share_reasons(stalled_s, busy_s) -> list[str]:
    """Withhold rates when client stalls covered over RATE_BIAS_LIMIT of the requests' time: a closed loop sends each
    next request only once the client has read the last, so a client that cannot keep up sets the rate."""
    if busy_s > 0 and stalled_s > RATE_BIAS_LIMIT * busy_s:
        return [
            f"client stalls covered {stalled_s / busy_s:.1%} of its requests' time, over {RATE_BIAS_LIMIT:.0%}: "
            "the client, not the server, set the rate"
        ]
    return []


def client_limited_reasons(results) -> list[str]:
    """stalled_share_reasons over a whole pass's successful requests."""
    ok = [r for r in results if r is not None and r.success and not r.excluded_from_summary and r.e2el]
    return stalled_share_reasons(sum(r.client_stall_s or 0.0 for r in ok), sum(r.e2el for r in ok))


# The steady window's rates, withheld together when the client set the pace.
STEADY_RATES = (
    "request_throughput",
    "sessions_per_hour",
    "output_token_throughput",
    "input_token_throughput",
    "total_token_throughput",
)


def withhold_on_client_stalls(steady: dict, results, stall_s) -> None:
    """Withhold a valid window's rates when client stalls covered over RATE_BIAS_LIMIT of the time its requests spent
    inside it: every request its rates count, one sent before it opened or still streaming when it closed included,
    each cut to the window, so a stall in the ramp or the drain leaves them alone. stall_s is ClientHealth.stall_s,
    the stalled seconds of a span of perf_counter time."""
    start, end = steady["start_s"], steady["end_s"]
    busy_s = stalled_s = 0.0
    for r in results:
        if r is None or not r.success or r.excluded_from_summary or r.sent_at_s is None or r.sent_perf_s is None:
            continue
        # The span client_stall_s covers, send to last chunk, on the run clock, cut to the window.
        a, b = max(r.sent_at_s, start), min(r.sent_at_s + (r.e2el or 0.0), end)
        if b > a:
            busy_s += b - a
            stalled_s += stall_s(r.sent_perf_s + a - r.sent_at_s, r.sent_perf_s + b - r.sent_at_s)
    if why := stalled_share_reasons(stalled_s, busy_s):
        for key in STEADY_RATES:
            steady[key] = None
        steady["timeline"]["output_tok_s"] = None
        steady.setdefault("withheld", {})["throughput"] = why[0]


def window_stall_reasons(steady: dict, results) -> list[str]:
    """client_stall_reasons over the requests a valid window's percentiles take, so a stall in the ramp or the drain
    leaves them alone; the window's loop lag is withhold_on_client_lag's."""
    _, inside = window_requests(results, steady["start_s"], steady["end_s"])
    return client_stall_reasons([(None, r) for r in inside], None)


def client_lag_notes(client) -> list[str]:
    """A late event loop over the pass, reported beside the verdict; the bound above decides, this does not."""
    lag = (client or {}).get("loop_lag_ms") or {}
    if lag and lag["99"] > LOOP_LAG_LIMIT_MS:
        return [f"client event loop late by {lag['99']:.1f} ms at p99, over {LOOP_LAG_LIMIT_MS:g} ms"]
    return []


def rss_mib() -> float | None:
    """This process's resident memory in MiB, from /proc; None where there is none."""
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def client_line(c: dict) -> str:
    lag = c["loop_lag_ms"] or {"99": 0.0, "max": 0.0}
    return (
        f"Client: event loop late by {lag['99']:.1f} ms at p99, {lag['max']:.1f} ms at most; "
        f"{c['gc_passes']} gc passes ({c['gc_gen2_passes']} full), longest {c['gc_pause_ms']['max']:.1f} ms"
    )


@dataclass
class Measurement:
    """What one measured pass produced, before any gate or summary reads it."""

    results: list
    by_turn: dict | None
    pairs: list
    duration: float
    spec_decode: dict | None
    session_times: dict | None = None
    client: dict | None = None
    # Recycled replay: the plays started, each a salted copy of a session's turns, and the deadline.
    plays: list | None = None
    deadline_s: float | None = None
    # (seconds since the run's start, loop lag in s), for the steady window's slice.
    loop_lag: list | None = None
    # Each request's sent_digest at dispatch, keyed as the plan keys it, in the order they went out.
    executed: dict = field(default_factory=dict)
    # Seconds between two agents' first starts in a closed-loop session run.
    stagger_s: float | None = None
    # session_id -> the agent that played it, for the window's opening.
    agent_of: dict | None = None
    # ClientHealth.stall_s, for the client stalls inside the steady window.
    stall_s: Callable[[float, float], float] | None = None


async def measure(trace, driver, mode, emit, workload, request_id, plan=None, *, writer=None) -> Measurement:
    """Run one measured pass and collect what the gates and summary read."""
    multi = isinstance(trace, SessionTrace)
    executed: dict = {}
    offsets = None if multi else arrival_offsets(trace, workload)
    sessions: SessionDispatcher | None = None
    if multi:
        sessions = SessionDispatcher(
            trace, mode, workload, lambda r, **kw: driver.send(r, **kw, **sampling(mode, r)), request_id, emit, plan
        )
        sessions.announce()
    limit_s = mode.stall_abort_s
    # Twice the stall limit: a server quiet on every request is the watchdog's to end, as a stall; this read timeout
    # ends a request the server dropped while others still stream.
    # Once generation ends, allow half a stall interval for HTTP EOF, leaving the other half for reporting the row.
    async with driver.session(
        mode.concurrency, mode.load == "open", read_timeout_s=2 * limit_s, drain_timeout_s=limit_s / 2
    ):
        if mode.warmup > 0:
            await unless_server_stalls(warmup(trace, driver, mode, mode.warmup, multi), driver, limit_s)
        # After warmup, so the run starts cold whatever warmup left behind.
        if mode.reset_prefix_cache:
            print(f"Prefix cache: {await driver.reset()}")
        before = server_counters(driver)
        replay_rows: dict = {}
        health = ClientHealth()
        duration = None
        try:
            health.start()
            if sessions is not None:
                sessions.stall = health.stall_s
                results, by_turn, pairs, start = await unless_server_stalls(sessions.run(executed), driver, limit_s)
            else:
                pairs, start = await unless_server_stalls(
                    replay(trace, driver, mode, emit, offsets, request_id, executed, replay_rows, plan, health.stall_s),
                    driver,
                    limit_s,
                )
                results, by_turn = [r for _, r in pairs], None
            duration = time.perf_counter() - start
        finally:
            try:
                await health.stop()
                if duration is not None:
                    spec = server_spec_decode_section(before, server_counters(driver) if before else None)
            finally:
                if writer is not None and isinstance(driver, HttpDriver):
                    completed = sessions.served if sessions is not None else replay_rows.get("served", ())
                    counts = ((r.observed_prompt_tokens, r.recorded_input_tokens) for _, r in filter(None, completed))
                    record_tokenizer_fit(writer, counts)
    if sessions is None:
        return Measurement(results, by_turn, pairs, duration, spec, client=health.section(), executed=executed)
    return Measurement(
        results,
        by_turn,
        pairs,
        duration,
        spec,
        sessions.session_times,
        health.section(),
        sessions.plays or None,
        sessions.deadline_s,
        [(t - start, lag) for t, lag in health.samples],
        executed,
        stagger_s=sessions.stagger_s if not sessions.open_loop else None,
        agent_of=sessions.agent_of or None,
        stall_s=health.stall_s,
    )


def withhold_on_client_lag(steady: dict, loop_lag: list) -> list[str]:
    """Withhold a valid window's TTFT when the client's loop read first chunks late: p99 lag over LOOP_LAG_LIMIT_MS,
    or mean lag over LATENCY_BIAS_LIMIT of TTFT p50. Returns the mean-lag reason only: that bias bound judges the
    window, as it does a whole pass, while the p99 limit was set for TTFT alone."""
    inside = [(t, lag) for t, lag in loop_lag if steady["start_s"] <= t <= steady["end_s"]]
    lag = steady["client_loop_lag_ms"] = loop_lag_ms(inside)
    steady["client_loop_lag_samples"] = len(inside)
    if not lag:
        return []
    ttft = steady.get("ttft_ms") or {}
    p50 = ttft.get(50, ttft.get("50"))
    late, biased = [], []
    if lag["99"] > LOOP_LAG_LIMIT_MS:
        late.append(f"client event loop late by {lag['99']:.1f} ms at p99 in the window, over {LOOP_LAG_LIMIT_MS:g} ms")
    if p50 and lag.get("mean") is not None and lag["mean"] > LATENCY_BIAS_LIMIT * p50:
        biased.append(
            f"client event loop late by {lag['mean']:.2f} ms on average in the window, over "
            f"{LATENCY_BIAS_LIMIT:.0%} of TTFT p50 {p50:.1f} ms"
        )
    if late or biased:
        steady["ttft_ms"] = None
        steady.setdefault("withheld", {})["ttft_ms"] = "; ".join(late + biased)
    return biased


def steady_line(s: dict) -> str:
    if not s["valid"]:
        return f"Steady window: none ({s['reason']}); whole-run numbers include ramp and drain"
    tl = s["timeline"]["output_tok_s"]
    rates = (
        f"{s['output_token_throughput']:.1f} out tok/s (per-bin min {tl['min']:.1f}, max {tl['max']:.1f}), "
        f"{s['sessions_per_hour']:.1f} sessions/h, "
        if tl
        else ""
    )
    withheld = "".join(f"; {k} withheld: {why}" for k, why in s.get("withheld", {}).items())
    return (
        f"Steady window: {s['start_s']:.1f} s to {s['end_s']:.1f} s of the run, all {s['agents']} agents busy: "
        f"{rates}{s['requests_inside']} requests fully inside{withheld}"
    )


def cold_start_line(s: dict) -> str | None:
    """The cold-start TTFT beside the steady window: each agent's first turn, then everything before the window."""
    parts = []
    for label, t in (
        ("first turns", s.get("first_turn_ttft_ms")),
        ("before the window", (s.get("ramp") or {}).get("ttft_ms")),
    ):
        if t:
            parts.append(f"{label} p50 {t[50]:.1f} ms, p99 {t[99]:.1f} ms (n={t['n']})")
    return f"Cold start TTFT: {'; '.join(parts)}" if parts else None


def serve_records(pairs, open_loop):
    out = []
    for _, r in pairs:
        if not r.success or r.excluded_from_summary:
            continue
        n = r.output_tokens
        arrival = r.scheduled_at_s if open_loop and r.scheduled_at_s is not None else r.semaphore_acquired_at_s
        out.append(
            {
                "ttft_ms": r.ttft * 1e3,
                "index": r.request_index,
                "out_tokens": n,
                "arrival_s": arrival,
                "tpot_ms": tpot_ms(r),
                "ttft_rule": r.ttft_rule,
            }
        )
    return out


def spec_decode_section(pairs):
    scored = [(r.accepted_tokens, len(q.output_token_ids)) for q, r in pairs if r.accepted_tokens is not None]
    if not scored:
        return {"spec": "off"}
    return {
        "spec": "measured",
        "n": len(scored),
        "accept_len": sum(a for a, _ in scored) / len(scored),
        "accept_rate": sum(a / n for a, n in scored) / len(scored),
    }


def server_spec_decode_section(before, after):
    """As vllm bench serve defines them; None without both scrapes or a draft in the window. Counters that show only
    verify steps (SGLang) withhold the section when spec decoding ran in the window."""
    if before is None or after is None:
        return None
    d = {key: int(after[key] - before[key]) for key in after}
    if "drafts" not in d:
        return {"spec": "withheld", "why": SPEC_NOT_TOTALLED} if d.get("verify_calls", 0) > 0 else None
    if d["drafts"] <= 0 or d["draft_tokens"] <= 0:
        return None
    return {
        "spec": "measured",
        "source": "server_metrics",
        **d,
        "accept_rate": d["accepted_tokens"] / d["draft_tokens"],
        "accept_len": 1 + d["accepted_tokens"] / d["drafts"],
        "n": d["drafts"],
    }


def failed_count(pairs) -> int:
    """Failed requests among those the summary keeps."""
    return sum(1 for _, r in pairs if not r.success and not r.excluded_from_summary)


def summary_sections(
    pairs, duration, mode, server_spec_decode=None, sessions=False, withheld=False, rates_withheld=False
):
    """Build run.json's summary sections; a run with failed requests gets no latency percentiles, and one whose client
    set the pace (client_limited_reasons) no rates."""
    out = {"spec_decode": server_spec_decode or spec_decode_section(pairs)}
    records = serve_records(pairs, mode.load == "open")
    if not records:
        return out
    # In a session run C caps agents, not requests in flight, and request indexes are not dispatch order.
    closed = mode.concurrency if mode.load == "closed" and not sessions else 0
    s = out["serve"] = summarize_serve(records, duration, closed)
    if withheld:
        s.update(ttft_ms=None, tpot_ms=None, **({"steady_ttft_ms": None} if "steady_ttft_ms" in s else {}))
    if rates_withheld:
        s.update(req_s=None, tok_s=None)
    if mode.sla_ttft_ms or mode.sla_tpot_ms:
        failed = failed_count(pairs)
        # Latency withheld for a client stall alone: no p99 to read, and no PASS without one.
        bound = (
            ["client_stall"] if withheld and not failed else sla_verdict(s, mode.sla_ttft_ms, mode.sla_tpot_ms, failed)
        )
        out["sla"] = {
            "verdict": "FAIL" if bound else "PASS",
            "bound": bound,
            "failed_requests": failed,
            "ttft_p99": None if withheld else s["ttft_ms"]["p99"],
            "tpot_p99": s["tpot_ms"]["p99"] if s["tpot_ms"] and not withheld else None,
            "rate_req_s": s["req_s"],
            "percentile_method": s["percentile_method"],
            "sla_ttft_ms": mode.sla_ttft_ms,
            "sla_tpot_ms": mode.sla_tpot_ms,
        }
    if mode.sla_ttft_ms and not withheld:
        recovery, peak = burst_recovery(records, mode.sla_ttft_ms)
        out["burst"] = {
            "peak_ttft_p99": peak,
            "recovery_s": recovery,
            "target_ms": mode.sla_ttft_ms,
            "percentile_method": PERCENTILE_METHOD,
        }
    return out


def goodput_search(start=1.0, max_iters=6, tol=0.1):
    """Generator bisection over speed: send() whether the last probe met the SLA."""
    lo = hi = None
    speed = start
    for _ in range(max_iters):
        passed = yield speed
        if passed:
            lo = speed
        else:
            hi = speed
        if lo is not None and hi is not None:
            if (hi - lo) <= tol * hi:
                return
            speed = (lo + hi) / 2
        elif passed:
            speed = speed * 2
        else:
            speed = speed / 2


def sweep(trace, driver, mode, writer, workload, request_id, plan):
    """Stops at the first probe that breaks workload identity."""
    gen, best, best_out = goodput_search(start=workload.speed), None, None
    probes: list = []
    fail_bound: list = []
    speed = next(gen)
    multi = isinstance(trace, SessionTrace)
    measure_pass = partial(measure, writer=writer) if isinstance(driver, HttpDriver) else measure
    while True:
        probe_mode = mode if not probes else dataclasses.replace(mode, warmup=0)
        out = asyncio.run(
            measure_pass(
                trace,
                driver,
                probe_mode,
                emitter(mode, writer, len(probes)),
                dataclasses.replace(workload, speed=speed),
                request_id,
                plan=plan,
            )
        )
        section = {"max_req_s": None, "speed": None, "fail_bound": fail_bound, "probes": probes}
        writer.fill_rows("planned_digest", planned_digests(plan, out.pairs, multi), probe=len(probes))
        planned, not_sent = planned_keys(plan, out, multi)
        if not identity(plan, out.executed, planned, not_sent)["match"]:
            return out, {**section, "iterations": len(probes) + 1}
        records = serve_records(out.pairs, True)
        s = summarize_serve(records, out.duration) if records else None
        req_s = s["req_s"] if s else 0.0
        failed = failed_count(out.pairs)
        stalled = not failed and client_stall_reasons(out.pairs, out.client)
        if s is None:
            bound = ["failed_requests"] if failed else ["no_completed_requests"]
        else:
            bound = ["client_stall"] if stalled else sla_verdict(s, mode.sla_ttft_ms, mode.sla_tpot_ms, failed)
        probe = {"speed": speed, "verdict": "FAIL" if bound else "PASS", "bound": bound, "req_s": req_s}
        probe["ttft_activity"] = ttft_activity(out.results, mode.ttft_idle_s, bool(failed or stalled))
        print(goodput_probe_line(probe), flush=True)
        probes.append(probe)
        if not bound and (best is None or req_s > best["req_s"]):
            best, best_out = probe, out
        if bound:
            fail_bound = bound
        try:
            speed = gen.send(not bound)
        except StopIteration:
            break
    # The best passing probe's own requests stand for the run; with none, the last probe's.
    return best_out or out, {
        "max_req_s": best and best["req_s"],
        "speed": best and best["speed"],
        "fail_bound": fail_bound,
        "iterations": len(probes),
        "probes": probes,
    }


def planned_digests(plan, pairs, multi) -> dict:
    """Plan digest per row, taken after the run so the event loop never digests a request twice."""
    out = {}
    for request, result in pairs:
        if result is not None and result.request_index is not None:
            key = (request.session_id, request.turn) if multi else result.request_index
            out[result.request_index] = plan.digest(key)
    return out


def enforce(gate, writer, summary):
    verdict, message = gate
    if message:
        print(message)
    if verdict == "abort":
        writer.stop(summary.to_dict(), "aborted", message, 1)


def turns_not_sent(planned, executed, pairs) -> list:
    """The planned (session, turn) keys after each session's first failed turn: a failed turn ends its session, so
    these were never sent."""
    failed_at: dict = {}
    for q, r in pairs:
        if not r.success:
            failed_at[q.session_id] = min(q.turn, failed_at.get(q.session_id, q.turn))
    return [k for k in planned if k not in executed and k[0] in failed_at and k[1] > failed_at[k[0]]]


def key_row(key) -> dict:
    """Row fields naming a plan key, for the identity report."""
    return {"session": key[0], "turn": key[1]} if isinstance(key, tuple) else {"request": key}


def digests_hash(digests) -> str:
    """One hash over request digests, whatever their order."""
    h = hashlib.sha256()
    for d in sorted(digests):
        h.update(d.encode())
    return h.hexdigest()[:16]


def identity(plan, executed, planned, not_sent=()) -> dict:
    """Checks every request as it was sent (executed: its digest at dispatch) against the plan frozen before the
    run. Turns a failed turn left unsent (not_sent) are listed, not mismatches; a request that differs, was not
    planned or was never sent fails the check, and the first one is named. plan_hash is the hash runs compare on."""
    skipped = set(not_sent)
    mismatch = None
    for key, digest in executed.items():
        want = plan.digest(key)
        if want != digest:
            mismatch = {**key_row(key), "reason": "not in the plan" if want is None else "differs from the plan"}
            break
    missing = next((k for k in planned if k not in executed and k not in skipped), None)
    if mismatch is None and missing is not None:
        mismatch = {**key_row(missing), "reason": "planned but never sent"}
    out = {
        "plan_hash": plan.plan_hash,
        "expected": digests_hash(plan.digest(k) for k in planned if k not in skipped),
        "executed_hash": digests_hash(executed.values()),
        "match": mismatch is None,
        "n": len(executed),
        "of": len(planned),
    }
    if mismatch:
        out["first_mismatch"] = mismatch
    if not_sent:
        out["turns_not_sent"] = [key_row(k) for k in not_sent]
    return out


def planned_keys(plan, measured, multi):
    planned = plan.planned_keys(measured.executed)
    not_sent = turns_not_sent(planned, measured.executed, measured.pairs) if multi else []
    return planned, not_sent


def record_tokenizer_fit(writer, counts):
    """Fold completed HTTP exchanges after the timer. Extrema use only representable ratios."""
    fit = writer.provenance.setdefault(
        "tokenizer_fit",
        dict(below_one=0, at_least_one=0, no_recorded_count=0, no_served_count=0, minimum=None, maximum=None),
    )
    previously_short = fit["below_one"]
    for served, recorded in counts:
        if not recorded or recorded <= 0:
            fit["no_recorded_count"] += 1
        elif served is None:
            fit["no_served_count"] += 1
        else:
            short = served < recorded
            fit["below_one" if short else "at_least_one"] += 1
            try:
                ratio = served / recorded
            except OverflowError:
                ratio = math.inf
            if math.isinf(ratio) or (served and ratio == 0):
                fit["omitted_extrema"] = fit.get("omitted_extrema", 0) + 1
            else:
                fit["minimum"] = ratio if fit["minimum"] is None else min(fit["minimum"], ratio)
                fit["maximum"] = ratio if fit["maximum"] is None else max(fit["maximum"], ratio)
    if not previously_short and fit["below_one"]:
        print("WARNING: tokenizer fit: served prompt count below the recording")


def run(trace, driver, mode, writer, workload=DEFAULT_WORKLOAD) -> Summary:
    if isinstance(driver, HttpDriver):
        record_tokenizer_fit(writer, ())
    if mode.grid:
        record, steps, rows = run_grid(trace, driver, writer.cfg, writer)
        if "score_plan" in record:
            # The dtype the scoring model loaded in; compare's BAND holds floors to it.
            dtype = getattr(driver, "score_dtype", None)
            record["score_dtype"] = None if dtype is None else str(dtype).removeprefix("torch.")
        summary = Summary(None, rows, sections={"grid": record})
        writer.finish(summary.to_dict(), steps=steps)
        writer.check_rows()
        return summary
    name = trace_name(trace)

    def request_id(session, turn, index):
        if not mode.trace_request_ids:
            return None
        return make_trace_request_id(
            profile_name=name, concurrency=mode.concurrency, session_id=session, turn_index=turn, request_index=index
        )

    multi = isinstance(trace, SessionTrace)
    if not multi:
        stamp_arrivals(trace, workload)
    # Frozen before anything is sent: the check below compares each request as sent with this, not with the
    # Request objects the run itself sends.
    recycled = multi and mode.duration_s > 0
    run = (secrets.token_hex(6) if workload.salt_run is None else workload.salt_run) if recycled else ""
    plan = freeze(trace, recycled, seed=workload.seed, salt=workload.salt, run=run)
    goodput = None
    rss_before = rss_mib()
    # Frozen so gc passes skip the corpus and plan; ClientHealth freezes what the run keeps as it goes; thawed after.
    gc.freeze()
    frozen = gc.get_freeze_count()
    try:
        if mode.goodput_sweep:
            measured, goodput = sweep(trace, driver, mode, writer, workload, request_id, plan)
        else:
            measured = asyncio.run(
                measure(trace, driver, mode, emitter(mode, writer), workload, request_id, plan, writer=writer)
            )
    except PrefixCacheResetError as e:
        # Going on would measure the warm cache the reset exists to prevent.
        print(f"ABORT: prefix cache reset failed: {e}")
        writer.stop(None, "aborted", f"prefix cache reset failed: {e}", 1)
    except RunAborted as e:
        print(e)
        writer.stop(None, e.status, str(e), 1)
    finally:
        gc.unfreeze()
    if measured.client is not None:
        measured.client.update(gc_frozen_objects=frozen, rss_mib={"before": rss_before, "after": rss_mib()})
    results, by_turn, pairs, duration = measured.results, measured.by_turn, measured.pairs, measured.duration
    server_spec_decode, session_times, client = measured.spec_decode, measured.session_times, measured.client
    plays = measured.plays
    if plays:
        planned_turns = {p[0].session_id: len(p) for p in plays}
    elif multi:
        planned_turns = {s[0].session_id: len(s) for s in trace.sessions()}
    else:
        planned_turns = None
    planned, not_sent = planned_keys(plan, measured, multi)
    if goodput is None:
        writer.fill_rows("planned_digest", planned_digests(plan, pairs, multi))

    core = aggregate(
        results=[r for r in results if r is not None],
        duration_s=duration,
        model=driver.model or "",
        profile=name,
        concurrency=mode.concurrency,
        load_mode=f"{mode.load}-loop",
        target_rate=offered_rate(workload.arrival) if mode.load == "open" else 0.0,
        warmup_concurrency=(mode.warmup_concurrency or mode.concurrency) if mode.warmup else 0,
        planned_turns=planned_turns,
    )
    if not_sent:
        # A turn a failed turn left unsent is a failed request too, of its own kind.
        core.failed_requests += len(not_sent)
        core.error_kinds["not_sent"] = len(not_sent)
    summary = Summary(core, results)
    failed = core.failed_requests
    failures = [f"{failed} requests failed or went unsent; the rest leave out the slowest"] if failed else []
    stalls = client_stall_reasons(pairs, client)
    slow = client_limited_reasons(r for _, r in pairs)
    summary.sections["validity"] = {
        "latency_valid": not (failures or stalls),
        "throughput_valid": not (failures or slow),
        "reasons": failures + stalls + slow,
        "notes": client_lag_notes(client),
    }
    withheld = "; ".join(failures + stalls) or None
    summary.sections["ttft_activity"] = ttft_activity(results, mode.ttft_idle_s, withheld is not None)
    if by_turn is not None:
        summary.turns = aggregate_per_turn(by_turn)
    if withheld:
        withhold_latency(core, *summary.turns)
        summary.sections["withheld"] = {"latency_percentiles": withheld}
    if slow:
        withhold_throughput(core)
    if by_turn is not None:
        print_multi_turn_summary(summary.turns, core, withheld)
    else:
        print_summary(core, withheld)
        enforce(transient_gate(len(trace.requests()), mode.concurrency), writer, summary)
    enforce(success_rate_gate(core, mode.min_success_rate, len(not_sent)), writer, summary)
    enforce(usage_gate(core, mode.allow_missing_usage), writer, summary)

    ident = summary.sections["workload"] = identity(plan, measured.executed, planned, not_sent)
    if plays:
        stratum_of = getattr(trace, "stratum_of", None)
        summary.sections["plays"] = {
            "sessions": len(trace.sessions()),
            "plays": len(plays),
            "duration_s": measured.deadline_s,
            "salt": workload.salt,
            "play_rule": PLAY_RULES[workload.salt],
            "salt_run": plan.run,
            # Plays per stratum: a stratified order keeps these within one of each other per pass.
            "plays_by_stratum": dict(
                collections.Counter(stratum_of[int(str(p[0].session_id).split("#")[0])] for p in plays)
            )
            if stratum_of
            else None,
        }
    # What was replayed, for a reader of run.json alone: the file and its digest, the sessions in order, and whether a
    # comparison may rank it (config.trace holds a named trace's sidecar).
    why = getattr(trace, "not_comparable", None)
    summary.sections["trace"] = {
        **trace.source_meta(),
        "sample": list(getattr(trace, "sample", [])),
        "comparable": why is None,
        "not_comparable": why,
    }
    if why:
        print(f"WARNING: {why}; this run is not comparable")
    summary.sections.update(
        {"goodput": goodput}
        if goodput
        else summary_sections(
            pairs, core.measured_window_s or duration, mode, server_spec_decode, multi, withheld is not None, bool(slow)
        )
    )
    # A closed session run publishes its steady window, so the client is judged inside it.
    window_run = session_times is not None and mode.load == "closed"
    no_window: list[str] = []
    print_summary_tag_lines(summary.sections, whole_run=window_run)
    if client is not None:
        summary.sections["client"] = client
        if measured.stagger_s is not None:
            client["first_start_stagger_s"] = measured.stagger_s
        print(client_line(client), flush=True)
    if window_run:
        steady = summary.sections["steady"] = steady_section(
            results,
            session_times,
            mode.concurrency,
            end_s=measured.deadline_s,
            min_window_s=MIN_RECYCLED_WINDOW_S,
            stratum_of=getattr(trace, "stratum_of", None),
            agent_of=measured.agent_of,
        )
        if failures and steady["valid"]:
            # A failed turn ends its session early, so the window holds a different mix than the plan's and its
            # rates read high: a run with failed requests has no steady window.
            steady = summary.sections["steady"] = {
                "valid": False,
                "sessions": steady["sessions"],
                "agents": steady["agents"],
                "reason": failures[0],
            }
        lag_bias = []
        if steady["valid"] and measured.loop_lag is not None:
            lag_bias = withhold_on_client_lag(steady, measured.loop_lag)
        if steady["valid"] and measured.stall_s is not None:
            withhold_on_client_stalls(steady, results, measured.stall_s)
        if steady["valid"] and (window_stalls := window_stall_reasons(steady, results)):
            for key in ("ttft_ms", "tpot_ms", "chunk_gap_ms", "interactivity_p90_tok_s"):
                steady[key] = None
            steady.setdefault("withheld", {})["latency"] = "; ".join(window_stalls)
        if withheld:
            # The cold start ran before the window opened, so the whole pass's verdict is its own.
            for key in ("first_turn_ttft_ms", "ramp"):
                if key in steady:
                    steady[key] = None
        # The window's verdict decides the run and its validity; the whole pass's stays as a note. A run with no
        # window has nothing to publish, so it is never ok.
        judged = steady.get("withheld", {})
        notes = summary.sections["validity"]["notes"] + [f"whole run: {why}" for why in stalls + slow]
        stalls = lag_bias + [why for what, why in judged.items() if what == "latency"]
        slow = [why for what, why in judged.items() if what == "throughput"]
        if not steady["valid"] and steady["reason"] not in failures:
            no_window = [f"no steady window: {steady['reason']}"]
        summary.sections["validity"] = {
            "latency_valid": steady["valid"] and not stalls,
            "throughput_valid": steady["valid"] and not slow,
            "reasons": failures + no_window + stalls + slow,
            "notes": notes,
        }
        print(steady_line(steady), flush=True)
        if cold := cold_start_line(steady):
            print(cold, flush=True)
    if not ident["match"]:
        writer.stop(summary.to_dict(), "failed", "workload identity", IDENTITY_EXIT)
    if goodput and goodput["max_req_s"] is None:
        writer.stop(summary.to_dict(), "aborted", "no passing speed within budget", 1)
    if core.failed_requests:
        summary.status = "partial"
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(core.error_kinds.items()))
        summary.reason = f"{core.failed_requests} failed ({kinds})"
    elif no_window or stalls or slow:
        where = " in the steady window" if window_run else ""
        parts = no_window + [
            f"{what} withheld{where}: {'; '.join(why)}"
            for what, why in (("latency", stalls), ("throughput", slow))
            if why
        ]
        summary.status, summary.reason = "partial", "; ".join(parts)
    writer.finish(summary.to_dict(), status=summary.status, reason=summary.reason)
    writer.check_rows()
    return summary


# The files that name a local checkpoint's weights: its architecture and its shard map.
WEIGHT_FILES = ("config.json", "model.safetensors.index.json")


def weights_revision(model, revision=None, hf_home=None) -> tuple[str | None, str | None]:
    """The weights a server loading model resolves to now, and why when that cannot be told. A local dir is a sha256
    over WEIGHT_FILES and the path and size of each weight file, at its top level or named by its shard index, not
    the weights' bytes, so two checkpoints of one shape and layout read alike; a Hugging Face id is the snapshot
    cached under hardware.hf_home/hub for revision (engine.revision), refs/main without one, which another tool's
    download can move."""
    if os.path.isdir(model):
        files = [f for f in WEIGHT_FILES if os.path.isfile(os.path.join(model, f))]
        if not files:
            return None, f"{model} has neither {' nor '.join(WEIGHT_FILES)} to hash"
        h = hashlib.sha256()
        for f in files:
            h.update(f.encode() + b"\0" + Path(model, f).read_bytes())
        root = Path(model)
        weights = {p.name for p in root.iterdir() if p.suffix in WEIGHT_SUFFIXES and p.is_file()}
        try:
            index = json.loads((root / WEIGHT_FILES[1]).read_text())
        except (OSError, ValueError):
            index = None
        shards = index.get("weight_map") if isinstance(index, dict) else None
        if isinstance(shards, dict):
            weights |= {os.path.normpath(p) for p in shards.values() if isinstance(p, str)}
        if weights:
            # One JSON list of [path, size] pairs (size null for a shard the index names but the dir lacks), so no
            # name can run into a size or the next name.
            sizes = [[p, (root / p).stat().st_size if (root / p).is_file() else None] for p in sorted(weights)]
            h.update(json.dumps(sizes).encode())
        return f"sha256:{h.hexdigest()[:16]}", None
    cache_dir = hub_cache_dir(hf_home)
    try:
        config = try_to_load_from_cache(model, "config.json", revision=revision, cache_dir=cache_dir)
        if isinstance(config, str):
            return Path(config).parent.name, None
        return os.path.basename(
            snapshot_download(model, revision=revision, cache_dir=cache_dir, local_files_only=True)
        ), None
    except HFValidationError:
        return None, f"{model} is neither a directory nor a Hugging Face id"
    except LocalEntryNotFoundError as exc:
        # Newer clients report the known snapshot even when some files still need downloading.
        if snapshot := getattr(exc, "snapshot_path", None):
            return Path(snapshot).name, None
        at = f"@{revision}" if revision else ""
        return None, f"{model}{at} is not in the Hugging Face cache {cache_dir or '(the default)'}"


def model_dir(model, revision=None, hf_home=None):
    """The checkpoint dir a server loading model reads: a local dir, or a Hugging Face id's snapshot for revision
    (engine.revision, refs/main without one) in hardware.hf_home's hub cache. Never downloads."""
    if os.path.isdir(model):
        return model
    try:
        return snapshot_download(model, revision=revision, cache_dir=hub_cache_dir(hf_home), local_files_only=True)
    except (HFValidationError, LocalEntryNotFoundError):
        raise ConfigError(
            f"engine.model={model!r} is no local dir and not in the Hugging Face cache; "
            f"download it (huggingface-cli download {model}) or set engine.model to "
            "its snapshot dir"
        ) from None


# Bytes per element of each KV cache dtype the dense KV formula sizes exactly (allocated_kv_dtype). The formula takes any
# other as 16-bit, more than an fp4 or scaled 8-bit cache holds.
KV_ELEMENT_BYTES = {"auto": 2, "float16": 2, "bfloat16": 2, "bf16": 2, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1}


def allocated_kv_dtype(engine, hf_home=None) -> str:
    """The KV cache dtype the server allocates: engine.kv_cache_dtype, or under auto what vLLM 0.34 takes from a
    modelopt checkpoint (utils/torch_utils.py:463-536), fp8 or nvfp4, else the model's engine.dtype. A checkpoint that
    is not on this host is taken to name none, as engine.kv_bytes_per_token then sizes its KV."""
    if engine.kv_cache_dtype != "auto":
        return engine.kv_cache_dtype
    try:
        root = Path(model_dir(engine.model, engine.revision, hf_home))
        # config.json's quantization_config, else hf_quant_config.json, as vLLM reads them
        # (transformers_utils/config.py:996-1008).
        quant = json.loads((root / "config.json").read_text()).get("quantization_config")
        if quant is None and (root / "hf_quant_config.json").is_file():
            quant = json.loads((root / "hf_quant_config.json").read_text())
    except (OSError, ValueError):
        quant = {}
    if not isinstance(quant, dict):
        quant = {}
    if not str(quant.get("quant_method", "")).startswith("modelopt"):
        return engine.dtype
    nested = quant.get("quantization")
    inner = nested if isinstance(nested, dict) else quant
    named = (
        inner.get("kv_cache_scheme")
        or quant.get("kv_cache_scheme")
        or inner.get("kv_cache_quant_algo")
        or quant.get("kv_cache_quant_algo")
    )
    if isinstance(named, dict):
        bits = named.get("num_bits") if named.get("type") == "float" else None
        if bits == 8 and named.get("dynamic") is False:
            return "fp8"
        return "nvfp4" if bits == 4 else engine.dtype
    return str(named).lower() if str(named).lower() in ("fp8", "nvfp4") else engine.dtype


def resolve_kv_bytes_per_token(engine, hf_home=None):
    """Hybrid and MLA stacks must set kv_bytes_per_token; a dense one is sized at the KV dtype the server allocates."""
    if engine.kv_bytes_per_token:
        return int(engine.kv_bytes_per_token)
    with open(os.path.join(model_dir(engine.model, engine.revision, hf_home), "config.json")) as f:
        cfg = json.load(f)
    cfg = cfg.get("text_config", cfg)
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    hd += cfg.get("qk_rope_head_dim") or 0
    element = KV_ELEMENT_BYTES.get(allocated_kv_dtype(engine, hf_home), 2)
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * hd * element


def graph_mode(engine):
    return "FULL" if engine.cudagraph else "NOGRAPH"


def meta(cfg, gpu, version, eval_pos, steps):
    """expert_parallel only when on."""
    e, h = cfg.engine, cfg.hardware
    out = {
        "gpu": gpu,
        "vllm": version,
        "model": e.model_name,
        "dtype": e.dtype,
        "grid": cfg.mode.grid,
        "mode": graph_mode(e),
        "eval_pos": eval_pos,
        "step_points": list(steps),
        "nccl_algo": h.collective.get("NCCL_ALGO") or "auto",
        "nccl_proto": h.collective.get("NCCL_PROTO") or "auto",
        "link_profile": h.link_profile,
        "prompt_mode": cfg.workload.prompt_mode,
        "tp": e.tp,
        "pp": e.pp,
        "quant": e.quant or e.dtype,
    }
    if e.ep:
        out["expert_parallel"] = 1
    return out


def kv_room_gib(engine, gpu_bytes, gpus, reserve_gib=RESERVE_GIB):
    """The GiB gpu_util of gpus GPUs (all of their memory when unset) leaves for KV beside the weights and reserve_gib
    per GPU."""
    return gpus * (gpu_bytes / GIB * (engine.gpu_util or 1.0)) - engine.weights_gib - gpus * reserve_gib


def capacity(engine, gpu_bytes, kv_bytes_per_token):
    """The KV memory left over gpu_util of the engine.tp GPUs, in GiB, and the tokens it holds, at most the pool
    engine.kv_cache_tokens sets."""
    free_gib = kv_room_gib(engine, gpu_bytes, engine.tp)
    tokens = int(free_gib * GIB / kv_bytes_per_token) if free_gib > 0 else 0
    return free_gib, tokens if engine.kv_cache_tokens is None else min(tokens, engine.kv_cache_tokens)


def measure_cell(driver, writer, mode, steps, prompts, cell):

    def batch(step, phase, attempt=None, **extra):
        requests = [Request(ids, len(ids), output_length=step) for ids in prompts]
        options = {}
        if phase == "fit" and isinstance(driver, HttpDriver):
            options["on_usage"] = partial(record_tokenizer_fit, writer)
        rows = list(driver.run(requests, cell=dict(cell, step_point=step, phase=phase, attempt=attempt), **options))
        for r in rows:
            r.excluded_from_summary = phase != "fit"
            writer.append(r, **{k: f(r) for k, f in extra.items()})
        return rows

    if mode.return_outputs == "text":
        # Routing-parity audit: greedy ids must match the engine's DS_TOKEN_TRACE.
        batch(
            TEXT_TOKENS,
            "text",
            token_ids=lambda r: r.generated_token_ids[:TEXT_TOKENS],
            text=lambda r: r.generated_text,
        )
    batch(max(steps), "warm")
    out = []
    for attempt in range(mode.fit_attempts):
        walls = []
        for step in steps:
            rows = batch(step, "fit", attempt)
            out += rows
            walls.append(rows[0].batch_wall_s)
        if fit(steps, walls)[2] >= mode.fit_r2_stop:
            break
    return out


def score(driver, writer, prompts, cell, record):
    """The cell's prompt digests go into record's score_plan before the driver sees the requests; each row carries the
    digest of what was scored, so compare catches a prompt the driver repeated or swapped."""
    requests = [Request(ids, len(ids)) for ids in prompts]
    record.setdefault("score_plan", {})[f"{cell['ctx']}x{cell['bs']}"] = [sent_digest(r) for r in requests]
    results = driver.run(
        requests, cell={**cell, "step_point": None, "phase": "logits", "attempt": None}, return_outputs="logits"
    )
    for request, result in zip(requests, results, strict=True):
        result.excluded_from_summary = True
        result.sent_digest = sent_digest(request)
        writer.append(result)


def score_grid(trace, driver, cfg, writer):
    """maxlen SKIPs apply and nothing is timed."""
    record: dict = {"events": []}
    over = set(trace.cells_over_maxlen)
    for ctx, bs in trace.cells:
        if (ctx, bs) in over:
            event = {"event": "skip_maxlen", "ctx": ctx, "bs": bs}
            record["events"].append(event)
            print(grid_event_line(record, event), flush=True)
        else:
            score(driver, writer, trace.cell_prompts(ctx, bs)[0], {"ctx": ctx, "bs": bs, "tp": cfg.engine.tp}, record)
    return record, None, []


def run_bench(driver, cfg, writer):
    """A KV SKIP needs engine.kv_bytes_per_token, engine.weights_gib and device memory."""
    engine, hw, grid = cfg.engine, cfg.hardware, cfg.grid
    device = driver.device() if engine.kv_bytes_per_token and engine.weights_gib is not None else None
    cap = capacity(engine, device[1], engine.kv_bytes_per_token)[1] if device and device[1] else 0
    over = set(grid.cells_over_maxlen)
    record: dict = {"bench_log": str(driver.log_path), "events": []}
    kept: list = []
    for ctx, bs, spec in driver.cells:
        need = (ctx + hw.timing_steps + hw.max_seq_headroom) * bs
        if (ctx, bs) in over:
            event = {"event": "skip_maxlen", "ctx": ctx, "bs": bs}
        elif cap and need > cfg.mode.max_kv_fraction * cap:
            event = {"event": "skip_kv", "ctx": ctx, "bs": bs, "need": need, "cap": cap}
        else:
            kept.append((ctx, bs, spec))
            continue
        record["events"].append(event)
        print(grid_event_line(record, event), flush=True)
    rows = list(driver.run(kept, step_points=grid.step_points, tp=engine.tp))
    for row in rows:
        writer.append(row)
    return record, fit_run(rows, None, None, None), rows


def run_grid(trace, driver, cfg, writer):
    """record feeds the grid stdout lines and run.json; steps is fit_run over fit rows."""
    if getattr(driver, "measures_steps", False):
        return run_bench(driver, cfg, writer)
    if getattr(driver, "scores_only", False):
        return score_grid(trace, driver, cfg, writer)
    mode, engine = cfg.mode, cfg.engine
    eval_pos = mode.eval_decode_pos if mode.eval_decode_pos is not None else cfg.hardware.timing_steps // 2
    steps = trace.step_points
    kv_label = allocated_kv_dtype(engine, cfg.hardware.hf_home)
    gpu, gpu_bytes = driver.device()
    run = {"meta": meta(cfg, gpu, driver.version, eval_pos, steps), "kv": kv_label, "events": []}
    if trace.trace is not None:
        reqs = trace.trace
        run["trace"] = {
            "path": cfg.workload.source,
            "reqs": len(reqs.requests()),
            "workload_hash": reqs.workload_hash(),
        }
    shown = print_grid_tag_lines(run)

    kv_bytes_per_token = resolve_kv_bytes_per_token(engine, cfg.hardware.hf_home)
    # amd-smi, neuron-ls and tpu report no memory size, so those grids skip the KV SKIP.
    free_gib, cap = capacity(engine, gpu_bytes, kv_bytes_per_token) if gpu_bytes else (None, 0)
    run["capacity"] = {
        "mode": graph_mode(engine),
        "tp": engine.tp,
        "dtype": engine.dtype,
        "kv_bytes_per_token": kv_bytes_per_token,
        "free_gib": free_gib,
        "kv_tokens": cap,
    }
    shown = print_grid_tag_lines(run, shown)
    driver.warmup()
    run["warm_ok"] = True
    shown = print_grid_tag_lines(run, shown)

    over, top, rows = set(trace.cells_over_maxlen), max(steps), []
    for ctx, bs in trace.cells:
        need = (ctx + top) * bs
        if (ctx, bs) in over:
            run["events"].append({"event": "skip_maxlen", "ctx": ctx, "bs": bs})
        elif cap and need > mode.max_kv_fraction * cap:
            run["events"].append({"event": "skip_kv", "ctx": ctx, "bs": bs, "need": need, "cap": cap})
        else:
            # Checked at the first cell that needs it, so an all-SKIP run never asks.
            if trace.prompt_mode == "corpus" and not trace.corpus_path:
                reason = "prompt_mode=corpus needs QBENCH_CORPUS pointing at a text file"
                print(reason)
                writer.stop(None, "aborted", reason, 1)
            prompts, cycled = trace.cell_prompts(ctx, bs)
            if cycled:
                run["events"].append({"event": "cycled", "ctx": ctx, "bs": bs})
                shown = print_grid_tag_lines(run, shown)
            cell = {"ctx": ctx, "bs": bs, "tp": engine.tp}
            if mode.return_outputs == "logits":
                score(driver, writer, prompts, cell, run)
            cell_rows = measure_cell(driver, writer, mode, steps, prompts, cell)
            rows += cell_rows
            (step,) = fit_run(cell_rows, eval_pos, kv_bytes_per_token, engine.weights_gib)
            run["events"].append({"event": "result", "ctx": ctx, "bs": bs, "step": step})
        shown = print_grid_tag_lines(run, shown)
    run["done"] = True
    print_grid_tag_lines(run, shown)
    return run, fit_run(rows, eval_pos, kv_bytes_per_token, engine.weights_gib), rows


class SessionDispatcher:
    """request_id names a request or returns None; emit takes each result."""

    def __init__(self, trace, mode, workload, send, request_id, emit, plan=None):
        self.trace, self.mode, self.workload, self.plan = trace, mode, workload, plan
        self.salt_run = plan.run if plan is not None else ""
        self.stall = None  # ClientHealth.stall_s, set by measure()
        self.send, self.request_id, self.emit = send, request_id, emit
        self.sessions = trace.sessions()
        self.max_turns = getattr(trace, "max_turns", max(len(s) for s in self.sessions))
        self.pacing = trace.pacing
        self.open_loop = mode.load == "open"

    def announce(self):
        if not self.open_loop and self.pacing.pacing == "interleaved":
            print("WARNING: workload.pacing=interleaved is a turn-aligned herd (global barrier per turn).")
            print("         TTFT/TPOT spikes at turn boundaries are schedule artifacts, not production traffic.")
            print("         Default is per-session. Inter-turn waits are ignored under interleaved.")
            if self.pacing.use_recorded_arrivals:
                print(
                    "WARNING: workload.use_recorded_arrivals=true is ignored with workload.pacing=interleaved "
                    "under closed load (every agent starts turn 0 together)."
                )

    async def run(self, executed: dict):
        """Dispatch every session under the run's pacing and record each request; executed holds each sent digest."""
        self.executed = executed
        self.slots = asyncio.Semaphore(self.mode.concurrency)
        self.by_turn: dict[int, list] = {i: [] for i in range(self.max_turns)}
        self.served: list = []
        self.prev_context: dict = {}
        self.prev_output: dict = {}
        self.dead: set = set()
        # Failures with no success between them, across every agent, and the latest one's error; a recycled replay
        # ends when the streak reaches DEAD_SERVER_STREAK or the agent count.
        self.failed_in_a_row = 0
        self.last_error = ""
        self.warned = False
        # session_id -> (arrived, admitted, finished), seconds since start; the steady window reads these
        self.session_times: dict = {}
        # session_id -> the agent that played it, so the window opens only once each agent's first play is done
        self.agent_of: dict = {}
        self.free_agents: list = list(range(self.mode.concurrency))
        # session_id -> its last turn's completed_at_s, the rows' clock: a session finishes there
        self.last_done: dict = {}
        self.plays: list = []
        self.deadline_s: float | None = None
        self.stagger_s = first_start_stagger_s(self.mode.concurrency)
        self.start = time.perf_counter()
        if self.mode.duration_s > 0:
            await self._recycled()
        elif self.open_loop:
            await self._open()
        elif self.pacing.pacing == "per-session":
            await self._per_session()
        else:
            await self._interleaved()
        flat = []
        for turn in sorted(self.by_turn):
            for r in self.by_turn[turn]:
                if r.turn_index is None:
                    r.turn_index = turn
                flat.append(r)
        return flat, self.by_turn, self.served, self.start

    async def _dispatch(self, request, index, scheduled_at_s=None):
        sid, turn = request.session_id, request.turn

        def elapsed():
            return time.perf_counter() - self.start

        dispatched = elapsed()
        # Per-session pacing admits agents, not requests: an admitted agent sends its next turn at once.
        gated = not self.open_loop and self.pacing.pacing == "interleaved"
        async with self.slots if gated else no_limit():
            granted = elapsed()
            self.executed[sid, turn] = sent_digest(request, spliced_at(request, self.trace.replies))
            # The reply text is read only to splice it into a later prompt, so only live replies ask for it.
            result = await self.send(
                request, capture_text=self.trace.live_replies, request_id=self.request_id(sid, turn, index)
            )
        result.sent_digest = self.executed[sid, turn]
        annotate_request_observability(
            result,
            request_index=index,
            request=request,
            scheduled_at_s=scheduled_at_s,
            dispatch_started_at_s=dispatched,
            semaphore_acquired_at_s=granted,
            completed_at_s=completed_at(result, self.start),
            run_start=self.start,
        )
        note_client_stall(result, self.stall)
        enforce_first_chunk(result)
        enforce_usage(self.mode, result)
        enforce_output_length(self.mode, request, result)
        annotate_multi_turn_cache_estimate(
            result,
            session_id=sid,
            turn_index=turn,
            previous_context_tokens=self.prev_context.get(sid, 0),
            cache_block_size=self.mode.prefix_cache_block_size,
            previous_output_tokens=self.prev_output.get(sid, 0),
            # Placeholders mean the engine reply is spliced into later prompts.
            reply_in_cache=bool(self.trace.replies.get(sid)),
        )
        self.served.append((request, result))
        self.last_done[sid] = result.completed_at_s
        self.emit(request, result)
        abort_on_client_error(result)
        return result

    def _record(self, request, result):
        sid = request.session_id
        self.by_turn[request.turn].append(result)
        if result.success and result.input_tokens > 0:
            self.prev_context[sid] = int(result.input_tokens)
            self.prev_output[sid] = int(result.output_tokens or 0)
        if result.success:
            self.failed_in_a_row = 0
            self._feed_reply_back(sid, request.turn, result)
        else:
            self.failed_in_a_row += 1
            self.last_error = result.error or result.error_kind or "failed"
            self.dead.add(sid)

    def _feed_reply_back(self, sid, turn, result):
        replies = self.trace.replies.get(sid)
        if not replies:
            if not self.warned:
                self.warned = True
                print(
                    "WARNING: this dataset has no assistant placeholders; "
                    "replies are not fed back (trace replay keeps recorded "
                    "assistant turns).",
                    flush=True,
                )
            return
        if result.generated_text and turn < len(replies):
            replies[turn]["content"] = result.generated_text

    def _wait_s(self, request):
        p = self.pacing
        return inter_turn_wait_s(
            request, tool_wait_ms=p.tool_wait_ms, human_wait_ms=p.human_wait_ms, use_recorded_waits=p.use_recorded_waits
        )

    def _print_waits(self):
        p = self.pacing
        if p.tool_wait_ms or p.human_wait_ms or p.use_recorded_waits:
            print(
                f"  Inter-turn waits: tool_wait_ms={p.tool_wait_ms:g} "
                f"human_wait_ms={p.human_wait_ms:g} "
                f"recorded={'on' if p.use_recorded_waits else 'off'}"
            )

    async def _turns(self, turns, index_of, arrive_at_s=None):
        """One agent playing a session: its turns in order, each after the recorded wait; a failed turn ends the play."""
        last = len(turns) - 1
        result = None
        for request in turns:
            result = await self._dispatch(request, index_of(request), arrive_at_s if request.turn == 0 else None)
            self._record(request, result)
            if not result.success:
                break
            wait_s = self._wait_s(request)
            if wait_s > 0 and request.turn < last:
                await sleep_until_elapsed(self.start, result.completed_at_s + wait_s)
        return result

    async def _open(self):
        n = len(self.sessions)
        if self.pacing.use_recorded_arrivals:
            arrivals = [s[0].arrival_ts or 0.0 for s in self.sessions]
            print(
                f"  Open loop: {n} sessions at recorded arrival_time_ms; turns sequential within a session, no barrier"
            )
        else:
            spec = self.workload.arrival
            offsets = parse_arrival(spec, n, self.workload.seed)
            assert offsets is not None, "the loader refuses arrival=trace without recorded arrivals"
            arrivals = [t / self.workload.speed for t in offsets]
            print(
                f"  Open loop: {n} sessions arriving at "
                f"{offered_rate(spec)} sess/s ({spec.partition(':')[0]}); "
                f"turns sequential within a session, no barrier"
            )
        self._print_waits()
        counter = itertools.count()

        async def session(turns, arrive_at_s):
            await sleep_until_elapsed(self.start, arrive_at_s)
            await self._turns(turns, lambda r: next(counter), arrive_at_s)

        await gather_cancel_on_error(*[session(s, t) for s, t in zip(self.sessions, arrivals)])
        done = [r for v in self.by_turn.values() for r in v if r is not None]
        if done and not any(r.success for r in done):
            raise RunAborted(f"ABORT: all {len(done)} requests failed. First error: {first_error(done)}")

    async def _per_session(self):
        index = {(r.session_id, r.turn): i for i, r in enumerate(r for s in self.sessions for r in s)}
        print(
            f"  Per-session pacing: {len(self.sessions)} sessions, {len(index)} requests, "
            f"{self.mode.concurrency} agents at once; an agent runs its session's turns back to back, "
            f"waits included, and the next session starts when one finishes"
        )
        self._print_waits()
        recorded = self.pacing.use_recorded_arrivals
        if recorded:
            print("  Session starts: recorded arrival_time_ms, then the wait for a free agent")
        agents = asyncio.Semaphore(self.mode.concurrency)

        def elapsed():
            return time.perf_counter() - self.start

        async def session(turns, k):
            arrived = turns[0].arrival_ts or 0.0
            if recorded:
                await sleep_until_elapsed(self.start, arrived)
            else:
                # The first C sessions would all start at once; later ones wait for an agent anyway.
                await asyncio.sleep(min(k, self.mode.concurrency - 1) * self.stagger_s)
            async with agents:
                # Agents hand over first in, first out: the first C sessions take distinct agents, and a session
                # that finishes early frees its agent for the next session instead of a fresh one.
                agent = self.free_agents.pop(0)
                admitted = elapsed()
                await self._turns(turns, lambda r: index[(r.session_id, r.turn)])
                sid = turns[0].session_id
                self.session_times[sid] = (arrived if recorded else admitted, admitted, self.last_done[sid])
                self.agent_of[sid] = agent
                self.free_agents.append(agent)

        await gather_cancel_on_error(*[session(s, k) for k, s in enumerate(self.sessions)])
        results = [r for v in self.by_turn.values() for r in v]
        if results and not any(r is not None and r.success for r in results):
            raise RunAborted(f"ABORT: All {len(results)} requests failed. First error: {first_error(results)}")

    async def _recycled(self):
        """Recycled replay: agents draw salted plays until the deadline. A failed turn ends its play; a run in which
        DEAD_SERVER_STREAK requests (or one per agent, if more) failed in a row ends aborted, because a dead server
        would otherwise have every agent drawing failed plays at full speed. A run in which an agent has not
        finished its first play by the deadline ends aborted there: its steady window opens only after the deadline,
        so the drain would measure nothing. Its settings are refused before launch: the loader takes closed-loop,
        per-session pacing only, and runner.profile_trace a trace with recorded replies."""
        n, agents, self.deadline_s = len(self.sessions), self.mode.concurrency, self.mode.duration_s
        print(
            f"  Recycled replay: {n} sessions in a cycle, {agents} agents for {self.deadline_s:g} s; a play started "
            "before the deadline runs to its end once every agent has finished a first play, and every play carries "
            "its own salt"
        )
        self._print_waits()
        draws, indexes = itertools.count(), itertools.count()
        streak_limit = max(agents, DEAD_SERVER_STREAK)

        def elapsed():
            return time.perf_counter() - self.start

        async def agent(a):
            await asyncio.sleep(a * self.stagger_s)
            while elapsed() < self.deadline_s:
                k = next(draws)
                turns = play(self.sessions[k % n], self.workload.seed, k // n, self.workload.salt, self.salt_run)
                self.plays.append(turns)
                admitted = elapsed()
                await self._turns(turns, lambda r: next(indexes))
                self.session_times[turns[0].session_id] = (admitted, admitted, self.last_done[turns[0].session_id])
                self.agent_of[turns[0].session_id] = a
                if self.failed_in_a_row >= streak_limit:
                    raise RunAborted(
                        f"ABORT: {self.failed_in_a_row} requests failed in a row across {agents} agents; no request "
                        f"succeeds any more. Last error: {self.last_error}"
                    )

        async def first_plays_by_the_deadline():
            await asyncio.sleep(max(0.0, self.deadline_s - elapsed()))
            short = agents - len(first_plays(self.session_times, agents, self.agent_of))
            if short:
                raise RunAborted(
                    f"ABORT: {short} of {agents} agents had not finished a first play at the {self.deadline_s:g} s "
                    "deadline; the steady window would open after it, so the run stops there"
                )

        await gather_cancel_on_error(*(agent(a) for a in range(agents)), first_plays_by_the_deadline())

    async def _interleaved(self):
        admitted: dict = {}
        for turn in range(self.max_turns):
            batch = [s[turn] for s in self.sessions if s[0].session_id not in self.dead and turn < len(s)]
            if not batch:
                continue
            print(f"  Turn {turn + 1}/{self.max_turns}: dispatching {len(batch)} requests...")
            offset = sum(len(v) for v in self.by_turn.values())
            completed = await gather_cancel_on_error(*[self._dispatch(r, offset + i) for i, r in enumerate(batch)])
            if not any(r is not None and r.success for r in completed):
                raise RunAborted(
                    f"ABORT: All {len(completed)} requests in turn {turn + 1} "
                    f"failed. First error: {first_error(completed)}"
                )
            for request, result in zip(batch, completed):
                self._record(request, result)
                admitted.setdefault(request.session_id, result.semaphore_acquired_at_s)
        # A session is admitted when its first turn takes a slot and finishes with the last turn it played.
        for sid, at in admitted.items():
            self.session_times[sid] = (at, at, self.last_done[sid])
