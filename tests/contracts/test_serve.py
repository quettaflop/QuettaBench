"""serve.run over a Trace and a Driver with no server."""

import asyncio
import contextlib
import copy
import dataclasses
import gc
import hashlib
import http.server
import io
import json
import signal
import tempfile
import threading
import time
import unittest
import weakref
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from quettabench import cli, compare
from quettabench.config.schema import Config, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.engines.drivers import GridBatchFailed, HttpDriver, InProcessDriver
from quettabench.metrics.results import RunStopped, RunWriter
from quettabench.metrics.summary import SPEC_NOT_TOTALLED, RequestResult, steady_window
from quettabench.modes import serve
from quettabench.workloads.base import Request
from quettabench.workloads.live import RealTrace
from quettabench.workloads.plan import freeze, sent_digest
from quettabench.workloads.sessions import SessionTrace, TurnPacing
from tests.contracts import helpers
from tests.golden._harness import DENSE_CONFIG


class FakeDriver:
    model, version = "m", None
    in_flight = 0

    def __init__(self, fail=lambda r: False, short=None):
        self.fail, self.sent, self.resets = fail, [], 0
        self.short = short or {}  # (session, turn) -> output tokens to return instead of the planned length

    @asynccontextmanager
    async def session(self, concurrency, open_loop=False, read_timeout_s=None, *, drain_timeout_s=None):
        yield None

    def quiet_s(self):
        return 0.0

    async def send(self, request, request_id=None, capture_text=False, **sampling):
        self.sent.append((copy.deepcopy(request.messages), request_id, sampling))
        if self.fail(request):
            return RequestResult(success=False, e2el=0.01, error="boom", error_kind="http_error")
        n = self.short.get((request.session_id, request.turn), request.max_tokens or 4)
        return RequestResult(
            sent_perf_s=time.perf_counter(),
            success=True,
            ttft=0.001,
            itl=[0.001] * (n - 1),
            e2el=0.001 * n,
            input_tokens=request.prompt_len or 8,
            output_tokens=n,
            usage_reported=True,
            generated_text=f"reply{request.turn}" if capture_text else None,
        )

    async def reset(self):
        self.resets += 1
        return "reset"


class TimedDriver(FakeDriver):
    """Every request takes 5 ms; counts the sessions and requests open at once."""

    def __init__(self, last_turn=2, **kw):
        super().__init__(**kw)
        self.last_turn = last_turn
        self.open_sessions: set = set()
        self.inflight = 0
        self.peak = {"sessions": 0, "requests": 0}

    async def send(self, request, **kw):
        sent = time.perf_counter()
        self.open_sessions.add(request.session_id)
        self.inflight += 1
        self.peak["sessions"] = max(self.peak["sessions"], len(self.open_sessions))
        self.peak["requests"] = max(self.peak["requests"], self.inflight)
        await asyncio.sleep(0.005)
        self.inflight -= 1
        if request.turn == self.last_turn:
            self.open_sessions.discard(request.session_id)
        result = await super().send(request, **kw)
        result.sent_perf_s = sent
        return result


class Spoiled(FakeDriver):
    """Hands request 2's reply to spoil before returning it."""

    def __init__(self, spoil):
        super().__init__()
        self.spoil = spoil

    async def send(self, request, **kw):
        result = await super().send(request, **kw)
        if request.order == 2:
            self.spoil(result)
        return result


class Tamper(FakeDriver):
    """While the first request is out, changes the trace's request `order` in place."""

    def __init__(self, trace, order, change):
        super().__init__()
        self.target, self.change = next(r for r in trace.requests() if r.order == order), change

    async def send(self, request, **kw):
        if request.order == 0:
            self.change(self.target)
        return await super().send(request, **kw)


def config(mode):
    return Config(engine=EngineCfg(), workload=WorkloadCfg(), mode=mode, hardware=HardwareCfg())


def single_trace(n=6):
    return RealTrace([Request([i + 1] * 4, 4, order=i, output_length=3) for i in range(n)], "t.jsonl", "jsonl")


def session_trace(sessions=2, turns=3, recorded=False):
    """Live-reply sessions with empty assistant placeholders, or recorded ones as a trajectory file has."""
    reqs, replies = [], {}
    for s in range(sessions):
        replies[s] = [{"role": "assistant", "content": f"recorded {s} {t}" if recorded else ""} for t in range(turns)]
        history = []
        for t in range(turns):
            history = history + [{"role": "user", "content": f"s{s}t{t}"}]
            reqs.append(Request([], 0, order=len(reqs), output_length=2, session_id=s, turn=t, messages=list(history)))
            history = history + [replies[s][t]]
    trace = SessionTrace(reqs, "s.jsonl", "jsonl")
    trace.pacing = TurnPacing("per-session")
    if not recorded:
        trace.replies, trace.live_replies = replies, True
    return trace


def recorded_trace(sessions=5, turns=2):
    return session_trace(sessions, turns, recorded=True)


def run(trace, driver, mode, workload=serve.DEFAULT_WORKLOAD, results_dir=None):
    writer = RunWriter(results_dir, config(mode))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            summary = serve.run(trace, driver, mode, writer, workload)
        except RunStopped as e:
            return e.code, out.getvalue()
    return summary, out.getvalue()


def read_run(td):
    rows = [json.loads(line) for line in (Path(td) / "requests.jsonl").read_text().splitlines()]
    return rows, json.loads((Path(td) / "run.json").read_text())


class ClientSampler(unittest.TestCase):
    @unittest.skipUnless(serve.sys.platform == "linux", "timerfd requires Linux")
    def test_timerfd_rounds_into_the_next_second(self):
        fd = serve.periodic_timerfd(1.99999999975, 0.99999999975)
        self.addCleanup(serve.os.close, fd)
        self.assertGreaterEqual(fd, 0)

    def test_sampler_setup_error_cleans_up(self):
        async def go():
            callbacks = list(gc.callbacks)
            for phase in ("create", "register"):
                reader, writer = serve.os.pipe2(serve.os.O_NONBLOCK)
                try:
                    timer = {"side_effect": OSError("create")} if phase == "create" else {"return_value": reader}
                    with (
                        patch.object(serve, "periodic_timerfd", **timer),
                        patch.object(asyncio.get_running_loop(), "add_reader", side_effect=OSError("register")),
                        self.assertRaisesRegex(OSError, phase),
                    ):
                        await serve.measure(single_trace(), FakeDriver(), ModeCfg(warmup=0), None, WorkloadCfg(), None)
                    self.assertEqual(gc.callbacks, callbacks)
                    if phase == "register":
                        with self.assertRaises(OSError):
                            serve.os.fstat(reader)
                finally:
                    with contextlib.suppress(OSError):
                        serve.os.close(reader)
                    serve.os.close(writer)
                    gc.callbacks[:] = callbacks

        asyncio.run(go())

    def test_stall_union_unsorted(self):
        health = serve.ClientHealth()
        health.stalls.append((11, 12))
        health._record(10, 2)
        self.assertEqual(health.stall_s(11, 13), 1.0)

    def test_stop_reads_the_last_ready_tick(self):
        async def go():
            health = serve.ClientHealth()
            reader, writer = serve.os.pipe2(serve.os.O_NONBLOCK)
            try:
                with patch.object(serve, "periodic_timerfd", return_value=reader):
                    health.start()
                    health._due = time.perf_counter() - 0.1
                    serve.os.write(writer, (1).to_bytes(8, serve.sys.byteorder))
                    await health.stop()
                self.assertEqual(len(health.samples), 1)
                self.assertGreaterEqual(health.samples[0][1], 0.1)
            finally:
                serve.os.close(writer)

        asyncio.run(go())

    def test_early_fallback_wake_reports_zero_lag(self):
        async def go():
            health = serve.ClientHealth()
            with (
                patch.object(time, "perf_counter", side_effect=[2.0, 2.0, 2.0]),
                patch.object(asyncio, "sleep", side_effect=[None, asyncio.CancelledError]),
                self.assertRaises(asyncio.CancelledError),
            ):
                await health._sleep_ticks()
            self.assertEqual(health.samples, [(2.0, 0.0)])

        asyncio.run(go())

    def test_freeze_survivors(self):
        class Node:
            pass

        if gc.isenabled():
            gc.disable()  # no automatic pass may collect the cycle before it is frozen
            self.addCleanup(gc.enable)
        self.addCleanup(gc.unfreeze)
        health = serve.ClientHealth()
        cycle = Node()
        cycle.self = cycle
        garbage = weakref.ref(cycle)
        del cycle
        frozen_before = gc.get_freeze_count()
        health.freeze_survivors()
        self.assertEqual(health.freezes, 1)
        self.assertGreater(gc.get_freeze_count(), frozen_before)
        gc.collect()
        self.assertIsNotNone(garbage())
        gc.unfreeze()
        gc.collect()
        self.assertIsNone(garbage())


class SingleTurn(unittest.TestCase):
    def test_row_fill_error_fails_the_run(self):
        mode = ModeCfg(warmup=0, min_success_rate=0.5)
        with tempfile.TemporaryDirectory() as td:
            writer = RunWriter(td, config(mode))
            with (
                patch.object(writer, "_apply_fill", side_effect=OSError("cannot finalize rows")),
                self.assertRaisesRegex(OSError, "cannot finalize rows"),
            ):
                serve.run(single_trace(4), FakeDriver(fail=lambda q: q.order == 0), mode, writer)
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]
            self.assertEqual(status["status"], "failed")
            self.assertIn("1 failed", status["reason"])

    def test_ttft_activity_labels(self):
        # Unsorted wire sends. Row 3 is active while rows 1 and 2 finish; both final sends tie.
        spans = [(4, 7), (0, 1), (38, 40), (2, 69), (99, 100), (129, 130), (160, 161), (160, 162)]

        class Driver(FakeDriver):
            async def send(self, request, **kwargs):
                row = await super().send(request, **kwargs)
                start, end = spans[request.order]
                clock[0] = max(clock[0], base + end)
                row.sent_perf_s = base + start
                row.stream_closed_s = end - start
                row.ttft = 0.9 if request.order in (1, 4, 6, 7) else 0.01
                return row

        base = 100.0
        clock = [base]
        health = {"loop_lag_ms": serve.loop_lag_ms([(0, 0)]), "gc_passes": 0, "gc_gen2_passes": 0}
        # Synthetic wire intervals and client health must share a clock. No physical loop or GC samples.
        with (
            patch.object(serve.time, "perf_counter", side_effect=lambda: clock[0]),
            patch.object(serve, "ClientHealth") as sampler,
            tempfile.TemporaryDirectory() as td,
        ):
            sampler.return_value.stop = mock.AsyncMock()
            sampler.return_value.stall_s.return_value = 0.0
            sampler.return_value.section.return_value = {**health, "gc_pause_ms": {"max": 0}}
            summary, _ = run(single_trace(len(spans)), Driver(), ModeCfg(concurrency=2, warmup=0), results_dir=td)
            rows, doc = read_run(td)
        ttfts = [r["ttft_ms"] for r in sorted(rows, key=lambda r: r["request_index"])]
        self.assertEqual(ttfts, [10, 900, 10, 10, 900, 10, 900, 900])
        section = doc["summary"]["ttft_activity"]
        self.assertEqual(section["idle_s"], 30)
        self.assertEqual(section["first_observed_ttft_ms"], {"n": 1, "50": 900, "90": 900, "99": 900})
        self.assertEqual(section["after_idle_ttft_ms"], {"n": 3, "50": 900, "90": 900, "99": 900})
        self.assertEqual(section["warm_only_ttft_ms"], {"n": 4, "50": 10, "90": 10, "99": 10})
        separated = [(p["request_index"], p["phase"], p["idle_s"], p["ttft_ms"]) for p in section["separated"]]
        self.assertEqual(separated[0], (1, "first_observed", None, 900))
        self.assertEqual(separated[1:], [(i, "after_idle", 30, 900) for i in (4, 6, 7)])
        self.assertEqual(doc["summary"]["serve"]["steady_ttft_ms"]["p99"], 900)
        self.assertEqual(summary.core.steady_p99_ttft_ms, 900)

    def test_ttft_activity_idle_edges(self):
        rows = [
            RequestResult(success=True, request_index=0, sent_at_s=0, completed_at_s=1, ttft=0.3),
            RequestResult(success=False, request_index=1, sent_at_s=1, completed_at_s=40),
            RequestResult(
                success=True, request_index=2, sent_at_s=40, completed_at_s=75, excluded_from_summary=True, ttft=0.9
            ),
            RequestResult(success=True, request_index=3, sent_at_s=75, completed_at_s=76, ttft=0.01),
        ]
        section = serve.ttft_activity(rows, 30)
        self.assertEqual([(p["request_index"], p["phase"]) for p in section["separated"]], [(0, "first_observed")])
        self.assertEqual(section["warm_only_ttft_ms"], {"n": 1, 50: 10, 90: 10, 99: 10})
        self.assertIsNone(section["after_idle_ttft_ms"])
        # A first request held out (discard_first) keeps its label but not its figure.
        rows[0].excluded_from_summary = True
        held = serve.ttft_activity(rows, 30)
        self.assertEqual((held["first_observed_ttft_ms"], held["separated"][0]["request_index"]), (None, 0))
        for end in (None, float("inf")):
            rows[1].completed_at_s = end
            unknown = serve.ttft_activity(rows, 30)
            self.assertEqual((unknown["unknown_requests"], unknown["warm_only_ttft_ms"]), (4, None))

    def test_open_loop_measures_from_arrival_and_stamps_the_schedule(self):
        trace = single_trace(4)
        before = trace.workload_hash()
        workload = WorkloadCfg(arrival="poisson:500", seed=3)
        summary, _ = run(trace, FakeDriver(), ModeCfg(load="open", warmup=0), workload)
        self.assertEqual({r.ttft_basis for r in summary.rows}, {"arrival"})
        self.assertTrue(all(r.arrival_ts is not None for r in trace.requests()))
        self.assertNotEqual(trace.workload_hash(), before)
        self.assertEqual(summary.core.target_rate, 500.0)

    def test_a_failed_request_marks_the_run_partial_and_withholds_its_latency(self):
        mode = ModeCfg(concurrency=2, warmup=0, min_success_rate=0.5)
        with tempfile.TemporaryDirectory() as td:
            _, out = run(single_trace(8), FakeDriver(fail=lambda r: r.order == 0), mode, results_dir=td)
            _, doc = read_run(td)
        s = doc["summary"]
        self.assertEqual(doc["run_status"], {"status": "partial", "reason": "1 failed (http_error=1)"})
        self.assertEqual((s["failed_requests"], s["workload"]["match"], s["workload"]["n"]), (1, True, 8))
        self.assertEqual([s[k] for k in ("mean_ttft_ms", "p99_ttft_ms", "p99_tpot_ms", "p99_e2el_ms")], [None] * 4)
        self.assertEqual((s["serve"]["ttft_ms"], s["serve"]["tpot_ms"]), (None, None))
        self.assertTrue(all(value is None for key, value in s["ttft_activity"].items() if key.endswith("_ms")))
        self.assertIn("1 requests failed", s["withheld"]["latency_percentiles"])
        self.assertGreater(s["output_token_throughput"], 0)  # throughput and counts stay
        self.assertIn("SERVE_SUMMARY n=7 ttft_ms=withheld tpot_ms=withheld req_s=", out)
        clean, _ = run(single_trace(8), FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertIsNotNone(clean.core.p99_ttft_ms)

    def test_a_reply_the_client_cannot_time_or_count_is_a_failed_row(self):
        def no_chunk(r):
            r.ttft, r.itl = None, []

        def no_usage(r):
            r.usage_reported = False  # e.g. a usage block without prompt_tokens

        def short(r):
            r.output_tokens = 1

        cases = [
            ("no token chunk", no_chunk, {}, "empty_reply", "the reply carried no token chunk"),
            ("no full usage block", no_usage, {}, "missing_usage", "the reply did not report both prompt_tokens"),
            ("short under exact_output_length", short, {"exact_output_length": True}, "short_output", "1 output"),
        ]
        for name, spoil, extra, kind, error in cases:
            with self.subTest(name):
                summary, _ = run(single_trace(6), Spoiled(spoil), ModeCfg(concurrency=2, warmup=0, **extra))
                (bad,) = [r for r in summary.rows if not r.success]
                self.assertEqual((bad.request_index, bad.error_kind), (2, kind))
                self.assertTrue(bad.error.startswith(error), bad.error)
                self.assertEqual((summary.status, summary.core.failed_requests), ("partial", 1))
                self.assertEqual(summary.sections["serve"]["n"], 5)
        # mode.allow_missing_usage keeps the row, zero-filled.
        kept, _ = run(single_trace(6), Spoiled(no_usage), ModeCfg(concurrency=2, warmup=0, allow_missing_usage=True))
        self.assertEqual(kept.core.failed_requests, 0)

    def test_a_request_changed_after_the_plan_was_frozen_fails_the_identity_gate(self):
        def prompt(r):
            r.prompt_token_ids[0] = 999

        def user_message(r):
            r.messages[-1].update(content="tampered")

        def recorded_reply(r):
            r.messages[1].update(content="rewritten")

        recorded = recorded_trace(2, 3)
        recorded.live_replies = True  # only the placeholders the run splices are left out of the digest
        cases = [
            ("a single-turn prompt", single_trace(4), 2, prompt, "2", 1),
            ("a user message", session_trace(), 1, user_message, "0:1", 2),
            ("a recorded assistant turn under live replies", recorded, 1, recorded_reply, "0:1", 2),
        ]
        for name, trace, order, change, where, differ in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as td:
                code, out = run(trace, Tamper(trace, order, change), ModeCfg(concurrency=1, warmup=0), results_dir=td)
                rows, _ = read_run(td)
                self.assertEqual(code, 3)
                self.assertIn(f"first_mismatch={where} (differs from the plan)", out)
                self.assertIn("WORKLOAD_MISMATCH replayed workload differs from the trace; comparison is void", out)
                self.assertEqual(sum(r["planned_digest"] != r["sent_digest"] for r in rows), differ)

    def test_an_engine_reply_spliced_into_a_placeholder_passes_the_identity_gate_and_feeds_later_turns(self):
        trace, driver = session_trace(), FakeDriver()
        summary, _ = run(trace, driver, ModeCfg(concurrency=1, warmup=0))
        last_turn = next(m for m, _, _ in driver.sent if m[-1]["content"] == "s0t2")
        self.assertEqual([m["content"] for m in last_turn if m["role"] == "assistant"], ["reply0", "reply1"])
        self.assertEqual([m["content"] for m in trace.replies[1]], ["reply0", "reply1", "reply2"])
        w = summary.sections["workload"]
        self.assertEqual((w["match"], w["n"], w["of"]), (True, 6, 6))


class WarmupDriver:
    """Raises from send, outside any stream, for the requests in raising and answers the rest; with failing, every
    reply is a failed one, as a server that refuses the profile gives."""

    def __init__(self, raising=(), failing=False):
        self.raising, self.failing = raising, failing

    async def send(self, request, **sampling):
        if request.order in self.raising:
            raise TypeError(f"request {request.order} has no prompt to send")
        if self.failing:
            return RequestResult(success=False, error="HTTP 400", error_kind="http_error")
        return RequestResult(success=True, e2el=0.001, output_tokens=3, usage_reported=True)


def run_warmup(driver, count=4):
    """What warmup raised, or None, and what it printed."""
    trace = RealTrace([Request([i + 1] * 4, 4, order=i, output_length=3) for i in range(count)], "t.jsonl", "jsonl")
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            asyncio.run(serve.warmup(trace, driver, ModeCfg(concurrency=2, warmup=count), count, False))
        except Exception as e:
            return e, out.getvalue()
    return None, out.getvalue()


class WarmupErrors(unittest.TestCase):
    def test_warmup_raise_not_blamed_on_server(self):
        for raising in ((0, 1, 2, 3), (2,)):
            with self.subTest(raising=raising):
                raised, out = run_warmup(WarmupDriver(raising))
                self.assertIsInstance(raised, TypeError)
                self.assertIn(f"Warmup request raised TypeError: request {raising[0]} has no prompt to send", out)
                self.assertNotIn("not serving", out)
        raised, _ = run_warmup(WarmupDriver(failing=True))
        self.assertIsInstance(raised, serve.RunAborted)
        self.assertIn("The server is not serving this profile", str(raised))
        self.assertEqual(run_warmup(WarmupDriver())[0], None)


class Sessions(unittest.TestCase):
    def test_failed_drain_completion_time(self):
        row = RequestResult(success=False, error_kind="connection_error", sent_perf_s=101.0, stream_closed_s=0.025)
        with mock.patch.object(serve.time, "perf_counter", return_value=101.075):
            self.assertAlmostEqual(serve.completed_at(row, 100), 1.025)
            row.stream_closed_s = None
            self.assertAlmostEqual(serve.completed_at(row, 100), 1.075)

    def test_transport_cleanup_does_not_extend_measured_requests_or_double_count_tool_waits(self):
        mode = ModeCfg(concurrency=1, warmup=0)
        done = dict(success=True, stream_closed_s=0.025, ttft=0.005, e2el=0.01, input_tokens=4, output_tokens=2)
        for wait_ms, drain in ((0, 0), (0, 0.05), (20, 0.05)):
            with self.subTest(wait_ms=wait_ms, drain=drain):
                clock, rows = [100.0], []

                async def send(request, **kwargs):
                    sent = clock[0]
                    clock[0] += 0.025 + drain  # DONE at 25 ms; reuse waits until HTTP EOF.
                    return RequestResult(sent_perf_s=sent, usage_reported=True, **done)

                async def sleep(delay):
                    clock[0] += delay

                def emit(request, row):
                    rows.append(row)

                with (
                    mock.patch.object(time, "perf_counter", side_effect=lambda: clock[0]),
                    mock.patch.object(asyncio, "sleep", sleep),
                ):
                    trace = session_trace(3, 2)
                    trace.pacing = TurnPacing("per-session", tool_wait_ms=wait_ms)
                    dispatch = serve.SessionDispatcher(trace, mode, serve.DEFAULT_WORKLOAD, send, lambda *a: "r", emit)
                    asyncio.run(dispatch.run({}))
                for row in rows:
                    self.assertAlmostEqual(row.completed_at_s - row.sent_at_s, 0.025)
                    self.assertAlmostEqual(row.client_request_wall_s, 0.025)
                self.assertAlmostEqual(serve.aggregate(rows, clock[0] - 100).busy_time_s, len(rows) * 0.025)
                self.assertAlmostEqual(rows[1].sent_at_s - rows[0].completed_at_s, max(drain, wait_ms / 1000))
                self.assertAlmostEqual(dispatch.session_times[0][2], rows[1].sent_at_s + 0.025)
                window = steady_window(dispatch.session_times, 1, agent_of=dispatch.agent_of)
                if drain:
                    self.assertIn("an agent was idle 0.050 s", window["reason"])
                else:
                    self.assertAlmostEqual(window["start_s"], rows[1].sent_at_s + 0.025)

    def test_a_session_run_has_a_steady_ttft_only_in_its_steady_window(self):
        def steady_ttft_keys(node, path=""):
            for k, v in node.items() if isinstance(node, dict) else ():
                p = f"{path}.{k}".lstrip(".")
                if "steady" in k and "ttft" in k and v is not None:
                    yield p
                yield from steady_ttft_keys(v, p)

        # The fake driver's 1 ms TTFT would be withheld by the lag rules, which have their own tests.
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(serve, "LATENCY_BIAS_LIMIT", 1e9),
            mock.patch.object(serve, "LOOP_LAG_LIMIT_MS", 1e9),
        ):
            summary, _ = run(session_trace(12, 3), TimedDriver(), ModeCfg(concurrency=3, warmup=0), results_dir=td)
            _, run_json = read_run(td)
        self.assertEqual(list(steady_ttft_keys(run_json)), [])
        steady = run_json["summary"]["steady"]
        self.assertTrue(steady["valid"])
        self.assertIsNotNone(steady["ttft_ms"])
        # The serve section's rates divide by the whole run's span.
        core = summary.core
        self.assertEqual(core.measured_window, "first send to last completion")
        self.assertAlmostEqual(summary.sections["serve"]["tok_s"], core.total_output_tokens / core.measured_window_s)
        # A single-turn closed loop keeps the requests past the first C as its steady TTFT.
        single, _ = run(single_trace(6), FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertIsNotNone(single.sections["serve"]["steady_ttft_ms"])

    def test_client_health_times_a_stalled_loop_and_each_gc_pass(self):
        async def go():
            health = serve.ClientHealth()
            health.start()
            await asyncio.sleep(0.2)
            time.sleep(0.06)  # the loop cannot run while this blocks
            gc.collect()
            await asyncio.sleep(0.05)
            await health.stop()
            return health.section()

        c = asyncio.run(go())
        # The stall is about a fifth of the wall time: past p99, short of p50.
        self.assertGreaterEqual(c["loop_lag_ms"]["max"], 50.0)
        self.assertGreaterEqual(c["loop_lag_ms"]["99"], 50.0)
        self.assertLess(c["loop_lag_ms"]["50"], 50.0)
        self.assertGreaterEqual((c["gc_passes"], c["gc_gen2_passes"]), (1, 1))

    def test_loop_lag_percentiles_weigh_each_sample_by_the_wall_time_it_spans(self):
        # 199 on-time samples span 1.99 s and one 1 s stall spans 1.01 s: the stall is a third of the time, so
        # p99 is the stall although it is one sample in 200.
        lag = serve.loop_lag_ms([(0.0, 0.0)] * 199 + [(0.0, 1.0)])
        self.assertEqual(lag["method"], "time-weighted upper rank")
        self.assertEqual([lag[k] for k in ("50", "99", "max")], [0.0, 1000.0, 1000.0])
        self.assertAlmostEqual(lag["mean"], 1000 * 1.01 / 3.0, places=6)

    def test_latency_is_valid_unless_a_stall_could_move_a_published_percentile_by_over_one_percent(self):
        def rows(stalled, stall_ttft, stall=None, n=200):
            out = []
            for i in range(n):
                over = (stall if stall is not None else stall_ttft) if i < stalled else 0.0
                ttft_stall = stall_ttft if i < stalled else 0.0
                r = RequestResult(success=True, ttft=0.1 + ttft_stall, e2el=2.0 + over, output_tokens=50)
                r.client_stall_s, r.client_stall_ttft_s = over, ttft_stall
                out.append((None, r))
            return out

        # Twenty 10 ms stalls inside 1.9 s decodes move no percentile by 1%: valid.
        self.assertEqual(serve.client_stall_reasons(rows(20, 0.0, stall=0.01), None), [])
        # A 100 ms stall on 3% of first chunks doubles ttft p99: withheld, naming the worst.
        (why,) = serve.client_stall_reasons(rows(6, 0.1), None)
        self.assertTrue(why.startswith("client stalls could have moved ttft p99 by 50.0%, over 1%: 200.0 ms measured"))
        # A late loop alone is a note, unless its mean lag reads each first chunk late by over 1% of TTFT p50.
        late = {"loop_lag_ms": {"50": 0.1, "99": 5.1, "max": 30.0, "mean": 0.1}}
        self.assertEqual(serve.client_stall_reasons(rows(0, 0.0), late), [])
        pairs = [(None, RequestResult(success=True, ttft=0.02, e2el=0.1, output_tokens=5)) for _ in range(10)]
        lagging = {"loop_lag_ms": {"50": 1.4, "99": 4.0, "max": 4.5, "mean": 1.4}}
        (why,) = serve.client_stall_reasons(pairs, lagging)
        self.assertIn("late by 1.40 ms on average, over 1% of TTFT p50 20.0 ms", why)

    def test_a_run_whose_client_stalls_withholds_its_latency_and_rates_and_is_not_ok(self):
        class BlockingDriver(TimedDriver):
            async def send(self, request, **kw):
                time.sleep(0.01)  # holds the loop under every request
                return await super().send(request, **kw)

        with tempfile.TemporaryDirectory() as td:
            run(session_trace(12, 3), BlockingDriver(), ModeCfg(concurrency=3, warmup=0), results_dir=td)
            _, doc = read_run(td)
        s, status = doc["summary"], doc["run_status"]
        # The client blocked under every request, so it set the pace: neither latency nor rates are the server's.
        self.assertEqual((s["validity"]["latency_valid"], s["validity"]["throughput_valid"]), (False, False))
        self.assertTrue(any("client" in why for why in s["validity"]["reasons"]))
        self.assertIsNone(s["per_turn"][0]["median_ttft_ms"])
        self.assertEqual(status["status"], "partial")
        self.assertTrue(status["reason"].startswith("latency withheld in the steady window: "))
        steady = s["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertEqual([steady[k] for k in ("ttft_ms", *serve.STEADY_RATES)], [None] * (1 + len(serve.STEADY_RATES)))
        # The whole pass's latency and rates were set by the client too.
        self.assertEqual([s[k] for k in ("p99_ttft_ms", "request_throughput", "output_token_throughput")], [None] * 3)
        self.assertEqual((s["serve"]["ttft_ms"], s["serve"]["req_s"], s["serve"]["tok_s"]), (None, None, None))
        self.assertIn("latency not valid", compare.not_comparable(doc))

    def test_window_judged_by_its_own_stalls(self):
        class Stalled(TimedDriver):
            """The first three sessions' requests are slow to a first token, and the client stalled through each."""

            async def send(self, request, **kw):
                result = await super().send(request, **kw)
                if request.session_id < 3:
                    result.ttft, result.e2el = 0.010, 0.011
                    self.sends.add(result.sent_perf_s)
                return result

        driver = Stalled()
        driver.sends = set()

        def stall_s(health, a, b):
            return b - a if a in driver.sends else 0.0

        with (
            mock.patch.object(serve.ClientHealth, "stall_s", stall_s),
            mock.patch.object(serve, "loop_lag_ms", return_value=None),  # the lag rules have their own tests
        ):
            summary, _ = run(session_trace(12, 3), driver, ModeCfg(concurrency=3, warmup=0))
        # The three agents' first sessions all end before the window opens: the whole pass's latency is withheld, the
        # window's stands and so does the run. Validity, which compare reads, is the window's.
        self.assertIn("client stalls could have moved ttft", summary.sections["withheld"]["latency_percentiles"])
        self.assertIsNotNone(summary.sections["steady"]["ttft_ms"])
        self.assertEqual((summary.status, summary.reason), ("ok", None))
        validity = summary.sections["validity"]
        self.assertEqual((validity["latency_valid"], validity["throughput_valid"]), (True, True))
        self.assertTrue(any(n.startswith("whole run: client stalls could have moved") for n in validity["notes"]))

    def test_window_loop_lag_withholds_ttft(self):
        class Slow(TimedDriver):
            """40 ms to a first token, so the mean-lag bound, 1% of TTFT p50, is 0.4 ms."""

            async def send(self, request, **kw):
                await asyncio.sleep(0.045)
                result = await super().send(request, **kw)
                result.sent_perf_s -= 0.045
                result.ttft, result.e2el = 0.040, 0.049
                return result

        def judged(spike_ms, every_ms=0.0):
            real = serve.measure

            async def measure(*args, **kwargs):
                m = await real(*args, **kwargs)
                # The client's own record: every 10 ms sample late by every_ms, one mid-run by spike_ms, no stall.
                m.loop_lag = [(i * 0.01, every_ms / 1000) for i in range(int(m.duration / 0.01))]
                if spike_ms:
                    m.loop_lag[len(m.loop_lag) // 2] = (m.duration / 2, spike_ms / 1000)
                m.client["loop_lag_ms"] = {"50": 0.0, "99": 0.0, "max": 0.0, "mean": 0.0}
                for r in m.results:
                    r.client_stall_s = r.client_stall_ttft_s = 0.0
                m.stall_s = lambda a, b: 0.0
                return m

            with mock.patch.object(serve, "measure", measure):
                return run(session_trace(12, 3), Slow(), ModeCfg(concurrency=3, warmup=0))[0]

        # 5.1 ms at p99 and 0.2 ms on average: the 5 ms bar was set for the window's TTFT, so only that goes.
        late = judged(5.1)
        steady = late.sections["steady"]
        why = "client event loop late by 5.1 ms at p99 in the window, over 5 ms"
        self.assertEqual(steady["withheld"], {"ttft_ms": why})
        self.assertEqual(
            [k for k in ("ttft_ms", "tpot_ms", "output_token_throughput") if steady[k] is None], ["ttft_ms"]
        )
        self.assertEqual((late.status, late.reason, late.sections["validity"]["latency_valid"]), ("ok", None, True))
        # 1 ms late on average, over 1% of the 40 ms TTFT p50: the bias bound that judges a whole pass judges the window.
        biased = judged(0.0, every_ms=1.0)
        why = "client event loop late by 1.00 ms on average in the window, over 1% of TTFT p50 40.0 ms"
        self.assertEqual(biased.sections["steady"]["withheld"], {"ttft_ms": why})
        self.assertEqual((biased.status, biased.reason), ("partial", f"latency withheld in the steady window: {why}"))

    def test_no_window_is_never_ok(self):
        # 6 sessions for 3 agents: no window, so nothing to publish.
        with tempfile.TemporaryDirectory() as td, mock.patch.object(serve.ClientHealth, "stall_s", return_value=0.0):
            summary, _ = run(session_trace(6, 3), TimedDriver(), ModeCfg(concurrency=3, warmup=0), results_dir=td)
            _, doc = read_run(td)
        why = "no steady window: 6 sessions for 3 agents; a steady window needs more than 6"
        self.assertEqual(doc["run_status"], {"status": "partial", "reason": why})
        validity = summary.sections["validity"]
        self.assertEqual((validity["latency_valid"], validity["throughput_valid"]), (False, False))
        self.assertEqual(validity["reasons"], [why])
        self.assertIn("latency not valid", compare.not_comparable(doc))

    def test_a_run_with_a_failed_request_has_no_steady_window(self):
        # 12 sessions through 3 agents give a valid window; one failed turn ends its session early and voids it.
        driver = TimedDriver(fail=lambda r: (r.session_id, r.turn) == (6, 1))
        summary, _ = run(session_trace(12, 3), driver, ModeCfg(concurrency=3, warmup=0, min_success_rate=0.5))
        steady = summary.sections["steady"]
        self.assertEqual((steady["valid"], steady["agents"]), (False, 3))
        self.assertEqual(steady["reason"], "2 requests failed or went unsent; the rest leave out the slowest")
        self.assertNotIn("output_token_throughput", steady)

    def test_a_failed_turn_ends_its_session_and_its_unsent_turns_count_as_failed(self):
        # Two sessions of three turns; session 1's second turn fails, so its third is never sent.
        with tempfile.TemporaryDirectory() as td:
            fail = FakeDriver(fail=lambda r: (r.session_id, r.turn) == (1, 1))
            run(session_trace(), fail, ModeCfg(warmup=0, min_success_rate=0.5), results_dir=td)
            rows, run_json = read_run(td)
        self.assertEqual(run_json["run_status"], {"status": "partial", "reason": "2 failed (http_error=1, not_sent=1)"})
        s = run_json["summary"]
        self.assertEqual((s["failed_requests"], s["error_kinds"], len(rows)), (2, {"http_error": 1, "not_sent": 1}, 5))
        w = s["workload"]
        self.assertEqual((w["match"], w["n"], w["of"], w["turns_not_sent"]), (True, 5, 6, [{"session": 1, "turn": 2}]))
        # What runs compare on is the whole plan, failure or not: the same as a fresh trace's.
        self.assertEqual(w["plan_hash"], freeze(session_trace()).plan_hash)
        # A failed turn withholds every latency figure, the per-turn table's too.
        self.assertIsNone(s["per_turn"][0]["median_ttft_ms"])
        self.assertIn("2 requests failed or went unsent", s["withheld"]["latency_percentiles"])
        # 4 of 5 sent turns succeed (80%), but 4 of the 6 planned (67%): under a 75% floor the run aborts.
        fail = FakeDriver(fail=lambda r: (r.session_id, r.turn) == (1, 1))
        code, out = run(session_trace(), fail, ModeCfg(warmup=0, min_success_rate=0.75))
        self.assertEqual(code, 1)
        self.assertIn("ABORT: Success rate 66.7% below minimum 75% (4/6); failures: http_error=1, not_sent=1", out)

    def test_recycled_plan_hash_and_salts(self):
        # A server that cannot reset its cache must not hand run 2 the prefixes run 1 left.
        def recycled(duration_s, seed=0):
            driver = TimedDriver()
            mode = ModeCfg(concurrency=4, warmup=0, duration_s=duration_s)
            summary, _ = run(recorded_trace(5, 2), driver, mode, WorkloadCfg(seed=seed))
            salts = {m[0]["content"][:18] for m, _, _ in driver.sent if len(m) == 1}
            return summary.sections["workload"], summary.sections["plays"], salts

        first, again, longer, reseeded = recycled(0.15), recycled(0.15), recycled(0.3), recycled(0.15, seed=1)
        self.assertEqual(len(first[2]), first[1]["plays"])  # a salt per play
        self.assertEqual(first[2] & again[2], set())
        self.assertNotEqual(first[1]["plays"], longer[1]["plays"])  # the deadline let a different number start
        self.assertEqual(len({w["plan_hash"] for w, _, _ in (first, again, longer)}), 1)
        self.assertNotEqual(first[0]["plan_hash"], reseeded[0]["plan_hash"])
        self.assertTrue(first[0]["match"] and longer[0]["match"])

    def test_salt_run_and_cache_salt(self):
        class Salts(TimedDriver):
            async def send(self, request, **kw):
                self.seen.append((request.session_id, request.turn, request.cache_salt, json.dumps(request.messages)))
                return await super().send(request, **kw)

        def replay(**salting):
            driver = Salts()
            driver.seen = []
            mode = ModeCfg(concurrency=4, warmup=0, duration_s=0.15)
            with tempfile.TemporaryDirectory() as td:
                summary, _ = run(recorded_trace(5, 2), driver, mode, WorkloadCfg(**salting), td)
                rows, _ = read_run(td)
            return summary, {(r["session_id"], r["turn_index"]): r["planned_digest"] for r in rows}, driver.seen

        # An engine comparison needs both engines to get the same prompts: a fixed salt_run repeats each play's salt.
        (fixed, a, _), (_, b, _), (drawn, c, _) = replay(salt_run="xval"), replay(salt_run="xval"), replay()
        self.assertEqual(fixed.sections["plays"]["salt_run"], "xval")
        joined = set(a) & set(b)
        self.assertTrue(joined and all(a[k] is not None and a[k] == b[k] for k in joined))
        self.assertFalse(any(a[k] == c[k] for k in set(a) & set(c)))
        # cache_salt sends the recorded text as it is, each play's own salt in the request's cache_salt field.
        summary, _, seen = replay(salt="cache_salt")
        plays = summary.sections["plays"]
        self.assertIn("cache_salt field", plays["play_rule"])
        self.assertEqual(len({(sid, salt) for sid, _, salt, _ in seen}), plays["plays"])  # one salt a play
        self.assertEqual(len({salt for _, _, salt, _ in seen}), plays["plays"])  # no two plays share one
        recorded = {(r.session_id, r.turn): json.dumps(r.messages) for r in recorded_trace(5, 2).requests()}
        self.assertTrue(all(text == recorded[int(sid.split("#")[0]), turn] for sid, turn, _, text in seen))
        self.assertTrue(summary.sections["workload"]["match"])
        self.assertNotEqual(summary.sections["workload"]["plan_hash"], drawn.sections["workload"]["plan_hash"])

    def test_a_recycled_replay_ends_when_no_request_succeeds_any_more(self):
        # A dead server fails each request at once and the agent draws the next play at once.
        driver = FakeDriver(fail=lambda r: len(driver.sent) > 3)
        started = time.perf_counter()
        code, out = run(recorded_trace(5, 2), driver, ModeCfg(concurrency=4, warmup=0, duration_s=5.0))
        self.assertEqual(code, 1)
        self.assertIn("ABORT: 8 requests failed in a row across 4 agents; no request succeeds any more", out)
        self.assertLess(time.perf_counter() - started, 2.0)  # not the 5 s deadline

    def test_unfinished_first_plays_abort(self):
        class SlowDriver(FakeDriver):
            async def send(self, request, **kw):
                await asyncio.sleep(0.4)
                return await super().send(request, **kw)

        mode = ModeCfg(concurrency=2, warmup=0, duration_s=0.2)
        with tempfile.TemporaryDirectory() as td:
            code, _ = run(recorded_trace(5, 2), SlowDriver(), mode, results_dir=td)
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]
        self.assertEqual((code, status["status"]), (1, "aborted"))
        self.assertIn("ABORT: 2 of 2 agents had not finished a first play at the 0.2 s deadline", status["reason"])

    def test_the_first_client_error_aborts_the_run(self):
        # No server causes a client_error, so the first one stops the run instead of finishing it partial.
        class Buggy(TimedDriver):
            async def send(self, request, **kw):
                if len(self.sent) == 1:
                    self.sent.append(request)
                    return RequestResult(
                        success=False, e2el=0.0, error="KeyError: 'choices'", error_kind="client_error"
                    )
                return await super().send(request, **kw)

        driver = Buggy()
        with tempfile.TemporaryDirectory() as td:
            code, _ = run(single_trace(6), driver, ModeCfg(concurrency=1, warmup=0), results_dir=td)
            rows, doc = read_run(td)
        why = "ABORT: the client failed a request: KeyError: 'choices'"
        self.assertEqual(doc["run_status"], {"status": "aborted", "reason": why})
        self.assertEqual((code, len(driver.sent), len(rows)), (1, 2, 2))  # nothing sent after it; its row is kept

    def test_weights_revision_is_the_cached_snapshot_or_the_local_files_hash_and_a_none_says_why(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIn("has neither config.json nor model.safetensors.index.json", serve.weights_revision(td)[1])
            (Path(td) / "config.json").write_text("{}")
            (Path(td) / "model.safetensors.index.json").write_text('{"weight_map": {}}')
            want = hashlib.sha256(b'config.json\0{}model.safetensors.index.json\0{"weight_map": {}}').hexdigest()
            self.assertEqual(serve.weights_revision(td), (f"sha256:{want[:16]}", None))
        with mock.patch.object(serve, "snapshot_download", side_effect=serve.LocalEntryNotFoundError("no")):
            why = "a/b@v2 is not in the Hugging Face cache /hf/hub"
            self.assertEqual(serve.weights_revision("a/b", "v2", "/hf"), (None, why))

    def test_local_revision_follows_weight_files(self):
        def revision(sizes, fill=b"\0"):
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "config.json").write_text("{}")
                for name, size in sizes.items():
                    (Path(td) / name).write_bytes(fill * size)
                return serve.weights_revision(td)[0]

        base = revision({"model.safetensors": 16})
        self.assertEqual(revision({"model.safetensors": 16}, fill=b"\1"), base)  # names and sizes, not the bytes
        for name, sizes in (
            ("a smaller file", {"model.safetensors": 8}),
            ("another file", {"model.bin": 16}),
            ("an extra shard", {"model.safetensors": 16, "model-2.safetensors": 16}),
            ("no weight file", {}),
        ):
            with self.subTest(name):
                self.assertNotEqual(revision(sizes), base)

    def test_kv_capacity_is_the_pools_tokens_and_an_fp8_cache_holds_twice_a_16_bit_ones(self):
        # A matched grid's server holds kv_cache_tokens whatever gpu_util would give: a cell past it preempts.
        h200 = 143771 * 2**20
        engine = EngineCfg(tp=1, gpu_util=0.9, weights_gib=15)
        self.assertEqual(serve.capacity(dataclasses.replace(engine, kv_cache_tokens=100_000), h200, 131072)[1], 100_000)
        # Llama 3.1 8B holds 128 KiB a token at its 16-bit dtype and 64 KiB in fp8.
        self.assertEqual([serve.capacity(engine, h200, kv)[1] for kv in (131072, 65536)], [871311, 1742622])
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text(json.dumps(DENSE_CONFIG))
            self.assertEqual(serve.resolve_kv_bytes_per_token(EngineCfg(model=model)), 131072)
            self.assertEqual(serve.resolve_kv_bytes_per_token(EngineCfg(model=model, kv_cache_dtype="fp8")), 65536)

    def test_auto_kv_on_fp8_checkpoint(self):
        # Under auto, vLLM takes a modelopt checkpoint's FP8 KV, so it is not a 16-bit cache at twice the bytes.
        quant = {"quant_method": "modelopt", "quantization": {"kv_cache_quant_algo": "FP8"}}
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text(json.dumps({**DENSE_CONFIG, "quantization_config": quant}))
            auto = EngineCfg(model=model, kv_cache_dtype="auto")
            self.assertEqual((serve.allocated_kv_dtype(auto), serve.resolve_kv_bytes_per_token(auto)), ("fp8", 65536))

    def test_quiet_server_fails_the_run(self):
        release = threading.Event()

        class Quiet(http.server.BaseHTTPRequestHandler):  # one text line, then an open stream with nothing more
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices": [{"text": "t"}]}\n\n')
                self.wfile.flush()
                release.wait(30)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        url = f"http://127.0.0.1:{server.server_port}/v1/completions"
        driver = HttpDriver("completions", url=url, model="m", timeout=5)
        with tempfile.TemporaryDirectory() as td:
            started = time.perf_counter()
            code, _ = run(single_trace(4), driver, ModeCfg(concurrency=2, warmup=0, stall_abort_s=0.3), results_dir=td)
            took = time.perf_counter() - started
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]
        self.assertEqual((code, status["status"]), (1, "failed"))
        self.assertLess(took, 3)  # the stall limit, not the 5 s request timeout
        self.assertIn("ABORT: the server stalled: 2 requests in flight and nothing from it for", status["reason"])

    def test_stall_s_is_the_union_of_the_stalls_over_a_span(self):
        health = serve.ClientHealth()
        health.stalls = [(1.0, 1.1), (1.05, 1.2), (3.0, 3.01)]  # a loop stall with a gc pause inside it, then one
        self.assertAlmostEqual(health.stall_s(1.08, 1.5), 0.12)  # 1.08 to 1.2, counted once
        self.assertAlmostEqual(health.stall_s(2.0, 3.005), 0.005)
        self.assertEqual(health.stall_s(0.0, 0.5), 0.0)
        # A stall the sampler has not woken from yet: its first unread tick was due 90 ms ago.
        now = time.perf_counter()
        health._due = now - 0.09
        self.assertGreater(health.stall_s(now - 0.2, now + 1), 0.08)

    def test_a_run_freezes_its_survivors_every_interval_and_thaws_them_after(self):
        class Watch(TimedDriver):
            async def send(self, request, **kw):
                self.frozen_at_send.append(gc.get_freeze_count())
                return await super().send(request, **kw)

        driver = Watch()
        driver.frozen_at_send = []
        with mock.patch.object(serve, "GC_FREEZE_INTERVAL_S", 0.01):
            summary, _ = run(session_trace(12, 3), driver, ModeCfg(concurrency=3, warmup=0))
        client = summary.sections["client"]
        # The corpus was frozen at the first send; the results kept since were frozen on the way.
        self.assertGreater(max(driver.frozen_at_send), driver.frozen_at_send[0])
        self.assertGreater(client["gc_freezes"], 0)
        self.assertGreater(client["gc_frozen_objects_final"], 0)
        self.assertEqual(gc.get_freeze_count(), 0)  # thawed once the run was done
        self.assertTrue(gc.isenabled())

    def test_corpus_frozen_and_thawed(self):
        class Watch(FakeDriver):
            async def send(self, request, **kw):
                self.frozen_at_send.append(gc.get_freeze_count())
                if self.client_error:
                    return RequestResult(success=False, e2el=0.0, error="KeyError: 'x'", error_kind="client_error")
                return await super().send(request, **kw)

        self.addCleanup(gc.unfreeze)
        callbacks = list(gc.callbacks)
        for client_error in (False, True):
            with (
                self.subTest(client_error=client_error),
                tempfile.TemporaryDirectory() as td,
                patch.object(serve, "GC_FREEZE_INTERVAL_S", 1e9),  # only the freeze before the first send
            ):
                driver = Watch()
                driver.frozen_at_send, driver.client_error = [], client_error
                summary, _ = run(single_trace(3), driver, ModeCfg(concurrency=1, warmup=0), results_dir=td)
                _, doc = read_run(td)
                self.assertGreater(driver.frozen_at_send[0], 0)
                self.assertEqual((gc.get_freeze_count(), gc.callbacks), (0, callbacks))
                if client_error:
                    self.assertEqual((summary, doc["run_status"]["status"]), (1, "aborted"))
                else:
                    client = summary.sections["client"]
                    # Frozen objects only leave the count as they are freed: none was frozen after the first send.
                    self.assertGreaterEqual(client["gc_frozen_objects"], max(driver.frozen_at_send))
                    self.assertGreater(min(client["rss_mib"]["before"], client["rss_mib"]["after"]), 0)


class Sections(unittest.TestCase):
    def test_http_spec_comes_from_server_counter_deltas(self):
        scrapes = iter([(100, 300, 150), (160, 480, 240)])

        def metrics():
            drafts, draft_tokens, accepted = next(scrapes)
            return (
                f'vllm:spec_decode_num_drafts_total{{engine="0"}} {drafts}\n'
                f'vllm:spec_decode_num_draft_tokens_total{{engine="0"}} {draft_tokens}\n'
                f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {accepted}\n'
            )

        with helpers.serve(metrics) as (endpoint, _):
            driver = HttpDriver("completions", url=endpoint + "/v1/completions", model="m")
            summary, _ = run(single_trace(3), driver, ModeCfg(warmup=0, concurrency=3))
        spec = summary.sections["spec_decode"]
        want = {"drafts": 60, "draft_tokens": 180, "accepted_tokens": 90, "accept_rate": 0.5, "accept_len": 2.5}
        self.assertEqual((spec["spec"], spec["source"]), ("measured", "server_metrics"))
        self.assertEqual({k: spec[k] for k in want}, want)
        # A driver that returns no tokens to score, against no counters: spec off.
        summary, _ = run(single_trace(3), FakeDriver(), ModeCfg(warmup=0, concurrency=3))
        self.assertEqual(summary.sections["spec_decode"], {"spec": "off"})

    def test_sglang_spec_withheld(self):
        scrapes = iter([0, 40])

        def metrics():
            return f'sglang:spec_verify_calls_total{{model_name="m"}} {next(scrapes)}\n'

        with helpers.serve(metrics) as (endpoint, _):
            ran = HttpDriver("completions", "sglang", url=endpoint + "/v1/completions", model="m")
            summary, _ = run(single_trace(3), ran, ModeCfg(warmup=0, concurrency=3))
        self.assertEqual(summary.sections["spec_decode"], {"spec": "withheld", "why": SPEC_NOT_TOTALLED})

    def test_sla_and_burst_follow_the_mode_and_a_failed_request_fails_the_sla(self):
        mode = ModeCfg(warmup=0, concurrency=4, sla_ttft_ms=0.5, sla_tpot_ms=100)
        summary, out = run(single_trace(4), FakeDriver(), mode)
        self.assertEqual(summary.sections["sla"]["bound"], ["ttft_p99"])
        self.assertIn("BURST_SUMMARY peak_ttft_p99=1.0 recovery_s=na target_ms=0.5", out)
        doc = summary.to_dict()
        self.assertEqual([doc[k]["percentile_method"] for k in ("serve", "sla", "burst")], ["linear"] * 3)
        summary, _ = run(single_trace(4), FakeDriver(), ModeCfg(warmup=0, concurrency=4))
        self.assertNotIn("sla", summary.sections)
        # The survivors would pass a 1000 s bound; one failed request fails the run and reads no p99.
        mode = ModeCfg(concurrency=2, warmup=0, min_success_rate=0.5, sla_ttft_ms=1e6)
        sla = run(single_trace(8), FakeDriver(fail=lambda r: r.order == 0), mode)[0].sections["sla"]
        self.assertEqual((sla["verdict"], sla["bound"], sla["failed_requests"]), ("FAIL", ["failed_requests"], 1))
        self.assertIsNone(sla["ttft_p99"])


class GoodputSweep(unittest.TestCase):
    """100 ms per unit of speed against a 450 ms bound."""

    def fake_measure(self, speeds, fail_first=False, stamped=False):
        async def measure(trace, driver, mode, emit, workload, request_id, plan=None):
            speeds.append(workload.speed)
            pairs = []
            for i, q in enumerate(trace.requests()):
                r = RequestResult(success=not (fail_first and i == 0), ttft=0.1 * workload.speed, e2el=1.0)
                r.output_tokens, r.input_tokens, r.usage_reported = 3, 1, True
                r.scheduled_at_s = r.semaphore_acquired_at_s = i * 0.1
                emit(q, r)
                if stamped:
                    r.request_index, r.completed_at_s = i, i * 0.1 + 1.0
                pairs.append((q, r))
            executed = {i: sent_digest(q) for i, q in enumerate(trace.requests())}
            return serve.Measurement([r for _, r in pairs], None, pairs, 1.0 / workload.speed, None, executed=executed)

        return measure

    def test_sweep_probes_keep_their_digests(self):
        trace = session_trace(2, 2, recorded=True)
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=1e6)
        plan = freeze(trace)
        speeds = []
        expected = {}

        async def measure(trace, driver, mode, emit, workload, request_id, plan):
            probe = len(speeds)
            speeds.append(workload.speed)
            sessions = list(trace.sessions())
            if probe % 2:
                sessions.reverse()
            pairs, executed = [], {}
            for session in sessions:
                for q in session:
                    key = (q.session_id, q.turn)
                    index = len(pairs)
                    r = RequestResult(success=probe > 0, request_index=index, ttft=0.1, e2el=0.2)
                    r.scheduled_at_s = 0.0
                    executed[key] = expected[probe, index] = sent_digest(q)
                    emit(q, r)
                    pairs.append((q, r))
                    if not r.success:
                        break
            return serve.Measurement([r for _, r in pairs], None, pairs, 1.0, None, executed=executed)

        with tempfile.TemporaryDirectory() as td, patch.object(serve, "measure", measure):
            writer = RunWriter(td, config(mode))
            _, sweep = serve.sweep(trace, FakeDriver(), mode, writer, WorkloadCfg(), None, plan)
            writer.finish({})
            rows = [json.loads(line) for line in (Path(td) / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(speeds[:2], [1.0, 0.5])
        self.assertEqual((sweep["probes"][0]["bound"], sweep["probes"][0]["req_s"]), (["failed_requests"], 0))
        self.assertEqual(sweep["probes"][1]["verdict"], "PASS")
        self.assertEqual({(r["probe"], r["request_index"]): r["planned_digest"] for r in rows}, expected)

    def test_the_search_bisects_to_the_sla_boundary_within_six_probes(self):
        search = serve.goodput_search(start=1.0)
        speeds, speed = [], next(search)
        with contextlib.suppress(StopIteration):
            while True:
                speeds.append(speed)
                speed = search.send(speed < 4.0)  # the SLA holds strictly below 4.0
        self.assertLessEqual(len(speeds), 6)
        self.assertTrue(any(x >= 4.0 for x in speeds), speeds)
        self.assertGreater(max(x for x in speeds if x < 4.0), 3.0, speeds)

    def test_sweep_probe_ttft_activity(self):
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=450.0, goodput_sweep=True, ttft_idle_s=12)
        with mock.patch.object(serve, "measure", self.fake_measure([], stamped=True)):
            summary, _ = run(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        for probe in summary.sections["goodput"]["probes"]:
            activity = probe["ttft_activity"]
            self.assertEqual((activity["idle_s"], activity["warm_only_ttft_ms"]["n"]), (12, 3))
            self.assertEqual([(p["request_index"], p["phase"]) for p in activity["separated"]], [(0, "first_observed")])
            self.assertAlmostEqual(activity["first_observed_ttft_ms"][50], probe["speed"] * 100)

    def test_bisects_to_the_boundary_within_six_probes_and_reports_the_best_probes_requests(self):
        speeds = []
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=450.0, goodput_sweep=True)
        with mock.patch.object(serve, "measure", self.fake_measure(speeds)):
            summary, _ = run(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        g = summary.sections["goodput"]
        self.assertLessEqual(len(speeds), 6)
        self.assertTrue(4.0 <= g["speed"] < 4.5, speeds)
        self.assertEqual(g["fail_bound"], ["ttft_p99"])
        self.assertNotEqual(speeds[-1], g["speed"])  # the bisection ended on another probe
        self.assertAlmostEqual(summary.core.duration_s, 1.0 / g["speed"])  # the fake run lasts 1 / speed

    def test_a_probe_with_a_failed_request_fails_whatever_its_survivors_p99(self):
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=1e6, goodput_sweep=True, min_success_rate=0.5)
        with mock.patch.object(serve, "measure", self.fake_measure([], fail_first=True)):
            code, out = run(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        self.assertEqual(code, 1)
        self.assertIn("GOODPUT_PROBE speed=1 verdict=FAIL bound=failed_requests", out)


if __name__ == "__main__":
    unittest.main()


def ratio_driver(counts, complete=False, clock=None):
    from tests.contracts.test_drivers import _Session, _text

    clock = [0.0] if clock is None else clock

    def post(*args, json, **kwargs):
        count = next(counts)
        if count is None:
            return _Session([], status=413).post(*args, json=json, **kwargs)
        usage = {"prompt_tokens": count}
        if complete:
            usage["completion_tokens"] = json["max_tokens"]
        frames = [(1, _text("a")), (3, _text("b")), (4, {"usage": usage}), (5, None)]
        start = clock[0]
        return helpers.Reply(clock, ((start + ms / 1000, chunk) for ms, chunk in frames))

    driver = HttpDriver("completions")
    driver.session, driver._http = FakeDriver().session, mock.Mock(post=post)
    return driver


@contextlib.contextmanager
def ratio_clock(clock):
    def start(health):
        health._due = clock[0] + serve.LOOP_LAG_INTERVAL_S
        health._task = asyncio.create_task(asyncio.Event().wait())

    with patch.object(time, "perf_counter", lambda: clock[0]), patch.object(serve.ClientHealth, "start", start):
        yield


def test_tokenizer_fit_after_abort(tmp_path):
    for name, trace in (("ok", single_trace(3)), ("abort", single_trace(3)), ("session", recorded_trace(3, 1))):
        allowed = name == "ok"
        for req in trace.requests():
            req.metadata = {"planned_total_context_tokens": 4}
        mode = ModeCfg(warmup=0, reset_prefix_cache=False, allow_missing_usage=allowed)
        status, out = run(trace, ratio_driver(iter([3] * 3)), mode, results_dir=tmp_path / name)
        rows, doc = read_run(tmp_path / name)
        assert len(rows) == 3 and all(row["success"] == allowed for row in rows)
        assert (status == 1) != allowed and out.count("tokenizer fit") == 1
        fit = doc["provenance"]["tokenizer_fit"]
        assert (fit["below_one"], fit["minimum"]) == (3, 0.75)

    with contextlib.ExitStack() as cleanup:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            cleanup.callback(signal.signal, sig, signal.getsignal(sig))
        cli.unwind_on_signals()
        for fault in ("nan", "closing scrape", "warning"):
            writer = RunWriter(tmp_path / fault, config(mode))
            driver = ratio_driver(iter([3] * 3), True)

            def counters():
                if writer.rows and fault == "closing scrape":
                    signal.raise_signal(signal.SIGTERM)
                accepted = float("nan") if writer.rows and fault == "nan" else 1
                return dict(drafts=1, draft_tokens=4, accepted_tokens=accepted)

            def warn(line, **kw):
                if fault == "warning" and str(line).startswith("WARNING: tokenizer fit"):
                    signal.raise_signal(signal.SIGTERM)

            driver.spec_decode_counters = counters
            error = ValueError if fault == "nan" else cli.runner.Signalled
            with patch("builtins.print", side_effect=warn), unittest.TestCase().assertRaises(error) as raised:
                serve.run(single_trace(3), driver, mode, writer)
            writer.fail(raised.exception)
            rows, doc = read_run(tmp_path / fault)
            assert "NaN" in str(raised.exception) if fault == "nan" else raised.exception.code == 143
            fit = doc["provenance"]["tokenizer_fit"]
            assert len(rows) == fit["below_one"] == 3 and fit["minimum"] == fit["maximum"] == 0.75


def test_tokenizer_fit_all_probes(tmp_path):
    mode = ModeCfg(warmup=0, load="open", goodput_sweep=True, sla_ttft_ms=10, sla_tpot_ms=1000)
    trace = single_trace(1)
    trace.requests()[0].arrival_ts = 0
    clock = [100.0]
    with ratio_clock(clock), patch.object(serve, "sla_verdict", side_effect=[["ttft_p99"], [], [], [], [], []]):
        summary, out = run(trace, ratio_driver(iter([3, 4, 4, 4, 4]), True, clock), mode, results_dir=tmp_path)
    rows, doc = read_run(tmp_path)
    fit = doc["provenance"]["tokenizer_fit"]
    assert (len(rows), fit["below_one"], fit["at_least_one"], fit["minimum"], fit["maximum"]) == (5, 1, 4, 0.75, 1)
    assert out.count("tokenizer fit") == 1 and summary.sections["goodput"]["probes"][0]["verdict"] == "FAIL"


def test_tokenizer_fit_id_grid():
    mode = ModeCfg(fit_attempts=1)
    for fail in (False, True):
        writer = RunWriter(None, config(mode))
        driver = ratio_driver(iter([2, 2, 3, None if fail else 4, 3, 4]), True)
        driver._cell = (4, 2)
        try:
            rows = serve.measure_cell(driver, writer, mode, [1, 2], [[5] * 4, [6] * 4], {"ctx": 4, "bs": 2})
        except GridBatchFailed:
            assert fail and writer.rows == 2
        else:
            assert not fail and len(rows) == 4 and all(r.batch_wall_s == r.e2el for r in rows)
        fit = writer.provenance["tokenizer_fit"]
        assert (fit["below_one"], fit["at_least_one"], fit["no_served_count"]) == ((1, 0, 1) if fail else (2, 2, 0))
    writer = RunWriter(None, config(mode))
    driver = InProcessDriver(None)
    with patch.object(driver, "run", return_value=[RequestResult(True, batch_wall_s=0.1)]):
        serve.measure_cell(driver, writer, mode, [1, 2], [[5] * 4], {"ctx": 4, "bs": 1})
    assert "tokenizer_fit" not in writer.provenance


def test_tokenizer_fit_distribution():
    for served, short in (([949, 1000, 1000], 1), ([949, 949, 1000], 2), ([], 0)):
        writer = RunWriter(None, config(ModeCfg()))
        serve.record_tokenizer_fit(writer, ((n, 1000) for n in served))
        fit = writer.provenance["tokenizer_fit"]
        extrema = (0.949, 1) if served else (None, None)
        assert (fit["below_one"], fit["at_least_one"]) == (short, len(served) - short)
        assert (fit["minimum"], fit["maximum"]) == extrema
        serve.record_tokenizer_fit(writer, [(10**400, 4), (1, 10**400)])
        assert (fit["minimum"], fit["maximum"]) == extrema and fit["omitted_extrema"] == 2
        serve.record_tokenizer_fit(writer, [(None, 1000), (949, 0), (0, 1000)])
        assert (fit["below_one"], fit["at_least_one"]) == (short + 2, len(served) - short + 1)
        assert fit["minimum"] == 0 and fit["no_recorded_count"] == fit["no_served_count"] == 1


def test_tokenizer_fit_window(tmp_path):
    clock = [100.0]
    driver = ratio_driver(iter([4, 3, 3, 2, 2, 3, 3]), True, clock)

    def warning(line, *args, **kwargs):
        if "WARNING: tokenizer fit" in str(line):
            clock[0] += 0.5

    def counters():
        phase = 0 if clock[0] == start else 1 if clock[0] - start < 0.5 else 2
        return dict(drafts=phase, draft_tokens=phase * 4, accepted_tokens=(0, 1, 5)[phase])

    driver.spec_decode_counters = counters
    driver._cell = (4, 1)
    actual_send = driver.send

    async def interrupt_second(request, **kw):
        if request.prompt_token_ids[0] == 2 and (request.order == 1 or grid_writer.rows):
            await completed.wait()
            asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
            await asyncio.Event().wait()
        result = await actual_send(request, **kw)
        if grid_writer.rows:
            completed.set()
        return result

    mode = ModeCfg(warmup=0, reset_prefix_cache=False, concurrency=1)
    grid_writer = RunWriter(tmp_path / "grid", config(mode))
    writer = RunWriter(tmp_path, config(mode))
    cell = {"ctx": 4, "bs": 1, "step_point": 3}
    with ratio_clock(clock), patch("builtins.print", side_effect=warning):
        for _ in range(2):
            start = clock[0]
            summary, _ = run(single_trace(1), driver, mode)
            assert summary.sections["spec_decode"]["accept_rate"] == 0.25

        trace = single_trace(1)

        class SlowRows(list):
            def __len__(self):
                clock[0] += 0.025
                return super().__len__()

        trace._requests = SlowRows(trace.requests())
        slow, _ = run(trace, ratio_driver(iter([4]), True, clock), mode)
        valid, client = slow.sections["validity"], slow.sections["client"]
        assert not valid["latency_valid"] and not valid["throughput_valid"]
        assert client["loop_lag_samples"] == 1 and round(client["loop_lag_ms"]["99"]) == 20
        requests = single_trace(1).requests()
        (row,) = driver.grid_batch(requests, cell, lambda counts: serve.record_tokenizer_fit(writer, counts))
        assert round(row.batch_wall_s * 1000, 3) == 5 and writer.provenance["tokenizer_fit"]["below_one"] == 1
        completed = asyncio.Event()
        driver.send = interrupt_second
        driver._cell = (4, 2)
        with unittest.TestCase().assertRaises(KeyboardInterrupt) as raised:
            serve.measure_cell(driver, grid_writer, mode, [1, 2], [[1] * 4, [2] * 4], {"ctx": 4, "bs": 2})
        grid_writer.fail(raised.exception)
        warm, grid = read_run(tmp_path / "grid")
        assert grid["run_status"]["status"] == "aborted" and [r["cell"]["phase"] for r in warm] == ["warm", "warm"]
        assert grid["provenance"].get("tokenizer_fit") == dict(
            below_one=1, at_least_one=0, no_served_count=0, no_recorded_count=0, minimum=0.75, maximum=0.75
        )
        writer.provenance.pop("tokenizer_fit")
        completed = asyncio.Event()
        try:
            serve.run(single_trace(2), driver, mode, writer)
        except KeyboardInterrupt as exc:
            writer.fail(exc)
    rows, doc = read_run(tmp_path)
    assert doc["run_status"]["status"] == "aborted" and len(rows) == 1
    assert tuple(round(rows[0][key], 3) for key in ("ttft_ms", "e2el_ms", "completed_at_ms")) == (1, 3, 5)
    assert doc["provenance"]["tokenizer_fit"]["below_one"] == 1
