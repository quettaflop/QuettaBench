"""serve.run over a Trace and a Driver with no server."""

import asyncio
import collections
import contextlib
import copy
import dataclasses
import gc
import hashlib
import http.client
import http.server
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from quettabench import compare, runner
from quettabench.config import loader
from quettabench.config.schema import Config, ConfigError, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.engines import launcher
from quettabench.engines.drivers import HttpDriver
from quettabench.metrics.results import RunStopped, RunWriter, jsonl_row, summary_tag_lines
from quettabench.metrics.summary import SPEC_NOT_TOTALLED, RequestResult, steady_window
from quettabench.modes import serve
from quettabench.workloads.base import Request
from quettabench.workloads.live import RealTrace
from quettabench.workloads.plan import freeze, sent_digest
from quettabench.workloads.sessions import SessionTrace, TurnPacing, play
from tests.contracts import helpers
from tests.golden._harness import DENSE_CONFIG, RUNS, grid_argv, run_grid_cli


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


def config(mode):
    return Config(engine=EngineCfg(), workload=WorkloadCfg(), mode=mode, hardware=HardwareCfg())


def single_trace(n=6):
    return RealTrace([Request([i + 1] * 4, 4, order=i, output_length=3) for i in range(n)], "t.jsonl", "jsonl")


def session_trace(sessions=2, turns=3):
    reqs, replies = [], {}
    for s in range(sessions):
        placeholders = [{"role": "assistant", "content": ""} for _ in range(turns)]
        replies[s] = placeholders
        history = []
        for t in range(turns):
            history = history + [{"role": "user", "content": f"s{s}t{t}"}]
            reqs.append(Request([], 0, order=len(reqs), output_length=2, session_id=s, turn=t, messages=list(history)))
            history = history + [placeholders[t]]
    trace = SessionTrace(reqs, "s.jsonl", "jsonl")
    trace.replies, trace.pacing, trace.live_replies = replies, TurnPacing("per-session"), True
    return trace


def recorded_trace(sessions=5, turns=2):
    """Sessions whose assistant turns are recorded, as a trajectory file's are: nothing is filled in live."""
    reqs = []
    for s in range(sessions):
        history = []
        for t in range(turns):
            history = history + [{"role": "user", "content": f"s{s}t{t}"}]
            reqs.append(Request([], 0, order=len(reqs), output_length=2, session_id=s, turn=t, messages=list(history)))
            history = history + [{"role": "assistant", "content": f"recorded {s} {t}"}]
    trace = SessionTrace(reqs, "r.jsonl", "jsonl")
    trace.pacing = TurnPacing("per-session")
    return trace


def run(trace, driver, mode, workload=serve.DEFAULT_WORKLOAD, results_dir=None):
    writer = RunWriter(results_dir, config(mode))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            summary = serve.run(trace, driver, mode, writer, workload)
        except RunStopped as e:
            return e.code, out.getvalue()
    return summary, out.getvalue()


class OperatorText(unittest.TestCase):
    """serve's warnings name the settings that change what they warn about."""

    def test_multi_turn_warmup_names_the_reset_and_runs_at_the_warmup_width(self):
        _, out = run(session_trace(), FakeDriver(), ModeCfg(concurrency=2, warmup=2, warmup_concurrency=1))
        self.assertIn("--set mode.reset_prefix_cache=true empties the cache after warmup", out)
        self.assertIn("--set mode.warmup=0 sends no warmup", out)
        self.assertIn("Warming up with 2 profile requests at concurrency 1...", out)

    def test_interleaved_pacing_names_its_settings(self):
        trace = session_trace()
        trace.pacing = TurnPacing("interleaved", use_recorded_arrivals=True)
        _, out = run(trace, FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertIn("WARNING: workload.pacing=interleaved is a turn-aligned herd", out)
        self.assertIn("workload.use_recorded_arrivals=true is ignored with workload.pacing=interleaved", out)


class SingleTurn(unittest.TestCase):
    def test_ttft_activity_uses_all_request_intervals_and_keeps_raw_ttft(self):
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
        # Synthetic wire intervals and client health must share a clock. No physical loop or GC samples.
        with (
            patch.object(serve.time, "perf_counter", side_effect=lambda: clock[0]),
            patch.object(serve, "ClientHealth") as sampler,
            tempfile.TemporaryDirectory() as td,
        ):
            sampler.return_value.stop = mock.AsyncMock()
            sampler.return_value.stall_s.return_value = 0.0
            sampler.return_value.section.return_value = {
                "loop_lag_ms": serve.loop_lag_ms([(0, 0)]),
                "gc_passes": 0,
                "gc_gen2_passes": 0,
                "gc_pause_ms": {"max": 0},
            }
            summary, out = run(single_trace(len(spans)), Driver(), ModeCfg(concurrency=2, warmup=0), results_dir=td)
            rows = [json.loads(line) for line in (Path(td) / "requests.jsonl").read_text().splitlines()]
            doc = json.loads((Path(td) / "run.json").read_text())["summary"]
        self.assertEqual(len(rows), 8)
        self.assertEqual(
            [r["ttft_ms"] for r in sorted(rows, key=lambda r: r["request_index"])], [10, 900, 10, 10, 900, 10, 900, 900]
        )
        section = doc["ttft_activity"]
        self.assertEqual(section["idle_s"], 30)
        self.assertEqual(section["first_observed_ttft_ms"], {"n": 1, "50": 900, "90": 900, "99": 900})
        self.assertEqual(section["after_idle_ttft_ms"], {"n": 3, "50": 900, "90": 900, "99": 900})
        self.assertEqual(section["warm_only_ttft_ms"], {"n": 4, "50": 10, "90": 10, "99": 10})
        self.assertEqual(
            [(p["request_index"], p["phase"], p["idle_s"], p["ttft_ms"]) for p in section["separated"]],
            [
                (1, "first_observed", None, 900),
                (4, "after_idle", 30, 900),
                (6, "after_idle", 30, 900),
                (7, "after_idle", 30, 900),
            ],
        )
        self.assertEqual(doc["serve"]["ttft_ms"]["p99"], 900)
        self.assertEqual(doc["serve"]["steady_ttft_ms"]["p99"], 900)
        self.assertEqual(summary.core.steady_p99_ttft_ms, 900)

    def test_failed_and_discarded_intervals_still_prevent_a_false_idle(self):
        rows = [
            RequestResult(success=True, request_index=0, sent_at_s=0, completed_at_s=1, ttft=0.3),
            RequestResult(success=False, request_index=1, sent_at_s=1, completed_at_s=40),
            RequestResult(
                success=True, request_index=2, sent_at_s=40, completed_at_s=75, excluded_from_summary=True, ttft=0.9
            ),
            RequestResult(success=True, request_index=3, sent_at_s=75, completed_at_s=76, ttft=0.01),
        ]
        section = serve.ttft_activity(rows, 30)
        self.assertEqual([p["request_index"] for p in section["separated"]], [0])
        self.assertEqual(section["warm_only_ttft_ms"], {"n": 1, 50: 10, 90: 10, 99: 10})
        self.assertIsNone(section["after_idle_ttft_ms"])
        rows[1].completed_at_s = None
        unknown = serve.ttft_activity(rows, 30)
        self.assertEqual(unknown["unknown_requests"], 4)
        self.assertIsNone(unknown["warm_only_ttft_ms"])
        for end in (0, float("inf"), float("nan")):
            rows[1].completed_at_s = end
            self.assertEqual(serve.ttft_activity(rows, 30)["unknown_requests"], 4)

    def test_closed_loop_rows_and_run_json(self):
        with tempfile.TemporaryDirectory() as td:
            summary, out = run(
                single_trace(),
                FakeDriver(),
                ModeCfg(concurrency=2, warmup=2, reset_prefix_cache=True, discard_first=1),
                results_dir=td,
            )
            rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
            run_json = json.loads((Path(td) / "run.json").read_text())
        self.assertEqual(len(rows), 6)
        # The driver's send instant, on the run clock: after the slot was granted, before the reply was done.
        self.assertTrue(all(r["semaphore_acquired_at_ms"] <= r["sent_at_ms"] <= r["completed_at_ms"] for r in rows))
        self.assertEqual({r["ttft_basis"] for r in rows}, {"slot"})
        self.assertEqual(sorted(r["request_index"] for r in rows), list(range(6)))
        self.assertEqual(summary.core.excluded_requests, 1)
        self.assertEqual(run_json["run_status"], {"status": "ok", "reason": None})
        self.assertTrue(run_json["summary"]["workload"]["match"])
        self.assertIn("Warmup done: 2/2 succeeded.", out)
        self.assertIn("Prefix cache: reset", out)
        activity = run_json["summary"]["ttft_activity"]
        self.assertIsNone(activity["first_observed_ttft_ms"])  # discard_first held it out
        self.assertEqual(activity["separated"][0]["request_index"], 0)

    def test_open_loop_measures_from_arrival_and_stamps_the_schedule(self):
        trace = single_trace(4)
        before = trace.workload_hash()
        summary, _ = run(
            trace, FakeDriver(), ModeCfg(load="open", warmup=0), WorkloadCfg(arrival="poisson:500", seed=3)
        )
        self.assertEqual({r.ttft_basis for r in summary.rows}, {"arrival"})
        self.assertTrue(all(r.arrival_ts is not None for r in trace.requests()))
        self.assertNotEqual(trace.workload_hash(), before)
        self.assertEqual(summary.core.target_rate, 500.0)

    def test_a_failed_request_marks_the_run_partial(self):
        with tempfile.TemporaryDirectory() as td:
            summary, out = run(
                single_trace(8),
                FakeDriver(fail=lambda r: r.order == 0),
                ModeCfg(concurrency=2, warmup=0, min_success_rate=0.5),
                results_dir=td,
            )
            run_json = json.loads((Path(td) / "run.json").read_text())
        self.assertEqual((summary.status, summary.reason), ("partial", "1 failed (http_error=1)"))
        self.assertTrue(
            all(value is None for key, value in run_json["summary"]["ttft_activity"].items() if key.endswith("_ms"))
        )
        self.assertEqual(run_json["run_status"], {"status": "partial", "reason": "1 failed (http_error=1)"})
        workload = run_json["summary"]["workload"]
        self.assertEqual((workload["match"], workload["n"], workload["of"]), (True, 8, 8))
        self.assertNotIn("WORKLOAD_MISMATCH", out)

    def test_a_reply_with_no_chunk_is_a_failed_request_not_one_timed_by_its_e2el(self):
        class Empty(FakeDriver):
            async def send(self, request, **kw):
                result = await super().send(request, **kw)
                if request.order == 3:
                    result.ttft, result.itl = None, []
                return result

        with tempfile.TemporaryDirectory() as td:
            summary, _ = run(single_trace(6), Empty(), ModeCfg(concurrency=2, warmup=0), results_dir=td)
            rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
        bad = [r for r in rows if not r["success"]]
        self.assertEqual(
            [(r["request_index"], r["error_kind"], r["error"]) for r in bad],
            [(3, "empty_reply", "the reply carried no token chunk")],
        )
        self.assertEqual(summary.sections["serve"]["n"], 5)
        self.assertEqual((summary.status, summary.core.failed_requests), ("partial", 1))

    def test_a_run_with_a_failed_request_withholds_its_latency_percentiles(self):
        with tempfile.TemporaryDirectory() as td:
            summary, out = run(
                single_trace(8),
                FakeDriver(fail=lambda r: r.order == 0),
                ModeCfg(concurrency=2, warmup=0, min_success_rate=0.5),
                results_dir=td,
            )
            doc = json.loads((Path(td) / "run.json").read_text())
        s = doc["summary"]
        self.assertEqual(doc["run_status"]["status"], "partial")
        self.assertEqual([s[k] for k in ("mean_ttft_ms", "p99_ttft_ms", "p99_tpot_ms", "p99_e2el_ms")], [None] * 4)
        self.assertEqual((s["serve"]["ttft_ms"], s["serve"]["tpot_ms"]), (None, None))
        self.assertIn("1 requests failed", s["withheld"]["latency_percentiles"])
        self.assertGreater(s["output_token_throughput"], 0)  # throughput and counts stay
        self.assertIn(f"Latency:                  withheld ({s['withheld']['latency_percentiles']})", out)
        self.assertIn("SERVE_SUMMARY n=7 ttft_ms=withheld tpot_ms=withheld req_s=", out)
        # With no failure the percentiles are there.
        clean, _ = run(single_trace(8), FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertIsNotNone(clean.core.p99_ttft_ms)

    def test_a_reply_without_a_full_usage_block_is_a_failed_row(self):
        class NoCount(FakeDriver):
            async def send(self, request, **kw):
                result = await super().send(request, **kw)
                result.usage_reported = request.order != 2  # e.g. a usage block without prompt_tokens
                return result

        with tempfile.TemporaryDirectory() as td:
            summary, _ = run(single_trace(6), NoCount(), ModeCfg(concurrency=2, warmup=0), results_dir=td)
            rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(
            [(r["request_index"], r["error_kind"]) for r in rows if not r["success"]], [(2, "missing_usage")]
        )
        self.assertEqual(
            [r["error"] for r in rows if not r["success"]],
            ["the reply did not report both prompt_tokens and completion_tokens in a usage block"],
        )
        self.assertEqual(summary.status, "partial")
        # mode.allow_missing_usage keeps the row, zero-filled.
        kept, _ = run(single_trace(6), NoCount(), ModeCfg(concurrency=2, warmup=0, allow_missing_usage=True))
        self.assertEqual(kept.core.failed_requests, 0)

    def test_failures_under_min_success_rate_abort(self):
        with tempfile.TemporaryDirectory() as td:
            code, _ = run(
                single_trace(8),
                FakeDriver(fail=lambda r: r.order < 2),
                ModeCfg(concurrency=2, warmup=0, min_success_rate=0.9),
                results_dir=td,
            )
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]
        self.assertEqual((code, status["status"]), (1, "aborted"))

    def test_a_request_changed_after_the_plan_was_frozen_fails_the_identity_gate(self):
        # Sending request 0 edits request 2 in place; the frozen plan must catch it.
        trace = single_trace(4)

        class Tamper(FakeDriver):
            async def send(self, request, **kw):
                if request.order == 0:
                    trace.requests()[2].prompt_token_ids[0] = 999
                return await super().send(request, **kw)

        code, out = run(trace, Tamper(), ModeCfg(concurrency=1, warmup=0))
        self.assertEqual(code, 3)
        self.assertIn("first_mismatch=2 (differs from the plan)", out)
        self.assertIn("WORKLOAD_MISMATCH replayed workload differs from the trace; comparison is void", out)

    def test_mostly_failed_run_aborts(self):
        with tempfile.TemporaryDirectory() as td:
            code, out = run(single_trace(), FakeDriver(fail=lambda r: True), ModeCfg(warmup=0), results_dir=td)
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]
        self.assertEqual(code, 1)
        self.assertIn("ABORT: 6/6 requests failed", out)
        self.assertEqual(status["status"], "aborted")

    def test_request_ids_name_profile_and_index(self):
        driver = FakeDriver()
        run(single_trace(2), driver, ModeCfg(warmup=0, trace_request_ids=True, concurrency=4))
        ids = sorted(rid for _, rid, _ in driver.sent)
        self.assertEqual(ids[0], "agenticbench__p=t.jsonl__c=4__t=0__s=0__i=0")


def test_stall_only_console_agrees_with_record(tmp_path):
    with patch.object(serve.ClientHealth, "stall_s", side_effect=lambda a, b: (b - a) / 2):
        result, out = run(single_trace(16), FakeDriver(), ModeCfg(concurrency=1, warmup=0), results_dir=tmp_path)
    doc = json.loads((tmp_path / "run.json").read_text())["summary"]
    assert result.core.failed_requests == 0 and result.core.successful_requests == 16
    assert "stall" in doc["withheld"]["latency_percentiles"]
    line = next(l.lower() for l in out.splitlines() if "withheld" in l.lower() and "latency" in l.lower())  # noqa: E741
    assert "failed requests" not in line
    assert "stall" in line or "withheld" in line


class TimedDriver(FakeDriver):
    """Every request takes 5 ms; counts the sessions and requests open at once."""

    def __init__(self, last_turn=2):
        super().__init__()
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


class Sessions(unittest.TestCase):
    def test_ttft_activity_leaves_the_original_steady_session_window_intact(self):
        real = serve.measure
        # The agent stays in its session across gaps between its two turns.
        for last in (38, 98):
            middle, penultimate = (35, 37) if last == 38 else (65, 97)
            intervals = [
                (0, 1),
                (1, 2),
                (2, 3),
                (33, 34),
                (34, 35),
                (middle, middle + 1),
                (middle + 1, middle + 2),
                (penultimate, last),
            ]
            slow = {3} if last == 38 else {3, 5, 7}

            async def measure(*args, **kwargs):
                m = await real(*args, **kwargs)
                m.client["loop_lag_ms"] = serve.loop_lag_ms([(0, 0)])
                for r in m.results:
                    r.client_stall_s = r.client_stall_ttft_s = 0.0
                    r.sent_at_s, r.completed_at_s = intervals[r.request_index]
                    r.ttft = 0.5 if r.request_index in slow else 0.01
                    r.e2el = r.ttft + 0.02
                bounds = [(0, 2), (2, 34), (34, middle + 1), (middle + 1, last)]
                m.session_times = {sid: (lo, lo, hi) for sid, (lo, hi) in enumerate(bounds)}
                # 0.5 ms would invalidate a 10 ms warm p50. The second window's legacy p50 is 255 ms.
                lag = 0 if last == 38 else 0.0005
                m.duration, m.loop_lag, m.stall_s = last, [(i, lag) for i in range(2, last + 1)], None
                return m

            for cutoff in (30, 31):
                mode = ModeCfg(concurrency=1, warmup=0, ttft_idle_s=cutoff)
                with self.subTest(last=last, cutoff=cutoff), patch.object(serve, "measure", measure):
                    summary, _ = run(recorded_trace(4, 2), FakeDriver(), mode)
                    steady = summary.sections["steady"]
                    self.assertEqual((summary.status, summary.reason), ("ok", None))
                    self.assertTrue(summary.sections["validity"]["latency_valid"])
                    self.assertEqual(steady["requests_inside"], 6)
                    self.assertAlmostEqual(steady["ttft_ms"][50], 10 if last == 38 else 255)
                    self.assertAlmostEqual(steady["ttft_ms"][99], 475.5 if last == 38 else 500)
                    self.assertAlmostEqual(steady["tpot_ms"][99], 20)
                    activity = summary.sections["ttft_activity"]
                    self.assertEqual(activity["idle_s"], cutoff)
                    if cutoff == 30:
                        self.assertEqual(activity["warm_only_ttft_ms"][99], 10)
                        self.assertEqual(activity["after_idle_ttft_ms"], {"n": len(slow), 50: 500, 90: 500, 99: 500})
                        self.assertEqual([p["request_index"] for p in activity["separated"]], [0, *sorted(slow)])
                    else:
                        self.assertIsNone(activity["after_idle_ttft_ms"])
                        self.assertEqual(activity["warm_only_ttft_ms"]["n"], 7)

    def test_a_failed_http_drain_preserves_its_close_but_a_failure_without_sse_close_uses_wall_time(self):
        row = RequestResult(success=False, error_kind="connection_error", sent_perf_s=101.0, stream_closed_s=0.025)
        with mock.patch.object(serve.time, "perf_counter", return_value=101.075):
            self.assertAlmostEqual(serve.completed_at(row, 100), 1.025)
            row.stream_closed_s = None
            self.assertAlmostEqual(serve.completed_at(row, 100), 1.075)

    def test_transport_cleanup_does_not_extend_measured_requests_or_double_count_tool_waits(self):
        mode = ModeCfg(concurrency=1, warmup=0)
        for kind, wait_ms, drain in (
            ("single", 0, 0.05),
            ("session", 0, 0),
            ("session", 0, 0.05),
            ("session", 20, 0.05),
            ("session", 100, 0.05),
        ):
            with self.subTest(kind=kind, wait_ms=wait_ms, drain=drain):
                clock = [100.0]
                rows = []

                async def send(request, **kwargs):
                    sent = clock[0]
                    clock[0] += 0.025 + drain  # DONE at 25 ms; reuse waits until HTTP EOF.
                    return RequestResult(
                        success=True,
                        sent_perf_s=sent,
                        stream_closed_s=0.025,
                        ttft=0.005,
                        e2el=0.01,
                        input_tokens=4,
                        output_tokens=2,
                        usage_reported=True,
                    )

                async def sleep(delay):
                    clock[0] += delay

                def emit(request, row):
                    rows.append(row)

                def request_id(*args):
                    return "r"

                with (
                    mock.patch.object(time, "perf_counter", side_effect=lambda: clock[0]),
                    mock.patch.object(asyncio, "sleep", sleep),
                ):
                    if kind == "single":
                        driver = mock.Mock(send=send)
                        asyncio.run(serve.replay(single_trace(1), driver, mode, emit, [0.0], request_id, {}))
                    else:
                        trace = session_trace(3, 2)
                        trace.pacing = TurnPacing("per-session", tool_wait_ms=wait_ms)
                        dispatcher = serve.SessionDispatcher(
                            trace, mode, serve.DEFAULT_WORKLOAD, send, request_id, emit
                        )
                        asyncio.run(dispatcher.run({}))
                for row in rows:
                    self.assertAlmostEqual(row.completed_at_s - row.sent_at_s, 0.025)
                    self.assertAlmostEqual(row.client_request_wall_s, 0.025)
                summary = serve.aggregate(rows, clock[0] - 100)
                self.assertAlmostEqual(summary.busy_time_s, len(rows) * 0.025)
                if kind == "session":
                    self.assertAlmostEqual(rows[1].sent_at_s - rows[0].completed_at_s, max(drain, wait_ms / 1000))
                    window = steady_window(dispatcher.session_times, 1, agent_of=dispatcher.agent_of)
                    self.assertAlmostEqual(dispatcher.session_times[0][2], rows[1].sent_at_s + 0.025)
                    if drain:
                        self.assertIn("an agent was idle 0.050 s", window["reason"])
                    else:
                        self.assertAlmostEqual(window["start_s"], rows[1].sent_at_s + 0.025)

    def test_an_agent_holds_its_slot_from_first_turn_to_last(self):
        driver = TimedDriver()
        summary, out = run(session_trace(12, 3), driver, ModeCfg(concurrency=3, warmup=0))
        # 12 sessions through 3 agents: never more than 3 sessions open, and a turn never queues for a slot.
        self.assertEqual(driver.peak, {"sessions": 3, "requests": 3})
        self.assertLess(max(r.client_queue_wait_s for r in summary.rows), 0.001)
        self.assertEqual(len(summary.rows), 36)
        self.assertIn("3 agents at once", out)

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
            summary, out = run(session_trace(12, 3), TimedDriver(), ModeCfg(concurrency=3, warmup=0), results_dir=td)
            run_json = json.loads((Path(td) / "run.json").read_text())
        self.assertEqual(list(steady_ttft_keys(run_json)), [])
        self.assertNotIn("steady_ttft_ms", out)
        self.assertTrue(run_json["summary"]["steady"]["valid"])
        self.assertIsNotNone(run_json["summary"]["steady"]["ttft_ms"])
        # The cold start is in run.json and on the console: three agents' first turns, then the ramp.
        self.assertEqual(run_json["summary"]["steady"]["first_turn_ttft_ms"]["n"], 3)
        self.assertGreaterEqual(run_json["summary"]["steady"]["ramp"]["ttft_ms"]["n"], 9)
        self.assertIn("Cold start TTFT: first turns p50 1.0 ms, p99 1.0 ms (n=3); before the window", out)
        # A single-turn closed loop keeps the requests past the first C as its steady TTFT.
        single, out = run(single_trace(6), FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertIsNotNone(single.sections["serve"]["steady_ttft_ms"])
        self.assertIn("steady_ttft_ms_p50=", out)

    def test_a_sessions_finish_is_its_last_rows_completion_so_the_window_rebuilds_from_rows(self):
        summary, _ = run(session_trace(12, 3), TimedDriver(), ModeCfg(concurrency=3, warmup=0))
        done: dict = {}
        for r in summary.rows:
            done[r.session_id] = max(done.get(r.session_id, 0.0), r.completed_at_s)
        # Sessions 0 to 2 take the three agents first; the window opens when the last of them finishes.
        self.assertEqual(summary.sections["steady"]["start_s"], max(done[s] for s in (0, 1, 2)))

    def test_agents_keep_their_slots_through_recorded_waits_and_the_run_has_a_steady_window(self):
        trace = session_trace(60, 5)
        for r in trace.requests():
            r.metadata = {"tool_wait_after_ms": 3.0}
        trace.pacing = TurnPacing("per-session", use_recorded_waits=True)
        driver = TimedDriver(last_turn=4)
        # A full-generation gc pass in a process holding the whole suite can stall the loop past the 50 ms handover
        # bound and void the window; this test is about the dispatch, so gc waits until it is done.
        gc.disable()
        try:
            summary, _ = run(trace, driver, ModeCfg(concurrency=8, warmup=0))
        finally:
            gc.enable()
        # A session's waits count as open: still 8 sessions at most, 8 requests at most, no queue for a slot.
        self.assertEqual(driver.peak, {"sessions": 8, "requests": 8})
        # Waiting for a slot would cost a whole 5 ms request; below that is event-loop jitter under 8 coroutines.
        self.assertLess(max(r.client_queue_wait_s for r in summary.rows), 0.005)
        self.assertEqual(len(summary.rows), 300)
        steady = summary.sections["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertEqual((steady["sessions"], steady["agents"]), (60, 8))
        # 8 agents, each in flight 5 ms of every 8 ms (3 ms tool wait): about 5 requests in flight on average.
        self.assertAlmostEqual(steady["timeline"]["requests_in_flight"]["mean"], 5.0, delta=1.0)
        self.assertLess(steady["timeline"]["requests_in_flight"]["max"], 8.0)
        last_finish = max(r.completed_at_s for r in summary.rows)
        self.assertTrue(0.0 <= steady["start_s"] < steady["end_s"] <= last_finish)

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
        self.assertEqual(c["gc_freezes"], 0)  # a quarter second is under the freeze interval
        self.assertIn("event loop late by", serve.client_line(c))

    def test_timer_ticks_measure_lag_from_the_first_unread_expiration(self):
        health = serve.ClientHealth()
        interval = serve.LOOP_LAG_INTERVAL_S
        health._due = 100.0
        ticks = (1, 3, 1)
        times = (100.0001, 100 + 3 * interval + 0.0001, 100 + 4 * interval + 0.0002)
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb", buffering=0) as writer:
            with mock.patch.object(serve.time, "perf_counter", side_effect=times):
                for count in ticks:
                    writer.write(count.to_bytes(8, sys.byteorder))
                    health._read_ticks(reader.fileno())
        self.assertEqual([when for when, _ in health.samples], list(times))
        for (_, lag), expected in zip(health.samples, (0.0001, 2 * interval + 0.0001, 0.0002)):
            self.assertAlmostEqual(lag, expected)

    def test_mocked_timer_records_deadlines_across_stream_wakes(self):
        # Replay 1.4 ms stream wakes and 0.1 ms timerfd dispatch latency on the same loop.
        async def go(stream_in, stream_out, read_fd, write_fd):
            loop = asyncio.get_running_loop()
            health = serve.ClientHealth()
            seen = asyncio.Event()
            record = health._record

            def record_tick(now, lag):
                record(now, lag)
                seen.set()

            with (
                mock.patch.object(serve, "periodic_timerfd", return_value=read_fd) as timer,
                mock.patch.object(serve, "time") as clock,
                mock.patch.object(health, "_record", record_tick),
            ):
                clock.perf_counter.return_value = 100.0
                health.start()
                try:
                    timer.assert_called_once_with(100.0 + serve.LOOP_LAG_INTERVAL_S, serve.LOOP_LAG_INTERVAL_S)
                    due, interval = timer.call_args.args
                    next_stream = 100.0014
                    for i in range(200):
                        tick = due + i * interval + 0.0001
                        while next_stream < tick:
                            clock.perf_counter.return_value = next_stream
                            loop.call_soon(stream_out.send, b"x")
                            await loop.sock_recv(stream_in, 1)
                            next_stream += 0.0014
                        clock.perf_counter.return_value = tick
                        os.write(write_fd, (1).to_bytes(8, sys.byteorder))
                        await seen.wait()
                        seen.clear()
                finally:
                    await health.stop()
            return health.section()

        with contextlib.ExitStack() as stack:
            stream_in, stream_out = (stack.enter_context(sock) for sock in socket.socketpair())
            stream_in.setblocking(False)
            read_fd, write_fd = os.pipe()
            stack.callback(os.close, write_fd)
            # ClientHealth owns and closes the readable timer fd.
            c = asyncio.run(asyncio.wait_for(go(stream_in, stream_out, read_fd, write_fd), timeout=10))
        self.assertEqual(c["loop_lag_samples"], 200)
        self.assertAlmostEqual(c["loop_lag_ms"]["mean"], 0.1)

    def test_a_loop_woken_by_cheap_stream_events_reads_no_lag(self):
        # Another process writes a byte about every 1.4 ms, as a server streams chunks at about 700 per second, and
        # the loop's reader does almost nothing. A sleep sampler read about 0.5 ms here: epoll rounds each timeout
        # it re-arms up to a whole millisecond. A chunk read waits for none of that.
        writer = "import os, time\nwhile True:\n    os.write(1, b'x')\n    time.sleep(0.0014)\n"

        r, w = os.pipe()
        proc = subprocess.Popen([sys.executable, "-c", writer], stdout=w)
        os.close(w)
        self.addCleanup(os.close, r)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)

        async def go():
            loop = asyncio.get_running_loop()
            loop.add_reader(r, os.read, r, 4096)
            health = serve.ClientHealth()
            health.start()
            await asyncio.sleep(2.0)
            await health.stop()
            loop.remove_reader(r)
            return health.section()

        c = asyncio.run(go())
        self.assertGreater(c["loop_lag_samples"], 150)
        self.assertLess(c["loop_lag_ms"]["mean"], 0.25)

    @unittest.skipUnless(sys.platform == "linux", "the timerfd is Linux only")
    def test_the_timerfd_and_perf_counter_read_one_clock(self):
        # periodic_timerfd takes a perf_counter time as a CLOCK_MONOTONIC one.
        self.assertAlmostEqual(time.perf_counter(), time.clock_gettime(time.CLOCK_MONOTONIC), delta=1e-3)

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

    def test_each_row_records_the_client_stall_over_its_span(self):
        class BlockingDriver(TimedDriver):
            async def send(self, request, **kw):
                if request.turn == 1:
                    time.sleep(0.02)  # holds the loop while the other agents' requests are out
                return await super().send(request, **kw)

        with tempfile.TemporaryDirectory() as td:
            run(session_trace(6, 3), BlockingDriver(), ModeCfg(concurrency=3, warmup=0), results_dir=td)
            rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
        self.assertTrue(all("client_stall_ms" in r and "client_stall_ttft_ms" in r for r in rows))
        self.assertTrue(any(r["client_stall_ms"] > 0 for r in rows))
        self.assertTrue(all(r["client_stall_ttft_ms"] <= r["client_stall_ms"] for r in rows))

    def test_latency_bounds_take_each_request_stall_off_its_own_span(self):
        # ttft 100 ms, e2el 1000 ms, 11 tokens; stalled 50 ms over the request, 20 ms of it before the first chunk.
        r = RequestResult(
            success=True, ttft=0.1, e2el=1.0, output_tokens=11, client_stall_s=0.05, client_stall_ttft_s=0.02
        )
        b = serve.latency_bounds([r])
        self.assertEqual(b["ttft"], ([100.0], [80.0]))
        self.assertEqual(b["e2el"], ([1000.0], [950.0]))
        # Decode took 900 ms as measured; 30 ms of the stall fell in it: (900 - 30) / 10 without the client.
        self.assertAlmostEqual(b["tpot"][0][0], 90.0)
        self.assertAlmostEqual(b["tpot"][1][0], 87.0)

    def test_latency_is_valid_unless_a_stall_could_move_a_published_percentile_by_over_one_percent(self):
        def rows(stalled, stall_ttft, stall=None, n=200):
            out = []
            for i in range(n):
                hit = i < stalled
                out.append(
                    RequestResult(
                        success=True,
                        ttft=0.1 + (stall_ttft if hit else 0.0),
                        e2el=2.0 + ((stall if stall is not None else stall_ttft) if hit else 0.0),
                        output_tokens=50,
                        client_stall_s=(stall if stall is not None else stall_ttft) if hit else 0.0,
                        client_stall_ttft_s=stall_ttft if hit else 0.0,
                    )
                )
            return [(None, r) for r in out]

        # Twenty 10 ms stalls inside 1.9 s decodes move no percentile by 1%: valid.
        self.assertEqual(serve.client_stall_reasons(rows(20, 0.0, stall=0.01), None), [])
        # A 100 ms stall on 3% of first chunks doubles ttft p99 (and p90 stays): withheld, naming the worst.
        self.assertEqual(
            serve.client_stall_reasons(rows(6, 0.1), None),
            [
                "client stalls could have moved ttft p99 by 50.0%, over 1%: 200.0 ms measured, at least 100.0 ms without them"
            ],
        )
        # A late loop alone is a note, not a verdict.
        late = {"loop_lag_ms": {"50": 0.1, "99": 5.1, "max": 30.0}}
        self.assertEqual(serve.client_stall_reasons(rows(0, 0.0), late), [])
        self.assertEqual(serve.client_lag_notes(late), ["client event loop late by 5.1 ms at p99, over 5 ms"])
        self.assertEqual(serve.client_lag_notes({"loop_lag_ms": {"50": 0.1, "99": 4.9, "max": 30.0}}), [])

    def test_a_run_whose_client_stalls_withholds_its_latency_and_rates_and_is_not_ok(self):
        class BlockingDriver(TimedDriver):
            async def send(self, request, **kw):
                time.sleep(0.01)  # holds the loop under every request
                return await super().send(request, **kw)

        with tempfile.TemporaryDirectory() as td:
            summary, out = run(session_trace(12, 3), BlockingDriver(), ModeCfg(concurrency=3, warmup=0), results_dir=td)
            doc = json.loads((Path(td) / "run.json").read_text())
        validity = doc["summary"]["validity"]
        # The client blocked under every request, so it set the pace: neither latency nor rates are the server's.
        self.assertEqual((validity["latency_valid"], validity["throughput_valid"]), (False, False))
        self.assertTrue(any("client, not the server, set the rate" in why for why in validity["reasons"]))
        self.assertEqual(doc["run_status"]["status"], "partial")
        # A closed session run is judged inside its window, as its reason says.
        self.assertTrue(doc["run_status"]["reason"].startswith("latency withheld in the steady window: "))
        self.assertIn("; throughput withheld in the steady window: client stalls covered", doc["run_status"]["reason"])
        self.assertIsNone(doc["summary"]["p99_ttft_ms"])
        self.assertIsNone(doc["summary"]["per_turn"][0]["median_ttft_ms"])
        steady = doc["summary"]["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertIsNone(steady["ttft_ms"])
        self.assertEqual([steady[k] for k in serve.STEADY_RATES], [None] * len(serve.STEADY_RATES))
        self.assertIsNone(steady["timeline"]["output_tok_s"])
        self.assertIn("client stalls covered", steady["withheld"]["throughput"])
        self.assertIn("throughput withheld: client stalls covered", out)
        self.assertIsNone(doc["summary"]["serve"]["ttft_ms"])
        self.assertIn("latency not valid", compare.not_comparable(doc))
        # The whole pass's rates were set by the client too.
        self.assertEqual(
            [doc["summary"][k] for k in ("request_throughput", "output_token_throughput", "busy_request_throughput")],
            [None, None, None],
        )
        self.assertEqual((doc["summary"]["serve"]["req_s"], doc["summary"]["serve"]["tok_s"]), (None, None))
        self.assertIn("Throughput:               withheld", out)
        self.assertIn("req_s=withheld tok_s=withheld", out)

    def test_rates_are_withheld_once_client_stalls_cover_over_one_percent_of_the_requests_time(self):
        def rows(stall_s, n=100, excluded=0):
            out = [
                RequestResult(success=True, ttft=0.1, e2el=1.0, output_tokens=10, client_stall_s=stall_s)
                for _ in range(n)
            ]
            for r in out[:excluded]:
                r.excluded_from_summary, r.client_stall_s = True, 1.0
            return out

        self.assertEqual(serve.client_limited_reasons(rows(0.009)), [])
        self.assertEqual(
            serve.client_limited_reasons(rows(0.02)),
            ["client stalls covered 2.0% of its requests' time, over 1%: the client, not the server, set the rate"],
        )
        # Held-out and failed requests do not count, either way.
        self.assertEqual(serve.client_limited_reasons(rows(0.0, excluded=10)), [])
        failed = [*rows(0.0), RequestResult(success=False, e2el=1.0, client_stall_s=1.0)]
        self.assertEqual(serve.client_limited_reasons(failed), [])
        # The rule reads its own limit, not the latency one.
        with mock.patch.object(serve, "RATE_BIAS_LIMIT", 0.05):
            self.assertEqual(serve.client_limited_reasons(rows(0.02)), [])
        with mock.patch.object(serve, "LATENCY_BIAS_LIMIT", 0.05):
            self.assertNotEqual(serve.client_limited_reasons(rows(0.02)), [])

    def test_a_window_is_judged_by_the_stalls_inside_it_on_every_request_its_rates_count(self):
        def request(sent, done):
            return RequestResult(success=True, e2el=done - sent, sent_at_s=sent, sent_perf_s=sent, completed_at_s=done)

        def window(stalls, *rows):
            steady = {"start_s": 10.0, "end_s": 20.0, "timeline": {"output_tok_s": {"min": 1.0}}}
            steady.update(dict.fromkeys(serve.STEADY_RATES, 1.0))
            health = serve.ClientHealth()  # stopped: only the stalls recorded count
            health.stalls = stalls
            serve.withhold_on_client_stalls(steady, rows, health.stall_s)
            return steady

        def withheld(steady):
            rates = [steady[k] for k in serve.STEADY_RATES]
            self.assertEqual(rates, [None] * len(rates))
            self.assertIsNone(steady["timeline"]["output_tok_s"])
            return steady["withheld"]["throughput"]

        calm = [request(10.0 + i, 11.0 + i) for i in range(9)]
        opened, closing = request(5.0, 15.0), request(18.0, 25.0)
        # A ramp or drain stall, though a request the window counts was in flight through it, leaves the rates.
        for stalls in ([(0.0, 9.0)], [(21.0, 24.0)]):
            with self.subTest(stalls=stalls):
                steady = window(stalls, request(0.0, 10.0), opened, *calm, closing)
                self.assertEqual([steady[k] for k in serve.STEADY_RATES], [1.0] * len(serve.STEADY_RATES))
                self.assertNotIn("withheld", steady)
        # A stall inside the window counts on each request in flight through it, one sent before the window opened
        # or still streaming when it closed included: 0.4 s over 14 s of their time inside it.
        self.assertIn("client stalls covered 2.9%", withheld(window([(10.2, 10.4)], opened, *calm)))
        self.assertIn("client stalls covered 3.6%", withheld(window([(19.5, 19.9)], *calm, closing)))

    def test_a_pass_whose_client_set_the_pace_publishes_no_whole_pass_rate(self):
        rows = [
            RequestResult(
                success=True, ttft=0.1, e2el=1.0, output_tokens=10, request_index=i, semaphore_acquired_at_s=float(i)
            )
            for i in range(4)
        ]
        mode = ModeCfg(concurrency=2, sla_ttft_ms=500.0)
        sections = serve.summary_sections([(None, r) for r in rows], 4.0, mode, rates_withheld=True)
        self.assertEqual((sections["serve"]["req_s"], sections["serve"]["tok_s"]), (None, None))
        self.assertIsNone(sections["sla"]["rate_req_s"])
        self.assertIsNotNone(sections["serve"]["ttft_ms"])  # the latency stands unless it is withheld itself
        lines = summary_tag_lines(sections)
        self.assertIn("req_s=withheld tok_s=withheld", lines[0])
        self.assertIn("rate_req_s=withheld", lines[1])
        self.assertIsNotNone(serve.summary_sections([(None, r) for r in rows], 4.0, mode)["serve"]["req_s"])

    def test_the_corpus_is_frozen_out_of_gc_before_the_first_send_and_thawed_after(self):
        class Watch(FakeDriver):
            async def send(self, request, **kw):
                self.frozen_at_send.append(gc.get_freeze_count())
                return await super().send(request, **kw)

        driver = Watch()
        driver.frozen_at_send = []
        summary, out = run(session_trace(4, 2), driver, ModeCfg(concurrency=2, warmup=0))
        self.assertGreater(driver.frozen_at_send[0], 0)  # frozen before the first request went out
        self.assertEqual(gc.get_freeze_count(), 0)  # and thawed once the run was done
        self.assertTrue(gc.isenabled())  # collections still run
        client = summary.sections["client"]
        self.assertEqual(client["gc_frozen_objects"], driver.frozen_at_send[0])
        self.assertGreater(client["rss_mib"]["before"], 0)
        self.assertGreater(client["rss_mib"]["after"], 0)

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

    def test_a_freeze_empties_the_young_generations_a_second_of_allocation_filled(self):
        self.addCleanup(gc.unfreeze)
        health = serve.ClientHealth()
        gc.collect()
        gc.disable()
        try:
            second = [[i] for i in range(20_000)]  # results and rows a second of requests keeps to the run's end
            before = len(gc.get_objects(0))
            health.freeze_survivors()
            after = sum(len(gc.get_objects(g)) for g in (0, 1, 2))
        finally:
            gc.enable()
        self.assertGreaterEqual(before, len(second))
        self.assertLess(after, 100)  # only what this test allocated since the freeze
        self.assertGreaterEqual(gc.get_freeze_count(), len(second))
        self.assertEqual(health.freezes, 1)

    def test_loop_lag_percentiles_weigh_each_sample_by_the_wall_time_it_spans(self):
        # 199 on-time samples span 1.99 s and one 1 s stall spans 1.01 s: the stall is a third of the time, so
        # p99 is the stall although it is one sample in 200.
        samples = [(0.0, 0.0)] * 199 + [(0.0, 1.0)]
        lag = serve.loop_lag_ms(samples)
        self.assertEqual(
            {k: v for k, v in lag.items() if k != "mean"},
            {"50": 0.0, "99": 1000.0, "max": 1000.0, "method": "time-weighted upper rank"},
        )
        self.assertAlmostEqual(lag["mean"], 1000 * 1.01 / 3.0, places=6)
        self.assertIsNone(serve.loop_lag_ms([]))

    def test_steady_ttft_is_withheld_when_the_loop_lags_inside_the_window(self):
        def steady():
            return {"valid": True, "start_s": 1.0, "end_s": 2.0, "ttft_ms": {50: 10.0, 90: 10.0, 99: 10.0}}

        on_time = [(1.0 + i / 100, 0.0) for i in range(100)]
        # A 0.5 s stall before the window does not count against it.
        calm = steady()
        serve.withhold_on_client_lag(calm, [(0.5, 0.5)] + on_time)
        self.assertEqual((calm["client_loop_lag_ms"]["99"], calm["client_loop_lag_samples"]), (0.0, 100))
        self.assertIsNotNone(calm["ttft_ms"])
        self.assertNotIn("withheld", calm)
        # 20 ms late for 3% of the window's time: over the 5 ms bar at p99, and 0.58 ms late on average, over 1% of
        # the 10 ms TTFT p50, so both rules are named.
        late = steady()
        serve.withhold_on_client_lag(late, on_time + [(1.5, 0.02)])
        self.assertIsNone(late["ttft_ms"])
        self.assertEqual(
            late["withheld"],
            {
                "ttft_ms": "client event loop late by 20.0 ms at p99 in the window, over 5 ms; client event loop "
                "late by 0.58 ms on average in the window, over 1% of TTFT p50 10.0 ms"
            },
        )
        # A reason already recorded stays beside it.
        both = {**steady(), "withheld": {"throughput": "client stalls covered 2.0%"}}
        serve.withhold_on_client_lag(both, on_time + [(1.5, 0.02)])
        self.assertEqual(set(both["withheld"]), {"throughput", "ttft_ms"})

    def test_a_session_run_whose_client_blocks_withholds_its_steady_ttft(self):
        class BlockingDriver(TimedDriver):
            async def send(self, request, **kw):
                time.sleep(0.01)  # holds the event loop, as a slow client would
                return await super().send(request, **kw)

        summary, out = run(session_trace(12, 3), BlockingDriver(), ModeCfg(concurrency=3, warmup=0))
        steady = summary.sections["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertGreater(steady["client_loop_lag_ms"]["99"], 5.0)
        self.assertIsNone(steady["ttft_ms"])
        self.assertIn("ttft_ms withheld: client event loop late by", out)

    def test_a_closed_session_run_is_judged_by_the_client_stalls_inside_its_steady_window(self):
        class Stalled(TimedDriver):
            """The chosen sessions' requests are slow to a first token, and the client stalled through each of them."""

            def __init__(self, stalled):
                super().__init__()
                self.stalled, self.sends = stalled, set()

            async def send(self, request, **kw):
                result = await super().send(request, **kw)
                if self.stalled(request.session_id):
                    result.ttft, result.e2el = 0.010, 0.011
                    self.sends.add(result.sent_perf_s)
                return result

        def judged(stalled):
            driver = Stalled(stalled)

            def stall_s(health, a, b):
                return b - a if a in driver.sends else 0.0

            with (
                mock.patch.object(serve.ClientHealth, "stall_s", stall_s),
                mock.patch.object(serve, "loop_lag_ms", return_value=None),  # the lag rules have their own tests
            ):
                return run(session_trace(12, 3), driver, ModeCfg(concurrency=3, warmup=0))[0]

        # The three agents' first sessions, all before the window opens: the whole pass's latency is withheld, the
        # window's stands and so does the run.
        ramp = judged(lambda session: session < 3)
        self.assertIn("client stalls could have moved ttft", ramp.sections["withheld"]["latency_percentiles"])
        steady = ramp.sections["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertIsNotNone(steady["ttft_ms"])
        self.assertNotIn("withheld", steady)
        self.assertEqual((ramp.status, ramp.reason), ("ok", None))
        # Validity, which compare and the catalog read, is the window's; the whole pass's verdict is a note.
        validity = ramp.sections["validity"]
        self.assertEqual((validity["latency_valid"], validity["throughput_valid"]), (True, True))
        self.assertTrue(any(n.startswith("whole run: client stalls could have moved") for n in validity["notes"]))
        self.assertIsNone(compare.not_comparable({"summary": ramp.to_dict(), "run_status": {"status": "ok"}}))
        # Every later session, so the window's own requests: its latency is withheld and the run is partial.
        window = judged(lambda session: session >= 3)
        steady = window.sections["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertEqual([steady[k] for k in ("ttft_ms", "tpot_ms", "chunk_gap_ms")], [None] * 3)
        self.assertIn("client stalls could have moved", steady["withheld"]["latency"])
        self.assertEqual(window.status, "partial")
        self.assertIn("latency withheld in the steady window: client stalls could have moved", window.reason)
        self.assertFalse(window.sections["validity"]["latency_valid"])
        self.assertIn("latency not valid", compare.not_comparable({"summary": window.to_dict()}))

    def test_a_window_late_over_5_ms_at_p99_loses_its_ttft_alone_and_its_mean_lag_judges_it(self):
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
                # The client's own record, as chosen: every 10 ms sample late by every_ms, one mid-run by spike_ms,
                # and no stall.
                m.loop_lag = [(i * 0.01, every_ms / 1000) for i in range(int(m.duration / 0.01))]
                if spike_ms:
                    m.loop_lag[len(m.loop_lag) // 2] = (m.duration / 2, spike_ms / 1000)
                m.client["loop_lag_ms"] = {"50": 0.0, "99": 0.0, "max": 0.0, "mean": 0.0}
                for r in m.results:
                    r.client_stall_s = r.client_stall_ttft_s = 0.0
                m.stall_s = lambda a, b: 0.0
                return m

            with tempfile.TemporaryDirectory() as td, mock.patch.object(serve, "measure", measure):
                summary, _ = run(session_trace(12, 3), Slow(), ModeCfg(concurrency=3, warmup=0), results_dir=td)
                return summary, json.loads((Path(td) / "run.json").read_text())

        # 5.1 ms at p99 and 0.2 ms on average: the 5 ms bar was set for the window's TTFT, so only that goes.
        late, doc = judged(5.1)
        steady, validity = late.sections["steady"], late.sections["validity"]
        self.assertEqual((steady["valid"], steady["client_loop_lag_ms"]["99"]), (True, 5.1))
        self.assertLess(steady["client_loop_lag_ms"]["mean"], 0.4)
        self.assertEqual(
            steady["withheld"], {"ttft_ms": "client event loop late by 5.1 ms at p99 in the window, over 5 ms"}
        )
        self.assertIsNone(steady["ttft_ms"])
        self.assertIsNotNone(steady["tpot_ms"])
        self.assertIsNotNone(steady["output_token_throughput"])
        self.assertEqual((late.status, late.reason, doc["run_status"]["status"]), ("ok", None, "ok"))
        self.assertEqual(
            (validity["latency_valid"], validity["throughput_valid"], validity["reasons"]), (True, True, [])
        )
        # Against the same run with its TTFT: no TTFT ratio, every other ratio stands.
        observed = {
            "version": "v",
            "process": {"argv": ["vllm"], "env": {}},
            "log": {k: 1 for k in compare.SERVER_LOG_KEYS},
        }
        doc["provenance"].update(engine="vllm", weights_revision="w", server_observed=observed)
        clean = copy.deepcopy(doc)
        clean["summary"]["steady"]["ttft_ms"] = {"50": 40.0, "90": 40.0, "99": 40.0}
        table = compare.ServingComparison.of(
            [compare.ServeRun(Path("clean"), clean), compare.ServeRun(Path("late"), doc)]
        )
        self.assertEqual(table.withheld, {"clean": [], "late": []})
        ratios = {row["metric"]: row["vs_first"][0] for row in table.rows}
        self.assertEqual(
            [ratios[m] for m in ("TTFT p50 ms", "TPOT p90 ms", "output tok/s", "requests/s")], [None, 1.0, 1.0, 1.0]
        )
        # 1 ms late on average, over 1% of the 40 ms TTFT p50: the bias bound that judges a whole pass judges the window.
        biased, _ = judged(0.0, every_ms=1.0)
        why = "client event loop late by 1.00 ms on average in the window, over 1% of TTFT p50 40.0 ms"
        self.assertEqual(biased.sections["steady"]["withheld"], {"ttft_ms": why})
        self.assertEqual((biased.status, biased.reason), ("partial", f"latency withheld in the steady window: {why}"))
        validity = biased.sections["validity"]
        self.assertEqual(
            (validity["latency_valid"], validity["throughput_valid"], validity["reasons"]), (False, True, [why])
        )
        # Both: the TTFT names both rules, and the mean lag alone still decides the run.
        both, _ = judged(5.1, every_ms=1.0)
        named = both.sections["steady"]["withheld"]["ttft_ms"]
        self.assertTrue(named.startswith("client event loop late by 5.1 ms at p99 in the window, over 5 ms; "), named)
        self.assertEqual(both.status, "partial")
        (reason,) = both.sections["validity"]["reasons"]
        self.assertIn("on average in the window, over 1% of TTFT p50 40.0 ms", reason)
        self.assertEqual(both.reason, f"latency withheld in the steady window: {reason}")
        self.assertFalse(both.sections["validity"]["latency_valid"])

    def test_a_closed_session_run_without_a_steady_window_is_never_ok(self):
        def judged(driver, stalled=False, **mode):
            stall = (lambda health, a, b: (b - a) / 2) if stalled else (lambda health, a, b: 0.0)
            with tempfile.TemporaryDirectory() as td, mock.patch.object(serve.ClientHealth, "stall_s", stall):
                summary, _ = run(session_trace(6, 3), driver, ModeCfg(concurrency=3, warmup=0, **mode), results_dir=td)
                return summary, json.loads((Path(td) / "run.json").read_text())

        # 6 sessions for 3 agents: no window, so nothing to publish, a clean client or not.
        for stalled in (False, True):
            summary, doc = judged(TimedDriver(), stalled)
            steady, validity = summary.sections["steady"], summary.sections["validity"]
            self.assertEqual(steady["valid"], False)
            why = f"no steady window: {steady['reason']}"
            self.assertEqual(why, "no steady window: 6 sessions for 3 agents; a steady window needs more than 6")
            self.assertEqual((summary.status, summary.reason), ("partial", why))
            self.assertEqual(doc["run_status"], {"status": "partial", "reason": why})
            self.assertEqual(
                (validity["latency_valid"], validity["throughput_valid"], validity["reasons"]), (False, False, [why])
            )
            self.assertIn("latency not valid", compare.not_comparable(doc))
            # The whole pass's own verdict stays a note.
            self.assertEqual(any(n.startswith("whole run: client stalls") for n in validity["notes"]), stalled)
        # A failed request's reason stays the run's, beside the window's own.
        driver = TimedDriver()
        driver.fail = lambda r: (r.session_id, r.turn) == (4, 1)
        summary, _ = judged(driver)
        self.assertEqual((summary.status, summary.reason), ("partial", "2 failed (http_error=1, not_sent=1)"))
        validity = summary.sections["validity"]
        self.assertEqual((validity["latency_valid"], validity["throughput_valid"]), (False, False))
        self.assertEqual(
            validity["reasons"],
            [
                "2 requests failed or went unsent; the rest leave out the slowest",
                "no steady window: 6 sessions for 3 agents; a steady window needs more than 6",
            ],
        )

    def test_a_recycled_replay_keeps_every_agent_busy_to_the_deadline_with_a_salt_per_play(self):
        driver = TimedDriver(last_turn=1)
        # An 80 ms run: the 300 s floor on a recycled window would void it.
        with mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
            summary, out = run(recorded_trace(5, 2), driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.08))
        plays = summary.sections["plays"]
        self.assertGreater(plays["plays"], 5)  # 5 sessions, more plays: the sample was recycled
        self.assertEqual((plays["sessions"], plays["duration_s"]), (5, 0.08))
        self.assertEqual(driver.peak, {"sessions": 4, "requests": 4})
        by_play = collections.Counter(r.session_id for r in summary.rows)
        self.assertEqual(set(by_play.values()), {2})  # every play ran to its end, the ones past the deadline too
        self.assertTrue(any(str(sid).endswith("#1") for sid in by_play))
        self.assertTrue(all(r.success for r in summary.rows))
        salts = {m[0]["content"][:18] for m, _, _ in driver.sent if len(m) == 1}
        self.assertEqual(len(salts), plays["plays"])
        self.assertTrue(all(s.startswith("[rid:") for s in salts))
        self.assertTrue(summary.sections["workload"]["match"])
        self.assertNotIn("WORKLOAD_MISMATCH", out)
        steady = summary.sections["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertEqual(steady["end_s"], 0.08)
        self.assertIn("Recycled replay: 5 sessions in a cycle, 4 agents for 0.08 s", out)
        self.assertIsNone(plays["plays_by_stratum"])

    def test_agents_start_their_first_sessions_staggered_not_at_one_instant(self):
        # 8 agents start 10 ms apart; 256 would start 2.0 / 256 s apart, so all fit in 2 s.
        self.assertEqual(serve.first_start_stagger_s(8), 0.01)
        self.assertAlmostEqual(serve.first_start_stagger_s(256), 2.0 / 256)

        class Stamping(TimedDriver):
            """Keeps the send time of each session's first turn, on the run clock."""

            def __init__(self, last_turn):
                super().__init__(last_turn)
                self.first_sends: dict = {}

            async def send(self, request, **kw):
                if request.turn == 0:
                    self.first_sends[request.session_id] = time.perf_counter()
                return await super().send(request, **kw)

        # Eight turns of 5 ms each: a first session outlasts the four staggered starts, so the first four turn-0
        # sends are the four agents' first starts and not an agent's second session.
        for mode in (ModeCfg(concurrency=4, warmup=0, duration_s=0.3), ModeCfg(concurrency=4, warmup=0)):
            driver = Stamping(last_turn=7)
            with mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
                summary, _ = run(recorded_trace(8, 8), driver, mode)
            starts = sorted(driver.first_sends.values())[:4]
            gaps = [b - a for a, b in zip(starts, starts[1:])]
            # The first four sends are spaced by about the stagger, and the fourth is in by 3 staggers plus slack.
            self.assertTrue(all(g >= 0.005 for g in gaps), gaps)
            self.assertLess(starts[3] - starts[0], 3 * 0.01 + 0.05)
            self.assertEqual(summary.sections["client"]["first_start_stagger_s"], 0.01)

    def test_two_recycled_runs_of_one_plan_never_share_a_salt_but_share_the_plan_hash(self):
        # A server that cannot reset its cache must not hand run 2 the prefixes run 1 left (a second run on one
        # server reread 99.85% of the first run's prefixes).
        def salts_and_hash():
            trace, driver = recorded_trace(5, 2), TimedDriver(last_turn=1)
            with mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
                summary, _ = run(trace, driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.15))
            tags = {m[0]["content"][:18] for m, _, _ in driver.sent if len(m) == 1}
            return tags, summary.sections["workload"]["plan_hash"], summary.sections["plays"]["salt_run"]

        first, second = salts_and_hash(), salts_and_hash()
        self.assertTrue(first[0] and second[0])
        self.assertEqual(first[0] & second[0], set())
        self.assertEqual(first[1], second[1])
        self.assertNotEqual(first[2], second[2])
        self.assertEqual(len(first[2]), 12)

    def test_a_fixed_salt_run_gives_two_runs_the_same_salts_and_digests(self):
        # An engine comparison needs both engines to get the same prompts; each run resets its server's cache.
        def salted(salt_run):
            trace, driver = recorded_trace(5, 2), TimedDriver(last_turn=1)
            with tempfile.TemporaryDirectory() as td, mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
                summary, _ = run(
                    trace, driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.15), WorkloadCfg(salt_run=salt_run), td
                )
                rows = [json.loads(line) for line in (Path(td) / "requests.jsonl").read_text().splitlines()]
            digests = {(r["session_id"], r["turn_index"]): r["planned_digest"] for r in rows}
            return summary.sections["plays"]["salt_run"], digests

        (run_a, a), (run_b, b) = salted("xval"), salted("xval")
        self.assertEqual((run_a, run_b), ("xval", "xval"))
        joined = set(a) & set(b)
        self.assertTrue(joined)
        self.assertTrue(all(a[k] == b[k] for k in joined))
        _, drawn = salted(None)
        self.assertFalse(any(drawn[k] == a[k] for k in set(drawn) & set(a)))

    def test_a_recycled_plan_hash_is_the_sample_seed_and_play_rule_not_the_plays_started(self):
        def recycled(duration_s, seed=0):
            trace = recorded_trace(5, 2)
            mode = ModeCfg(concurrency=4, warmup=0, duration_s=duration_s)
            summary, _ = run(trace, TimedDriver(last_turn=1), mode, WorkloadCfg(seed=seed))
            return summary.sections["workload"], summary.sections["plays"]["plays"], freeze(trace).plan_hash

        short, long_, other_seed = recycled(0.15), recycled(0.3), recycled(0.15, seed=1)
        self.assertNotEqual(short[1], long_[1])  # the deadline let a different number of plays start
        self.assertNotEqual(short[0]["expected"], long_[0]["expected"])
        self.assertEqual(short[0]["plan_hash"], long_[0]["plan_hash"])
        self.assertNotEqual(short[0]["plan_hash"], other_seed[0]["plan_hash"])
        # Salted plays are not the plain sample: a recycled run does not compare with a run of the sample as is.
        self.assertNotEqual(short[0]["plan_hash"], short[2])
        self.assertTrue(short[0]["match"] and long_[0]["match"])

    def test_a_recycled_plan_digests_only_the_turn_asked_for(self):
        # The run asks as each request completes, on the event loop, so a key digests its own turn only, once.
        trace = recorded_trace(2, 6)
        plan = freeze(trace, recycled=True, seed=3, run="r1")
        whole = play(next(s for s in trace.sessions() if s[0].session_id == 1), 3, 4, "text", "r1")
        digests = mock.Mock(wraps=sent_digest)
        # Through digest's own globals: a test that swaps sys.modules can leave a second copy of the module loaded.
        with mock.patch.dict(type(plan).digest.__globals__, sent_digest=digests):
            self.assertEqual(plan.digest(("1#4", 2)), sent_digest(whole[2]))
            plan.digest(("1#4", 2))
        self.assertEqual(digests.call_count, 1)
        self.assertEqual([plan.digest(("1#4", r.turn)) for r in whole], [sent_digest(r) for r in whole])
        self.assertIsNone(plan.digest(("9#0", 0)))
        self.assertIsNone(plan.digest(("1#4", 6)))

    def test_the_planned_digest_is_taken_after_the_run_and_still_lands_on_every_row(self):
        plan_class = freeze.__globals__["Plan"]
        real, on_loop = plan_class.digest, []

        def digest(plan, key):
            try:
                asyncio.get_running_loop()
                on_loop.append(key)
            except RuntimeError:
                pass
            return real(plan, key)

        mode = ModeCfg(concurrency=4, warmup=0, duration_s=0.15)
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(plan_class, "digest", digest),
            mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0),
        ):
            summary, _ = run(recorded_trace(5, 2), TimedDriver(last_turn=1), mode, results_dir=td)
            rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(on_loop, [])
        self.assertTrue(summary.sections["workload"]["match"])
        self.assertTrue(rows and all(r["planned_digest"] == r["sent_digest"] for r in rows))

    def test_a_cache_salt_replay_sends_the_recorded_prompt_with_one_salt_per_play(self):
        class Salts(TimedDriver):
            async def send(self, request, **kw):
                self.seen.append((request.session_id, request.turn, request.cache_salt, json.dumps(request.messages)))
                return await super().send(request, **kw)

        trace, driver = recorded_trace(5, 2), Salts(last_turn=1)
        driver.seen = []
        source = {(r.session_id, r.turn): json.dumps(r.messages) for r in trace.requests()}
        mode = ModeCfg(concurrency=4, warmup=0, duration_s=0.15)
        summary, _ = run(trace, driver, mode, WorkloadCfg(salt="cache_salt"))
        plays = summary.sections["plays"]
        self.assertEqual(plays["salt"], "cache_salt")
        self.assertIn("cache_salt field", plays["play_rule"])
        # Every play its own salt, the same on each of its turns.
        salts = {(sid, salt) for sid, _, salt, _ in driver.seen}
        self.assertEqual(len(salts), plays["plays"])
        self.assertEqual(len({salt for _, salt in salts}), plays["plays"])
        # The text sent is the recorded text, byte for byte.
        for sid, turn, _, messages in driver.seen:
            self.assertEqual(messages, source[int(sid.split("#")[0]), turn])
        self.assertTrue(summary.sections["workload"]["match"])
        text_plan = freeze(recorded_trace(5, 2), recycled=True, seed=42).plan_hash
        self.assertNotEqual(summary.sections["workload"]["plan_hash"], text_plan)

    def test_a_recycled_replay_counts_plays_per_stratum(self):
        trace = recorded_trace(5, 2)
        trace.stratum_of = {s: "long" if s % 2 else "short" for s in range(5)}
        summary, _ = run(trace, TimedDriver(last_turn=1), ModeCfg(concurrency=2, warmup=0, duration_s=0.15))
        by_stratum = summary.sections["plays"]["plays_by_stratum"]
        self.assertEqual(sum(by_stratum.values()), summary.sections["plays"]["plays"])
        self.assertEqual(set(by_stratum), {"long", "short"})
        # 150 ms is far short of a recycled window's 300 s floor: no steady numbers, and the reason says why.
        self.assertIn("a recycled window needs at least 300 s", summary.sections["steady"]["reason"])

    def test_a_recycled_window_waits_for_the_last_agents_own_first_play(self):
        # Agents start 0.2 s apart and a play takes a few ms, so agent 0 has played many times before agent 3
        # starts: the first C admissions are all agent 0's, and the window must still wait for agent 3's first play.
        with (
            mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0),
            mock.patch.object(serve, "first_start_stagger_s", lambda agents: 0.2),
        ):
            summary, _ = run(
                recorded_trace(5, 2), TimedDriver(last_turn=1), ModeCfg(concurrency=4, warmup=0, duration_s=1.0)
            )
        steady = summary.sections["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertGreaterEqual(steady["start_s"], 3 * 0.2)  # the first C admissions would open it at a few ms

    def test_the_dispatcher_tells_the_window_which_agent_played_each_session(self):
        # Per-session and recycled runs both hand steady_section a session-to-agent map covering every session,
        # with one entry per agent, so the window opens on each agent's own first play.
        for mode in (ModeCfg(concurrency=3, warmup=0), ModeCfg(concurrency=3, warmup=0, duration_s=0.15)):
            with (
                self.subTest(recycled=mode.duration_s > 0),
                mock.patch.object(serve, "steady_section", wraps=serve.steady_section) as spy,
            ):
                run(recorded_trace(9, 2), TimedDriver(last_turn=1), mode)
            agent_of = spy.call_args.kwargs["agent_of"]
            sessions = spy.call_args.args[1]
            self.assertEqual(set(agent_of), set(sessions))
            self.assertEqual(set(agent_of.values()), {0, 1, 2})

    def test_a_recycled_replay_ends_when_no_request_succeeds_any_more(self):
        # A dead server fails each request at once and the agent draws the next play at once; eight failures in a row
        # end the run whatever their kind, since a server whose replies the client rejects is as dead to the run.
        class ShortReplies(FakeDriver):
            async def send(self, request, **kw):
                if len(self.sent) < 3:
                    return await super().send(request, **kw)
                self.sent.append(request)
                return RequestResult(success=False, e2el=0.01, error="2 of 4 tokens", error_kind="short_output")

        http_errors = FakeDriver(fail=lambda r: len(http_errors.sent) > 3)
        for driver, error in ((http_errors, "boom"), (ShortReplies(), "2 of 4 tokens")):
            with self.subTest(error=error):
                started = time.perf_counter()
                code, out = run(recorded_trace(5, 2), driver, ModeCfg(concurrency=4, warmup=0, duration_s=5.0))
                self.assertEqual(code, 1)
                self.assertIn("ABORT: 8 requests failed in a row across 4 agents; no request succeeds any more", out)
                self.assertIn(f"Last error: {error}", out)
                self.assertLess(time.perf_counter() - started, 2.0)  # not the 5 s deadline
                self.assertLessEqual(len(driver.sent), 3 + 8 + 4)  # the three that passed, the streak, little more

    def test_rows_carry_the_recorded_prompt_count_and_the_window_reports_served_over_it(self):
        # A trajectory turn keeps the count the recording reported in its metadata; the served count over it shows
        # tokenizer drift per request, and the serve line of a session run says it spans the whole run.
        trace, driver = recorded_trace(5, 2), TimedDriver(last_turn=1)
        for session in trace.sessions():
            for request in session:
                request.metadata = {"planned_total_context_tokens": 100}
        with (
            mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0),
            mock.patch.object(serve, "LATENCY_BIAS_LIMIT", 1.0),
        ):
            summary, out = run(trace, driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.08))
        self.assertTrue(all(r.recorded_input_tokens == 100 for r in summary.rows))
        self.assertEqual(jsonl_row(summary.rows[0])["recorded_input_tokens"], 100)
        ratio = summary.sections["steady"]["workload_mix"]["input_tokens_served_over_recorded"]
        self.assertEqual(ratio["p50"], summary.rows[0].input_tokens / 100)
        self.assertIn("window=whole_run", [line for line in out.splitlines() if line.startswith("SERVE_SUMMARY")][0])

    def test_a_loop_late_by_a_little_on_every_chunk_withholds_ttft(self):
        # Stalls under the 5 ms limit never enter the stall bound, yet each first chunk is read late by the mean lag.
        pairs = [(None, RequestResult(success=True, ttft=0.02, e2el=0.1, output_tokens=5)) for _ in range(10)]
        quiet = {"loop_lag_ms": {"50": 0.1, "99": 0.5, "max": 1.0, "mean": 0.1}}
        late = {"loop_lag_ms": {"50": 1.4, "99": 4.0, "max": 4.5, "mean": 1.4}}
        self.assertEqual(serve.client_stall_reasons(pairs, quiet), [])
        self.assertIn(
            "late by 1.40 ms on average, over 1% of TTFT p50 20.0 ms", serve.client_stall_reasons(pairs, late)[0]
        )
        steady = {"start_s": 0.0, "end_s": 10.0, "ttft_ms": {"n": 10, 50: 20.0, 90: 25.0, 99: 30.0}}
        serve.withhold_on_client_lag(steady, [(t, 0.0014) for t in range(10)])
        self.assertIsNone(steady["ttft_ms"])
        self.assertIn("1.40 ms on average in the window", steady["withheld"]["ttft_ms"])

    def test_weights_revision_is_the_cached_snapshot_or_the_local_files_hash_and_a_none_says_why(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(serve.weights_revision(td)[0], None)
            self.assertIn("has neither config.json nor model.safetensors.index.json", serve.weights_revision(td)[1])
            (Path(td) / "config.json").write_text("{}")
            (Path(td) / "model.safetensors.index.json").write_text('{"weight_map": {}}')
            want = hashlib.sha256(b'config.json\0{}model.safetensors.index.json\0{"weight_map": {}}').hexdigest()
            self.assertEqual(serve.weights_revision(td), (f"sha256:{want[:16]}", None))
        snapshot = "/hf/hub/models--a--b/snapshots/dba1be0"
        with mock.patch.object(serve, "snapshot_download", return_value=snapshot) as download:
            self.assertEqual(serve.weights_revision("a/b", "v2", "/hf"), ("dba1be0", None))
        download.assert_called_once_with("a/b", revision="v2", cache_dir="/hf/hub", local_files_only=True)
        with mock.patch.object(serve, "snapshot_download", side_effect=serve.LocalEntryNotFoundError("no")):
            self.assertEqual(
                serve.weights_revision("a/b", "v2", "/hf"), (None, "a/b@v2 is not in the Hugging Face cache /hf/hub")
            )

    def test_a_local_dirs_revision_names_each_weight_file_and_its_size(self):
        # One config.json, no shard index: a single-file checkpoint exported at another precision, or a copy cut short.
        revisions = []
        for shards in ({"model.safetensors": 16}, {"model.safetensors": 8}, {"model.bin": 16}, {}):
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "config.json").write_text("{}")
                (Path(td) / "tokenizer.json").write_text("{}")
                for name, size in shards.items():
                    (Path(td) / name).write_bytes(b"\0" * size)
                revisions.append(serve.weights_revision(td)[0])
        self.assertEqual(len(set(revisions)), 4, revisions)
        # Only names and sizes are read, not the weights: two checkpoints of one shape hash alike.
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.json").write_text("{}")
            (Path(td) / "tokenizer.json").write_text('{"other": 1}')
            (Path(td) / "model.safetensors").write_bytes(b"\1" * 16)
            self.assertEqual(serve.weights_revision(td)[0], revisions[0])

    def test_a_local_dirs_weight_files_are_framed_apart_and_include_every_shard_its_index_names(self):
        def revision(sizes, weight_map=None):
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "config.json").write_text("{}")
                if weight_map is not None:
                    (Path(td) / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
                for name, size in sizes.items():
                    (Path(td) / name).parent.mkdir(parents=True, exist_ok=True)
                    (Path(td) / name).write_bytes(b"\0" * size)
                return serve.weights_revision(td)[0]

        # The same characters in a row, cut between name and size elsewhere: two different checkpoints.
        self.assertNotEqual(
            revision({"0-first.safetensors": 160, "8second.safetensors": 168}),
            revision({"0-first.safetensors": 1608, "second.safetensors": 168}),
        )
        # A shard the index keeps in a subdir counts as one at the top does: by its path and size, or as missing.
        nested = {"w": "weights/model.safetensors"}
        kept = revision({"weights/model.safetensors": 160}, nested)
        self.assertEqual(revision({"weights/model.safetensors": 160}, nested), kept)
        self.assertNotEqual(revision({"weights/model.safetensors": 168}, nested), kept)
        self.assertNotEqual(revision({}, nested), kept)
        # One JSON list of [path, size] after the two files, a shard both at the top and in the index listed once.
        index = {"a": "model.safetensors", "b": "./model.safetensors"}
        want = hashlib.sha256(
            b"config.json\0{}model.safetensors.index.json\0"
            + json.dumps({"weight_map": index}).encode()
            + b'[["model.safetensors", 16]]'
        ).hexdigest()
        self.assertEqual(revision({"model.safetensors": 16}, index), f"sha256:{want[:16]}")

    def test_run_json_carries_the_trace_and_its_sample(self):
        with tempfile.TemporaryDirectory() as td:
            run(session_trace(3, 2), FakeDriver(), ModeCfg(concurrency=2, warmup=0), results_dir=td)
            section = json.loads((Path(td) / "run.json").read_text())["summary"]["trace"]
        self.assertEqual((section["path"], section["sample"]), ("s.jsonl", []))

    def test_a_session_run_records_client_health(self):
        summary, out = run(session_trace(4, 2), FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertGreater(summary.sections["client"]["loop_lag_samples"], -1)
        self.assertIn("Client: event loop late by", out)

    def test_a_short_reply_is_a_failed_turn_under_exact_output_length(self):
        # Session 1's second turn comes back one token long: the turn fails and the session stops there, so its
        # last turn is never sent.
        with tempfile.TemporaryDirectory() as td:
            summary, out = run(
                session_trace(),
                FakeDriver(short={(1, 1): 1}),
                ModeCfg(concurrency=2, warmup=0, exact_output_length=True, min_success_rate=0.0),
                results_dir=td,
            )
            rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
        bad = [r for r in rows if not r["success"]]
        self.assertEqual(
            [(r["session_id"], r["turn_index"], r["error"]) for r in bad], [(1, 1, "1 output tokens, 2 planned")]
        )
        self.assertEqual(summary.status, "partial")
        self.assertEqual(summary.sections["workload"]["turns_not_sent"], [{"session": 1, "turn": 2}])
        self.assertNotIn("WORKLOAD_MISMATCH", out)

    def test_replies_feed_later_turns(self):
        driver = FakeDriver()
        summary, _ = run(session_trace(), driver, ModeCfg(concurrency=2, warmup=0))
        last_turn = next(m for m, _, _ in driver.sent if m[-1]["content"] == "s0t2")
        self.assertEqual([m["content"] for m in last_turn if m["role"] == "assistant"], ["reply0", "reply1"])
        self.assertEqual([t.turn_index for t in summary.turns], [0, 1, 2])
        self.assertEqual(
            {(r.session_id, r.turn_index) for r in summary.rows}, {(s, t) for s in range(2) for t in range(3)}
        )

    def test_a_live_reply_run_asks_for_the_reply_text_and_splices_it(self):
        trace = session_trace(2, 3)
        summary, _ = run(trace, FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertEqual({r.generated_text for r in summary.rows}, {"reply0", "reply1", "reply2"})
        self.assertEqual(
            [[m["content"] for m in trace.replies[s]] for s in range(2)], [["reply0", "reply1", "reply2"]] * 2
        )

    def test_a_recorded_run_asks_for_no_reply_text_recycled_or_not(self):
        with mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
            for duration_s in (0.0, 0.05):
                with self.subTest(duration_s=duration_s):
                    mode = ModeCfg(concurrency=4, warmup=0, duration_s=duration_s)
                    summary, _ = run(recorded_trace(5, 2), TimedDriver(last_turn=1), mode)
                    self.assertGreaterEqual(len(summary.rows), 10)
                    self.assertEqual({r.generated_text for r in summary.rows}, {None})

    @staticmethod
    def tamper_on_first_send(trace, change):
        """A driver that, while session 0's first turn is out, changes session 0's second turn in place."""

        class Tamper(FakeDriver):
            async def send(self, request, **kw):
                if (request.session_id, request.turn) == (0, 0):
                    change(next(r for r in trace.requests() if (r.session_id, r.turn) == (0, 1)))
                return await super().send(request, **kw)

        return Tamper()

    def test_a_user_message_changed_after_the_freeze_fails_the_identity_gate(self):
        trace = session_trace()
        driver = self.tamper_on_first_send(trace, lambda r: r.messages[-1].update(content="tampered"))
        code, out = run(trace, driver, ModeCfg(concurrency=1, warmup=0))
        self.assertEqual(code, 3)
        self.assertIn("first_mismatch=0:1 (differs from the plan)", out)

    def test_every_row_carries_its_planned_and_sent_digest_so_identity_checks_row_by_row(self):
        trace = session_trace()
        driver = self.tamper_on_first_send(trace, lambda r: r.messages[-1].update(content="tampered"))
        with tempfile.TemporaryDirectory() as td:
            code, _ = run(trace, driver, ModeCfg(concurrency=1, warmup=0), results_dir=td)
            rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(code, 3)
        differ = sorted((r["session_id"], r["turn_index"]) for r in rows if r["planned_digest"] != r["sent_digest"])
        # The tampered message sits in session 0's second and third turns; the spliced replies differ nowhere.
        self.assertEqual(differ, [(0, 1), (0, 2)])
        self.assertTrue(all(len(r["sent_digest"]) == 64 for r in rows))

    def test_a_recorded_assistant_turn_changed_under_live_replies_fails_the_identity_gate(self):
        # Only the placeholders the run splices are left out of the digest; a recorded assistant turn is hashed.
        trace = recorded_trace(2, 3)
        trace.live_replies = True
        driver = self.tamper_on_first_send(trace, lambda r: r.messages[1].update(content="rewritten"))
        code, out = run(trace, driver, ModeCfg(concurrency=1, warmup=0))
        self.assertEqual(code, 3)
        self.assertIn("first_mismatch=0:1 (differs from the plan)", out)

    def test_an_engine_reply_spliced_into_a_placeholder_passes_the_identity_gate(self):
        driver = FakeDriver()
        summary, _ = run(session_trace(), driver, ModeCfg(concurrency=1, warmup=0))
        second = next(m for m, _, _ in driver.sent if m[-1]["content"] == "s0t1")
        self.assertEqual(second[1], {"role": "assistant", "content": "reply0"})  # the plan froze it empty
        w = summary.sections["workload"]
        self.assertEqual((w["match"], w["n"], w["of"]), (True, 6, 6))
        self.assertNotIn("first_mismatch", w)

    def test_a_failed_turn_ends_its_session_and_the_run_is_partial(self):
        # Two sessions of three turns; session 1's second turn fails, so its third is never sent.
        trace = session_trace()
        with tempfile.TemporaryDirectory() as td:
            summary, out = run(
                trace,
                FakeDriver(fail=lambda r: (r.session_id, r.turn) == (1, 1)),
                ModeCfg(warmup=0, min_success_rate=0.5),
                results_dir=td,
            )
            run_json = json.loads((Path(td) / "run.json").read_text())
            rows = (Path(td) / "requests.jsonl").read_text().splitlines()
        # The failed turn and the turn it left unsent: two failed requests, each kind counted.
        self.assertEqual(
            run_json["run_status"],
            {"status": "partial", "reason": "2 failed (http_error=1, not_sent=1)"},
        )
        s = run_json["summary"]
        self.assertEqual((s["failed_requests"], s["error_kinds"]), (2, {"http_error": 1, "not_sent": 1}))
        w = run_json["summary"]["workload"]
        self.assertEqual((w["match"], w["n"], w["of"]), (True, 5, 6))
        self.assertEqual(w["turns_not_sent"], [{"session": 1, "turn": 2}])
        # What runs compare on is the whole plan, failure or not: the same as a fresh trace's.
        self.assertEqual(w["plan_hash"], freeze(session_trace()).plan_hash)
        self.assertEqual(len(rows), 5)
        self.assertIn("match=1 n=5/6 not_sent=1", out)
        self.assertNotIn("WORKLOAD_MISMATCH", out)
        # A failed turn withholds every latency figure, the per-turn table's too.
        self.assertIsNone(run_json["summary"]["per_turn"][0]["median_ttft_ms"])
        self.assertIn("2 requests failed or went unsent", run_json["summary"]["withheld"]["latency_percentiles"])
        self.assertIn("  withheld    withheld    withheld    withheld", out)

    def test_the_serve_section_divides_by_the_same_span_as_the_whole_run_rates(self):
        summary, _ = run(session_trace(4, 2), TimedDriver(last_turn=1), ModeCfg(concurrency=2, warmup=0))
        core, serve_section = summary.core, summary.sections["serve"]
        self.assertEqual(core.measured_window, "first send to last completion")
        self.assertAlmostEqual(serve_section["tok_s"], core.total_output_tokens / core.measured_window_s)

    def test_a_run_with_a_failed_request_has_no_steady_window(self):
        # 12 sessions through 3 agents give a valid window; one failed turn ends its session early and voids it.
        mode = ModeCfg(concurrency=3, warmup=0, min_success_rate=0.5)
        clean, _ = run(session_trace(12, 3), TimedDriver(), mode)
        self.assertTrue(clean.sections["steady"]["valid"], clean.sections["steady"])

        class Failing(TimedDriver):
            async def send(self, request, **kw):
                result = await super().send(request, **kw)
                if (request.session_id, request.turn) == (6, 1):
                    result.success, result.error, result.error_kind = False, "boom", "http_error"
                return result

        failed, out = run(session_trace(12, 3), Failing(), mode)
        steady = failed.sections["steady"]
        self.assertEqual((steady["valid"], steady["agents"]), (False, 3))
        self.assertEqual(steady["reason"], "2 requests failed or went unsent; the rest leave out the slowest")
        self.assertNotIn("output_token_throughput", steady)
        self.assertIn("Steady window: none (2 requests failed or went unsent", out)

    def test_turns_a_failed_turn_left_unsent_count_against_the_success_rate(self):
        # 4 of 5 sent turns succeed (80%), but 4 of the 6 planned (67%): under a 75% floor the run aborts.
        with tempfile.TemporaryDirectory() as td:
            code, out = run(
                session_trace(),
                FakeDriver(fail=lambda r: (r.session_id, r.turn) == (1, 1)),
                ModeCfg(warmup=0, min_success_rate=0.75),
                results_dir=td,
            )
        self.assertEqual(code, 1)
        self.assertIn("ABORT: Success rate 66.7% below minimum 75% (4/6); failures: http_error=1, not_sent=1", out)

    def test_a_failed_turn_ends_its_play_in_a_recycled_replay(self):
        driver = TimedDriver(last_turn=1)
        driver.fail = lambda r: (r.session_id, r.turn) == ("2#0", 0)
        summary, out = run(
            recorded_trace(5, 2), driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.15, min_success_rate=0.5)
        )
        w = summary.sections["workload"]
        self.assertTrue(w["match"])
        self.assertEqual(w["turns_not_sent"], [{"session": "2#0", "turn": 1}])
        self.assertEqual((w["n"], w["of"]), (len(summary.rows), len(summary.rows) + 1))
        self.assertEqual(summary.status, "partial")
        self.assertNotIn("WORKLOAD_MISMATCH", out)

    def test_interleaved_barrier_skips_dead_sessions(self):
        trace = session_trace()
        trace.pacing = TurnPacing("interleaved")
        summary, out = run(
            trace, FakeDriver(fail=lambda r: (r.session_id, r.turn) == (0, 0)), ModeCfg(warmup=0, min_success_rate=0.0)
        )
        self.assertIn("Turn 2/3: dispatching 1 requests...", out)
        not_sent = summary.sections["workload"]["turns_not_sent"]
        self.assertEqual(not_sent, [{"session": 0, "turn": 1}, {"session": 0, "turn": 2}])
        self.assertEqual(summary.status, "partial")


class TokenDriver(FakeDriver):
    async def send(self, request, **kw):
        result = await super().send(request, **kw)
        ref = request.output_token_ids or []
        result.generated_token_ids = [t if i != 2 else -1 for i, t in enumerate(ref)]
        return result


def run_sections(trace, driver, mode, workload=serve.DEFAULT_WORKLOAD):
    writer = RunWriter(None, config(mode))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            summary = serve.run(trace, driver, mode, writer, workload)
        except RunStopped as e:
            return e.code, out.getvalue()
    return summary, out.getvalue()


PCT = {"p50": 10.04, "p90": 20.0, "p95": 30.0, "p99": 40.06}


def tail(out, tag):
    return [line for line in out.splitlines() if line.startswith(tag)]


class LineFormats(unittest.TestCase):
    def test_every_line(self):
        summary = {
            "workload": {"plan_hash": "pp", "expected": "aa", "executed_hash": "aa", "match": True, "n": 4, "of": 4},
            "serve": {"n": 4, "ttft_ms": PCT, "tpot_ms": PCT, "req_s": 2.5, "tok_s": 99.95},
            "sla": {
                "verdict": "FAIL",
                "bound": ["ttft_p99"],
                "ttft_p99": 40.06,
                "tpot_p99": 40.06,
                "rate_req_s": 2.5,
                "sla_ttft_ms": 30.0,
                "sla_tpot_ms": None,
            },
            "burst": {"peak_ttft_p99": 40.06, "recovery_s": None, "target_ms": 30.0},
            "spec_decode": {"spec": "measured", "accept_len": 2.0, "accept_rate": 0.5, "n": 4},
        }
        self.assertEqual(
            summary_tag_lines(summary),
            [
                "WORKLOAD_CHECK plan=pp expected=aa executed=aa match=1 n=4/4",
                (
                    "SERVE_SUMMARY n=4 ttft_ms_p50=10.0 ttft_ms_p90=20.0 ttft_ms_p95=30.0 ttft_ms_p99=40.1 "
                    "tpot_ms_p50=10.040 tpot_ms_p90=20.000 tpot_ms_p95=30.000 tpot_ms_p99=40.060 "
                    "req_s=2.500 tok_s=100.0"
                ),
                ("SLA_SUMMARY verdict=FAIL bound=ttft_p99 ttft_p99=40.1/30.0 tpot_p99=40.060/- rate_req_s=2.500"),
                "BURST_SUMMARY peak_ttft_p99=40.1 recovery_s=na target_ms=30.0",
                "SPEC_DECODE_SUMMARY spec=measured accept_len=2.00 accept_rate=0.500 n=4",
            ],
        )

    def test_sla_summary_without_tpot_samples_prints_a_dash(self):
        sla = {
            "verdict": "PASS",
            "bound": [],
            "ttft_p99": 5.0,
            "tpot_p99": None,
            "rate_req_s": 1.0,
            "sla_ttft_ms": 30.0,
            "sla_tpot_ms": 10.0,
        }
        self.assertEqual(
            summary_tag_lines({"sla": sla}),
            ["SLA_SUMMARY verdict=PASS bound=none ttft_p99=5.0/30.0 tpot_p99=-/10.0 rate_req_s=1.000"],
        )
        records = [{"ttft_ms": 5.0, "index": 0, "out_tokens": 1, "arrival_s": 0.0, "tpot_ms": None}]
        with mock.patch.object(serve, "serve_records", return_value=records):
            sections = serve.summary_sections([], 1.0, ModeCfg(sla_ttft_ms=30.0, sla_tpot_ms=10.0))
        self.assertIsNone(sections["sla"]["tpot_p99"])

    def test_off_and_void_and_goodput(self):
        self.assertEqual(
            summary_tag_lines(
                {
                    "serve": {"n": 1, "ttft_ms": PCT, "tpot_ms": None, "req_s": 1.0, "tok_s": 1.0},
                    "spec_decode": {"spec": "off"},
                }
            ),
            [
                (
                    "SERVE_SUMMARY n=1 ttft_ms_p50=10.0 ttft_ms_p90=20.0 ttft_ms_p95=30.0 ttft_ms_p99=40.1 "
                    "tpot_ms_p50=- req_s=1.000 tok_s=1.0"
                ),
                "SPEC_DECODE_SUMMARY spec=off note=needs-real-text-trace",
            ],
        )
        bad = {
            "plan_hash": "pp",
            "expected": "aa",
            "executed_hash": "bb",
            "match": False,
            "n": 3,
            "of": 4,
            "first_mismatch": {"session": 1, "turn": 2, "reason": "differs from the plan"},
        }
        self.assertEqual(
            summary_tag_lines({"workload": bad})[1],
            "WORKLOAD_MISMATCH replayed workload differs from the trace; comparison is void",
        )
        g = {"max_req_s": None, "speed": None, "fail_bound": [], "iterations": 1}
        self.assertEqual(
            summary_tag_lines({"workload": bad, "goodput": g}),
            [
                "WORKLOAD_CHECK plan=pp expected=aa executed=bb match=0 n=3/4 first_mismatch=1:2 (differs from the plan)",
                "WORKLOAD_MISMATCH replayed workload differs from the trace; sweep is void",
            ],
        )
        self.assertEqual(
            summary_tag_lines({"goodput": {**g, "fail_bound": ["ttft_p99"]}}),
            [("GOODPUT_SUMMARY max_req_s=none bound=ttft_p99 iterations=1 note=no-passing-speed-within-budget")],
        )
        self.assertEqual(
            summary_tag_lines({"goodput": {"max_req_s": 3.21, "speed": 2.0, "fail_bound": [], "iterations": 6}}),
            ["GOODPUT_SUMMARY max_req_s=3.210 speed=2 bound=none-within-range iterations=6"],
        )


class Sections(unittest.TestCase):
    def test_spec_decode_summary_scores_the_reference_reply(self):
        trace = RealTrace(
            [Request([1], 1, order=i, output_length=4, output_token_ids=[5, 6, 7, 8]) for i in range(3)], "t", "jsonl"
        )
        summary, out = run_sections(trace, TokenDriver(), ModeCfg(warmup=0, concurrency=3))
        self.assertEqual({r.accepted_tokens for r in summary.rows}, {2})
        self.assertEqual(
            tail(out, "SPEC_DECODE_SUMMARY"),
            ["SPEC_DECODE_SUMMARY spec=measured accept_len=2.00 accept_rate=0.500 n=3"],
        )

    def test_no_tokens_from_the_driver_means_spec_off(self):
        summary, out = run_sections(single_trace(3), FakeDriver(), ModeCfg(warmup=0, concurrency=3))
        self.assertEqual(summary.sections["spec_decode"], {"spec": "off"})
        self.assertEqual(tail(out, "SPEC_DECODE_SUMMARY"), ["SPEC_DECODE_SUMMARY spec=off note=needs-real-text-trace"])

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
            summary, out = run_sections(single_trace(3), driver, ModeCfg(warmup=0, concurrency=3))
        self.assertEqual(
            summary.sections["spec_decode"],
            {
                "spec": "measured",
                "source": "server_metrics",
                "accepted_tokens": 90,
                "draft_tokens": 180,
                "drafts": 60,
                "accept_rate": 0.5,
                "accept_len": 2.5,
                "n": 60,
            },
        )
        self.assertEqual(
            tail(out, "SPEC_DECODE_SUMMARY"),
            [
                "SPEC_DECODE_SUMMARY spec=measured source=server_metrics accept_len=2.50 accept_rate=0.500 "
                "drafts=60 draft_tokens=180 accepted_tokens=90"
            ],
        )

    def test_sglang_spec_decoding_is_withheld_for_want_of_run_totals(self):
        scrapes = iter([0, 40, 40, 40])

        def metrics():
            return f'sglang:spec_verify_calls_total{{model_name="m"}} {next(scrapes)}\n'

        with helpers.serve(metrics) as (endpoint, _):
            ran = HttpDriver("completions", "sglang", url=endpoint + "/v1/completions", model="m")
            summary, out = run_sections(single_trace(3), ran, ModeCfg(warmup=0, concurrency=3))
            idle = HttpDriver("completions", "sglang", url=endpoint + "/v1/completions", model="m")
            idle_summary, _ = run_sections(single_trace(3), idle, ModeCfg(warmup=0, concurrency=3))
        self.assertEqual(summary.sections["spec_decode"], {"spec": "withheld", "why": SPEC_NOT_TOTALLED})
        self.assertEqual(
            tail(out, "SPEC_DECODE_SUMMARY"), [f"SPEC_DECODE_SUMMARY spec=withheld why={SPEC_NOT_TOTALLED!r}"]
        )
        self.assertEqual(idle_summary.sections["spec_decode"], {"spec": "off"})

    def test_http_without_spec_counters_is_spec_off(self):
        with helpers.serve() as (endpoint, _):
            driver = HttpDriver("completions", url=endpoint + "/v1/completions", model="m")
            summary, _ = run_sections(single_trace(3), driver, ModeCfg(warmup=0, concurrency=3))
        self.assertEqual(summary.sections["spec_decode"], {"spec": "off"})

    def test_a_failed_metrics_scrape_reads_as_no_counters(self):
        driver = HttpDriver("completions", url="http://127.0.0.1:1/v1/completions", model="m")
        body = mock.MagicMock(**{"__enter__.return_value.read.return_value": b"\xff\xfe"})
        for name, effect in (
            ("refused", ConnectionRefusedError()),
            ("bad status", http.client.BadStatusLine("x")),
            ("not text", None),
        ):
            with (
                self.subTest(name),
                mock.patch("quettabench.engines.launcher.urlopen", side_effect=effect, return_value=body),
            ):
                self.assertIsNone(driver.spec_decode_counters())

    def test_sla_and_burst_follow_the_mode(self):
        summary, out = run_sections(
            single_trace(4), FakeDriver(), ModeCfg(warmup=0, concurrency=4, sla_ttft_ms=0.5, sla_tpot_ms=100)
        )
        self.assertEqual(summary.sections["sla"]["bound"], ["ttft_p99"])
        self.assertEqual(summary.sections["serve"]["ttft_ms"]["p99"], 1.0)
        self.assertTrue(tail(out, "SLA_SUMMARY verdict=FAIL bound=ttft_p99 ttft_p99=1.0/0.5"))
        self.assertTrue(tail(out, "BURST_SUMMARY peak_ttft_p99=1.0 recovery_s=na target_ms=0.5"))
        doc = summary.to_dict()
        self.assertEqual([doc[k]["percentile_method"] for k in ("serve", "sla", "burst")], ["linear"] * 3)
        self.assertEqual(doc["percentile_method"], "linear")
        summary, out = run_sections(single_trace(4), FakeDriver(), ModeCfg(warmup=0, concurrency=4))
        self.assertNotIn("sla", summary.sections)
        self.assertFalse(tail(out, "SLA_SUMMARY") or tail(out, "BURST_SUMMARY"))


class GoodputSweep(unittest.TestCase):
    def test_every_sweep_probe_records_its_own_ttft_activity(self):
        previous = self.fake_measure([])

        async def timed(*args, **kwargs):
            out = await previous(*args, **kwargs)
            for i, r in enumerate(out.results):
                r.request_index, r.completed_at_s = i, i * 0.1 + 1.0
            return out

        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=450.0, goodput_sweep=True, ttft_idle_s=12)
        with mock.patch.object(serve, "measure", timed):
            summary, _ = run_sections(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        for probe in summary.sections["goodput"]["probes"]:
            activity = probe["ttft_activity"]
            self.assertEqual(activity["idle_s"], 12)
            self.assertEqual(activity["warm_only_ttft_ms"]["n"], 3)
            self.assertEqual([(p["request_index"], p["phase"]) for p in activity["separated"]], [(0, "first_observed")])
            self.assertAlmostEqual(activity["first_observed_ttft_ms"][50], probe["speed"] * 100)

    """100 ms per unit of speed against a 450 ms bound."""

    def fake_measure(self, speeds):
        async def measure(trace, driver, mode, emit, workload, request_id, plan=None):
            speeds.append(workload.speed)
            pairs = []
            for i, q in enumerate(trace.requests()):
                r = RequestResult(
                    success=True,
                    ttft=0.1 * workload.speed,
                    e2el=1.0,
                    output_tokens=3,
                    input_tokens=1,
                    usage_reported=True,
                    scheduled_at_s=i * 0.1,
                    semaphore_acquired_at_s=i * 0.1,
                )
                emit(q, r)
                pairs.append((q, r))
            executed = {i: sent_digest(q) for i, q in enumerate(trace.requests())}
            return serve.Measurement([r for _, r in pairs], None, pairs, 1.0 / workload.speed, None, executed=executed)

        return measure

    def test_bisects_to_the_boundary_within_six_probes(self):
        speeds = []
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=450.0, goodput_sweep=True)
        with mock.patch.object(serve, "measure", self.fake_measure(speeds)):
            summary, out = run_sections(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        g = summary.sections["goodput"]
        self.assertLessEqual(len(speeds), 6)
        self.assertEqual(len(tail(out, "GOODPUT_PROBE")), len(speeds))
        self.assertTrue(4.0 <= g["speed"] < 4.5, speeds)
        self.assertEqual(g["fail_bound"], ["ttft_p99"])
        self.assertEqual(
            tail(out, "GOODPUT_SUMMARY"),
            [
                (
                    f"GOODPUT_SUMMARY max_req_s={g['max_req_s']:.3f} speed={g['speed']:g} bound=ttft_p99 "
                    f"iterations={len(speeds)}"
                )
            ],
        )
        self.assertFalse(tail(out, "SERVE_SUMMARY"))

    def test_an_sla_run_with_a_failed_request_fails_and_reads_no_p99(self):
        mode = ModeCfg(concurrency=2, warmup=0, min_success_rate=0.5, sla_ttft_ms=1e6)
        summary, out = run(single_trace(8), FakeDriver(fail=lambda r: r.order == 0), mode)
        sla = summary.sections["sla"]
        self.assertEqual((sla["verdict"], sla["bound"], sla["failed_requests"]), ("FAIL", ["failed_requests"], 1))
        self.assertIsNone(sla["ttft_p99"])
        self.assertIn("SLA_SUMMARY verdict=FAIL bound=failed_requests ttft_p99=-/1000000.0", out)

    def test_the_sweep_returns_the_best_probes_requests_not_the_last_ones(self):
        speeds = []
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=450.0, goodput_sweep=True)
        with mock.patch.object(serve, "measure", self.fake_measure(speeds)):
            summary, _ = run_sections(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        best = summary.sections["goodput"]["speed"]
        self.assertNotEqual(speeds[-1], best)  # the bisection ended on another probe
        self.assertAlmostEqual(summary.core.duration_s, 1.0 / best)  # the fake run lasts 1 / speed

    def test_a_probe_with_a_failed_request_fails_whatever_its_survivors_p99(self):
        failing = self.fake_measure([])

        async def one_failure(trace, driver, mode, emit, workload, request_id, plan=None):
            out = await failing(trace, driver, mode, emit, workload, request_id)
            out.pairs[0][1].success = False
            return out

        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=1e6, goodput_sweep=True, min_success_rate=0.5)
        with mock.patch.object(serve, "measure", one_failure):
            code, out = run_sections(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        self.assertEqual(code, 1)
        self.assertIn("GOODPUT_PROBE speed=1 verdict=FAIL bound=failed_requests", out)

    def test_no_passing_speed_exits_1(self):
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=1.0, goodput_sweep=True)
        with mock.patch.object(serve, "measure", self.fake_measure([])):
            code, out = run_sections(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
        self.assertEqual(code, 1)
        self.assertIn("note=no-passing-speed-within-budget", out)


def grid_run(*sets):
    with tempfile.TemporaryDirectory() as td:
        run = run_grid_cli(grid_argv("llama", *sets, "--results-dir", td), {})
        doc = json.loads((Path(td) / "llama" / "run.json").read_text())
        rows = [json.loads(line) for line in (Path(td) / "llama" / "requests.jsonl").read_text().splitlines()]
    return run, doc, rows


class GridRunFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli, cls.doc, cls.rows = grid_run()

    def test_steps_are_the_result_lines(self):
        results = [line for line in self.cli["stdout"] if line.startswith("RESULT")]
        self.assertEqual(len(self.doc["steps"]), len(results))
        for s, line in zip(self.doc["steps"], results):
            self.assertIn(
                f"ctx={s['ctx']} bs={s['bs']} ms_per_step={s['ms_per_step']:.3f} ms_at_eval={s['ms_at_eval']:.3f}", line
            )
            self.assertIn(f"r2={s['r2']:.5f}", line)
        self.assertEqual(self.doc["run_status"], {"status": "ok", "reason": None})
        self.assertTrue(self.doc["summary"]["grid"]["done"])

    def test_rows_cover_every_batch(self):
        batches = {}
        for r in self.rows:
            c = r["cell"]
            key = (c["ctx"], c["bs"], c["step_point"], c["phase"], c["attempt"])
            batches.setdefault(key, []).append(r)
        self.assertEqual(len(batches), self.cli["generate_calls"] - 1)
        for (ctx, bs, step, phase, _), rows in batches.items():
            self.assertEqual(len(rows), bs)
            self.assertEqual(len({r["batch_wall_s"] for r in rows}), 1)
            self.assertEqual({r["output_tokens"] for r in rows}, {step})
            self.assertEqual(all(r.get("excluded_from_summary", False) for r in rows), phase != "fit")

    def test_dump_tokens_writes_text_rows(self):
        _, _, rows = grid_run("--set", "mode.grid=smoke", "--set", "mode.return_outputs=text")
        text = [r for r in rows if r["cell"]["phase"] == "text"]
        self.assertTrue(text)
        self.assertEqual({r["cell"]["step_point"] for r in text}, {64})
        self.assertEqual(text[0]["token_ids"], list(range(64)))


class GridKvPlan(unittest.TestCase):
    def test_a_grid_plans_its_kv_skips_within_the_pool_kv_cache_tokens_sets(self):
        # A matched grid's server holds kv_cache_tokens, whatever gpu_util of its memory would: a cell planned past
        # that pool preempts inside the timed step.
        engine = EngineCfg(tp=1, gpu_util=0.9, weights_gib=15, kv_cache_tokens=100_000)
        h200 = 143771 * 2**20
        free_gib, tokens = serve.capacity(engine, h200, 131072)
        self.assertEqual(tokens, 100_000)
        self.assertGreater(serve.capacity(dataclasses.replace(engine, kv_cache_tokens=None), h200, 131072)[1], 800_000)
        self.assertEqual(free_gib, serve.capacity(dataclasses.replace(engine, kv_cache_tokens=None), h200, 131072)[0])

    def test_an_fp8_kv_cache_plans_twice_the_tokens_of_a_16_bit_one(self):
        # Llama 3.1 8B holds 128 KiB a token at its 16-bit dtype and 64 KiB in fp8: on an H200 at gpu_util 0.9 beside
        # 15 GiB of weights, 871,311 tokens against 1,742,622, the cells a grid keeps moving with them.
        h200 = 143771 * 2**20
        engine = EngineCfg(tp=1, gpu_util=0.9, weights_gib=15)
        self.assertEqual(
            (serve.capacity(engine, h200, 131072)[1], serve.capacity(engine, h200, 65536)[1]), (871311, 1742622)
        )
        auto = grid_run()[1]["summary"]["grid"]["capacity"]
        fp8 = grid_run("--set", "engine.kv_cache_dtype=fp8")[1]["summary"]["grid"]["capacity"]
        self.assertEqual((auto["kv_bytes_per_token"], fp8["kv_bytes_per_token"]), (131072, 65536))
        self.assertEqual(fp8["free_gib"], auto["free_gib"])
        self.assertEqual(fp8["kv_tokens"], int(fp8["free_gib"] * 2**30 / 65536))
        self.assertIn(fp8["kv_tokens"] - 2 * auto["kv_tokens"], (0, 1))

    def test_an_auto_kv_cache_on_an_fp8_kv_checkpoint_is_reported_and_planned_as_fp8(self):
        # vLLM's auto takes a modelopt checkpoint's FP8 KV (utils/torch_utils.py:463-536), so the grid reports and
        # plans it as an explicit fp8 run does, at 64 KiB a token, not as 16-bit at twice that.
        quant = {"quant_method": "modelopt", "quantization": {"kv_cache_quant_algo": "FP8"}}
        grids = {}
        with tempfile.TemporaryDirectory() as td:
            for kv in ("auto", "fp8"):
                argv = grid_argv("llama", "--set", f"engine.kv_cache_dtype={kv}", "--set", f"run_name=kv-{kv}")
                run_grid_cli(
                    [*argv, "--results-dir", td], {}, model_config={**DENSE_CONFIG, "quantization_config": quant}
                )
                grids[kv] = json.loads(Path(td, f"kv-{kv}", "run.json").read_text())["summary"]["grid"]
        self.assertEqual((grids["auto"]["kv"], grids["fp8"]["kv"]), ("fp8", "fp8"))
        self.assertEqual(grids["auto"]["capacity"], grids["fp8"]["capacity"])
        self.assertEqual(grids["auto"]["capacity"]["kv_bytes_per_token"], 65536)

    def test_the_grid_plan_and_the_matched_pool_check_read_one_room_rule(self):
        # The grid plans within its tp GPUs, a reserve held back on each; the pool check is a lower bound, with none.
        h200 = 143771 * 2**20
        engine = EngineCfg(tp=2, gpu_util=0.9, weights_gib=15)
        per_gpu = h200 / 2**30 * 0.9
        self.assertEqual(serve.capacity(engine, h200, 131072)[0], serve.kv_room_gib(engine, h200, 2))
        self.assertAlmostEqual(serve.kv_room_gib(engine, h200, 2), 2 * (per_gpu - serve.RESERVE_GIB) - 15)
        self.assertAlmostEqual(serve.kv_room_gib(engine, h200, 2, reserve_gib=0), 2 * per_gpu - 15)


class ModelConfig(unittest.TestCase):
    def test_a_repo_id_reads_its_cached_snapshot(self):
        with tempfile.TemporaryDirectory() as cache:
            repo = Path(cache, "models--org--toy")
            snap = repo / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text("abc123")
            (snap / "config.json").write_text(json.dumps(DENSE_CONFIG))
            with mock.patch("huggingface_hub.constants.HF_HUB_CACHE", cache):
                self.assertEqual(serve.resolve_kv_bytes_per_token(EngineCfg(model="org/toy")), 131072)
                with self.assertRaisesRegex(ConfigError, "huggingface-cli download org/missing"):
                    serve.resolve_kv_bytes_per_token(EngineCfg(model="org/missing"))

    def test_a_local_dir_reads_its_config(self):
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text(json.dumps(DENSE_CONFIG))
            self.assertEqual(serve.resolve_kv_bytes_per_token(EngineCfg(model=model)), 131072)
            # An fp8 cache holds a byte an element.
            self.assertEqual(serve.resolve_kv_bytes_per_token(EngineCfg(model=model, kv_cache_dtype="fp8")), 65536)


class ServerStall(unittest.TestCase):
    """A server that stops sending with its streams still open, against one that is slow but still sending."""

    def driver(self, chunks, gap_s, hang):
        """Each request gets chunks text lines gap_s apart, then either hangs or ends with usage and [DONE]; self.posts
        counts the requests the server got."""
        release = threading.Event()
        posts = self.posts = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                posts.append(self.path)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _ in range(chunks):
                    self.wfile.write(b'data: {"choices": [{"text": "t"}]}\n\n')
                    self.wfile.flush()
                    time.sleep(gap_s)
                if hang:
                    release.wait(30)
                    return
                usage = {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": chunks}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        url = f"http://127.0.0.1:{server.server_port}/v1/completions"
        return HttpDriver("completions", url=url, model="m", timeout=5)

    def test_a_run_that_stops_raises_its_reason_for_the_matrix_instead_of_exiting(self):
        """The stall, the deadline and a client error each end the run through RunWriter.stop, which raises
        RunStopped: a matrix records the point and runs the next one."""

        class SlowDriver(FakeDriver):
            async def send(self, request, **kw):
                await asyncio.sleep(0.4)
                return await super().send(request, **kw)

        stalled = self.driver(chunks=1, gap_s=0.0, hang=True)
        cases = (
            (single_trace(4), stalled, ModeCfg(concurrency=2, warmup=0, stall_abort_s=0.3), "failed"),
            (recorded_trace(5, 2), SlowDriver(), ModeCfg(concurrency=2, warmup=0, duration_s=0.2), "aborted"),
            (single_trace(6), ClientErrors.Buggy(bad_send=1), ModeCfg(concurrency=1, warmup=0), "aborted"),
        )
        for trace, driver, mode, status in cases:
            with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
                writer = RunWriter(td, config(mode))
                with self.subTest(status=status), self.assertRaises(RunStopped) as stop:
                    serve.run(trace, driver, mode, writer)
                recorded = json.loads((Path(td) / "run.json").read_text())["run_status"]
            self.assertEqual((stop.exception.status, stop.exception.code), (status, 1))
            self.assertEqual(recorded, {"status": status, "reason": str(stop.exception)})
            self.assertTrue(str(stop.exception).startswith("ABORT: "))

    def test_a_server_that_goes_quiet_ends_the_run_failed_naming_the_stall(self):
        driver = self.driver(chunks=1, gap_s=0.0, hang=True)
        mode = ModeCfg(concurrency=2, warmup=0, stall_abort_s=0.3)
        with tempfile.TemporaryDirectory() as td:
            started = time.perf_counter()
            code, out = run(single_trace(4), driver, mode, results_dir=td)
            took = time.perf_counter() - started
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]
        self.assertEqual(code, 1)
        self.assertLess(took, 3)  # the stall limit, not the 5 s request timeout
        self.assertEqual(status["status"], "failed")
        self.assertIn("ABORT: the server stalled: 2 requests in flight and nothing from it for", status["reason"])
        self.assertIn("(mode.stall_abort_s=0.3)", out)

    def test_a_recycled_run_on_a_quiet_server_stops_every_agent_at_the_stall(self):
        driver = self.driver(chunks=1, gap_s=0.0, hang=True)
        mode = ModeCfg(concurrency=2, warmup=0, duration_s=30.0, stall_abort_s=0.3)
        with tempfile.TemporaryDirectory() as td:
            started = time.perf_counter()
            code, _ = run(recorded_trace(5, 2), driver, mode, results_dir=td)
            took = time.perf_counter() - started
            rows = (Path(td) / "requests.jsonl").read_text().splitlines()
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]["status"]
        self.assertEqual((code, status), (1, "failed"))
        self.assertLess(took, 3)  # not the 30 s deadline
        self.assertEqual(rows, [])  # the cut requests are no rows
        self.assertEqual(len(self.posts), 2)  # one per agent: none sent anything after the stall

    def test_a_healthy_stream_with_gaps_just_under_the_limit_finishes(self):
        # Each gap is 70% of the limit and each reply spans three and a half limits: only a silence is a stall.
        driver = self.driver(chunks=5, gap_s=0.35, hang=False)
        summary, out = run(single_trace(2), driver, ModeCfg(concurrency=2, warmup=0, stall_abort_s=0.5))
        self.assertIsInstance(summary, serve.Summary, out)
        self.assertNotIn("stalled", out)
        self.assertEqual([r.success for r in summary.rows], [True, True])
        self.assertTrue(all(r.stream_closed_s > 1.5 for r in summary.rows))

    def test_a_slow_server_that_keeps_sending_is_no_stall(self):
        driver = self.driver(chunks=4, gap_s=0.1, hang=False)
        summary, out = run(single_trace(4), driver, ModeCfg(concurrency=2, warmup=0, stall_abort_s=0.25))
        # Each reply takes 0.4 s, over the limit, but a line arrives every 0.1 s.
        self.assertIsInstance(summary, serve.Summary, out)
        self.assertNotIn("stalled", out)
        self.assertEqual([r.success for r in summary.rows], [True] * 4)


class FirstPlaysPastTheDeadline(unittest.TestCase):
    def test_a_recycled_run_whose_first_plays_have_not_ended_stops_at_the_deadline(self):
        class SlowDriver(FakeDriver):
            async def send(self, request, **kw):
                await asyncio.sleep(0.4)
                return await super().send(request, **kw)

        mode = ModeCfg(concurrency=2, warmup=0, duration_s=0.2)
        with tempfile.TemporaryDirectory() as td:
            started = time.perf_counter()
            code, out = run(recorded_trace(5, 2), SlowDriver(), mode, results_dir=td)
            took = time.perf_counter() - started
            status = json.loads((Path(td) / "run.json").read_text())["run_status"]
        self.assertEqual(code, 1)
        self.assertLess(took, 0.6)  # the 0.2 s deadline, not the 0.8 s first plays' end
        self.assertEqual(status["status"], "aborted")
        self.assertIn("ABORT: 2 of 2 agents had not finished a first play at the 0.2 s deadline", status["reason"])


class ClientErrors(unittest.TestCase):
    """No server causes a client_error, so the first one stops the run instead of finishing it partial."""

    class Buggy(TimedDriver):
        def __init__(self, bad_send):
            super().__init__()
            self.bad_send = bad_send

        async def send(self, request, **kw):
            if len(self.sent) == self.bad_send:
                self.sent.append(request)
                return RequestResult(success=False, e2el=0.0, error="KeyError: 'choices'", error_kind="client_error")
            return await super().send(request, **kw)

    def test_the_first_client_error_aborts_the_run(self):
        for name, trace in (("single turn", single_trace(6)), ("sessions", recorded_trace(3, 2))):
            with self.subTest(name), tempfile.TemporaryDirectory() as td:
                driver = self.Buggy(bad_send=1)
                code, out = run(trace, driver, ModeCfg(concurrency=1, warmup=0), results_dir=td)
                status = json.loads((Path(td) / "run.json").read_text())["run_status"]
                rows = (Path(td) / "requests.jsonl").read_text().splitlines()
                self.assertEqual(code, 1)
                self.assertEqual(
                    status, {"status": "aborted", "reason": "ABORT: the client failed a request: KeyError: 'choices'"}
                )
                self.assertEqual((len(driver.sent), len(rows)), (2, 2))  # nothing sent after it; its row is kept

    def test_a_client_error_in_warmup_aborts_before_the_measured_pass(self):
        driver = self.Buggy(bad_send=0)
        code, out = run(single_trace(6), driver, ModeCfg(concurrency=1, warmup=2))
        self.assertEqual(code, 1)
        self.assertIn("ABORT: the client failed a request: KeyError: 'choices'", out)
        self.assertEqual(len(driver.sent), 2)


class GridRunOverHttp(unittest.TestCase):
    def test_smoke_grid_end_to_end(self):
        with tempfile.TemporaryDirectory() as td, helpers.serve() as (endpoint, posts):
            Path(td, "config.json").write_text(json.dumps(DENSE_CONFIG))
            (cfg,) = loader.load(
                RUNS / "llama.yaml",
                [
                    f"engine.model={td}",
                    "mode.grid=smoke",
                    "mode.fit_attempts=1",
                    "hardware.visible_devices=0",
                    "hardware.backend=cpu",
                    "hardware.link_profile=nvlink",
                ],
                env={},
            )
            handle = launcher.NoServer(Path(td) / "out", endpoint=endpoint)
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(launcher, "start", return_value=handle) as start,
                mock.patch.object(launcher, "accelerator", return_value=("FAKE-80GiB", 80 << 30)),
            ):
                runner.run_one(cfg, Path(td) / "out")
            doc = json.loads((Path(td) / "out" / "run.json").read_text())
        start.assert_called_once()
        (step,) = doc["steps"]
        self.assertEqual((step["ctx"], step["bs"], step["step_points"]), (100, 1, [60, 230, 400]))
        self.assertEqual(doc["run_status"]["status"], "ok")
        resets = [path for path, _ in posts if path == "/reset_prefix_cache"]
        self.assertEqual(len(resets), 1)
        sent = [b["max_tokens"] for path, b in posts if path == "/v1/completions"]
        self.assertEqual(sent, [20, 400, 60, 230, 400])


if __name__ == "__main__":
    unittest.main()
