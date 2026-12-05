"""serve.run end to end over a scripted driver: what single-turn, session and grid runs send, record and print."""

import asyncio
import collections
import dataclasses
import gc
import http.client
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from quettabench import runner
from quettabench.config import loader
from quettabench.config.schema import ConfigError, EngineCfg, ModeCfg, WorkloadCfg
from quettabench.engines import launcher
from quettabench.engines.drivers import HttpDriver
from quettabench.metrics.results import jsonl_row, summary_tag_lines
from quettabench.metrics.summary import RequestResult
from quettabench.modes import serve
from quettabench.workloads.base import Request
from quettabench.workloads.live import RealTrace
from quettabench.workloads.plan import freeze, sent_digest
from quettabench.workloads.sessions import TurnPacing, play
from tests.contracts import helpers
from tests.contracts.test_serve import FakeDriver, TimedDriver, config, recorded_trace, run, session_trace, single_trace
from tests.golden._harness import DENSE_CONFIG, RUNS, grid_argv, run_grid_cli


def run_and_read(trace, driver, mode):
    """run() into a temp dir, plus the run.json and requests.jsonl rows it wrote."""
    with tempfile.TemporaryDirectory() as td:
        result, out = run(trace, driver, mode, results_dir=td)
        run_json = json.loads((Path(td) / "run.json").read_text())
        rows = [json.loads(x) for x in (Path(td) / "requests.jsonl").read_text().splitlines()]
    return result, out, run_json, rows


class SingleTurn(unittest.TestCase):
    def test_closed_loop_rows_and_run_json(self):
        mode = ModeCfg(concurrency=2, warmup=2, reset_prefix_cache=True, discard_first=1)
        summary, out, run_json, rows = run_and_read(single_trace(), FakeDriver(), mode)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["semaphore_acquired_at_ms"] <= r["sent_at_ms"] <= r["completed_at_ms"] for r in rows))
        self.assertEqual({r["ttft_basis"] for r in rows}, {"slot"})
        self.assertEqual(sorted(r["request_index"] for r in rows), list(range(6)))
        self.assertEqual(summary.core.excluded_requests, 1)
        self.assertEqual(run_json["run_status"], {"status": "ok", "reason": None})
        self.assertTrue(run_json["summary"]["workload"]["match"])
        self.assertIn("Warmup done: 2/2 succeeded.", out)
        self.assertIn("Prefix cache: reset", out)

    def test_failures_under_min_success_rate_abort(self):
        mode = ModeCfg(concurrency=2, warmup=0, min_success_rate=0.9)
        code, _, run_json, _ = run_and_read(single_trace(8), FakeDriver(fail=lambda r: r.order < 2), mode)
        status = run_json["run_status"]
        self.assertEqual((code, status["status"]), (1, "aborted"))

    def test_mostly_failed_run_aborts(self):
        code, out, run_json, _ = run_and_read(single_trace(), FakeDriver(fail=lambda r: True), ModeCfg(warmup=0))
        status = run_json["run_status"]
        self.assertEqual(code, 1)
        self.assertIn("ABORT: 6/6 requests failed", out)
        self.assertEqual(status["status"], "aborted")

    def test_request_ids_name_profile_and_index(self):
        driver = FakeDriver()
        run(single_trace(2), driver, ModeCfg(warmup=0, trace_request_ids=True, concurrency=4))
        ids = sorted(rid for _, rid, _ in driver.sent)
        self.assertEqual(ids[0], "agenticbench__p=t.jsonl__c=4__t=0__s=0__i=0")


class Sessions(unittest.TestCase):
    def test_an_agent_holds_its_slot_from_first_turn_to_last(self):
        driver = TimedDriver()
        summary, out = run(session_trace(12, 3), driver, ModeCfg(concurrency=3, warmup=0))
        self.assertEqual(driver.peak, {"sessions": 3, "requests": 3})
        self.assertEqual(len(summary.rows), 36)
        self.assertIn("3 agents at once", out)

    def test_agents_keep_their_slots_through_recorded_waits_and_the_run_has_a_steady_window(self):
        trace = session_trace(60, 5)
        for r in trace.requests():
            r.metadata = {"tool_wait_after_ms": 3.0}
        trace.pacing = TurnPacing("per-session", use_recorded_waits=True)
        driver = TimedDriver(last_turn=4)
        # A full gc pass can stall the loop past the 50 ms handover bound and void the window.
        gc.disable()
        try:
            summary, _ = run(trace, driver, ModeCfg(concurrency=8, warmup=0))
        finally:
            gc.enable()
        self.assertEqual(driver.peak, {"sessions": 8, "requests": 8})
        self.assertEqual(len(summary.rows), 300)
        steady = summary.sections["steady"]
        self.assertTrue(steady["valid"], steady)
        self.assertEqual((steady["sessions"], steady["agents"]), (60, 8))
        last_finish = max(r.completed_at_s for r in summary.rows)
        self.assertTrue(0.0 <= steady["start_s"] < steady["end_s"] <= last_finish)

    def test_each_row_records_the_client_stall_over_its_span(self):
        def a_tenth_of_the_span(health, start, end):
            return (end - start) / 10

        with mock.patch.object(serve.ClientHealth, "stall_s", a_tenth_of_the_span):
            _, _, _, rows = run_and_read(session_trace(6, 3), TimedDriver(), ModeCfg(concurrency=3, warmup=0))
        self.assertTrue(all("client_stall_ms" in r and "client_stall_ttft_ms" in r for r in rows))
        self.assertTrue(any(r["client_stall_ms"] > 0 for r in rows))
        self.assertTrue(all(r["client_stall_ttft_ms"] <= r["client_stall_ms"] for r in rows))

    def test_latency_bounds_take_each_request_stall_off_its_own_span(self):
        r = RequestResult(
            success=True, ttft=0.1, e2el=1.0, output_tokens=11, client_stall_s=0.05, client_stall_ttft_s=0.02
        )
        b = serve.latency_bounds([r])
        self.assertEqual(b["ttft"], ([100.0], [80.0]))
        self.assertEqual(b["e2el"], ([1000.0], [950.0]))
        # Decode took 900 ms as measured; 30 ms of the stall fell in it: (900 - 30) / 10 without the client.
        self.assertAlmostEqual(b["tpot"][0][0], 90.0)
        self.assertAlmostEqual(b["tpot"][1][0], 87.0)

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
        # 20 ms late for 3% of the window's time: over the 5 ms bar at p99.
        late = steady()
        serve.withhold_on_client_lag(late, on_time + [(1.5, 0.02)])
        self.assertIsNone(late["ttft_ms"])
        self.assertEqual(
            late["withheld"],
            {
                "ttft_ms": "client event loop late by 20.0 ms at p99 in the window, over 5 ms; client event loop late"
                " by 0.58 ms on average in the window, over 1% of TTFT p50 10.0 ms"
            },
        )

    def test_a_session_run_whose_client_blocks_withholds_its_steady_ttft(self):
        steady = {"valid": True, "start_s": 1.0, "end_s": 2.0, "agents": 3, "requests_inside": 9}
        steady["timeline"] = {"output_tok_s": None}
        steady["withheld"] = {"ttft_ms": "client event loop late by 20.0 ms at p99 in the window, over 5 ms"}
        self.assertIn("; ttft_ms withheld: client event loop late by 20.0 ms", serve.steady_line(steady))

    def test_a_recycled_replay_keeps_every_agent_busy_to_the_deadline_with_a_salt_per_play(self):
        driver = TimedDriver(last_turn=1)
        # A 0.2 s run: the 300 s floor on a recycled window would void it.
        with mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
            summary, out = run(recorded_trace(5, 2), driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.2))
        plays = summary.sections["plays"]
        self.assertGreater(plays["plays"], 5)  # 5 sessions, more plays: the sample was recycled
        self.assertEqual((plays["sessions"], plays["duration_s"]), (5, 0.2))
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
        self.assertEqual(steady["end_s"], 0.2)
        self.assertIn("Recycled replay: 5 sessions in a cycle, 4 agents for 0.2 s", out)
        self.assertIsNone(plays["plays_by_stratum"])

    def test_agents_start_their_first_sessions_staggered_not_at_one_instant(self):
        self.assertEqual(serve.first_start_stagger_s(8), 0.01)
        self.assertAlmostEqual(serve.first_start_stagger_s(256), 2.0 / 256)
        real_sleep = asyncio.sleep
        for mode in (ModeCfg(concurrency=4, warmup=0, duration_s=0.3), ModeCfg(concurrency=4, warmup=0)):
            asked = []

            async def sleep(delay, *args, **kwargs):
                asked.append(round(delay, 6))
                return await real_sleep(delay, *args, **kwargs)

            with (
                self.subTest(recycled=mode.duration_s > 0),
                mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0),
                mock.patch.object(serve.asyncio, "sleep", sleep),
            ):
                summary, _ = run(recorded_trace(8, 8), TimedDriver(last_turn=7), mode)
            # The four agents' first starts wait 0, 1, 2 and 3 staggers.
            self.assertLessEqual({0.0, 0.01, 0.02, 0.03}, set(asked))
            self.assertEqual(summary.sections["client"]["first_start_stagger_s"], 0.01)

    def test_two_recycled_runs_of_one_plan_never_share_a_salt_but_share_the_plan_hash(self):
        # On a server that cannot reset its cache, run 2 must not reread the prefixes run 1 left.
        def salts_and_hash():
            trace, driver = recorded_trace(5, 2), TimedDriver(last_turn=1)
            with mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
                summary, _ = run(trace, driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.2))
            tags = {m[0]["content"][:18] for m, _, _ in driver.sent if len(m) == 1}
            return tags, summary.sections["workload"]["plan_hash"], summary.sections["plays"]["salt_run"]

        first, second = salts_and_hash(), salts_and_hash()
        self.assertTrue(first[0] and second[0])
        self.assertEqual(first[0] & second[0], set())
        self.assertEqual(first[1], second[1])
        self.assertNotEqual(first[2], second[2])
        self.assertEqual(len(first[2]), 12)

    def test_a_recycled_plan_hash_is_the_sample_seed_and_play_rule_not_the_plays_started(self):
        def recycled(duration_s, seed=0):
            trace = recorded_trace(5, 2)
            mode = ModeCfg(concurrency=4, warmup=0, duration_s=duration_s)
            summary, _ = run(trace, TimedDriver(last_turn=1), mode, WorkloadCfg(seed=seed))
            return summary.sections["workload"], summary.sections["plays"]["plays"], freeze(trace).plan_hash

        short, long_, other_seed = recycled(0.15), recycled(0.6), recycled(0.15, seed=1)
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

        mode = ModeCfg(concurrency=4, warmup=0, duration_s=0.2)
        with mock.patch.object(plan_class, "digest", digest), mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
            summary, _, _, rows = run_and_read(recorded_trace(5, 2), TimedDriver(last_turn=1), mode)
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
        mode = ModeCfg(concurrency=4, warmup=0, duration_s=0.2)
        summary, _ = run(trace, driver, mode, WorkloadCfg(salt="cache_salt"))
        plays = summary.sections["plays"]
        self.assertEqual(plays["salt"], "cache_salt")
        self.assertIn("cache_salt field", plays["play_rule"])
        # Every play its own salt, the same on each of its turns.
        salts = {(sid, salt) for sid, _, salt, _ in driver.seen}
        self.assertEqual(len(salts), plays["plays"])
        self.assertEqual(len({salt for _, salt in salts}), plays["plays"])
        for sid, turn, _, messages in driver.seen:
            self.assertEqual(messages, source[int(sid.split("#")[0]), turn])
        self.assertTrue(summary.sections["workload"]["match"])
        text_plan = freeze(recorded_trace(5, 2), recycled=True, seed=42).plan_hash
        self.assertNotEqual(summary.sections["workload"]["plan_hash"], text_plan)

    def test_a_recycled_replay_counts_plays_per_stratum(self):
        trace = recorded_trace(5, 2)
        trace.stratum_of = {s: "long" if s % 2 else "short" for s in range(5)}
        summary, _ = run(trace, TimedDriver(last_turn=1), ModeCfg(concurrency=2, warmup=0, duration_s=0.2))
        by_stratum = summary.sections["plays"]["plays_by_stratum"]
        self.assertEqual(sum(by_stratum.values()), summary.sections["plays"]["plays"])
        self.assertEqual(set(by_stratum), {"long", "short"})
        self.assertIn("a recycled window needs at least 300 s", summary.sections["steady"]["reason"])

    def test_a_recycled_window_waits_for_the_last_agents_own_first_play(self):
        # Agents start 0.2 s apart, so the first C admissions are all agent 0's plays.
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
        # The window opens on each agent's own first play, so it needs every session's agent.
        for mode in (ModeCfg(concurrency=3, warmup=0), ModeCfg(concurrency=3, warmup=0, duration_s=0.2)):
            with (
                self.subTest(recycled=mode.duration_s > 0),
                mock.patch.object(serve, "steady_section", wraps=serve.steady_section) as spy,
            ):
                run(recorded_trace(9, 2), TimedDriver(last_turn=1), mode)
            agent_of = spy.call_args.kwargs["agent_of"]
            sessions = spy.call_args.args[1]
            self.assertEqual(set(agent_of), set(sessions))
            self.assertEqual(set(agent_of.values()), {0, 1, 2})

    def test_a_recycled_replay_refuses_a_trace_that_fills_replies_live(self):
        cfg = dataclasses.replace(
            config(ModeCfg(concurrency=2, warmup=0, duration_s=0.05)),
            workload=WorkloadCfg(kind="sessions", source="chat-multiturn-short"),
        )
        live = mock.Mock(live_replies=True, **{"sessions.return_value": [1, 2, 3]})
        with mock.patch.object(runner, "session_trace", return_value=live):
            with self.assertRaisesRegex(ConfigError, "replays recorded plays; this trace fills its replies"):
                runner.profile_trace(cfg, runner.get_profile("chat-multiturn-short"))
            live.live_replies = False
            self.assertIs(runner.profile_trace(cfg, runner.get_profile("chat-multiturn-short")), live)

    def test_rows_carry_the_recorded_prompt_count_and_the_window_reports_served_over_it(self):
        # The served count over the recorded one shows tokenizer drift per request.
        trace, driver = recorded_trace(5, 2), TimedDriver(last_turn=1)
        for session in trace.sessions():
            for request in session:
                request.metadata = {"planned_total_context_tokens": 100}
        with (
            mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0),
            mock.patch.object(serve, "LATENCY_BIAS_LIMIT", 1.0),
        ):
            summary, out = run(trace, driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.2))
        self.assertTrue(all(r.recorded_input_tokens == 100 for r in summary.rows))
        self.assertEqual(jsonl_row(summary.rows[0])["recorded_input_tokens"], 100)
        ratio = summary.sections["steady"]["workload_mix"]["input_tokens_served_over_recorded"]
        self.assertEqual(ratio["p50"], summary.rows[0].input_tokens / 100)
        self.assertIn("window=whole_run", [line for line in out.splitlines() if line.startswith("SERVE_SUMMARY")][0])

    def test_run_json_carries_the_trace_and_its_sample(self):
        _, _, run_json, _ = run_and_read(session_trace(3, 2), FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        section = run_json["summary"]["trace"]
        self.assertEqual((section["path"], section["sample"]), ("s.jsonl", []))

    def test_a_session_run_records_client_health(self):
        summary, out = run(session_trace(4, 2), FakeDriver(), ModeCfg(concurrency=2, warmup=0))
        self.assertGreater(summary.sections["client"]["loop_lag_samples"], -1)
        self.assertIn("Client: event loop late by", out)

    def test_a_short_reply_is_a_failed_turn_under_exact_output_length(self):
        # Session 1's second turn comes back one token long, so its last turn is never sent.
        mode = ModeCfg(concurrency=2, warmup=0, exact_output_length=True, min_success_rate=0.0)
        summary, out, _, rows = run_and_read(session_trace(), FakeDriver(short={(1, 1): 1}), mode)
        bad = [r for r in rows if not r["success"]]
        self.assertEqual(
            [(r["session_id"], r["turn_index"], r["error"]) for r in bad], [(1, 1, "1 output tokens, 2 planned")]
        )
        self.assertEqual(summary.status, "partial")
        self.assertEqual(summary.sections["workload"]["turns_not_sent"], [{"session": 1, "turn": 2}])
        self.assertNotIn("WORKLOAD_MISMATCH", out)

    def test_a_recorded_run_asks_for_no_reply_text_recycled_or_not(self):
        with mock.patch.object(serve, "MIN_RECYCLED_WINDOW_S", 0.0):
            for duration_s in (0.0, 0.2):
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

    def test_every_row_carries_its_planned_and_sent_digest_so_identity_checks_row_by_row(self):
        trace = session_trace()
        driver = self.tamper_on_first_send(trace, lambda r: r.messages[-1].update(content="tampered"))
        code, _, _, rows = run_and_read(trace, driver, ModeCfg(concurrency=1, warmup=0))
        self.assertEqual(code, 3)
        differ = sorted((r["session_id"], r["turn_index"]) for r in rows if r["planned_digest"] != r["sent_digest"])
        # The tampered message sits in session 0's second and third turns; the spliced replies differ nowhere.
        self.assertEqual(differ, [(0, 1), (0, 2)])
        self.assertTrue(all(len(r["sent_digest"]) == 64 for r in rows))

    def test_a_failed_turn_ends_its_session_and_the_run_is_partial(self):
        # Two sessions of three turns; session 1's second turn fails, so its third is never sent.
        driver = FakeDriver(fail=lambda r: (r.session_id, r.turn) == (1, 1))
        _, out, run_json, rows = run_and_read(session_trace(), driver, ModeCfg(warmup=0, min_success_rate=0.5))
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

    def test_a_failed_turn_ends_its_play_in_a_recycled_replay(self):
        driver = TimedDriver(last_turn=1)
        driver.fail = lambda r: (r.session_id, r.turn) == ("2#0", 0)
        summary, out = run(
            recorded_trace(5, 2), driver, ModeCfg(concurrency=4, warmup=0, duration_s=0.2, min_success_rate=0.5)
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
        summary, out = run(trace, TokenDriver(), ModeCfg(warmup=0, concurrency=3))
        self.assertEqual({r.accepted_tokens for r in summary.rows}, {2})
        self.assertEqual(
            tail(out, "SPEC_DECODE_SUMMARY"),
            ["SPEC_DECODE_SUMMARY spec=measured accept_len=2.00 accept_rate=0.500 n=3"],
        )

    def test_no_tokens_from_the_driver_means_spec_off(self):
        summary, out = run(single_trace(3), FakeDriver(), ModeCfg(warmup=0, concurrency=3))
        self.assertEqual(summary.sections["spec_decode"], {"spec": "off"})
        self.assertEqual(tail(out, "SPEC_DECODE_SUMMARY"), ["SPEC_DECODE_SUMMARY spec=off note=needs-real-text-trace"])

    def test_http_without_spec_counters_is_spec_off(self):
        with helpers.serve() as (endpoint, _):
            driver = HttpDriver("completions", url=endpoint + "/v1/completions", model="m")
            summary, _ = run(single_trace(3), driver, ModeCfg(warmup=0, concurrency=3))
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
        summary, out = run(
            single_trace(4), FakeDriver(), ModeCfg(warmup=0, concurrency=4, sla_ttft_ms=0.5, sla_tpot_ms=100)
        )
        self.assertEqual(summary.sections["sla"]["bound"], ["ttft_p99"])
        self.assertEqual(summary.sections["serve"]["ttft_ms"]["p99"], 1.0)
        self.assertTrue(tail(out, "SLA_SUMMARY verdict=FAIL bound=ttft_p99 ttft_p99=1.0/0.5"))
        self.assertTrue(tail(out, "BURST_SUMMARY peak_ttft_p99=1.0 recovery_s=na target_ms=0.5"))
        doc = summary.to_dict()
        self.assertEqual([doc[k]["percentile_method"] for k in ("serve", "sla", "burst")], ["linear"] * 3)
        self.assertEqual(doc["percentile_method"], "linear")
        summary, out = run(single_trace(4), FakeDriver(), ModeCfg(warmup=0, concurrency=4))
        self.assertNotIn("sla", summary.sections)
        self.assertFalse(tail(out, "SLA_SUMMARY") or tail(out, "BURST_SUMMARY"))


class GoodputSweep(unittest.TestCase):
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
            summary, out = run(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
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

    def test_no_passing_speed_exits_1(self):
        mode = ModeCfg(load="open", warmup=0, sla_ttft_ms=1.0, goodput_sweep=True)
        with mock.patch.object(serve, "measure", self.fake_measure([])):
            code, out = run(single_trace(4), FakeDriver(), mode, WorkloadCfg(arrival="poisson:10"))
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


class InterleavedWindow(unittest.TestCase):
    def test_interleaved_run_has_no_window(self):
        trace = recorded_trace(sessions=20, turns=2)
        trace.pacing = TurnPacing("interleaved")
        with tempfile.TemporaryDirectory() as td:
            run(trace, FakeDriver(), ModeCfg(concurrency=2, warmup=0), results_dir=td)
            doc = json.loads((Path(td) / "run.json").read_text())
        steady = doc["summary"]["steady"]
        # Every session is admitted in turn 0, so none turns over: the window closes before the first plays end.
        self.assertEqual((steady["sessions"], steady["reason"]), (20, "the window closed before it opened"))
        self.assertEqual(
            doc["run_status"], {"status": "partial", "reason": "no steady window: the window closed before it opened"}
        )


if __name__ == "__main__":
    unittest.main()
