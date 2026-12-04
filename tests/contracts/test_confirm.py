"""tools/confirm: the gates on hand-made run files, the matrix pinning, the window estimate, and every phase once
against the fake server on the fixture sessions, with qbench run as a black box."""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from quettabench.engines import launcher
from quettabench.engines.base import LaunchSpec
from quettabench.modes.serve import first_start_stagger_s
from tests.contracts import helpers
from tests.contracts.test_workloads import write_fixtures
from tools.confirm import confirm, fake_server

ROOT = Path(__file__).resolve().parents[2]
# The fake server sends real streamed chunks. The test child's virtual clock sets their measured timing.
FAST_TIMING = ("--ttft-a", "0.001", "--ttft-b", "0", "--tpot", "0.00002", "--workers", "1", "--no-hash")
RUN_YAML = """\
model: qwen38_flash_next
engine:
  model: Qwen/Qwen3.8-Flash-Next
  tp: 1
  prefix_caching: true
workload:
  kind: sessions
  trace_root: store
  use_recorded_waits: false
  stratified: true
mode:
  mode: serve
  load: closed
  duration_s: 60
  warmup: 0
  reset_prefix_cache: true
  exact_output_length: true
  timeout: 1800
hardware:
  launcher: attach
matrix:
  workload.trace: [swebench-native]
  mode.concurrency+engine.graph_max_batch:
  - [2, 64]
  - [4, 256]
"""


def run_json(status="ok", failed=0, total=24, latency_valid=True, lag99=1.2, lagmax=None, match=True, cache=0.9):
    reasons = [] if latency_valid else ["client stalls could have moved ttft p99 by 3.0%, over 1%"]
    lagmax = lag99 * 2 if lagmax is None else lagmax
    identity = {"match": match, "n": total, "of": total}
    if not match:
        identity["first_mismatch"] = {"session": "3#0", "turn": 1, "reason": "differs from the plan"}
    return {
        "run_status": {"status": status, "reason": None if status == "ok" else "latency withheld"},
        "summary": {
            "num_requests": total,
            "request_throughput": 12.0,
            "failed_requests": failed,
            "validity": {"latency_valid": latency_valid, "throughput_valid": not failed, "reasons": reasons},
            "client": {"loop_lag_ms": {"50": 0.3, "99": lag99, "max": lagmax}},
            "workload": identity,
            "server_cache_hit_rate": cache,
            "median_ttft_ms": 200.0,
            "median_tpot_ms": 20.0,
        },
    }


def rows(n=24, usage=True, exact=True):
    out = 100 if exact else 90
    return [{"success": True, "usage_reported": usage, "output_tokens": out, "max_tokens_requested": 100}] * n


def failed_gates(gates):
    return [name for name, passed, _ in gates if not passed]


class MatrixPinning(unittest.TestCase):
    def test_a_sweep_yaml_is_pinned_to_the_first_choice_of_every_axis(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sweep.yaml"
            path.write_text(RUN_YAML)
            self.assertEqual(
                confirm.first_point(path),
                [
                    'workload.trace=["swebench-native"]',
                    "mode.concurrency+engine.graph_max_batch=[[2, 64]]",
                ],
            )
            path.write_text("engine:\n  model: m\n")
            self.assertEqual(confirm.first_point(path), [])


class ClientGates(unittest.TestCase):
    def test_a_clean_run_passes_every_gate(self):
        self.assertEqual(failed_gates(confirm.client_gates(run_json())), [])

    def test_each_cause_fails_its_own_gate(self):
        self.assertEqual(failed_gates(confirm.client_gates(run_json(failed=1))), ["no failed request"])
        self.assertEqual(failed_gates(confirm.client_gates(run_json(total=0))), ["no failed request"])
        late = run_json(lag99=7.0, lagmax=20.0)
        self.assertEqual(failed_gates(confirm.client_gates(late)), ["event loop p99 lag under 5 ms"])
        self.assertEqual(confirm.client_gates(late)[1][2], "p99 7.0 ms")
        self.assertEqual(failed_gates(confirm.client_gates(run_json(lagmax=60.0))), ["no loop stall over 50 ms"])
        self.assertEqual(failed_gates(confirm.client_gates(run_json(match=False))), ["every request as planned"])

    def test_latency_withheld_on_the_fake_server_is_a_note_not_a_failed_gate(self):
        run = run_json(status="partial", latency_valid=False)
        self.assertEqual(failed_gates(confirm.client_gates(run)), [])
        self.assertEqual(
            confirm.client_notes(run),
            [
                "run status partial; latency withheld on the fake server: "
                "client stalls could have moved ttft p99 by 3.0%, over 1%"
            ],
        )
        self.assertEqual(confirm.client_notes(run_json()), ["run status ok; latency valid on the fake server"])

    def test_a_run_without_the_client_section_fails_both_loop_gates_rather_than_passing_them(self):
        run = run_json()
        del run["summary"]["client"]
        self.assertEqual(
            failed_gates(confirm.client_gates(run)), ["event loop p99 lag under 5 ms", "no loop stall over 50 ms"]
        )


class SmokeGates(unittest.TestCase):
    def test_a_clean_smoke_passes_with_no_warning(self):
        gates, warnings = confirm.smoke_gates(run_json(), rows())
        self.assertEqual((failed_gates(gates), warnings), ([], []))

    def test_the_run_level_gates_are_the_real_runs(self):
        self.assertEqual(failed_gates(confirm.smoke_gates(run_json(status="partial"), rows())[0]), ["run finished ok"])
        self.assertEqual(
            failed_gates(confirm.smoke_gates(run_json(failed=1), rows())[0]), ["no failed request", "throughput valid"]
        )
        self.assertEqual(failed_gates(confirm.smoke_gates(run_json(latency_valid=False), rows())[0]), ["latency valid"])

    def test_a_windowless_smoke_is_judged_on_its_whole_pass(self):
        def windowless(failed=0, whole_pass=None):
            # As serve writes a closed session run with no window: partial, both validity flags false.
            run = run_json(status="partial", failed=failed, latency_valid=False)
            why = "no steady window: 2 sessions for 2 agents; a steady window needs more than 4"
            run["run_status"]["reason"] = why
            run["summary"]["steady"] = {"valid": False, "reason": why.removeprefix("no steady window: ")}
            run["summary"]["validity"].update(throughput_valid=False, reasons=[why])
            if whole_pass:
                run["summary"]["withheld"] = {"latency_percentiles": whole_pass}
            return run

        self.assertEqual(failed_gates(confirm.smoke_gates(windowless(), rows())[0]), [])
        self.assertEqual(confirm.client_notes(windowless()), ["run status partial; latency valid on the fake server"])
        stalled = windowless(whole_pass="client stalls could have moved ttft p99 by 3.0%, over 1%")
        self.assertEqual(failed_gates(confirm.smoke_gates(stalled, rows())[0]), ["latency valid"])
        self.assertEqual(
            failed_gates(confirm.smoke_gates(windowless(failed=1), rows())[0]),
            ["run finished ok", "no failed request", "latency valid", "throughput valid"],
        )
        rates_withheld = windowless()
        rates_withheld["summary"]["request_throughput"] = None
        self.assertEqual(failed_gates(confirm.smoke_gates(rates_withheld, rows())[0]), ["throughput valid"])

    def test_a_valid_window_uses_its_own_rate(self):
        run = run_json()
        summary = run["summary"]
        summary["request_throughput"] = None
        summary["steady"] = {"valid": True, "request_throughput": 12.0}
        self.assertEqual(failed_gates(confirm.smoke_gates(run, rows())[0]), [])
        summary["validity"]["throughput_valid"] = False
        self.assertEqual(failed_gates(confirm.smoke_gates(run, rows())[0]), ["throughput valid"])
        summary["validity"]["throughput_valid"] = True
        summary["steady"]["request_throughput"] = None
        self.assertEqual(failed_gates(confirm.smoke_gates(run, rows())[0]), ["throughput valid"])

    def test_each_cause_fails_its_own_gate(self):
        self.assertEqual(
            failed_gates(confirm.smoke_gates(run_json(), rows(usage=False))[0]), ["every reply carries usage"]
        )
        self.assertEqual(
            failed_gates(confirm.smoke_gates(run_json(), rows(exact=False))[0]), ["every reply is its planned length"]
        )
        gates, _ = confirm.smoke_gates(run_json(match=False), rows())
        self.assertEqual(failed_gates(gates), ["every request as planned"])
        self.assertIn('"reason": "differs from the plan"', gates[-1][2])
        self.assertEqual(
            failed_gates(confirm.smoke_gates(run_json(), [])[0]),
            ["every reply carries usage", "every reply is its planned length"],
        )

    def test_a_server_without_cached_token_counts_is_a_warning_not_a_failure(self):
        gates, warnings = confirm.smoke_gates(run_json(cache=None), rows())
        self.assertEqual(failed_gates(gates), [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("--enable-prompt-tokens-details", warnings[0])


class QbenchExit(unittest.TestCase):
    def test_a_failed_qbench_fails_its_phase(self):
        def qbench(run_yaml, sets, results, *rest, **kw):
            Path(results, "confirm-client").mkdir()
            Path(results, "confirm-client", "run.json").write_text(json.dumps(run_json()))
            return 3

        args = SimpleNamespace(run_yaml="r", agents=2, selftest_s=10.0, selftest_turns=None, allow_unverified=False)
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(confirm, "qbench", qbench),
            mock.patch.object(confirm, "FakeServer", mock.MagicMock()),
        ):
            self.assertEqual(failed_gates(confirm.phase_client(args, Path(td), [], "m")["gates"]), ["qbench exited 0"])

    def test_a_used_results_dir_is_refused(self):
        with (
            tempfile.TemporaryDirectory() as td,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            Path(td, "confirm.json").touch()
            confirm.parse_args(["r.yaml", "--agents", "2", "--workdir", td, "--results-dir", "."])


def turn(max_tokens, tool_wait_ms=None):
    meta = {"tool_wait_after_ms": tool_wait_ms} if tool_wait_ms is not None else {}
    return SimpleNamespace(max_tokens=max_tokens, metadata=meta)


class WindowEstimate(unittest.TestCase):
    # Session A: 0.1 + 99 * 0.01 = 1.09 s, a 1.0 s wait, then 0.1 + 49 * 0.01 = 0.59 s; the last turn's wait is not
    # slept. Session B: 0.1 + 9 * 0.01 = 0.19 s. Three agents cycle A, B, A, each starting 10 ms after the one before.
    def test_the_window_opens_when_the_last_first_session_ends(self):
        sessions = [[turn(100, 1000.0), turn(50, 5000.0)], [turn(10)]]
        self.assertAlmostEqual(first_start_stagger_s(3), 0.01)
        self.assertAlmostEqual(confirm.session_s(sessions[0], 0.1, 0.01, waits=True), 2.68)
        self.assertAlmostEqual(confirm.session_s(sessions[0], 0.1, 0.01, waits=False), 1.68)
        self.assertAlmostEqual(confirm.window_opens_s(sessions, 3, 0.1, 0.01, waits=True), 2.70)
        self.assertAlmostEqual(confirm.window_opens_s(sessions, 3, 0.1, 0.01, waits=False), 1.70)
        self.assertAlmostEqual(confirm.window_opens_s(sessions, 2, 0.1, 0.01, waits=True), 2.68)


class ServerPreflight(unittest.TestCase):
    def test_the_server_phase_sends_the_key_qbench_would_send(self):
        # A server started with --api-key answers /health to anyone and /v1/models only with the key; the preflight
        # must accept the same keyed server qbench can benchmark.
        port = confirm.free_port()
        helpers.stub_server(self, port, key="k", **helpers.FOREIGN)
        spec = LaunchSpec(adapter="vllm", env={"VLLM_API_KEY": "k"}, api_key_env="VLLM_API_KEY")
        keyed = confirm.phase_server(port, "other", launcher.discovery_headers(spec))
        self.assertTrue(keyed["passed"], keyed)
        self.assertIn("serves ['other'], version 0.0-test", keyed["detail"])  # /version got the key too
        self.assertFalse(confirm.phase_server(port, "other")["passed"])


def timed_qbench_child(run):
    """Launch the real CLI with a controlled benchmark clock in its child interpreter."""

    def launch(cmd, **kwargs):
        if cmd[1:3] == ["-m", "quettabench.cli"]:
            cmd = [cmd[0], "-m", "tests.contracts.confirm_clock", *cmd[3:]]
            kwargs["timeout"] = 30
        return run(cmd, **kwargs)

    return launch


class ConfigPhase(unittest.TestCase):
    def config_phase(self, engine, translate):
        """phase_config after a dry run that passed, on a loaded Config of this engine."""
        args = SimpleNamespace(run_yaml="r.yaml", agents=2, allow_unverified=False)
        with (
            mock.patch.object(confirm, "qbench", return_value=0),
            mock.patch.object(
                confirm.loader, "load", return_value=[SimpleNamespace(engine=SimpleNamespace(name=engine))]
            ),
            mock.patch.object(confirm.adapters, "get", return_value=SimpleNamespace(translate=translate)),
        ):
            return confirm.phase_config(args, Path("."), [])

    def test_an_adapter_refusal_fails_the_config_phase(self):
        refusal = confirm.adapters.UnsupportedField("vllm", "extra.vllm.served_model_name=True")
        outcome, cfg, spec = self.config_phase("vllm", mock.Mock(side_effect=refusal))
        self.assertEqual((outcome["passed"], cfg, spec), (False, None, None))
        self.assertIn("served_model_name", outcome["detail"])

    def test_sglang_is_refused(self):
        outcome, cfg, spec = self.config_phase("sglang", mock.Mock())
        self.assertEqual((outcome["passed"], cfg, spec), (False, None, None))
        self.assertIn("SGLang confirm is unsupported", outcome["detail"])


class EveryPhase(unittest.TestCase):
    """The whole tool once, qbench as a subprocess on the fixture sessions: the client self-test on a fast fake
    server, then the server, smoke and sizing phases on a second one standing in for the real server."""

    def test_every_phase_passes_against_the_fake_server(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td, helpers.trace_cache():
            write_fixtures(td)
            configs = Path(td) / "configs"
            (configs / "runs").mkdir(parents=True)
            for name in ("models", "hardware", "grids.yaml", "workloads.yaml"):
                (configs / name).symlink_to(ROOT / "configs" / name)
            (configs / "runs" / "confirm_test.yaml").write_text(RUN_YAML)
            port = confirm.free_port()
            out = io.StringIO()
            try:
                with (
                    mock.patch.object(subprocess, "run", timed_qbench_child(subprocess.run)),
                    mock.patch.object(confirm, "window_opens_s", wraps=confirm.window_opens_s) as sizing,
                    mock.patch.object(confirm, "FAKE_TIMING", FAST_TIMING),
                    confirm.FakeServer(port, "served-alias", Path(td) / "server.jsonl", FAST_TIMING),
                    contextlib.redirect_stdout(out),
                ):
                    argv = [
                        "configs/runs/confirm_test.yaml",
                        "--agents",
                        "2",
                        "--allow-unverified",
                        "--set",
                        "engine.extra.vllm.served-model-name=served-alias",
                        "--server",
                        str(port),
                    ]
                    argv += ["--results-dir", "results/confirm", "--selftest-s", "10", "--workdir", td]
                    code = confirm.main(argv)
            finally:
                os.chdir(cwd)
            printed = out.getvalue()
            self.assertEqual((code, printed.splitlines()[-1]), (0, "CONFIRM PASS"), printed)
            results = Path(td) / "results" / "confirm"
            report = json.loads((results / "confirm.json").read_text())
            runs = {path.parent: confirm.run_files(path.parent) for path in results.glob("confirm-*/run.json")}
            _, client_rows = runs[confirm.run_dir_of(results, "client")]
        self.assertEqual(list(report), ["config", "data", "client", "server", "smoke", "sizing"])
        self.assertTrue(all(phase["passed"] for phase in report.values()), printed)
        lengths = {str(session[0].session_id): len(session) for session in sizing.call_args.args[0]}
        self.assertEqual(sorted(lengths.values()), [2, 5, 9, 12, 15, 22, 25, 35, 70, 90, 160])
        plays = {}
        for row in client_rows:
            plays.setdefault(row["session_id"], []).append(row["turn_index"])
        self.assertGreater(max(map(len, plays.values())), 3)
        for session, turns in plays.items():
            self.assertEqual(turns, list(range(lengths[session.rsplit("#", 1)[0]])), session)
        self.assertEqual(len(runs), 2)
        for run, _ in runs.values():
            client = run["summary"]["client"]
            self.assertGreater(client["loop_lag_samples"], 0)
            self.assertGreater(client["loop_lag_ms"]["mean"], 0.0)
        self.assertEqual(report["data"]["warnings"], [])  # a live named trace, comparable
        self.assertEqual(failed_gates(report["client"]["gates"]), [])
        self.assertEqual((failed_gates(report["smoke"]["gates"]), report["smoke"]["warnings"]), ([], []))
        self.assertGreater(report["sizing"]["opens_s"], 0.0)
        self.assertGreaterEqual(report["sizing"]["duration_s_advised"], 600)


class FakeServerWorkers(unittest.TestCase):
    def test_exit_signals_only_live_workers(self):
        context = mock.Mock(**{"Process.return_value": mock.Mock(pid=4321, **{"is_alive.return_value": False})})
        with (
            mock.patch.object(fake_server.multiprocessing, "get_context", return_value=context),
            mock.patch.object(fake_server, "serve"),
            mock.patch.object(fake_server.os, "kill") as kill,
        ):
            fake_server.main(["--workers", "2"])
        kill.assert_not_called()
