"""Offline compare checks: pairing, withhold rules, the serving table, agreement rows, xval's reports and the repo
wiring around compare."""

import calendar
import contextlib
import importlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from quettabench import compare, xval
from quettabench.config import loader, schema
from quettabench.config.schema import ConfigError
from quettabench.engines import observe
from quettabench.engines.checkpoint import CHECKPOINT_RULE
from quettabench.engines.drivers import BenchDriver
from quettabench.metrics.results import RUN_SCHEMA_VERSION, RunWriter
from quettabench.metrics.step_fit import fit_run
from quettabench.metrics.summary import TPOT_RULE, sla_verdict
from quettabench.modes.serve import goodput_search
from quettabench.profiling.energy_cost_accuracy import integrate_power
from quettabench.workloads import arrival, traces
from quettabench.workloads.base import synth_ids, workload_hash
from tests.contracts import helpers
from tests.contracts.helpers import bench_config, bench_run_dir, grid_run_dir
from tests.contracts.test_launcher import SGLANG_LOG, VLLM_034_LOG
from tests.golden._harness import FIXTURES, grid_argv, run_grid_cli

REPO = Path(__file__).resolve().parents[2]
BASELINE = FIXTURES / "baseline_llama.json"
NOW = calendar.timegm(time.strptime("2026-09-21T14:13:20Z", "%Y-%m-%dT%H:%M:%SZ")) + 2.5 * 86400
MIX = {
    "input_tokens": {"p10": 50, "p50": 150, "p90": 300, "mean": 160.0},
    "output_tokens": {"p10": 10, "p50": 10, "p90": 10, "mean": 10.0},
    "uncached_prefill_tokens": None,
    "tool_wait_s": {"p10": 0.0, "p50": 0.2, "p90": 0.5, "mean": 0.25},
    "session_turns": {"p10": 2, "p50": 2, "p90": 3, "mean": 2.5},
}
QB = REPO / "quettabench"


def golden_sides():
    return compare.read_bench_log(FIXTURES / "bench_loop.log"), compare.read_baseline(BASELINE)


def edit_run(run_dir, values):
    """Set run.json fields by dotted path, as an older or a later writer left them."""
    path = Path(run_dir) / "run.json"
    doc = json.loads(path.read_text())
    for dotted, value in values.items():
        *parents, leaf = dotted.split(".")
        node = doc
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    path.write_text(json.dumps(doc))
    return run_dir


def run(argv, env=None):
    out = io.StringIO()
    with mock.patch.dict(os.environ, env or {}, clear=True), contextlib.redirect_stdout(out):
        compare.main([str(a) for a in argv])
    return out.getvalue()


class PairGates(unittest.TestCase):
    def test_unrankable_side_withholds_all(self):
        partial = "run status partial: 1 of 8 requests failed"
        more_output = {**MIX, "output_tokens": {**MIX["output_tokens"], "mean": 12.0}}
        cases = {
            "workload": ({"workload_hash": "a"}, {"workload_hash": "b"}, "WORKLOAD MISMATCH engine=a vllm=b"),
            "serving": ({}, {"serving_style": "disagg:1p1d"}, "SERVING MISMATCH engine=aggregated vllm=disagg:1p1d"),
            "run": ({"not_comparable": partial}, {}, f"NOT COMPARABLE engine: {partial}"),
            "mix": ({"workload_mix": MIX}, {"workload_mix": more_output}, "MIX DIFF output_tokens mean: 10 vs 12"),
        }
        for tag, (ours_edit, theirs_edit, line) in cases.items():
            with self.subTest(tag):
                ours, theirs = golden_sides()
                ours.header.update(ours_edit)
                theirs.header.update(theirs_edit)
                report = compare.pair(ours, theirs, now=NOW)
                self.assertTrue(report.rows and all(tag in r["withheld"] and r["ratio"] is None for r in report.rows))
                self.assertIn(f"{line}; ratios withheld", compare.render(report))
        ours, theirs = golden_sides()
        ours.header["workload_hash"] = "a"  # a baseline that recorded none joins on cells alone
        self.assertFalse(compare.pair(ours, theirs, now=NOW).workload_mismatch)

    def test_not_comparable_reason(self):
        def trace(**fields):
            return {"summary": {"trace": fields}}

        for doc, why in (
            ({"run_status": {"status": "ok"}}, None),
            ({"run_status": {"status": "partial", "reason": "1 of 8 failed"}}, "run status partial: 1 of 8 failed"),
            (trace(comparable=False, not_comparable="trace t@0123 is retired"), "trace t@0123 is retired"),
            (trace(manifest={"file": "t", "comparable": False}), "t is not the file data/MANIFEST.json lists"),
            (trace(manifest={"file": "u", "listed": False}), "u is not listed in data/MANIFEST.json"),
        ):
            with self.subTest(why):
                self.assertEqual(compare.not_comparable(doc), why)

    def test_eval_pos_mismatch(self):
        a = compare.row(128, 1, 1, 10, group="slope", kv="fp16", measured=False, ms_at_eval=10, eval_pos=32)
        b = {**a, "ms_at_eval": 12, "eval_pos": 96}
        report = compare.pair(*golden_sides(), now=NOW)
        self.assertEqual(compare.pair_row(a, b, report)["withheld"], ["eval_pos"])
        self.assertEqual(compare.pair_row(a, {**b, "eval_pos": 32}, report)["withheld"], [])

    def test_comm_bound_cell_withheld(self):
        bound = [compare.comm_bound_bs(model) for model in ("DeepSeek-V4-Flash-0731", "Llama-3.1-8B-Instruct")]
        self.assertEqual(bound, [64, None])
        with tempfile.TemporaryDirectory() as td, mock.patch.object(compare, "CONFIGS", Path(td)):
            (Path(td) / "runs").mkdir()
            run = Path(td) / "runs/r.yaml"
            run.write_text("engine: {}\n")
            (run.parent / "z.yaml").write_text("model: m")
            (Path(td) / "models").mkdir()
            (Path(td) / "models/m.yaml").write_text("name: m\ncompare: {comm_bound_bs: 64}")
            self.assertEqual(compare.comm_bound_bs("m"), 64)
            run.write_text("engine: {tp: [\n")
            with self.assertRaisesRegex(ConfigError, r"runs/r\.yaml: not valid yaml"):
                compare.comm_bound_bs("m")
        ours, theirs = golden_sides()
        theirs.header["comm_bound_bs"] = 64
        rows = {(r["ctx"], r["bs"]): r for r in compare.pair(ours, theirs, now=NOW).rows}
        self.assertEqual((rows[(4096, 64)]["withheld"], rows[(4096, 64)]["ratio"]), (["comm"], None))
        self.assertEqual(rows[(4096, 8)]["withheld"], ["kv"])

    def test_mix_tolerance(self):
        near = {**MIX, "input_tokens": {**MIX["input_tokens"], "p50": 157.5}}  # 5% of 157.5 is 7.9: within
        far = {**MIX, "input_tokens": {**MIX["input_tokens"], "p50": 165}, "tool_wait_s": None}
        self.assertEqual(compare.mix_diff(MIX, near), [])
        self.assertEqual(compare.mix_diff(MIX, far), ["input_tokens p50: 150 vs 165", "tool_wait_s: in one run only"])
        self.assertEqual(compare.mix_diff(None, None), [])
        # Recorded waits off, the realized wait is the client's turnaround: 1.6 against 2.0 ms is 20% apart but noise.
        # Recorded waits on, 1.0 against 1.2 s is past both the 5% and the 50 ms floor.
        for p50s, diff in (((0.0016, 0.002), []), ((1.0, 1.2), ["tool_wait_s p50: 1 vs 1.2"])):
            a, b = ({**MIX, "tool_wait_s": {**MIX["tool_wait_s"], "p50": p50}} for p50 in p50s)
            self.assertEqual(compare.mix_diff(a, b), diff)

    def test_workload_hash_ignores_order(self):
        reqs = [{"prompt_token_ids": [i, i + 1], "prompt_len": 2, "output_length": 128 + i} for i in range(12)]
        h = workload_hash(reqs)
        self.assertEqual(h, workload_hash(list(reversed(reqs))))
        self.assertNotEqual(h, workload_hash(reqs[:-1]))
        self.assertNotEqual(h, workload_hash([{**reqs[0], "output_length": 1}, *reqs[1:]]))

    def test_method_mismatch_forced_by_flag_or_env(self):
        with tempfile.TemporaryDirectory() as td:
            argv = [FIXTURES / "bench_criterion.log", BASELINE, "--json", Path(td) / "r.json"]
            self.assertIn("ratios are withheld", run(argv))
            for forced in (run(argv + ["--allow-method-mismatch"]), run(argv, {"QBENCH_ALLOW_METHOD_MISMATCH": "1"})):
                self.assertNotIn("ratios are withheld", forced)
                self.assertIn("1.04x", forced)

    def test_engine_facts_from_env(self):
        with tempfile.TemporaryDirectory() as td:
            argv = [FIXTURES / "bench_loop.log", BASELINE, "--json", Path(td) / "r.json"]
            text = run(argv, {"NCCL_ALGO": "Ring", "QBENCH_QUANT": "nvfp4"})
        self.assertIn("NCCL MISMATCH engine=Ring/None vllm=auto/auto", text)
        self.assertIn("QUANT MISMATCH engine=nvfp4 vllm=float16; ratios withheld", text)


class GridRuns(unittest.TestCase):
    def test_grid_settings_diff(self):
        with tempfile.TemporaryDirectory() as td:
            stock = grid_run_dir(Path(td) / "stock")
            pinned = shutil.copytree(stock, Path(td) / "pinned")
            edit_run(pinned, {"config.engine.settings": "matched", "config.engine.kv_cache_tokens": 819200})
            engine = json.loads((stock / "run.json").read_text())["config"]["engine"]
            older = {k: v for k, v in engine.items() if k not in ("settings", "kv_cache_tokens")}
            edit_run(stock, {"config.engine": older})  # from before engine.settings: what a stock grid ran
            same = compare.pair(compare.read_run(stock), compare.read_run(stock), now=NOW)
            report = compare.pair(compare.read_run(pinned), compare.read_run(stock), now=NOW)
        self.assertEqual((same.settings_diff, same.comparable), ([], True))
        self.assertEqual(
            report.settings_diff, ["engine.settings 'matched' vs 'stock'", "engine.kv_cache_tokens 819200 vs None"]
        )
        self.assertTrue(report.rows and all("settings" in r["withheld"] and r["ratio"] is None for r in report.rows))
        self.assertIn("SETTINGS DIFF engine.settings 'matched' vs 'stock'; ratios withheld", compare.render(report))

    def test_grid_layer_cut(self):
        with tempfile.TemporaryDirectory() as td:
            # A CPU grid run names no GPU, and run dirs rank only on the GPU each recorded.
            full = edit_run(grid_run_dir(Path(td) / "full"), {"provenance.gpu": "NVIDIA H100"})
            cut = shutil.copytree(full, Path(td) / "cut")
            edit_run(cut, {"config.engine.layers": 1})
            for depth, compatible in ((None, False), (1, True), (2, False)):
                with self.subTest(depth=depth):
                    edit_run(full, {"config.engine.layers": depth})
                    report = compare.pair_paths(cut, full, {}, allow=True)
                    self.assertTrue(report.rows)
                    self.assertEqual(report.comparable, compatible)
                    self.assertEqual(all(r["ratio"] is not None for r in report.rows), compatible)
                    self.assertEqual(bool(report.settings_diff), not compatible)

    def test_grid_setup_diff(self):
        with tempfile.TemporaryDirectory() as td:
            ours = edit_run(grid_run_dir(Path(td) / "ours"), {"provenance.gpu": "NVIDIA H100"})
            doc = json.loads((ours / "run.json").read_text())
            weights, max_len = doc["provenance"]["weights_revision"], doc["config"]["engine"]["max_model_len"]
            cases = {
                "the same": ({}, []),
                "another GPU": ({"provenance.gpu": "NVIDIA B200"}, ["gpu 'NVIDIA B200' vs 'NVIDIA H100'"]),
                "no GPU": ({"provenance.gpu": ""}, ["gpu '' vs 'NVIDIA H100'"]),
                "no weights": ({"provenance.weights_revision": None}, [f"weights_revision None vs {weights!r}"]),
                "another setup": (
                    {"config.engine.max_model_len": 4096, "config.mode.temperature": 0.7},
                    [f"engine.max_model_len: 4096 vs {max_len!r}", "mode.temperature: 0.7 vs 0.0"],
                ),
            }
            for case, (edit, reasons) in cases.items():
                with self.subTest(case):
                    theirs = edit_run(shutil.copytree(ours, Path(td) / case), edit)
                    report = compare.pair_paths(ours, theirs, {}, allow=True)
                    self.assertEqual(report.setup_diff, reasons)
                    self.assertTrue(report.rows)
                    self.assertEqual(all(r["ratio"] is None for r in report.rows), bool(reasons))
                    text = compare.render(report)
                    self.assertTrue(all(f"SETUP DIFF {why}; ratios withheld" in text for why in reasons))

    def test_xval_grid_setup_diff(self):
        def cfg(name, engine, grid):
            return SimpleNamespace(run_name=name, engine=SimpleNamespace(name=engine), mode=SimpleNamespace(grid=grid))

        with tempfile.TemporaryDirectory() as td:
            vllm = edit_run(grid_run_dir(Path(td) / "g-vllm"), {"provenance.gpu": "NVIDIA H100"})
            bench = edit_run(shutil.copytree(vllm, Path(td) / "g-quettaserve"), {"provenance.engine": "quettaserve"})
            point = xval.Point("g", (cfg("g-vllm", "vllm", "llama"), cfg("g-quettaserve", "quettaserve", "llama")))
            for edit, complete in (({"config.engine.name": "quettaserve"}, True), ({"provenance.gpu": "B200"}, False)):
                with self.subTest(edit):
                    edit_run(bench, edit)
                    text, report, done = point.report(td, {"compare.allow_method_mismatch": True})
                    self.assertEqual(done, complete, text)
                    self.assertEqual("SETUP DIFF gpu 'NVIDIA H100' vs 'B200'" in text, not complete)

    def test_grid_prompt_file(self):
        with tempfile.TemporaryDirectory() as td:
            synthetic = grid_run_dir(Path(td) / "synthetic")
            runs = {}
            for name, sha in (("a", "1" * 64), ("old", None)):
                runs[name] = shutil.copytree(synthetic, Path(td) / name)
                corpus = {"config.workload.prompt_mode": "corpus", "config.workload.source": f"/corpus/{name}.txt"}
                edit_run(runs[name], {**corpus, "provenance.trace_sha256": sha})
            same = compare.pair(compare.read_run(synthetic), compare.read_run(synthetic), now=NOW)
            files = compare.pair(compare.read_run(runs["a"]), compare.read_run(runs["old"]), now=NOW)
        self.assertTrue(same.comparable)
        self.assertTrue(files.rows and all(r["ratio"] is None for r in files.rows))
        text = compare.render(files)
        self.assertIn("NOT COMPARABLE engine: its prompts come from /corpus/a.txt (sha256 111111111111)", text)
        self.assertIn("NOT COMPARABLE vllm: its prompts come from /corpus/old.txt (no sha256 recorded)", text)


class LatencyRuleGate(unittest.TestCase):
    def test_rule_diff_fields(self):
        chunk = {"summary.serve.ttft_rule": "first_output_chunk"}
        older = {"schema_version": 1, "summary.serve.tpot_rule": None}
        cases = {
            "one rule set, a section missing": ({}, {"summary.steady": None}, []),
            "percentile method": ({}, {"summary.serve.percentile_method": "linear"}, ["serve.percentile_method"]),
            "tpot rule": ({}, {"summary.serve.tpot_rule": "mean chunk gap"}, ["serve.tpot_rule"]),
            "older schema": ({}, older, ["schema_version", "serve.tpot_rule"]),
            "first token": (chunk, {"summary.serve.ttft_rule": "first_choices_chunk"}, ["serve.ttft_rule"]),
            # A run.json from before ttft_rule was recorded may have read chat TTFT at the role chunk.
            "first token unstated": (chunk, {}, ["serve.ttft_rule"]),
        }
        for case, (ours, theirs, fields) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as td:
                a, b = (compare.read_run(edit_run(serving_run(td, n), e)) for n, e in (("a", ours), ("b", theirs)))
                self.assertEqual([d.partition(":")[0] for d in compare.pair(a, b, now=NOW).rule_diff], fields)
        self.assertEqual(compare.pair(*golden_sides(), now=NOW).rule_diff, [])

    def test_rule_diff_forced(self):
        with tempfile.TemporaryDirectory() as td:
            a = compare.read_run(serving_run(td, "a"))
            b = compare.read_run(edit_run(serving_run(td, "b"), {"summary.serve.tpot_rule": None}))
        line = "RULE DIFF serve.tpot_rule: '(e2el - ttft) / (n - 1)' vs unstated"
        self.assertIn(f"{line}; ratios withheld", compare.render(compare.pair(a, b, now=NOW)))
        forced = compare.pair(a, b, allow_method_mismatch=True, now=NOW)
        self.assertIn(f"{line}; forced by allow_method_mismatch", compare.render(forced))


def startup_log(text, adapter="vllm"):
    """observe.log_settings' record of a startup log, as a launched server's run.json holds it."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "server.log"
        path.write_text(text)
        return observe.log_settings(path, adapter)


def observed_run(port=8000, version="0.34.0", env=None, kv=819200, spec="None", weights="dba1be0"):
    log = {**startup_log(VLLM_034_LOG), "kv_cache_tokens": [kv], "speculative_config": spec}
    process = {"argv": ["vllm", "serve", "m", "--port", str(port), "--tp", "8"], "env": env or {"VLLM_X": "1"}}
    seen = {"version": version, "models": ["m"], "process": process, "log": log}
    return {
        "config": {"engine": {"name": "vllm"}},
        "provenance": {"server_observed": seen, "weights_revision": weights},
        "summary": {},
    }


class ServerParity(unittest.TestCase):
    def test_parity_ignores_launch_noise(self):
        a = observed_run(port=8000, env={"VLLM_X": "1", "PWD": "/a", "SSH_TTY": "/dev/pts/1"})
        b = observed_run(port=8001, env={"VLLM_X": "1", "PWD": "/b"}, kv=819264)
        for doc, token in ((a, "qbench-668107162b5ac704"), (b, "qbench-391048b418058c4f")):
            doc["provenance"]["server_observed"]["process"]["argv"] += ["--served-model-name", "m", token]
        b["provenance"]["server_observed"]["log"]["kv_pool_fit"] = {"pinned": 12800, "measured": 13093}
        b["provenance"]["server_observed"]["log"]["max_concurrency"] = [{"tokens_per_request": 131072, "x": 6.2505}]
        self.assertEqual(compare.server_parity(a, b), [])

    def test_parity_kv_pool_one_percent(self):
        self.assertEqual(
            compare.server_parity(observed_run(kv=9900), observed_run(kv=10000)), ["kv_cache_tokens: [9900] vs [10000]"]
        )

    def test_parity_ignores_host(self):
        a, b = observed_run(), observed_run()
        b["provenance"]["server_observed"]["process"]["argv"] += ["--host", "127.0.0.1"]
        self.assertEqual(compare.server_parity(a, b), [])
        b["provenance"]["server_observed"]["process"]["argv"] += ["--max-num-seqs", "64"]
        self.assertEqual([d.partition(":")[0] for d in compare.server_parity(a, b)], ["argv"])

    def test_every_difference_is_named(self):
        a = observed_run()
        env = {"VLLM_X": "2", "TORCHINDUCTOR_MAX_AUTOTUNE": "1", "TRITON_CACHE_DIR": "/b", "HF_HUB_CACHE": "/b"}
        b = observed_run(version="0.34.1", env=env, kv=1000, spec="SpeculativeConfig(method='dspark')")
        b["provenance"]["server_observed"]["log"]["tensor_parallel_size"] = None
        self.assertEqual(
            compare.server_parity(a, b),
            [
                "env TORCHINDUCTOR_MAX_AUTOTUNE: not observed in one run",
                "env VLLM_X: '1' vs '2'",
                "kv_cache_tokens: [819200] vs [1000]",
                "speculative_config: 'None' vs \"SpeculativeConfig(method='dspark')\"",
                "tensor_parallel_size: not observed in one run",
                "version: '0.34.0' vs '0.34.1'",
            ],
        )
        self.assertEqual(
            compare.server_parity(a, {"provenance": {}}),
            ["server not observed in theirs (a run made before server_observed)"],
        )

    def test_parity_unlogged_settings(self):
        # vLLM 0.34 prints no expert-parallel switch, so two read logs without it agree.
        a, b = observed_run(), observed_run()
        self.assertEqual(compare.server_parity(a, b), [])
        b["provenance"]["server_observed"]["log"]["expert_parallel"] = False
        self.assertEqual(compare.server_parity(a, b), ["expert_parallel: not observed in one run"])
        # Both engines print their KV pool at every start, so a read log without it was misread.
        for doc in (a, b):
            doc["provenance"]["server_observed"]["log"].update(kv_cache_tokens=None, expert_parallel=None)
        self.assertEqual(compare.server_parity(a, b), ["kv_cache_tokens: not observed in both runs"])
        # Logs not read at all leave every setting unknown, which still counts.
        for doc in (a, b):
            doc["provenance"]["server_observed"]["log"] = {"why": "no server log: qbench did not start the server"}
        self.assertIn("expert_parallel: not observed in both runs", compare.server_parity(a, b))

    def test_the_servers_flag_exits_1_on_a_difference(self):
        with tempfile.TemporaryDirectory() as td:
            for name, doc in (("a", observed_run()), ("b", observed_run(port=9)), ("c", observed_run(weights="x"))):
                Path(td, name).mkdir()
                Path(td, name, "run.json").write_text(json.dumps(doc))
            for other, code, text in (
                ("b", 0, "SERVER PARITY same server\n"),
                ("c", 1, "SERVER DIFF weights_revision: 'dba1be0' vs 'x'\n"),
            ):
                with self.subTest(text), contextlib.redirect_stdout(io.StringIO()) as out:
                    with self.assertRaises(SystemExit) as stop:
                        compare.main([str(Path(td, "a")), str(Path(td, other)), "--servers"])
                    self.assertEqual((stop.exception.code, out.getvalue()), (code, text))


def serving_run(
    root, name, engine="vllm", plan="p1", ttft=100.0, tok_s=1000.0, spec="None", concurrency=8, valid=True, **provenance
):
    """A serve run dir with a steady window, as serve writes one."""
    latency = {"ttft_ms": {"50": ttft, "90": 2 * ttft, "99": 3 * ttft}, "tpot_ms": {"50": 20.0, "90": 30.0, "99": 40.0}}
    rates = {"output_token_throughput": tok_s, "request_throughput": 2.0, "sessions_per_hour": 100.0}
    shape = {"chunk_gap_ms": {"50": 20.0, "99": 50.0}, "interactivity_p90_tok_s": 33.3, "workload_mix": MIX}
    steady = {"valid": True, "percentile_method": "nearest", **latency, **rates, **shape}
    doc = observed_run(spec=spec)
    doc["provenance"].update(engine=engine, engine_version="1.0")
    doc["provenance"].update({"gpu": "RTX PRO 6000", "finished": "2026-11-19T00:00:00+00:00", **provenance})
    server = {"name": engine, "tp": 8, "port": 8000, "extra": {engine: {"x": 1}}}
    doc["config"] = {"engine": server, "mode": {"mode": "serve", "concurrency": concurrency}}
    window = steady if valid else {"valid": False, "reason": "8 sessions for 4 agents"}
    serve = {"percentile_method": "nearest", "tpot_rule": TPOT_RULE}
    doc["summary"] = {"percentile_method": "linear", "serve": serve, "steady": window, "workload": {"plan_hash": plan}}
    doc.update(schema_version=RUN_SCHEMA_VERSION, run_status={"status": "ok", "reason": None})
    (Path(root) / name).mkdir(parents=True)
    (Path(root) / name / "run.json").write_text(json.dumps(doc))
    rows = [{"success": True, "session_id": f"{i}#0", "turn_index": 0, "input_tokens": 100 + i} for i in range(3)]
    (Path(root) / name / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return Path(root) / name


def docker_run(run_dir, image, edits):
    """A serve run dir as a container launch leaves it: no /proc view of the server, its argv in engine.json."""
    spec = {"container_id": run_dir.name, "image": image, "launch_spec": {"server_argv": ["vllm", "serve", "model"]}}
    (run_dir / "engine.json").write_text(json.dumps(spec))
    docker = {"provenance.server_env": "docker -e", "provenance.server_observed.process": {"why": "container"}}
    return edit_run(run_dir, {**docker, **edits})


def serving(*dirs, allow_method_mismatch=False):
    return compare.ServingComparison.of([compare.ServeRun.read(d) for d in dirs], allow_method_mismatch)


class ServingTable(unittest.TestCase):
    def test_ratio_direction(self):
        with tempfile.TemporaryDirectory() as td:
            table = serving(serving_run(td, "v"), serving_run(td, "s", "sglang", ttft=80.0, tok_s=1200.0))
        rows = {r["metric"]: r for r in table.rows}
        self.assertEqual((table.window, table.withheld), ("steady", {"vllm": [], "sglang": []}))
        self.assertAlmostEqual(rows["TTFT p50 ms"]["vs_first"][0], 1.25)
        self.assertAlmostEqual(rows["output tok/s"]["vs_first"][0], 1.2)
        self.assertIn("ratios: times better than vllm", table.render())

    def test_withhold_reasons(self):
        cases = {
            "plan p1 vs p2: not the same requests": {"plan": "p2"},
            "setup mode.concurrency: 8 vs 16": {"concurrency": 16},
            "gpu 'RTX PRO 6000' vs 'H200'": {"gpu": "H200"},
            "weights_revision 'dba1be0' vs 'x'": {"weights_revision": "x"},
            "server ran speculative_config 'off' vs 'on'": {"spec": "MTP"},
        }
        for reason, kw in cases.items():
            with self.subTest(reason), tempfile.TemporaryDirectory() as td:
                table = serving(serving_run(td, "v"), serving_run(td, "s", "sglang", **kw))
                self.assertEqual(table.withheld["sglang"], [reason])
                self.assertTrue(all(r["vs_first"] == [None] for r in table.rows))
                self.assertIn(f"WITHHELD sglang: {reason}", table.render())

    def test_setup_diff_defaults(self):
        a = {"engine": {"name": "vllm", "tp": 8, "image": "v", "extra": {"vllm": {"x": 1}}}, "run_name": "a"}
        b = {"engine": {"name": "sglang", "tp": 4, "image": "s", "extra": {"sglang": {"y": 2}}}, "run_name": "b"}
        self.assertEqual(compare.setup_diff(a, b), ["engine.tp: 8 vs 4"])
        # A run.json from before mode.pin_sampling ran at its default; mode.stall_abort_s only decides when to give up.
        self.assertEqual(compare.setup_diff({}, {"mode": {"pin_sampling": False, "stall_abort_s": 60.0}}), [])
        self.assertEqual(compare.setup_diff({}, {"mode": {"pin_sampling": True}}), ["mode.pin_sampling: False vs True"])

    def test_missing_evidence_incomplete(self):
        log = "provenance.server_observed.log."
        fields = ("summary.workload.plan_hash", "provenance.weights_revision", "provenance.gpu")
        for field in (*fields, log + "speculative_config", log + "chunked_prefill"):
            with self.subTest(field), tempfile.TemporaryDirectory() as td:
                a, b = serving_run(td, "a"), serving_run(td, "b", "sglang")
                for path in (a, b):
                    edit_run(path, {field: None})
                self.assertFalse(serving(a, b).complete)
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b", "sglang")
            edit_run(b, {"provenance.server_observed.process.env.OMP_NUM_THREADS": "3"})
            self.assertTrue(any("OMP_NUM_THREADS" in line for line in serving(a, b).withheld["sglang"]))

    def test_missing_window_incomplete(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b")
            edit_run(b, {"summary.steady.withheld": {"ttft_ms": "loop lag"}, "summary.steady.ttft_ms": None})
            self.assertFalse(serving(a, b).complete)
            edit_run(b, {"summary.steady": None})
            self.assertFalse(serving(a, b).complete)

    def test_docker_server_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b")
            for i, p in enumerate((a, b)):
                hardware = {"config.hardware": {"launcher": "docker", "visible_devices": str(i), "hf_home": str(p)}}
                docker_run(p, "engine@sha256:" + "a" * 64, {**hardware, "provenance.launch_env": {"HF_HOME": str(p)}})
            self.assertTrue(serving(a, b).complete)
            (b / "engine.json").unlink()
            self.assertFalse(serving(a, b).complete)

    def test_docker_process_from_launch(self):
        launch = {"container_id": "c1", "image": "engine@sha256:" + "a" * 64}
        launch["launch_spec"] = {"server_argv": ["vllm", "serve", "model"]}
        process = {"argv": ["vllm", "serve", "model"], "env": {"HF_HOME": "/hf"}, "image": launch["image"]}
        for observed in (None, {}):
            with self.subTest(observed=observed), tempfile.TemporaryDirectory() as td:
                run_dir = serving_run(td, "a")
                edit_run(run_dir, {"provenance.server_env": "docker -e", "provenance.launch_env": {"HF_HOME": "/hf"}})
                doc = json.loads((run_dir / "run.json").read_text())
                if observed is None:
                    del doc["provenance"]["server_observed"]
                else:
                    doc["provenance"]["server_observed"] = observed
                (run_dir / "run.json").write_text(json.dumps(doc))
                (run_dir / "engine.json").write_text(json.dumps(launch))
                run = compare.ServeRun.read(run_dir).run
                self.assertEqual(run["provenance"]["server_observed"], {"process": process})
                self.assertEqual(compare.server_facts(run)["argv"], ["vllm", "serve", "model"])

    def test_cut_record_refused(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b", "sglang")
            with open(b / "requests.jsonl", "a") as rows:
                rows.write('{"success": true, "session_id": "9#0", "turn_ind')
            with self.assertRaisesRegex(ConfigError, f"{b / 'requests.jsonl'}:4 is not JSON"):
                serving(a, b)
            (b / "run.json").write_text('{"config": {"engine": {"name": "sg')
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
                compare.main([str(b), str(a), "--json", str(Path(td) / "report.json")])
        self.assertEqual(str(stop.exception), f"{b / 'run.json'} is not JSON")

    def test_serve_pair_output(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b", weights_revision="x")
            text = run([a, b, "--json", Path(td) / "report.json"])
            report = json.loads((Path(td) / "report.json").read_text())
        self.assertEqual([r["label"] for r in report["serving"]["runs"]], ["b", "a"])
        self.assertTrue(text.startswith("SERVER DIFF weights_revision: 'dba1be0' vs 'x'\nSERVING window steady"), text)
        for grid_line in ("ratios are withheld", "WARNING: baseline older", "vLLM 2026-11-19"):
            self.assertNotIn(grid_line, text)

    def test_mutable_docker_tag(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b")
            tag = "example/vllm:latest"
            build = f"image {tag} sha256:" + "a" * 64
            for p in (a, b):
                docker_run(p, tag, {"provenance.launch_env": {}, "provenance.engine_build": build})
            for digest, expected in (("a" * 64, True), ("b" * 64, False), ("abc", False), (None, False)):
                with self.subTest(digest=digest):
                    build = f"image {tag} sha256:{digest}" if digest else None
                    edit_run(b, {"provenance.engine_build": build})
                    self.assertEqual(serving(a, b).complete, expected)
            edit_run(a, {"provenance.engine_build": None})
            self.assertFalse(serving(a, b).complete)

    def test_process_env_absences(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b", "sglang")
            edit_run(
                a, {"provenance.inherited_env": {"NCCL_ALGO": "Tree"}, "provenance.server_observed.process.env": {}}
            )
            for actual, expected in (({"NCCL_ALGO": "Tree"}, False), ({}, True)):
                edit_run(b, {"provenance.server_observed.process.env": actual})
                self.assertEqual(serving(a, b).complete, expected)
            edit_run(a, {"provenance.server_observed.process.env": None})
            (a / "engine.json").write_text(json.dumps({"launch_spec": {"env_drop": ["NCCL_ALGO"]}}))
            self.assertTrue(serving(a, b).complete)
            edit_run(a, {"provenance.launch_env": {"NCCL_ALGO": "Ring"}})
            self.assertFalse(serving(a, b).complete)

    def test_window_metrics_required(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b", "sglang")
            bad = {"ttft_ms.90": None, "tpot_ms.99": None, "request_throughput": "x", "output_token_throughput": True}
            bad.update(sessions_per_hour=float("nan"), interactivity_p90_tok_s=float("inf"))
            for key, value in bad.items():
                with self.subTest(key=key):
                    original = (b / "run.json").read_bytes()
                    edit_run(b, {"summary.steady." + key: value})
                    self.assertFalse(serving(a, b).complete)
                    (b / "run.json").write_bytes(original)
            edit_run(b, {"summary.steady.chunk_gap_ms": None})
            self.assertTrue(serving(a, b).complete)
            for path in (a, b):
                edit_run(path, {"summary.steady": {"valid": True, "percentile_method": "nearest"}})
            self.assertFalse(serving(a, b).complete)

    def test_single_token_workload(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b", "sglang")
            steady = {"tpot_ms": None, "interactivity_p90_tok_s": None, "start_s": 1, "end_s": 3, "requests_inside": 1}
            row = {"success": True, "turn_index": 0, "input_tokens": 10, "itl_ms": []}
            rows = [
                {**row, "session_id": str(s), "output_tokens": n, "sent_at_ms": s, "completed_at_ms": s + 5}
                for n, s in ((8, 0), (1, 1500))
            ]
            for path in (a, b):
                edit_run(path, {f"summary.steady.{k}": v for k, v in steady.items()})
                (path / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertTrue(serving(a, b).complete)
            edit_run(a, {"summary.steady.ttft_ms.50": 0.0})
            self.assertEqual(serving(a, b).rows[0]["values"][0], 0.0)
            rows[-1]["output_tokens"] = 2
            (b / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertFalse(serving(a, b).complete)

    def test_whole_serve_window(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serving_run(td, "a"), serving_run(td, "b", "sglang")
            for path in (a, b):
                file = path / "run.json"
                doc = json.loads(file.read_text())
                del doc["summary"]["steady"]
                doc["summary"]["serve"].update(
                    n=3, ttft_ms={"p50": 0.0, "p90": 2, "p99": 3}, tpot_ms=None, tok_s=3.0, req_s=3.0
                )
                file.write_text(json.dumps(doc))
                rows = [dict(row, output_tokens=1) for row in compare.read_rows(path)]
                (path / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            table = serving(a, b)
            self.assertTrue(table.complete)
            self.assertEqual((table.rows[0]["values"], table.rows[0]["vs_first"]), ([0.0, 0.0], [None]))
            edit_run(b, {"summary.serve.n": 4})
            self.assertFalse(serving(a, b).complete)
            edit_run(b, {"summary.serve.n": 3, "summary.serve.ttft_ms.p90": None})
            self.assertFalse(serving(a, b).complete)

    def test_forced_serving_rule_diff(self):
        with tempfile.TemporaryDirectory() as td:
            runs = serving_run(td, "base"), serving_run(td, "changed"), serving_run(td, "other", plan="p2")
            edit_run(runs[1], {"summary.serve.percentile_method": "linear"})
            strict, forced = serving(*runs), serving(*runs, allow_method_mismatch=True)
        diff = "serve.percentile_method: 'nearest' vs 'linear'"
        self.assertEqual(strict.withheld["changed"], [f"rule {diff}"])
        self.assertTrue(all(r["vs_first"] == [None, None] for r in strict.rows))
        self.assertTrue(all(r["vs_first"] == [1.0, None] for r in forced.rows))
        self.assertEqual(forced.withheld["other"], ["plan p1 vs p2: not the same requests"])
        self.assertIn(f"RULE DIFF {diff}; forced by allow_method_mismatch (base vs changed)\n", forced.render())
        self.assertEqual(forced.to_json()["forced_rules"], {"changed": [diff]})

    def test_chunk_gap_same_engine_only(self):
        with tempfile.TemporaryDirectory() as td:
            across = serving(serving_run(td, "v"), serving_run(td, "s", "sglang"))
            within = serving(serving_run(td, "v2"), serving_run(td, "v3", ttft=80.0))
        gap = {r["metric"]: r for r in across.rows}["chunk gap p50 ms"]
        self.assertEqual((gap["values"], gap["vs_first"]), ([20.0, 20.0], [None]))
        self.assertIn(f"NOTE {compare.CHUNK_GAP_ACROSS_ENGINES}", across.render())
        self.assertEqual({r["metric"]: r for r in within.rows}["chunk gap p50 ms"]["vs_first"], [1.0])

    def test_uncached_prefill_same_engine_only(self):
        def uncached(d, p50):
            served = {"p10": 1, "p50": p50, "p90": 9000, "mean": float(p50)}
            return edit_run(d, {"summary.steady.workload_mix.uncached_prefill_tokens": served})

        with tempfile.TemporaryDirectory() as td:
            across = serving(uncached(serving_run(td, "v"), 762), uncached(serving_run(td, "s", "sglang"), 699))
            within = serving(uncached(serving_run(td, "v2"), 762), uncached(serving_run(td, "v3"), 699))
        self.assertEqual(across.withheld["sglang"], [])
        self.assertIn("mix uncached_prefill_tokens p50: 762 vs 699", within.withheld["v3"])

    def test_invalid_window_has_no_numbers(self):
        with tempfile.TemporaryDirectory() as td:
            table = serving(serving_run(td, "v"), serving_run(td, "s", "sglang", valid=False))
        self.assertEqual(table.invalid, {"sglang": "8 sessions for 4 agents"})
        self.assertTrue(all(r["values"][1] is None and r["vs_first"] == [None] for r in table.rows))

    def test_sglang_env_diff(self):
        log = startup_log(SGLANG_LOG, "sglang")
        envs = {"SGLANG_ENABLE_TORCH_COMPILE": "0", "SGL_KERNEL_ENABLE_FP8": "1"}, {"SGLANG_ENABLE_TORCH_COMPILE": "1"}
        with tempfile.TemporaryDirectory() as td:
            runs = []
            for name, env in zip("ab", envs):
                seen = {"provenance.server_observed.process.env": env, "provenance.server_observed.log": log}
                runs.append(edit_run(serving_run(td, name, "sglang"), seen))
            table = serving(*runs)
        diffs = ["SGLANG_ENABLE_TORCH_COMPILE: '0' vs '1'", "SGL_KERNEL_ENABLE_FP8: not observed in one run"]
        self.assertEqual(table.withheld["b"], [f"server env {d}" for d in diffs])
        self.assertTrue(all(r["vs_first"] == [None] for r in table.rows))


def logged_run(root, name, engine, log_text):
    """A serve run whose startup log observe.log_settings read, as a launched server's is."""
    log = Path(root) / f"{name}.log"
    log.write_text(log_text)
    return edit_run(
        serving_run(root, name, engine), {"provenance.server_observed.log": observe.log_settings(log, engine)}
    )


class EffectiveSetup(unittest.TestCase):
    VLLM = (
        "non-default args: {'max_num_seqs': 64, 'max_num_batched_tokens': 8192, 'model_tag': 'm', 'model': 'm'}\n"
        "Initializing a V1 LLM engine (v0.31.0) with config: model='m', speculative_config=None, "
        "tensor_parallel_size=8, pipeline_parallel_size=1, data_parallel_size=1, enable_prefix_caching=True, "
        "chunked_prefill_enabled=True\nChunked prefill is enabled with max_num_batched_tokens=8192.\n"
        "GPU KV cache size: 1,234,567 tokens\n"
        "compilation_config={'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 32, 64], 'max_cudagraph_capture_size': 64}\n"
    )
    SGLANG = (
        "server_args={'model_path': 'm', 'tp_size': 8, 'pp_size': 1, 'dp_size': 1, 'ep_size': 1, "
        "'chunked_prefill_size': 8192, 'disable_radix_cache': False, 'speculative_algorithm': None}\n"
        "max_total_num_tokens=1200000, chunked_prefill_size=8192, max_running_requests=64\n"
        "Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 16, 32, 64]\n"
    )

    def test_two_engines_must_run_one_setup(self):
        vllm_spec = ("speculative_config=None", "speculative_config=SpeculativeConfig(method='eagle')")
        sglang_spec = ("'speculative_algorithm': None", "'speculative_algorithm': 'EAGLE'")
        offloads = ("'model': 'm'}", "'model': 'm', 'kv_offloading_size': 64.0}")
        hicache = ("'dp_size': 1,", "'dp_size': 1, 'enable_hierarchical_cache': True,")
        fewer_slots = ("max_running_requests=64", "max_running_requests=48")
        fewer_graphs = ("bs=[1, 2, 4, 8, 16, 32, 64]", "bs=[1, 2, 4, 8, 16, 32]")
        smaller_pool = ("max_total_num_tokens=1200000", "max_total_num_tokens=1100000")
        kv_pool = "server KV pool 1234567 vs 1100000 tokens, over 5% apart: pin both with engine.kv_cache_tokens"
        cases = {
            "one setup": (None, None, []),
            "data parallel": (None, ("'dp_size': 1", "'dp_size': 2"), ["server ran data_parallel_size 1 vs 2"]),
            "spec on one": (None, sglang_spec, ["server ran speculative_config 'off' vs 'on'"]),
            "spec on both": (vllm_spec, sglang_spec, [compare.SPEC_ACROSS_ENGINES]),
            "max running": (None, fewer_slots, ["server ran max_running 64 vs 48"]),
            "graph batch": (None, fewer_graphs, ["server ran graph_max_batch 64 vs 32"]),
            "kv pool": (None, smaller_pool, [kv_pool]),
            "cpu kv tier on one": (offloads, None, ["server ran cpu_kv_tier True vs False"]),
            "cpu kv tier on both": (offloads, hicache, [compare.CPU_KV_ACROSS_ENGINES]),
        }
        for case, (vllm_edit, sglang_edit, reasons) in cases.items():
            edits = zip((self.VLLM, self.SGLANG), (vllm_edit, sglang_edit))
            vllm, sglang = (log.replace(*edit) if edit else log for log, edit in edits)
            with self.subTest(case), tempfile.TemporaryDirectory() as td:
                table = serving(logged_run(td, "v", "vllm", vllm), logged_run(td, "s", "sglang", sglang))
                self.assertEqual(table.withheld["sglang"], reasons)

    def test_runtime_env_and_unread_log(self):
        paths = ("TORCHINDUCTOR_CACHE_DIR", "TORCH_HOME", "NCCL_DEBUG_FILE", "PYTORCH_KERNEL_CACHE_PATH")
        env = {"CUDA_HOME": "/x/cu13", "NCCL_ALGO": "ring", "TMPDIR": "/t", **dict.fromkeys(paths, "/c")}
        ran = {"config.engine.env": env, "provenance.server_observed.process.env": env}
        unread = {"provenance.server_observed.log": {"why": "no server log: qbench did not start the server"}}
        unseen = "server setup not observed in s (no startup log, as for an attached server)"
        for edit, reason in ((ran, "engine.env NCCL_ALGO None vs 'ring'"), (unread, unseen)):
            with self.subTest(reason), tempfile.TemporaryDirectory() as td:
                ours = edit_run(logged_run(td, "s", "sglang", self.SGLANG), edit)
                self.assertEqual(serving(logged_run(td, "v", "vllm", self.VLLM), ours).withheld["sglang"], [reason])

    def test_prompt_lengths_match(self):
        def rows(run_dir, *entries):
            # An entry is (session, prompt tokens, success[, planned digest]); one plan salts a session alike in each
            # run, unless the entry names another digest.
            records = (
                dict(success=ok, session_id=s, turn_index=0, input_tokens=n, planned_digest=(*d, f"plan-{s}")[0])
                for s, n, ok, *d in entries
            )
            (run_dir / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

        cases = {
            "same": ([("a", 10, True), ("b", 20, True)], [("b", 20, True), ("a", 10, True), ("c", 5, True)], []),
            "templated": ([("a", 10, True), ("b", 20, True)], [("a", 10, True), ("b", 23, True)], ["[20] vs [23]"]),
            "salted differently": ([("a", 10, True, "a-run1")], [("a", 12, True, "a-run2")], ["set workload.salt_run"]),
            "failed rows do not join": ([("a", 10, True)], [("a", 12, False)], ["no completed request of one run"]),
        }
        for case, (ref, ours, reasons) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as td:
                v, sg = logged_run(td, "v", "vllm", self.VLLM), logged_run(td, "s", "sglang", self.SGLANG)
                rows(v, *ref)
                rows(sg, *ours)
                withheld = serving(v, sg).withheld["sglang"]
                self.assertEqual(len(withheld), len(reasons))
                for why, fragment in zip(withheld, reasons):
                    self.assertIn(fragment, why)

    def test_cudagraph_off_needs_no_capture(self):
        eager_vllm = self.VLLM.replace(
            "'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 32, 64], 'max_cudagraph_capture_size': 64",
            "'cudagraph_capture_sizes': [], 'max_decode_cudagraph_capture_requests': 512",
        )
        eager_sglang = self.SGLANG.replace("Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 16, 32, 64]\n", "")
        captured = "server captured CUDA graphs [1, 2, 4, 8, 16, 32, 64] in {}, whose engine.cudagraph is false"
        cases = {
            "neither captured": (eager_vllm, eager_sglang, []),
            "vLLM captured": (self.VLLM, eager_sglang, ["server ran graph_max_batch 64 vs 0", captured.format("v")]),
            "both captured": (self.VLLM, self.SGLANG, [captured.format("v"), captured.format("s")]),
        }
        for case, (vllm, sglang, reasons) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as td:
                runs = [logged_run(td, "v", "vllm", vllm), logged_run(td, "s", "sglang", sglang)]
                for run_dir in runs:
                    edit_run(run_dir, {"config.engine.cudagraph": False})
                self.assertEqual(serving(*runs).withheld["sglang"], reasons)

    def test_output_lengths_match(self):
        def single_turn(root, name, engine, log, lengths, **mode):
            run_dir = logged_run(root, name, engine, log)
            serve = {"n": 4, "percentile_method": "linear", "tpot_rule": TPOT_RULE, "tok_s": 1e3, "req_s": 4.0}
            serve.update(
                ttft_ms={"p50": 50.0, "p90": 60.0, "p99": 70.0}, tpot_ms={"p50": 10.0, "p90": 11.0, "p99": 12.0}
            )
            summary = {"percentile_method": "linear", "serve": serve, "workload": {"plan_hash": "p1"}}
            pool = {"provenance.server_observed.log.kv_cache_tokens": [1200000]}
            edit_run(run_dir, {"summary": summary, "config.mode": {"mode": "serve", "concurrency": 8, **mode}, **pool})
            rows = [
                {"success": True, "request_index": i, "input_tokens": 100 + i}
                | ({} if length is None else {"output_tokens": length})
                for i, length in enumerate(lengths)
            ]
            (run_dir / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            return run_dir

        unrecorded = "output tokens: none recorded for a request both runs completed, and unpinned in v, s"
        cases = {
            "one engine stopped early": ([256] * 4, [64] * 4, {}, ["p50: 256 vs 64", "mean: 256 vs 64"]),
            "within 5%": ([100] * 4, [104] * 4, {}, []),
            "unrecorded and unpinned": ([None] * 4, [None] * 4, {}, [unrecorded]),
            "unrecorded but pinned": ([None] * 4, [None] * 4, {"exact_output_length": True}, []),
        }
        for case, (ours, theirs, mode, reasons) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as td:
                v = single_turn(td, "v", "vllm", self.VLLM, ours, **mode)
                sg = single_turn(td, "s", "sglang", self.SGLANG, theirs, **mode)
                withheld = serving(v, sg).withheld["sglang"]
                self.assertEqual(len(withheld), len(reasons), withheld)
                for why, fragment in zip(withheld, reasons):
                    self.assertTrue(why.startswith("mix output tokens") and fragment in why, why)


def logit_row(i, argmax, gap, logprob, ties=None):
    logits = {"argmax": argmax, "top2_gap": gap, "logprob": logprob}
    return {"request_index": i, "logits": logits if ties is None else {**logits, "near_tie_tokens": ties}}


REF = [logit_row(0, [5, 6, 7, 8], [2.0, 0.05, 1.0, 3.0], [-0.1, -0.2, -0.3, -0.4], {"1": [6, 9]})]


class Agreement(unittest.TestCase):
    def test_flip_inside_near_tie(self):
        gaps = [0, 0, 0, 0]
        near = [logit_row(0, [5, 9, 7, 8], gaps, [-0.1, -0.25, -0.3, -0.4])]
        hard = [logit_row(0, [5, 6, 9, 8], gaps, [-0.1, -0.2, -0.3, -0.9])]
        # One bf16 step is a near tie, one past it is not.
        step = [logit_row(0, [5, 6], [0.125, 0.126], [-0.1, -0.2], {"0": [5, 9], "1": [6, 9]})]
        close, distant = [logit_row(0, [0], [0.05], [-0.7])], [logit_row(0, [2], [1.0], [-0.7])]
        # The reference kept no tie tokens for its close position 0; position 1 is no tie.
        untold = [logit_row(0, [1, 1], [0.0, 2.0], [-0.5, -0.5])]
        cases = {
            "identical": (REF, REF, "PASS"),
            "inside the tie": (near, REF, "PASS"),
            "a hard flip": (hard, REF, "FAIL"),
            "one bf16 step": ([logit_row(0, [9, 6], [0, 0], [-0.1, -0.2])], step, "PASS"),
            "past one bf16 step": ([logit_row(0, [5, 9], [0, 0], [-0.1, -0.2])], step, "FAIL"),
            "a close top two with no tie set": (distant, close, "WITHHELD"),
            "a winner outside the tie set": (distant, [logit_row(0, [0], [0.05], [-0.7], {"0": [0, 1]})], "FAIL"),
            "a winner inside the tie set": (distant, [logit_row(0, [0], [0.05], [-0.7], {"0": [0, 1, 2]})], "PASS"),
            "an unresolved flip beside a hard one": ([logit_row(0, [2, 2], [0, 0], [-0.5, -0.5])], untold, "FAIL"),
            "another prompt": ([logit_row(1, [5, 6, 7, 8], gaps, [-0.1, -0.2, -0.3, -0.4])], REF, "WITHHELD"),
            "fewer positions": ([logit_row(0, [5, 6], [0, 0], [-0.1, -0.2])], REF, "WITHHELD"),
        }
        for case, (ours, ref, verdict) in cases.items():
            with self.subTest(case):
                self.assertEqual(compare.logit(ours, ref)[-1]["verdict"], verdict)
        self.assertEqual(compare.logit(near, REF)[-1]["near_tie_flips"], 1)
        rows = compare.logit(hard, REF)
        self.assertAlmostEqual(rows[-1]["delta_max"], 0.5)
        text = compare.render_agreement(rows)
        self.assertEqual(text[0], "DISAGREE req 0 pos=2 reference_gap=1.0000 reference=7 ours=9")
        self.assertEqual(text[-1], "FIDELITY verdict=FAIL hard_disagreements=1")

    def test_delta_p95_linear(self):
        ours = [logit_row(0, [5, 6, 7, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -10.4])]
        self.assertAlmostEqual(compare.logit(ours, REF)[-1]["delta_p95"], 8.5)

    def test_band_worst_floor(self):
        one_flip = [logit_row(0, [5, 9, 7, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -0.4])]
        two_flips = [logit_row(0, [1, 9, 7, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -0.4])]
        short = [logit_row(0, [5, 6], [0, 0], [-0.1, -0.2])]
        for case, rows, floors, verdict in (
            ("inside the worst floor", one_flip, [REF, two_flips], "PASS"),
            ("above the floor", two_flips, [one_flip], "FAIL"),
            ("a floor at other positions", one_flip, [short], "WITHHELD"),
        ):
            with self.subTest(case):
                self.assertEqual(compare.band_counts(rows, REF, floors)["verdict"], verdict)
        row = compare.band_counts(one_flip, REF, [REF, two_flips])
        line = "BAND verdict=PASS flips=1 floor=2 floor_flips=0,2 positions=4"
        self.assertEqual(compare.render_agreement([row]), [line])

    def test_band_per_cell(self):
        def grid(first, second):
            return [
                {**logit_row(i, ids, [0.0, 0.0], [-0.7, -0.7]), "cell": {"ctx": 3, "bs": bs, "tp": 1}}
                for i, (bs, ids) in enumerate(((1, first), (2, second), (2, [0, 0])))
            ]

        row = compare.band_counts(grid([1, 1], [0, 0]), grid([0, 0], [0, 0]), [grid([0, 0], [1, 1])])
        self.assertEqual((row["flips"], row["floor"], row["verdict"]), (2, 2, "FAIL"))
        self.assertIn("BAND cell=3x1 flips=2 floor=0", compare.render_agreement([row]))


class FidelityCoverage(unittest.TestCase):
    """compare's verdicts on run dirs: every prompt and position present, the run's own plan, one checkpoint."""

    PARENT, CHILD = "sha256:" + "a" * 64, "sha256:" + "b" * 64

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_dir(self, name, prompts=("first", "second"), positions=2, status="ok", version="test", *,
                plan=("first", "second"), engine="vllm", dtype="bfloat16", observed=None, checkpoint=PARENT,
                layers=None, derivation=None, rule=CHECKPOINT_RULE, extra=None, provenance=None,
                edit=None):  # fmt: skip
        path = self.root / name
        path.mkdir()
        started = f"2026-11-28T00:00:00.{len(list(self.root.iterdir())):06d}+00:00"
        scored = {"scored_checkpoint": checkpoint, "scored_checkpoint_rule": rule, "scored_derivation": derivation}
        prov = {"started": started, "finished": "2026-11-29T00:00:00+00:00", "engine_version": version, **scored}
        cfg = {"name": engine, "tp": 1, "dtype": dtype, "layers": layers, "extra": extra or {}}
        grid = {"events": [], "score_plan": {"3x2": list(plan)}, "score_dtype": observed or dtype}
        run = {
            "config": {"engine": cfg, "grid": {"cells": [[3, 2]]}, "mode": {"return_outputs": "logits"}},
            "provenance": prov | (provenance or {}),
            "run_status": {"status": status},
            "summary": {"grid": grid},
        }
        (path / "run.json").write_text(json.dumps(run))
        scores = {"argmax": [1] * positions, "top2_gap": [1.0] * positions, "logprob": [-0.5] * positions}
        if engine == "reference":
            scores["cuda_matmul_precision"] = "ieee"
        cell = {"ctx": 3, "bs": 2, "tp": 1, "phase": "logits"}
        rows = [{"success": True, "sent_digest": p, "cell": cell, "logits": dict(scores)} for p in prompts]
        if edit:
            edit(rows)
        (path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(path)

    def verdicts(self, args, exit_code):
        out = self.root / "report.json"
        with mock.patch("builtins.print"):
            try:
                compare.main([*args, "--json", str(out)])
                code = 0
            except SystemExit as stop:
                code = stop.code
        self.assertEqual(code, exit_code)
        return [r["verdict"] for r in json.loads(out.read_text())["agreement"] if "verdict" in r]

    def anchor(self, name="anchor", **kw):
        return self.run_dir(name, engine="reference", dtype="float32", **kw)

    def test_full_evidence_passes(self):
        cut = {"parent": self.PARENT, "child": self.CHILD, "layers": 13}
        ours = self.run_dir("ours", dtype="auto", observed="bfloat16", checkpoint=self.CHILD, derivation=cut)
        floor = self.run_dir("floor", engine="reference", layers=13)
        self.assertEqual(self.verdicts([ours, self.anchor(layers=13), "--floor", floor], 0), ["PASS", "PASS"])
        clone = ["first", "first"]  # a plan that repeats its prompt scores it twice
        runs = [self.run_dir("clone", clone, plan=clone), self.anchor("clone-anchor", prompts=clone, plan=clone)]
        floor = self.run_dir("clone-floor", clone, plan=clone, engine="reference")
        self.assertEqual(self.verdicts([*runs, "--floor", floor], 0), ["PASS", "PASS"])

    def test_incomplete_run_withheld(self):
        good = self.run_dir("good")
        cases = {
            "a position short": {"positions": 1},
            "a prompt short": {"prompts": ["first"]},
            "failed": {"status": "failed"},
            "no engine version": {"version": None},
            "out of plan order": {"prompts": ["second", "first"]},
            "a negative top-two gap": {"edit": lambda rows: rows[0]["logits"].update(top2_gap=[-1.0, 1.0])},
            "a positive log probability": {"edit": lambda rows: rows[0]["logits"].update(logprob=[1.0, -0.5])},
            "before the checkpoint allow-list": {"rule": None},
            "load_format pt": {"extra": {"vllm": {"load_format": "pt"}}},
            "no verified checkpoint": {"checkpoint": None},
            "no start time": {"provenance": {"started": None}},
        }
        for case, kw in cases.items():
            bad = self.run_dir(case, **kw)
            for pair in ([bad, good], [good, bad]):
                with self.subTest(case, first=pair[0]):
                    self.assertEqual(self.verdicts(pair, 1), ["WITHHELD"])
        legacy = str(self.root / "before the checkpoint allow-list")
        self.verdicts([legacy, good], 1)
        reason = json.loads((self.root / "report.json").read_text())["agreement"][0]["reason"]
        self.assertEqual(reason, f"{legacy}: scored before the checkpoint allow-list; rescore")

    def test_anchor_rules(self):
        ours, anchor, floor = self.run_dir("ours"), self.anchor(), self.run_dir("floor", engine="reference")
        cut = {"parent": self.PARENT, "child": self.PARENT, "layers": 13}
        copied = str(shutil.copytree(anchor, self.root / "archive"))
        cases = {
            "an unresolved candidate dtype": (self.run_dir("auto", dtype="auto"), anchor, ["PASS", "WITHHELD"]),
            "a bfloat16 anchor": (ours, self.run_dir("bf16", engine="reference"), ["PASS", "WITHHELD"]),
            "an anchor without a checkpoint": (ours, self.anchor("legacy", checkpoint=None), ["WITHHELD", "WITHHELD"]),
            "the anchor as the candidate": (anchor, anchor, ["WITHHELD", "WITHHELD"]),
            "an archived copy of the anchor": (copied, anchor, ["WITHHELD", "WITHHELD"]),
            "a cut without its own lineage": (
                self.run_dir("cut", checkpoint=self.CHILD, derivation=cut),
                self.anchor("cut-anchor", layers=13),
                ["WITHHELD", "WITHHELD"],
            ),
        }
        for case, (candidate, reference, verdicts) in cases.items():
            with self.subTest(case):
                self.assertEqual(self.verdicts([candidate, reference, "--floor", floor], 1), verdicts)

    def test_floor_rules(self):
        ours, anchor, first = self.run_dir("ours"), self.anchor(), self.run_dir("first", engine="reference")
        tf32 = {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}
        cases = {
            "a vllm floor": {"engine": "vllm"},
            "another checkpoint": {"checkpoint": self.CHILD},
            "another dtype": {"dtype": "float16"},
            "another layer cut": {"layers": 4},
            "another reference version": {"version": "other"},
            "other prompts": {"prompts": ["first", "third"]},
            "before the checkpoint allow-list": {"rule": None},
            "tf32 on the last prompt": {"edit": lambda rows: rows[-1]["logits"].update(cuda_matmul_precision="tf32")},
            "tf32 forced by the environment": {"provenance": {"inherited_env": tf32}},
        }
        for case, kw in cases.items():
            floor = self.run_dir(case, **{"engine": "reference", **kw})
            with self.subTest(case):
                args = [ours, anchor, "--floor", first, "--floor", floor]
                self.assertEqual(self.verdicts(args, 1), ["PASS", "WITHHELD"])

    def test_band_exit_code(self):
        def flipped(rows):
            rows[0]["logits"].update(argmax=[2, 1])

        ours, anchor = self.run_dir("ours", edit=flipped), self.anchor()
        floor = self.run_dir("floor", engine="reference", edit=flipped)
        self.assertEqual(self.verdicts([ours, anchor], 1), ["FAIL"])
        self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 0), ["FAIL", "PASS"])


# A matched run needs a server qbench launches, and none is started here; cpu keeps the GPU checks out of it.
XVAL_SETS = ["hardware.backend=cpu"]
ENGINES = ["vllm", "sglang"]
POINT = "xval-concurrency8-graph_max_batch64"


def xval_yaml(root: Path) -> Path:
    """A copy of the xval run yaml with one matrix point, in a configs/ tree that links the repo's other configs."""
    runs = root / "configs" / "runs"
    runs.mkdir(parents=True)
    for entry in (REPO / "configs").iterdir():
        if entry.name != "runs":
            (root / "configs" / entry.name).symlink_to(entry)
    text = (REPO / "configs" / "runs" / "xval-llama-terminalbench.yaml").read_text()
    path = runs / "xval.yaml"
    path.write_text(text + "matrix:\n  mode.concurrency+engine.graph_max_batch:\n  - [8, 64]\n")
    return path


class Xval(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.yaml = xval_yaml(Path(root.name))
        store = Path(root.name, "store")
        self.sidecar = helpers.publish_trace(store, "terminalbench89", helpers.agent_sessions(sessions=8))
        env = {"QBENCH_TRACE_ROOT": str(store), "XDG_CACHE_HOME": str(Path(root.name, "cache"))}
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)

    def argv(self, *extra):
        sets = [a for s in XVAL_SETS for a in ("--set", s)]
        return [str(self.yaml), "--engines", ",".join(ENGINES), "--allow-unverified", *sets, *map(str, extra)]

    def archive_named_run(self, root, engine, concurrency=8):
        pin = {"config.trace": self.sidecar, "config.workload": {"trace": f"terminalbench89@{self.sidecar['sha256']}"}}
        name = f"xval-{engine}-concurrency{concurrency}-graph_max_batch64"
        run_dir = serving_run(root, name, engine, concurrency=concurrency)
        # What xval asks of a serve point, as the runs it makes record it.
        shape = {
            "config.mode.pin_sampling": True,
            "config.engine.settings": "matched",
            "config.engine.graph_max_batch": 64,
        }
        return edit_run(run_dir, {**pin, **shape, "provenance.trace_sha256": self.sidecar["sha256"]}) / "run.json"

    def test_documented_h200_command(self):
        doc = (REPO / "docs" / "xval.md").read_text()
        command = doc.split(f"qbench xval configs/runs/xval-llama-terminalbench.yaml --engines {','.join(ENGINES)}")[1]
        command = command.split("```")[0].replace("\\\n", " ").replace("<local Llama-3.1-8B-Instruct dir>", "/llama")
        for name, value in (("$C", "/cache"), ("$V", "/venv-vllm"), ("$S", "/venv-sglang")):
            command = command.replace(name, value)
        argv = shlex.split(command)
        envs = [item for item in argv if ":engine.env=" in item]
        self.assertEqual([e.partition(":")[0] for e in envs], ENGINES)
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(xval.main(self.argv("--results-dir", td, "--dry-run", *argv)), 0)
        knob = envs[1].replace("{", "{TORCHINDUCTOR_MAX_AUTOTUNE: 1, ", 1)
        sets = xval.EngineSets.parse([*XVAL_SETS, envs[0], knob], ENGINES)
        with self.assertRaisesRegex(ConfigError, "engine.env: runtime settings differ"):
            xval.plan_points(self.yaml, ENGINES, sets, True)

    def test_engine_prefix_scope(self):
        sets = xval.EngineSets.parse(["mode.warmup=1", "sglang:engine.image=s:1", "vllm:engine.port=9"], ENGINES)
        self.assertEqual(sets.shared, ("mode.warmup=1",))
        self.assertEqual(sets.scoped, {"vllm": ["engine.port=9"], "sglang": ["engine.image=s:1"]})
        for item in ("sglang:mode.concurrency=4", "engine.name=vllm", "trtllm:engine.port=1"):
            with self.subTest(item), self.assertRaises(ConfigError):
                xval.EngineSets.parse([item], ENGINES)

    def test_loose_serve_point_refused(self):
        unset = "mode.concurrency+engine.graph_max_batch=[[8, null]]"
        for item, why in (
            ("mode.pin_sampling=false", "needs mode.pin_sampling=true"),
            ("engine.settings=stock", "needs engine.settings=matched"),
            (unset, "needs engine.graph_max_batch"),
            ("workload.salt_run=null", "needs workload.salt_run set"),
        ):
            sets = xval.EngineSets.parse([*XVAL_SETS, item], ENGINES)
            with self.subTest(item), self.assertRaisesRegex(ConfigError, why):
                xval.plan_points(self.yaml, ENGINES, sets, True)
        eager = xval.EngineSets.parse([*XVAL_SETS, unset, "engine.cudagraph=false"], ENGINES)
        self.assertEqual(len(xval.plan_points(self.yaml, ENGINES, eager, True)), 1)

    def test_preflight_stops_before_runs(self):
        for item, why in (
            ("mode.concurrency+engine.graph_max_batch=[[8, 100]]", "graph_max_batch=100"),
            ("engine.instrumentation=torch", "instrumentation=torch"),
            (None, "already holds a run"),
        ):
            with self.subTest(why), tempfile.TemporaryDirectory() as td:
                if item is None:
                    serving_run(td, "xval-sglang-concurrency8-graph_max_batch64", "sglang")
                argv = self.argv("--results-dir", td, *(["--set", item] if item else []))
                with mock.patch.object(xval.runner, "run_one") as runs, self.assertRaises(SystemExit) as stop:
                    xval.main(argv)
                runs.assert_not_called()
                self.assertIn(why, str(stop.exception.code))

    def test_failed_run_exit_code(self):
        # The runner goes on past a failed run and prints it as it fails (tests/contracts/test_runner.py KeepGoing),
        # so one engine failing still leaves the next one its run.
        names = [f"xval-{e}-concurrency8-graph_max_batch64" for e in ENGINES]
        stopped = [xval.runner.Failed(names[0], "failed", "TimeoutError: server never healthy", 1)]
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(xval.runner, "run_configs", return_value=stopped) as runs,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = xval.main(self.argv("--results-dir", td))
        self.assertEqual(([c.run_name for c in runs.call_args.args[0]], code), (names, 1))

    def test_report_only_missing_run(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"QBENCH_TRACE_ROOT": ""}):
            self.archive_named_run(td, "vllm")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(xval.main(self.argv("--report-only", "--results-dir", td)), 1)
            report = json.loads((Path(td) / "compare" / f"xval-{POINT}.json").read_text())
        self.assertEqual(report["missing"], ["xval-sglang-concurrency8-graph_max_batch64"])

    def test_runtime_gate(self):
        for key in ("sglang:engine.env.OMP_NUM_THREADS=9", "mode.goodput_sweep=true"):
            with self.subTest(key), self.assertRaises(ConfigError):
                xval.plan_points(self.yaml, ENGINES, xval.EngineSets.parse([*XVAL_SETS, key], ENGINES), True)

    def test_report_only_stored_traces(self):
        with tempfile.TemporaryDirectory() as td:
            paths = [self.archive_named_run(td, engine) for engine in ENGINES]
            with (
                mock.patch.dict(os.environ, {"QBENCH_TRACE_ROOT": ""}),
                mock.patch.object(traces.TraceSource, "from_root", side_effect=AssertionError("read a trace root")),
                mock.patch.object(xval.Point, "preflight", side_effect=AssertionError("built a launch")),
                mock.patch.object(xval.runner, "run_configs", side_effect=AssertionError("ran")),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(xval.main(self.argv("--report-only", "--results-dir", td)), 0)
                report = json.loads((Path(td) / "compare" / f"xval-{POINT}.json").read_text())
                # A run whose run.json records another trace is not this yaml's run.
                other = dict(self.sidecar, name="other", file="other.jsonl")
                edit_run(paths[1].parent, {"config.trace": other})
                with self.assertRaises(SystemExit) as stop:
                    xval.main(self.argv("--report-only", "--results-dir", td))
        self.assertIn("SERVING window steady", out.getvalue())
        self.assertEqual(report["engines"], ENGINES)
        # Both runs record what xval asks of a serve point and share their setup, so nothing is withheld.
        self.assertEqual(report["serving"]["withheld"], {"vllm": [], "sglang": []})
        self.assertIn(f"replayed other@{self.sidecar['sha256']}, not terminalbench89", str(stop.exception.code))

    def test_report_only_foreign_runs(self):
        for run, edit, why in (
            (1, {"config.mode.temperature": 0.5}, "runs on disk differ in their shared setup: mode.temperature"),
            (0, {"config.mode.pin_sampling": False}, "runs on disk: a serve point needs mode.pin_sampling=true"),
        ):
            with self.subTest(why), tempfile.TemporaryDirectory() as td:
                edit_run([self.archive_named_run(td, engine) for engine in ENGINES][run].parent, edit)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(xval.main(self.argv("--report-only", "--results-dir", td)), 1)
                self.assertIn(why, json.loads((Path(td) / "compare" / f"xval-{POINT}.json").read_text())["withheld"])

    def test_report_only_cut_record(self):
        self.yaml.write_text(self.yaml.read_text() + "  - [16, 64]\n")
        for name in ("requests.jsonl", "run.json"):
            with self.subTest(name), tempfile.TemporaryDirectory() as td:
                for engine, concurrency in ((e, c) for e in ENGINES for c in (8, 16)):
                    self.archive_named_run(td, engine, concurrency)
                cut = Path(td) / "xval-sglang-concurrency8-graph_max_batch64" / name
                with open(cut, "a") as record:
                    record.write('{"success": tr')
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(xval.main(self.argv("--report-only", "--results-dir", td)), 1)
                points = [POINT, POINT.replace("8", "16", 1)]
                reports = [json.loads((Path(td) / "compare" / f"xval-{p}.json").read_text()) for p in points]
                self.assertTrue(reports[0]["withheld"].startswith(str(cut)))
                self.assertIn("serving", reports[1])
                self.assertIn(f"XVAL {POINT}: withheld: {cut}", out.getvalue())

    def test_report_only_trace_mismatch(self):
        for wrong in ({"config.workload.trace": "terminalbench89@" + "0" * 64}, {"provenance.trace_sha256": "0" * 64}):
            with self.subTest(wrong), tempfile.TemporaryDirectory() as td:
                run_dir = edit_run(self.archive_named_run(td, "vllm").parent, wrong)
                with self.assertRaisesRegex(ConfigError, "disagrees with its recorded sidecar"):
                    xval.stored_traces(td)("", "terminalbench89", run_dir.name)
        # A run.json with no sidecar, or a config that is not a mapping, is withheld by name, not a crash.
        for broken in ({"config.trace": None}, {"config": [1]}):
            with self.subTest(broken), tempfile.TemporaryDirectory() as td:
                runs = {(e, c): self.archive_named_run(td, e, c).parent for e in ENGINES for c in (8, 16)}
                edit_run(runs[ENGINES[1], 8], broken)
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(xval.main(self.argv("--report-only", "--results-dir", td)), 1)
                self.assertIn("has no trace sidecar to verify terminalbench89", out.getvalue())
                report = json.loads((Path(td) / "compare" / f"xval-{POINT}.json").read_text())
                self.assertIn("has no trace sidecar", report["withheld"])

    def test_report_only_engine_slot(self):
        for prov, config, accepted in (
            ("vllm", "vllm", False),
            ("sglang", "vllm", False),
            (None, "sglang", True),
            ("sglang", None, True),
            (None, None, False),
        ):
            with self.subTest(prov=prov, config=config), tempfile.TemporaryDirectory() as td:
                self.archive_named_run(td, "vllm")
                path = self.archive_named_run(td, "sglang").parent
                edit_run(path, {"provenance.engine": prov, "config.engine.name": config})
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(xval.main(self.argv("--report-only", "--results-dir", td)), int(not accepted))
                report = json.loads((Path(td) / "compare" / f"xval-{POINT}.json").read_text())
                if not accepted:
                    self.assertIn("engine", str(report["withheld"]))
                    self.assertNotIn("serving", report)

    def test_one_trace_resolution(self):
        # The alias moves after its first read: a second read would give the engines two versions.
        real, reads = traces.TraceSource.resolve, []

        def moving(source, spec):
            reads.append(spec)
            sidecar = real(source, spec)
            return sidecar if len(reads) == 1 else dict(sidecar, sha256="0" * 64)

        with mock.patch.object(traces.TraceSource, "resolve", moving):
            (point,) = xval.plan_points(self.yaml, ENGINES, xval.EngineSets.parse(XVAL_SETS, ENGINES), True)
        self.assertEqual(reads, ["terminalbench89"])
        self.assertEqual(len({cfg.trace["sha256"] for cfg in point.configs}), 1)


def _scripts(suffix):
    return sorted(p for p in QB.rglob(f"*{suffix}") if "__pycache__" not in p.parts)


def _config(name, *sets, env=None):
    (cfg,) = loader.load(REPO / "configs" / "runs" / f"{name}.yaml", ["allow_unverified=true", *sets], env=env or {})
    return cfg


def synth_requests(count, ctx, seed=0):
    return [
        {
            "prompt_token_ids": synth_ids(ctx, seed * 1_000_003 + j),
            "prompt_len": ctx,
            "seed": seed,
            "order": j,
            "source": "SYNTHETIC",
        }
        for j in range(count)
    ]


class CompareScripts(unittest.TestCase):
    def test_no_shell_entry_points_left(self):
        self.assertEqual(_scripts(".sh"), [])

    def test_serve_wires_the_identity_gate(self):
        self.assertIn("workload_hash", (QB / "modes" / "serve.py").read_text())
        self.assertIn("WORKLOAD_CHECK", (QB / "metrics" / "results.py").read_text())

    def test_backend_detection_and_no_hard_nvidia_smi(self):
        # QBENCH_BACKEND wins; with no accel tooling on PATH detection says cpu.
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(_config("llama").hardware.backend, "cpu")
            self.assertEqual(_config("llama").hardware.link_profile, "nvlink")
        self.assertEqual(
            _config("llama", "engine.dtype=bfloat16", env={"QBENCH_BACKEND": "tpu"}).hardware.backend, "tpu"
        )

    def test_link_profile_detection(self):
        # A caller override wins; non-cuda backends take the no-pins nvlink profile.
        self.assertEqual(_config("llama", env={"QBENCH_LINK_PROFILE": "pcie"}).hardware.link_profile, "pcie")
        self.assertEqual(
            _config("llama", "engine.dtype=bfloat16", env={"QBENCH_BACKEND": "tpu"}).hardware.link_profile, "nvlink"
        )

    def test_goodput_search_and_verdict(self):
        gen = goodput_search(start=1.0)
        speeds, speed = [], next(gen)
        try:
            while True:
                speeds.append(speed)
                speed = gen.send(speed < 4.0)  # SLA passes strictly below 4.0.
        except StopIteration:
            pass
        self.assertLessEqual(len(speeds), 6)
        passing = [x for x in speeds if x < 4.0]
        failing = [x for x in speeds if x >= 4.0]
        self.assertTrue(passing and failing, speeds)
        self.assertGreater(max(passing), 3.0, speeds)
        s = {"ttft_ms": {"p99": 900.0}, "tpot_ms": {"p99": 40.0}}
        self.assertEqual(sla_verdict(s, 500.0, 50.0), ["ttft_p99"])
        self.assertEqual(sla_verdict(s, None, None), [])
        self.assertIn("GOODPUT_SUMMARY", (QB / "metrics" / "results.py").read_text())

    def test_injected_arrivals(self):
        from quettabench.workloads import arrival  # another test drops it from sys.modules

        importlib.reload(arrival)
        self.assertIsNone(arrival.parse_arrival("trace", 8))
        p = arrival.parse_arrival("poisson:2.0", 8)
        self.assertEqual(p, arrival.parse_arrival("poisson:2.0", 8))
        self.assertEqual(sorted(p), p)
        b = arrival.parse_arrival("burst:2x4@5.0", 8)
        self.assertEqual(b, [0.0] * 4 + [5.0] * 4)
        with self.assertRaises(ValueError):
            arrival.parse_arrival("burst:1x4@5.0", 8)
        r = arrival.parse_arrival("ramp:0.5:4.0", 8)
        self.assertEqual(len(r), 8)
        reqs = synth_requests(4, 64, seed=1)
        h0 = workload_hash(reqs)
        for req, t in zip(reqs, b[4:]):
            req["arrival_ts"] = round(t, 6)
        self.assertNotEqual(h0, workload_hash(reqs))

    def test_energy_integration(self):
        self.assertEqual(integrate_power([100.0, 100.0, 100.0], 1.0), 300.0)
        self.assertEqual(integrate_power([], 1.0), 0.0)
        self.assertIn("ENERGY_SUMMARY", (QB / "profiler.py").read_text())

    def test_serving_style_contract(self):
        self.assertEqual(schema.parse_serving_style("aggregated"), {"mode": "aggregated"})
        self.assertEqual(schema.parse_serving_style(None), {"mode": "aggregated"})
        self.assertEqual(schema.parse_serving_style("disagg:2p2d"), {"mode": "disagg", "prefill": 2, "decode": 2})
        self.assertEqual(schema.parse_serving_style("ep8dp2"), {"mode": "ep_dp", "ep": 8, "dp": 2})
        self.assertEqual(schema.parse_serving_style("afd:2a6f"), {"mode": "afd", "attn": 2, "ffn": 6})
        for bad in "disagg:0p1d disagg:2p ep8 wideEP disagg:xp1d ep0dp2 ep8dp0 afd:0a1f afd:2a afd:2f6a".split():
            with self.assertRaises(ValueError):
                schema.parse_serving_style(bad)
        schema.check_ep_legal(8, 256)
        with self.assertRaises(ValueError):
            schema.check_ep_legal(7, 256)
        self.assertFalse(schema.serving_style_compatible("disagg:1p1d", "aggregated"))
        self.assertFalse(schema.serving_style_compatible("afd:1a1f", "aggregated"))
        self.assertFalse(schema.serving_style_compatible("afd:1a1f", "disagg:1p1d"))
        # Pools are sized in GPUs: afd needs attn + ffn, not tp * pp.
        engine = SimpleNamespace(serving_style="afd:2a6f", tp=4, pp=1)
        self.assertEqual(schema.device_count(engine), 8)
        engine = SimpleNamespace(serving_style="disagg:2p2d", tp=8, pp=1)
        self.assertEqual(schema.device_count(engine), 4)
        engine = SimpleNamespace(serving_style="aggregated", tp=4, pp=2)
        self.assertEqual(schema.device_count(engine), 8)
        self.assertTrue(schema.serving_style_compatible("aggregated", "aggregated"))

    def _bench(self, workload, stub_body, sets=(), env=None):
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "stub"
            stub.write_text("#!/usr/bin/env bash\n" + stub_body + "\n")
            stub.chmod(0o755)
            argv = [
                sys.executable,
                "-m",
                "quettabench.cli",
                "run",
                str(REPO / "configs" / "runs" / f"{workload}.yaml"),
                "--allow-unverified",
                "--results-dir",
                td,
                "--set",
                "engine.name=quettaserve",
                "--set",
                "engine.model=/dev/null",
                "--set",
                f"engine.extra.bench_bin={stub}",
                "--set",
                f"engine.extra.quettaserve_dir={td}",
            ]
            for item in sets:
                argv += ["--set", item]
            out = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                cwd=REPO,
                env={**os.environ, "QBENCH_BACKEND": "cpu", **(env or {})},
            )
            log = Path(td) / workload / "bench.log"
            return out, log.read_text() if log.exists() else ""

    BENCH_LINE = (
        'echo "[batch_bench] world=${DS_WORLD} bs=${DS_BATCH}'
        " max_seq=${DS_MAX_SEQ} layers=${DS_LAYERS:-all}"
        " prompt=${DS_BENCH_PROMPT} steps=92: median 1.000 ms/step,"
        ' mean 1.0, best 1.0 -> 1.0 tok/s (median)"'
    )

    def test_bench_runs_the_deepseek_grid_at_the_workload_tp(self):
        out, log = self._bench(
            "deepseek", self.BENCH_LINE, ["engine.extra.quettaserve_config=/dev/null"], env={"DS_LAYERS": "6"}
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        cfg = _config("deepseek")
        tp = cfg.engine.tp
        cells = re.findall(r"^\[batch_bench\] world=(\d+) .*layers=(\w+)", log, re.M)
        self.assertEqual(len(cells), len(cfg.grid.cells))
        self.assertEqual(set(cells), {(str(tp), "all")})

    def test_bench_fails_when_a_cell_produces_no_line(self):
        out, _ = self._bench("deepseek", "exit 0", ["engine.extra.quettaserve_config=/dev/null"])
        self.assertEqual(out.returncode, 1)
        self.assertIn("FAIL", out.stderr)

    QWEN_LINE = (
        'echo "LOOP ctx=${QW_BENCH_PROMPT} bs=${QW_BATCH} tp=${QW_WORLD} kv=bf16'
        ' ms_per_step=1.000 gdn=${QS_KERNELS} mode=${QW_MODE} k=100"'
    )

    def test_bench_qwen_defaults_exact_to_eager(self):
        # exact has no graph wiring: with cubins present the driver picks the eager step.
        out, log = self._bench("qwen3", self.QWEN_LINE, ["engine.extra.gdn_dir=/dev/null"])
        self.assertEqual(out.returncode, 0, out.stderr)
        modes = re.findall(r"^LOOP .*mode=(\w+)", log, re.M)
        self.assertEqual(len(modes), len(_config("qwen3").grid.cells))
        self.assertEqual(set(modes), {"eager"})
        self.assertIn("kern=exact", log)

    def test_bench_requires_a_bench_section(self):
        out, _ = self._bench("llama", "exit 0")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("no quettaserve: block", out.stderr)


class TableParity(unittest.TestCase):
    """Ratios print only when both sides timed the same quantity."""

    def _table(self, bench_text, kv="float16", env=None, expect_rc=0, serving_style="aggregated", quant="bf16"):

        base = {
            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": "test",
            "vllm": "0",
            "mode": "FULL",
            "model": "m",
            "dtype": "float16",
            "grid": "g",
            "method": "slope",
            "kv_cache_dtype": kv,
            "nccl_algo": "allreduce:tree;allgather:ring",
            "nccl_proto": "Simple",
            "serving_style": serving_style,
            "quant": quant,
            "points": [{"ctx": 1024, "bs": 1, "tp": 1, "ms_per_step": 5.0, "tok_s": 200.0, "r2": 1.0, "kv": kv}],
        }
        with tempfile.TemporaryDirectory() as td:
            bench = Path(td) / "bench.log"
            cache = Path(td) / "base.json"
            bench.write_text(bench_text)
            cache.write_text(json.dumps(base))
            out = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "quettabench.cli",
                    "compare",
                    str(bench),
                    str(cache),
                    "--json",
                    str(Path(td) / "compare.json"),
                ],
                capture_output=True,
                text=True,
                env={**os.environ, **(env or {})},
                cwd=REPO,
            )
        self.assertEqual(out.returncode, expect_rc, out.stderr)
        return out.stdout

    def test_quant_mismatch_flags_and_withholds(self):
        # nvfp4 engine vs bf16 baseline: flagged QUANT, withheld.
        out = self._table(
            "LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 k=100\n", quant="bf16", env={"QBENCH_QUANT": "nvfp4"}
        )
        self.assertIn("QUANT MISMATCH", out)
        self.assertIn("QUANT bf16/nvfp4", out)
        self.assertNotIn("0.50x", out)
        self.assertIn("quantization", (QB / "engines" / "vllm.py").read_text())
        self.assertIn('"quant": e.quant or e.dtype', (QB / "modes" / "serve.py").read_text())

    def test_serving_style_mismatch_withholds(self):
        # Disagg baseline vs aggregated engine row: never a ratio.
        out = self._table(
            "LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 k=100\n",
            serving_style="disagg:1p1d",
            env={"QBENCH_SERVING_STYLE": "aggregated"},
        )
        self.assertIn("SERVING MISMATCH", out)
        self.assertNotIn("0.50x", out)
        out2 = self._table(
            "LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 k=100\n",
            serving_style="aggregated",
            env={"QBENCH_SERVING_STYLE": "aggregated"},
        )
        self.assertIn("0.50x", out2)

    def test_graph_loop_row_has_no_eager_flag(self):
        out = self._table("LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 gdn=Tiled mode=graph\n")
        self.assertNotIn("EAGER", out)
        self.assertNotIn("decode_loop_eager", out)

    def test_bench_adapter_wires_the_gdn_family(self):
        text = (QB / "engines" / "quettaserve.py").read_text()
        self.assertIn('"exact" if gdn_dir else "rust"', text)
        self.assertIn('"eager" if kernels == "exact" else "graph"', text)
        self.assertIn("mode={mode}", text)

    BB = (
        "[batch_bench] world=1 bs=1 max_seq=1636 layers=all prompt=1024 "
        "steps=92: median {ms} ms/step, mean 10.100, best 9.900 "
        "-> 100.0 tok/s (median)\n"
    )

    def test_loop_line_supersedes_the_bench_summary(self):
        out = self._table(self.BB.format(ms="20.000") + "LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 k=100\n")
        self.assertIn("10.000", out)
        self.assertNotIn("20.000", out)

    def test_truncated_model_bench_lines_are_ignored(self):
        line = self.BB.format(ms="10.000").replace("layers=all", "layers=6")
        out = self._table(line, expect_rc=1)
        self.assertIn("truncated", out)
        self.assertNotIn("10.000", out)
        self.assertNotIn("synchronized step", out)

    def test_duplicate_cells_keep_the_last_measurement(self):
        out = self._table(
            "decode_batch_paged/1024x1\n"
            "                        time:   [19.9 ms 20.0 ms 20.1 ms]\n"
            "decode_batch_paged/1024x1\n"
            "                        time:   [9.9 ms 10.0 ms 10.1 ms]\n"
        )
        self.assertIn("10.000", out)
        self.assertNotIn("20.000", out)

    def test_tp_mismatch_is_called_out(self):
        out = self._table(
            "LOOP ctx=1024 bs=1 tp=2 kv=fp16 ms_per_step=10.000 k=100\n",
            expect_rc=1,
        )
        self.assertIn("tp mismatch", out)

    def test_comm_bound_cell_is_flagged(self):
        # comm_bound_bs comes from the workload record (deepseek sets 64).
        base = {
            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": "test",
            "vllm": "0",
            "mode": "FULL",
            "model": "DeepSeek-V4-Flash-0731",
            "dtype": "float16",
            "grid": "g",
            "method": "slope",
            "kv_cache_dtype": "float16",
            "nccl_algo": "allreduce:tree;allgather:ring",
            "nccl_proto": "Simple",
            "points": [
                {"ctx": 1024, "bs": 64, "tp": 1, "ms_per_step": 5.0, "tok_s": 12800.0, "r2": 1.0, "kv": "float16"}
            ],
        }
        bench_text = "LOOP ctx=1024 bs=64 kv=fp16 ms_per_step=10.000 k=100\n"
        with tempfile.TemporaryDirectory() as td:
            bench = Path(td) / "bench.log"
            cache = Path(td) / "base.json"
            bench.write_text(bench_text)
            cache.write_text(json.dumps(base))
            out = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "quettabench.cli",
                    "compare",
                    str(bench),
                    str(cache),
                    "--json",
                    str(Path(td) / "compare.json"),
                ],
                capture_output=True,
                text=True,
                env=os.environ,
                cwd=REPO,
            )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertRegex(out.stdout, r"(?m)^decode_loop +1024 +64 .* COMM$")
        self.assertIn("COMM = collective-bound (bs>=64)", out.stdout)

    def test_grid_prompt_modes(self):
        # clone reproduces the engine's synthetic prompt so both sides route alike.
        self.assertIn("(i * 137 + 11) % 100_000", (QB / "workloads" / "grid.py").read_text())
        src = (QB / "workloads" / "grid.py").read_text() + (QB / "config" / "schema.py").read_text()
        self.assertIn("prompt_mode", src)
        for mode in ('"clone"', '"corpus"', '"distinct"'):
            self.assertIn(mode, src)
        self.assertIn('return_outputs: str = "none"', src)

    def test_corpus_mode_requires_an_explicit_corpus(self):
        # No experimental text ships in the repo; corpus mode takes QBENCH_CORPUS.
        sets = ["mode.grid=smoke", "workload.prompt_mode=corpus", "mode.return_outputs=text"]
        run = run_grid_cli(grid_argv("llama", *(a for s in sets for a in ("--set", s))), {})
        why = "prompt_mode=corpus needs QBENCH_CORPUS pointing at a text file"
        self.assertIn(f"FAILED llama (aborted): {why}", run["stdout"])

    def test_serving_emits_verdicts(self):
        schema = (QB / "config" / "schema.py").read_text()
        for field in ("sla_ttft_ms", "sla_tpot_ms"):
            self.assertIn(field, schema)
        lines = (QB / "metrics" / "results.py").read_text()
        for tag in ("SLA_SUMMARY", "BURST_SUMMARY", "SPEC_DECODE_SUMMARY"):
            self.assertIn(tag, lines)
        self.assertIn("FIDELITY", (QB / "compare.py").read_text())

    def test_baseline_age_ignores_local_timezone(self):
        out = self._table(
            "LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 k=100\n",
            env={"TZ": "Asia/Tokyo"},
        )
        self.assertIn("(0.0d)", out)


class ConfigTree(unittest.TestCase):
    def test_decode_batch_run_cells(self):
        grid = _config("decode_batch_llama").grid
        self.assertEqual(grid.cells, tuple((20000, bs) for bs in (1, 2, 4, 8, 11, 16, 24)))
        self.assertEqual(grid.cells_over_maxlen, ())

    def test_unknown_link_profile_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "unknown link profile 'tcp'"):
            _config("llama", "hardware.link_profile=tcp")


class TraceWorkloads(unittest.TestCase):
    def test_serve_helpers_are_gpu_free(self):
        # This module imports the serving procedure at its top, without vLLM.
        self.assertEqual(arrival.rebase_arrivals([10.0, 11.0, 14.0], speed=2.0), [0.0, 0.5, 2.0])
        self.assertEqual(arrival.rebase_arrivals([None, None], speed=1.0), [0.0, 0.0])


def text_run(out):
    run = run_grid_cli(
        grid_argv(
            "llama",
            "--set",
            "mode.return_outputs=text",
            "--set",
            f"run_name={out.name}",
            "--results-dir",
            str(out.parent),
        ),
        {},
    )
    assert run["exit"] is None, run["exit"]
    return compare.read_rows(out)


REF_WITHOUT_TIES = [logit_row(0, [5, 6, 7, 8], [2.0, 0.05, 1.0, 3.0], [-0.1, -0.2, -0.3, -0.4])]


class Greedy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as td:
            cls.rows = text_run(Path(td) / "a")

    def test_same_run_agrees_everywhere(self):
        rows = compare.greedy(self.rows, self.rows)
        per_request = [r for r in rows if r["kind"] == "greedy"]
        self.assertEqual(len(per_request), sum(1 for r in self.rows if r.get("token_ids")))
        self.assertTrue(all(r["prefix"] == r["of"] == 64 for r in per_request))
        summary = rows[-1]
        self.assertEqual((summary["kind"], summary["agree4plus"]), ("greedy_summary", summary["prompts"]))

    def test_a_flipped_token_ends_the_prefix(self):
        theirs = json.loads(json.dumps(self.rows))
        first = next(r for r in theirs if r.get("token_ids"))
        first["token_ids"][10] += 1
        rows = {r["request"]: r for r in compare.greedy(self.rows, theirs) if r["kind"] == "greedy"}
        cell = first["cell"]
        hit = rows[f"{cell['ctx']}x{cell['bs']} #0"]
        self.assertEqual((hit["prefix"], hit["of"]), (10, 64))
        self.assertIn(
            "AGREE 10/64 tokens ( 15.6%)", "\n".join(compare.render_agreement(compare.greedy(self.rows, theirs)))
        )

    def test_runs_without_returns_give_no_rows(self):
        self.assertEqual(compare.compare_runs([{"cell": None}], [{"cell": None}]), [])


class Logit(unittest.TestCase):
    def test_identical_logits_pass(self):
        rows = compare.logit(REF_WITHOUT_TIES, REF_WITHOUT_TIES)
        self.assertEqual(rows[-1]["verdict"], "PASS")
        self.assertEqual(rows[-1]["delta_max"], 0.0)


def golden_pair(log="bench_loop.log", **kw):
    return compare.pair(
        compare.read_bench_log(FIXTURES / log), compare.read_baseline(FIXTURES / "baseline_llama.json"), now=NOW, **kw
    )


class GoldenRows(unittest.TestCase):
    def test_criterion_log_withholds_on_method(self):
        report = golden_pair("bench_criterion.log")
        self.assertFalse(report.comparable)
        self.assertTrue(all("method" in r["withheld"] for r in report.rows))
        forced = golden_pair("bench_criterion.log", allow_method_mismatch=True)
        self.assertTrue(all(r["ratio"] is not None for r in forced.rows))


class StaleBaseline(unittest.TestCase):
    def test_the_warning_names_a_justfile_recipe(self):
        report = golden_pair()
        report.age_days = compare.STALE_DAYS + 1
        self.assertIn("re-run `just run configs/runs/<wl>.yaml`", compare.render(report))
        justfile = (Path(__file__).resolve().parents[2] / "justfile").read_text()
        self.assertIn("\nrun cfg *args:", justfile)


class WorkloadGate(unittest.TestCase):
    def sides(self, ours_hash, theirs_hash):
        ours = compare.read_bench_log(FIXTURES / "bench_loop.log")
        theirs = compare.read_baseline(FIXTURES / "baseline_llama.json")
        ours.header["workload_hash"], theirs.header["workload_hash"] = ours_hash, theirs_hash
        return ours, theirs

    def test_one_missing_hash_joins_on_cells_alone(self):
        for hashes in (("aaaa", None), (None, "bbbb"), ("aaaa", "aaaa")):
            report = compare.pair(*self.sides(*hashes), now=NOW)
            self.assertFalse(report.workload_mismatch)
            self.assertEqual(compare.render(report), compare.render(golden_pair()))


class Subcommand(unittest.TestCase):
    def test_floor_with_a_file_input_is_a_parse_error(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            run([FIXTURES / "bench_loop.log", BASELINE, "--floor", FIXTURES])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("must be run dirs", err.getvalue())

    def test_json_report(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            run([FIXTURES / "bench_loop.log", BASELINE, "--json", out])
            report = json.loads(out.read_text())
        self.assertEqual(report["theirs"]["header"]["engine"], "vllm")
        self.assertEqual(report["ours"]["header"]["method"], "loop")
        rows = {(r["ctx"], r["bs"]): r for r in report["rows"]}
        self.assertIsNone(rows[(4096, 8)]["ratio"])
        self.assertEqual(rows[(4096, 8)]["withheld"], ["kv"])
        self.assertEqual(report["ours_only"], [[2048, 4, 2], [8192, 1, 1]])

    def test_default_report_path(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(compare, "COMPARE_DIR", Path(td)):
            run([FIXTURES / "bench_loop.log", BASELINE])
            self.assertTrue((Path(td) / "bench_loop_vs_baseline_llama.json").is_file())

    def test_missing_input(self):
        with self.assertRaises(SystemExit) as e:
            run(["/nonexistent/run", BASELINE])
        self.assertEqual(e.exception.code, "no results at /nonexistent/run")


def side_by_cell(side):
    return {(r["ctx"], r["bs"], r["tp"]): r for r in side.rows}


class BenchLog(unittest.TestCase):
    def test_loop_log(self):
        side = compare.read_bench_log(FIXTURES / "bench_loop.log")
        self.assertEqual(side.header["method"], "loop")
        self.assertEqual(
            side.notes, ["ignored 1 truncated-model batch_bench line(s) (layers != all)", "engine gdn kernel(s): Tiled"]
        )
        cells = side_by_cell(side)
        self.assertEqual(len(cells), 8)
        self.assertEqual(cells[(100, 1, 1)]["group"], "batch_bench")
        self.assertEqual(cells[(100, 1, 1)]["kv"], "?")
        self.assertEqual(cells[(100, 8, 1)]["mode"], "eager")
        self.assertEqual(cells[(2048, 4, 2)]["ms_per_step"], 4.1)
        self.assertTrue(all(r["measured"] for r in side.rows))

    def test_criterion_log(self):
        side = compare.read_bench_log(FIXTURES / "bench_criterion.log")
        self.assertEqual(side.header["method"], "criterion")
        cells = side_by_cell(side)
        self.assertEqual(cells[(100, 1, 1)]["group"], "decode_graph")
        self.assertEqual(cells[(1024, 1, 2)]["group"], "decode_tp2")
        self.assertIsNone(cells[(1024, 1, 1)]["kv"])


class Baseline(unittest.TestCase):
    def test_golden_baseline(self):
        side = compare.read_baseline(FIXTURES / "baseline_llama.json")
        self.assertEqual(len(side.rows), 15)
        h = side.header
        self.assertEqual(
            (h["engine"], h["version"], h["method"], h["timestamp"]),
            ("vllm", "0.0.0+stub", "slope", "2026-09-21T14:13:20Z"),
        )
        self.assertEqual((h["quant"], h["serving_style"], h["comm_bound_bs"]), ("float16", "aggregated", None))
        raw = side_by_cell(side)[(4096, 64, 1)]
        self.assertIsNone(raw["ms_at_eval"])
        self.assertFalse(raw["measured"])


class RunDir(unittest.TestCase):
    def test_writer_rows_read_as_hand_written_rows(self):
        def hand_written(out, log):
            out.mkdir(parents=True)
            shutil.copy(log, out / "bench.log")
            rows = list(BenchDriver(out / "bench.log").rows())
            with (out / "requests.jsonl").open("w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            RunWriter(out, bench_config(out.name)).finish(None, steps=fit_run(rows, 0, 1, 1.0))
            return out

        for log in ("bench_loop.log", "bench_criterion.log"):
            # Clock and commit frozen in the writer's module: a commit mid-test changes bench_sha.
            with (
                self.subTest(log=log),
                tempfile.TemporaryDirectory() as td,
                mock.patch.dict(
                    RunWriter.finish.__globals__,
                    {"_now": lambda: "2026-10-09T00:00:00+00:00", "bench_sha": lambda *a, **k: "0123abc"},
                ),
            ):
                ours = compare.read_run(bench_run_dir(Path(td) / "qs", FIXTURES / log))
                theirs = compare.read_run(hand_written(Path(td) / "hand" / "qs", FIXTURES / log))
                self.assertEqual(ours, theirs)
                self.assertTrue(ours.rows)


if __name__ == "__main__":
    unittest.main()


def test_tokenizer_fit_is_diagnostic(tmp_path):
    from quettabench.config.schema import ModeCfg
    from tests.contracts import test_serve as se

    case = FidelityCoverage()
    case.root = tmp_path
    mode = ModeCfg(warmup=0, allow_missing_usage=True, reset_prefix_cache=False)
    rows_dir = tmp_path / "live"
    se.run(se.single_trace(1), se.ratio_driver(iter([3])), mode, results_dir=rows_dir)
    rows, doc = se.read_run(rows_dir)
    ours = case.run_dir("ours", layers=doc["config"]["engine"].get("layers"))
    args = [ours, case.anchor(), "--floor", case.run_dir("floor", engine="reference")]
    assert case.verdicts(args, 0) == ["PASS", "PASS"]
    path = Path(ours) / "run.json"
    scored = json.loads(path.read_text())
    scored["provenance"]["tokenizer_fit"] = doc["provenance"]["tokenizer_fit"]
    path.write_text(json.dumps(scored))
    assert case.verdicts(args, 0) == ["PASS", "PASS"]
    assert "observed_prompt_tokens" not in rows[0] and "tokenizer_fit" not in repr(doc["config"])
