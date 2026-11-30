"""Offline compare checks: readers, pairing, withhold rules, agreement rows."""

import ast
import calendar
import contextlib
import importlib
import io
import json
import math
import os
import re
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
from quettabench.config import loader
from quettabench.config.schema import ConfigError, check_ep_legal
from quettabench.engines import observe
from quettabench.engines.checkpoint import CHECKPOINT_RULE
from quettabench.engines.drivers import BenchDriver
from quettabench.metrics import summary as metrics
from quettabench.metrics.results import RUN_SCHEMA_VERSION, RunWriter
from quettabench.metrics.step_fit import fit_run
from quettabench.metrics.summary import TPOT_RULE
from quettabench.workloads import traces
from quettabench.workloads.base import synth_ids
from quettabench.workloads.live import RealTrace
from tests.contracts import helpers
from tests.contracts.helpers import bench_config, bench_run_dir, grid_run_dir
from tests.contracts.test_launcher import SGLANG_LOG, VLLM_034_LOG
from tests.golden._harness import FIXTURES, grid_argv, run_grid_cli

REPO = Path(__file__).resolve().parents[2]
QB = REPO / "quettabench"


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


def load_trace(path):
    return [r.to_dict() for r in RealTrace.from_jsonl(path).requests()]


class CompareScripts(unittest.TestCase):
    def test_python_scripts_parse(self):
        # Parse only: importing would pull in vllm, which CI lacks.
        scripts = _scripts(".py")
        self.assertTrue(scripts, "no python scripts under quettabench or analysis")
        for script in scripts:
            ast.parse(script.read_text(), filename=str(script))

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

    def test_pp_wired_in_grid_and_device_count(self):
        # pipeline_parallel_size comes from QBENCH_PP or the workload's pp.
        src = (QB / "config" / "env_map.py").read_text() + (QB / "engines" / "vllm.py").read_text()
        self.assertIn("pipeline_parallel_size", src)
        self.assertIn("QBENCH_PP", src)
        self.assertIn('"pp": e.pp', (QB / "modes" / "serve.py").read_text())
        self.assertIn('f"META {k}={v}"', (QB / "metrics" / "results.py").read_text())
        ds = _config("deepseek").engine
        self.assertEqual(ds.tp * ds.pp, 8)
        ds = _config("deepseek", env={"QBENCH_PP": "2"}).engine
        self.assertEqual(ds.tp * ds.pp, 16)

    def test_link_profile_detection(self):
        # A caller override wins; non-cuda backends take the no-pins nvlink profile.
        self.assertEqual(_config("llama", env={"QBENCH_LINK_PROFILE": "pcie"}).hardware.link_profile, "pcie")
        self.assertEqual(
            _config("llama", "engine.dtype=bfloat16", env={"QBENCH_BACKEND": "tpu"}).hardware.link_profile, "nvlink"
        )

    def test_provision_defaults(self):
        self.assertEqual(_config("llama").hardware.provision["cache_root"], "/workspace/.qbench-cache")

    def test_goodput_search_and_verdict(self):
        from quettabench.metrics.summary import sla_verdict
        from quettabench.modes.serve import goodput_search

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
        from quettabench.workloads import arrival
        from quettabench.workloads.base import workload_hash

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
        from quettabench.profiling.energy_cost_accuracy import integrate_power

        self.assertEqual(integrate_power([100.0, 100.0, 100.0], 1.0), 300.0)
        self.assertEqual(integrate_power([], 1.0), 0.0)
        self.assertIn("ENERGY_SUMMARY", (QB / "profiler.py").read_text())

    def test_cost_math(self):
        from quettabench.profiling.energy_cost_accuracy import cost_per_m_tokens

        # 2 GPUs at $3.60/hr for 30 min producing 1M tokens: $3.60, $3.60/M.
        usd, per_m = cost_per_m_tokens(3.6, 2, 1800.0, 1_000_000)
        self.assertAlmostEqual(usd, 3.6)
        self.assertAlmostEqual(per_m, 3.6)
        self.assertIn("COST_SUMMARY", (QB / "profiler.py").read_text())

    def test_gsm8k_answer_parse(self):
        from quettabench.profiling.energy_cost_accuracy import gsm8k_answer as f

        self.assertEqual(f("Natalia sold 48 clips. #### 72"), "72")
        self.assertEqual(f("so the total is $1,234."), "1234")
        self.assertEqual(f("the answer is 3.5 apples"), "3.5")
        self.assertIsNone(f("no numbers here"))
        # ACCURACY_SUMMARY prints from the profile's accuracy section, not SPEC_DECODE_SUMMARY's records.
        self.assertIn("ACCURACY_SUMMARY", (QB / "profiler.py").read_text())

    def test_serving_style_contract(self):
        sys.path.insert(0, str(REPO))
        try:
            from quettabench.config import schema

            self.assertEqual(schema.parse_serving_style("aggregated"), {"mode": "aggregated"})
            self.assertEqual(schema.parse_serving_style(None), {"mode": "aggregated"})
            self.assertEqual(schema.parse_serving_style("disagg:2p2d"), {"mode": "disagg", "prefill": 2, "decode": 2})
            self.assertEqual(schema.parse_serving_style("ep8dp2"), {"mode": "ep_dp", "ep": 8, "dp": 2})
            self.assertEqual(schema.parse_serving_style("afd:2a6f"), {"mode": "afd", "attn": 2, "ffn": 6})
            for bad in (
                "disagg:0p1d",
                "disagg:2p",
                "ep8",
                "wideEP",
                "disagg:xp1d",
                "ep0dp2",
                "ep8dp0",
                "afd:0a1f",
                "afd:2a",
                "afd:2f6a",
            ):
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
        finally:
            sys.path.pop(0)

    def test_glm53_workload_contract(self):
        # GLM-5.3 is MLA + DSA, so kv_bytes_per_token uses the latent formula.
        e = _config("glm53").engine
        layers, kv_lora_rank, rope, bf16 = 78, 512, 64, 2
        self.assertEqual(e.kv_bytes_per_token, layers * (kv_lora_rank + rope) * bf16)
        self.assertEqual((e.quant, e.tp * e.pp, e.ep), ("fp8", 8, True))
        self.assertFalse(e.verified, "bring-up gate: runs need ALLOW_UNVERIFIED=1")
        check_ep_legal(e.tp, 256)

    def test_glm53flash_workload_contract(self):
        # Hybrid: only the 11 sparse-MLA layers hold per-token KV, so kv_bytes_per_token is mandatory.
        e = _config("glm53flash").engine
        mla_layers, kv_lora_rank, rope, bf16 = 11, 512, 0, 2
        self.assertEqual(e.kv_bytes_per_token, mla_layers * (kv_lora_rank + rope) * bf16)
        self.assertEqual((e.quant, e.tp, e.ep), ("fp8", 4, True))
        self.assertFalse(e.verified, "bring-up gate: runs need ALLOW_UNVERIFIED=1")
        check_ep_legal(e.tp, 288)

    def test_grid_run_supports_moe_bringup(self):
        src = (QB / "cli.py").read_text() + (QB / "engines" / "vllm.py").read_text()
        self.assertIn("enable_expert_parallel", src)
        self.assertIn("allow-unverified", src)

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

    def test_one_child_cannot_fill_another_cell(self):
        out, _ = self._bench(
            "deepseek", self.BENCH_LINE.replace("bs=${DS_BATCH}", "bs=1"), ["engine.extra.quettaserve_config=/dev/null"]
        )
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("expected cell", out.stderr + out.stdout)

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


class EngineBenchContract(unittest.TestCase):
    """Every QuettaServe bench cell needs a vLLM cell, or the table drops the row."""

    def test_llama_grid_covers_the_batch_bench_cells(self):
        grid = {tuple(c) for c in _config("llama").grid.cells}
        expected = {(ctx, bs) for ctx in (100, 1024, 4096) for bs in (1, 8, 16, 32, 64)}
        self.assertTrue(expected <= grid, f"missing cells: {sorted(expected - grid)}")

    def test_llama_single_grid_covers_the_tp_bench_cells(self):
        grid = {tuple(c) for c in _config("llama-tp1").grid.cells}
        expected = {(ctx, 1) for ctx in (100, 1024, 4096, 8192)}
        self.assertTrue(expected <= grid, f"missing cells: {sorted(expected - grid)}")

    def test_deepseek_grid_covers_the_batch_bench_cells(self):
        grid = {tuple(c) for c in _config("deepseek").grid.cells}
        expected = {(ctx, bs) for ctx in (1024, 8192, 16384) for bs in (1, 4, 16, 64)}
        self.assertEqual(grid, expected, f"grid drift: {sorted(grid ^ expected)}")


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

    def test_loop_bench_gets_a_ratio(self):
        out = self._table("LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 k=100\n")
        self.assertIn("0.50x", out)
        self.assertNotIn("withheld", out)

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

    def test_eager_loop_row_is_grouped_and_flagged(self):
        # Eager rows keep the ratio but get their own group and an EAGER flag.
        out = self._table("LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 gdn=Vllm mode=eager\n")
        self.assertIn("decode_loop_eager", out)
        self.assertIn("EAGER", out)
        self.assertIn("0.50x", out)
        self.assertIn("engine gdn kernel(s): Vllm", out)

    def test_graph_loop_row_has_no_eager_flag(self):
        out = self._table("LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 gdn=Tiled mode=graph\n")
        self.assertNotIn("EAGER", out)
        self.assertNotIn("decode_loop_eager", out)

    def test_bench_adapter_wires_the_gdn_family(self):
        text = (QB / "engines" / "quettaserve.py").read_text()
        self.assertIn('"exact" if gdn_dir else "rust"', text)
        self.assertIn('"eager" if kernels == "exact" else "graph"', text)
        self.assertIn("mode={mode}", text)

    def test_per_step_bench_gets_no_ratio(self):
        out = self._table("decode_batch_paged/1024x1\n                        time:   [9.9 ms 10.0 ms 10.1 ms]\n")
        self.assertIn("withheld", out)
        self.assertNotIn("0.50x", out)

    def test_kv_mismatch_is_flagged(self):
        out = self._table("LOOP ctx=1024 bs=1 kv=nvfp4 ms_per_step=10.000 k=100\n")
        self.assertIn("KV nvfp4/fp16", out)

    def test_deepseek_kv_difference_is_flagged(self):
        # bf16 engine vs fp8 baseline: KV flagged, ratio withheld.
        out = self._table("LOOP ctx=1024 bs=1 kv=bf16 ms_per_step=10.000 k=100\n", kv="fp8")
        self.assertIn("KV bf16/fp8", out)
        self.assertNotIn("0.50x", out)
        self.assertIn("--", out)

    BB = (
        "[batch_bench] world=1 bs=1 max_seq=1636 layers=all prompt=1024 "
        "steps=92: median {ms} ms/step, mean 10.100, best 9.900 "
        "-> 100.0 tok/s (median)\n"
    )

    def test_stock_deepseek_bench_line_gets_kv_flag_and_withheld_ratio(self):
        # batch_bench line: unstated KV is ?, ratio withheld.
        out = self._table(self.BB.format(ms="10.000"), kv="fp8")
        self.assertNotIn("0.50x", out)
        self.assertIn("KV ?/fp8", out)
        self.assertIn("batch_bench", out)
        self.assertIn("--", out)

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

    def test_h200_grid_is_the_table(self):
        grid = {tuple(c) for c in _config("llama-big").grid.cells}
        expected = {(c, b) for c in (1024, 8192, 16384) for b in (1, 4, 16, 64)}
        self.assertEqual(grid, expected)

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
        import sys
        import time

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
        self.assertIn("COMM", out.stdout)

    def test_no_comm_flag_without_workload_comm_bound(self):
        # Absent comm_bound_bs means never comm-bound.
        import sys
        import time

        base = {
            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": "test",
            "vllm": "0",
            "mode": "FULL",
            "model": "Llama-3.1-8B-Instruct",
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
        self.assertNotIn("COMM", out.stdout)
        self.assertIn("0.50x", out.stdout)

    def test_grid_prompt_modes(self):
        # clone reproduces the engine's synthetic prompt so both sides route alike.
        self.assertIn("(i * 137 + 11) % 100_000", (QB / "workloads" / "grid.py").read_text())
        src = (QB / "workloads" / "grid.py").read_text() + (QB / "config" / "schema.py").read_text()
        self.assertIn("prompt_mode", src)
        for mode in ('"clone"', '"corpus"', '"distinct"'):
            self.assertIn(mode, src)
        self.assertIn('return_outputs: str = "none"', src)

    def test_cache_records_prompt_mode(self):
        self.assertIn("prompt_mode", (QB / "compare.py").read_text())

    def test_corpus_mode_requires_an_explicit_corpus(self):
        # No experimental text ships in the repo; corpus mode takes QBENCH_CORPUS.
        self.assertIn("QBENCH_CORPUS", (QB / "modes" / "serve.py").read_text())

    def test_hash_canonicalization(self):
        # The gate hashes the completed set, so completion order must not move the hash.
        import random

        from quettabench.workloads.base import workload_hash

        reqs = synth_requests(24, 64, seed=5)
        for i, r in enumerate(reqs):
            r["arrival_ts"] = round(0.25 * i, 6)
        h = workload_hash(reqs)
        shuffled = list(reqs)
        random.Random(7).shuffle(shuffled)
        self.assertNotEqual([r["order"] for r in shuffled], [r["order"] for r in reqs])
        self.assertEqual(h, workload_hash(shuffled))
        prompt_mut = [dict(r) for r in reqs]
        ids = list(prompt_mut[3]["prompt_token_ids"])
        ids[0] += 1
        prompt_mut[3]["prompt_token_ids"] = ids
        self.assertNotEqual(h, workload_hash(prompt_mut))
        arrival_mut = [dict(r) for r in reqs]
        arrival_mut[3]["arrival_ts"] = arrival_mut[3]["arrival_ts"] + 0.5
        self.assertNotEqual(h, workload_hash(arrival_mut))

    def test_workload_identity_hash(self):
        from quettabench.workloads.base import workload_hash

        reqs = synth_requests(12, 64, seed=2)
        for i, r in enumerate(reqs):
            r["output_length"] = 128 + i
        h = workload_hash(reqs)
        self.assertEqual(h, workload_hash(list(reversed(reqs))), "hash must be order-independent")
        self.assertNotEqual(h, workload_hash(reqs[:-1]), "dropping a request must change the hash")
        altered = [dict(r) for r in reqs]
        altered[0] = {**altered[0], "output_length": altered[0]["output_length"] + 1}
        self.assertNotEqual(h, workload_hash(altered), "changing requested output must change the hash")

    def test_chat_requests_hash_their_messages(self):
        from quettabench.workloads.base import Request, workload_hash

        def chat(text, reply="r"):
            return [
                Request(
                    [],
                    0,
                    output_length=8,
                    messages=[{"role": "user", "content": text}, {"role": "assistant", "content": reply}],
                )
            ]

        self.assertNotEqual(workload_hash(chat("a")), workload_hash(chat("b")))
        # Assistant content is the engine's reply in a live session, so it does not count.
        # A recorded reply is sent, so it is hashed; a live reply (the run writes the engine's answer there) is not.
        self.assertNotEqual(workload_hash(chat("a", "x")), workload_hash(chat("a", "y")))
        self.assertEqual(
            workload_hash(chat("a", "x"), live_replies=True), workload_hash(chat("a", "y"), live_replies=True)
        )
        ids = [Request([1, 2, 3], 3, output_length=8)]
        with_messages = [Request([1, 2, 3], 3, output_length=8, messages=chat("a")[0].messages)]
        self.assertEqual(workload_hash(ids), workload_hash(with_messages))

    def test_serving_emits_verdicts(self):
        schema = (QB / "config" / "schema.py").read_text()
        for field in ("sla_ttft_ms", "sla_tpot_ms"):
            self.assertIn(field, schema)
        lines = (QB / "metrics" / "results.py").read_text()
        for tag in ("SLA_SUMMARY", "BURST_SUMMARY", "SPEC_DECODE_SUMMARY"):
            self.assertIn(tag, lines)
        self.assertIn("FIDELITY", (QB / "compare.py").read_text())

    def test_burst_recovery_and_acceptance(self):
        from quettabench.metrics.summary import acceptance, burst_recovery

        self.assertEqual(acceptance([1, 2, 3, 4], [1, 2, 9, 4]), (2, 0.5))
        self.assertEqual(acceptance([], [])[0], 0)
        recs = (
            [{"arrival_s": t, "ttft_ms": 100.0} for t in range(0, 5)]
            + [{"arrival_s": t, "ttft_ms": 9000.0} for t in range(5, 10)]
            + [{"arrival_s": t, "ttft_ms": 100.0} for t in range(15, 20)]
        )
        rec_s, peak = burst_recovery(recs, sla_ttft_ms=1000.0, window_s=5.0)
        self.assertEqual(peak, 9000.0)
        self.assertIsNotNone(rec_s)
        self.assertGreater(rec_s, 0)
        never = [{"arrival_s": t, "ttft_ms": 9000.0} for t in range(0, 10)]
        self.assertIsNone(burst_recovery(never, 1000.0, 5.0)[0])

    def test_r2_tokenize_and_output_ids_survive_load(self):
        from quettabench.workloads import tokenize as trace_tokenize

        importlib.reload(trace_tokenize)
        recs = [
            {
                "model": "DS",
                "session_id": "s0",
                "turns": [{"turn_index": 0, "prompt_text": "ab", "reasoning_text": "c", "content_text": "d"}],
            }
        ]
        reqs = trace_tokenize.r2_to_requests(recs, encode=lambda s: [ord(ch) for ch in s])
        self.assertEqual(reqs[0]["prompt_token_ids"], [97, 98])
        self.assertEqual(reqs[0]["output_token_ids"], [99, 100])
        self.assertEqual(reqs[0]["output_length"], 2)
        self.assertEqual(reqs[0]["source"], "DS")
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            for r in reqs:
                fh.write(json.dumps(r) + "\n")
            p = fh.name
        loaded = load_trace(p)
        os.unlink(p)
        self.assertEqual(loaded[0]["output_token_ids"], [99, 100])

    def test_trace_shapes_parse(self):

        from quettabench.workloads.grid import take

        tf = tempfile.mktemp()
        open(tf, "w").write(
            json.dumps({"prompt_token_ids": [1, 2, 3, 4, 5]})
            + "\n"
            + json.dumps({"prompt_len": 40})
            + "\n"
            + json.dumps({"input_length": 64, "output_length": 128})
            + "\n"
        )
        tr = load_trace(tf)
        self.assertEqual([r["prompt_len"] for r in tr], [5, 40, 64])
        self.assertEqual(tr[2]["output_length"], 128)
        prompts, cycled = take(tr, 6, 20)
        self.assertTrue(all(len(p) == 20 for p in prompts))
        self.assertTrue(cycled)
        os.remove(tf)

    def test_grid_knows_the_trace_mode(self):
        src = (QB / "workloads" / "grid.py").read_text() + (QB / "config" / "env_map.py").read_text()
        self.assertIn('"trace"', src)
        self.assertIn("QBENCH_TRACE", src)

    def test_baseline_age_ignores_local_timezone(self):
        out = self._table(
            "LOOP ctx=1024 bs=1 kv=fp16 ms_per_step=10.000 k=100\n",
            env={"TZ": "Asia/Tokyo"},
        )
        self.assertIn("(0.0d)", out)


class ConfigTree(unittest.TestCase):
    def test_grid_sizes_and_step_points(self):
        self.assertEqual(len(_config("llama").grid.cells), 15)
        self.assertEqual(len(_config("deepseek").grid.cells), 12)
        self.assertEqual(len(_config("qwen3").grid.cells), 16)
        self.assertEqual(_config("llama").grid.step_points, (60, 230, 400))

    def test_decode_batch_run_cells(self):
        grid = _config("decode_batch_llama").grid
        self.assertEqual(grid.cells, tuple((20000, bs) for bs in (1, 2, 4, 8, 11, 16, 24)))
        self.assertEqual(grid.cells_over_maxlen, ())

    def test_qwen3_resolves_dense_hybrid_kv(self):
        e = _config("qwen3").engine
        # Hybrid stack: KV lives only in the 16 full-attention layers.
        self.assertEqual(
            (e.tp, e.kv_bytes_per_token, e.dtype, e.ep, e.verified), (4, 16 * 2 * 4 * 256 * 2, "bfloat16", False, False)
        )

    def test_pcie_pins_the_collective(self):
        coll = _config("llama", "hardware.link_profile=pcie").hardware.collective
        self.assertEqual(
            set(coll),
            {
                "NCCL_ALGO",
                "NCCL_PROTO",
                "NCCL_P2P_LEVEL",
                "NCCL_IB_DISABLE",
                "NCCL_SOCKET_IFNAME",
                "LLMSRV_NO_NVLS",
                "LLMSRV_TWOSHOT_MIN_BYTES",
            },
        )
        self.assertEqual(
            (coll["NCCL_ALGO"], coll["NCCL_PROTO"], coll["NCCL_P2P_LEVEL"]),
            ("allreduce:tree;allgather:ring", "Simple", "SYS"),
        )

    def test_nvlink_exports_only_ib(self):
        # nvlink: pins come back empty so NCCL keeps NVLS/LL128; only IB stays off.
        coll = _config("llama", "hardware.link_profile=nvlink").hardware.collective
        self.assertEqual({k: v for k, v in coll.items() if v}, {"NCCL_IB_DISABLE": "1"})

    def test_unknown_link_profile_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "unknown link profile 'tcp'"):
            _config("llama", "hardware.link_profile=tcp")

    def test_max_seq_headroom(self):
        h = _config("llama").hardware
        self.assertEqual((h.timing_steps, h.max_seq_headroom), (100, 28))


class TraceWorkloads(unittest.TestCase):
    def test_load_trace_carries_arrivals_and_sessions(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.jsonl"
            p.write_text(
                json.dumps({"input_length": 8, "output_length": 4, "timestamp": 2000, "session_id": "s1"})
                + "\n"
                + json.dumps({"prompt_token_ids": [5, 6, 7], "output_length": 2, "arrival_ts": 3.5})
                + "\n"
            )
            reqs = load_trace(str(p))
        self.assertEqual(reqs[0]["arrival_ts"], 2.0)
        self.assertEqual(reqs[0]["session_id"], "s1")
        self.assertEqual(reqs[0]["output_length"], 4)
        self.assertEqual(reqs[1]["prompt_token_ids"], [5, 6, 7])
        self.assertEqual(reqs[1]["arrival_ts"], 3.5)
        self.assertEqual(reqs[1]["output_length"], 2)

    def test_serve_helpers_are_gpu_free(self):
        # The serving procedure must import without vLLM (CI has no GPU stack).
        from quettabench.metrics.summary import summarize_serve
        from quettabench.modes import serve  # noqa: F401
        from quettabench.workloads.arrival import rebase_arrivals

        self.assertEqual(rebase_arrivals([10.0, 11.0, 14.0], speed=2.0), [0.0, 0.5, 2.0])
        self.assertEqual(rebase_arrivals([None, None], speed=1.0), [0.0, 0.0])
        s = summarize_serve(
            [
                {"ttft_ms": 10.0, "tpot_ms": 5.0, "out_tokens": 3},
                {"ttft_ms": 30.0, "tpot_ms": None, "out_tokens": 1},
                {"ttft_ms": 20.0, "tpot_ms": 7.0, "out_tokens": 3},
            ],
            wall_s=2.0,
        )
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["ttft_ms"]["p50"], 20.0)
        self.assertAlmostEqual(s["ttft_ms"]["p99"], 29.8)
        self.assertEqual(s["tpot_ms"]["p50"], 6.0)
        self.assertEqual(s["tpot_ms"]["p90"], 6.8)
        self.assertAlmostEqual(s["tok_s"], 3.5)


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


def logit_row(i, argmax, gap, logprob):
    return {"request_index": i, "logits": {"argmax": argmax, "top2_gap": gap, "logprob": logprob}}


REF = [logit_row(0, [5, 6, 7, 8], [2.0, 0.05, 1.0, 3.0], [-0.1, -0.2, -0.3, -0.4])]
REF[0]["logits"]["near_tie_tokens"] = {"1": [6, 9]}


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
        rows = compare.logit(REF, REF)
        self.assertEqual(rows[-1]["verdict"], "PASS")
        self.assertEqual(rows[-1]["delta_max"], 0.0)

    def test_near_tie_flip_passes_and_hard_flip_fails(self):
        near = [logit_row(0, [5, 9, 7, 8], [0, 0, 0, 0], [-0.1, -0.25, -0.3, -0.4])]
        rows = compare.logit(near, REF)
        self.assertEqual((rows[-1]["near_tie_flips"], rows[-1]["verdict"]), (1, "PASS"))
        hard = [logit_row(0, [5, 6, 9, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -0.9])]
        rows = compare.logit(hard, REF)
        self.assertEqual(rows[-1]["verdict"], "FAIL")
        self.assertAlmostEqual(rows[-1]["delta_max"], 0.5)
        text = compare.render_agreement(rows)
        self.assertEqual(text[0], "DISAGREE req 0 pos=2 reference_gap=1.0000 reference=7 ours=9")
        self.assertEqual(text[-1], "FIDELITY verdict=FAIL hard_disagreements=1")

    def test_one_bf16_step_is_a_near_tie(self):
        ref = [logit_row(0, [5, 6], [0.125, 0.126], [-0.1, -0.2])]
        ref[0]["logits"]["near_tie_tokens"] = {"0": [5, 9]}
        rows = compare.logit([logit_row(0, [9, 6], [0, 0], [-0.1, -0.2])], ref)
        self.assertEqual((rows[-1]["near_tie_flips"], rows[-1]["verdict"]), (1, "PASS"))
        rows = compare.logit([logit_row(0, [5, 9], [0, 0], [-0.1, -0.2])], ref)
        self.assertEqual(rows[-1]["verdict"], "FAIL")

    def test_a_close_top_two_does_not_excuse_a_distant_winner(self):
        ref = [logit_row(0, [0], [0.05], [-0.7])]
        ours = [logit_row(0, [2], [1.0], [-0.7])]
        self.assertEqual(compare.logit(ours, ref)[-1]["verdict"], "WITHHELD")
        ref[0]["logits"]["near_tie_tokens"] = {"0": [0, 1]}
        self.assertEqual(compare.logit(ours, ref)[-1]["verdict"], "FAIL")
        ref[0]["logits"]["near_tie_tokens"]["0"].append(2)
        self.assertEqual(compare.logit(ours, ref)[-1]["verdict"], "PASS")

    def test_the_logprob_delta_p95_is_the_linear_percentile(self):
        ours = [logit_row(0, [5, 6, 7, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -10.4])]
        self.assertAlmostEqual(compare.logit(ours, REF)[-1]["delta_p95"], 8.5)

    def test_missing_prompts_or_positions_are_withheld(self):
        other = [logit_row(1, [5, 6, 7, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -0.4])]
        short = [logit_row(0, [5, 6], [0, 0], [-0.1, -0.2])]
        for ours in (other, short, [*REF, *other]):
            with self.subTest(ours=ours):
                self.assertEqual(compare.logit(ours, REF)[-1]["verdict"], "WITHHELD")


class Band(unittest.TestCase):
    ONE_FLIP = [logit_row(0, [5, 9, 7, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -0.4])]
    TWO_FLIPS = [logit_row(0, [1, 9, 7, 8], [0, 0, 0, 0], [-0.1, -0.2, -0.3, -0.4])]

    def test_inside_the_worst_floor_run_passes(self):
        row = compare.band_counts(self.ONE_FLIP, REF, [REF, self.TWO_FLIPS])
        self.assertEqual((row["flips"], row["floor_flips"], row["verdict"]), (1, [0, 2], "PASS"))
        self.assertEqual(
            compare.render_agreement([row]), ["BAND verdict=PASS flips=1 floor=2 floor_flips=0,2 positions=4"]
        )

    def test_above_the_floor_fails(self):
        self.assertEqual(compare.band_counts(self.TWO_FLIPS, REF, [self.ONE_FLIP])["verdict"], "FAIL")

    def test_different_position_counts_are_withheld(self):
        short = [logit_row(0, [5, 6], [0, 0], [-0.1, -0.2])]
        self.assertEqual(compare.band_counts(self.ONE_FLIP, REF, [short])["verdict"], "WITHHELD")

    def test_flips_in_another_cell_cannot_cover_a_regression(self):
        def grid(first, second):
            return [
                {**logit_row(i, ids, [0.0, 0.0], [-0.7, -0.7]), "cell": {"ctx": 3, "bs": bs, "tp": 1}}
                for i, (bs, ids) in enumerate(((1, first), (2, second), (2, [0, 0])))
            ]

        row = compare.band_counts(grid([1, 1], [0, 0]), grid([0, 0], [0, 0]), [grid([0, 0], [1, 1])])
        self.assertEqual((row["flips"], row["floor"], row["verdict"]), (2, 2, "FAIL"))
        self.assertIn("BAND cell=3x1 flips=2 floor=0", compare.render_agreement([row]))

    def test_rows_without_run_records_are_withheld(self):
        runs = [compare.ScoredRun(name, {}, rows) for name, rows in (("ours", self.ONE_FLIP), ("anchor", REF))]
        self.assertEqual(compare.band(*runs, [compare.ScoredRun("floor", {}, REF)])["verdict"], "WITHHELD")


class FidelityCoverage(unittest.TestCase):
    """compare's verdicts on run dirs: every prompt and position present, the run's own plan, one checkpoint."""

    PARENT, CHILD = "sha256:" + "a" * 64, "sha256:" + "b" * 64

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_dir(self, name, prompts=("first", "second"), positions=2, status="ok", version="test", *,
                plan=("first", "second"), engine="vllm", dtype="bfloat16", observed=None, checkpoint=PARENT,
                layers=None, derivation=None):  # fmt: skip
        path = self.root / name
        path.mkdir()
        run = {
            "config": {
                "engine": {"name": engine, "tp": 1, "dtype": dtype, "layers": layers},
                "grid": {"cells": [[3, 2]]},
                "mode": {"return_outputs": "logits"},
            },
            "provenance": {
                "started": f"2026-11-28T00:00:00.{len(list(self.root.iterdir())):06d}+00:00",
                "finished": "2026-11-29T00:00:00+00:00",
                "engine_version": version,
                "scored_checkpoint": checkpoint,
                "scored_checkpoint_rule": CHECKPOINT_RULE,
                "scored_derivation": derivation,
            },
            "run_status": {"status": status},
            "summary": {"grid": {"events": [], "score_plan": {"3x2": list(plan)}, "score_dtype": observed or dtype}},
        }
        (path / "run.json").write_text(json.dumps(run))
        scores = {"argmax": [1] * positions, "top2_gap": [1.0] * positions, "logprob": [-0.5] * positions}
        if engine == "reference":
            scores["cuda_matmul_precision"] = "ieee"
        cell = {"ctx": 3, "bs": 2, "tp": 1, "phase": "logits"}
        rows = ({"success": True, "sent_digest": p, "cell": cell, "logits": scores} for p in prompts)
        (path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(path)

    def edit_rows(self, path, edit):
        f = Path(path) / "requests.jsonl"
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        edit(rows)
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))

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

    def test_legacy_model_weights_override_and_duplicate_tensor_records_withhold(self):
        # The old writer issued these matching identities for a redirected model and a tensor in two shards.
        for case, digest, extra in (
            (
                "redirect",
                "f89a6a9a2babf7e9b58508755546ae9feebeda93a442a1782e84ed78940c084f",
                {"vllm": {"model_weights": "s3://bucket/other-weights"}},
            ),
            ("duplicate", "4803e2bef829c895b4e873bed45e0be842eed27c7624ddd1ae9240362223a272", {}),
        ):
            with self.subTest(case=case):
                identity = f"sha256:{digest}"
                ours = self.run_dir(case, checkpoint=identity)
                anchor = self.anchor(case + "-ref", checkpoint=identity)
                floor = self.run_dir(case + "-floor", engine="reference", checkpoint=identity)
                record = Path(ours, "run.json")
                doc = json.loads(record.read_text())
                doc["config"]["engine"]["extra"] = extra
                del doc["provenance"]["scored_checkpoint_rule"]
                record.write_text(json.dumps(doc))
                self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 1), ["WITHHELD", "WITHHELD"])
                rows = json.loads((self.root / "report.json").read_text())["agreement"]
                self.assertEqual(
                    [r["reason"] for r in rows if "verdict" in r],
                    [f"{ours}: scored before the checkpoint allow-list; rescore"] * 2,
                )

    def test_checkpoint_rule_is_checked_on_the_anchor_and_every_floor(self):
        ours, anchor = self.run_dir("ours"), self.anchor()
        first, second = (self.run_dir(f"floor-{i}", engine="reference") for i in (1, 2))
        args = [ours, anchor, "--floor", first, "--floor", second]
        for path, fidelity in ((anchor, "WITHHELD"), (second, "PASS")):
            record = Path(path, "run.json")
            original = record.read_text()
            for rule in (None, "unknown-rule", True):
                with self.subTest(path=path, rule=rule):
                    doc = json.loads(original)
                    doc["provenance"]["scored_checkpoint_rule"] = rule
                    record.write_text(json.dumps(doc))
                    self.assertEqual(self.verdicts(args, 1), [fidelity, "WITHHELD"])
            record.write_text(original)

    def test_missing_evidence_on_either_side_withholds(self):
        good = self.run_dir("good")
        for name, kw in (
            ("position", {"positions": 1}),
            ("prompt", {"prompts": ["first"]}),
            ("failed", {"status": "failed"}),
            ("version", {"version": None}),
        ):
            bad = self.run_dir(name, **kw)
            for pair in ([bad, good], [good, bad], [bad, bad]):
                with self.subTest(name=name, pair=pair):
                    self.assertEqual(self.verdicts(pair, 1), ["WITHHELD"])

    def test_invalid_scores_withhold(self):
        good = self.run_dir("good")
        for field, value in (("argmax", None), ("top2_gap", -1), ("logprob", float("nan"))):
            bad = self.run_dir(field)
            self.edit_rows(bad, lambda rows, f=field, v=value: rows[0]["logits"][f].__setitem__(0, v))
            with self.subTest(field=field):
                self.assertEqual(self.verdicts([bad, good], 1), ["WITHHELD"])

    def test_each_run_must_score_its_own_plan_in_order(self):
        for label, sent in (("repeat", ["first", "first"]), ("swap", ["second", "first"])):
            ours = self.run_dir(f"{label}-ours", prompts=sent)
            floor = self.run_dir(f"{label}-floor", engine="reference", prompts=sent)
            with self.subTest(label=label):
                args = [ours, self.anchor(f"{label}-anchor", prompts=sent), "--floor", floor]
                self.assertEqual(self.verdicts(args, 1), ["WITHHELD", "WITHHELD"])
        clone = ["first", "first"]
        ours = self.run_dir("clone", prompts=clone, plan=clone)
        anchor = self.anchor("clone-anchor", prompts=clone, plan=clone)
        floor = self.run_dir("clone-floor", engine="reference", prompts=clone, plan=clone)
        self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 0), ["PASS", "PASS"])

    def test_wrong_floor_engine_is_reported_before_missing_matmul_precision(self):
        ours, anchor, floor = self.run_dir("ours"), self.anchor(), self.run_dir("vllm-floor")
        self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 1), ["PASS", "WITHHELD"])
        band = json.loads((self.root / "report.json").read_text())["agreement"][-1]
        self.assertIn("a floor must be a reference run", band["reason"])

    def test_every_floor_must_match_the_anchor_and_the_candidate(self):
        ours, anchor = self.run_dir("ours"), self.anchor()
        first = self.run_dir("first", engine="reference")
        for field, value in (
            ("checkpoint", self.CHILD),
            ("checkpoint", None),
            ("dtype", "float16"),
            ("observed", "float32"),
            ("engine", "vllm"),
            ("layers", 4),
            ("version", "other"),
            ("prompts", ["first", "third"]),
            ("status", "failed"),
        ):
            floor = self.run_dir(f"floor-{field}-{value}", **{"engine": "reference", field: value})
            with self.subTest(field=field, value=value):
                self.assertEqual(
                    self.verdicts([ours, anchor, "--floor", first, "--floor", floor], 1), ["PASS", "WITHHELD"]
                )

    def test_the_anchor_and_the_candidates_dtype_must_be_known(self):
        floor = self.run_dir("floor", engine="reference")
        ours, anchor = self.run_dir("ours"), self.anchor()
        for name, args in (
            ("unresolved", [self.run_dir("unresolved", dtype="auto"), anchor]),
            ("wrong-role", [ours, self.run_dir("wrong-role", dtype="float32")]),
            ("wrong-precision", [ours, self.run_dir("wrong-precision", engine="reference")]),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.verdicts([*args, "--floor", floor], 1), ["PASS", "WITHHELD"])
        legacy = self.anchor("legacy", checkpoint=None)
        self.assertEqual(self.verdicts([ours, legacy, "--floor", floor], 1), ["WITHHELD", "WITHHELD"])

    def test_a_cut_dir_stands_for_its_parent_only_through_its_own_lineage(self):
        anchor, floor = self.anchor(layers=13), self.run_dir("floor", engine="reference", layers=13)
        for n, lineage in enumerate(
            (
                None,
                {"parent": self.PARENT, "child": self.PARENT, "layers": 13},
                {"parent": self.PARENT, "child": self.CHILD, "layers": 12},
            )
        ):
            ours = self.run_dir(f"cut-{n}", checkpoint=self.CHILD, derivation=lineage)
            with self.subTest(lineage=lineage):
                self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 1), ["WITHHELD", "WITHHELD"])

    def test_positive_log_probability_withholds_a_floor(self):
        ours, anchor = self.run_dir("ours"), self.anchor()
        floor = self.run_dir("floor", engine="reference")
        self.edit_rows(floor, lambda rows: rows[0]["logits"]["logprob"].__setitem__(0, 1))
        self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 1), ["PASS", "WITHHELD"])
        self.assertEqual(self.verdicts([floor, anchor], 1), ["WITHHELD"])

    def test_unknown_tie_evidence_is_counted_alongside_a_hard_flip(self):
        ours, anchor = self.run_dir("ours"), self.anchor()
        self.edit_rows(ours, lambda rows: rows[0]["logits"].update(argmax=[2, 2]))
        self.edit_rows(anchor, lambda rows: rows[0]["logits"].update(top2_gap=[0.0, 2.0]))
        self.assertEqual(self.verdicts([ours, anchor], 1), ["FAIL"])
        summary = json.loads((self.root / "report.json").read_text())["agreement"][-1]
        self.assertEqual(
            (summary["unresolved_flips"], summary["hard_disagreements"], summary["argmax_agree"]), (1, 1, 2)
        )
        self.assertIn("unresolved_flips=1", "\n".join(compare.render_agreement([summary])))

    def test_explicit_pt_cannot_reuse_a_legacy_checkpoint_claim(self):
        ours, anchor = self.run_dir("ours"), self.anchor()
        floor = self.run_dir("floor", engine="reference")
        record = Path(ours, "run.json")
        run = json.loads(record.read_text())
        for key in ("load_format", "load-format"):
            with self.subTest(key=key):
                run["config"]["engine"]["extra"] = {"vllm": {key: "pt"}}
                record.write_text(json.dumps(run))
                self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 1), ["WITHHELD", "WITHHELD"])
                report = json.loads((self.root / "report.json").read_text())
                self.assertTrue(
                    all("load_format=pt" in row["reason"] for row in report["agreement"] if "verdict" in row)
                )

    def test_archiving_or_renaming_does_not_make_an_independent_measurement(self):
        candidate, anchor = self.run_dir("ours", engine="reference"), self.anchor()
        self.edit_rows(candidate, lambda rows: rows[0]["logits"].update(argmax=[2, 2]))
        alias, copied = self.root / "link", self.root / "archive"
        alias.symlink_to(candidate, target_is_directory=True)
        shutil.copytree(candidate, copied)
        record = copied / "run.json"
        run = json.loads(record.read_text())
        run["config"]["run_name"] = "renamed"
        run["provenance"]["pulled"] = "after the run"
        record.write_text(json.dumps(run))
        for floor in (candidate, alias, copied):
            with self.subTest(floor=floor):
                self.assertEqual(self.verdicts([candidate, anchor, "--floor", str(floor)], 1), ["FAIL", "WITHHELD"])
        for key in ("started", "finished"):
            incomplete = {**run, "provenance": {k: v for k, v in run["provenance"].items() if k != key}}
            record.write_text(json.dumps(incomplete))
            for pair in ((candidate, str(copied)), (str(copied), candidate)):
                with self.subTest(key=key, pair=pair):
                    self.assertEqual(self.verdicts([pair[0], anchor, "--floor", pair[1]], 1)[-1], "WITHHELD")

    def test_anchor_cannot_also_be_the_candidate(self):
        anchor = self.anchor()
        archived = self.root / "archive"
        shutil.copytree(anchor, archived)
        record = archived / "run.json"
        run = json.loads(record.read_text())
        for key in ("started", "finished"):
            run["provenance"][key] = run["provenance"][key].replace("+00:00", "Z")
        record.write_text(json.dumps(run))
        floor = self.run_dir("floor", engine="reference", dtype="float32")
        for candidate in (anchor, str(archived)):
            with self.subTest(candidate=candidate):
                self.assertEqual(self.verdicts([candidate, anchor, "--floor", floor], 1), ["WITHHELD", "WITHHELD"])

    def test_band_report_names_the_floor_for_each_flip_count(self):
        ours, anchor = self.run_dir("ours"), self.anchor()
        floor1, floor2 = (self.run_dir(k, engine="reference") for k in ("first", "second"))
        self.edit_rows(floor1, lambda rows: rows[0]["logits"]["argmax"].__setitem__(0, 2))
        self.assertEqual(self.verdicts([ours, anchor, "--floor", floor1, "--floor", floor2], 0), ["PASS", "PASS"])
        band = json.loads((self.root / "report.json").read_text())["agreement"][-1]
        self.assertEqual(band["floor_flips"], [1, 0])
        self.assertEqual([f["path"] for f in band["floor_runs"]], [floor1, floor2])
        self.assertTrue(all(f["finished"] == "2026-11-29T00:00:00+00:00" for f in band["floor_runs"]))

    def test_band_checks_the_precision_of_every_anchor_and_floor_prompt(self):
        for dtype in ("float32", "bfloat16"):
            ours, anchor = self.run_dir("ours-" + dtype, dtype=dtype), self.anchor("anchor-" + dtype)
            floor = self.run_dir("floor-" + dtype, engine="reference", dtype=dtype)
            ieee = self.run_dir("ieee-" + dtype, engine="reference", dtype=dtype)
            self.edit_rows(ours, lambda rows: rows[0]["logits"].update(argmax=[2, 2]))
            args = [ours, anchor, "--floor", ieee, "--floor", floor]
            self.assertEqual(self.verdicts(args, 1), ["FAIL", "FAIL"])
            self.edit_rows(floor, lambda rows: rows[0]["logits"].update(argmax=[2, 2]))
            self.assertEqual(self.verdicts(args, 0), ["FAIL", "PASS"])
            for ref in (anchor, floor, ieee):
                for state in ("tf32", None):
                    with self.subTest(dtype=dtype, ref=ref, state=state):
                        if state is None:
                            self.edit_rows(ref, lambda rows: rows[-1]["logits"].pop("cuda_matmul_precision"))
                        else:
                            self.edit_rows(ref, lambda rows: rows[-1]["logits"].update(cuda_matmul_precision=state))
                        self.assertEqual(self.verdicts(args, 1), ["FAIL", "WITHHELD"])
                        band = json.loads((self.root / "report.json").read_text())["agreement"][-1]
                        self.assertIn(ref, band["reason"])
                        self.edit_rows(ref, lambda rows: rows[-1]["logits"].update(cuda_matmul_precision="ieee"))
            record = Path(floor, "run.json")
            run = json.loads(record.read_text())
            run["provenance"]["inherited_env"] = {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}
            record.write_text(json.dumps(run))
            self.assertEqual(self.verdicts(args, 1), ["FAIL", "WITHHELD"])

    def test_with_a_floor_band_sets_the_exit_code(self):
        ours, floor, anchor = self.run_dir("ours"), self.run_dir("floor", engine="reference"), self.anchor()
        for run in (ours, floor):
            self.edit_rows(run, lambda rows: rows[0]["logits"]["argmax"].__setitem__(0, 2))
        self.assertEqual(self.verdicts([ours, anchor], 1), ["FAIL"])
        self.assertEqual(self.verdicts([ours, anchor, "--floor", floor], 0), ["FAIL", "PASS"])


NOW = calendar.timegm(time.strptime("2026-09-21T14:13:20Z", "%Y-%m-%dT%H:%M:%SZ")) + 2.5 * 86400


def golden_pair(log="bench_loop.log", **kw):
    return compare.pair(
        compare.read_bench_log(FIXTURES / log), compare.read_baseline(FIXTURES / "baseline_llama.json"), now=NOW, **kw
    )


def by_cell(report):
    return {(r["ctx"], r["bs"]): r for r in report.rows}


class GoldenRows(unittest.TestCase):
    def test_fits_read_at_different_positions_are_withheld(self):
        a = compare.row(128, 1, 1, 10, group="slope", kv="fp16", measured=False, ms_at_eval=10, eval_pos=32)
        b = {**a, "ms_at_eval": 12, "eval_pos": 96}
        row = compare.pair_row(a, b, golden_pair())
        self.assertEqual((row["ratio"], row["withheld"]), (None, ["eval_pos"]))
        self.assertNotIn("eval_pos", compare.pair_row(a, {**b, "eval_pos": 32}, golden_pair())["withheld"])

    def test_loop_log_reasons(self):
        report = golden_pair()
        rows = by_cell(report)
        self.assertEqual(rows[(100, 1)]["withheld"], ["kv"])
        self.assertEqual(rows[(4096, 8)]["withheld"], ["kv"])
        # LOW R2, RAW and EAGER are flags only: the ratio stays.
        for cell, flag in (((1024, 16), "LOW R2"), ((4096, 64), "RAW"), ((100, 8), "EAGER")):
            self.assertIn(flag, rows[cell]["flags"])
            self.assertEqual(rows[cell]["withheld"], [])
            self.assertIsNotNone(rows[cell]["ratio"])
        self.assertEqual(report.ours_only, [(2048, 4, 2), (8192, 1, 1)])
        self.assertEqual(report.tps_without_theirs, [2])
        self.assertAlmostEqual(report.age_days, 2.5)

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

    def test_different_hashes_withhold_every_row(self):
        report = compare.pair(*self.sides("aaaa", "bbbb"), now=NOW)
        self.assertTrue(report.workload_mismatch)
        self.assertTrue(all("workload" in r["withheld"] and r["ratio"] is None for r in report.rows))
        self.assertIn("WORKLOAD MISMATCH engine=aaaa vllm=bbbb", compare.render(report))

    def test_one_missing_hash_joins_on_cells_alone(self):
        for hashes in (("aaaa", None), (None, "bbbb"), ("aaaa", "aaaa")):
            report = compare.pair(*self.sides(*hashes), now=NOW)
            self.assertFalse(report.workload_mismatch)
            self.assertEqual(compare.render(report), compare.render(golden_pair()))


class NotComparableGate(unittest.TestCase):
    def test_a_partial_run_or_an_unlisted_file_withholds_every_ratio_and_says_why(self):
        partial = {"run_status": {"status": "partial", "reason": "1 of 8 requests failed"}}
        loose = {"summary": {"trace": {"manifest": {"file": "data/t.jsonl", "comparable": False}}}}
        self.assertEqual(compare.not_comparable(partial), "run status partial: 1 of 8 requests failed")
        self.assertEqual(compare.not_comparable(loose), "data/t.jsonl is not the file data/MANIFEST.json lists")
        unlisted = {"summary": {"trace": {"manifest": {"file": "data/u.jsonl", "listed": False, "comparable": False}}}}
        self.assertEqual(compare.not_comparable(unlisted), "data/u.jsonl is not listed in data/MANIFEST.json")
        self.assertIsNone(compare.not_comparable({"run_status": {"status": "ok"}}))
        # Since named traces: the run says whether its trace may be ranked, and why not.
        retired = {"summary": {"trace": {"comparable": False, "not_comparable": "trace t@0123456789ab is retired"}}}
        self.assertEqual(compare.not_comparable(retired), "trace t@0123456789ab is retired")
        self.assertIsNone(compare.not_comparable({"summary": {"trace": {"comparable": True, "not_comparable": None}}}))
        ours = compare.read_bench_log(FIXTURES / "bench_loop.log")
        theirs = compare.read_baseline(BASELINE)
        ours.header["not_comparable"] = compare.not_comparable(partial)
        report = compare.pair(ours, theirs, now=NOW)
        self.assertFalse(report.comparable)
        self.assertTrue(report.rows and all("run" in r["withheld"] and r["ratio"] is None for r in report.rows))
        self.assertIn(
            "NOT COMPARABLE engine: run status partial: 1 of 8 requests failed; ratios withheld", compare.render(report)
        )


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


MIX = {
    "input_tokens": {"p10": 50, "p50": 150, "p90": 300, "mean": 160.0},
    "output_tokens": {"p10": 10, "p50": 10, "p90": 10, "mean": 10.0},
    "uncached_prefill_tokens": None,
    "tool_wait_s": {"p10": 0.0, "p50": 0.2, "p90": 0.5, "mean": 0.25},
    "session_turns": {"p10": 2, "p50": 2, "p90": 3, "mean": 2.5},
}


class WorkloadMixGate(unittest.TestCase):
    def test_mixes_within_five_percent_agree_and_beyond_it_are_named(self):
        near = {**MIX, "input_tokens": {**MIX["input_tokens"], "p50": 157.5}}  # 5% of 157.5 is 7.9: within
        self.assertEqual(compare.mix_diff(MIX, near), [])
        far = {**MIX, "input_tokens": {**MIX["input_tokens"], "p50": 165}, "tool_wait_s": None}
        self.assertEqual(compare.mix_diff(MIX, far), ["input_tokens p50: 150 vs 165", "tool_wait_s: in one run only"])
        self.assertEqual(compare.mix_diff(None, None), [])

    def test_a_wait_difference_under_its_floor_is_not_a_mix_difference(self):
        # Recorded waits off: realized waits are the client's turnaround, 1.6 against 2.0 ms, 21% apart but noise.
        a = {**MIX, "tool_wait_s": {"p10": 0.001, "p50": 0.0016, "p90": 0.003, "mean": 0.0018}}
        b = {**MIX, "tool_wait_s": {"p10": 0.001, "p50": 0.0020, "p90": 0.003, "mean": 0.0022}}
        self.assertEqual(compare.mix_diff(a, b), [])
        # Recorded waits on: 1.0 against 1.2 s is past both the 5% and the 50 ms floor.
        c = {**MIX, "tool_wait_s": {"p10": 0.5, "p50": 1.0, "p90": 2.0, "mean": 1.1}}
        d = {**MIX, "tool_wait_s": {"p10": 0.5, "p50": 1.2, "p90": 2.0, "mean": 1.1}}
        self.assertEqual(compare.mix_diff(c, d), ["tool_wait_s p50: 1 vs 1.2"])

    def test_a_mix_difference_withholds_every_ratio_and_names_the_field(self):
        ours = compare.read_bench_log(FIXTURES / "bench_loop.log")
        theirs = compare.read_baseline(BASELINE)
        ours.header["workload_mix"] = MIX
        theirs.header["workload_mix"] = {**MIX, "output_tokens": {**MIX["output_tokens"], "mean": 12.0}}
        report = compare.pair(ours, theirs, now=NOW)
        self.assertTrue(report.rows and all("mix" in r["withheld"] and r["ratio"] is None for r in report.rows))
        self.assertIn("MIX DIFF output_tokens mean: 10 vs 12; ratios withheld", compare.render(report))


class ServerParity(unittest.TestCase):
    def test_two_launches_of_one_server_pass_whatever_their_launch_token(self):
        a, b = observed_run(), observed_run()
        for run, token in ((a, "qbench-668107162b5ac704"), (b, "qbench-391048b418058c4f")):
            run["provenance"]["server_observed"]["process"]["argv"] += ["--served-model-name", "m", token]
        self.assertEqual(compare.server_parity(a, b), [])

    def test_two_runs_on_one_server_config_pass_whatever_their_port_and_shell(self):
        a = observed_run(port=8000, env={"VLLM_X": "1", "PWD": "/a", "SSH_TTY": "/dev/pts/1"})
        b = observed_run(port=8001, env={"VLLM_X": "1", "PWD": "/b"})
        self.assertEqual(compare.server_parity(a, b), [])

    def test_two_launches_of_a_matched_server_pass_though_the_memory_it_measures_moves(self):
        a, b = observed_run(), observed_run()
        b["provenance"]["server_observed"]["log"]["kv_pool_fit"] = {"pinned": 12800, "measured": 13093}
        self.assertEqual(compare.server_parity(a, b), [])

    def test_sglang_process_env_differences_withhold_same_engine_ratios(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = (compare.ServeRun.read(serving_run(td, name, "sglang")) for name in ("a", "b"))
            for run, env in (
                (a, {"SGLANG_ENABLE_TORCH_COMPILE": "0", "SGL_KERNEL_ENABLE_FP8": "1"}),
                (b, {"SGLANG_ENABLE_TORCH_COMPILE": "1"}),
            ):
                run.provenance["server_observed"]["process"]["env"] = env
                run.provenance["server_observed"]["log"] = startup_log(SGLANG_LOG, "sglang")
            table = compare.ServingComparison.of([a, b])
        self.assertEqual(
            table.withheld["b"],
            [
                "server env SGLANG_ENABLE_TORCH_COMPILE: '0' vs '1'",
                "server env SGL_KERNEL_ENABLE_FP8: not observed in one run",
            ],
        )
        self.assertTrue(all(r["vs_first"] == [None] for r in table.rows))

    def test_a_setting_neither_startup_log_states_is_no_difference(self):
        # vLLM 0.34 prints no expert-parallel switch and SGLang no maximum concurrency.
        a, b = observed_run(), observed_run()
        self.assertIsNone(a["provenance"]["server_observed"]["log"]["expert_parallel"])
        sglang = [observed_run(), observed_run()]
        for run in sglang:
            run["config"]["engine"]["name"] = "sglang"
            run["provenance"]["server_observed"]["log"] = startup_log(SGLANG_LOG, "sglang")
        self.assertEqual((compare.server_parity(a, b), compare.server_parity(*sglang)), ([], []))
        b["provenance"]["server_observed"]["log"]["expert_parallel"] = False
        self.assertEqual(compare.server_parity(a, b), ["expert_parallel: not observed in one run"])
        # Both engines print their KV pool at every start, so two read logs without it were misread.
        for run in (a, *sglang):
            run["provenance"]["server_observed"]["log"]["kv_cache_tokens"] = None
        b["provenance"]["server_observed"]["log"].update(kv_cache_tokens=None, expert_parallel=None)
        self.assertEqual(compare.server_parity(a, b), ["kv_cache_tokens: not observed in both runs"])
        self.assertEqual(compare.server_parity(*sglang), ["kv_cache_tokens: not observed in both runs"])
        # Logs not read at all leave every setting unknown, which still counts.
        for run in (a, b):
            run["provenance"]["server_observed"]["log"] = {"why": "no server log: qbench did not start the server"}
        self.assertIn("expert_parallel: not observed in both runs", compare.server_parity(a, b))

    def test_every_difference_is_named(self):
        a = observed_run()
        b = observed_run(version="0.34.1", env={"VLLM_X": "2"}, kv=1000, spec="SpeculativeConfig(method='dspark')")
        b["provenance"]["server_observed"]["log"]["tensor_parallel_size"] = None
        self.assertEqual(
            compare.server_parity(a, b),
            [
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

    def test_the_servers_flag_exits_1_on_a_difference(self):
        with tempfile.TemporaryDirectory() as td:
            dirs = []
            for name, doc in (("a", observed_run()), ("b", observed_run(port=9)), ("c", observed_run(weights="x"))):
                (Path(td) / name).mkdir()
                (Path(td) / name / "run.json").write_text(json.dumps(doc))
                dirs.append(str(Path(td) / name))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as same:
                compare.main([dirs[0], dirs[1], "--servers"])
            self.assertEqual((same.exception.code, out.getvalue()), (0, "SERVER PARITY same server\n"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as differ:
                compare.main([dirs[0], dirs[2], "--servers"])
            self.assertEqual(
                (differ.exception.code, out.getvalue()), (1, "SERVER DIFF weights_revision: 'dba1be0' vs 'x'\n")
            )


def serve_run_dir(
    root, name, schema=RUN_SCHEMA_VERSION, method="nearest", tpot_rule=TPOT_RULE, steady=True, ttft_rule=None
):
    summary = {
        "percentile_method": "linear",
        "serve": {"percentile_method": method, "tpot_rule": tpot_rule, "ttft_rule": ttft_rule},
        **({"steady": {"percentile_method": "nearest"}} if steady else {}),
    }
    doc = {**observed_run(), "schema_version": schema, "config": {"engine": {}}, "summary": summary}
    doc["provenance"]["finished"] = "2026-09-21T14:13:20+00:00"
    (Path(root) / name).mkdir()
    (Path(root) / name / "run.json").write_text(json.dumps(doc))
    return compare.read_run(Path(root) / name)


class GridSettings(unittest.TestCase):
    def test_grid_runs_at_other_engine_settings_or_kv_pools_are_not_ranked(self):
        with tempfile.TemporaryDirectory() as td:
            stock = grid_run_dir(Path(td) / "stock")
            pinned = Path(td) / "pinned"
            shutil.copytree(stock, pinned)
            doc = json.loads((pinned / "run.json").read_text())
            doc["config"]["engine"].update(settings="matched", kv_cache_tokens=819200)
            (pinned / "run.json").write_text(json.dumps(doc))
            del doc["config"]["engine"]["settings"], doc["config"]["engine"]["kv_cache_tokens"]
            (stock / "run.json").write_text(json.dumps(doc))  # from before engine.settings: what a stock grid ran
            same = compare.pair(compare.read_run(stock), compare.read_run(stock), now=NOW)
            report = compare.pair(compare.read_run(pinned), compare.read_run(stock), now=NOW)
        self.assertEqual((same.settings_diff, same.comparable), ([], True))
        self.assertEqual(
            report.settings_diff, ["engine.settings 'matched' vs 'stock'", "engine.kv_cache_tokens 819200 vs None"]
        )
        self.assertFalse(report.comparable)
        self.assertTrue(report.rows and all("settings" in r["withheld"] and r["ratio"] is None for r in report.rows))
        self.assertIn("SETTINGS DIFF engine.settings 'matched' vs 'stock'; ratios withheld", compare.render(report))


class GridPromptFiles(unittest.TestCase):
    def test_grids_timed_on_prompts_from_an_unpinned_file_are_not_ranked(self):
        # Two corpus grids on different files once paired with ratios: neither records a workload hash.
        with tempfile.TemporaryDirectory() as td:
            synthetic = grid_run_dir(Path(td) / "synthetic")
            runs = {}
            for name, sha in (("a", "1" * 64), ("b", "2" * 64), ("old", None)):
                runs[name] = Path(td) / name
                shutil.copytree(synthetic, runs[name])
                doc = json.loads((runs[name] / "run.json").read_text())
                doc["config"]["workload"].update(prompt_mode="corpus", source=f"/corpus/{name}.txt")
                doc["provenance"]["trace_sha256"] = sha
                (runs[name] / "run.json").write_text(json.dumps(doc))
            same = compare.pair(compare.read_run(synthetic), compare.read_run(synthetic), now=NOW)
            files = compare.pair(compare.read_run(runs["a"]), compare.read_run(runs["b"]), now=NOW)
            older = compare.pair(compare.read_run(runs["old"]), compare.read_run(runs["a"]), now=NOW)
        self.assertTrue(same.comparable and all(r["ratio"] is not None for r in same.rows))
        self.assertFalse(files.comparable or older.comparable)
        self.assertTrue(files.rows and all(r["ratio"] is None for r in files.rows))
        self.assertIn(
            "NOT COMPARABLE engine: its prompts come from /corpus/a.txt (sha256 111111111111), a file no sidecar pins",
            compare.render(files),
        )
        self.assertIn("/corpus/old.txt (no sha256 recorded)", compare.render(older))


class LatencyRuleGate(unittest.TestCase):
    def test_serve_runs_with_one_rule_set_pair_and_a_missing_section_is_no_difference(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serve_run_dir(td, "a"), serve_run_dir(td, "b", steady=False)
        self.assertEqual(a.header["latency_rules"]["serve.tpot_rule"], "(e2el - ttft) / (n - 1)")
        self.assertEqual(compare.pair(a, b, now=NOW).rule_diff, [])

    def test_a_percentile_method_difference_is_named_and_withholds_unless_forced(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = serve_run_dir(td, "a"), serve_run_dir(td, "b", method="linear")
        report = compare.pair(a, b, now=NOW)
        self.assertFalse(report.comparable)
        self.assertIn(
            "RULE DIFF serve.percentile_method: 'nearest' vs 'linear'; ratios withheld", compare.render(report)
        )
        forced = compare.pair(a, b, allow_method_mismatch=True, now=NOW)
        self.assertIn("RULE DIFF serve.percentile_method: 'nearest' vs 'linear'; forced by", compare.render(forced))

    def test_a_tpot_rule_or_schema_difference_is_named_with_both_values(self):
        with tempfile.TemporaryDirectory() as td:
            a = serve_run_dir(td, "a")
            other_rule = serve_run_dir(td, "b", tpot_rule="mean chunk gap")
            older = serve_run_dir(td, "c", schema=1, tpot_rule=None)
        self.assertEqual(
            compare.pair(a, other_rule, now=NOW).rule_diff,
            ["serve.tpot_rule: '(e2el - ttft) / (n - 1)' vs 'mean chunk gap'"],
        )
        report = compare.pair(a, older, now=NOW)
        self.assertEqual(
            report.rule_diff, ["schema_version: 2 vs 1", "serve.tpot_rule: '(e2el - ttft) / (n - 1)' vs unstated"]
        )
        self.assertFalse(report.comparable)

    def test_runs_whose_first_token_was_found_by_different_rules_are_not_ranked(self):
        with tempfile.TemporaryDirectory() as td:
            chat = serve_run_dir(td, "a", ttft_rule="first_output_chunk")
            older_chat = serve_run_dir(td, "b", ttft_rule="first_choices_chunk")
        report = compare.pair(chat, older_chat, now=NOW)
        self.assertEqual(report.rule_diff, ["serve.ttft_rule: 'first_output_chunk' vs 'first_choices_chunk'"])
        self.assertFalse(report.comparable)

    def test_a_run_that_states_no_first_token_rule_is_not_ranked_beside_one_that_does(self):
        # A run.json from before ttft_rule was recorded may have read chat TTFT at the role chunk.
        with tempfile.TemporaryDirectory() as td:
            chat = serve_run_dir(td, "a", ttft_rule="first_output_chunk")
            unstated = serve_run_dir(td, "b")
            also_unstated = serve_run_dir(td, "c")
        report = compare.pair(chat, unstated, now=NOW)
        self.assertEqual(report.rule_diff, ["serve.ttft_rule: 'first_output_chunk' vs unstated"])
        self.assertFalse(report.comparable)
        self.assertEqual(compare.pair(unstated, also_unstated, now=NOW).rule_diff, [])

    def test_grid_runs_and_baselines_carry_no_latency_rules(self):
        ours = compare.read_bench_log(FIXTURES / "bench_loop.log")
        theirs = compare.read_baseline(BASELINE)
        self.assertIsNone(theirs.header["latency_rules"])
        self.assertEqual(compare.pair(ours, theirs, now=NOW).rule_diff, [])


BASELINE = FIXTURES / "baseline_llama.json"


def run(argv, env=None):
    out = io.StringIO()
    with mock.patch.dict(os.environ, env or {}, clear=True), contextlib.redirect_stdout(out):
        compare.main([str(a) for a in argv])
    return out.getvalue()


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

    def test_method_mismatch_forced_by_flag_or_env(self):
        with tempfile.TemporaryDirectory() as td:
            argv = [FIXTURES / "bench_criterion.log", BASELINE, "--json", Path(td) / "r.json"]
            self.assertIn("ratios are withheld", run(argv))
            for forced in (run(argv + ["--allow-method-mismatch"]), run(argv, {"QBENCH_ALLOW_METHOD_MISMATCH": "1"})):
                self.assertNotIn("ratios are withheld", forced)
                self.assertIn("1.04x", forced)

    def test_engine_facts_from_env(self):
        with tempfile.TemporaryDirectory() as td:
            text = run(
                [FIXTURES / "bench_loop.log", BASELINE, "--json", Path(td) / "r.json"],
                {"NCCL_ALGO": "Ring", "QBENCH_QUANT": "nvfp4"},
            )
        self.assertIn("NCCL MISMATCH engine=Ring/None vllm=auto/auto", text)
        self.assertIn("QUANT MISMATCH engine=nvfp4 vllm=float16; ratios withheld", text)

    def test_fidelity_or_band_fail_exits_1_after_the_json(self):
        # BAND decides with --floor, FIDELITY without.
        for target, verdict, floor in (
            ("compare_runs", [{"kind": "logit_summary", "verdict": "FAIL"}], False),
            ("band", {"kind": "band", "verdict": "FAIL"}, True),
        ):
            with (
                self.subTest(target),
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(compare, "read_side"),
                mock.patch.object(compare, "read_rows"),
                mock.patch.object(compare, "render", return_value=""),
                mock.patch.object(compare, "pair", return_value=mock.Mock(rows=[], agreement=[])),
                mock.patch.object(compare, "report_json", return_value={}),
                mock.patch.object(compare, target, return_value=verdict),
            ):
                with self.assertRaises(SystemExit) as e:
                    run([td, td, *(["--floor", td] if floor else []), "--json", Path(td) / "r.json"])
                self.assertEqual(e.exception.code, 1)
                self.assertTrue((Path(td) / "r.json").is_file())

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

    def test_engine_facts_fill_the_header(self):
        side = compare.read_bench_log(FIXTURES / "bench_loop.log", {"quant": "nvfp4", "nccl_algo": "Ring"})
        self.assertEqual((side.header["quant"], side.header["nccl_algo"]), ("nvfp4", "Ring"))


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

    def test_age(self):
        side = compare.read_baseline(FIXTURES / "baseline_llama.json")
        self.assertTrue(math.isclose(compare.age_days(side, 1790000000 + 86400), 1.0))


class RunDir(unittest.TestCase):
    def test_bench_run_reads_as_its_log(self):
        for log in ("bench_loop.log", "bench_criterion.log"):
            with self.subTest(log=log), tempfile.TemporaryDirectory() as td:
                run = compare.read_run(bench_run_dir(Path(td) / "qs", FIXTURES / log))
                side = compare.read_bench_log(FIXTURES / log)
                self.assertEqual(run.rows, side.rows)
                self.assertEqual(run.notes, side.notes)
                self.assertEqual(run.header["method"], side.header["method"])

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


def serving_run(root, name, engine="vllm", plan="p1", ttft=100.0, tok_s=1000.0, spec="None", concurrency=8, valid=True):
    """A serve run dir with a steady window, as serve writes one."""
    steady = {
        "valid": True,
        "percentile_method": "nearest",
        "ttft_ms": {"50": ttft, "90": 2 * ttft, "99": 3 * ttft},
        "tpot_ms": {"50": 20.0, "90": 30.0, "99": 40.0},
        "chunk_gap_ms": {"50": 20.0, "99": 50.0},
        "interactivity_p90_tok_s": 33.3,
        "output_token_throughput": tok_s,
        "request_throughput": 2.0,
        "sessions_per_hour": 100.0,
        "workload_mix": MIX,
    }
    doc = observed_run(spec=spec)
    doc["provenance"].update(
        engine=engine, engine_version="1.0", gpu="RTX PRO 6000", finished="2026-11-19T00:00:00+00:00"
    )
    doc.update(
        schema_version=RUN_SCHEMA_VERSION,
        config={
            "engine": {"name": engine, "tp": 8, "port": 8000, "extra": {engine: {"x": 1}}},
            "mode": {"mode": "serve", "concurrency": concurrency},
        },
        summary={
            "percentile_method": "linear",
            "serve": {"percentile_method": "nearest", "tpot_rule": TPOT_RULE},
            "steady": steady if valid else {"valid": False, "reason": "8 sessions for 4 agents"},
            "workload": {"plan_hash": plan},
        },
        run_status={"status": "ok", "reason": None},
    )
    (Path(root) / name).mkdir(parents=True)
    (Path(root) / name / "run.json").write_text(json.dumps(doc))
    rows = [{"success": True, "session_id": f"{i}#0", "turn_index": 0, "input_tokens": 100 + i} for i in range(3)]
    (Path(root) / name / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return Path(root) / name


def serving(root, *dirs):
    return compare.ServingComparison.of([compare.ServeRun.read(d) for d in dirs])


class ServingTable(unittest.TestCase):
    def test_ttft_activity_is_only_a_label_on_historical_and_current_serve_metrics(self):
        for other in (None, 90):
            with self.subTest(other), tempfile.TemporaryDirectory() as td:
                left, right = serving_run(td, "v"), serving_run(td, "s", "sglang")
                orders = [(left, right), (right, left)]
                expected = [serving(td, *paths) for paths in orders]
                old_rules = [compare.read_run(path).header["latency_rules"] for path in (left, right)]
                for path, cutoff in ((left, 12), (right, other)):
                    if cutoff is not None:
                        document = path / "run.json"
                        data = json.loads(document.read_text())
                        data["config"]["mode"]["ttft_idle_s"] = cutoff
                        data["summary"]["ttft_activity"] = metrics.ttft_activity([], cutoff)
                        document.write_text(json.dumps(data))
                self.assertEqual([compare.read_run(path).header["latency_rules"] for path in (left, right)], old_rules)
                for paths, baseline in zip(orders, expected):
                    self.assertTrue(any(row["vs_first"][0] for row in baseline.rows))
                    actual = serving(td, *paths)
                    self.assertEqual((actual.withheld, actual.rows), (baseline.withheld, baseline.rows))

    def test_setup_diff_names_shared_paths_and_skips_what_an_engine_owns(self):
        a = {"engine": {"name": "vllm", "tp": 8, "image": "v", "extra": {"vllm": {"x": 1}}}, "run_name": "a"}
        b = {"engine": {"name": "sglang", "tp": 4, "image": "s", "extra": {"sglang": {"y": 2}}}, "run_name": "b"}
        self.assertEqual(compare.setup_diff(a, b), ["engine.tp: 8 vs 4"])

    def test_a_run_from_before_a_setting_existed_reads_it_as_the_default(self):
        # A run.json written before P1 lacks mode.pin_sampling, which it ran at its default, and mode.stall_abort_s,
        # which only decides when a run gives up.
        with tempfile.TemporaryDirectory() as td:
            old, new = serving_run(td, "v"), serving_run(td, "s", "sglang")
            doc = json.loads((new / "run.json").read_text())
            doc["config"]["mode"].update(stall_abort_s=60.0, pin_sampling=False)
            (new / "run.json").write_text(json.dumps(doc))
            alike = serving(td, old, new).withheld
            doc["config"]["mode"]["pin_sampling"] = True
            (new / "run.json").write_text(json.dumps(doc))
            pinned = serving(td, old, new).withheld
        self.assertEqual(alike, {"vllm": [], "sglang": []})
        self.assertEqual(pinned["sglang"], ["setup mode.pin_sampling: False vs True"])

    def test_a_forced_serving_ratio_keeps_each_rule_difference_with_its_run(self):
        with tempfile.TemporaryDirectory() as td:
            base, changed, other = (compare.ServeRun.read(serving_run(td, n)) for n in ("base", "changed", "other"))
            changed.summary["serve"].update(percentile_method="linear", ttft_rule="first_output_chunk")
            other.summary["workload"]["plan_hash"] = "p2"
            runs = [base, changed, other]
            strict = compare.ServingComparison.of(runs)
            forced = compare.ServingComparison.of(runs, allow_method_mismatch=True)
        diffs = [
            "serve.percentile_method: 'nearest' vs 'linear'",
            "serve.ttft_rule: unstated vs 'first_output_chunk'",
        ]
        self.assertEqual(strict.withheld["changed"], [f"rule {d}" for d in diffs])
        self.assertTrue(all(r["vs_first"] == [None, None] for r in strict.rows))
        self.assertTrue(all(r["vs_first"] == [1.0, None] for r in forced.rows))
        self.assertEqual(forced.withheld["other"], strict.withheld["other"])
        self.assertEqual(
            [line for line in forced.render().splitlines() if line.startswith("RULE DIFF")],
            [f"RULE DIFF {d}; forced by allow_method_mismatch (base vs changed)" for d in diffs],
        )
        self.assertEqual(forced.to_json()["forced_rules"], {"changed": diffs})
        self.assertNotIn("forced_rules", strict.to_json())

    def test_each_ratio_is_how_many_times_better_than_the_first_run(self):
        with tempfile.TemporaryDirectory() as td:
            table = serving(td, serving_run(td, "v"), serving_run(td, "s", "sglang", ttft=80.0, tok_s=1200.0))
        rows = {r["metric"]: r for r in table.rows}
        self.assertEqual(table.window, "steady")
        self.assertEqual(table.withheld, {"vllm": [], "sglang": []})
        self.assertAlmostEqual(rows["TTFT p50 ms"]["vs_first"][0], 1.25)
        self.assertAlmostEqual(rows["output tok/s"]["vs_first"][0], 1.2)
        self.assertIn("ratios: times better than vllm", table.render())

    def test_chunk_gap_ranks_runs_of_one_engine_only(self):
        with tempfile.TemporaryDirectory() as td:
            across = serving(td, serving_run(td, "v"), serving_run(td, "s", "sglang"))
            within = serving(td, serving_run(td, "v2"), serving_run(td, "v3", ttft=80.0))
        gap = {r["metric"]: r for r in across.rows}["chunk gap p50 ms"]
        self.assertEqual((gap["values"], gap["vs_first"]), ([20.0, 20.0], [None]))
        self.assertIn(f"NOTE {compare.CHUNK_GAP_ACROSS_ENGINES}", across.render())
        self.assertEqual({r["metric"]: r for r in within.rows}["chunk gap p50 ms"]["vs_first"], [1.0])
        self.assertNotIn("NOTE", within.render())

    def test_uncached_prefill_gates_the_mix_of_one_engine_only(self):
        def uncached(d, p50):
            doc = json.loads((d / "run.json").read_text())
            served = {"p10": 1, "p50": p50, "p90": 9000, "mean": float(p50)}
            doc["summary"]["steady"]["workload_mix"] = {**MIX, "uncached_prefill_tokens": served}
            (d / "run.json").write_text(json.dumps(doc))
            return d

        with tempfile.TemporaryDirectory() as td:
            across = serving(td, uncached(serving_run(td, "v"), 762), uncached(serving_run(td, "s", "sglang"), 699))
            within = serving(td, uncached(serving_run(td, "v2"), 762), uncached(serving_run(td, "v3"), 699))
        self.assertEqual(across.withheld["sglang"], [])
        self.assertIn("mix uncached_prefill_tokens p50: 762 vs 699", list(within.withheld.values())[1])

    def test_the_table_says_matched_or_names_each_pinned_setting_that_differs(self):
        pinned = {
            "settings": "matched",
            "kv_cache_tokens": 819200,
            "max_running": 64,
            "prefill_chunk_tokens": 8192,
            "prefix_caching": True,
        }
        took = {"kv_cache_tokens": [819200], "max_running": 64, "prefill_chunk_tokens": 8192, "prefix_caching": True}
        own = {**took, "kv_cache_tokens": [838144], "max_running": None}

        def ran(d, asked, log):
            doc = json.loads((d / "run.json").read_text())
            doc["config"]["engine"].update(asked)
            doc["provenance"]["server_observed"]["log"].update(log)
            (d / "run.json").write_text(json.dumps(doc))
            return d

        with tempfile.TemporaryDirectory() as td:
            matched = serving(
                td, ran(serving_run(td, "v"), pinned, took), ran(serving_run(td, "s", "sglang"), pinned, took)
            )
            stock = ran(serving_run(td, "v2"), {"settings": "stock"}, own)
            mixed = serving(td, stock, ran(serving_run(td, "s2", "sglang"), pinned, took))
            # A run.json from before engine.settings says what it ran at: the 27 Nov H200 run set 0.85.
            before = {"gpu_util": 0.85, "prefix_caching": False}
            older = serving(
                td, ran(serving_run(td, "v3"), before, own), ran(serving_run(td, "s3", "sglang"), pinned, took)
            )
        self.assertEqual(
            matched.settings,
            "matched kv_cache_tokens 819200, max_running 64, prefill_chunk_tokens 8192, prefix_caching True",
        )
        self.assertIn(f"SETTINGS {matched.settings}\n", matched.render())
        self.assertEqual(matched.to_json()["settings"], matched.settings)
        self.assertEqual(
            mixed.settings,
            "not matched: vllm stock, sglang matched; kv_cache_tokens [838144] vs [819200]; max_running None vs 64",
        )
        self.assertTrue(
            older.settings.startswith(
                "not matched: vllm unstated (before 29 Nov: gpu_util 0.85, prefix_caching False), sglang matched;"
            )
        )

    def test_another_plan_setup_or_spec_decoding_withholds_that_runs_ratios(self):
        cases = {
            "plan p1 vs p2: not the same requests": {"plan": "p2"},
            "setup mode.concurrency: 8 vs 16": {"concurrency": 16},
            "server ran speculative_config 'off' vs 'on'": {"spec": "MTP"},
        }
        for reason, kw in cases.items():
            with self.subTest(reason), tempfile.TemporaryDirectory() as td:
                table = serving(td, serving_run(td, "v"), serving_run(td, "s", "sglang", **kw))
                self.assertIn(reason, table.withheld["sglang"])
                self.assertTrue(all(r["vs_first"] == [None] for r in table.rows))
                self.assertIn(f"WITHHELD sglang: {reason}", table.render())

    def test_a_run_without_a_steady_window_has_no_numbers(self):
        with tempfile.TemporaryDirectory() as td:
            table = serving(td, serving_run(td, "v"), serving_run(td, "s", "sglang", valid=False))
        self.assertEqual(table.invalid, {"sglang": "8 sessions for 4 agents"})
        self.assertTrue(all(r["values"][1] is None and r["vs_first"] == [None] for r in table.rows))

    def test_compare_prints_the_serving_table_for_two_serve_run_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            ours, theirs = serving_run(td, "s", "sglang", ttft=50.0), serving_run(td, "v")
            text = run([ours, theirs, "--json", Path(td) / "r.json"])
            report = json.loads((Path(td) / "r.json").read_text())
        self.assertIn("SERVING window steady", text)
        self.assertEqual([r["label"] for r in report["serving"]["runs"]], ["vllm", "sglang"])


def logged_run(root, name, engine, log_text):
    """A serve run whose startup log observe.log_settings read, as a launched server's is."""
    log = Path(root) / f"{name}.log"
    log.write_text(log_text)
    d = serving_run(root, name, engine)
    doc = json.loads((d / "run.json").read_text())
    doc["provenance"]["server_observed"]["log"] = observe.log_settings(log, engine)
    (d / "run.json").write_text(json.dumps(doc))
    return d


class EffectiveSetup(unittest.TestCase):
    VLLM = (
        "non-default args: {'model_tag': 'm', 'model': 'm'}\n"
        "Initializing a V1 LLM engine (v0.31.0) with config: model='m', speculative_config=None, "
        "tensor_parallel_size=8, pipeline_parallel_size=1, data_parallel_size=1, enable_prefix_caching=True, "
        "chunked_prefill_enabled=True\nChunked prefill is enabled with max_num_batched_tokens=8192.\n"
        "GPU KV cache size: 1,234,567 tokens\n"
    )
    SGLANG = (
        "server_args={'model_path': 'm', 'tp_size': 8, 'pp_size': 1, 'dp_size': 1, 'ep_size': 1, "
        "'chunked_prefill_size': 8192, 'disable_radix_cache': False, 'speculative_algorithm': None}\n"
        "max_total_num_tokens=1200000, chunked_prefill_size=8192\n"
    )

    def test_vllm_and_sglang_logs_of_one_setup_read_alike(self):
        with tempfile.TemporaryDirectory() as td:
            table = serving(td, logged_run(td, "v", "vllm", self.VLLM), logged_run(td, "s", "sglang", self.SGLANG))
        self.assertEqual(table.withheld, {"vllm": [], "sglang": []})

    def test_data_parallel_or_spec_decoding_on_one_engine_withholds(self):
        cases = {
            "server ran data_parallel_size 1 vs 2": self.SGLANG.replace("'dp_size': 1", "'dp_size': 2"),
            "server ran speculative_config 'off' vs 'on'": self.SGLANG.replace(
                "'speculative_algorithm': None", "'speculative_algorithm': 'EAGLE'"
            ),
        }
        for reason, sglang_log in cases.items():
            with self.subTest(reason), tempfile.TemporaryDirectory() as td:
                table = serving(td, logged_run(td, "v", "vllm", self.VLLM), logged_run(td, "s", "sglang", sglang_log))
                self.assertEqual(table.withheld["sglang"], [reason])

    def test_scheduler_limits_and_kv_pools_must_match_across_engines(self):
        vllm = "non-default args: {'max_num_seqs': 64, 'max_num_batched_tokens': 8192}\n" + self.VLLM
        vllm += "compilation_config={'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 32, 64], 'max_cudagraph_capture_size': 64}\n"
        sglang = self.SGLANG.replace("chunked_prefill_size=8192", "chunked_prefill_size=8192, max_running_requests=64")
        sglang += "Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 16, 32, 64]\n"
        cases = {
            (): [],
            (("max_running_requests=64", "max_running_requests=48"),): ["server ran max_running 64 vs 48"],
            (("bs=[1, 2, 4, 8, 16, 32, 64]", "bs=[1, 2, 4, 8, 16, 32]"),): ["server ran graph_max_batch 64 vs 32"],
            (("max_total_num_tokens=1200000", "max_total_num_tokens=1100000"),): [
                "server KV pool 1234567 vs 1100000 tokens, over 5% apart: pin both with engine.kv_cache_tokens"
            ],
        }
        for edits, reasons in cases.items():
            log = sglang
            for old, new in edits:
                log = log.replace(old, new)
            with self.subTest(edits), tempfile.TemporaryDirectory() as td:
                table = serving(td, logged_run(td, "v", "vllm", vllm), logged_run(td, "s", "sglang", log))
                self.assertEqual(table.withheld["sglang"], reasons)

    def test_a_runtime_env_variable_set_on_one_engine_withholds_but_an_install_path_does_not(self):
        with tempfile.TemporaryDirectory() as td:
            ours = logged_run(td, "s", "sglang", self.SGLANG)
            doc = json.loads((ours / "run.json").read_text())
            doc["config"]["engine"]["env"] = {"CUDA_HOME": "/x/cu13", "NCCL_ALGO": "ring", "TMPDIR": "/t"}
            (ours / "run.json").write_text(json.dumps(doc))
            table = serving(td, logged_run(td, "v", "vllm", self.VLLM), ours)
        self.assertEqual(table.withheld["sglang"], ["engine.env NCCL_ALGO None vs 'ring'"])
        self.assertIn("env {'CUDA_HOME': '/x/cu13'", table.render())

    def test_engines_must_serve_every_joined_request_at_the_same_prompt_length(self):
        def rows(run_dir, *entries):
            # An entry is (session, prompt tokens, success[, planned digest]); one plan salts a session alike in each
            # run, unless the entry names another digest.
            text = "".join(
                json.dumps(
                    {"success": e[2], "session_id": e[0], "turn_index": 0, "input_tokens": e[1]}
                    | {"planned_digest": e[3] if len(e) > 3 else f"plan-{e[0]}"}
                )
                + "\n"
                for e in entries
            )
            (run_dir / "requests.jsonl").write_text(text)

        cases = {
            "same": ([("a", 10, True), ("b", 20, True)], [("b", 20, True), ("a", 10, True), ("c", 5, True)], []),
            "templated": (
                [("a", 10, True), ("b", 20, True)],
                [("a", 10, True), ("b", 23, True)],
                [
                    "prompt tokens differ on 1 of 2 requests both served (first b turn 0: [20] vs [23]): "
                    "the engines templated or tokenized the prompts differently"
                ],
            ),
            "salted differently": (
                [("a", 10, True, "a-run1")],
                [("a", 12, True, "a-run2")],
                [
                    "planned requests differ on 1 of 1 both served (first a turn 0): the runs salted their plays "
                    "differently; set workload.salt_run"
                ],
            ),
            "failed rows do not join": (
                [("a", 10, True)],
                [("a", 12, False)],
                ["prompt tokens: no completed request of one run joins the other's by session and turn"],
            ),
        }
        for case, (ref, ours, reasons) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as td:
                v, sg = logged_run(td, "v", "vllm", self.VLLM), logged_run(td, "s", "sglang", self.SGLANG)
                rows(v, *ref)
                rows(sg, *ours)
                self.assertEqual(serving(td, v, sg).withheld["sglang"], reasons)

    def test_speculative_decoding_on_in_both_engines_withholds(self):
        vllm = self.VLLM.replace("speculative_config=None", "speculative_config=SpeculativeConfig(method='eagle')")
        sglang = self.SGLANG.replace("'speculative_algorithm': None", "'speculative_algorithm': 'EAGLE'")
        with tempfile.TemporaryDirectory() as td:
            table = serving(td, logged_run(td, "v", "vllm", vllm), logged_run(td, "s", "sglang", sglang))
        self.assertEqual(table.withheld["sglang"], [compare.SPEC_ACROSS_ENGINES])

    def test_a_cpu_kv_tier_on_either_engine_withholds(self):
        offloaded = self.VLLM.replace("'model': 'm'}", "'model': 'm', 'kv_offloading_size': 64.0}")
        hicache = self.SGLANG.replace("'dp_size': 1,", "'dp_size': 1, 'enable_hierarchical_cache': True,")
        cases = {
            "vLLM offloads": (offloaded, self.SGLANG, ["server ran cpu_kv_tier True vs False"]),
            "SGLang hicache": (self.VLLM, hicache, ["server ran cpu_kv_tier False vs True"]),
            "both": (offloaded, hicache, [compare.CPU_KV_ACROSS_ENGINES]),
        }
        for case, (vllm, sglang, reasons) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as td:
                table = serving(td, logged_run(td, "v", "vllm", vllm), logged_run(td, "s", "sglang", sglang))
                self.assertEqual(table.withheld["sglang"], reasons)

    def test_a_server_whose_log_was_not_read_withholds_an_engine_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            ours = serving_run(td, "s", "sglang")
            doc = json.loads((ours / "run.json").read_text())
            doc["provenance"]["server_observed"]["log"] = {"why": "no server log: qbench did not start the server"}
            (ours / "run.json").write_text(json.dumps(doc))
            table = serving(td, serving_run(td, "v"), ours)
        self.assertEqual(len(table.withheld["sglang"]), 1)
        self.assertIn("server setup not observed in s", table.withheld["sglang"][0])


# A matched run needs a server qbench launches, and none is started here; cpu keeps the GPU checks out of it.
XVAL_SETS = ["hardware.backend=cpu"]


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

    def test_an_engine_prefix_scopes_only_engine_owned_paths(self):
        sets = xval.EngineSets.parse(
            ["mode.warmup=1", "sglang:engine.image=s:1", "vllm:engine.port=9"], ["vllm", "sglang"]
        )
        self.assertEqual(sets.shared, ("mode.warmup=1",))
        self.assertEqual(sets.scoped, {"vllm": ["engine.port=9"], "sglang": ["engine.image=s:1"]})
        for item in ("sglang:mode.concurrency=4", "engine.name=vllm", "trtllm:engine.port=1"):
            with self.subTest(item), self.assertRaises(ConfigError):
                xval.EngineSets.parse([item], ["vllm", "sglang"])

    def test_a_serve_point_without_pinned_sampling_is_refused(self):
        sets = xval.EngineSets.parse([*XVAL_SETS, "mode.pin_sampling=false"], ["vllm", "sglang"])
        with self.assertRaisesRegex(ConfigError, "needs mode.pin_sampling=true"):
            xval.plan_points(self.yaml, ["vllm", "sglang"], sets, True)

    def test_a_serve_point_without_matched_engine_settings_is_refused(self):
        sets = xval.EngineSets.parse([*XVAL_SETS, "engine.settings=stock"], ["vllm", "sglang"])
        with self.assertRaisesRegex(ConfigError, "needs engine.settings=matched"):
            xval.plan_points(self.yaml, ["vllm", "sglang"], sets, True)

    def test_a_serve_point_that_leaves_each_engine_its_own_largest_graph_batch_is_refused(self):
        unset = "mode.concurrency+engine.graph_max_batch=[[8, null]]"
        sets = xval.EngineSets.parse([*XVAL_SETS, unset], ["vllm", "sglang"])
        with self.assertRaisesRegex(ConfigError, "needs engine.graph_max_batch"):
            xval.plan_points(self.yaml, ["vllm", "sglang"], sets, True)
        eager = xval.EngineSets.parse([*XVAL_SETS, unset, "engine.cudagraph=false"], ["vllm", "sglang"])
        self.assertEqual(len(xval.plan_points(self.yaml, ["vllm", "sglang"], eager, True)), 1)

    def test_a_largest_graph_batch_one_engine_would_resolve_otherwise_stops_xval_before_any_run(self):
        argv = [str(self.yaml), "--engines", "vllm,sglang", "--allow-unverified"]
        argv += [a for s in XVAL_SETS for a in ("--set", s)] + [
            "--set",
            "mode.concurrency+engine.graph_max_batch=[[8, 100]]",
        ]
        with mock.patch.object(xval.runner, "run_configs") as runs, self.assertRaises(SystemExit) as stop:
            xval.main(argv)
        runs.assert_not_called()
        self.assertIn("graph_max_batch=100", str(stop.exception.code))

    def test_a_recycled_session_point_without_a_fixed_salt_run_is_refused(self):
        sets = xval.EngineSets.parse([*XVAL_SETS, "workload.salt_run=null"], ["vllm", "sglang"])
        with self.assertRaisesRegex(ConfigError, "needs workload.salt_run set"):
            xval.plan_points(self.yaml, ["vllm", "sglang"], sets, True)

    def test_each_matrix_point_runs_once_per_engine_under_one_point_name(self):
        sets = xval.EngineSets.parse(XVAL_SETS, ["vllm", "sglang"])
        (point,) = xval.plan_points(self.yaml, ["vllm", "sglang"], sets, True)
        self.assertEqual(point.name, "xval-concurrency8-graph_max_batch64")
        self.assertEqual(
            [c.run_name for c in point.configs],
            [f"xval-{e}-concurrency8-graph_max_batch64" for e in ("vllm", "sglang")],
        )

    def test_a_launch_one_engine_refuses_stops_xval_before_any_run(self):
        argv = [
            self.yaml,
            "--engines",
            "vllm,sglang",
            "--allow-unverified",
        ]
        argv += [a for s in XVAL_SETS for a in ("--set", s)] + ["--set", "engine.instrumentation=torch"]
        with mock.patch.object(xval.runner, "run_configs") as runs, self.assertRaises(SystemExit) as stop:
            xval.main([str(a) for a in argv])
        runs.assert_not_called()
        self.assertIn("instrumentation=torch", str(stop.exception.code))

    def test_every_engine_runs_through_the_runner_and_a_failed_run_makes_the_exit_non_zero(self):
        # The runner goes on past a failed run and prints it as it fails (tests/contracts/test_runner.py KeepGoing),
        # so one engine failing still leaves the next one its run.
        sets = xval.EngineSets.parse(XVAL_SETS, ["vllm", "sglang"])
        points = xval.plan_points(self.yaml, ["vllm", "sglang"], sets, True)
        vllm = points[0].configs[0].run_name
        stopped = [xval.runner.Failed(vllm, "failed", "TimeoutError: server never healthy", 1)]
        argv = [str(self.yaml), "--engines", "vllm,sglang", "--allow-unverified"]
        argv += [a for s in XVAL_SETS for a in ("--set", s)]
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(xval.runner, "run_configs", return_value=stopped) as runs,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = xval.main([*argv, "--results-dir", td])
        self.assertEqual([c.run_name for c in runs.call_args.args[0]], [c.run_name for c in points[0].configs])
        self.assertEqual(code, 1)

    def test_a_dry_run_exits_0(self):
        argv = [str(self.yaml), "--engines", "vllm,sglang", "--allow-unverified", "--dry-run"]
        argv += [a for s in XVAL_SETS for a in ("--set", s)]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(xval.main(argv), 0)
        self.assertIn("== xval-sglang-concurrency8-graph_max_batch64", out.getvalue())

    def test_a_dir_that_already_holds_a_run_stops_xval_before_any_run(self):
        with tempfile.TemporaryDirectory() as td:
            serving_run(td, "xval-sglang-concurrency8-graph_max_batch64", "sglang")
            argv = [
                self.yaml,
                "--engines",
                "vllm,sglang",
                "--allow-unverified",
            ]
            argv += [a for s in XVAL_SETS for a in ("--set", s)] + ["--results-dir", td]
            with mock.patch.object(xval.runner, "run_one") as runs, self.assertRaises(SystemExit) as stop:
                xval.main([str(a) for a in argv])
        runs.assert_not_called()
        self.assertIn("already holds a run", str(stop.exception.code))

    def test_report_only_writes_one_serving_report_per_point(self):
        with tempfile.TemporaryDirectory() as td:
            for engine in ("vllm", "sglang"):
                self.archive_named_run(td, engine)
            argv = [
                self.yaml,
                "--engines",
                "vllm,sglang",
                "--allow-unverified",
            ]
            argv += [a for s in XVAL_SETS for a in ("--set", s)] + ["--report-only", "--results-dir", td]
            with (
                contextlib.redirect_stdout(io.StringIO()) as out,
                mock.patch.object(xval.runner, "run_configs") as runs,
            ):
                code = xval.main([str(a) for a in argv])
            report = json.loads((Path(td) / "compare" / "xval-xval-concurrency8-graph_max_batch64.json").read_text())
        runs.assert_not_called()
        self.assertEqual(code, 0)
        self.assertIn("SERVING window steady", out.getvalue())
        self.assertEqual(report["engines"], ["vllm", "sglang"])
        # The fixture's configs differ from the yaml's, but both runs share theirs, so nothing is withheld.
        self.assertEqual(report["serving"]["withheld"], {"vllm": [], "sglang": []})

    def test_one_resolution_of_a_named_trace_serves_every_engine(self):
        # The alias moves after its first read: a second read would give the engines two versions.
        real, reads = traces.TraceSource.resolve, []

        def moving(source, spec):
            reads.append(spec)
            sidecar = real(source, spec)
            return sidecar if len(reads) == 1 else dict(sidecar, sha256="0" * 64)

        sets = xval.EngineSets.parse(XVAL_SETS, ["vllm", "sglang"])
        with mock.patch.object(traces.TraceSource, "resolve", moving):
            (point,) = xval.plan_points(self.yaml, ["vllm", "sglang"], sets, True)
        self.assertEqual(reads, ["terminalbench89"])
        self.assertEqual(len({cfg.trace["sha256"] for cfg in point.configs}), 1)

    def archive_named_run(self, root, engine):
        run = serving_run(root, f"xval-{engine}-concurrency8-graph_max_batch64", engine)
        path = run / "run.json"
        doc = json.loads(path.read_text())
        doc["config"]["trace"] = self.sidecar
        doc["config"]["workload"] = {"trace": f"terminalbench89@{self.sidecar['sha256']}"}
        doc["provenance"]["trace_sha256"] = self.sidecar["sha256"]
        path.write_text(json.dumps(doc))
        return path

    def test_report_only_reads_the_trace_each_run_recorded_and_no_trace_root(self):
        sidecar = self.sidecar
        argv = [self.yaml, "--engines", "vllm,sglang", "--allow-unverified", "--report-only"]
        with tempfile.TemporaryDirectory() as td:
            for engine in ("vllm", "sglang"):
                path = self.archive_named_run(td, engine)
            argv += [a for s in XVAL_SETS for a in ("--set", s)] + ["--results-dir", td]
            with (
                mock.patch.dict(os.environ, {"QBENCH_TRACE_ROOT": ""}),
                mock.patch.object(traces.TraceSource, "from_root", side_effect=AssertionError("read a trace root")),
                mock.patch.object(xval.Point, "preflight", side_effect=AssertionError("built a launch")),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(xval.main([str(a) for a in argv]), 0)
                # A run whose run.json records another trace is not this yaml's run.
                doc = json.loads(path.read_text())
                doc["config"]["trace"] = dict(sidecar, name="other", file="other.jsonl")
                path.write_text(json.dumps(doc))
                with self.assertRaises(SystemExit) as stop:
                    xval.main([str(a) for a in argv])
        self.assertIn(f"replayed other@{sidecar['sha256']}, not terminalbench89", str(stop.exception.code))

    def test_report_only_refuses_an_unverified_archive_pin(self):
        argv = [str(self.yaml), "--engines", "vllm,sglang", "--allow-unverified", "--report-only"]
        with tempfile.TemporaryDirectory() as td:
            for engine in ("vllm", "sglang"):
                path = self.archive_named_run(td, engine)
                doc = json.loads(path.read_text())
                del doc["config"]["trace"]
                path.write_text(json.dumps(doc))
            for spec in ("some-other-trace", "terminalbench89@1234abcd"):
                args = [*argv, "--set", "hardware.backend=cpu", "--set", f"workload.trace={spec}", "--results-dir", td]
                with self.subTest(spec=spec), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as stop:
                        xval.main(args)
                    self.assertIn(spec, str(stop.exception.code))

    def test_report_only_checks_the_sidecar_against_the_runs_recorded_pins(self):
        with tempfile.TemporaryDirectory() as td:
            path = self.archive_named_run(td, "vllm")
            original = path.read_text()
            resolve = xval.stored_traces(td)
            for section, key, wrong in (
                ("config", "workload", {"trace": "terminalbench89@" + "0" * 64}),
                ("provenance", "trace_sha256", "0" * 64),
            ):
                with self.subTest(section=section):
                    doc = json.loads(original)
                    doc[section][key] = wrong
                    path.write_text(json.dumps(doc))
                    with self.assertRaisesRegex(ConfigError, "disagrees with its recorded sidecar"):
                        resolve("", "terminalbench89", path.parent.name)

    def test_report_only_names_the_run_with_a_non_object_workload_or_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            path = self.archive_named_run(td, "vllm")
            original = path.read_text()
            argv = [
                str(self.yaml),
                "--engines",
                "vllm,sglang",
                "--allow-unverified",
                "--report-only",
                "--set",
                "hardware.backend=cpu",
                "--results-dir",
                td,
            ]
            for field in ("config.workload", "provenance"):
                for value in (["bad"], None):
                    with self.subTest(field=field, value=value):
                        doc = json.loads(original)
                        if field == "provenance":
                            doc[field] = value
                        else:
                            doc["config"]["workload"] = value
                        path.write_text(json.dumps(doc))
                        with self.assertRaises(SystemExit) as stop:
                            xval.main(argv)
                        self.assertIn(f"{path.parent.name}: {field} must be an object", str(stop.exception.code))

    def test_report_only_names_a_missing_engine_without_a_trace_root(self):
        with tempfile.TemporaryDirectory() as td:
            self.archive_named_run(td, "vllm")
            argv = [str(self.yaml), "--engines", "vllm,sglang", "--allow-unverified", "--report-only"]
            with mock.patch.dict(os.environ, {"QBENCH_TRACE_ROOT": ""}), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(xval.main([*argv, "--set", "hardware.backend=cpu", "--results-dir", td]), 1)
            report = json.loads((Path(td) / "compare" / "xval-xval-concurrency8-graph_max_batch64.json").read_text())
            self.assertEqual(report["missing"], ["xval-sglang-concurrency8-graph_max_batch64"])

    def test_no_table_row_in_the_docs_is_cut_off_from_its_header(self):
        # Rows after a paragraph render as text: docs/xval.md's fairness table once lost half its rows that way.
        cut = []
        for path in [REPO / "README.md", REPO / "AGENTS.md", *sorted((REPO / "docs").rglob("*.md"))]:
            lines = path.read_text().splitlines()
            for n, line in enumerate(lines):
                opens = line.startswith("|") and (n == 0 or not lines[n - 1].startswith("|"))
                if opens and not (n + 1 < len(lines) and re.match(r"\|\s*:?-", lines[n + 1])):
                    cut.append(f"{path.relative_to(REPO)}:{n + 1}")
        self.assertEqual(cut, [])


if __name__ == "__main__":
    unittest.main()
