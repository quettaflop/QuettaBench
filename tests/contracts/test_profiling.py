"""Contracts for profiling/engine_side.py, frontend, kv_transfer and energy_cost_accuracy.py."""

import argparse
import ast
import asyncio
import contextlib
import csv
import importlib
import io
import itertools
import json
import random
import sqlite3
import sys
import tempfile
import time
import types
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import pytest

from quettabench import profiler
from quettabench.engines import drivers
from quettabench.metrics import results, summary as metrics
from quettabench.profiling import energy_cost_accuracy, engine_side
from tests.contracts import helpers
from tests.contracts.helpers import Reply

LABELS0 = (("engine", "0"), ("model_name", "m"))


class Parse(unittest.TestCase):
    def setUp(self):
        self.m = engine_side.parse_prometheus(helpers.METRICS)

    def test_labels_are_a_sorted_tuple_key(self):
        self.assertEqual(self.m[("vllm:gpu_prefix_cache_hits_total", LABELS0)], 800.0)
        self.assertEqual(self.m[("vllm:num_requests_running", LABELS0)], 3.0)
        self.assertEqual(self.m["process_open_fds"], 42.0)

    def test_escaped_label_and_timestamp(self):
        self.assertEqual(self.m[("vllm:label_escape", (("path", 'a\\"b'),))], 1.0)

    def test_comments_and_odd_lines_are_skipped(self):
        self.assertEqual(len(self.m), 8)
        self.assertEqual(engine_side.parse_prometheus("# only\n\nfoo bar\n"), {})

    def test_hit_rate_is_token_weighted_over_label_sets(self):
        # (800 + 400) hit tokens / (1000 + 600) queried tokens; _created is not a count.
        self.assertEqual(engine_side.prefix_cache_hit_rate(self.m), 0.75)
        self.assertEqual(engine_side.counter_total(self.m, "vllm:gpu_prefix_cache_queries"), 1600.0)

    def test_current_vllm_counter_names(self):
        m = engine_side.parse_prometheus(
            'vllm:prefix_cache_hits_total{engine="0"} 30\nvllm:prefix_cache_queries_total{engine="0"} 40\n'
        )
        self.assertEqual(engine_side.prefix_cache_hit_rate(m), 0.75)

    def test_sglang_reads_its_run_totals_over_every_cache_tier_not_its_windowed_gauge(self):
        m = engine_side.parse_prometheus(
            'sglang:cache_hit_rate{model_name="m"} 0.1\n'
            'sglang:prompt_tokens_total{model_name="m",is_streaming="true"} 1500\n'
            'sglang:prompt_tokens_total{model_name="m",is_streaming="false"} 500\n'
            'sglang:cached_tokens_total{model_name="m",cache_source="device"} 1200\n'
            'sglang:cached_tokens_total{model_name="m",cache_source="host"} 300\n'
        )
        self.assertEqual(engine_side.prefix_cache_hit_rate(m), 0.75)

    def test_unsuffixed_counters_and_absent_ones(self):
        m = engine_side.parse_prometheus("vllm:gpu_prefix_cache_hits 3\nvllm:gpu_prefix_cache_queries 4\n")
        self.assertEqual(engine_side.prefix_cache_hit_rate(m), 0.75)
        self.assertIsNone(engine_side.prefix_cache_hit_rate({"vllm:gpu_prefix_cache_hits": 3.0}))
        self.assertIsNone(
            engine_side.prefix_cache_hit_rate({"vllm:gpu_prefix_cache_hits": 0.0, "vllm:gpu_prefix_cache_queries": 0.0})
        )


class Scrape(unittest.TestCase):
    def test_scrape_and_section(self):
        with helpers.serve() as (endpoint, _):
            section = engine_side.metrics_section(engine_side.scrape_metrics(endpoint))
        self.assertEqual(section["prefix_cache_hit_rate"], 0.75)
        self.assertEqual(section["samples"]['vllm:gpu_prefix_cache_hits_total{engine="0",model_name="m"}'], 800.0)
        self.assertEqual(section["samples"]["process_open_fds"], 42.0)


class Traces(unittest.TestCase):
    def test_lists_what_the_arming_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                engine_side.collect_armed_traces(tmp, "none"),
                {"instrumentation": "none", "files": [], "missing": False},
            )
            self.assertTrue(engine_side.collect_armed_traces(tmp, "nsys")["missing"])
            (Path(tmp) / "nsys.nsys-rep").write_bytes(b"")
            self.assertEqual(
                engine_side.collect_armed_traces(tmp, "nsys"),
                {"instrumentation": "nsys", "files": ["nsys.nsys-rep"], "missing": False},
            )
            (Path(tmp) / "torch_trace.json").write_text("{}")
            self.assertEqual(engine_side.collect_armed_traces(tmp, "torch")["files"], ["torch_trace.json"])


def fake_nsys_export(db):
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT, shortName INT);
        CREATE TABLE NVTX_EVENTS (start INT, end INT, text TEXT, textId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, deviceId INT);
        INSERT INTO StringIds VALUES (1, 'nvjet_gemm'), (2, 'one_shot_all_reduce'),
                                     (3, 'rms_norm_kernel');
        INSERT INTO NVTX_EVENTS VALUES (0, 400, 'prefill_only', NULL),
                                       (1000, 4000, 'prefill_decode', NULL);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (100, 300, 0, 1),
            (1000, 1200, 0, 1), (1500, 2100, 0, 1), (1600, 1800, 0, 2), (2200, 2400, 0, 3),
            (3000, 3200, 0, 3), (5000, 5100, 1, 1);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1300, 1350, 0);
    """)
    con.commit()
    con.close()


class Kernels(unittest.TestCase):
    def test_exports_once_then_tabulates_per_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "nsys.nsys-rep").write_bytes(b"")
            with mock.patch.object(
                engine_side.subprocess,
                "run",
                side_effect=lambda argv, check: fake_nsys_export(Path(argv[argv.index("-o") + 1])),
            ) as run:
                out = engine_side.kernel_summary(tmp, 2, window="prefill_decode")
                engine_side.kernel_summary(tmp, 2)
            run.assert_called_once_with(
                [
                    "nsys",
                    "export",
                    "--type",
                    "sqlite",
                    "-o",
                    str(Path(tmp) / "nsys.partial.sqlite"),
                    str(Path(tmp) / "nsys.nsys-rep"),
                ],
                check=True,
            )
        self.assertEqual(out["launches_per_step"], 2.5)
        self.assertAlmostEqual(out["kernel_ms_per_step"], 0.0007)
        self.assertEqual(
            [(f["family"], f["launches_per_step"]) for f in out["families"]],
            [("GEMM / GEMV (library)", 1.0), ("act / norm (fused)", 1.0), ("collective (TP)", 0.5)],
        )
        self.assertEqual(
            out["kernels"][0],
            {
                "kernel": "nvjet_gemm",
                "full_name": "nvjet_gemm",  # this export has no demangledName column
                "launches_per_step": 1.0,
                "ms_per_step": 0.0004,
                "us_per_call": 0.4,
            },
        )
        self.assertEqual(out["memops"], [{"kind": "memcpy", "per_step": 0.5, "ms_per_step": 0.000025}])
        (dev,) = out["devices"]
        self.assertAlmostEqual(dev["sum_ms_per_step"], 0.0007)
        self.assertAlmostEqual(dev["union_ms_per_step"], 0.0006)
        self.assertAlmostEqual(dev["busy_pct"], 100.0 * 1200 / 3000)
        self.assertEqual(dev["gaps_per_step"], 0.0)

    def test_a_stale_partial_export_is_removed_first(self):
        def export(argv, check):
            part = Path(argv[argv.index("-o") + 1])
            self.assertFalse(part.exists())
            fake_nsys_export(part)

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "nsys.nsys-rep").write_bytes(b"")
            (Path(tmp) / "nsys.partial.sqlite").write_bytes(b"half")
            with mock.patch.object(engine_side.subprocess, "run", side_effect=export):
                out = engine_side.kernel_summary(tmp, 2, window="prefill_decode")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["nsys.nsys-rep", "nsys.sqlite"])
        self.assertEqual(out["launches_per_step"], 2.5)

    def test_subtract_takes_the_prefill_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            out = engine_side.kernel_summary(tmp, 1, window="prefill_decode", subtract="prefill_only")
        gemm = next(k for k in out["kernels"] if k["kernel"] == "nvjet_gemm")
        self.assertEqual((gemm["launches_per_step"], gemm["ms_per_step"]), (1.0, 0.0006))
        self.assertIsNone(out["devices"])

    def test_without_a_trace_or_a_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "no armed nsys trace"):
                engine_side.kernel_summary(tmp, 1)
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            with self.assertRaisesRegex(ValueError, "'decode' occurs 0 times"):
                engine_side.kernel_summary(tmp, 1, window="decode")


class KernelTimeline(unittest.TestCase):
    def timeline(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            out = engine_side.kernel_timeline(tmp, **kwargs)
            doc = json.loads((Path(tmp) / out["file"]).read_text())
        return out, doc["traceEvents"]

    def test_window_kernels_and_memops_are_events_on_their_gpu_from_the_window_start(self):
        out, events = self.timeline(window="prefill_decode")
        spans = [e for e in events if e["ph"] == "X"]
        self.assertEqual((out["kernels"], out["memops"], out["devices"]), (5, 1, [0]))
        self.assertEqual(len(spans), 6)
        first = min(spans, key=lambda e: e["ts"])
        self.assertEqual((first["name"], first["ts"], first["dur"], first["pid"]), ("nvjet_gemm", 0.0, 0.2, 0))
        memcpy = next(e for e in spans if e["cat"] == "memcpy")
        self.assertEqual((memcpy["ts"], memcpy["dur"], memcpy["tid"]), (0.3, 0.05, 0))

    def test_each_kernel_carries_the_family_the_kernels_table_gives_it(self):
        out, events = self.timeline()
        families = {e["name"]: e["args"]["family"] for e in events if e["ph"] == "X" and e["cat"] != "memcpy"}
        self.assertEqual(
            families,
            {
                "nvjet_gemm": "GEMM / GEMV (library)",
                "one_shot_all_reduce": "collective (TP)",
                "rms_norm_kernel": "act / norm (fused)",
            },
        )
        self.assertEqual(out["kernels_per_family"]["GEMM / GEMV (library)"], 4)

    def test_every_gpu_and_stream_is_named_for_the_viewer(self):
        out, events = self.timeline()
        names = {(e["name"], e["pid"], e.get("tid")): e["args"]["name"] for e in events if e["ph"] == "M"}
        self.assertEqual(out["devices"], [0, 1])
        self.assertEqual(names[("process_name", 1, None)], "GPU 1")
        self.assertEqual(names[("thread_name", 0, 0)], "stream 0")

    def test_a_capture_over_the_event_cap_is_refused_not_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            with self.assertRaisesRegex(ValueError, r"8 events is over 7; name an NVTX range .* kernels span 0 s\)"):
                engine_side.kernel_timeline(tmp, max_events=7)
            self.assertFalse((Path(tmp) / engine_side.TIMELINE_FILE).exists())

    def test_a_span_of_seconds_from_the_first_kernel_is_a_window_for_both_sources(self):
        # The first kernel starts at 100 ns, so 1 to 3 microseconds in is 1100 to 3100 ns.
        out, events = self.timeline(window="0.000001:0.000003")
        self.assertEqual((out["kernels"], out["memops"]), (3, 1))
        self.assertEqual(min(e["ts"] for e in events if e["ph"] == "X"), 0.2)  # the memcpy at 1300 ns
        with tempfile.TemporaryDirectory() as tmp:
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            summary = engine_side.kernel_summary(tmp, 1, window="0.000001:0.000003")
            self.assertEqual(sum(f["calls"] for f in summary["families"]), 3)
            with self.assertRaisesRegex(ValueError, "ends before it starts"):
                engine_side.kernel_timeline(tmp, window="2:1")

    def test_a_capture_with_graphs_traced_whole_is_refused_by_both_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "nsys.sqlite"
            fake_nsys_export(db)
            with closing(sqlite3.connect(db)) as con:
                con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start INT, end INT, deviceId INT)")
                con.commit()
                engine_side.kernel_timeline(tmp)  # an empty table: node tracing, every kernel listed
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (0, 900000000, 0)")
                con.commit()
            for source in (lambda: engine_side.kernel_timeline(tmp), lambda: engine_side.kernel_summary(tmp, 1)):
                with self.assertRaisesRegex(
                    ValueError, r"^1 CUDA graph launches \(0\.9 s of GPU time\) were traced whole"
                ):
                    source()

    def test_the_profiler_records_the_timeline_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            profiler.profile(tmp, ["timeline"], kernel_window="prefill_decode")
            doc = json.loads((Path(tmp) / "profile.json").read_text())
        self.assertEqual(doc["timeline"]["file"], "kernels.trace.json")
        self.assertEqual(doc["timeline"]["window"], "prefill_decode")
        self.assertIn("timeline", doc["sources_run"])


def demangled_trace(db):
    """Names as nsys 2026 exports them on an H200 vLLM 0.34.0 capture: FlashAttention 3 and a CUTLASS GEMM both short
    named device_kernel, a Triton RMSNorm whose short name is cut, and a fill whose full name says BFloat16."""
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT, shortName INT, demangledName INT);
        INSERT INTO StringIds VALUES
            (1, 'device_kernel'),
            (2, 'void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<int>>>(T1)'),
            (3, 'void cutlass::device_kernel<cutlass::gemm::kernel::GemmUniversal<int>>(T1)'),
            (4, 'triton_red_fused_fused_add_rms_10...'), (5, 'triton_red_fused_fused_add_rms_norm_2'),
            (6, 'vectorized_elementwise_kernel'),
            (7, 'void at::native::vectorized_elementwise_kernel<8, at::native::FillFunctor<c10::BFloat16>>(int)');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (0, 300, 0, 1, 2), (400, 500, 0, 1, 3), (600, 650, 0, 4, 5), (700, 710, 0, 6, 7);
    """)
    con.commit()
    con.close()


class DemangledNames(unittest.TestCase):
    def test_a_short_name_that_says_nothing_is_sorted_by_its_full_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            demangled_trace(Path(tmp) / "nsys.sqlite")
            out = engine_side.kernel_summary(tmp, 1)
            drawn = json.loads((Path(tmp) / engine_side.kernel_timeline(tmp)["file"]).read_text())["traceEvents"]
        # The fill stays other: its full name's BFloat16 would read as elementwise.
        families = ["KDA / attention (fused)", "GEMM / GEMV (library)", "act / norm (fused)", "other"]
        self.assertEqual({f["family"]: f["calls"] for f in out["families"]}, dict.fromkeys(families, 1))
        self.assertEqual([e["args"]["family"] for e in drawn if e["ph"] == "X"], families)
        # Two kernels short named device_kernel stay two rows, each shown by its short name.
        self.assertEqual([k["kernel"] for k in out["kernels"][:2]], ["device_kernel", "device_kernel"])
        self.assertIn("FlashAttnFwdSm90", out["kernels"][0]["full_name"])


def softmax_trace(db):
    """Ten standalone softmax calls of 100 to 1000 ns over two torch kernels, plus routing and fused attention."""
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT, shortName INT);
        INSERT INTO StringIds VALUES (1, 'softmax_warp_forward'), (2, 'cunn_SoftMaxForward'),
                                     (3, 'topkGating'), (4, 'moeSoftmax'), (5, 'moeTopK'),
                                     (6, 'flash_fwd_splitkv_kernel');
    """)
    rows = [(10_000 * i, 10_000 * i + 100 * i, 0, 1 if i <= 5 else 2) for i in range(1, 11)]
    rows += [(200_000, 200_300, 0, 3), (201_000, 201_100, 0, 4), (202_000, 202_050, 0, 5)]
    rows += [(300_000, 302_000, 0, 6)]
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", rows)
    con.commit()
    con.close()


class SoftmaxFamilies(unittest.TestCase):
    def summary(self, steps=1):
        with tempfile.TemporaryDirectory() as tmp:
            softmax_trace(Path(tmp) / "nsys.sqlite")
            out = engine_side.kernel_summary(tmp, steps)
        return {f["family"]: f for f in out["families"]}, out

    def test_routing_and_standalone_softmax_kernels_land_in_their_families(self):
        families, _ = self.summary()
        self.assertEqual(families["softmax (MoE routing)"]["calls"], 2)
        self.assertEqual(families["softmax (standalone)"]["calls"], 10)
        self.assertEqual(families["sort / top-k"]["calls"], 1)
        self.assertIn("no kernel boundary", families["KDA / attention (fused)"]["note"])
        self.assertIn("topk_sigmoid", families["softmax (MoE routing)"]["note"])
        self.assertNotIn("note", families["softmax (standalone)"])

    def test_per_call_percentiles_are_linear_over_every_call_in_the_family(self):
        families, out = self.summary(steps=2)
        standalone = families["softmax (standalone)"]
        self.assertEqual(out["per_call_percentile_method"], "linear")
        self.assertAlmostEqual(standalone["total_ms"], 0.0055)
        self.assertAlmostEqual(standalone["ms_per_step"], 0.00275)
        self.assertAlmostEqual(standalone["us_per_call_mean"], 0.55)
        # Calls of 0.1 to 1.0 us in steps of 0.1.
        self.assertAlmostEqual(standalone["us_per_call_p50"], 0.55)
        self.assertAlmostEqual(standalone["us_per_call_p99"], 0.991)
        self.assertAlmostEqual(standalone["share_pct"], 100.0 * 5500 / 7950)

    def test_a_subtracted_window_has_no_per_call_percentiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            out = engine_side.kernel_summary(tmp, 1, window="prefill_decode", subtract="prefill_only")
        gemm = next(f for f in out["families"] if f["family"] == "GEMM / GEMV (library)")
        self.assertEqual((gemm["calls"], gemm["us_per_call_p50"], gemm["us_per_call_p99"]), (1, None, None))
        self.assertAlmostEqual(gemm["us_per_call_mean"], 0.6)


def fake_probe(result):

    def parser():
        ap = argparse.ArgumentParser()
        for flag in ("--base-url", "--proxy-url", "--model", "--gpu-label"):
            ap.add_argument(flag)
        return ap

    return types.SimpleNamespace(
        frontend_parser=parser,
        frontend_probe=lambda a: result(a),
        pd_proxy_overhead_parser=parser,
        pd_proxy_overhead_probe=lambda a: result(a),
    )


class LiveProbes(unittest.TestCase):
    def test_defaults_fill_only_missing_flags(self):
        self.assertEqual(
            engine_side.with_defaults(["--model", "x"], {"--model": "m", "--tp": 2, "--skip": None}),
            ["--model", "x", "--tp", "2"],
        )

    def test_frontend_points_at_the_endpoint(self):
        fake = fake_probe(lambda a: {"base_url": a.base_url, "model": a.model, "gpu": a.gpu_label})
        with mock.patch.dict(sys.modules, {engine_side.FRONTEND: fake}):
            got = engine_side.serving_frontend("http://h:1", "m", ["--gpu-label", "H200"])
        self.assertEqual(got, {"base_url": "http://h:1/v1", "model": "m", "gpu": "H200"})

    def test_pd_proxy_overhead_rows_and_argv_wins(self):
        fake = fake_probe(lambda a: [{"proxy": a.proxy_url, "model": a.model}])
        with mock.patch.dict(sys.modules, {engine_side.FRONTEND: fake}):
            got = engine_side.pd_proxy_overhead("http://h:1", "m", ["--model", "served"])
        self.assertEqual(got, {"rows": [{"proxy": "http://h:1", "model": "served"}]})

    def test_kv_transfer_reads_its_probe_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "probe": "kv_transfer",
                        "table": "kv_transfer/H200_nixl.csv",
                        "key": {"gpu": "H200", "layout": "contig"},
                        "value": {"total_ms": 1.5},
                        "timing": "cuda_event",
                    }
                )
                + "\n"
                + json.dumps(
                    {"probe": "gemm", "table": "gemm/H200.csv", "key": {"m": 1}, "value": {"ms": 2.0}, "timing": "ncu"}
                )
                + "\n"
            )
            self.assertEqual(
                engine_side.kv_transfer(tmp),
                {"rows_jsonl": str(path), "rows": [{"gpu": "H200", "layout": "contig", "total_ms": 1.5}]},
            )

    def test_moved_probes_keep_a_runnable_main_with_out(self):
        tree = ast.parse((Path(engine_side.__file__).parent / "client_side.py").read_text())
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("main", funcs)
        for name in ("frontend", "pd_proxy_overhead"):
            with self.subTest(name):
                flags = {
                    a.value
                    for n in ast.walk(funcs[f"{name}_parser"])
                    if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
                    for a in n.args
                    if isinstance(a, ast.Constant)
                }
                self.assertIn("--out", flags)
                self.assertTrue({f"{name}_probe", f"{name}_main"} <= set(funcs))

    def test_kv_transfer_records_a_probe_run(self):
        text = (Path(engine_side.__file__).parent / "kv_transfer.py").read_text()
        calls = {
            (n.func.id, tuple(getattr(a, "id", getattr(a, "value", None)) for a in n.args))
            for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        self.assertIn(("add_output_args", ("ap",)), calls)
        self.assertRegex(text, r"emit\(\s*ProbeRow\(")
        self.assertNotIn("import csv", text)
        self.assertIn(("run_recorded", ("main", "kv_transfer")), calls)
        self.assertNotIn("data/kernel_data", text)

    def test_kv_transfer_fails_its_run_on_a_hang_or_sigterm(self):
        """The gloo group times out after five minutes; SIGTERM raises SystemExit(143)."""
        tree = ast.parse((Path(engine_side.__file__).parent / "kv_transfer.py").read_text())
        (init,) = [
            n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "init_process_group"
        ]
        self.assertEqual(
            ast.unparse(next(k.value for k in init.keywords if k.arg == "timeout")), "timedelta(minutes=5)"
        )
        calls = [
            ast.unparse(n)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "signal"
        ]
        self.assertEqual(calls, ["signal.signal(signal.SIGTERM, _on_sigterm)"])
        (handler,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_on_sigterm"]
        namespace = {}
        exec(compile(ast.Module([handler], []), "kv_transfer", "exec"), namespace)
        with self.assertRaises(SystemExit) as stop:
            namespace["_on_sigterm"](15, None)
        self.assertEqual(stop.exception.code, 143)
        self.assertEqual(results.exit_status(stop.exception)[0], "failed")

    def test_frontend_sources_take_quettasims_device_yaml(self):
        here = Path(engine_side.__file__).parent
        text = (here / "client_side.py").read_text()
        tree = ast.parse(text)
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in ("frontend", "pd_proxy_overhead"):
            with self.subTest(name):
                (call,) = [
                    n
                    for n in ast.walk(funcs[f"{name}_parser"])
                    if isinstance(n, ast.Call)
                    and getattr(n.func, "attr", "") == "add_argument"
                    and any(getattr(x, "value", None) == "--device-yaml" for x in n.args)
                ]
                kw = {k.arg: getattr(k.value, "value", None) for k in call.keywords}
                self.assertIs(kw.get("required"), True)
                self.assertNotIn("default", kw)
                self.assertIn("device_spec/", kw["help"])
                self.assertIn("a.device_yaml", ast.unparse(funcs[f"{name}_probe"]))
        self.assertIn("--device-yaml", ast.get_docstring(tree))
        self.assertNotIn("HERE", text)
        top = {n.module for n in tree.body if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual({"engine.sim.closed_loop", "kernel_composed.types"}, top)
        justfile = (here.parents[1] / "justfile").read_text()
        self.assertIn("--device-yaml {{quettasim_root}}/device_spec/{{lowercase(gpu)}}.yaml", justfile)


QUETTASIM_MODULES = (
    "engine.backends.kernel_composed_cost",
    "engine.core.cost",
    "engine.factory",
    "engine.loaders.config_loader",
    "engine.loaders.workload",
    "engine.sim.closed_loop",
    "engine.sim.disagg",
    "kernel_composed.types",
)


@contextlib.contextmanager
def client_side_without_quettasim():
    """profiling/client_side.py over stand-ins for the QuettaSim modules it imports at its top."""
    with mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in QUETTASIM_MODULES}):
        sys.modules.pop("quettabench.profiling.client_side", None)
        yield importlib.import_module("quettabench.profiling.client_side")


def client_read(read, frames):
    clock = [0.0]
    with (
        client_side_without_quettasim() as client,
        mock.patch.object(client.time, "perf_counter", lambda: clock[0]),
        mock.patch.object(client.launcher, "urlopen", lambda *a, **kw: helpers.TimedStream(clock, frames)),
    ):
        return read(client)


class ClientSideFirstToken(unittest.TestCase):
    def test_pd_proxy_ttft_is_the_first_chunk_with_output_not_the_role_chunk(self):
        got = client_read(lambda c: c.chat_stream("http://stub", "m", "hi", "r"), helpers.CHAT_ROLE_THEN_OUTPUT)
        self.assertAlmostEqual(got["client_ttft_ms"], 300.0)

    def test_a_pd_proxy_reply_with_no_output_has_no_ttft(self):
        got = client_read(lambda c: c.chat_stream("http://stub", "m", "hi", "r"), helpers.CHAT_ROLE_THEN_OUTPUT[:1])
        self.assertIsNone(got["client_ttft_ms"])

    def test_frontend_counts_a_first_chunk_that_also_carries_usage(self):
        ttft, _, prompt_tokens = client_read(
            lambda c: c._stream_once("http://stub", "m", "hi"), helpers.COMPLETIONS_USAGE_THEN_TEXT
        )
        self.assertAlmostEqual(ttft, 300.0)
        self.assertEqual(prompt_tokens, 3)


def frontend(monkeypatch):
    for name in QUETTASIM_MODULES:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    from quettabench.profiling import client_side

    return client_side


def test_frontend_matches_driver_on_identical_completed_stream(monkeypatch):
    clock = [0.0]
    probe = frontend(monkeypatch)
    frames = [
        (0.1, {"choices": [{"text": "a"}]}),
        (0.3, {"choices": [{"text": "bcde"}], "usage": {"completion_tokens": 5, "prompt_tokens": 3}}),
        (0.8, {"choices": [], "usage": {"completion_tokens": 5, "prompt_tokens": 3}}),
        (0.9, None),
    ]
    monkeypatch.setattr(probe, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(drivers, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(probe.launcher, "urlopen", lambda *a, **kw: Reply(clock, frames))
    probe_ttft, probe_tpot, prompt_tokens = probe._stream_once("http://stub", "m", "hi")
    clock[0] = 0.0
    session = SimpleNamespace(post=lambda *a, **kw: Reply(clock, frames))
    ref = asyncio.run(drivers._stream_completions(session, "http://stub", "m", [], 5, prompt_token_ids=[1, 2, 3]))
    assert ref.success and prompt_tokens == 3
    assert (probe_ttft, probe_tpot) == pytest.approx((ref.ttft * 1000, metrics.tpot_ms(ref)))


class FrontendTpot(unittest.TestCase):
    """The frontend probe's TPOT is serve's, (e2el - ttft) / (output tokens - 1) on the server's count."""

    def test_no_tpot_without_two_reported_output_tokens(self):
        one_token = [(0.1, {"choices": [{"text": "a"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})]
        no_count = [(0.1, {"choices": [{"text": "a"}]}), (0.3, {"choices": [{"text": "b"}]})]
        for frames in (one_token, no_count):
            with self.subTest(frames=frames):
                _, tpot, _ = client_read(lambda c: c._stream_once("http://stub", "m", "hi"), frames)
                self.assertIsNone(tpot)

    def sweep(self, tpots):
        """frontend_probe over replies that cycle through tpots, against 1 ms of predicted prefill and 0.5 of decode."""
        replies = itertools.cycle([(10.0, t, 128) for t in tpots])
        cost = types.SimpleNamespace(prefill_step_ms=lambda tokens: 1.0, decode_step_ms=lambda tokens: 0.5)
        argv = ["--gpu-label", "g", "--model", "m", "--model-yaml", "m.yaml", "--device-yaml", "d.yaml"]
        with (
            client_side_without_quettasim() as client,
            mock.patch.multiple(
                client,
                _stream_once=lambda *a, **kw: next(replies),
                KernelComposedCost=lambda *a, **kw: cost,
                dataclasses=types.SimpleNamespace(replace=lambda gpu, **kw: gpu),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return client.frontend_probe(client.frontend_parser().parse_args([*argv, "--skip-concurrency"]))

    def test_the_decode_fit_leaves_out_replies_without_a_tpot(self):
        self.assertEqual(self.sweep([None, 2.5, 2.5])["serving"]["kernel_step_overhead_ms"], 2.0)

    def test_a_sweep_with_no_tpot_fails(self):
        with self.assertRaisesRegex(RuntimeError, "no sweep reply had a TPOT"):
            self.sweep([None])


class PdProxyRows(unittest.TestCase):
    """pd_proxy_overhead writes each scored request's row to its CSV as it is scored."""

    PROXY = {"prefill_usage": {"prompt_tokens": 10}, "prefill_s": 0.002, "first_token_at": 2.0, "decode_start": 1.99}

    def run_probe(self, out, chat, *flags, main=True):
        argv = ["--device-yaml", "d.yaml", "--gpu-label", "stub", "--proxy-log", str(out.parent / "proxy.jsonl")]
        argv += ["--repeats", "1", "--turn-new", "3", "--out", str(out), *flags]
        prompts = types.SimpleNamespace(make=lambda n, tag: f"text {tag}", rng=random.Random(0), words=["w"])
        sim = types.SimpleNamespace(prefill_ms=lambda *a: 1.0, d_step_ms=lambda *a: 1.0, pull_ms=lambda *a: 1.0)
        herd = [dict(self.PROXY, request_id=f"probe-herd-{i}") for i in range(2)]
        with (
            client_side_without_quettasim() as client,
            mock.patch.multiple(
                client,
                Prompter=lambda tokenizer: prompts,
                SimSide=lambda *a: sim,
                chat_stream=chat,
                proxy_rows=lambda log, since: [dict(r) for r in herd],
            ),
            mock.patch.object(client.time, "sleep"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            if main:
                return client.pd_proxy_overhead_main(argv), list(client.COLS)
            return client.pd_proxy_overhead_probe(client.pd_proxy_overhead_parser().parse_args(argv)), None

    def test_a_warm_request_finds_the_cold_row_already_written(self):
        seen = []
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pd.csv"

            def chat(url, model, text, rid):
                if rid.startswith("probe-warm-"):
                    seen.append(out.read_bytes().decode().splitlines())
                    raise RuntimeError("cut short")
                return {"rid": rid, "client_ttft_ms": 15.0}

            with self.assertRaisesRegex(RuntimeError, "cut short"):
                self.run_probe(out, chat, "--lengths", "10", "--herd", "0")
        ((header, cold),) = seen
        self.assertTrue(header.startswith("gpu,phase,conc,") and cold.startswith("stub,cold,1,10,"))

    def test_the_csv_holds_every_scored_row_once_in_order(self):
        def chat(url, model, text, rid):
            return {"rid": rid, "client_ttft_ms": 15.0}

        flags = ("--lengths", "10", "20", "--turns", "2", "--herd", "2")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pd.csv"
            _, cols = self.run_probe(out, chat, *flags)
            with out.open(newline="") as fh:
                reader = csv.DictReader(fh)
                header, written = reader.fieldnames, list(reader)
            rows, _ = self.run_probe(out, chat, *flags, main=False)
        self.assertEqual(header, cols)
        self.assertEqual([r["phase"] for r in rows], ["cold", "warm"] * 2 + ["turn"] * 2 + ["herd"] * 2)
        self.assertEqual(written, [{k: str(v) for k, v in r.items()} for r in rows])


FAKE_SMI = str(Path(__file__).with_name("fake_nvidia_smi.py"))


class Tokenizer:
    def __call__(self, text):
        return {"input_ids": [ord(c) for c in text]}


class Energy(unittest.TestCase):
    def test_integrate_power_is_rectangle_rule(self):
        samples = [300.0, 310.5, 290.25]
        self.assertEqual(energy_cost_accuracy.integrate_power(samples, 1.0), 900.75)
        self.assertEqual(energy_cost_accuracy.integrate_power(samples, 0.5), 450.375)
        self.assertEqual(energy_cost_accuracy.integrate_power([], 1.0), 0)

    def test_energy_section(self):
        e = energy_cost_accuracy.energy_section([300.0, 300.0], 1.0, out_tokens=200, devices="0,1")
        self.assertEqual(
            e,
            {
                "joules": 600.0,
                "joules_per_token": 3.0,
                "scope": "gpu_board",
                "devices": 2,
                "samples": 2,
                "interval_s": 1.0,
            },
        )
        self.assertEqual(energy_cost_accuracy.energy_section([5.0], 1.0, 0, "")["joules_per_token"], 5.0)
        self.assertEqual(energy_cost_accuracy.energy_section([], 1.0, 0, "")["devices"], "all")

    def test_devices_from_engine_json_then_config(self):
        engine = {"launch_spec": {"env": {"CUDA_VISIBLE_DEVICES": "2,3"}}}
        config = {"hardware": {"visible_devices": "0"}}
        self.assertEqual(energy_cost_accuracy.energy_devices(engine, config), "2,3")
        self.assertEqual(energy_cost_accuracy.energy_devices({"launch_spec": {"env": {}}}, config), "0")
        self.assertEqual(energy_cost_accuracy.energy_devices({}, {"hardware": {"visible_devices": None}}), "")
        self.assertEqual(energy_cost_accuracy.energy_devices(None, None), "")


class Sampler(unittest.TestCase):
    def sample(self, devices, smi=FAKE_SMI):
        sampler = energy_cost_accuracy.PowerSampler(devices, nvidia_smi=smi, interval_s=0.05).start()
        deadline = time.monotonic() + 5
        while not sampler.samples and time.monotonic() < deadline:
            time.sleep(0.02)
        return sampler, sampler.stop()

    def test_sums_the_listed_devices(self):
        sampler, samples = self.sample("0,2")
        self.assertEqual(
            sampler.cmd, [FAKE_SMI, "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", "0,2"]
        )
        self.assertTrue(samples)
        self.assertEqual(set(samples), {220.0})

    def test_no_devices_means_every_gpu(self):
        sampler, samples = self.sample("")
        self.assertNotIn("-i", sampler.cmd)
        self.assertEqual(set(samples), {460.0})

    def test_a_slow_nvidia_smi_does_not_stretch_the_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            smi = Path(tmp) / "slow_smi"
            smi.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(0.1)\nprint(100)\n")
            smi.chmod(0o755)
            sampler = energy_cost_accuracy.PowerSampler("0", nvidia_smi=str(smi), interval_s=0.2).start()
            time.sleep(2.05)
            # Ten intervals; a wait after each 0.1 s call would fit about seven.
            self.assertGreaterEqual(len(sampler.stop()), 9)

    def test_bad_reply_or_missing_binary_is_skipped(self):
        for smi in ("/bin/echo", "/nonexistent/nvidia-smi"):
            with self.subTest(smi):
                sampler = energy_cost_accuracy.PowerSampler("0", nvidia_smi=smi, interval_s=0.02).start()
                time.sleep(0.15)
                self.assertEqual(sampler.stop(), [])


class Cost(unittest.TestCase):
    def test_cost_per_m_tokens(self):
        self.assertEqual(energy_cost_accuracy.cost_per_m_tokens(3.0, 2, 1800.0, 1_500_000), (3.0, 2.0))
        self.assertEqual(energy_cost_accuracy.cost_per_m_tokens(2.5, 4, 90.0, 0)[1], 0.25 * 1e6)

    def test_cost_section(self):
        c = energy_cost_accuracy.cost_section(3, 2, 1800.0, 1_500_000)
        self.assertEqual(
            c,
            {
                "usd": 3.0,
                "usd_per_m_out_tokens": 2.0,
                "gpu_cost_hr": 3.0,
                "devices": 2,
                "wall_s": 1800.0,
                "out_tokens": 1_500_000,
            },
        )


class Gsm8k(unittest.TestCase):
    CASES = (
        ("The answer is 42.", "42"),
        ("so $1,234.50 total", "1234.50"),
        ("step 1 ... #### 72", "72"),
        ("-3 then 7.", "7"),
        ("no digits", None),
        ("#### -5", "-5"),
        ("1,000,000 dollars", "1000000"),
    )

    def test_answer(self):
        for text, want in self.CASES:
            with self.subTest(text):
                self.assertEqual(energy_cost_accuracy.gsm8k_answer(text), want)

    def test_load_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gsm8k.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps(x)
                    for x in (
                        {"question": "ab", "answer": "x #### 3"},
                        {"question": "c", "answer": "y #### 4"},
                        {"question": "d", "answer": "z #### 5"},
                    )
                )
                + "\n\n"
            )
            items = energy_cost_accuracy.load_gsm8k(path, "unused", 2, tokenizer=Tokenizer())
        self.assertEqual(items, [([97, 98], "3"), ([99], "4")])

        calls = []

        def generate(ids, max_tokens):
            calls.append((ids, max_tokens))
            return "so 3" if ids == [97, 98] else "nothing"

        acc = energy_cost_accuracy.gsm8k_accuracy(generate, items)
        self.assertEqual(acc, {"dataset": "gsm8k", "correct": 1, "n": 2, "exact_match": 0.5, "max_tokens": 512})
        self.assertEqual(calls, [([97, 98], 512), ([99], 512)])
        self.assertEqual(energy_cost_accuracy.gsm8k_accuracy(generate, [])["exact_match"], 0.0)

    def test_a_chat_tokenizer_gets_the_template_and_instruction(self):
        class Chat(Tokenizer):
            chat_template = "{{ messages }}"

            def apply_chat_template(self, msgs, **kw):
                assert kw == {"add_generation_prompt": True, "tokenize": True, "return_dict": False}
                return [1] + self(msgs[0]["content"])["input_ids"]

        ids = energy_cost_accuracy.gsm8k_prompt(Chat(), "q")
        self.assertEqual(ids, [1, ord("q")] + [ord(c) for c in energy_cost_accuracy.GSM8K_INSTRUCTION])
        self.assertEqual(energy_cost_accuracy.gsm8k_prompt(Tokenizer(), "q"), [ord("q")])


class HttpGenerate(unittest.TestCase):
    def test_posts_greedy_token_ids(self):
        with helpers.serve() as (endpoint, posts):
            self.assertEqual(energy_cost_accuracy.http_generate(endpoint, "m")([1, 2, 3], 256), "#### 3")
        self.assertEqual(
            posts, [("/v1/completions", {"model": "m", "prompt": [1, 2, 3], "max_tokens": 256, "temperature": 0.0})]
        )


if __name__ == "__main__":
    unittest.main()
