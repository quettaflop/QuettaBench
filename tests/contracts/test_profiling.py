"""Contracts for profiling/engine_side.py, frontend, kv_transfer and energy_cost_accuracy.py."""

import argparse
import ast
import asyncio
import contextlib
import importlib
import io
import itertools
import json
import sqlite3
import sys
import tempfile
import time
import types
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import pytest

from quettabench import profiler
from quettabench.engines import drivers
from quettabench.metrics import results, summary as metrics
from quettabench.profiling import energy_cost_accuracy, engine_side
from tests.contracts import helpers


class MetricsSection(unittest.TestCase):
    def test_hit_rate_reads_each_engines_counters(self):
        current = 'vllm:prefix_cache_hits_total{engine="0"} 30\nvllm:prefix_cache_queries_total{engine="0"} 40\n'
        unsuffixed = "vllm:gpu_prefix_cache_hits 3\nvllm:gpu_prefix_cache_queries 4\n"
        # SGLang's run totals over every cache tier, not its windowed gauge.
        sglang = (
            'sglang:cache_hit_rate{model_name="m"} 0.1\n'
            'sglang:prompt_tokens_total{model_name="m",is_streaming="true"} 1500\n'
            'sglang:prompt_tokens_total{model_name="m",is_streaming="false"} 500\n'
            'sglang:cached_tokens_total{model_name="m",cache_source="device"} 1200\n'
            'sglang:cached_tokens_total{model_name="m",cache_source="host"} 300\n'
        )
        for name, text in (("vllm", current), ("vllm unsuffixed", unsuffixed), ("sglang", sglang)):
            with self.subTest(name):
                self.assertEqual(engine_side.prefix_cache_hit_rate(engine_side.parse_prometheus(text)), 0.75)
        self.assertIsNone(engine_side.prefix_cache_hit_rate({"vllm:gpu_prefix_cache_hits": 3.0}))
        zero = {"vllm:gpu_prefix_cache_hits": 0.0, "vllm:gpu_prefix_cache_queries": 0.0}
        self.assertIsNone(engine_side.prefix_cache_hit_rate(zero))

    def test_a_scrape_becomes_the_metrics_section(self):
        with helpers.serve() as (endpoint, _):
            metrics_read = engine_side.scrape_metrics(endpoint)
        section = engine_side.metrics_section(metrics_read)
        # (800 + 400) hit tokens / (1000 + 600) queried tokens over two label sets; _created is not a count.
        self.assertEqual(section["prefix_cache_hit_rate"], 0.75)
        self.assertEqual(engine_side.counter_total(metrics_read, "vllm:gpu_prefix_cache_queries"), 1600.0)
        self.assertEqual(section["samples"]['vllm:gpu_prefix_cache_hits_total{engine="0",model_name="m"}'], 800.0)
        self.assertEqual(section["samples"]["process_open_fds"], 42.0)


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
        def export(argv, check):
            fake_nsys_export(argv[argv.index("-o") + 1])

        with tempfile.TemporaryDirectory() as tmp:
            rep, part = Path(tmp) / "nsys.nsys-rep", Path(tmp) / "nsys.partial.sqlite"
            rep.write_bytes(b"")
            with mock.patch.object(engine_side.subprocess, "run", side_effect=export) as run:
                out = engine_side.kernel_summary(tmp, 2, window="prefill_decode")
                engine_side.kernel_summary(tmp, 2)
            run.assert_called_once_with(["nsys", "export", "--type", "sqlite", "-o", str(part), str(rep)], check=True)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["nsys.nsys-rep", "nsys.sqlite"])
        self.assertEqual(out["launches_per_step"], 2.5)
        self.assertAlmostEqual(out["kernel_ms_per_step"], 0.0007)
        families = [(f["family"], f["launches_per_step"]) for f in out["families"]]
        want = [("GEMM / GEMV (library)", 1.0), ("act / norm (fused)", 1.0), ("collective (TP)", 0.5)]
        self.assertEqual(families, want)
        # This export has no demangledName column, so the full name is the short one.
        gemm = {"kernel": "nvjet_gemm", "full_name": "nvjet_gemm", "launches_per_step": 1.0, "ms_per_step": 0.0004}
        self.assertEqual(out["kernels"][0], gemm | {"us_per_call": 0.4})
        self.assertEqual(out["memops"], [{"kind": "memcpy", "per_step": 0.5, "ms_per_step": 0.000025}])
        (dev,) = out["devices"]
        self.assertAlmostEqual(dev["sum_ms_per_step"], 0.0007)
        self.assertAlmostEqual(dev["union_ms_per_step"], 0.0006)
        self.assertAlmostEqual(dev["busy_pct"], 100.0 * 1200 / 3000)
        self.assertEqual(dev["gaps_per_step"], 0.0)

    def test_subtract_takes_the_prefill_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            out = engine_side.kernel_summary(tmp, 1, window="prefill_decode", subtract="prefill_only")
        kernel = next(k for k in out["kernels"] if k["kernel"] == "nvjet_gemm")
        self.assertEqual((kernel["launches_per_step"], kernel["ms_per_step"]), (1.0, 0.0006))
        family = next(f for f in out["families"] if f["family"] == "GEMM / GEMV (library)")
        self.assertEqual((family["calls"], family["us_per_call_p50"], family["us_per_call_p99"]), (1, None, None))
        self.assertAlmostEqual(family["us_per_call_mean"], 0.6)
        self.assertIsNone(out["devices"])

    def test_missing_cuda_tables_and_invalid_subtract(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "nsys.sqlite"
            db.touch()
            for source in (engine_side.kernel_timeline, lambda p: engine_side.kernel_summary(p, 1)):
                with self.assertRaisesRegex(ValueError, "cuda"):
                    source(tmp)
            fake_nsys_export(db)
            for larger in ("prefill_only", "prefill_decode"):
                with self.assertRaises(ValueError):
                    engine_side.kernel_summary(tmp, 1, window="prefill_only", subtract=larger)

    def test_without_a_trace_or_a_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "no armed nsys trace"):
                engine_side.kernel_summary(tmp, 1)
            fake_nsys_export(Path(tmp) / "nsys.sqlite")
            with self.assertRaisesRegex(ValueError, "'decode' occurs 0 times"):
                engine_side.kernel_summary(tmp, 1, window="decode")
            with closing(sqlite3.connect(Path(tmp) / "nsys.sqlite")) as con:
                con.execute("INSERT INTO NVTX_EVENTS VALUES (500, 0, 'unclosed', NULL)")
                con.commit()
                with self.assertRaisesRegex(ValueError, "'unclosed' ends at 0, not after its start 500"):
                    engine_side.kernel_summary(tmp, 1, window="prefill_decode", subtract="unclosed")
                con.execute("DROP TABLE NVTX_EVENTS")
                with self.assertRaisesRegex(ValueError, "no NVTX events in the trace"):
                    engine_side.kernel_summary(tmp, 1, window="decode")


class KernelTimeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        fake_nsys_export(Path(self.tmp) / "nsys.sqlite")

    def timeline(self, **kwargs):
        out = engine_side.kernel_timeline(self.tmp, **kwargs)
        return out, json.loads((Path(self.tmp) / out["file"]).read_text())["traceEvents"]

    def test_timeline_events_start_at_the_window(self):
        out, events = self.timeline(window="prefill_decode")
        spans = [e for e in events if e["ph"] == "X"]
        self.assertEqual((out["kernels"], out["memops"], out["devices"], len(spans)), (5, 1, [0], 6))
        first = min(spans, key=lambda e: e["ts"])
        self.assertEqual((first["name"], first["ts"], first["dur"], first["pid"]), ("nvjet_gemm", 0.0, 0.2, 0))
        memcpy = next(e for e in spans if e["cat"] == "memcpy")
        self.assertEqual((memcpy["ts"], memcpy["dur"], memcpy["tid"]), (0.3, 0.05, 0))

    def test_a_capture_over_the_event_cap_is_refused(self):
        # Resolving kernel names would fail if rows were read before the event limit.
        with closing(sqlite3.connect(Path(self.tmp) / "nsys.sqlite")) as db:
            db.execute("DROP TABLE StringIds")
        with self.assertRaisesRegex(ValueError, "8 events is over 7"):
            engine_side.kernel_timeline(self.tmp, max_events=7)
        self.assertFalse((Path(self.tmp) / engine_side.TIMELINE_FILE).exists())

    def test_a_window_in_seconds(self):
        # The first kernel starts at 100 ns, so 1 to 3 microseconds in is 1100 to 3100 ns.
        out, events = self.timeline(window="0.000001:0.000003")
        self.assertEqual((out["kernels"], out["memops"]), (5, 1))
        self.assertEqual(min(e["ts"] for e in events if e["ph"] == "X"), 0.0)  # the kernel crossing the window start
        summary = engine_side.kernel_summary(self.tmp, 1, window="0.000001:0.000003")
        self.assertEqual(sum(f["calls"] for f in summary["families"]), 5)
        with self.assertRaisesRegex(ValueError, "ends before it starts"):
            engine_side.kernel_timeline(self.tmp, window="2:1")

    def test_whole_graph_traces_are_refused(self):
        with closing(sqlite3.connect(Path(self.tmp) / "nsys.sqlite")) as con:
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start INT, end INT, deviceId INT)")
            con.commit()
            engine_side.kernel_timeline(self.tmp)  # an empty table: node tracing, every kernel listed
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (0, 900000000, 0)")
            con.commit()
        for source in (lambda: engine_side.kernel_timeline(self.tmp), lambda: engine_side.kernel_summary(self.tmp, 1)):
            with self.assertRaisesRegex(ValueError, "traced whole"):
                source()

    def test_profile_records_the_timeline(self):
        profiler.profile(self.tmp, ["timeline"], kernel_window="prefill_decode")
        doc = json.loads((Path(self.tmp) / "profile.json").read_text())
        self.assertEqual((doc["timeline"]["file"], doc["timeline"]["window"]), ("kernels.trace.json", "prefill_decode"))
        self.assertIn("timeline", doc["sources_run"])


def demangled_trace(db):
    """Names from an H200 vLLM 0.34.0 capture: two device_kernels, a cut Triton name, a fill named for BFloat16."""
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


class KernelFamilies(unittest.TestCase):
    def test_generic_short_names_sort_by_full_name(self):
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

    def test_softmax_kernel_families(self):
        # Ten standalone softmax calls of 100 to 1000 ns over two torch kernels, plus routing and fused attention.
        names = ["softmax_warp_forward"] * 5 + ["cunn_SoftMaxForward"] * 5
        kernels = [(10_000 * i, 10_100 * i, name) for i, name in enumerate(names, 1)]
        kernels += [(200_000, 200_300, "topkGating"), (201_000, 201_100, "moeSoftmax"), (202_000, 202_050, "moeTopK")]
        with tempfile.TemporaryDirectory() as tmp:
            nsys_windows(tmp, {}, [*kernels, (300_000, 302_000, "flash_fwd_splitkv_kernel")])
            out = engine_side.kernel_summary(tmp, 2)
        families = {f["family"]: f for f in out["families"]}
        calls = [families[f]["calls"] for f in ("softmax (MoE routing)", "softmax (standalone)", "sort / top-k")]
        self.assertEqual(calls, [2, 10, 1])
        self.assertIn("note", families["KDA / attention (fused)"])
        standalone = families["softmax (standalone)"]
        self.assertNotIn("note", standalone)
        self.assertEqual(out["per_call_percentile_method"], "linear")
        self.assertAlmostEqual(standalone["total_ms"], 0.0055)
        self.assertAlmostEqual(standalone["ms_per_step"], 0.00275)
        self.assertAlmostEqual(standalone["us_per_call_mean"], 0.55)
        # Calls of 0.1 to 1.0 us in steps of 0.1.
        self.assertAlmostEqual(standalone["us_per_call_p50"], 0.55)
        self.assertAlmostEqual(standalone["us_per_call_p99"], 0.991)
        self.assertAlmostEqual(standalone["share_pct"], 100.0 * 5500 / 7950)


def fake_client_side(result):
    def parser():
        ap = argparse.ArgumentParser()
        for flag in ("--base-url", "--proxy-url", "--model", "--gpu-label"):
            ap.add_argument(flag)
        return ap

    return types.SimpleNamespace(
        frontend_parser=parser, frontend_probe=result, pd_proxy_overhead_parser=parser, pd_proxy_overhead_probe=result
    )


class LiveProbes(unittest.TestCase):
    def test_client_sources_point_at_the_endpoint(self):
        fake = fake_client_side(lambda a: {"url": a.base_url or a.proxy_url, "model": a.model, "gpu": a.gpu_label})
        with mock.patch.dict(sys.modules, {engine_side.FRONTEND: fake}):
            frontend = engine_side.serving_frontend("http://h:1", "m", ["--gpu-label", "H200"])
            pd_proxy = engine_side.pd_proxy_overhead("http://h:1", "m", ["--model", "served"])
        self.assertEqual(frontend, {"url": "http://h:1/v1", "model": "m", "gpu": "H200"})
        self.assertEqual(pd_proxy, {"rows": {"url": "http://h:1", "model": "served", "gpu": None}})

    def test_kv_transfer_fails_its_run_on_a_hang_or_sigterm(self):
        """The gloo group times out after five minutes; SIGTERM raises SystemExit(143)."""
        tree = ast.parse((Path(engine_side.__file__).parent / "kv_transfer.py").read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        (init,) = [n for n in calls if n.func.attr == "init_process_group"]
        self.assertIn("timeout=timedelta(minutes=5)", ast.unparse(init))
        signals = [ast.unparse(n) for n in calls if n.func.attr == "signal"]
        self.assertEqual(signals, ["signal.signal(signal.SIGTERM, _on_sigterm)"])
        (handler,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_on_sigterm"]
        namespace = {}
        exec(compile(ast.Module([handler], []), "kv_transfer", "exec"), namespace)
        with self.assertRaises(SystemExit) as stop:
            namespace["_on_sigterm"](15, None)
        self.assertEqual((stop.exception.code, results.exit_status(stop.exception)[0]), (143, "failed"))


QUETTASIM_MODULES = (
    "engine.backends.kernel_composed_cost engine.core.cost engine.factory engine.loaders.config_loader "
    "engine.loaders.workload engine.sim.closed_loop engine.sim.disagg kernel_composed.types"
).split()


@contextlib.contextmanager
def client_side_without_quettasim():
    """profiling/client_side.py over stand-ins for the QuettaSim modules it imports at its top."""
    with mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in QUETTASIM_MODULES}):
        sys.modules.pop("quettabench.profiling.client_side", None)
        yield importlib.import_module("quettabench.profiling.client_side")


def client_read(read, frames, stream=helpers.TimedStream):
    clock = [0.0]
    with (
        client_side_without_quettasim() as client,
        mock.patch.object(client.time, "perf_counter", lambda: clock[0]),
        mock.patch.object(client.launcher, "urlopen", lambda *a, **kw: stream(clock, frames)),
    ):
        return read(client)


class ClientSide(unittest.TestCase):
    def test_pd_proxy_ttft_skips_the_role_chunk(self):
        def ttft(client):
            return client.chat_stream("http://stub", "m", "hi", "r")["client_ttft_ms"]

        self.assertAlmostEqual(client_read(ttft, helpers.CHAT_ROLE_THEN_OUTPUT), 300.0)
        self.assertIsNone(client_read(ttft, helpers.CHAT_ROLE_THEN_OUTPUT[:1]))

    def test_frontend_ttft_counts_a_chunk_with_usage(self):
        ttft, _, prompt_tokens = client_read(
            lambda c: c._stream_once("http://stub", "m", "hi"), helpers.COMPLETIONS_USAGE_THEN_TEXT
        )
        self.assertAlmostEqual(ttft, 300.0)
        self.assertEqual(prompt_tokens, 3)

    def test_frontend_empty_reply_and_nullable_usage(self):
        def read(client):
            return client._stream_once("http://stub", "m", "hi")

        with self.assertRaisesRegex(ValueError, "no choices"):
            client_read(read, [])
        self.assertEqual(
            client_read(read, [(0.01, {"usage": {"prompt_tokens": None}, "choices": [{"text": "a"}]})])[-1], 0
        )


def test_frontend_matches_the_driver(monkeypatch):
    frames = [
        (0.1, {"choices": [{"text": "a"}]}),
        (0.3, {"choices": [{"text": "bcde"}], "usage": {"completion_tokens": 5, "prompt_tokens": 3}}),
        (0.8, {"choices": [], "usage": {"completion_tokens": 5, "prompt_tokens": 3}}),
        (0.9, None),
    ]
    ttft, tpot, prompt_tokens = client_read(lambda c: c._stream_once("http://stub", "m", "hi"), frames, helpers.Reply)
    clock = [0.0]
    monkeypatch.setattr(drivers, "time", types.SimpleNamespace(perf_counter=lambda: clock[0]))
    session = types.SimpleNamespace(post=lambda *a, **kw: helpers.Reply(clock, frames))
    ref = asyncio.run(drivers._stream_completions(session, "http://stub", "m", [], 5, prompt_token_ids=[1, 2, 3]))
    assert ref.success and prompt_tokens == 3
    assert (ttft, tpot) == pytest.approx((ref.ttft * 1000, metrics.tpot_ms(ref)))


class FrontendTpot(unittest.TestCase):
    """The frontend probe's TPOT is serve's, (e2el - ttft) / (output tokens - 1) on the server's count."""

    def test_no_tpot_without_two_reported_output_tokens(self):
        one_token = [(0.1, {"choices": [{"text": "a"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})]
        no_count = [(0.1, {"choices": [{"text": "a"}]}), (0.3, {"choices": [{"text": "b"}]})]
        for name, frames in (("one token", one_token), ("no count", no_count)):
            with self.subTest(name):
                _, tpot, _ = client_read(lambda c: c._stream_once("http://stub", "m", "hi"), frames)
                self.assertIsNone(tpot)

    def sweep(self, tpots):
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

    def test_decode_fit_skips_replies_without_a_tpot(self):
        self.assertEqual(self.sweep([None, 2.5, 2.5])["serving"]["kernel_step_overhead_ms"], 2.0)
        with self.assertRaisesRegex(RuntimeError, "no sweep reply had a TPOT"):
            self.sweep([None])


FAKE_SMI = str(Path(__file__).with_name("fake_nvidia_smi.py"))


class Tokenizer:
    def __call__(self, text):
        return {"input_ids": [ord(c) for c in text]}


class Energy(unittest.TestCase):
    def test_energy_section_integrates_power_by_the_rectangle_rule(self):
        self.assertEqual(energy_cost_accuracy.integrate_power([300.0, 310.5, 290.25], 0.5), 450.375)
        e = energy_cost_accuracy.energy_section([300.0, 300.0], 1.0, out_tokens=200, devices="0,1")
        want = {"joules": 600.0, "joules_per_token": 3.0, "scope": "gpu_board", "devices": 2, "samples": 2}
        self.assertEqual(e, want | {"interval_s": 1.0})
        self.assertEqual(energy_cost_accuracy.energy_section([5.0], 1.0, 0, "")["joules_per_token"], 5.0)
        self.assertEqual(energy_cost_accuracy.energy_section([], 1.0, 0, "")["devices"], "all")

    def test_devices_from_engine_json_then_config(self):
        engine = {"launch_spec": {"env": {"CUDA_VISIBLE_DEVICES": "2,3"}}}
        config = {"hardware": {"visible_devices": "0"}}
        self.assertEqual(energy_cost_accuracy.energy_devices(engine, config), "2,3")
        self.assertEqual(energy_cost_accuracy.energy_devices({"launch_spec": {"env": {}}}, config), "0")
        self.assertEqual(energy_cost_accuracy.energy_devices(None, None), "")

    def test_sums_the_listed_devices_or_every_gpu(self):
        for devices, listed, watts in (("0,2", ["-i", "0,2"], 220.0), ("", [], 460.0)):
            with self.subTest(devices=devices):
                sampler = energy_cost_accuracy.PowerSampler(devices, nvidia_smi=FAKE_SMI, interval_s=0.05).start()
                deadline = time.monotonic() + 5
                while not sampler.samples and time.monotonic() < deadline:
                    time.sleep(0.02)
                samples = sampler.stop()
                query = [FAKE_SMI, "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
                self.assertEqual(sampler.cmd, [*query, *listed])
                self.assertEqual(set(samples), {watts})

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

    def test_cost_section_is_per_gpu_hours_over_the_window(self):
        self.assertEqual(energy_cost_accuracy.cost_per_m_tokens(2.5, 4, 90.0, 0)[1], 0.25 * 1e6)
        c = energy_cost_accuracy.cost_section(3, 2, 1800.0, 1_500_000)
        want = {"usd": 3.0, "usd_per_m_out_tokens": 2.0, "gpu_cost_hr": 3.0, "devices": 2, "wall_s": 1800.0}
        self.assertEqual(c, want | {"out_tokens": 1_500_000})


class Gsm8k(unittest.TestCase):
    CASES = (
        ("so $1,234.50 total", "1234.50"),
        ("step 1 ... #### 72", "72"),
        ("-3 then 7.", "7"),
        ("no digits", None),
        ("#### -5", "-5"),
    )

    def test_answer(self):
        for text, want in self.CASES:
            with self.subTest(text):
                self.assertEqual(energy_cost_accuracy.gsm8k_answer(text), want)

    def test_load_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gsm8k.jsonl"
            questions = [{"question": "ab", "answer": "x #### 3"}, {"question": "c", "answer": "y #### 4"}]
            questions.append({"question": "d", "answer": "z #### 5"})
            path.write_text("".join(json.dumps(q) + "\n" for q in questions) + "\n")
            items = energy_cost_accuracy.load_gsm8k(path, "unused", 2, tokenizer=Tokenizer())
        self.assertEqual(items, [([97, 98], "3"), ([99], "4")])
        generate = mock.Mock(side_effect=lambda ids, max_tokens: "so 3" if ids == [97, 98] else "nothing")
        acc = energy_cost_accuracy.gsm8k_accuracy(generate, items)
        self.assertEqual(acc, {"dataset": "gsm8k", "correct": 1, "n": 2, "exact_match": 0.5, "max_tokens": 512})
        self.assertEqual(generate.call_args_list, [mock.call([97, 98], 512), mock.call([99], 512)])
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

    def test_posts_greedy_token_ids(self):
        with helpers.serve() as (endpoint, posts):
            self.assertEqual(energy_cost_accuracy.http_generate(endpoint, "m")([1, 2, 3], 256), "#### 3")
        want = {"model": "m", "prompt": [1, 2, 3], "max_tokens": 256, "temperature": 0.0}
        self.assertEqual(posts, [("/v1/completions", want)])


def nsys_windows(tmp, windows, kernels, memsets=()):
    """An nsys export of NVTX windows {name: (start, end)}, kernels (start, end, name) and memsets, in ns."""
    names = sorted({name for *_, name in kernels})
    with closing(sqlite3.connect(Path(tmp) / "nsys.sqlite")) as con:
        con.executescript("""
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT, shortName INT);
            CREATE TABLE NVTX_EVENTS (start INT, end INT, text TEXT, textId INT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INT, end INT, deviceId INT);
        """)
        con.executemany("INSERT INTO StringIds VALUES (?, ?)", list(enumerate(names)))
        con.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL)", [(s, e, n) for n, (s, e) in windows.items()])
        rows = [(s, e, 0, names.index(name)) for s, e, name in kernels]
        con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", rows)
        con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?, 0)", memsets)
        con.commit()


def subtracted(windows, kernels, memsets=()):
    with tempfile.TemporaryDirectory() as tmp:
        nsys_windows(tmp, windows, kernels, memsets)
        out = engine_side.kernel_summary(tmp, 1, window="steps_110", subtract="steps_10")
    return {k["kernel"]: (k["launches_per_step"], k["ms_per_step"] * 1e6) for k in out["kernels"]}, out["memops"]


def test_a_launch_straddling_the_subtracted_window_cancels_with_its_clipped_part():
    windows = {"steps_110": (0, 1000), "steps_10": (0, 500)}
    kernels = [(100, 200, "nvjet_gemm"), (600, 700, "nvjet_gemm"), (450, 550, "rms_norm_kernel")]
    left, memops = subtracted(windows, kernels, memsets=[(480, 520)])
    assert left == {"nvjet_gemm": (1.0, 100.0)}
    assert memops == []


def test_disjoint_windows_cancel_a_once_per_window_kernel_whose_times_differ_by_1_ns():
    windows = {"steps_110": (0, 1000), "steps_10": (2000, 3000)}
    gemms = [(300, 400, "nvjet_gemm"), (500, 600, "nvjet_gemm"), (2300, 2400, "nvjet_gemm")]
    for main, less in ((100, 101), (101, 100)):
        setup = [(10, 10 + main, "fill_kernel"), (2010, 2010 + less, "fill_kernel")]
        assert subtracted(windows, gemms + setup) == ({"nvjet_gemm": (1.0, 100.0)}, [])
    with pytest.raises(ValueError, match="subtracted window exceeds 'nvjet_gemm'"):
        subtracted(windows, [*gemms[:2], (2300, 2601, "nvjet_gemm")])


def test_zero_ns_events_subtract_as_launches_without_time():
    windows = {"steps_110": (0, 1000), "steps_10": (2000, 3000)}
    gemms = [(100, 200, "nvjet_gemm"), (500, 600, "nvjet_gemm"), (2100, 2150, "nvjet_gemm")]
    noops = [(300, 300, "noop"), (310, 310, "noop"), (2300, 2300, "noop")]
    left, memops = subtracted(windows, gemms + noops, memsets=[(400, 400), (410, 410), (420, 420), (2400, 2400)])
    assert left == {"nvjet_gemm": (1.0, 150.0), "noop": (1.0, 0.0)}
    assert memops == [{"kind": "memset", "per_step": 2.0, "ms_per_step": 0.0}]


def test_per_call_percentiles_take_only_launches_the_window_holds_whole():
    with tempfile.TemporaryDirectory() as tmp:
        inside = [(1100, 1110, "nvjet_gemm"), (1200, 1220, "nvjet_gemm"), (1300, 1330, "nvjet_gemm")]
        nsys_windows(tmp, {"steps_110": (1000, 2000)}, [*inside, (1950, 2950, "nvjet_gemm")])
        out = engine_side.kernel_summary(tmp, 1, window="steps_110")
    (gemm,) = out["families"]
    assert (gemm["calls"], gemm["total_ms"]) == (4, 110 / 1e6)
    assert (gemm["us_per_call_p50"], gemm["us_per_call_p99"]) == (0.02, pytest.approx(0.0298))
    assert gemm["us_per_call_mean"] == out["kernels"][0]["us_per_call"] == pytest.approx(0.02)


if __name__ == "__main__":
    unittest.main()
