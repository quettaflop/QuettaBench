"""probes/base.py run recording and remote runs; every probe's justfile and flag contracts."""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import dataclasses
import importlib
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import aiohttp
import pytest
from aiohttp import StreamReader, web
from aiohttp.test_utils import TestServer

from quettabench import runner
from quettabench.config.schema import Config, ConfigError, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.metrics.results import RunWriter
from quettabench.metrics.summary import parse_prometheus
from quettabench.probes import base as probes_base, serving_decode_grid as grid, serving_stage_split as stage
from quettabench.probes.base import ProbeRow, emit, launch_vllm, out_root, run_id, run_recorded
from tests.contracts import helpers
from tests.contracts.helpers import Reply

PROBES = Path(__file__).resolve().parents[2] / "quettabench" / "probes"
NOW = datetime(2026, 10, 11, 12, 0, 0, 123456, tzinfo=timezone.utc)
RUN = "20261011T120000.123456Z"


def recorded(argv, main, name="gemm", **kw):
    with tempfile.TemporaryDirectory() as td:
        argv = [a.replace("<TD>", td) for a in argv]
        raised = None
        with mock.patch.object(sys, "argv", ["probe", *argv]):
            try:
                run_recorded(main, name, **{"now": NOW, **kw})
            except BaseException as e:  # noqa: BLE001 -- the test inspects what escaped
                raised = e
        found = sorted(Path(td).rglob("run.json"))
        doc = json.loads(found[0].read_text()) if found else None
        return raised, doc, [str(p.relative_to(td)) for p in found]


def measures(argv):
    """A probe main that records one row."""
    emit(ProbeRow("gemm", "gemm/H100.csv", {"M": 1, "N": 2, "K": 3}, {"latency_us": 4.5}, "eager"))


def probe_session(post):
    return SimpleNamespace(post=post, timeout=aiohttp.ClientTimeout(total=1))


class DecodeGridCells(unittest.TestCase):
    def test_cells_that_match_no_lattice_cell_are_refused_before_the_launch(self):
        from quettabench.probes import serving_decode_grid

        argv = ["--model", "/w", "--cells", "1:1", "--out-raw", "r.jsonl.gz", "--out-summary", "s.csv"]
        with (
            mock.patch.object(serving_decode_grid, "launch_server") as launch,
            self.assertRaisesRegex(SystemExit, "--cells 1:1: no B:T cell of the lattice"),
        ):
            serving_decode_grid.main(argv)
        launch.assert_not_called()

    def test_a_shards_loop_lag_p99_is_the_upper_rank_its_gate_was_set_on(self):
        # summarize_cell's 2 ms limit was set on the upper of the two samples a linear p99 falls between (9.91 here).
        from quettabench.probes import serving_decode_grid

        async def sampled(stop, out):
            out.extend(float(v) for v in range(1, 11))
            await stop.wait()

        async def stream(*args):
            return [0.0, 0.01]

        spec = {"req": 0, "prompt_tokens": 4, "osl": 2, "nominal_T": 8, "cell_b": 1}
        with (
            mock.patch.object(serving_decode_grid, "_loop_lag_sampler", sampled),
            mock.patch.object(serving_decode_grid, "_stream_once", stream),
        ):
            (row,) = asyncio.run(serving_decode_grid._run_shard([spec], 1, "k", "m", "ignore_eos", None))
        self.assertEqual(row["lag_p99_ms"], 10.0)

    def test_a_token_event_is_a_chunk_with_choices_not_a_usage_only_one(self):
        from quettabench.probes import serving_decode_grid

        clock = [0.0]
        stream = helpers.TimedStream(clock, helpers.COMPLETIONS_USAGE_THEN_TEXT)
        session = probe_session(lambda *a, **kw: stream)
        with mock.patch.object(serving_decode_grid.time, "perf_counter", lambda: clock[0]):
            times = asyncio.run(serving_decode_grid._stream_once(session, "http://stub", {}, {}))
        self.assertEqual(times, [0.30, 0.49])


@pytest.mark.parametrize("probe, budgets", [(stage, [300, 300]), (grid, [600])], ids=["stage", "grid"])
def test_probe_passes_its_configured_read_budget_to_the_eof_drain(probe, budgets, monkeypatch, tmp_path):
    reply = helpers.TimedStream([0.0], helpers.CHAT_ROLE_THEN_OUTPUT)
    monkeypatch.setattr(aiohttp.ClientSession, "post", mock.Mock(return_value=reply))
    drain = mock.AsyncMock()
    monkeypatch.setattr(probe, "drain_response", drain)
    if probe is stage:
        monkeypatch.setattr(stage, "histogram_sums", lambda url: dict.fromkeys(stage._PROM_METRICS))
        asyncio.run(stage.run_sweep("http://stub", "m", [2], [0], 1, tmp_path / "stage.csv", "k"))
    else:
        spec = {"req": 0, "prompt_tokens": 4, "osl": 2, "nominal_T": 8, "cell_b": 1}
        asyncio.run(grid._run_shard([spec], 1, "k", "m", "ignore_eos", None))
    assert drain.await_args_list == [mock.call(reply, budget) for budget in budgets]


@pytest.mark.parametrize("probe", [stage, grid])
@pytest.mark.parametrize("tail", ["split", "disconnect", "malformed", "trickle"])
def test_probe_checks_the_http_end_after_its_timed_events(probe, tail, monkeypatch):
    async def run():
        seen = asyncio.Event()
        connections = []
        token = b'data: {"choices":[{"text":"x","delta":{"content":"x"}}]}\n\n'
        usage = b'data: {"choices":[],"usage":{"prompt_tokens":3}}\n\n'

        async def stream(request):
            connections.append(request.transport)
            reply = web.StreamResponse()
            await reply.prepare(request)
            await reply.write(token * 2 + usage + b"data: [DONE]\n\n")
            await seen.wait()  # force the HTTP terminator into a later read than [DONE]
            with contextlib.suppress(ConnectionResetError):
                if tail == "disconnect":
                    request.transport.abort()
                elif tail == "malformed":
                    request.transport.write(b"invalid-chunk-size\r\n")
                elif tail == "trickle":
                    while True:
                        await reply.write(b": ping\n\n")
                        await asyncio.sleep(0.01)
                else:
                    await reply.write_eof(token + b"data: {invalid}\n\n")
            return reply

        clock = [0]
        lines = probe.sse_lines

        async def observe(content):
            async for line in lines(content):
                if line.startswith(b"data:"):
                    clock[0] += 1
                if line.strip() == b"data: [DONE]":
                    seen.set()
                yield line

        monkeypatch.setattr(probe, "sse_lines", observe)
        monkeypatch.setattr(probe, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
        app = web.Application()
        app.router.add_post("/", stream)
        timeout = aiohttp.ClientTimeout(total=10, sock_read=0.2 if tail == "trickle" else 2)
        async with TestServer(app) as server, aiohttp.ClientSession(timeout=timeout) as session:
            url = server.make_url("/")
            for _ in range(5 if tail == "split" else 1):
                seen.clear()
                clock[0] = 0
                request = (
                    stage.ttft_once(session, url, "m", "hi")
                    if probe is stage
                    else grid._stream_once(session, url, {}, {})
                )
                if tail in {"disconnect", "malformed"}:
                    with pytest.raises((aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, ConnectionError)):
                        await request
                elif tail == "trickle":
                    with pytest.raises(asyncio.TimeoutError):
                        await request
                elif probe is stage:
                    assert await request == {"ttft_ms": 1000.0, "client_connect_ms": 0.0, "prompt_tokens": 3}
                else:
                    assert await request == [1, 2]
        if tail == "split":
            assert len(connections) == 5
            assert len(set(connections)) == 1

    # The outer deadline expires outside pytest.raises, so only the probe can satisfy the timeout check.
    asyncio.run(asyncio.wait_for(run(), timeout=4))


def test_grid_counts_long_choice():
    async def case():
        data = b"data: " + json.dumps({"choices": [{"text": "x" * 600000}]}).encode() + b"\n\ndata: [DONE]\n\n"
        proto = MagicMock()
        proto._reading_paused = False
        reader = StreamReader(proto, 2**18, loop=asyncio.get_running_loop())
        reader.feed_data(data[:350000])
        reader.feed_data(data[350000:])
        reader.feed_eof()
        r = Reply([], [])
        r.content = reader
        return await grid._stream_once(probe_session(lambda *a, **kw: r), "http://stub", {}, {})

    assert len(asyncio.run(case())) == 1


class RunRecorded(unittest.TestCase):
    def test_ok_run_records_probe_and_argv(self):
        argv = ["--gpu-label", "H100", "--out", "<TD>", "--wide"]
        raised, doc, files = recorded(argv, measures)
        self.assertIsNone(raised)
        self.assertEqual(files, [f"gemm/{RUN}/run.json"])
        self.assertEqual(doc["run_status"], {"status": "ok", "reason": None})
        self.assertEqual(doc["config"]["mode"]["mode"], "probe")
        self.assertEqual(doc["config"]["mode"]["probe"], "gemm")
        self.assertEqual(doc["summary"]["argv"][:2], ["--run-id", RUN])
        self.assertEqual(doc["summary"]["argv"][-1], "--wide")
        self.assertEqual(doc["provenance"]["started"], NOW.isoformat())
        self.assertIn("bench_sha", doc["provenance"])

    def test_argv_secrets_are_redacted(self):
        argv = ["--gpu-label", "H100", "--out", "<TD>", "--api-key", "sk-live", "--hf-token=t"]
        _, doc, _ = recorded(argv, lambda argv: None)
        self.assertNotIn("sk-live", json.dumps(doc))
        self.assertEqual(doc["summary"]["argv"][-3:], ["--api-key", "REDACTED", "--hf-token=REDACTED"])

    def test_a_run_that_records_nothing_fails_unless_it_wrote_a_file_of_its_own(self):
        raised, doc, _ = recorded(["--gpu-label", "H100", "--out", "<TD>"], lambda argv: None)
        self.assertIsInstance(raised, SystemExit)
        self.assertEqual(
            doc["run_status"],
            {
                "status": "failed",
                "reason": "SystemExit: gemm: the run recorded no rows and wrote no output of its own, so it measured "
                "nothing",
            },
        )

        def dump(argv):
            # moe --routing writes a safetensors dump, not rows, into its run dir.
            ap = argparse.ArgumentParser()
            probes_base.add_output_args(ap)
            (out_root(ap.parse_args(argv), "moe_routing") / "layer3.safetensors").write_bytes(b"x")

        raised, doc, _ = recorded(["--gpu-label", "H100", "--out", "<TD>"], dump, name="moe_routing")
        self.assertIsNone(raised)
        self.assertEqual(doc["run_status"], {"status": "ok", "reason": None})

    def test_failure_is_recorded_and_raised(self):
        def boom(argv):
            raise RuntimeError("no GPU")

        raised, doc, _ = recorded(["--gpu-label", "H100", "--out", "<TD>"], boom)
        self.assertIsInstance(raised, RuntimeError)
        self.assertEqual(doc["run_status"], {"status": "failed", "reason": "RuntimeError: no GPU"})

    def test_non_zero_rank_and_no_output_write_nothing(self):
        self.assertEqual(recorded(["--gpu-label", "H100", "--out", "<TD>"], lambda argv: False)[2], [])
        self.assertEqual(recorded(["--gpu-label", "H100", "--out", "-"], lambda argv: None)[2], [])

    def test_only_rank_0_records_even_when_it_raises(self):
        argv = ["--gpu-label", "H100", "--out", "<TD>"]
        mine = [f"gemm/{RUN}/run.json"]
        for rank, files in (("1", []), ("0", mine), (None, mine)):
            env = {} if rank is None else {"RANK": rank}
            with self.subTest(rank=rank), mock.patch.dict(os.environ, env, clear=True):
                raised, _, found = recorded(argv, mock.Mock(side_effect=RuntimeError("nccl")))
                self.assertIsInstance(raised, RuntimeError)
                self.assertEqual(found, files)

    def test_a_probe_that_names_its_file(self):
        _, _, files = recorded(
            ["--out-raw", "<TD>/h100/raw.jsonl.gz"],
            lambda argv: None,
            name="serving_decode_grid",
            file_flag="--out-raw",
        )
        self.assertEqual(files, ["h100/run.json"])

    def test_emitted_rows_and_run_json_share_the_run_dir(self):
        row = ProbeRow("gemm", "gemm/H100.csv", {"M": 1, "N": 2, "K": 3}, {"latency_us": 4.5}, "ncu")

        def main(argv):
            emit(row)
            emit(row)

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(sys, "argv", ["probe", "--gpu-label", "H100", "--out", td]),
        ):
            run_recorded(main, "gemm", now=NOW)
            run = Path(td, "gemm", RUN)
            self.assertEqual(sorted(p.name for p in run.iterdir()), ["requests.jsonl", "rows.jsonl", "run.json"])
            lines = (run / "rows.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line) for line in lines], [dataclasses.asdict(row)] * 2)
        self.assertIsNone(probes_base._WRITER)

    def test_a_row_outside_a_recorded_run_is_refused(self):
        row = ProbeRow("gemm", "gemm/H100.csv", {"M": 1}, {"latency_us": 4.5}, "eager")
        with self.assertRaisesRegex(RuntimeError, "no run records"):
            emit(row)
        with self.assertRaisesRegex(ValueError, "timing 'cuda_event'"):
            ProbeRow("gemm", "gemm/H100.csv", {}, {}, "cuda_event")

    def test_a_probe_emits_each_measured_point_and_skips_none(self):
        class Grid(probes_base.Probe):
            def grid(self):
                return [1, 2, 3]

            def run_point(self, point):
                return None if point == 2 else ProbeRow("x", "x/A.csv", {"n": point}, {"us": 1}, "eager")

        writer = mock.Mock()
        cfg = Config(EngineCfg(), WorkloadCfg(), ModeCfg(), HardwareCfg(), run_name="x")
        with probes_base.run_config(cfg, writer):
            self.assertEqual(Grid().run(), 2)
        self.assertEqual([c.args[0].key for c in writer.probe_row.call_args_list], [{"n": 1}, {"n": 3}])

    def test_a_qbench_run_probe_writes_its_rows_into_the_run_dir(self):
        def main(argv):
            emit(ProbeRow("gemm", "gemm/A.csv", {"M": 1}, {"us": 2}, "eager"))

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ),
            mock.patch.dict(sys.modules, {"quettabench.probes.gemm": mock.Mock(main=main)}),
            mock.patch.object(runner.launcher, "idle_gpus", return_value="0"),
        ):
            runner.run_probe(probe_cfg("gemm"), Path(td))
            self.assertEqual(json.loads(Path(td, "rows.jsonl").read_text())["table"], "gemm/A.csv")
            self.assertTrue(Path(td, "run.json").is_file())

    def test_each_invocation_gets_its_own_run_dir(self):
        with tempfile.TemporaryDirectory() as td:
            argv = ["probe", "--gpu-label", "H100", "--out", td]
            for i, fails in enumerate((False, True)):
                with mock.patch.object(sys, "argv", argv), contextlib.suppress(RuntimeError):
                    run_recorded(
                        mock.Mock(side_effect=RuntimeError("x") if fails else measures),
                        "gemm",
                        now=NOW + timedelta(seconds=i),
                    )
            docs = {
                p.parent.name: json.loads(p.read_text())["run_status"]["status"] for p in Path(td).rglob("run.json")
            }
        self.assertEqual(docs, {RUN: "ok", run_id(NOW + timedelta(seconds=1)): "failed"})

    def test_a_run_dir_that_already_exists_is_refused(self):
        for argv, kw, made in (
            (["--gpu-label", "H100", "--out", "<TD>"], {}, f"gemm/{RUN}"),
            (
                ["--out-raw", "<TD>/h100/raw.jsonl.gz"],
                {"name": "serving_decode_grid", "file_flag": "--out-raw"},
                "h100",
            ),
        ):
            with self.subTest(made), tempfile.TemporaryDirectory() as td:
                (Path(td) / made).mkdir(parents=True)
                (Path(td) / made / "notes.txt").write_text("mine\n")
                main = mock.Mock()
                with (
                    mock.patch.object(sys, "argv", ["probe", *(a.replace("<TD>", td) for a in argv)]),
                    self.assertRaisesRegex(SystemExit, "already exists"),
                ):
                    run_recorded(main, kw.get("name", "gemm"), now=NOW, file_flag=kw.get("file_flag"))
                main.assert_not_called()
                self.assertEqual(sorted(p.name for p in (Path(td) / made).iterdir()), ["notes.txt"])

    def test_the_run_writer_can_refuse_an_existing_dir(self):
        cfg = Config(EngineCfg(), WorkloadCfg(), ModeCfg(), HardwareCfg(), run_name="x")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileExistsError):
                RunWriter(td, cfg, exclusive=True)
            RunWriter(Path(td, "new"), cfg, exclusive=True).discard()

    def test_a_run_id_is_a_timestamp_not_a_path(self):
        for bad in ("../x", "/tmp", "a"):
            a = argparse.Namespace(out_dir="r", gpu_label="H100", run_id=bad)
            with self.subTest(bad), self.assertRaisesRegex(SystemExit, "not a run id"):
                out_root(a, "gemm")


@pytest.mark.parametrize("name", ["chunked_prefill_attn", "flash_attn", "gemm", "moe", "reparallel"])
def test_a_probe_run_writes_only_the_rows_it_measured(name):
    source = (PROBES / f"{name}.py").read_text()
    assert "prior_table" not in source, name
    assert "prior" not in ast.dump(ast.parse(source)).lower(), name
    assert not hasattr(probes_base, "prior_table")


def probe_modules():
    return sorted(p.stem for p in PROBES.glob("*.py") if not p.stem.startswith("_") and p.stem != "base")


def main_def(name):
    tree = ast.parse((PROBES / f"{name}.py").read_text())
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")


def probe_cfg(name):
    return Config(
        EngineCfg(),
        WorkloadCfg(),
        ModeCfg(mode="probe", probe=name, probe_args="--gpu A"),
        HardwareCfg(),
        run_name=f"p-{name}",
    )


@pytest.mark.parametrize("name", probe_modules())
def test_probe_main_takes_argv_and_run_mode_decides(name):
    fn = main_def(name)
    assert [a.arg for a in fn.args.args] == ["argv"], name
    assert len(fn.args.defaults) == 1 and fn.args.defaults[0].value is None, name
    source = (PROBES / f"{name}.py").read_text()
    with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ):
        fake = mock.Mock(main=mock.Mock(side_effect=measures))
        with mock.patch.dict(sys.modules, {f"quettabench.probes.{name}": fake}):
            if "init_process_group" in source or "init_distributed_environment" in source:
                with pytest.raises(ConfigError, match="torchrun"):
                    runner.run_probe(probe_cfg(name), Path(td))
            elif "add_output_args(ap)" not in source:
                with pytest.raises(ConfigError, match="just probe"):
                    runner.run_probe(probe_cfg(name), Path(td))
            else:
                runner.run_probe(probe_cfg(name), Path(td))
                fake.main.assert_called_once_with(["--gpu", "A", "--out", td])
                return
        fake.main.assert_not_called()
        assert not (Path(td) / "run.json").exists()


class LaunchVllm(unittest.TestCase):
    def test_server_goes_through_the_adapter_and_launcher(self):
        # By name: other tests re-import quettabench.engines.launcher.
        with mock.patch("quettabench.engines.launcher.start") as start:
            launch_vllm(
                Path("/r/serving_stage_split"),
                "/w/llama",
                port=8794,
                max_model_len=32768,
                prefix_caching=True,
                timeout_s=420,
                vllm_flags={"served_model_name": "llama", "api_key": "test", "no_enable_log_requests": True},
            )
        spec, run_dir = start.call_args.args
        self.assertEqual((run_dir, start.call_args.kwargs), (Path("/r/serving_stage_split"), {"timeout_s": 420}))
        argv = list(spec.server_argv)
        self.assertEqual((Path(argv[0]).name, argv[1:3]), ("vllm", ["serve", "/w/llama"]))
        for flag in ("--enable-prefix-caching", "--served-model-name", "--no-enable-log-requests"):
            self.assertIn(flag, argv)
        self.assertNotIn("--api-key", argv)
        self.assertEqual(spec.env["VLLM_API_KEY"], "test")
        self.assertEqual(argv[argv.index("--port") + 1], "8794")

    def test_a_run_probe_launches_with_the_runs_hardware(self):
        cfg = dataclasses.replace(
            probe_cfg("serving_stage_split"), hardware=HardwareCfg(provision={"py": "/venv/bin/python"})
        )
        with mock.patch("quettabench.engines.launcher.start") as start:
            with probes_base.run_config(cfg):
                launch_vllm(Path("/r/x"), "/w", port=1, max_model_len=8, prefix_caching=False)
            launch_vllm(Path("/r/x"), "/w", port=1, max_model_len=8, prefix_caching=False)
        ran, after = (call.args[0].server_argv[0] for call in start.call_args_list)
        self.assertEqual(ran, "/venv/bin/vllm")
        self.assertEqual(after, str(Path(sys.executable).with_name("vllm")))

    def test_each_live_probe_launch_is_pinned(self):
        from quettabench.probes import serving_decode_grid, serving_stage_split

        def launched(fn):
            with mock.patch("quettabench.engines.launcher.start") as start:
                start.return_value = mock.Mock(results_dir=Path(td))
                fn()
            spec = start.call_args.args[0]
            return [Path(spec.server_argv[0]).name, *spec.server_argv[1:]], dict(spec.env)

        common = [
            "--tensor-parallel-size",
            "1",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "32768",
            "--gpu-memory-utilization",
            "0.9",
        ]
        tail = [
            "--enable-chunked-prefill",
            "--trust-remote-code",
            "--enable-prompt-tokens-details",
            "--served-model-name",
            "llama",
            "--host",
            "127.0.0.1",
        ]
        env = {"VLLM_SERVER_DEV_MODE": "1", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"}
        with tempfile.TemporaryDirectory() as td:
            Path(td, "server.log").write_text("")
            split = launched(lambda: serving_stage_split.launch_server("/w", 8794, 0.9, 32768, "k", "sha256", Path(td)))
            grid = launched(
                lambda: serving_decode_grid.launch_server("/w", 8795, 0.9, 32768, "k", Path(td), 1, 256, 8192)
            )
        self.assertEqual(
            split,
            (
                [
                    "vllm",
                    "serve",
                    "/w",
                    "--port",
                    "8794",
                    *common,
                    "--enable-prefix-caching",
                    *tail,
                    "--no-enable-log-requests",
                    "--prefix-caching-hash-algo",
                    "sha256",
                ],
                {**env, "VLLM_API_KEY": "k"},
            ),
        )
        self.assertEqual(
            grid,
            (
                [
                    "vllm",
                    "serve",
                    "/w",
                    "--port",
                    "8795",
                    *common,
                    "--no-enable-prefix-caching",
                    "--max-num-seqs",
                    "256",
                    "--max-num-batched-tokens",
                    "8192",
                    *tail,
                    "--no-enable-log-requests",
                ],
                {**env, "VLLM_API_KEY": "k"},
            ),
        )

    def test_no_probe_starts_a_process(self):
        for path in sorted(PROBES.glob("*.py")):
            calls = {
                f"{n.func.value.id}.{n.func.attr}"
                for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
            }
            self.assertFalse(
                calls
                & {"subprocess.Popen", "launcher.start"} - ({"launcher.start"} if path.name == "base.py" else set()),
                path.name,
            )


def stage_split_ttft(frames):
    from quettabench.probes import serving_stage_split as sss

    clock = [0.0]
    session = probe_session(lambda *a, **kw: helpers.TimedStream(clock, frames))
    with mock.patch.object(sss.time, "perf_counter", lambda: clock[0]):
        return asyncio.run(sss.ttft_once(session, "http://stub", "m", "hi"))["ttft_ms"]


def test_stage_split_ttft_is_the_first_chunk_with_output_not_the_role_chunk():
    assert stage_split_ttft(helpers.CHAT_ROLE_THEN_OUTPUT) == pytest.approx(300.0)
    assert stage_split_ttft(helpers.CHAT_ROLE_THEN_OUTPUT[:1]) is None


def test_stage_split_writes_each_cell_before_the_next_is_measured(tmp_path):
    """A sweep cut short keeps the cells it finished; the failure still fails the recorded run, which export skips."""
    from quettabench.export import quettasim
    from quettabench.probes import serving_stage_split as sss

    out = tmp_path / "split" / "serving_stage_split_H200.csv"
    first = dict.fromkeys(sss._CSV_FIELDS) | {"new": 8, "cached": 0, "n": 1, "ttft_ms": 12.34567}
    on_disk = []

    async def measure(session, base_url, model, cached, new, trials):
        if new == 8:
            return first
        on_disk.append(out.read_bytes())
        raise RuntimeError("cut short")

    argv = ["probe", "--no-launch", "--news", "8,128", "--cacheds", "0", "--out", str(out)]
    with (
        mock.patch.object(sss, "histogram_sums", return_value={}),
        mock.patch.object(sss, "measure", measure),
        mock.patch.object(sys, "argv", argv),
        contextlib.redirect_stdout(io.StringIO()),
        pytest.raises(RuntimeError, match="cut short"),
    ):
        run_recorded(sss.main, "serving_stage_split", file_flag="--out", now=NOW)
    assert on_disk == [(",".join(sss._CSV_FIELDS) + "\r\n8,0,1,,12.346,,,,,,\r\n").encode()]
    assert json.loads((out.parent / "run.json").read_text())["run_status"]["status"] == "failed"
    assert quettasim.files(tmp_path, "serving_stage_split_*.csv") == []


@pytest.mark.parametrize("missing_index", [0, 1, None])
def test_stage_complete_cell_or_refusal(monkeypatch, missing_index):
    clock = [0.0]
    role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
    text = {"choices": [{"delta": {"content": "hello"}}]}
    responses = []
    for i in (-1, 0, 1):
        base = float(i + 1)
        frames = [(base + 0.03, role)]
        if i != missing_index:
            frames.append((base + 0.30, text))
        frames.append((base + 1, None))
        responses.append(frames)
    streams = iter(responses)
    session = probe_session(lambda *a, **kw: Reply(clock, next(streams)))
    monkeypatch.setattr(stage, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(stage, "histogram_sums", lambda *args: {k: 0.0 for k in stage._PROM_METRICS})
    if missing_index is None:
        row = asyncio.run(stage.measure(session, "http://stub", "m", 0, 4, 2))
        assert (row["n"], row["ttft_ms"], row["frontend_residual_ms"]) == pytest.approx((2, 300.0, 300.0))
    else:
        with pytest.raises((RuntimeError, ValueError)):
            asyncio.run(stage.measure(session, "http://stub", "m", 0, 4, 2))


def stage_cell(scrapes):
    """measure() over three replies with output, one unscored and two scored, reading these scrapes in turn."""
    clock = [0.0]
    session = probe_session(lambda *a, **kw: helpers.TimedStream(clock, helpers.CHAT_ROLE_THEN_OUTPUT))
    sums = iter(scrapes)
    with (
        mock.patch.object(stage, "time", SimpleNamespace(perf_counter=lambda: clock[0])),
        mock.patch.object(stage, "histogram_sums", lambda base_url: next(sums)),
    ):
        return asyncio.run(stage.measure(session, "http://stub", "m", 0, 4, 2))


def test_stage_split_residual_is_the_median_of_each_trials_residual():
    # Warmup, then three scored trials (client TTFT, server queue, server prefill in ms), 10 ms of frontend on each.
    # The medians' difference would read 420 - 400 - 400 = -380 ms.
    trials = [(100, 40, 50), (420, 400, 10), (420, 10, 400), (810, 400, 400)]
    total = dict.fromkeys(stage._PROM_METRICS, 0.0)
    scrapes = []
    for ttft, queue, prefill in trials:
        scrapes.append(dict(total))
        total["queue_span_s"] += queue / 1000
        total["prefill_span_s"] += prefill / 1000
        total["ttft_s"] += ttft / 1000
        total["e2e_s"] += ttft / 1000
        scrapes.append(dict(total))
    replies = [{"ttft_ms": ttft, "client_connect_ms": 0.0, "prompt_tokens": 8} for ttft, _, _ in trials]
    with (
        mock.patch.object(stage, "ttft_once", side_effect=replies),
        mock.patch.object(stage, "histogram_sums", side_effect=scrapes),
    ):
        row = asyncio.run(stage.measure(None, "http://stub", "m", 0, 8, 3))
    assert (row["ttft_ms"], row["queue_span_ms"], row["prefill_span_ms"]) == pytest.approx((420.0, 400.0, 400.0))
    assert row["frontend_residual_ms"] == pytest.approx(10.0)


def test_stage_split_refuses_a_cell_whose_trials_lack_a_figure_the_others_have():
    """A scrape that failed in one trial would leave its medians over fewer requests than the TTFT's."""
    full = dict.fromkeys(stage._PROM_METRICS, 0.0)
    with pytest.raises(RuntimeError, match="no queue_span_ms in 1 of 2 scored trials"):
        stage_cell([full] * 5 + [dict.fromkeys(full)])
    # A metric the server never exports leaves its column blank.
    row = stage_cell([full | {"prefill_span_s": None}] * 6)
    assert (row["queue_span_ms"], row["prefill_span_ms"], row["frontend_residual_ms"]) == (0.0, None, None)


class StageSplitKey(unittest.TestCase):
    def test_requests_carry_the_api_key(self):
        from quettabench.probes import serving_stage_split as sss

        class Stop(Exception):
            pass

        made = []

        class Session:
            def __init__(self, **kw):
                made.append(kw)

            async def __aenter__(self):
                raise Stop

            async def __aexit__(self, *exc):
                return False

        with mock.patch.object(sss.aiohttp, "ClientSession", Session), self.assertRaises(Stop):
            sss.asyncio.run(sss.run_sweep("http://h:1", "llama", [8], [0], 1, "/dev/null", api_key="sk-live"))
        self.assertEqual(made[0]["headers"], {"Authorization": "Bearer sk-live"})
        self.assertNotIn("Bearer test", (PROBES / "serving_stage_split.py").read_text())

    def test_histogram_sums_read_the_shared_scrape(self):
        from quettabench.probes import serving_stage_split as sss

        text = (
            'vllm:e2e_request_latency_seconds_sum{engine="0",model_name="m"} 1.5\n'
            'vllm:e2e_request_latency_seconds_sum{engine="1",model_name="m"} 0.5\n'
            'vllm:e2e_request_latency_seconds_count{engine="0",model_name="m"} 3\n'
        )
        with mock.patch.object(sss, "scrape_metrics", return_value=parse_prometheus(text)) as scrape:
            sums = sss.histogram_sums("http://h:1")
        scrape.assert_called_once_with("http://h:1")
        self.assertEqual(sums["e2e_s"], 2.0)
        self.assertIsNone(sums["prefill_span_s"])
        with mock.patch.object(sss, "scrape_metrics", side_effect=OSError("refused")):
            self.assertEqual(set(sss.histogram_sums("http://h:1").values()), {None})

    def test_the_nsys_command_takes_the_key_from_the_env(self):
        from quettabench.probes import serving_stage_split as sss

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sss.main(["--model", "/w", "--emit-nsys-cmd", "--api-key", "sk-live", "--out", "x.csv"])
        self.assertNotIn("sk-live", out.getvalue())
        self.assertIn("VLLM_API_KEY", out.getvalue())

    def test_out_is_required_so_the_run_is_recorded(self):
        from quettabench.probes import serving_stage_split as sss

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            sss.main(["--model", "/w", "--no-launch"])
        self.assertEqual(stop.exception.code, 2)
        self.assertNotIn("H100", (PROBES / "serving_stage_split.py").read_text().split("def main")[1])


def import_without_torch(name):
    fake = types.ModuleType("torch")
    fake.nn = types.ModuleType("torch.nn")
    fake.nn.functional = types.ModuleType("torch.nn.functional")
    fake.bfloat16 = "bfloat16"
    fake.cuda = types.SimpleNamespace(is_available=lambda: True)
    fake.version = types.SimpleNamespace(hip=None)
    with mock.patch.dict(sys.modules, {"torch": fake, "torch.nn": fake.nn, "torch.nn.functional": fake.nn.functional}):
        sys.modules.pop(f"quettabench.probes.{name}", None)
        return importlib.import_module(f"quettabench.probes.{name}")


def test_gemm_ncu_reads_kernels_through_the_shared_parser():
    gemm = import_without_torch("gemm")
    launches = [
        ("distribution_elementwise_kernel", 1.0),
        ("nvjet_tst_64x8", 5.0),
        ("ampere_bf16_s16816gemm", 4.0),
        ("at::fill", 0.5),
    ]
    with mock.patch.object(gemm._timing, "ncu_kernel_durations", return_value=launches) as durs:
        assert gemm.ncu_gemm_min_us(1, 4096, 4096, "/opt/ncu") == 4.0
    assert durs.call_args.args[1] == "/opt/ncu"
    with mock.patch.object(gemm._timing, "ncu_kernel_durations", return_value=[("at::fill", 1.0)]):
        assert gemm.ncu_gemm_min_us(1, 4096, 4096, "/opt/ncu") is None
    assert "Metric Value" not in (PROBES / "gemm.py").read_text()


def test_gemm_rotates_enough_weights_to_span_twice_l2():
    gemm = import_without_torch("gemm")
    with mock.patch.object(gemm._timing, "l2_bytes", return_value=128 << 20):
        assert gemm.weight_copies(32 << 20) == 8
        assert gemm.weight_copies(112 << 20) == 3
        assert gemm.weight_copies(1 << 30) == 1
    with mock.patch.object(gemm._timing, "l2_bytes", return_value=0):
        assert gemm.weight_copies(32 << 20) == 1
    seen = []
    run = gemm.rotating(seen.append, ["w0", "w1", "w2"])
    for _ in range(4):
        run()
    assert seen == ["w0", "w1", "w2", "w0"]


def import_torchrun_probe(name, package="probes"):
    """A torchrun probe imported against a fake torch and torch.distributed; returns it and the fake dist."""
    # Loaded first: patch.dict drops what was imported under it, and numpy's C extension cannot load twice.
    importlib.import_module("numpy")
    torch = mock.MagicMock(name="torch")
    torch.empty.return_value.data_ptr.return_value = 4096
    fakes = {"torch": torch, "torch.distributed": torch.distributed, "torch.nn": torch.nn}
    with mock.patch.dict(sys.modules, fakes):
        sys.modules.pop(f"quettabench.{package}.{name}", None)
        return importlib.import_module(f"quettabench.{package}.{name}"), torch.distributed


@contextlib.contextmanager
def recorded_rows(probe, rank=0, world=2):
    """Runs as rank of world with the device layer faked; yields the ProbeRows the probe emits, in order. Taken at
    the probe's own emit, since a test that re-imports probes.base leaves the probe bound to another copy."""
    rows: list = []
    env = {"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank)}
    with (
        mock.patch.dict(os.environ, env),
        mock.patch.object(probe, "emit", side_effect=rows.append),
        mock.patch.object(probe._timing, "backend", return_value="cuda"),
        mock.patch.object(probe._timing, "device", return_value="cuda"),
        mock.patch.object(probe._timing, "device_count", return_value=world),
        mock.patch.object(probe._timing, "set_device"),
        mock.patch.object(probe._timing, "sync"),
        mock.patch.object(probe._timing, "empty_cache"),
    ):
        yield rows


def test_collective_records_each_point_as_it_is_timed_so_a_crash_keeps_them():
    collective, dist = import_torchrun_probe("collective")
    dist.get_rank.return_value, dist.get_world_size.return_value = 0, 2
    with (
        recorded_rows(collective) as rows,
        mock.patch.object(collective, "_time_op", side_effect=[1e-6, 2e-6, KeyboardInterrupt]),
        pytest.raises(KeyboardInterrupt),
    ):
        collective.main(["--gpu-label", "H100", "--hidden", "4096", "--layers", "32", "--ops", "all_reduce"])
    assert [(r.table, r.key["bytes"], r.value["latency_us"]) for r in rows] == [
        ("collectives/H100_tp2.csv", 2048, 1.0),
        ("collectives/H100_tp2.csv", 4096, 2.0),
    ]


def test_vllm_allreduce_records_each_point_as_it_is_timed_so_a_crash_keeps_them():
    probe, _ = import_torchrun_probe("vllm_allreduce")
    vllm = {name: mock.MagicMock() for name in ("vllm", "vllm.config", "vllm.distributed")}
    with (
        mock.patch.dict(sys.modules, vllm),
        recorded_rows(probe) as rows,
        mock.patch.object(probe, "_time", side_effect=[3.0, 4.0, 5.0, 6.0, KeyboardInterrupt]),
        pytest.raises(KeyboardInterrupt),
    ):
        probe.main(["--gpu-label", "H100"])
    assert [(r.table, r.key["bytes"]) for r in rows] == [
        ("collectives/H100_tp2.csv", 4096),
        ("collectives/H100_tp2_nccl_vs_vllm.csv", 4096),
        ("collectives/H100_tp2.csv", 8192),
        ("collectives/H100_tp2_nccl_vs_vllm.csv", 8192),
    ]
    assert rows[1].value == {"vllm_us": 3.0, "nccl_us": 4.0}


def test_reparallel_records_each_row_as_it_is_measured_so_a_crash_keeps_them():
    probe, _ = import_torchrun_probe("reparallel")
    with (
        recorded_rows(probe) as rows,
        mock.patch.object(probe, "_time_ms", side_effect=[1.0, 2.0, KeyboardInterrupt]),
        pytest.raises(KeyboardInterrupt),
    ):
        probe.main(["--gpu-label", "H100", "--switches", "2:1", "--weights-gb", "1", "2", "3"])
    assert [(r.table, r.key["total_weight_gb"], r.value["comm_ms"]) for r in rows] == [
        ("reparallel/H100_reshard.csv", "1.0", "1.0"),
        ("reparallel/H100_reshard.csv", "2.0", "2.0"),
    ]
    assert rows[0].value["bytes_inter_per_gpu"] == "0"


def test_kv_transfer_hands_each_row_to_rank_0_as_it_is_measured_so_a_crash_keeps_them():
    cells = ["--kv-heads-per-rank", "1", "--layouts", "contig", "--tokens", "16", "1024", "4096", "--iters", "1"]
    layers = 94
    # Rank 1 measures and hands over each row in cell order.
    probe, dist = import_torchrun_probe("kv_transfer", "profiling")
    handed: list = []

    def as_rank_1(objs, src=0, **kw):
        if src == 0:
            objs[0] = ("meta", [4096] * layers, 0)
        else:
            handed.append(objs[0])

    dist.broadcast_object_list.side_effect = as_rank_1
    nixl = {"nixl": mock.MagicMock(), "nixl._api": mock.MagicMock()}
    with (
        mock.patch.dict(sys.modules, nixl),
        recorded_rows(probe, rank=1) as rank_1_rows,
        mock.patch.object(probe.signal, "signal"),
    ):
        probe.main(["--gpu-label", "H100", *cells])
    assert rank_1_rows == []
    assert [(r["layout"], r["tokens"], r["n_descs"]) for r in handed] == [
        ("contig", 16, layers),
        ("contig", 1024, 64 * layers),
        ("contig", 4096, 256 * layers),
    ]
    # Rank 0 records each row it is handed, before the next cell runs.
    probe, dist = import_torchrun_probe("kv_transfer", "profiling")
    sent = iter([handed[0], handed[1], KeyboardInterrupt])

    def as_rank_0(objs, src=0, **kw):
        if src == 1:
            row = next(sent)
            if row is KeyboardInterrupt:
                raise KeyboardInterrupt
            objs[0] = row

    dist.broadcast_object_list.side_effect = as_rank_0
    with (
        mock.patch.dict(sys.modules, nixl),
        recorded_rows(probe, rank=0) as rows,
        mock.patch.object(probe.signal, "signal"),
        pytest.raises(KeyboardInterrupt),
    ):
        probe.main(["--gpu-label", "H100", *cells])
    assert [(r.table, r.key["tokens"]) for r in rows] == [
        ("kv_transfer/H100_nixl.csv", 16),
        ("kv_transfer/H100_nixl.csv", 1024),
    ]


def test_moe_records_each_point_as_it_is_timed_so_a_crash_keeps_them():
    moe = import_without_torch("moe")
    argv = ["--gpu-label", "H100", "--geometries", "qwen3-30b-a3b", "--tp", "1", "--tokens", "1,2,4"]
    with (
        recorded_rows(moe) as rows,
        mock.patch.object(moe, "torch", mock.MagicMock()),
        mock.patch.object(moe, "_fused_experts", return_value=(mock.Mock(), mock.MagicMock())),
        mock.patch.object(moe, "_time", side_effect=[5.0, 6.0, KeyboardInterrupt]),
        mock.patch.object(moe._timing, "device_name", return_value="H100"),
        pytest.raises(KeyboardInterrupt),
    ):
        moe.main([*argv, "--skip-routing", "--max-mem-gb", "1000"])
    assert [(r.key["tokens"], r.value["latency_us"]) for r in rows] == [(1, 5.0), (2, 6.0)]


def test_moe_rotates_routings():
    moe = import_without_torch("moe")
    seen = []
    run = moe._rotate(lambda tw, tid: seen.append((tw, tid)), [("w0", "t0"), ("w1", "t1")])
    for _ in range(3):
        run()
    assert seen == [("w0", "t0"), ("w1", "t1"), ("w0", "t0")]


def test_moe_routing_fit_states_gb_per_s_not_bytes_per_us():
    """10 us floor plus 1 MB per 20 us is 50 GB/s."""
    moe = import_without_torch("moe")
    floor, gb_s = moe.fit_affine([(1e6, 30.0), (2e6, 50.0), (3e6, 70.0)])
    assert (round(floor, 6), round(gb_s, 6)) == (10.0, 50.0)


def test_moe_routing_records_vllm_topk_softmax_beside_the_torch_topk_quettasim_reads():
    moe = import_without_torch("moe")
    times = iter(range(1, 10_000))
    torch = mock.MagicMock()
    torch.randn.side_effect = lambda *shape, **kw: mock.Mock(numel=lambda: shape[0] * shape[1], shape=shape)
    with (
        mock.patch.object(moe, "torch", torch),
        mock.patch.object(moe, "_time", side_effect=lambda fn: float(next(times))),
        mock.patch.object(moe, "topk_softmax_call", return_value=lambda: None),
        mock.patch.object(moe, "vllm_version", return_value="0.31.0"),
    ):
        out = moe.sweep_routing("cpu")
    assert out["moe_topk"] == out["torch_topk"] and "not vLLM" in out["moe_topk"]["measures"]
    assert out["vllm_topk_softmax"]["vllm_version"] == "0.31.0"
    assert (out["vllm_topk_softmax"]["n_experts"], out["vllm_topk_softmax"]["top_k"]) == (128, 8)
    assert out["vllm_topk_softmax"]["rows"] == [32, 262144]
    with (
        mock.patch.object(moe, "_time", return_value=1.0),
        mock.patch.object(moe, "topk_softmax_call", side_effect=ImportError("no vllm")),
    ):
        skipped = moe.sweep_routing("cpu")["vllm_topk_softmax"]
    assert skipped["skipped"] == "ImportError: no vllm" and "floor_us" not in skipped


def test_ncu_without_counter_access_raises_its_error():
    timing = import_without_torch("gemm")._timing
    denied = (
        "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters\n"
    )
    with mock.patch.object(timing.subprocess, "run", return_value=mock.Mock(stdout=denied)):
        with pytest.raises(RuntimeError, match="ERR_NVGPUCTRPERM"):
            timing.ncu_kernel_durations("pass", "ncu")


NCU_HEADER = (
    '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size",'
    '"Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"'
)


def ncu_csv(*rows):
    """ncu --csv output: a banner line, the header, then one row per (launch, metric)."""
    body = [
        f'"{launch}","1","python3","localhost","{kernel}","1","7","(128, 1, 1)","(4, 1, 1)","0","12.0",'
        f'"Command line profiler metrics","{metric}","{unit}","{value}"'
        for launch, kernel, metric, unit, value in rows
    ]
    return "\n".join(["==PROF== Disconnected from process 1", NCU_HEADER, *body]) + "\n"


def test_ncu_metrics_group_by_launch_and_scale_every_time_unit_to_us():
    timing = import_without_torch("_timing")
    out = ncu_csv(
        (0, "flash_fwd_kernel", "gpu__time_duration.sum", "nsecond", "4,256"),
        (0, "flash_fwd_kernel", "sm__inst_executed_pipe_xu.sum", "inst", "1,024"),
        (0, "flash_fwd_kernel", "sm__warps_active.avg.pct_of_peak_sustained_active", "%", "41.5"),
        (1, "flash_fwd_combine", "gpu__time_duration.sum", "usecond", "2.5"),
        (1, "flash_fwd_combine", "sm__inst_executed_pipe_xu.sum", "inst", "8"),
        (2, "prefill_kernel", "gpu__time_duration.sum", "msecond", "1.25"),
        (2, "prefill_kernel", "launch__grid_size", "", "4"),
    )
    metrics = (
        "gpu__time_duration.sum",
        "sm__inst_executed_pipe_xu.sum",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
    )
    with mock.patch.object(timing.subprocess, "run", return_value=mock.Mock(stdout=out)) as run:
        launches = timing.ncu_kernel_metrics("pass", "ncu", metrics)
        durations = timing.ncu_kernel_durations("pass", "ncu")
    assert run.call_args_list[0].args[0][3] == ",".join(metrics)
    assert launches == [
        ("flash_fwd_kernel", {metrics[0]: 4.256, metrics[1]: 1024.0, metrics[2]: 41.5}),
        ("flash_fwd_combine", {metrics[0]: 2.5, metrics[1]: 8.0}),
        ("prefill_kernel", {metrics[0]: 1250.0}),
    ]
    assert durations == [("flash_fwd_kernel", 4.256), ("flash_fwd_combine", 2.5), ("prefill_kernel", 1250.0)]


def test_ncu_metric_names_reads_the_base_names_query_metrics_lists():
    timing = import_without_torch("_timing")
    listing = "\n".join(
        [
            "Device NVIDIA RTX PRO 6000 Blackwell Server Edition (GB202)",
            "------------------------------------- -------------------------------------",
            "Metric Name                           Metric Description",
            "------------------------------------- -------------------------------------",
            "dram__throughput                      DRAM throughput",
            "sm__inst_executed_pipe_xu             # of warp instructions executed by xu pipe",
            "sm__warps_active                      cumulative # of warps in flight",
        ]
    )
    with mock.patch.object(timing.subprocess, "run", return_value=mock.Mock(stdout=listing)):
        names = timing.ncu_metric_names("ncu")
    assert names == {"dram__throughput", "sm__inst_executed_pipe_xu", "sm__warps_active"}


@contextlib.contextmanager
def softmax_without_gpu():
    """The softmax probe over a mock torch and a vLLM with only its flash interface (no _custom_ops)."""
    torch = mock.MagicMock(name="torch")
    torch.version.hip = None
    interface = types.ModuleType("vllm.vllm_flash_attn.flash_attn_interface")
    interface.flash_attn_varlen_func = mock.Mock(name="flash_attn_varlen_func")
    interface.is_fa_version_supported = lambda version: True
    fakes = {
        "torch": torch,
        "vllm": types.ModuleType("vllm"),
        "vllm.vllm_flash_attn": types.ModuleType("vllm.vllm_flash_attn"),
        "vllm.vllm_flash_attn.flash_attn_interface": interface,
    }
    with mock.patch.dict(sys.modules, fakes):
        for name in ("softmax", "flash_attn", "_timing"):
            sys.modules.pop(f"quettabench.probes.{name}", None)
        yield importlib.import_module("quettabench.probes.softmax")


def test_flash_prefill_reports_the_mean_of_its_timed_calls_beside_the_median():
    a = argparse.Namespace(
        gpu_label="H100", n_heads=32, n_kv_heads=8, head_dim=128, layers=32, fa_version=3, ncu=False, graph=False
    )
    with softmax_without_gpu():
        flash = importlib.import_module("quettabench.probes.flash_attn")
        # One call of 31 ms among 1 ms ones: the median stays 1 ms, the mean is 2 ms.
        calls_ms = [1.0] * (flash.REPS - 1) + [31.0]
        with (
            mock.patch.object(flash._timing, "time_once_ms", side_effect=calls_ms),
            mock.patch.object(flash._timing, "sync"),
            mock.patch.object(flash._timing, "empty_cache"),
        ):
            row = flash.FlashAttnProbe(a).prefill(1024)
    assert (row.value["flash_ms_median"], row.value["flash_ms_mean"]) == (1.0, 2.0)
    assert row.value["flash_full_model_ms"] == 32.0


@pytest.mark.parametrize("timing", ["eager", "graph", "ncu"])
def test_flash_decode_rows_record_the_causal_flag_the_kernel_ran_with(timing):
    a = argparse.Namespace(
        gpu_label="H100", n_heads=4, n_kv_heads=2, head_dim=16, layers=2, fa_version=3, ncu_bin="ncu"
    )
    a.ncu, a.graph = timing == "ncu", timing == "graph"

    def timed(fn):
        fn()
        return 1.0

    def ncu_child(inner, ncu_bin):
        exec(inner, {})  # the code ncu would run, against the stand-in kernel
        return 1.0

    with softmax_without_gpu():
        flash = importlib.import_module("quettabench.probes.flash_attn")
        with (
            mock.patch.object(flash, "time_call", timed),
            mock.patch.object(flash, "graph_median_us", timed),
            mock.patch.object(flash, "_ncu_us", ncu_child),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            row = flash.FlashAttnProbe(a).decode(16, 1)
        kernel_causal = flash.flash_attn_varlen_func.call_args.kwargs["causal"]
    assert row.key["causal"] is kernel_causal is True


def softmax_args(**over):
    args = dict(gpu_label="RTX", tables=["standalone", "attention_split"], n_heads=32, n_kv_heads=8, head_dim=128)
    args |= dict(head_config="tp1", fa_version=2, max_mem_gb=40.0, kv_axis=None, batch_axis=None)
    return argparse.Namespace(**{**args, **over})


def test_softmax_standalone_grid_has_sampler_and_routing_rows_in_both_dtypes():
    with softmax_without_gpu() as softmax:
        points = list(softmax.standalone_points())
    sampler = {(p[4], p[5]) for p in points if p[1] == "sampler"}
    assert sampler == {(b, v) for b in (1, 8, 32, 128, 256, 512) for v in (32000, 128256, 151936, 262144)}
    routing = [p for p in points if p[1] == "routing"]
    assert {p[5] for p in routing} == {8, 64, 128, 256}
    assert {(p[2], p[6]) for p in routing if p[5] == 8} == {("torch.softmax", None), ("vllm.topk_softmax", 2)}
    assert {p[3] for p in routing if p[4] >= 1024} == {"prefill"}
    assert {p[7] for p in points} == {"bfloat16", "float32"}
    assert len(points) == 4 * 6 * 2 + 4 * 9 * 2 * 2


def test_softmax_attention_grid_takes_flash_attn_axes_under_the_memory_cap():
    with softmax_without_gpu() as softmax:
        from quettabench.probes import flash_attn

        a = softmax_args(kv_axis="1024,4096", batch_axis="1,8", max_mem_gb=5.0)
        points = list(softmax.attention_points(a, "attention_split"))
        whole = list(softmax.attention_points(softmax_args(), "attention_split"))
        seqs = flash_attn.SEQ_AXIS
    decode = [(kv, b) for _, phase, kv, b in points if phase == "decode"]
    assert decode == [(1024, 1), (1024, 8), (4096, 1), (4096, 8)]
    # 8192 tokens of prefill hold 8.6 GB of scores and probabilities at 32 heads, over the 5 GB cap.
    assert [n for _, phase, n, _ in points if phase == "prefill"] == [s for s in seqs if s <= 4096]
    assert {p[1] for p in whole} == {"decode", "prefill"} and all(p[0] == "attention_split" for p in whole)


def test_softmax_split_row_shares_its_unfused_time_and_compares_the_fused_kernel():
    times = {"qk": 30.0, "softmax": 10.0, "pv": 60.0, "fused": 25.0}
    with softmax_without_gpu() as softmax:
        probe = softmax.SoftmaxProbe(softmax_args())
        probe.split_calls = lambda phase, n, batch: tuple(times)
        timer = mock.Mock(side_effect=times.get)
        with mock.patch.object(softmax, "graph_median_us", timer), mock.patch.object(softmax, "time_call", timer):
            decode = probe.run_point(("attention_split", "decode", 4096, 8))
            prefill = probe.run_point(("attention_split", "prefill", 2048, 1))
    assert decode.value == {
        "qk_us": 30.0,
        "softmax_us": 10.0,
        "pv_us": 60.0,
        "unfused_us": 100.0,
        "softmax_share_pct": 10.0,
        "fused_us": 25.0,
        "fused_over_unfused": 0.25,
    }
    assert (decode.timing, prefill.timing) == ("graph_replay", "eager")
    assert decode.table == "softmax/RTX_attention_split.csv"
    assert (decode.key["q_len"], decode.key["kv_len"], decode.key["batch"]) == (1, 4096, 8)
    assert (prefill.key["q_len"], prefill.key["kv_len"], prefill.key["causal"]) == (2048, 2048, False)


def test_softmax_standalone_row_states_bytes_and_gb_per_s_in_its_units():
    with softmax_without_gpu() as softmax:
        probe = softmax.SoftmaxProbe(softmax_args())
        with (
            mock.patch.object(softmax, "time_call", return_value=50.0),
            mock.patch.object(softmax, "graph_median_us", return_value=4.0),
        ):
            sampler = probe.run_point(("standalone", "sampler", "torch.softmax", "decode", 8, 32000, None, "bfloat16"))
            routing = probe.run_point(("standalone", "routing", "torch.softmax", "decode", 32, 128, None, "float32"))
    # 8 x 32000 bf16 read and float32 written: 1,536,000 bytes in 50 us.
    assert sampler.value == {"latency_us": 50.0, "bytes": 1536000, "gb_per_s": 30.7}
    assert sampler.timing == "eager"
    assert sampler.key == {
        "op": "sampler",
        "impl": "torch.softmax",
        "phase": "decode",
        "rows": 8,
        "cols": 32000,
        "top_k": None,
        "in_dtype": "bfloat16",
        "out_dtype": "float32",
    }
    assert routing.timing == "graph_replay"
    assert routing.value == {"latency_us": 4.0, "bytes": 32768, "gb_per_s": 8.2}


def test_softmax_routing_row_without_vllm_records_why_it_was_skipped():
    with softmax_without_gpu() as softmax:
        probe = softmax.SoftmaxProbe(softmax_args())
        row = probe.run_point(("standalone", "routing", "vllm.topk_softmax", "prefill", 1024, 64, 8, "bfloat16"))
    assert row.key["top_k"] == 8 and row.timing == "eager"
    assert list(row.value) == ["skipped"] and row.value["skipped"].startswith("ImportError")


def fused_attention_csv():
    """Two calls of a split-kv decode (two kernels each) after a torch setup kernel, as ncu --csv prints them."""
    counts = {
        "sm__inst_executed.sum": (1000, 200),
        "sm__inst_executed_pipe_xu.sum": (100, 20),
        "sm__inst_executed_pipe_fma.sum": (300, 50),
        "sm__inst_executed_pipe_alu.sum": (200, 30),
        "sm__inst_executed_pipe_tensor.sum": (50, 0),
    }
    rows = [(0, "void at::native::distribution_elementwise_kernel", "gpu__time_duration.sum", "nsecond", "900")]
    for call, splitkv_ns in ((0, "10,000"), (1, "12,000")):
        for kernel, duration_ns, occupancy, side in (
            ("void flash::flash_fwd_splitkv_kernel", splitkv_ns, "40", 0),
            ("void flash::flash_fwd_splitkv_combine_kernel", "2,000", "10", 1),
        ):
            launch = 1 + 2 * call + side
            rows.append((launch, kernel, "gpu__time_duration.sum", "nsecond", duration_ns))
            rows.append((launch, kernel, "sm__warps_active.avg.pct_of_peak_sustained_active", "%", occupancy))
            rows += [(launch, kernel, metric, "inst", str(pair[side])) for metric, pair in counts.items()]
    return ncu_csv(*rows)


def test_softmax_pipe_mix_reads_shares_from_the_cheapest_call_of_a_captured_ncu_csv():
    with softmax_without_gpu() as softmax:
        with mock.patch.object(softmax._timing.subprocess, "run", return_value=mock.Mock(stdout=fused_attention_csv())):
            launches = softmax._timing.ncu_kernel_metrics("pass", "ncu", tuple(softmax.MIX_METRICS))
        value = softmax.pipe_mix(launches, reps=2)
        assert softmax.pipe_mix(launches[:4], reps=2) is None
    assert value == {
        "kernels_per_call": 2,
        "duration_us": 12.0,
        "inst_executed": 1200.0,
        "xu_inst": 120.0,
        "fma_inst": 350.0,
        "alu_inst": 230.0,
        "tensor_inst": 50.0,
        "achieved_occupancy_pct": 35.0,
        "xu_inst_share_pct": 10.0,
        "fma_inst_share_pct": 29.17,
        "alu_inst_share_pct": 19.17,
        "tensor_inst_share_pct": 4.17,
    }


def test_softmax_mix_keeps_the_metrics_this_ncu_lists_and_needs_the_duration():
    with softmax_without_gpu() as softmax:
        listed = {"gpu__time_duration", "sm__inst_executed", "sm__inst_executed_pipe_xu"}
        with mock.patch.object(softmax._timing, "ncu_metric_names", return_value=listed):
            kept, missing = softmax.mix_metrics("ncu")
        with (
            mock.patch.object(softmax._timing, "ncu_metric_names", return_value=set()),
            pytest.raises(SystemExit, match="does not list gpu__time_duration.sum"),
        ):
            softmax.mix_metrics("ncu")
        unverified = set(softmax.UNVERIFIED_METRICS)
    assert kept == (
        "gpu__time_duration.sum",
        "sm__inst_executed.sum",
        "sm__inst_executed_pipe_xu.sum",
        "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    )
    assert "sm__warps_active.avg.pct_of_peak_sustained_active" in missing and not set(kept) & set(missing)
    assert "gpu__time_duration.sum" not in unverified and "sm__inst_executed_pipe_xu.sum" in unverified


def test_topk_softmax_bytes_count_the_gating_read_and_three_routing_outputs():
    with softmax_without_gpu() as softmax:
        assert softmax.topk_softmax_bytes(4, 128, 8, "bfloat16") == 4 * 128 * 2 + 4 * 8 * 12
        assert softmax.gb_per_s(2_000_000, 1000.0) == 2.0
        assert softmax.gb_per_s(1, 0.0) is None


@pytest.mark.parametrize(
    "flags,said",
    [
        (["--tables", "standalone,nope"], "unknown --tables"),
        (["--tables", "attention_mix"], "needs --ncu"),
        (["--n-heads", "12", "--n-kv-heads", "8"], "not a multiple"),
    ],
)
def test_softmax_refuses_bad_flags_at_parse_time(flags, said, capsys):
    with softmax_without_gpu() as softmax, pytest.raises(SystemExit) as stop:
        softmax.main(["--gpu-label", "RTX", *flags])
    assert stop.value.code == 2 and said in capsys.readouterr().err


def test_elementwise_floor_survives_a_cache_knee():
    """residual_add measured on an RTX PRO 6000: flat while L2 holds the data, then memory bound."""
    mb = [1.6, 3.1, 6.3, 12.6, 25.2, 50.3, 100.7, 201.3, 402.7, 805.3, 1610.6, 3221.2]
    us = [7.14, 7.22, 7.23, 7.07, 7.14, 10.56, 16.74, 138.99, 271.26, 542.50, 1084.26, 2168.69]
    floor, bw = import_without_torch("elementwise").fit([m * 1e6 for m in mb], us)
    assert floor == 7.22
    assert 1450 < bw < 1520


@pytest.mark.parametrize("name", ["gemm", "moe"])
def test_append_cannot_be_abbreviated(name, capsys):
    """export reads --append from probe_args as written; --app would append unseen."""
    with pytest.raises(SystemExit) as stop:
        import_without_torch(name).main(["--gpu-label", "H100", "--app"])
    assert stop.value.code == 2 and "unrecognized" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name,flags,said",
    [
        ("moe", ["--geometries", "nope"], "unknown --geometries"),
        ("moe", ["--backend", "flashinfer", "--dtype", "fp8"], "--backend flashinfer supports bf16 only"),
        ("gemm", ["--model-shapes", "nope"], "unknown --model-shapes"),
        ("gemm", ["--dtype", "fp8", "--ncu"], "no --ncu path"),
    ],
)
def test_bad_probe_flags_fail_at_parse_time(name, flags, said, capsys):
    with pytest.raises(SystemExit) as stop:
        import_without_torch(name).main(["--gpu-label", "H100", *flags])
    assert stop.value.code == 2 and said in capsys.readouterr().err


def test_event_time_us_warms_up_then_reduces_over_reps():
    timing = import_without_torch("_timing")
    elapsed_ms = iter([1.0, 5.0, 3.0, 1.0, 5.0, 3.0])

    class Event:
        def __init__(self, enable_timing):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return next(elapsed_ms)

    timing.torch.cuda = types.SimpleNamespace(is_available=lambda: True, Event=Event, synchronize=lambda: None)
    calls = []
    assert timing.event_time_us(lambda: calls.append(1), 2, 3, min) == 1000.0
    assert len(calls) == 5
    assert timing.event_time_us(lambda: None, 0, 3, statistics.median) == 3000.0


def timing_on(available, hip=None):
    timing = import_without_torch("_timing")
    timing.torch.cuda = types.SimpleNamespace(is_available=lambda: available)
    timing.torch.version = types.SimpleNamespace(hip=hip)
    return timing


@pytest.mark.parametrize("available,hip,want", [(True, None, "cuda"), (True, "6.2", "rocm"), (False, None, "cpu")])
def test_backend_follows_the_torch_build(available, hip, want):
    timing = timing_on(available, hip)
    assert timing.backend() == want
    assert timing.device() == ("cuda" if available else "cpu")


def test_backend_names_a_tpu_or_neuron_plugin():
    timing = timing_on(False)
    for module, want in (("torch_xla", "tpu"), ("torch_neuronx", "neuron")):
        with mock.patch.object(timing.importlib.util, "find_spec", side_effect=lambda m, module=module: m == module):
            assert timing.backend() == want


def test_timing_without_a_gpu_is_wall_clock_and_sync_is_a_no_op():
    timing = timing_on(False)
    calls = []
    assert timing.event_time_us(lambda: calls.append(1), 2, 3, len) == 3
    assert len(calls) == 5
    assert timing.graph_time_us(lambda: calls.append(1), warmup=1, reps=2, reduce=len) == 2
    timing.sync()
    timing.empty_cache()
    timing.set_device(0)
    assert timing.device_name() == "cpu"


def test_probe_device_layer_leaves_the_launcher_visible_device_names():
    from quettabench.engines import launcher

    assert timing_on(True, "6.2").backend() == "rocm"
    assert launcher.visible_env("cuda", "0,1") == ({"CUDA_VISIBLE_DEVICES": "0,1"}, ())
    assert launcher.visible_env("rocm", "2")[0] == {"HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}


@pytest.mark.parametrize(
    "name,flags,backend,said",
    [
        ("gemm", ["--ncu"], "rocm", "rocprofv3"),
        ("gemm", ["--dtype", "fp8"], "cpu", "gemm --dtype fp8 runs on cuda, not cpu"),
        ("moe", [], "cpu", "moe runs on cuda, rocm, not cpu"),
        ("elementwise", ["--vllm"], "cpu", "elementwise --vllm runs on cuda, rocm, not cpu"),
        ("elementwise", [], "tpu", "elementwise runs on cuda, rocm, cpu, not tpu"),
        ("moe", [], "neuron", "moe runs on cuda, rocm, not neuron"),
    ],
)
def test_probe_refuses_a_backend_it_does_not_support(name, flags, backend, said):
    probe = import_without_torch(name)
    with mock.patch.object(probe._timing, "backend", return_value=backend):
        with pytest.raises(SystemExit, match=said):
            probe.main(["--gpu-label", "H100", *flags])


SUPPORTED = {
    "gemm": ("cuda", "rocm", "cpu"),
    "elementwise": ("cuda", "rocm", "cpu"),
    "moe": ("cuda", "rocm"),
    "gdn": ("cuda", "rocm"),
    "flash_attn": ("cuda", "rocm"),
    "chunked_prefill_attn": ("cuda", "rocm"),
    "collective": ("cuda", "rocm"),
    "reparallel": ("cuda", "rocm"),
    "vllm_allreduce": ("cuda",),
    "softmax": ("cuda", "rocm"),
}


def declared_backends(path):
    """The (probe, backends...) of every plain require_backend call in the file."""
    calls = (n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call))
    return [
        tuple(a.value for a in c.args)
        for c in calls
        if getattr(c.func, "attr", None) == "require_backend" and all(isinstance(a, ast.Constant) for a in c.args)
    ]


@pytest.mark.parametrize("name", sorted(SUPPORTED))
def test_each_probe_declares_its_backends_once(name):
    assert (name, *SUPPORTED[name]) in declared_backends(PROBES / f"{name}.py")


def test_only_the_timing_layer_calls_torch_cuda():
    pkg = PROBES.parent
    files = [*(pkg / "probes").glob("*.py"), *(pkg / "profiling").glob("*.py")]
    assert len(files) > 10
    assert [f.name for f in files if f.name != "_timing.py" and "torch.cuda" in f.read_text()] == []


def test_kv_transfer_declares_cuda_only():
    assert ("kv_transfer", "cuda") in declared_backends(PROBES.parent / "profiling" / "kv_transfer.py")


def run_on_cpu(tmp_path, name, *flags):
    """A child with no visible GPU, so a GPU box runs the cpu path too."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "-m", f"quettabench.probes.{name}", "--gpu-label", "T", "--out", str(tmp_path), *flags]
    subprocess.run(cmd, check=True, timeout=300, cwd=PROBES.parents[1], env=env, capture_output=True)
    return [json.loads(line) for f in tmp_path.rglob("rows.jsonl") for line in f.read_text().splitlines()]


def test_elementwise_and_gemm_run_on_cpu_through_the_device_layer(tmp_path):
    pytest.importorskip("torch")
    elem = run_on_cpu(tmp_path / "e", "elementwise", "--max-mem-gb", "0.01")
    assert {r["key"]["entry"] for r in elem} == {"rmsnorm", "silu_mul", "rotary_emb", "residual_add"}
    gemm = run_on_cpu(tmp_path / "g", "gemm", "--pairs", "8:8", "--m-axis", "1,4")
    assert sorted(r["key"]["M"] for r in gemm) == [1, 4]
    assert all(r["value"]["latency_us"] > 0 for r in gemm)


def test_moe_routing_flag_takes_the_routing_parser(capsys):
    with pytest.raises(SystemExit) as stop:
        import_without_torch("moe").main(["--routing", "--gpu-label", "H100"])
    assert stop.value.code == 2 and "--model" in capsys.readouterr().err


def test_probe_flags_cannot_be_abbreviated():
    ap = argparse.ArgumentParser()
    probes_base.add_output_args(ap)
    for argv in (["--gpu-l", "H100"], ["--gpu", "H100", "--ru", "x"]):
        with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            ap.parse_args(argv)
    assert ap.parse_args(["--gpu", "H100"]).gpu_label == "H100"


@pytest.mark.parametrize(
    "name,out",
    [("serving_stage_split", ["--out", "x.csv"]), ("serving_decode_grid", ["--out-raw", "r", "--out-summary", "s"])],
)
def test_probes_without_output_args_take_no_abbreviation_either(name, out, capsys):
    probe = importlib.import_module(f"quettabench.probes.{name}")
    with pytest.raises(SystemExit) as stop:
        probe.main(["--mod", "/w", "--no-launch", *out])
    assert stop.value.code == 2 and "unrecognized" in capsys.readouterr().err


def test_record_dir_takes_no_abbreviation(tmp_path):
    argv = [
        "--run-id",
        "20260101T000000.000000Z",
        "--gpu-label",
        "H100",
        "--out",
        str(tmp_path / "a"),
        "--out-d",
        str(tmp_path / "b"),
    ]
    assert probes_base.record_dir("flash_attn", argv) == tmp_path / "a" / "flash_attn" / argv[1]


ROOT = Path(__file__).resolve().parents[2]
JUSTFILE = ROOT / "justfile"
PROBES_DIR = ROOT / "quettabench" / "probes"
PROFILING_DIR = ROOT / "quettabench" / "profiling"


def argparse_flags(probe: Path) -> set[str]:
    flags = set()
    if probe.name != "base.py" and "add_output_args" in probe.read_text():
        flags |= argparse_flags(PROBES_DIR / "base.py")
    for node in ast.walk(ast.parse(probe.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            flags.update(
                arg.value for arg in node.args if isinstance(arg, ast.Constant) and str(arg.value).startswith("--")
            )
    return flags


def defined_names(module: Path) -> set[str]:
    names = set()
    for node in ast.parse(module.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def recipe_blocks(justfile: Path) -> list[str]:
    text = justfile.read_text().replace("\\\n", " ")
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if line and not line[0].isspace() and current:
            blocks.append(current)
            current = []
        current.append(line)
    if current:
        blocks.append(current)
    return ["\n".join(b) for b in blocks]


def probe_invocations() -> list[tuple[Path, set[str]]]:
    out = []
    for block in recipe_blocks(JUSTFILE):
        probes = [PROBES_DIR / f"{m}.py" for m in re.findall(r"-m quettabench\.probes\.([a-z0-9_]+)", block)]
        probes += [PROFILING_DIR / f"{m}.py" for m in re.findall(r"-m quettabench\.profiling\.([a-z0-9_]+)", block)]
        flags = {t for t in block.split() if t.startswith("--") and t != "--" and "=" not in t}
        out.extend((probe, flags) for probe in probes)
    return out


def test_every_probe_parses():
    probes = sorted(PROBES_DIR.glob("*.py"))
    assert probes, f"no probes found under {PROBES_DIR}"
    for probe in probes:
        ast.parse(probe.read_text(), filename=str(probe))


def test_recipe_probes_exist_and_accept_their_flags():
    invocations = probe_invocations()
    assert invocations, "no probe invocations found in the justfile"
    for probe, flags in invocations:
        assert probe.is_file(), f"justfile invokes {probe.name} but {probe} is missing"
        defined = argparse_flags(probe)
        missing = sorted(flags - defined)
        assert not missing, f"{probe.name} does not define recipe flags: {missing}"


LIVE_SERVER_PROBES = {"serving_decode_grid.py", "serving_stage_split.py"}


def test_every_probe_labels_its_gpu():
    for probe in sorted(PROBES_DIR.glob("[!_]*.py")):
        if probe.name in LIVE_SERVER_PROBES:
            continue
        assert "--gpu-label" in argparse_flags(probe), f"{probe.name} has no --gpu-label"


def test_sibling_helper_imports_resolve():
    for probe in sorted(PROBES_DIR.glob("[!_]*.py")):
        for node in ast.walk(ast.parse(probe.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quettabench.probes."):
                module = node.module.rsplit(".", 1)[-1]
                helper = PROBES_DIR / f"{module}.py"
                assert helper.is_file(), f"{probe.name} imports {node.module}, no {helper.name}"
                exported = defined_names(helper)
                for alias in node.names:
                    assert alias.name in exported, f"{probe.name} imports {node.module}.{alias.name}, not defined there"


def test_every_moved_probe_takes_out():
    for probe in sorted(PROBES_DIR.glob("[!_]*.py")):
        if probe.name != "base.py" and probe.name not in LIVE_SERVER_PROBES:
            assert "--out" in argparse_flags(probe), f"{probe.name} has no --out"


def test_remote_recipe_is_one_line_into_base():
    block = next(b for b in recipe_blocks(JUSTFILE) if b.startswith("remote-probe "))
    body = [ln.strip() for ln in block.splitlines()[1:] if ln.strip() and not ln.strip().startswith("#")]
    assert len(body) == 1 and "-m quettabench.probes.base remote-probe" in body[0], body
    assert "rm -rf" not in block and "/tmp/qbench-probes" not in block


def test_remote_probe_ships_what_base_imports():
    from quettabench.probes.base import SHIPPED

    assert "quettabench/probes/" in SHIPPED and "quettabench/__init__.py" in SHIPPED
    with tempfile.TemporaryDirectory() as td:
        for rel in SHIPPED:
            src, dst = ROOT / rel, Path(td) / rel
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import quettabench.probes.base as b; "
            "assert b.__file__.startswith(sys.argv[1]), b.__file__"
        )
        proc = subprocess.run([sys.executable, "-I", "-c", code, td], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


class FakeHost:
    def __init__(self, rdir="/tmp/qbench-probes.Ab12Cd", probe_rc=0, pull_rc=0):
        self.rdir, self.probe_rc, self.pull_rc, self.calls = rdir, probe_rc, pull_rc, []

    def __call__(self, cmd, check=False, **kw):
        self.calls.append(cmd)
        rc = 0
        if cmd[0] == "rsync" and cmd[-2].endswith("/out/"):
            rc = self.pull_rc
        elif cmd[0] == "ssh" and "quettabench.probes." in cmd[-1]:
            rc = self.probe_rc
        if check and rc:
            raise subprocess.CalledProcessError(rc, cmd)
        if cmd[0] == "rsync" and cmd[-2].endswith("/out/") and not rc:
            self.pulled(Path(cmd[-1]))
        return subprocess.CompletedProcess(cmd, rc, stdout="banner\n" + self.rdir + "\n" if "mktemp" in cmd[-1] else "")

    def pulled(self, local):
        """What the pull brings back: nothing, as from an empty out/."""


REMOTE = ["--host", "a100", "--py", "/v/bin/python", "--gpu-id", "3"]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "a100"]


def remote(argv, host, tmp_path, monkeypatch):
    from quettabench.probes.base import remote_probe

    monkeypatch.chdir(tmp_path)
    return remote_probe([*REMOTE, *argv], run=host, now=NOW)


def test_remote_probe_runs_in_its_own_dir_and_always_pulls(tmp_path, monkeypatch):
    host = FakeHost(probe_rc=3)
    rc = remote(["gemm", "A100", "--probe-args=--ncu --wide"], host, tmp_path, monkeypatch)
    rdir = host.rdir
    assert rc == 3
    mktemp, ship, probe, pull, rm = host.calls
    assert mktemp == [*SSH, "d=$(mktemp -d /tmp/qbench-probes.XXXXXX) && mkdir -p $d/out && echo $d"]
    assert ship[:4] == ["rsync", "-a", "--relative", "-e"] and ship[-1] == f"a100:{rdir}/"
    assert probe[-1] == (
        f"cd {rdir} && CUDA_VISIBLE_DEVICES=3 /v/bin/python -m quettabench.probes.gemm "
        f"--gpu-label A100 --out {rdir}/out --run-id 20261011T120000.123456Z --ncu --wide"
    )
    assert pull[-2:] == [f"a100:{rdir}/out/", "results/probes/A100/"] and "--ignore-existing" in pull
    assert rm == [*SSH, f"rm -rf {rdir}"]
    assert (tmp_path / "results" / "probes" / "A100").is_dir()


def test_remote_probe_under_torchrun_and_ncu(tmp_path, monkeypatch):
    host = FakeHost()
    remote(["--nproc", "2", "--gpu-ids", "0,1", "collective", "H100"], host, tmp_path, monkeypatch)
    assert (
        "CUDA_VISIBLE_DEVICES=0,1 /v/bin/python -m torch.distributed.run --nproc_per_node=2 "
        "-m quettabench.probes.collective --gpu-label H100" in host.calls[2][-1]
    )
    host = FakeHost()
    remote(["--ncu-bin", "/opt/ncu", "gemm", "H100"], host, tmp_path, monkeypatch)
    assert "CUDA_VISIBLE_DEVICES=3 NCU_BIN=/opt/ncu /v/bin/python -m quettabench.probes.gemm" in host.calls[2][-1]


def test_a_failed_pull_keeps_the_remote_dir(tmp_path, monkeypatch):
    host = FakeHost(pull_rc=23)
    with pytest.raises(SystemExit, match="kept"):
        remote(["gemm", "A100"], host, tmp_path, monkeypatch)
    assert not any("rm -rf" in c[-1] for c in host.calls)


def test_a_pull_that_raises_still_says_the_remote_dir_is_kept(tmp_path, monkeypatch, capsys):
    class PullRaises(FakeHost):
        def __call__(self, cmd, check=False, **kw):
            if cmd[0] == "rsync" and cmd[-2].endswith("/out/"):
                raise KeyboardInterrupt
            return super().__call__(cmd, check=check, **kw)

    host = PullRaises(probe_rc=4)
    with pytest.raises(KeyboardInterrupt):
        remote(["gemm", "A100"], host, tmp_path, monkeypatch)
    assert f"a100:{host.rdir}" in capsys.readouterr().err
    assert not any("rm -rf" in c[-1] for c in host.calls)


def test_a_failed_pull_names_the_probe_exit_code(tmp_path, monkeypatch):
    host = FakeHost(probe_rc=5, pull_rc=23)
    with pytest.raises(SystemExit, match="probe exit 5"):
        remote(["gemm", "A100"], host, tmp_path, monkeypatch)


class Pulls(FakeHost):
    def __init__(self, record, **kw):
        super().__init__(**kw)
        self.record = record

    def pulled(self, local):
        run = local / "gemm" / "20261011T120000.123456Z"
        run.mkdir(parents=True)
        (run / "run.json").write_text(self.record)


def test_the_pulled_run_is_stamped_on_the_local_clock(tmp_path, monkeypatch):
    """The remote clock may be skewed: pulled gets this machine's clock."""
    remote(["gemm", "A100"], Pulls(json.dumps({"provenance": {"finished": "2099-01-01"}})), tmp_path, monkeypatch)
    doc = json.loads((tmp_path / "results/probes/A100/gemm/20261011T120000.123456Z/run.json").read_text())
    assert doc["provenance"]["finished"] == "2099-01-01" and "remote_finished" not in doc["provenance"]
    assert datetime.fromisoformat(doc["provenance"]["pulled"]) < datetime(2099, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("record", ["{", '{"provenance": null}'])
def test_a_bad_pulled_run_json_warns_and_the_remote_dir_still_goes(record, tmp_path, monkeypatch, capsys):
    host = Pulls(record, probe_rc=2)
    assert remote(["gemm", "A100"], host, tmp_path, monkeypatch) == 2
    assert "20261011T120000.123456Z" in capsys.readouterr().err
    assert host.calls[-1] == [*SSH, f"rm -rf {host.rdir}"]


def test_probe_args_pass_through_intact(tmp_path, monkeypatch):
    host = FakeHost()
    remote(["--", "gemm", "A100", "--model-shapes", 'a b$c"d'], host, tmp_path, monkeypatch)
    assert host.calls[2][-1].endswith("--model-shapes 'a b$c\"d'")


def test_the_justfile_passes_remote_probe_args_as_they_are():
    text = JUSTFILE.read_text()
    assert "set positional-arguments" in text
    block = next(b for b in recipe_blocks(JUSTFILE) if b.startswith("remote-probe "))
    assert block.rstrip().endswith('-- "$@"') and "{{args}}" not in block


def test_a_failed_ship_removes_the_remote_dir(tmp_path, monkeypatch):
    class ShipFails(FakeHost):
        def __call__(self, cmd, check=False, **kw):
            if cmd[:3] == ["rsync", "-a", "--relative"]:
                self.calls.append(cmd)
                raise subprocess.CalledProcessError(12, cmd)
            return super().__call__(cmd, check=check, **kw)

    host = ShipFails()
    with pytest.raises(subprocess.CalledProcessError):
        remote(["gemm", "A100"], host, tmp_path, monkeypatch)
    assert host.calls[-1][-1] == f"rm -rf {host.rdir}"


@pytest.mark.parametrize("rdir", ["", "/tmp", "/tmp/qbench-probes", "/tmp/qbench-probes.x y", "/"])
def test_an_odd_mktemp_answer_is_never_removed(rdir, tmp_path, monkeypatch):
    host = FakeHost(rdir=rdir)
    with pytest.raises(SystemExit, match="mktemp"):
        remote(["gemm", "A100"], host, tmp_path, monkeypatch)
    assert len(host.calls) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["../x", "A100"],
        ["gemm", "A 100"],
        ["gemm", "A100", "--host", ""],
        ["gemm", "A100", "--host=-oProxyCommand=x"],
        ["gemm", "A100", "--probe-args=--out /x"],
        ["gemm", "A100", "--probe-args=--run-id=1"],
        ["gemm", "A100", "--probe-args=--gpu-label H100"],
        ["--", "gemm", "A100", "--gpu=H100"],
        ["--", "gemm", "A100", "--out-dir", "/x"],
        ["gemm", "A100", "--probe-args=--out-d /x"],
        ["gemm", "A100", "--probe-args=--gpu-l H100"],
        ["gemm", "A100", "--probe-args=--ru=1"],
        ["--", "gemm", "A100", "--o", "/x"],
    ],
)
def test_remote_probe_refuses_odd_names(argv, tmp_path, monkeypatch):
    host = FakeHost()
    with pytest.raises(SystemExit):
        remote(argv, host, tmp_path, monkeypatch)
    assert host.calls == []


def test_the_justfile_keeps_its_eleven_recipes_and_no_r2_settings():
    text = JUSTFILE.read_text()
    recipes = re.findall(r"^([a-z][a-z0-9-]*)(?: [^\n]*)?:$", text, re.M)
    assert recipes == [
        "default",
        "provision",
        "run",
        "xval",
        "confirm",
        "fetch",
        "upload",
        "probe",
        "remote-probe",
        "image",
        "test",
        "lint",
    ]
    assert "r2" not in text.lower() and "mirror" not in text


def test_probes_import_their_siblings_at_the_top():
    for probe in sorted(PROBES_DIR.glob("*.py")):
        text = probe.read_text()
        assert "noqa: PLC0415" not in text, probe.name
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = [n.module for n in ast.walk(node) if isinstance(n, ast.ImportFrom)]
                assert not any(m and m.startswith("quettabench.probes._") for m in inner), f"{probe.name}:{node.name}"


def inline_imports_without_a_reason(path: Path) -> list[str]:
    text = path.read_text()
    lines = text.splitlines()
    bare = []
    for fn in ast.walk(ast.parse(text)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = (ast.get_docstring(fn) or "").lower()
        for node in ast.walk(fn):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            above = node.lineno - 2
            while above >= 0 and lines[above].strip().startswith(("from ", "import ")):
                above -= 1
            comment = [ln.lower() for ln in lines[node.lineno - 1 : node.end_lineno] if "#" in ln]
            while above >= 0 and lines[above].strip().startswith("#"):
                comment.append(lines[above].lower())
                above -= 1
            if not any("import" in c for c in comment) and "import" not in doc:
                bare.append(f"{path.name}:{node.lineno}")
    return bare


def test_every_inline_import_states_why():
    bare = []
    for path in sorted([*PROBES_DIR.glob("*.py"), *PROFILING_DIR.rglob("*.py")]):
        assert "noqa: PLC0415" not in path.read_text(), path.name
        bare += inline_imports_without_a_reason(path)
    assert bare == []


def test_moe_docstrings_name_only_real_backends():
    text = (PROBES_DIR / "moe.py").read_text()
    assert set(re.findall(r"--backend (\w+)", text)) <= {"triton", "flashinfer"}


RUNBOOKS = sorted((ROOT / "docs" / "runbooks").glob("*.md"))


def runbook_drift(path: Path) -> list[str]:
    found = []
    recipes = {b.split()[0].rstrip(":") for b in recipe_blocks(JUSTFILE)}
    text = path.read_text().replace("\\\n", " ")
    for n, line in enumerate(text.splitlines(), 1):
        where = f"{path.name}:{n}"
        if "--api-key test" in line:
            found.append(f"{where} --api-key test")
        for probe in re.findall(r"-m quettabench\.probes\.([a-z0-9_]+)", line):
            flags = {t.strip("`") for t in line.split() if t.startswith("--") and "=" not in t}
            missing = flags - argparse_flags(PROBES_DIR / f"{probe}.py")
            if missing:
                found.append(f"{where} {probe} lacks {sorted(missing)}")
        named = re.findall(r"`just (?:[a-z_]+=\S+ )*([a-z][a-z0-9-]*)", line)
        named += re.findall(r"recipe: `([a-z][\w-]*)", line)
        for recipe in named:
            if recipe not in recipes:
                found.append(f"{where} no recipe {recipe}")
        for script in re.findall(r"((?:quettabench/)?(?:profiling|scripts)/[\w./-]+\.py)", line):
            if not (ROOT / script).exists():
                found.append(f"{where} no {script}")
    return found


def test_runbook_commands_still_run_here():
    assert [d for path in RUNBOOKS for d in runbook_drift(path)] == []


def test_emitting_the_nsys_command_records_no_run(tmp_path, capsys):
    from quettabench.probes import serving_stage_split as sss

    assert sss.main(["--model", "/w", "--emit-nsys-cmd", "--out", str(tmp_path / "x.csv")]) is False
    assert list(tmp_path.iterdir()) == []


if __name__ == "__main__":
    unittest.main()
