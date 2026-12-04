"""probes/: run recording, qbench run, remote and live-server probes, kernel probes, the device layer, source rules."""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import dataclasses
import functools
import importlib
import inspect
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
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import aiohttp
import pytest

from quettabench import runner
from quettabench.config.schema import Config, ConfigError, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.export import quettasim
from quettabench.metrics.summary import parse_prometheus
from quettabench.probes import base as probes_base, serving_decode_grid as grid, serving_stage_split as stage
from quettabench.probes.base import SHIPPED, ProbeRow, emit, launch_vllm, out_root, remote_probe, run_recorded
from tests.contracts import helpers
from tests.contracts.helpers import Reply
from tests.contracts.test_imports import documented, torch_calls

PROBES = Path(__file__).resolve().parents[2] / "quettabench" / "probes"
NOW = datetime(2026, 10, 11, 12, 0, 0, 123456, tzinfo=timezone.utc)
RUN = "20261011T120000.123456Z"
ROW = ProbeRow("gemm", "gemm/H100.csv", {"M": 1, "N": 2, "K": 3}, {"latency_us": 4.5}, "eager")
ROOT = Path(__file__).resolve().parents[2]
JUSTFILE = ROOT / "justfile"
PROFILING = ROOT / "quettabench" / "profiling"
RUNBOOKS = sorted((ROOT / "docs" / "runbooks").glob("*.md"))


def recorded(argv, main):
    """run_recorded for gemm under argv, <TD> a temp dir: what escaped, the run.json, where run.json files landed."""
    with tempfile.TemporaryDirectory() as td:
        raised = None
        with mock.patch.object(sys, "argv", ["probe", *(a.replace("<TD>", td) for a in argv)]):
            try:
                run_recorded(main, "gemm", now=NOW)
            except BaseException as e:  # noqa: BLE001 -- the test inspects what escaped
                raised = e
        found = sorted(Path(td).rglob("run.json"))
        doc = json.loads(found[0].read_text()) if found else None
        return raised, doc, [str(p.relative_to(td)) for p in found]


def measures(argv):
    emit(ROW)


def probe_session(post):
    return SimpleNamespace(post=post, timeout=aiohttp.ClientTimeout(total=1))


class RunRecorded(unittest.TestCase):
    def test_an_ok_run_records_its_rows_beside_run_json(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sys, "argv", ["probe", "--gpu-label", "H100", "--out", td, "--api-key", "sk-live"]):
                run_recorded(measures, "gemm", now=NOW)
            run = Path(td, "gemm", RUN)
            self.assertEqual(sorted(p.name for p in run.iterdir()), ["requests.jsonl", "rows.jsonl", "run.json"])
            rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
            doc = json.loads((run / "run.json").read_text())
        self.assertEqual(rows, [dataclasses.asdict(ROW)])
        self.assertEqual(doc["run_status"], {"status": "ok", "reason": None})
        self.assertEqual((doc["config"]["mode"]["probe"], doc["summary"]["argv"][:2]), ("gemm", ["--run-id", RUN]))
        self.assertNotIn("sk-live", json.dumps(doc))
        self.assertIsNone(probes_base._WRITER)

    def test_a_run_that_records_nothing_fails(self):
        # A row that only says why its point was skipped is no measurement either.
        skip = dataclasses.replace(ROW, value={"skipped": "ImportError: no _custom_ops"})
        for main in (lambda argv: None, lambda argv: emit(skip)):
            raised, doc, _ = recorded(["--gpu-label", "H100", "--out", "<TD>"], main)
            self.assertIsInstance(raised, SystemExit)
            self.assertEqual(doc["run_status"]["status"], "failed")
            self.assertIn("recorded no rows", doc["run_status"]["reason"])

    def test_only_rank_0_records_even_when_it_raises(self):
        argv = ["--gpu-label", "H100", "--out", "<TD>"]
        mine = [f"gemm/{RUN}/run.json"]
        for rank, files in (("1", []), ("0", mine), (None, mine)):
            env = {} if rank is None else {"RANK": rank}
            with self.subTest(rank=rank), mock.patch.dict(os.environ, env, clear=True):
                raised, doc, found = recorded(argv, mock.Mock(side_effect=RuntimeError("nccl")))
                self.assertIsInstance(raised, RuntimeError)
                self.assertEqual(found, files)
                if files:
                    self.assertEqual(doc["run_status"], {"status": "failed", "reason": "RuntimeError: nccl"})

    def test_a_row_outside_a_recorded_run_or_with_an_unknown_timing_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "no run records"):
            emit(ROW)
        with self.assertRaisesRegex(ValueError, "timing 'cuda_event'"):
            ProbeRow("gemm", "gemm/H100.csv", {}, {}, "cuda_event")

    def test_a_run_dir_that_already_exists_is_refused(self):
        main = mock.Mock()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "gemm", RUN).mkdir(parents=True)
            with (
                mock.patch.object(sys, "argv", ["probe", "--gpu-label", "H100", "--out", td]),
                self.assertRaisesRegex(SystemExit, "already exists"),
            ):
                run_recorded(main, "gemm", now=NOW)
            self.assertEqual(list(Path(td, "gemm", RUN).iterdir()), [])
        main.assert_not_called()


@pytest.mark.parametrize("name", sorted(p.stem for p in PROBES.glob("[!_]*.py") if p.stem != "base"))
def test_qbench_run_refuses_torchrun_and_file_out_probes_and_runs_the_rest_into_its_run_dir(name):
    source = (PROBES / f"{name}.py").read_text()
    mode = ModeCfg(mode="probe", probe=name, probe_args="--gpu A")
    cfg = Config(EngineCfg(), WorkloadCfg(), mode, HardwareCfg(), run_name=f"p-{name}")
    fake = mock.Mock(main=mock.Mock(side_effect=measures))
    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch.dict(os.environ),
        mock.patch.dict(sys.modules, {f"quettabench.probes.{name}": fake}),
        mock.patch.object(runner.launcher, "idle_gpus", return_value="0"),
    ):
        if "init_process_group" in source or "init_distributed_environment" in source:
            refused = "torchrun"
        elif "add_output_args(ap)" not in source:
            refused = "just probe"
        else:
            runner.run_probe(cfg, Path(td))
            fake.main.assert_called_once_with(["--gpu", "A", "--out", td])
            assert json.loads(Path(td, "rows.jsonl").read_text())["table"] == "gemm/H100.csv"
            return
        with pytest.raises(ConfigError, match=refused):
            runner.run_probe(cfg, Path(td))
        fake.main.assert_not_called()
        assert not Path(td, "run.json").exists()


def test_each_live_probe_launch_is_pinned_and_keeps_its_key_out_of_argv():
    def launched(fn):
        # By name: other tests re-import quettabench.engines.launcher.
        with mock.patch("quettabench.engines.launcher.start") as start:
            fn()
        spec = start.call_args.args[0]
        return [Path(spec.server_argv[0]).name, *spec.server_argv[1:]], dict(spec.env)

    common = "--tensor-parallel-size 1 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.9"
    tail = "--enable-chunked-prefill --trust-remote-code --enable-prompt-tokens-details --served-model-name llama"
    tail += " --host 127.0.0.1 --no-enable-log-requests"
    env = {"VLLM_SERVER_DEV_MODE": "1", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1", "VLLM_API_KEY": "k"}
    split = launched(lambda: stage.launch_server("/w", 8794, 0.9, 32768, "k", "sha256", Path("/r")))
    decode = launched(lambda: grid.launch_server("/w", 8795, 0.9, 32768, "k", Path("/r"), 1, 256, 8192))
    split_argv = f"vllm serve /w --port 8794 {common} --enable-prefix-caching {tail} --prefix-caching-hash-algo sha256"
    decode_argv = f"vllm serve /w --port 8795 {common} --no-enable-prefix-caching --max-num-seqs 256"
    decode_argv += f" --max-num-batched-tokens 8192 {tail}"
    assert split == (split_argv.split(), env)
    assert decode == (decode_argv.split(), env)


class DecodeGrid(unittest.TestCase):
    def test_unknown_cells_are_refused_before_launch(self):
        with (
            mock.patch.object(grid, "launch_server") as launch,
            self.assertRaisesRegex(SystemExit, "no B:T cell"),
        ):
            grid.main(["--model", "/w", "--cells", "1:1", "--out-raw", "r.jsonl.gz", "--out-summary", "s.csv"])
        launch.assert_not_called()

    def test_shard_loop_lag_p99_is_the_upper_rank(self):
        # summarize_cell's 2 ms limit was set on the upper of the two samples a linear p99 falls between (9.91 here).
        async def sampled(stop, out):
            out.extend(float(v) for v in range(1, 11))
            await stop.wait()

        spec = {"req": 0, "prompt_tokens": 4, "osl": 2, "nominal_T": 8, "cell_b": 1}
        with (
            mock.patch.object(grid, "_loop_lag_sampler", sampled),
            mock.patch.object(grid, "_stream_once", mock.AsyncMock(return_value=[0.0, 0.01])),
        ):
            (row,) = asyncio.run(grid._run_shard([spec], 1, "k", "m", "ignore_eos", None))
        self.assertEqual(row["lag_p99_ms"], 10.0)

    def test_a_usage_only_chunk_is_no_token(self):
        clock = [0.0]
        session = probe_session(lambda *a, **kw: helpers.TimedStream(clock, helpers.COMPLETIONS_USAGE_THEN_TEXT))
        with mock.patch.object(grid.time, "perf_counter", lambda: clock[0]):
            times = asyncio.run(grid._stream_once(session, "http://stub", {}, {}))
        self.assertEqual(times, [0.30, 0.49])


@pytest.mark.parametrize("probe, budgets", [(stage, [300, 300]), (grid, [600])], ids=["stage", "grid"])
def test_probe_drains_with_its_read_budget(probe, budgets, monkeypatch, tmp_path):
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


def stage_cell(scrapes, silent=None):
    """measure() over a warmup and two scored replies, role at 30 ms and output at 300 ms (none in reply `silent`)."""
    (_, role), (_, output) = helpers.CHAT_ROLE_THEN_OUTPUT
    clock, sums, replies = [0.0], iter(scrapes), []
    for at in range(3):
        frames = [(at + 0.03, role), *([] if at == silent else [(at + 0.30, output)]), (at + 1, None)]
        replies.append(Reply(clock, frames))
    session = probe_session(lambda *a, **kw: replies.pop(0))
    with (
        mock.patch.object(stage, "time", SimpleNamespace(perf_counter=lambda: clock[0])),
        mock.patch.object(stage, "histogram_sums", lambda base_url: next(sums)),
    ):
        return asyncio.run(stage.measure(session, "http://stub", "m", 0, 4, 2))


def test_stage_split_needs_every_trials_figures():
    full = dict.fromkeys(stage._PROM_METRICS, 0.0)
    row = stage_cell([full] * 6)
    assert (row["n"], row["ttft_ms"], row["frontend_residual_ms"]) == pytest.approx((2, 300.0, 300.0))
    with pytest.raises(RuntimeError, match="no ttft_ms in 1 of 2 scored trials"):
        stage_cell([full] * 6, silent=1)
    # A scrape that failed in one trial would leave its medians over fewer requests than the TTFT's.
    with pytest.raises(RuntimeError, match="no queue_span_ms in 1 of 2 scored trials"):
        stage_cell([full] * 5 + [dict.fromkeys(full)])
    # A metric the server never exports leaves its column blank.
    row = stage_cell([full | {"prefill_span_s": None}] * 6)
    assert (row["queue_span_ms"], row["prefill_span_ms"], row["frontend_residual_ms"]) == (0.0, None, None)


def test_stage_split_residual_is_the_median_residual():
    # Warmup, then three scored trials (client TTFT, server queue, server prefill in ms), 10 ms of frontend on each.
    # The medians' difference would read 420 - 400 - 400 = -380 ms.
    trials = [(100, 40, 50), (420, 400, 10), (420, 10, 400), (810, 400, 400)]
    total = dict.fromkeys(stage._PROM_METRICS, 0.0)
    scrapes = []
    for _, queue, prefill in trials:
        scrapes.append(dict(total))
        total["queue_span_s"] += queue / 1000
        total["prefill_span_s"] += prefill / 1000
        scrapes.append(dict(total))
    replies = [{"ttft_ms": ttft, "client_connect_ms": 0.0, "prompt_tokens": 8} for ttft, _, _ in trials]
    with (
        mock.patch.object(stage, "ttft_once", side_effect=replies),
        mock.patch.object(stage, "histogram_sums", side_effect=scrapes),
    ):
        row = asyncio.run(stage.measure(None, "http://stub", "m", 0, 8, 3))
    assert (row["ttft_ms"], row["queue_span_ms"], row["prefill_span_ms"]) == pytest.approx((420.0, 400.0, 400.0))
    assert row["frontend_residual_ms"] == pytest.approx(10.0)


def test_stage_split_histogram_sums():
    text = 'vllm:e2e_request_latency_seconds_sum{engine="0"} 1.5\nvllm:e2e_request_latency_seconds_sum{engine="1"} 0.5'
    with mock.patch.object(stage, "scrape_metrics", return_value=parse_prometheus(text)):
        sums = stage.histogram_sums("http://h:1")
    assert (sums["e2e_s"], sums["ttft_s"]) == (2.0, None)
    with mock.patch.object(stage, "scrape_metrics", side_effect=OSError("refused")):
        assert set(stage.histogram_sums("http://h:1").values()) == {None}


def test_stage_split_writes_each_cell_before_the_next_is_measured(tmp_path):
    """A sweep cut short keeps the cells it finished; the failure still fails the recorded run, which export skips."""
    out = tmp_path / "split" / "serving_stage_split_H200.csv"
    on_disk = []

    async def measure(session, base_url, model, cached, new, trials):
        if new == 8:
            return dict.fromkeys(stage._CSV_FIELDS) | {"new": 8, "cached": 0, "n": 1, "ttft_ms": 12.34567}
        on_disk.append(out.read_bytes())
        raise RuntimeError("cut short")

    argv = ["probe", "--no-launch", "--news", "8,128", "--cacheds", "0", "--out", str(out)]
    with (
        mock.patch.object(stage, "histogram_sums", return_value={}),
        mock.patch.object(stage, "measure", measure),
        mock.patch.object(sys, "argv", argv),
        contextlib.redirect_stdout(io.StringIO()),
        pytest.raises(RuntimeError, match="cut short"),
    ):
        run_recorded(stage.main, "serving_stage_split", file_flag="--out", now=NOW)
    assert on_disk == [(",".join(stage._CSV_FIELDS) + "\r\n8,0,1,,12.346,,,,,,\r\n").encode()]
    assert json.loads((out.parent / "run.json").read_text())["run_status"]["status"] == "failed"
    assert quettasim.files(tmp_path, "serving_stage_split_*.csv") == []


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


def test_gemm_ncu_takes_the_fastest_gemm():
    gemm = import_without_torch("gemm")
    launches = [("distribution_elementwise_kernel", 1.0), ("nvjet_tst_64x8", 5.0), ("ampere_bf16_s16816gemm", 4.0)]
    with mock.patch.object(gemm._timing, "ncu_kernel_durations", return_value=[*launches, ("at::fill", 0.5)]):
        assert gemm.ncu_gemm_min_us(1, 4096, 4096, "/opt/ncu") == 4.0
    with mock.patch.object(gemm._timing, "ncu_kernel_durations", return_value=[("at::fill", 1.0)]):
        assert gemm.ncu_gemm_min_us(1, 4096, 4096, "/opt/ncu") is None


def test_gemm_rotates_enough_weights_to_span_twice_l2():
    gemm = import_without_torch("gemm")
    with mock.patch.object(gemm._timing, "l2_bytes", return_value=128 << 20):
        assert [gemm.weight_copies(mb << 20) for mb in (32, 112, 1024)] == [8, 3, 1]
    with mock.patch.object(gemm._timing, "l2_bytes", return_value=0):
        assert gemm.weight_copies(32 << 20) == 1
    seen = []
    run = gemm.rotating(seen.append, ["w0", "w1", "w2"])
    for _ in range(4):
        run()
    assert seen == ["w0", "w1", "w2", "w0"]


def with_documented_signatures(torch):
    """A mock torch whose functions and constructors qbench calls take only the arguments PyTorch documents."""
    for name in {name for _, name, *_ in torch_calls()}:
        *path, last = name.split(".")[1:]
        checked = mock.create_autospec(target := documented(name))
        if inspect.isclass(target):
            checked.return_value = mock.MagicMock()  # the stub documents constructors, not the objects' methods
        setattr(functools.reduce(getattr, path, torch), last, checked)
    return torch


def import_torchrun_probe(name, package="probes"):
    # Loaded first: patch.dict drops what was imported under it, and numpy's C extension cannot load twice.
    importlib.import_module("numpy")
    torch = with_documented_signatures(mock.MagicMock(name="torch"))
    torch.empty.return_value.data_ptr.return_value = 4096
    with mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed, "torch.nn": torch.nn}):
        sys.modules.pop(f"quettabench.{package}.{name}", None)
        return importlib.import_module(f"quettabench.{package}.{name}"), torch.distributed


@contextlib.contextmanager
def recorded_rows(probe, rank=0, world=2):
    """The rows the probe emits as rank of world, read at its own emit since other tests re-import probes.base."""
    rows: list = []
    with (
        mock.patch.dict(os.environ, {"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank)}),
        mock.patch.object(probe, "emit", side_effect=rows.append),
        mock.patch.multiple(probe._timing, backend=lambda: "cuda", device=lambda: "cuda", device_count=lambda: world),
        mock.patch.multiple(probe._timing, set_device=mock.DEFAULT, sync=mock.DEFAULT, empty_cache=mock.DEFAULT),
    ):
        yield rows


def rows_before_a_crash(probe, timer, times, argv):
    """The rows probe.main(argv) emits when its `timer` returns `times`, then raises KeyboardInterrupt."""
    with (
        recorded_rows(probe) as rows,
        mock.patch.object(probe, timer, side_effect=[*times, KeyboardInterrupt]),
        pytest.raises(KeyboardInterrupt),
    ):
        probe.main(argv)
    return rows


def test_collective_emits_each_point():
    collective, dist = import_torchrun_probe("collective")
    dist.get_rank.return_value, dist.get_world_size.return_value = 0, 2
    argv = ["--gpu-label", "H100", "--hidden", "4096", "--layers", "32", "--ops", "all_reduce"]
    rows = rows_before_a_crash(collective, "_time_op", [1e-6, 2e-6], argv)
    table = "collectives/H100_tp2.csv"
    assert [(r.table, r.key["bytes"], r.value["latency_us"]) for r in rows] == [(table, 2048, 1.0), (table, 4096, 2.0)]


def test_vllm_allreduce_emits_each_point():
    probe, _ = import_torchrun_probe("vllm_allreduce")
    vllm = {name: mock.MagicMock() for name in ("vllm", "vllm.config", "vllm.distributed")}
    with mock.patch.dict(sys.modules, vllm):
        rows = rows_before_a_crash(probe, "_time", [3.0, 4.0, 5.0, 6.0], ["--gpu-label", "H100"])
    tables = ["collectives/H100_tp2.csv", "collectives/H100_tp2_nccl_vs_vllm.csv"]
    assert [(r.table, r.key["bytes"]) for r in rows] == [(t, b) for b in (4096, 8192) for t in tables]
    assert rows[1].value == {"vllm_us": 3.0, "nccl_us": 4.0}


def test_reparallel_emits_each_row():
    probe, _ = import_torchrun_probe("reparallel")
    argv = ["--gpu-label", "H100", "--switches", "2:1", "--weights-gb", "1", "2", "3"]
    rows = rows_before_a_crash(probe, "_time_ms", [1.0, 2.0], argv)
    assert [(r.table, r.key["total_weight_gb"], r.value["comm_ms"]) for r in rows] == [
        ("reparallel/H100_reshard.csv", "1.0", "1.0"),
        ("reparallel/H100_reshard.csv", "2.0", "2.0"),
    ]
    assert rows[0].value["bytes_inter_per_gpu"] == "0"


def test_kv_transfer_rank_0_records_each_row_rank_1_hands_it_so_a_crash_keeps_them():
    probe, dist = import_torchrun_probe("kv_transfer", "profiling")
    handed = [{"layout": "contig", "tokens": 16}, {"layout": "contig", "tokens": 1024}]

    def broadcast(objs, src=0, **kw):
        if src == 1:
            if not handed:
                raise KeyboardInterrupt
            objs[0] = handed.pop(0)

    dist.broadcast_object_list.side_effect = broadcast
    argv = ["--gpu-label", "H100", "--kv-heads-per-rank", "1", "--layouts", "contig", "--tokens", "16", "1024", "4096"]
    with (
        mock.patch.dict(sys.modules, {"nixl": mock.MagicMock(), "nixl._api": mock.MagicMock()}),
        recorded_rows(probe) as rows,
        mock.patch.object(probe.signal, "signal"),
        pytest.raises(KeyboardInterrupt),
    ):
        probe.main([*argv, "--iters", "1"])
    assert [(r.table, r.key["tokens"]) for r in rows] == [("kv_transfer/H100_nixl.csv", t) for t in (16, 1024)]


def test_moe_routing_fit_survives_an_oom_on_the_last_size(monkeypatch):
    moe = import_without_torch("moe")
    monkeypatch.setattr(moe, "ROUTE_ELEMS", [128, 256, 512, 1024])
    monkeypatch.setattr(moe, "_time", lambda fn: fn())
    monkeypatch.setattr(moe, "vllm_version", lambda: "fixture")

    def kernel(rows, *args):
        if rows == 8:
            raise RuntimeError("out of memory")
        return lambda: 5.0 + rows

    monkeypatch.setattr(moe, "topk_softmax_call", kernel)
    fit = moe.sweep_routing("cpu")["vllm_topk_softmax"]
    assert fit["n_points"] == 3 and fit["floor_us"] == 5


def test_moe_emits_each_point():
    moe = import_without_torch("moe")
    argv = ["--gpu-label", "H100", "--geometries", "qwen3-30b-a3b", "--tp", "1", "--tokens", "1,2,4", "--skip-routing"]
    with (
        mock.patch.object(moe, "torch", mock.MagicMock()),
        mock.patch.object(moe, "_fused_experts", return_value=(mock.Mock(), mock.MagicMock())),
        mock.patch.object(moe._timing, "device_name", return_value="H100"),
    ):
        rows = rows_before_a_crash(moe, "_time", [5.0, 6.0], [*argv, "--max-mem-gb", "1000"])
    assert [(r.key["tokens"], r.value["latency_us"]) for r in rows] == [(1, 5.0), (2, 6.0)]


@contextlib.contextmanager
def softmax_without_gpu():
    """The softmax probe over a mock torch and a vLLM with only its flash interface (no _custom_ops)."""
    torch = with_documented_signatures(mock.MagicMock(name="torch"))
    torch.version.hip = None
    interface = types.ModuleType("vllm.vllm_flash_attn.flash_attn_interface")
    interface.flash_attn_varlen_func = mock.Mock(name="flash_attn_varlen_func")
    interface.is_fa_version_supported = lambda version: True
    fakes = {"torch": torch, "vllm": types.ModuleType("vllm"), interface.__name__: interface}
    with mock.patch.dict(sys.modules, {**fakes, "vllm.vllm_flash_attn": types.ModuleType("vllm.vllm_flash_attn")}):
        for name in ("softmax", "flash_attn", "_timing"):
            sys.modules.pop(f"quettabench.probes.{name}", None)
        yield importlib.import_module("quettabench.probes.softmax")


def test_flash_prefill_reports_mean_and_median():
    a = argparse.Namespace(gpu_label="H100", n_heads=32, n_kv_heads=8, head_dim=128, layers=32, fa_version=3)
    a.ncu = a.graph = False
    with softmax_without_gpu():
        flash = importlib.import_module("quettabench.probes.flash_attn")
        # One call of 31 ms among 1 ms ones: the median stays 1 ms, the mean is 2 ms.
        with (
            mock.patch.object(flash._timing, "time_once_ms", side_effect=[1.0] * (flash.REPS - 1) + [31.0]),
            mock.patch.multiple(flash._timing, sync=mock.DEFAULT, empty_cache=mock.DEFAULT),
        ):
            row = flash.FlashAttnProbe(a).prefill(1024)
    assert (row.value["flash_ms_median"], row.value["flash_ms_mean"], row.value["flash_full_model_ms"]) == (1, 2, 32)


def test_softmax_rows_units_and_timing():
    times = {"qk": 30.0, "softmax": 10.0, "pv": 60.0, "fused": 25.0}
    with softmax_without_gpu() as softmax:
        probe = softmax.SoftmaxProbe(softmax_args())
        probe.split_calls = lambda phase, n, batch: tuple(times)
        timer = mock.Mock(side_effect=lambda call: times.get(call, 50.0))
        with mock.patch.multiple(softmax, graph_median_us=timer, time_call=timer):
            decode = probe.run_point(("attention_split", "decode", 4096, 8))
            prefill = probe.run_point(("attention_split", "prefill", 2048, 1))
            sampler = probe.run_point(("standalone", "sampler", "torch.softmax", "decode", 8, 32000, None, "bfloat16"))
    split = (decode.value["unfused_us"], decode.value["softmax_share_pct"], decode.value["fused_over_unfused"])
    assert (decode.table, split) == ("softmax/RTX_attention_split.csv", (100.0, 10.0, 0.25))
    assert (decode.timing, prefill.timing, sampler.timing) == ("graph_replay", "eager", "eager")
    assert (decode.key["q_len"], decode.key["kv_len"], decode.key["batch"]) == (1, 4096, 8)
    assert (prefill.key["q_len"], prefill.key["kv_len"], prefill.key["causal"]) == (2048, 2048, False)
    # 8 x 32000 bf16 cast to a float32 copy (2 + 4 bytes each), then softmax over it (4 + 4): 3,584,000 bytes in 50 us.
    assert (sampler.table, sampler.key["out_dtype"]) == ("softmax/RTX_standalone.csv", "float32")
    assert sampler.value == {"latency_us": 50.0, "bytes": 3584000, "gb_per_s": 71.7}


def test_the_standalone_softmax_byte_model_counts_the_cast_a_non_float32_input_takes():
    with softmax_without_gpu() as softmax:
        # bf16 read, f32 copy written and read, f32 out written; a float32 input skips the cast.
        assert [softmax.softmax_bytes(8, 32000, dtype) // (8 * 32000) for dtype in ("bfloat16", "float32")] == [14, 8]


def test_kernel_fits_give_a_floor_in_us_and_a_bandwidth_in_gb_per_s():
    # moe routing: a 10 us floor plus 1 MB per 20 us is 50 GB/s.
    floor, gb_s = import_without_torch("moe").fit_affine([(1e6, 30.0), (2e6, 50.0), (3e6, 70.0)])
    assert (round(floor, 6), round(gb_s, 6)) == (10.0, 50.0)
    # elementwise residual_add on an RTX PRO 6000: the floor holds while L2 holds the data, through the knee after.
    mb = [1.6, 3.1, 6.3, 12.6, 25.2, 50.3, 100.7, 201.3, 402.7, 805.3, 1610.6, 3221.2]
    us = [7.14, 7.22, 7.23, 7.07, 7.14, 10.56, 16.74, 138.99, 271.26, 542.50, 1084.26, 2168.69]
    floor, gb_s = import_without_torch("elementwise").fit([m * 1e6 for m in mb], us)
    assert floor == 7.22 and 1450 < gb_s < 1520


def test_ncu_rows_group_by_launch_in_us():
    timing = import_without_torch("_timing")
    out = ncu_csv(
        (0, "flash_fwd_kernel", "gpu__time_duration.sum", "nsecond", "4,256"),
        (0, "flash_fwd_kernel", "sm__inst_executed_pipe_xu.sum", "inst", "1,024"),
        (2, "prefill_kernel", "gpu__time_duration.sum", "msecond", "1.25"),
        (2, "prefill_kernel", "launch__grid_size", "", "4"),
        (2, "prefill_kernel", "sm__inst_executed_pipe_xu.sum", "inst", "n/a"),
    )
    metrics = ("gpu__time_duration.sum", "sm__inst_executed_pipe_xu.sum")
    with mock.patch.object(timing.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, out, "")) as run:
        launches = timing.ncu_kernel_metrics("pass", "ncu", metrics)
        durations = timing.ncu_kernel_durations("pass", "ncu")
    assert run.call_args_list[0].args[0][3] == ",".join(metrics)
    assert launches == [
        ("flash_fwd_kernel", {metrics[0]: 4.256, metrics[1]: 1024.0}),
        ("prefill_kernel", {metrics[0]: 1250.0}),
    ]
    assert durations == [("flash_fwd_kernel", 4.256), ("prefill_kernel", 1250.0)]


def timing_on(available, hip=None):
    timing = import_without_torch("_timing")
    timing.torch.cuda = types.SimpleNamespace(is_available=lambda: available)
    timing.torch.version = types.SimpleNamespace(hip=hip)
    return timing


def test_backend_follows_the_torch_build_and_its_plugins():
    for available, hip, plugin, want in (
        (True, None, None, "cuda"),
        (True, "6.2", None, "rocm"),
        (False, None, None, "cpu"),
        (False, None, "torch_xla", "tpu"),
        (False, None, "torch_neuronx", "neuron"),
    ):
        timing = timing_on(available, hip)
        with mock.patch.object(timing.importlib.util, "find_spec", side_effect=lambda module: module == plugin):
            assert (timing.backend(), timing.device()) == (want, "cuda" if available else "cpu"), want


def test_event_time_warms_up_then_reduces_over_reps_on_cuda_events_or_else_the_wall_clock():
    timing = import_without_torch("_timing")
    # Every Event() is one mock, so each timed call reads the next elapsed time.
    event = mock.Mock(return_value=mock.Mock(elapsed_time=mock.Mock(side_effect=[1.0, 5.0, 3.0, 1.0, 5.0, 3.0])))
    timing.torch.cuda = types.SimpleNamespace(is_available=lambda: True, Event=event, synchronize=lambda: None)
    calls = []
    assert timing.event_time_us(lambda: calls.append(1), 2, 3, min) == 1000.0
    assert len(calls) == 5
    assert timing.event_time_us(lambda: None, 0, 3, statistics.median) == 3000.0
    timing = timing_on(False)
    calls.clear()
    assert timing.event_time_us(lambda: calls.append(1), 2, 3, len) == 3
    assert len(calls) == 5
    assert timing.graph_time_us(lambda: calls.append(1), warmup=1, reps=2, reduce=len) == 2
    assert timing.device_name() == "cpu"


@pytest.mark.parametrize(
    "name,flags,backend,said",
    [
        ("gemm", ["--ncu"], "rocm", "rocprofv3"),
        ("moe", [], "cpu", "moe runs on cuda, rocm, not cpu"),
        ("elementwise", [], "tpu", "elementwise runs on cuda, rocm, cpu, not tpu"),
        ("moe", [], "neuron", "moe runs on cuda, rocm, not neuron"),
        # export reads --append from probe_args as written; --app would append unseen.
        ("gemm", ["--app"], "cuda", "unrecognized arguments: --app"),
        ("moe", ["--backend", "flashinfer", "--dtype", "fp8"], "cuda", "--backend flashinfer supports bf16 only"),
        ("gemm", ["--dtype", "fp8", "--ncu"], "cuda", "no --ncu path"),
    ],
)
def test_probe_refuses_a_backend_or_flags_it_cannot_measure(name, flags, backend, said, capsys):
    probe = import_without_torch(name)
    with mock.patch.object(probe._timing, "backend", return_value=backend), pytest.raises(SystemExit) as stop:
        probe.main(["--gpu-label", "H100", *flags])
    # A backend refusal is the exit message; a flag refusal is argparse's error.
    assert said in f"{stop.value.code} {capsys.readouterr().err}"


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


def softmax_args(**over):
    args = dict(gpu_label="RTX", tables=["standalone", "attention_split"], n_heads=32, n_kv_heads=8, head_dim=128)
    args |= dict(head_config="tp1", fa_version=2, max_mem_gb=40.0, kv_axis=None, batch_axis=None)
    return argparse.Namespace(**{**args, **over})


def test_timed_softmax_takes_torch_documented_arguments_and_the_split_holds_two_score_sized_tensors():
    with softmax_without_gpu() as softmax:
        a = softmax_args()
        _, normalize, multiply, _ = softmax.SoftmaxProbe(a).split_calls("prefill", 1024, 1)
        softmax.torch.softmax.assert_not_called()
        normalize()
        multiply()
        scores = softmax.torch.empty.return_value
        # PV times the scores buffer as P, so the timed softmax's output is the only other score-sized tensor.
        assert softmax.torch.softmax.call_args.args[0] is scores and softmax.torch.matmul.call_args.args[0] is scores
        kv, score = 1024 * a.n_kv_heads * a.head_dim * 2, a.n_heads * 1024 * 1024 * 2
        queries = 1024 * a.n_heads * a.head_dim * 2
        assert softmax.unfused_gb(a, 1024, 1024, 1) == (4 * kv + 2 * score + 4 * queries) / 1e9


def test_softmax_ncu_table_runs_first():
    with softmax_without_gpu() as softmax:
        grid = softmax.SoftmaxProbe(softmax_args(tables=["standalone", "attention_split", "attention_mix"])).grid()
        assert next(grid)[0] == "attention_mix"


def test_a_vllm_whose_topk_softmax_takes_no_renormalize_argument_is_skipped_with_why(capsys):
    def topk_softmax(topk_weights, topk_ids, token_expert_indices, gating_output):
        raise AssertionError("a build without renormalize takes four arguments")

    with softmax_without_gpu() as softmax:
        sys.modules["vllm"]._custom_ops = types.SimpleNamespace(topk_softmax=topk_softmax)
        probe = softmax.SoftmaxProbe(softmax_args())
        row = probe.run_point(("standalone", "routing", "vllm.topk_softmax", "prefill", 1024, 64, 8, "bfloat16"))
    assert row.value["skipped"].startswith("RuntimeError: this vLLM's topk_softmax takes no renormalize argument")
    skip = "skip vllm.topk_softmax routing prefill 1024x64 bfloat16: RuntimeError: this vLLM's topk_softmax takes no "
    assert skip + "renormalize argument" in capsys.readouterr().out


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


def test_softmax_pipe_mix_reads_the_cheapest_call():
    with softmax_without_gpu() as softmax:
        with mock.patch.object(
            softmax._timing.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, fused_attention_csv(), ""),
        ):
            launches = softmax._timing.ncu_kernel_metrics("pass", "ncu", tuple(softmax.MIX_METRICS))
        value = softmax.pipe_mix(launches, reps=2)
        assert softmax.pipe_mix(launches[:4], reps=2) is None
        del launches[2][1]["sm__warps_active.avg.pct_of_peak_sustained_active"]  # the first combine kernel's n/a
        assert softmax.pipe_mix(launches, reps=2)["achieved_occupancy_pct"] == 40.0
    assert (value["kernels_per_call"], value["duration_us"], value["achieved_occupancy_pct"]) == (2, 12.0, 35.0)
    assert (value["xu_inst"], value["xu_inst_share_pct"], value["fma_inst_share_pct"]) == (120.0, 10.0, 29.17)


def test_one_shape_ncu_fails_on_is_a_miss_with_its_cause_and_no_counter_access_stops_the_sweep(capsys):
    gemm = import_without_torch("gemm")
    a = argparse.Namespace(ncu=True, ncu_bin="ncu", graph=False, dtype="bf16", gpu_label="H100", wide=False)
    with mock.patch.object(gemm, "torch", mock.MagicMock()):
        probe = gemm.GemmProbe(a, None)
    oom = "==ERROR== The application returned an error code (1)."
    launch = '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","nvjet_tst","gpu__time_duration.sum","ns","4000"'
    runs = [
        mock.Mock(returncode=1, stdout=f"==PROF== Connected\n{oom}\n", stderr="Traceback ... CUDA out of memory\n"),
        mock.Mock(returncode=0, stdout=launch + "\n", stderr=""),
    ]
    with mock.patch.object(gemm._timing.subprocess, "run", side_effect=runs):
        rows = [probe.run_point((4096, 4096, m)) for m in (8192, 1)]
    assert rows[0] is None and rows[1].value["latency_us"] == 4.0
    assert f"ncu MISS M=8192 N=4096 K=4096: {oom}" in capsys.readouterr().out
    denied = "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters"
    failed = mock.Mock(returncode=1, stdout="", stderr=f"{denied}\n")
    with mock.patch.object(gemm._timing.subprocess, "run", return_value=failed), pytest.raises(RuntimeError) as stop:
        probe.run_point((4096, 4096, 1))
    assert str(stop.value) == f"ncu: {denied}"


def test_ncu_metric_query_reads_exact_rollups(monkeypatch):
    timing = import_without_torch("_timing")
    run = mock.Mock(return_value=mock.Mock(stdout="  sm__some.avg.peak_sustained  text\nsm__other.sum  count"))
    monkeypatch.setattr(timing.subprocess, "run", run)
    assert timing.ncu_metric_names("ncu") == {"sm__some.avg.peak_sustained", "sm__other.sum"}
    assert run.call_args.args[0][-2:] == ["--query-metrics-mode", "all"]


def test_softmax_mix_keeps_the_listed_metrics():
    with softmax_without_gpu() as softmax:
        listed = {"gpu__time_duration.sum", "sm__inst_executed.sum", "sm__inst_executed_pipe_xu.sum"}
        with mock.patch.object(softmax._timing, "ncu_metric_names", return_value=listed):
            kept, missing = softmax.mix_metrics("ncu")
        with (
            mock.patch.object(softmax._timing, "ncu_metric_names", return_value=set()),
            pytest.raises(SystemExit, match="does not list gpu__time_duration.sum"),
        ):
            softmax.mix_metrics("ncu")
        unverified = set(softmax.UNVERIFIED_METRICS)
    assert kept == ("gpu__time_duration.sum", "sm__inst_executed.sum", "sm__inst_executed_pipe_xu.sum")
    assert "sm__warps_active.avg.pct_of_peak_sustained_active" in missing and not set(kept) & set(missing)
    assert "gpu__time_duration.sum" not in unverified and "sm__inst_executed_pipe_xu.sum" in unverified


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


def test_a_failed_pull_keeps_the_remote_dir(tmp_path, monkeypatch):
    host = FakeHost(pull_rc=23)
    with pytest.raises(SystemExit, match="kept"):
        remote(["gemm", "A100"], host, tmp_path, monkeypatch)
    assert not any("rm -rf" in c[-1] for c in host.calls)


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


def test_an_ok_run_records_its_own_flags_and_its_start():
    raised, doc, _ = recorded(["--gpu-label", "H100", "--out", "<TD>", "--wide"], measures)
    assert raised is None
    assert doc["summary"]["argv"][-1] == "--wide"
    assert doc["provenance"]["started"] == NOW.isoformat()


def test_a_main_returning_false_or_an_out_of_dash_records_no_run(tmp_path, monkeypatch):
    # A "-" taken for a dir would record under the working dir.
    monkeypatch.chdir(tmp_path)
    for out, main in ((str(tmp_path), lambda argv: False), ("-", lambda argv: None)):
        with mock.patch.object(sys, "argv", ["probe", "--gpu-label", "H100", "--out", out]):
            run_recorded(main, "gemm", now=NOW)
    assert list(tmp_path.rglob("run.json")) == []


def test_help_records_no_run():
    _, _, found = recorded(["--gpu-label", "H100", "--out", "<TD>", "--help"], import_without_torch("gemm").main)
    assert found == []


def test_a_probe_emits_each_measured_point_and_skips_none():
    class Grid(probes_base.Probe):
        def grid(self):
            return [1, 2, 3]

        def run_point(self, point):
            return None if point == 2 else ProbeRow("x", "x/A.csv", {"n": point}, {"us": 1}, "eager")

    writer = mock.Mock()
    cfg = Config(EngineCfg(), WorkloadCfg(), ModeCfg(), HardwareCfg(), run_name="x")
    with probes_base.run_config(cfg, writer):
        assert Grid().run() == 2
    assert [c.args[0].key for c in writer.probe_row.call_args_list] == [{"n": 1}, {"n": 3}]


@pytest.mark.parametrize("bad", ["../x", "/tmp", "a"])
def test_a_run_id_is_a_timestamp_not_a_path(bad):
    with pytest.raises(SystemExit, match="not a run id"):
        out_root(argparse.Namespace(out_dir="r", gpu_label="H100", run_id=bad), "gemm")


@pytest.mark.parametrize("name", sorted(p.stem for p in PROBES.glob("[!_]*.py") if p.stem != "base"))
def test_every_probe_main_takes_argv_defaulting_to_none(name):
    tree = ast.parse((PROBES / f"{name}.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert [a.arg for a in fn.args.args] == ["argv"]
    assert len(fn.args.defaults) == 1 and fn.args.defaults[0].value is None


def test_launch_vllm_hands_the_launcher_its_run_dir_and_timeout():
    with mock.patch("quettabench.engines.launcher.start") as start:
        launch_vllm(Path("/r/x"), "/w", port=1, max_model_len=8, prefix_caching=True, timeout_s=420)
    assert (start.call_args.args[1:], start.call_args.kwargs) == ((Path("/r/x"),), {"timeout_s": 420})


def test_a_run_probe_launches_with_the_runs_hardware():
    mode = ModeCfg(mode="probe", probe="serving_stage_split", probe_args="--gpu A")
    cfg = Config(EngineCfg(), WorkloadCfg(), mode, HardwareCfg(provision={"py": "/venv/bin/python"}), run_name="p")
    with mock.patch("quettabench.engines.launcher.start") as start:
        with probes_base.run_config(cfg):
            launch_vllm(Path("/r/x"), "/w", port=1, max_model_len=8, prefix_caching=False)
        launch_vllm(Path("/r/x"), "/w", port=1, max_model_len=8, prefix_caching=False)
    ran, after = (call.args[0].server_argv[0] for call in start.call_args_list)
    assert (ran, after) == ("/venv/bin/vllm", str(Path(sys.executable).with_name("vllm")))


def test_stage_split_requests_carry_the_api_key(tmp_path):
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

    with mock.patch.object(aiohttp, "ClientSession", Session), pytest.raises(Stop):
        asyncio.run(stage.run_sweep("http://h:1", "llama", [8], [0], 1, tmp_path / "split.csv", api_key="sk-live"))
    assert made[0]["headers"] == {"Authorization": "Bearer sk-live"}
    assert "Bearer test" not in (PROBES / "serving_stage_split.py").read_text()


def test_the_nsys_command_takes_the_key_from_the_env(capsys):
    stage.main(["--model", "/w", "--emit-nsys-cmd", "--api-key", "sk-live", "--out", "x.csv"])
    printed = capsys.readouterr().out
    assert "sk-live" not in printed and "VLLM_API_KEY" in printed


def test_stage_split_needs_out_so_its_run_is_recorded(capsys):
    # Reached only by a sweep that went ahead without --out; kept off the network.
    with (
        mock.patch.object(stage, "run_sweep", side_effect=AssertionError("swept without --out")),
        pytest.raises(SystemExit) as stop,
    ):
        stage.main(["--model", "/w", "--no-launch"])
    assert stop.value.code == 2
    assert "H100" not in (PROBES / "serving_stage_split.py").read_text().split("def main")[1]


def test_emitting_the_nsys_command_records_no_run(tmp_path, capsys):
    out = tmp_path / "split" / "serving_stage_split_H100.csv"
    with mock.patch.object(sys, "argv", ["probe", "--model", "/w", "--emit-nsys-cmd", "--out", str(out)]):
        run_recorded(stage.main, "serving_stage_split", file_flag="--out", now=NOW)
    assert list(tmp_path.iterdir()) == []


def test_gemm_ncu_passes_its_ncu_binary_to_the_shared_parser():
    gemm = import_without_torch("gemm")
    with mock.patch.object(gemm._timing, "ncu_kernel_durations", return_value=[("nvjet_tst_64x8", 5.0)]) as durations:
        gemm.ncu_gemm_min_us(1, 4096, 4096, "/opt/ncu")
    assert durations.call_args.args[1] == "/opt/ncu"
    assert "Metric Value" not in (PROBES / "gemm.py").read_text()


def test_moe_rotates_routings():
    moe = import_without_torch("moe")
    seen = []
    run = moe._rotate(lambda weights, ids: seen.append((weights, ids)), [("w0", "t0"), ("w1", "t1")])
    for _ in range(3):
        run()
    assert seen == [("w0", "t0"), ("w1", "t1"), ("w0", "t0")]


def test_ncu_without_counter_access_raises_its_error_when_it_exits_0():
    timing = import_without_torch("_timing")
    denied = "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters"
    for stdout, stderr in ((denied, ""), ("", denied)):
        with mock.patch.object(
            timing.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout, stderr)
        ):
            with pytest.raises(RuntimeError, match="ERR_NVGPUCTRPERM"):
                timing.ncu_kernel_durations("pass", "ncu")


@pytest.mark.parametrize(
    "name,flags,said",
    [
        # export reads --append from probe_args as written; --app would append unseen.
        pytest.param("moe", ["--app"], "unrecognized", id="moe-app"),
        pytest.param("moe", ["--geometries", "nope"], "unknown --geometries", id="moe-geometries"),
        pytest.param("gemm", ["--model-shapes", "nope"], "unknown --model-shapes", id="gemm-model-shapes"),
        pytest.param("moe", ["--routing"], "--model", id="moe-routing-without-model"),
    ],
)
def test_bad_probe_flags_fail_at_parse_time(name, flags, said, capsys):
    with pytest.raises(SystemExit) as stop:
        import_without_torch(name).main(["--gpu-label", "H100", *flags])
    assert stop.value.code == 2 and said in capsys.readouterr().err


@pytest.mark.parametrize(
    "name,flags,said",
    [
        pytest.param("gemm", ["--dtype", "fp8"], "gemm --dtype fp8 runs on cuda, not cpu", id="gemm-fp8"),
        pytest.param(
            "elementwise", ["--vllm"], "elementwise --vllm runs on cuda, rocm, not cpu", id="elementwise-vllm"
        ),
    ],
)
def test_a_flag_that_needs_a_gpu_is_refused_on_cpu(name, flags, said):
    probe = import_without_torch(name)
    with mock.patch.object(probe._timing, "backend", return_value="cpu"), pytest.raises(SystemExit, match=said):
        probe.main(["--gpu-label", "H100", *flags])


def test_empty_cache_and_set_device_leave_torch_cuda_alone_without_a_gpu():
    timing = timing_on(False)
    assert (timing.empty_cache(), timing.set_device(0)) == (None, None)


def test_output_args_take_no_abbreviation():
    ap = argparse.ArgumentParser()
    probes_base.add_output_args(ap)
    for argv in (["--gpu-l", "H100"], ["--gpu", "H100", "--ru", "x"]):
        with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            ap.parse_args(argv)
    assert ap.parse_args(["--gpu", "H100"]).gpu_label == "H100"


@pytest.mark.parametrize(
    "probe,out",
    [
        pytest.param(stage, ["--out", "x.csv"], id="serving_stage_split"),
        pytest.param(grid, ["--out-raw", "r", "--out-summary", "s"], id="serving_decode_grid"),
    ],
)
def test_probes_without_output_args_take_no_abbreviation_either(probe, out, capsys):
    # Reached only if --mod were taken for --model; kept off the network.
    taken = AssertionError("--mod was taken for --model")
    with (
        mock.patch.object(stage, "run_sweep", side_effect=taken),
        mock.patch.object(grid, "warmup_and_verify_eos", side_effect=taken),
        pytest.raises(SystemExit) as stop,
    ):
        probe.main(["--mod", "/w", "--no-launch", *out])
    assert stop.value.code == 2 and "unrecognized" in capsys.readouterr().err


def test_record_dir_takes_no_abbreviation(tmp_path):
    run = "20260101T000000.000000Z"
    argv = ["--run-id", run, "--gpu-label", "H100", "--out", str(tmp_path / "a"), "--out-d", str(tmp_path / "b")]
    assert probes_base.record_dir("flash_attn", argv) == tmp_path / "a" / "flash_attn" / run


def argparse_flags(probe: Path) -> set[str]:
    """Every --flag the file's parsers add, with add_output_args's when the file calls it."""
    flags = set()
    if probe.name != "base.py" and "add_output_args" in probe.read_text():
        flags |= argparse_flags(PROBES / "base.py")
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


def declared_backends(path):
    """The (probe, backends...) of every plain require_backend call in the file."""
    calls = (n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call))
    return [
        tuple(a.value for a in c.args)
        for c in calls
        if getattr(c.func, "attr", None) == "require_backend" and all(isinstance(a, ast.Constant) for a in c.args)
    ]


def inline_imports_without_a_reason(path: Path) -> list[str]:
    """Imports inside a function with no comment naming the import beside or above them, nor a docstring saying so."""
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


@pytest.mark.parametrize("name", ["chunked_prefill_attn", "flash_attn", "gemm", "moe", "reparallel"])
def test_a_probe_run_writes_only_the_rows_it_measured(name):
    source = (PROBES / f"{name}.py").read_text()
    assert "prior_table" not in source
    assert "prior" not in ast.dump(ast.parse(source)).lower()
    assert not hasattr(probes_base, "prior_table")


def test_no_probe_starts_a_process():
    for path in sorted(PROBES.glob("*.py")):
        calls = {
            f"{n.func.value.id}.{n.func.attr}"
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
        }
        allowed = {"launcher.start"} if path.name == "base.py" else set()
        assert not calls & ({"subprocess.Popen", "launcher.start"} - allowed), path.name


# moe's and elementwise's sets are pinned by test_probe_refuses_a_backend_or_flags_it_cannot_measure.
SUPPORTED = {
    "gemm": ("cuda", "rocm", "cpu"),
    "gdn": ("cuda", "rocm"),
    "flash_attn": ("cuda", "rocm"),
    "chunked_prefill_attn": ("cuda", "rocm"),
    "collective": ("cuda", "rocm"),
    "reparallel": ("cuda", "rocm"),
    "vllm_allreduce": ("cuda",),
}


@pytest.mark.parametrize("name", sorted(SUPPORTED))
def test_each_probe_declares_its_backends(name):
    assert (name, *SUPPORTED[name]) in declared_backends(PROBES / f"{name}.py")


def test_kv_transfer_declares_cuda_only():
    assert ("kv_transfer", "cuda") in declared_backends(PROFILING / "kv_transfer.py")


def test_only_the_timing_layer_calls_torch_cuda():
    files = [*PROBES.glob("*.py"), *PROFILING.glob("*.py")]
    assert len(files) > 10
    assert [f.name for f in files if f.name != "_timing.py" and "torch.cuda" in f.read_text()] == []


# The other probes import on CPU, in test_imports.py or against the fakes above.
@pytest.mark.parametrize("name", ["chunked_prefill_attn", "gdn"])
def test_sibling_helper_imports_resolve(name):
    for node in ast.walk(ast.parse((PROBES / f"{name}.py").read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quettabench.probes."):
            helper = PROBES / f"{node.module.rsplit('.', 1)[-1]}.py"
            assert helper.is_file(), f"{name} imports {node.module}, no {helper.name}"
            missing = {alias.name for alias in node.names} - defined_names(helper)
            assert not missing, f"{name} imports {sorted(missing)} from {node.module}, not defined there"


def test_probes_import_their_siblings_at_the_top():
    for probe in sorted(PROBES.glob("*.py")):
        text = probe.read_text()
        assert "noqa: PLC0415" not in text, probe.name
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = [n.module for n in ast.walk(node) if isinstance(n, ast.ImportFrom)]
                assert not any(m and m.startswith("quettabench.probes._") for m in inner), f"{probe.name}:{node.name}"


def test_every_inline_import_states_why():
    bare = []
    for path in sorted([*PROBES.glob("*.py"), *PROFILING.rglob("*.py")]):
        assert "noqa: PLC0415" not in path.read_text(), path.name
        bare += inline_imports_without_a_reason(path)
    assert bare == []


def test_moe_docstrings_name_only_real_backends():
    assert set(re.findall(r"--backend (\w+)", (PROBES / "moe.py").read_text())) <= {"triton", "flashinfer"}


def recipe_blocks(justfile: Path) -> list[str]:
    """Each unindented line of the justfile with the indented lines under it."""
    return re.split(r"\n(?=\S)", justfile.read_text().replace("\\\n", " "))


def probe_invocations() -> list[tuple[Path, set[str]]]:
    out = []
    for block in recipe_blocks(JUSTFILE):
        probes = [PROBES / f"{m}.py" for m in re.findall(r"-m quettabench\.probes\.([a-z0-9_]+)", block)]
        probes += [PROFILING / f"{m}.py" for m in re.findall(r"-m quettabench\.profiling\.([a-z0-9_]+)", block)]
        flags = {t for t in block.split() if t.startswith("--") and t != "--" and "=" not in t}
        out.extend((probe, flags) for probe in probes)
    return out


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
            missing = flags - argparse_flags(PROBES / f"{probe}.py")
            if missing:
                found.append(f"{where} {probe} lacks {sorted(missing)}")
        for recipe in re.findall(r"`just (?:[a-z_]+=\S+ )*([a-z][a-z0-9-]*)", line):
            if recipe not in recipes:
                found.append(f"{where} no recipe {recipe}")
        for script in re.findall(r"((?:quettabench/)?(?:profiling|scripts)/[\w./-]+\.py)", line):
            if not (ROOT / script).exists():
                found.append(f"{where} no {script}")
    return found


def test_recipe_probes_exist_and_accept_their_flags():
    invocations = probe_invocations()
    assert invocations, "no probe invocations found in the justfile"
    for probe, flags in invocations:
        assert probe.is_file(), f"justfile invokes {probe.name} but {probe} is missing"
        missing = sorted(flags - argparse_flags(probe))
        assert not missing, f"{probe.name} does not define recipe flags: {missing}"


def test_remote_recipe_is_one_line_into_base():
    block = next(b for b in recipe_blocks(JUSTFILE) if b.startswith("remote-probe "))
    body = [ln.strip() for ln in block.splitlines()[1:] if ln.strip() and not ln.strip().startswith("#")]
    assert len(body) == 1 and "-m quettabench.probes.base remote-probe" in body[0], body
    assert "rm -rf" not in block and "/tmp/qbench-probes" not in block


def test_the_justfile_passes_remote_probe_args_as_they_are():
    assert "set positional-arguments" in JUSTFILE.read_text()
    block = next(b for b in recipe_blocks(JUSTFILE) if b.startswith("remote-probe "))
    assert block.rstrip().endswith('-- "$@"') and "{{args}}" not in block


def test_runbook_commands_still_run_here():
    assert [d for path in RUNBOOKS for d in runbook_drift(path)] == []


def run_on_cpu(tmp_path, name, *flags):
    """A child with no visible GPU, so a GPU box runs the cpu path too."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "-m", f"quettabench.probes.{name}", "--gpu-label", "T", "--out", str(tmp_path), *flags]
    subprocess.run(cmd, check=True, cwd=ROOT, env=env, capture_output=True)
    return [json.loads(line) for f in tmp_path.rglob("rows.jsonl") for line in f.read_text().splitlines()]


def test_elementwise_and_gemm_run_on_cpu_through_the_device_layer(tmp_path):
    pytest.importorskip("torch")
    elementwise = run_on_cpu(tmp_path / "e", "elementwise", "--max-mem-gb", "0.01")
    assert {r["key"]["entry"] for r in elementwise} == {"rmsnorm", "silu_mul", "rotary_emb", "residual_add"}
    gemm = run_on_cpu(tmp_path / "g", "gemm", "--pairs", "8:8", "--m-axis", "1,4")
    assert sorted(r["key"]["M"] for r in gemm) == [1, 4]
    assert all(r["value"]["latency_us"] > 0 for r in gemm)


class Pulls(FakeHost):
    def __init__(self, record, **kw):
        super().__init__(**kw)
        self.record = record

    def pulled(self, local):
        run = local / "gemm" / RUN
        run.mkdir(parents=True)
        (run / "run.json").write_text(self.record)


def test_remote_probe_ships_what_base_imports():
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
    with pytest.raises(SystemExit, match="probe exit 5"):
        remote(["gemm", "A100"], FakeHost(probe_rc=5, pull_rc=23), tmp_path, monkeypatch)


def test_the_pulled_run_is_stamped_on_the_local_clock(tmp_path, monkeypatch):
    """The remote clock may be skewed: pulled gets this machine's clock."""
    remote(["gemm", "A100"], Pulls(json.dumps({"provenance": {"finished": "2099-01-01"}})), tmp_path, monkeypatch)
    doc = json.loads((tmp_path / "results" / "probes" / "A100" / "gemm" / RUN / "run.json").read_text())
    assert doc["provenance"]["finished"] == "2099-01-01" and "remote_finished" not in doc["provenance"]
    assert datetime.fromisoformat(doc["provenance"]["pulled"]) < datetime(2099, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "record", [pytest.param("{", id="not-json"), pytest.param('{"provenance": null}', id="provenance-null")]
)
def test_a_bad_pulled_run_json_warns_and_the_remote_dir_still_goes(record, tmp_path, monkeypatch, capsys):
    host = Pulls(record, probe_rc=2)
    assert remote(["gemm", "A100"], host, tmp_path, monkeypatch) == 2
    assert RUN in capsys.readouterr().err
    assert host.calls[-1] == [*SSH, f"rm -rf {host.rdir}"]


def test_probe_args_pass_through_intact(tmp_path, monkeypatch):
    host = FakeHost()
    remote(["--", "gemm", "A100", "--model-shapes", 'a b$c"d'], host, tmp_path, monkeypatch)
    assert host.calls[2][-1].endswith("--model-shapes 'a b$c\"d'")


if __name__ == "__main__":
    unittest.main()
