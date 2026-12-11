"""qbench run without a GPU: dry runs, sweeps, probe runs, run dir rules."""

import contextlib
import errno
import fcntl
import functools
import hashlib
import io
import json
import os
import shutil
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import huggingface_hub
import pytest
import yaml

from data import truncate_checkpoint
from quettabench import cli, runner
from quettabench.config import loader
from quettabench.config.schema import Config, ConfigError, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.engines import launcher
from quettabench.engines.base import LaunchSpec
from quettabench.metrics import results
from quettabench.metrics.results import RunStopped
from quettabench.probes.base import ProbeRow, emit
from tests.contracts import helpers, test_compare_contracts as comparisons
from tests.golden._harness import REPO

EMPTY_ENV = mock.patch.dict(os.environ, {}, clear=True)


def setUpModule():
    """An empty env so a caller's NCCL_*, GPU_UTIL or CUDA_VISIBLE_DEVICES never moves a result."""
    EMPTY_ENV.start()


def tearDownModule():
    EMPTY_ENV.stop()


RUNS = sorted((REPO / "configs" / "runs").glob("*.yaml"))
LLAMA = REPO / "configs" / "runs" / "llama.yaml"
REFUSED = {
    "qwen": "attention=hybrid needs kv_bytes_per_token",
    "xval-llama-terminalbench": "workload.trace=terminalbench89 needs workload.trace_root",
}


def qbench(*argv):
    """stdout, and the exit: a refusal's message, a failed run's exit code, or None."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), mock.patch("shutil.which", return_value=None):
        try:
            code = cli.main(list(argv))
        except SystemExit as e:
            return out.getvalue(), str(e.code)
    return out.getvalue(), str(code) if code else None


@contextlib.contextmanager
def scratch_configs(name, run):
    with tempfile.TemporaryDirectory() as td:
        configs = Path(td, "configs")
        shutil.copytree(REPO / "configs", configs)
        path = configs / "runs" / f"{name}.yaml"
        path.write_text(yaml.safe_dump(run))
        yield path, Path(td)


def load(*sets):
    (cfg,) = loader.load(LLAMA, ["engine.model=/w", *sets], env={})
    return cfg


def handle_at(spec, out, **kw):
    """launcher.start for a server that is never contacted."""
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "engine.json").write_text("{}")
    return launcher.Handle("vllm", "http://127.0.0.1:1", 1, Path(out), mock.Mock(), gpu="Test GPU")


def hashed_trace(cfg, *args, **kwargs):
    """build_trace for a run that never reads its trace: a stand-in carrying the sha256 a trace takes of its file."""
    path = runner.trace_file(cfg)
    trace = mock.MagicMock()
    trace.file_sha256 = runner.sha256_file(path) if path and os.path.isfile(path) else None
    return trace


def measuring_probe():
    """A probe module whose main records one row, as every probe run that measured something does."""
    probe = mock.Mock()
    probe.main.side_effect = lambda argv: emit(ProbeRow("fake", "fake/A100.csv", {"n": 1}, {"us": 2.0}, "eager"))
    return probe


class DryRun(unittest.TestCase):
    def test_every_run_yaml(self):
        for path in RUNS:
            with self.subTest(path.stem), tempfile.TemporaryDirectory() as td:
                out, exit_msg = qbench(
                    "run", str(path), "--dry-run", "--allow-unverified", "--set", "engine.model=/w", "--results-dir", td
                )
                self.assertEqual(list(Path(td).iterdir()), [])
                if path.stem in REFUSED:
                    self.assertIn(REFUSED[path.stem], exit_msg)
                    continue
                self.assertIsNone(exit_msg)
                lines = out.splitlines()
                self.assertEqual(lines[0], f"== {path.stem}")
                self.assertIn("engine.model = '/w'  (cli)", lines)
                self.assertIn("spec.adapter = 'vllm'", lines)

    def test_refusal_is_the_exit_message(self):
        _, exit_msg = qbench("run", str(LLAMA), "--dry-run", "--set", "engine.model=/w", "--set", "mode.grid=nope")
        self.assertIn("unknown grid 'nope'", exit_msg)


class Launch(unittest.TestCase):
    def test_mode_only_points_share_a_server(self):
        run = {"model": "llama31_8b", "workload": {"source": "chat-singleturn"}, "hardware": {"visible_devices": "0"}}
        for reset in (True, False):
            mode = {"mode": {"reset_prefix_cache": reset}, "matrix": {"mode.concurrency": [1, 4, 16]}}
            with (
                self.subTest(reset=reset),
                scratch_configs("sweep", {**run, **mode}) as (path, td),
                mock.patch.object(runner, "model_disk", wraps=runner.model_disk) as disk,
                mock.patch.object(runner.launcher, "start", side_effect=handle_at) as started,
                mock.patch.object(launcher.Handle, "stop") as stop,
                mock.patch.object(runner, "build_trace"),
                mock.patch.object(runner, "RunWriter"),
                mock.patch.object(runner, "finalize_run"),
                mock.patch.object(runner.serve, "run") as served,
                contextlib.nullcontext() if reset else self.assertRaisesRegex(ConfigError, "reset_prefix_cache=true"),
            ):
                runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True, reuse_server=True)
            if reset:
                self.assertEqual((started.call_count, served.call_count, stop.call_count), (1, 3, 1))
                self.assertEqual(disk.call_count, 1)

    def test_an_attached_server_records_what_it_answered_and_not_the_clients_env(self):
        run = {"model": "llama31_8b", "workload": {"source": "test"}, "hardware": {"launcher": "attach"}}

        def attach(spec, out, **kw):
            Path(out).mkdir(parents=True, exist_ok=True)
            return launcher.Attached(Path(out), "http://127.0.0.1:1", served_models=["m"], server_version="0.31.0")

        with (
            scratch_configs("att", run) as (path, td),
            mock.patch.object(runner.launcher, "attach", side_effect=attach),
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter") as writer,
            mock.patch.object(runner, "finalize_run"),
            mock.patch.object(runner.serve, "run"),
        ):
            writer.return_value.provenance = prov = {}
            runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True)
        self.assertEqual(
            [prov[k] for k in ("launch_env", "inherited_env", "weights_revision", "server_env")],
            [None, None, None, "unknown (attached)"],
        )
        self.assertEqual(prov["attached_server"]["version"], "0.31.0")
        self.assertNotIn("preflight", prov)
        self.assertEqual((prov["server_observed"]["version"], prov["server_observed"]["models"]), (None, []))

    def test_recorded_gpu_in_process_and_attach(self):
        for launcher_kind, grid, expected in (("local", "smoke", "selected"), ("attach", "null", "")):
            outputs = "text" if grid == "smoke" else "none"
            cfg = load(
                f"hardware.launcher={launcher_kind}",
                f"mode.grid={grid}",
                f"mode.return_outputs={outputs}",
                "hardware.visible_devices=0",
            )
            adapter = runner.base.get(cfg.engine.name)
            with (
                self.subTest(launcher=launcher_kind),
                mock.patch.dict(os.environ),
                tempfile.TemporaryDirectory() as d,
                mock.patch.object(launcher, "accelerator", return_value=("selected", None)) as accelerator,
                mock.patch.object(launcher, "idle_gpus", return_value="0"),
                mock.patch.object(launcher, "attach", side_effect=RuntimeError("attach failed")),
                mock.patch.object(launcher, "start", side_effect=AssertionError("unexpected managed server")),
                mock.patch.object(adapter, "driver", return_value=SimpleNamespace(version="test")),
                mock.patch.object(runner, "build_trace", side_effect=hashed_trace),
                mock.patch.object(runner.serve, "run", side_effect=lambda t, driver, m, w, workload: w.finish({})),
            ):
                target = Path(d, "run")
                if launcher_kind == "attach":
                    with self.assertRaisesRegex(RuntimeError, "attach failed"):
                        runner.run_one(cfg, target)
                    accelerator.assert_not_called()
                else:
                    runner.run_one(cfg, target)
                record = json.loads((target / "run.json").read_text())
                self.assertEqual(record["provenance"].get("gpu", ""), expected)

    def test_in_process_points_need_pinned_gpus_and_one_setup(self):
        grid = {
            "model": "llama31_8b",
            "workload": {"kind": "grid"},
            "mode": {"grid": "smoke", "return_outputs": "text"},
        }
        probe = {"mode": {"mode": "probe", "probe": "gemm", "probe_args": "--gpu-label A100"}}
        utils = {"engine.gpu_util": [0.8, 0.9]}
        for run, matrix, sets, refused in (
            (grid, {"engine.tp": [1, 2]}, [], "one process cannot change them"),
            (grid, utils, [], "set hardware.visible_devices"),
            (grid, utils, ["hardware.visible_devices=0"], None),
            (probe, {"hardware.visible_devices": ["0", "1"]}, [], "one process cannot change"),
        ):
            with (
                self.subTest(matrix=matrix, sets=sets),
                scratch_configs("p", {**run, "matrix": matrix}) as (path, td),
                mock.patch.object(runner, "run_one") as run_one,
            ):
                with self.assertRaisesRegex(ConfigError, refused) if refused else contextlib.nullcontext():
                    runner.main(path, ["engine.model=/w", *sets], results_dir=td, allow_unverified=True)
                self.assertEqual(run_one.call_count, 0 if refused else 2)

    def test_vllm_model_redirect_withholds_the_scored_checkpoint(self):
        key, redirect = "VLLM_MODEL_REDIRECT_PATH", "/redirect.json"
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text("{}")
            helpers.write_safetensors(Path(model, "model.safetensors"), "w")
            for shell, option, withheld in (("", "", False), (redirect, "", True), ("", redirect, True)):
                spec = LaunchSpec("vllm", engine_kwargs={"model": model}, env={key: option})
                writer = SimpleNamespace(provenance={})
                with self.subTest(shell=shell, option=option), mock.patch.dict(os.environ, {key: shell}):
                    runner.pin_scored_weights(spec, None, writer)
                    scored, why = writer.provenance["scored_checkpoint"], writer.provenance["scored_checkpoint_why"]
                    self.assertEqual(writer.provenance["scored_checkpoint_rule"], "checkpoint-allowlist-v2")
                    self.assertEqual((scored is None, key in (why or "")), (withheld, withheld))
                    self.assertTrue(withheld or scored.startswith("sha256:"))

    def test_hub_checkpoint_needs_complete_tree(self):
        repo, revision = "org/example", "a" * 40
        with tempfile.TemporaryDirectory() as home:
            store = Path(home, "hub", "models--org--example")
            root = store / "snapshots" / revision
            (root / "docs").mkdir(parents=True)
            (store / "refs").mkdir()
            (store / "refs" / "main").write_text(revision)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors").write_bytes(b"weights")
            readme = root / "docs" / "readme.md"
            readme.write_text("help")

            def scored():
                self.assertEqual(runner.serve.weights_revision(repo, None, home)[0], revision)
                writer = SimpleNamespace(provenance={})
                for adapter in ("vllm", "reference"):
                    spec = LaunchSpec(adapter, engine_kwargs={"model": repo})
                    kw = runner.pin_scored_weights(spec, revision, writer, Path(home)).engine_kwargs
                    self.assertEqual((kw["model"], kw["revision"]), (str(root), revision))
                    if adapter == "reference":
                        self.assertTrue(kw["local_files_only"])
                return writer.provenance["scored_checkpoint"], writer.provenance["scored_checkpoint_why"] or ""

            self.assertIn("tree", scored()[1])
            if not hasattr(huggingface_hub, "get_cached_repo_tree"):
                self.skipTest("this Hub client cannot verify a complete snapshot")
            tree = {}
            for path in filter(Path.is_file, root.rglob("*")):
                data = path.read_bytes()
                blob_id = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
                tree[path.relative_to(root).as_posix()] = {"blob_id": blob_id, "size": len(data)}
            (store / "trees").mkdir()
            (store / "trees" / f"{revision}.json").write_text(json.dumps({"format_version": 1, "files": tree}))
            self.assertEqual(scored(), (f"hub:{repo}@{revision}", ""))
            readme.write_text("same")
            self.assertIn("blob differs", scored()[1])
            readme.write_text("truncated")
            self.assertEqual((scored()[0], "incomplete" in scored()[1]), (None, True))
            readme.write_text("help")
            (root / "extra.safetensors").touch()
            self.assertEqual((scored()[0], "tree" in scored()[1]), (None, True))


SHELL = {
    "PATH": "/venv/bin:/usr/bin",
    "CUDA_VISIBLE_DEVICES": "7",
    "VLLM_LOGGING_LEVEL": "DEBUG",
    "HF_TOKEN": "hf_secret",
    "SSH_AUTH_SOCK": "/tmp/agent",
}


class ControlledServerEnv(unittest.TestCase):
    def launch(self, *sets):
        prov: dict = {}
        cfg = load("hardware.visible_devices=1", "mode.grid=null", *sets)
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, SHELL, clear=True),
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner.serve, "run"),
        ):
            runner.serve_one(cfg, Path(td), set(), mock.Mock(provenance=prov))
        spec = start.call_args.args[0]
        argv = spec.child_argv(list(spec.server_argv))
        given = dict(a.split("=", 1) for a in argv[2 : argv.index(spec.server_argv[0])] if "=" in a)
        return spec, argv, given, start.call_args.kwargs["gpus"], prov

    def test_a_controlled_server_starts_from_an_empty_environment(self):
        _, argv, given, _, prov = self.launch("hardware.backend=cuda", "engine.env={VLLM_USE_RUST_FRONTEND: 1}")
        self.assertEqual(argv[:2], ["env", "-i"])
        self.assertEqual(given["PATH"], "/venv/bin:/usr/bin")
        self.assertEqual(given["VLLM_USE_RUST_FRONTEND"], "1")  # engine.env on top
        self.assertEqual(given["CUDA_VISIBLE_DEVICES"], "1")  # the run's pin beats the shell's 7
        self.assertNotIn("SSH_AUTH_SOCK", given)
        self.assertEqual(prov["server_env"], "controlled")
        self.assertEqual(prov["launch_env"], runner.redact(given))
        self.assertEqual(prov["launch_env"]["HF_TOKEN"], "REDACTED")
        self.assertIsNone(prov["inherited_env"])

    def test_inherit_keeps_the_shell_and_records_what_it_passes(self):
        spec, argv, _, _, prov = self.launch("hardware.backend=cuda", "hardware.server_env=inherit")
        self.assertFalse(spec.env_clear)
        self.assertNotEqual(argv[1], "-i")
        self.assertEqual(prov["server_env"], "inherit")
        self.assertEqual(prov["inherited_env"]["VLLM_LOGGING_LEVEL"], "DEBUG")

    def test_engine_env_beats_collective(self):
        _, _, env, _, _ = self.launch("hardware.collective.NCCL_ALGO=Ring", "engine.env.NCCL_ALGO=Tree")
        self.assertEqual(env["NCCL_ALGO"], "Tree")

    def test_cpu_server_hides_gpus(self):
        _, argv, given, gpus, _ = self.launch("hardware.backend=cpu", "engine.env={CUDA_VISIBLE_DEVICES: '9'}")
        self.assertEqual((argv[:2], gpus), (["env", "-i"], ""))
        self.assertEqual((given["CUDA_VISIBLE_DEVICES"], given["NVIDIA_VISIBLE_DEVICES"]), ("", "void"))


@mock.patch.dict(os.environ, {}, clear=True)  # run_probe exports CUDA_VISIBLE_DEVICES into os.environ
class FailureRecord(unittest.TestCase):
    def test_failed_setup_is_recorded(self):
        targets = {
            "start": (runner.launcher, "start", ()),
            "translate": (runner.base.get("vllm"), "translate", ()),
            "idle_gpus": (runner.launcher, "idle_gpus", ("hardware.backend=cuda", "hardware.visible_devices=null")),
            "export": (runner.env_map, "export", ("mode.grid=llama_single", "mode.return_outputs=text")),
        }
        for name, (obj, attr, sets) in targets.items():
            with (
                self.subTest(name),
                mock.patch.object(obj, attr, side_effect=OSError(name)),
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(runner, "build_trace"),
                mock.patch.object(runner.serve, "run"),
            ):
                out = Path(td, "run")
                with self.assertRaises(OSError):
                    runner.run_one(load("mode.grid=null", "hardware.visible_devices=0", *sets), out)
                status = json.loads((out / "run.json").read_text())["run_status"]
                self.assertEqual(status, {"status": "failed", "reason": f"OSError: {name}"})
                self.assertEqual(sorted(p.name for p in out.iterdir()), ["requests.jsonl", "run.json"])

    def test_a_probe_run_that_records_nothing_fails(self):
        why = "fake: the run recorded no rows and wrote no output of its own, so it measured nothing"
        with (
            scratch_configs("p", {"mode": {"mode": "probe", "probe": "fake"}}) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": mock.Mock()}),
        ):
            out, exit_msg = qbench("run", str(path), "--allow-unverified", "--results-dir", str(td / "results"))
            status = json.loads((td / "results" / "p" / "run.json").read_text())["run_status"]
        self.assertEqual((exit_msg, status), ("1", {"status": "failed", "reason": why}))
        self.assertIn(f"FAILED p (failed): {why}", out)


@mock.patch.dict(os.environ, {}, clear=True)
class RunDir(unittest.TestCase):
    def test_a_run_dir_is_refused_without_overwrite_unless_its_run_failed(self):
        with (
            scratch_configs("p", {"mode": {"mode": "probe", "probe": "fake"}}) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": measuring_probe()}),
        ):
            out = td / "results" / "p"
            out.mkdir(parents=True)
            argv = ("run", str(path), "--allow-unverified", "--results-dir", str(td / "results"))
            # An ok run here holds no config, so it is not this point's.
            for status, refused in (
                (None, True),
                ("failed", False),
                ("aborted", False),
                ("ok", True),
                ("partial", True),
            ):
                (out / "run.json").write_text(json.dumps({"run_status": {"status": status}}) if status else "")
                (out / "requests.jsonl").write_text("old\n")
                _, exit_msg = qbench(*argv)
                with self.subTest(status):
                    self.assertEqual("already holds a run" in (exit_msg or ""), refused)
                    self.assertEqual((out / "requests.jsonl").read_text(), "old\n" if refused else "")
                    if status is None:
                        self.assertIn("(no readable run.json: a run still going, or one killed); remove", exit_msg)
            (out / "server.log").write_text("old\n")
            self.assertIsNone(qbench(*argv, "--overwrite")[1])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["requests.jsonl", "rows.jsonl", "run.json"])

    def test_a_dir_qbench_did_not_make_is_never_emptied(self):
        with tempfile.TemporaryDirectory() as td:
            results, elsewhere = Path(td, "results"), Path(td, "elsewhere")
            (results / "a" / "b").mkdir(parents=True)
            (results / "notes" / "run.json").mkdir(parents=True)
            elsewhere.mkdir()
            for path in (elsewhere / "run.json", results / "a" / "b" / "run.json", results / "notes" / "notes.txt"):
                path.write_text("{}")
            (results / "link").symlink_to(elsewhere)
            for out, why in (
                (results / "link", "is a symlink"),
                (results / "notes", "holds no run.json, requests.jsonl or engine.json"),
                (results / "a" / "b", "not a run dir directly under"),
            ):
                with self.subTest(why), self.assertRaisesRegex(ConfigError, why):
                    runner.holds_run(out, results)
            with self.assertRaisesRegex(ConfigError, "symlink"):
                runner.clear_run_dir(results / "link")
            self.assertEqual([p.name for p in elsewhere.iterdir()], ["run.json"])


@contextlib.contextmanager
def measured(serve_run, source="c0ffee", build="vllm 1.0", gpu="Test GPU", weights="w1"):
    """Every point launched as handle_at and measured by serve_run, on a host and code tree as given."""
    code = {"bench_sha": "c0ffee", "bench_dirty": False, "bench_source_sha256": source}
    with (
        mock.patch.object(runner.launcher, "start", side_effect=handle_at) as started,
        mock.patch.object(launcher.Handle, "stop") as stopped,
        mock.patch.object(runner.observe, "observe_server", return_value={}),
        mock.patch.object(runner, "build_trace", side_effect=hashed_trace),
        mock.patch.object(runner.serve, "run", side_effect=serve_run),
        mock.patch.object(runner, "code_version", return_value=code),
        mock.patch.object(results, "code_version", return_value=code),
        mock.patch.object(runner, "engine_build", return_value=build),
        mock.patch.object(runner.launcher, "accelerator", return_value=(gpu, None)),
        mock.patch.object(runner.serve, "weights_revision", return_value=(weights, None)),
    ):
        yield started, stopped


SWEEP = {
    "model": "llama31_8b",
    "workload": {"source": "chat-singleturn"},
    "mode": {"reset_prefix_cache": True},
    "hardware": {"visible_devices": "0", "backend": "cpu"},
    "matrix": {"mode.concurrency": [1, 4, 16]},
}


class KeepGoing(unittest.TestCase):
    def sweep(self, middle, reuse=False):
        """The three points of SWEEP; the middle one's measured pass does middle(writer)."""
        got = SimpleNamespace(ran=[], code=None, raised=None)

        def serve_run(trace, driver, mode, writer, workload):
            got.ran.append(mode.concurrency)
            if mode.concurrency == 4:
                middle(writer)
            writer.finish({})

        with (
            scratch_configs("sweep", SWEEP) as (path, td),
            measured(serve_run) as (started, stopped),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            try:
                got.code = runner.main(
                    path, ["engine.model=/w"], results_dir=td, allow_unverified=True, reuse_server=reuse
                )
            except BaseException as e:
                got.raised = e
            runs = [p for p in td.iterdir() if (p / "run.json").exists()]
            got.statuses = {p.name: json.loads((p / "run.json").read_text())["run_status"] for p in runs}
        got.out, got.err = out.getvalue(), err.getvalue()
        got.started, got.stopped = started.call_count, stopped.call_count
        return got

    def test_failed_point_listed_and_sweep_goes_on(self):
        why = "ABORT: 1 of 4 agents had not finished a first play at the 60 s deadline"
        for middle, status, reason in (
            (lambda writer: writer.stop(None, "aborted", why, 1), "aborted", why),
            (mock.Mock(side_effect=RuntimeError("boom")), "failed", "RuntimeError: boom"),
        ):
            with self.subTest(status):
                got = self.sweep(middle)
                self.assertEqual((got.ran, got.code, got.stopped), ([1, 4, 16], 1, 3))
                self.assertEqual(got.statuses["sweep-concurrency4"], {"status": status, "reason": reason})
                self.assertEqual([got.statuses[f"sweep-concurrency{c}"]["status"] for c in (1, 16)], ["ok", "ok"])
                self.assertEqual(got.out.splitlines()[-1], f"FAILED sweep-concurrency4 ({status}): {reason}")
                self.assertEqual("Traceback" in got.err, status == "failed")

    def test_signals_stop_the_matrix(self):
        for stop in (KeyboardInterrupt(), SystemExit(128 + signal.SIGTERM), SystemExit(128 + signal.SIGHUP)):
            with self.subTest(stop=type(stop).__name__):
                got = self.sweep(mock.Mock(side_effect=stop))
                self.assertIs(got.raised, stop)
                self.assertEqual(got.ran, [1, 4])
                self.assertNotIn("sweep-concurrency16", got.statuses)
                aborted = "aborted" if isinstance(stop, KeyboardInterrupt) else "failed"
                self.assertEqual(got.statuses["sweep-concurrency4"]["status"], aborted)
                self.assertEqual(got.stopped, 2)  # the interrupted point's server is stopped too

    def test_failed_shared_server_is_replaced(self):
        got = self.sweep(lambda writer: writer.stop(None, "aborted", "ABORT: x", 1), reuse=True)
        self.assertEqual((got.ran, got.started, got.stopped), ([1, 4, 16], 2, 2))


class Rerun(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.trace = self.root / "t.jsonl"
        self.trace.write_text('{"prompt_len": 8, "output_length": 4}\n')

    def run_sweep(self, *sets, ended=None, overwrite=False, **host):
        """SWEEP on self.trace and a host as measured() takes it; ended maps a concurrency to its run's status."""
        ran = []

        def serve_run(trace, driver, mode, writer, workload):
            ran.append(mode.concurrency)
            writer.finish({}, status=(ended or {}).get(mode.concurrency, "ok"))

        with (
            scratch_configs("sweep", {**SWEEP, "workload": {"source": str(self.trace)}}) as (path, _),
            measured(serve_run, **host),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            cfgs = loader.load(path, ["engine.model=/w", "allow_unverified=true", *sets], env={})
            runner.run_configs(cfgs, results_dir=self.root / "results", overwrite=overwrite)
        return ran, out.getvalue()

    def run_json(self, concurrency):
        return self.root / "results" / f"sweep-concurrency{concurrency}" / "run.json"

    def provenance(self, concurrency):
        return json.loads(self.run_json(concurrency).read_text())["provenance"]

    def test_rerun_keeps_ok_points(self):
        self.assertEqual(self.run_sweep(ended={4: "aborted", 16: "failed"})[0], [1, 4, 16])
        ran, out = self.run_sweep()
        self.assertEqual(ran, [4, 16])
        self.assertIn("SKIP sweep-concurrency1: ", out)
        # A setting that only decides when a run gives up keeps the point.
        self.assertEqual(self.run_sweep("hardware.ready_timeout_s=60", "mode.stall_abort_s=60")[0], [])
        provenance = self.provenance(1)
        identity = ("bench_sha", "bench_dirty", "trace_sha256", *list(runner.RERUN_IDENTITY)[:4])
        expected = ["c0ffee", False, runner.sha256_file(self.trace), "c0ffee", "vllm 1.0", "Test GPU", "w1"]
        self.assertEqual([provenance[k] for k in identity], expected)
        self.assertIsInstance(provenance["server_shell_env"], dict)
        self.assertEqual(provenance["workload_profile"], {})  # a trace file, which its sha256 holds

    def test_rerun_refuses_a_differing_point(self):
        self.run_sweep()
        cases = {
            r"config mode\.warmup: 3 vs 1": {"sets": ["mode.warmup=1"]},
            "bench_source_sha256 'c0ffee' vs 'beef'": {"source": "beef"},
            "engine_build 'vllm 1.0' vs 'vllm 1.1'": {"build": "vllm 1.1"},
            "gpu 'Test GPU' vs 'Other GPU'": {"gpu": "Other GPU"},
            "weights_revision 'w1' vs 'w2'": {"weights": "w2"},
        }
        for why, change in cases.items():
            with self.subTest(why), self.assertRaisesRegex(ConfigError, why):
                self.run_sweep(*change.pop("sets", ()), **change)
        with mock.patch.dict(os.environ, {"VLLM_ATTENTION_BACKEND": "FLASHINFER"}):
            with self.assertRaisesRegex(ConfigError, "server_shell_env differs in VLLM_ATTENTION_BACKEND"):
                self.run_sweep()
        self.trace.write_text('{"prompt_len": 9, "output_length": 4}\n')
        with self.assertRaisesRegex(ConfigError, "its trace's sha256 is not this one's") as refused:
            self.run_sweep()
        self.assertEqual(str(refused.exception).count("already holds a run"), 3)  # every point, in one message
        self.assertEqual(self.run_sweep(overwrite=True)[0], [1, 4, 16])

    def test_rerun_refuses_an_unchecked_point(self):
        # An engine found on PATH, or a server given the whole shell.
        self.run_sweep()
        with self.assertRaisesRegex(ConfigError, "engine_build cannot be checked") as refused:
            self.run_sweep(build=None)
        self.assertIn(f"{self.run_json(1).parent} already holds a run", str(refused.exception))
        self.assertIn("remove that dir to run the point again, or pass --overwrite", str(refused.exception))
        self.assertEqual(json.loads(self.run_json(1).read_text())["run_status"]["status"], "ok")
        self.run_sweep("hardware.server_env=inherit", overwrite=True)
        self.assertIsNone(self.provenance(1)["server_shell_env"])
        with self.assertRaisesRegex(ConfigError, "server_shell_env cannot be checked"):
            self.run_sweep("hardware.server_env=inherit")

    def test_rerun_refuses_partial_before_emptying(self):
        self.run_sweep(ended={1: "failed", 4: "partial"})
        self.run_json(16).unlink()  # a run still going, or one killed
        with self.assertRaises(ConfigError) as refused:
            self.run_sweep()
        self.assertIn(f"{self.run_json(4).parent} already holds a run (it ended partial)", str(refused.exception))
        self.assertIn(f"{self.run_json(16).parent} already holds a run (no readable run.json", str(refused.exception))
        self.assertTrue(self.run_json(1).exists())  # the failed point is emptied only once nothing is refused

    def test_empty_gpu_name_per_backend(self):
        # launcher.accelerator names nothing on cpu or tpu, and qbench reads no GPU for an attached server.
        for sets, shown in (
            (["hardware.backend=cpu"], True),
            (["hardware.backend=tpu", "engine.dtype=bfloat16"], True),
            (["hardware.backend=cuda", "hardware.launcher=attach"], True),
            (["hardware.backend=cuda"], False),
        ):
            with self.subTest(sets=sets):
                cfg = load("hardware.visible_devices=0", "mode.grid=null", *sets)
                config = json.loads(json.dumps(runner.config_record(cfg), default=str))
                differs, unknown = runner.unlike_point(
                    {"config": config, "provenance": {"gpu": ""}}, cfg, None, {"gpu": ""}
                )
                self.assertEqual((differs, unknown), ([], [] if shown else ["gpu"]))


class Identity(unittest.TestCase):
    def test_engine_build(self):
        local = load("mode.grid=null", "hardware.provision.py=/venv/bin/python")
        docker = load("mode.grid=null", "hardware.launcher=docker", "engine.image=vllm/vllm-openai:v0.34.0")
        version = mock.Mock(returncode=0, stdout="0.34.0\n")
        with mock.patch.object(runner.subprocess, "run", return_value=version) as run:
            self.assertEqual(runner.engine_build(local), "vllm 0.34.0")
            self.assertEqual(run.call_args.args[0][:2], ["/venv/bin/python", "-c"])
            run.return_value.stdout = "sha256:abc\n"
            self.assertEqual(runner.engine_build(docker), "image vllm/vllm-openai:v0.34.0 sha256:abc")

    def test_held_pins_refused_once(self):
        def cfg(devices, launch="local", name="p"):
            hardware = HardwareCfg(backend="cuda", visible_devices=devices, launcher=launch)
            return Config(EngineCfg(), WorkloadCfg(), ModeCfg(), hardware, run_name=name)

        smi = mock.Mock(stdout="0, GPU-a0, 70000\n1, GPU-b1, 3\n")
        with mock.patch.object(launcher.subprocess, "run", return_value=smi) as run:
            runner.refuse_held_pins([cfg("1"), cfg("1", name="q"), cfg("0", "attach")])
            self.assertEqual(run.call_count, 1)  # one look per pinned list; an attached server's GPU is its own
            held = r"visible_devices=1,0: GPU 0 \(70000 MiB used\); 7: GPU 7 \(nvidia-smi lists no such GPU\); free"
            with self.assertRaisesRegex(ConfigError, held):
                runner.refuse_held_pins([cfg("1,0"), cfg("7")])


MATCHED = (
    "engine.settings=matched engine.kv_cache_tokens=819200 engine.max_running=64 engine.prefill_chunk_tokens=8192 "
    "engine.prefix_caching=true"
).split()


class PreLaunchRefusals(unittest.TestCase):
    def test_short_trace_grid_refused_before_load(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "trace.jsonl")
            path.write_text('{"prompt_token_ids": [1], "output_length": 1}\n')
            cfg = load("mode.return_outputs=text", "workload.prompt_mode=trace", f"workload.source={path}")
            with (
                mock.patch.dict(os.environ),
                mock.patch.object(launcher, "idle_gpus", return_value="0"),
                mock.patch.object(runner.base.get(cfg.engine.name), "driver", side_effect=AssertionError("model load")),
                self.assertRaisesRegex(ValueError, "longer than every recorded prompt"),
            ):
                runner.serve_one(cfg, Path(td), set(), mock.MagicMock())

    def named(self, root, *sets):
        return load("mode.grid=null", "workload.kind=live", f"workload.trace_root={root}", *sets)

    def test_unservable_request_refused(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td, "t.jsonl")
            source.write_text('{"prompt_len": 8000, "output_length": 200}\n{"prompt_len": 100}\n')
            live_cfg = functools.partial(load, "mode.grid=null", "workload.kind=live", f"workload.source={source}")
            self.assertEqual(len(runner.build_trace(live_cfg("engine.max_model_len=8200")).requests()), 2)
            with self.assertRaisesRegex(ConfigError, "request 1 of the trace has no output length"):
                runner.build_trace(live_cfg("engine.max_model_len=8200", "mode.ignore_eos=true"))
            too_long = "max_model_len=8192 cannot hold .* 8000 prompt tokens as recorded"
            with self.assertRaisesRegex(ConfigError, too_long):
                runner.build_trace(live_cfg("engine.max_model_len=8192"))

    def test_unfit_kv_pool_refused(self):
        # 819,200 tokens of Llama 8B's 128 KiB each are 100 GiB; with 15 GiB of weights they need 115 GiB.
        def check(*sets, gpu_bytes=143771 * 2**20):
            cfg = load("mode.grid=null", *MATCHED, "engine.kv_bytes_per_token=131072", "engine.weights_gib=15", *sets)
            with mock.patch.object(runner.launcher, "accelerator", return_value=("H200", gpu_bytes)):
                runner.refuse_unfit_pool(cfg)

        check("engine.gpu_util=0.85")  # 104.3 GiB beside the weights
        why = r"kv_cache_tokens=819200 needs 100.0 GiB; beside 15 GiB of weights, 1 GPU\(s\) at gpu_util 0.8 hold 97.3"
        with self.assertRaisesRegex(ConfigError, why):
            check("engine.gpu_util=0.8")
        check("engine.gpu_util=0.8", gpu_bytes=None)  # no GPU memory to tell: the startup log's check stands

    def test_named_trace_held_to_its_pin(self):
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache() as cache:
            sidecar = helpers.publish_trace(root, "t", [{"prompt_len": 8, "output_length": 4}], fmt="jsonl")
            cfg = self.named(root, "workload.trace=t")
            with mock.patch.object(runner, "sha256_file", side_effect=AssertionError("hashed a second time")):
                trace = runner.build_trace(cfg)
            self.assertEqual((trace.file_sha256, trace.named, trace.not_comparable), (sidecar["sha256"], "t", None))
            # The cached copy is what a run reads: one that no longer hashes to the pin is fetched again first.
            cached = cache / "qbench" / "traces" / sidecar["sha256"]
            cached.write_text('{"prompt_len": 9, "output_length": 4}\n')
            self.assertEqual(runner.build_trace(cfg).file_sha256, sidecar["sha256"])
            self.assertEqual(cached.read_bytes(), Path(root, "traces", sidecar["file"]).read_bytes())
            # And the reader's own digest still refuses bytes that change after the fetch, before launch.
            changed = Path(root, "changed.jsonl")
            changed.write_text('{"prompt_len": 9, "output_length": 4}\n')
            with mock.patch.object(runner.traces.TraceSource, "fetch", return_value=changed):
                with self.assertRaisesRegex(ConfigError, f"is not {sidecar['sha256']}, the trace t pins"):
                    runner.build_trace(cfg)

    def test_misstated_size_stops_the_matrix(self):
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache():
            # Two names sharing cached bytes, the second declaring another size.
            rows = [{"prompt_len": 8, "output_length": 4}]
            helpers.publish_trace(root, "good", rows, fmt="jsonl")
            other = helpers.publish_trace(root, "other", rows, fmt="jsonl")
            side = Path(root, "traces", ".qbench", other["file"] + ".json")
            side.write_text(json.dumps({**other, "bytes": other["bytes"] + 1}))
            cfgs = [self.named(root, f"workload.trace={name}") for name in ("good", "other")]
            with mock.patch.object(runner, "run_one") as run_one:
                with self.assertRaisesRegex(ConfigError, "sidecar declares"):
                    runner.run_configs(cfgs, results_dir=Path(root, "results"))
            run_one.assert_not_called()

    def test_unpinned_runs_not_comparable(self):
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache():
            rows = [{"prompt_len": 8, "output_length": 4}]
            old = helpers.publish_trace(root, "t", rows, "jsonl", "retired/t.jsonl", "retired")
            with self.assertRaisesRegex(ConfigError, "t has no live version, only retired ones: retired/t.jsonl"):
                self.named(root, "workload.trace=t")
            pinned = runner.build_trace(self.named(root, f"workload.trace=t@{old['sha256'][:8]}"))
            self.assertEqual(pinned.not_comparable, f"trace t@{old['sha256'][:12]} is retired: {old['retired_reason']}")
            bare = runner.build_trace(self.named(root, f"workload.source={root}/traces/retired/t.jsonl"))
            self.assertRegex(bare.not_comparable, "is a file, not a named trace")
        profile = runner.build_trace(load("mode.grid=null", "workload.kind=live", "workload.source=test"))
        self.assertIn("workload profile test is not a named trace", profile.not_comparable)


class ServerChecks(unittest.TestCase):
    LINE = "(EngineCore_DP0 pid=7) ERROR 11-29 10:00:00 [multiproc_executor.py:1223] WorkerProc hit an exception."
    LOG = {
        "kv_cache_tokens": [819200],
        "max_concurrency": [{"tokens_per_request": 9216, "x": 88.89}],
        "max_running": 48,
        "prefill_chunk_tokens": 8192,
        "prefix_caching": True,
    }

    def serve(self, startup="INFO ready\n", during="", held=(), sets=(), observed=None):
        """llama on a server whose log gains startup, then during the measured pass, and whose stop() leaves held."""
        cfg = load("hardware.visible_devices=0", "hardware.backend=cpu", "mode.grid=null", *sets)

        def launched(spec, out, **kw):
            handle = handle_at(spec, out)
            (Path(out) / "server.log").write_text(startup)
            return handle

        def measure(trace, driver, mode, writer, workload):
            with (writer.dir / "server.log").open("a") as log:
                log.write(during)
            writer.finish({})

        def stop(handle, *args, **kwargs):
            handle.held_gpus = list(held)

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(runner.launcher, "start", side_effect=launched),
            mock.patch.object(launcher.Handle, "stop", autospec=True, side_effect=stop) as stopped,
            mock.patch.object(runner.observe, "observe_server", return_value=observed or {}),
            mock.patch.object(runner, "build_trace", side_effect=hashed_trace),
            mock.patch.object(runner.serve, "run", side_effect=measure) as measured_pass,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            raised = None
            try:
                runner.run_one(cfg, Path(td, "run"))
            except Exception as e:
                raised = e
            status = json.loads(Path(td, "run", "run.json").read_text())["run_status"]
        return raised, status, measured_pass.called, stopped.call_count

    def test_end_window_failure_still_releases_the_server(self):
        with mock.patch.object(runner, "end_window", side_effect=RuntimeError("end failed")):
            raised, status, _, stops = self.serve()
        self.assertRegex(str(raised), "end failed")
        self.assertEqual(status, {"status": "failed", "reason": "RuntimeError: end failed"})
        self.assertEqual(stops, 1)

    def test_server_checks_fail_the_run(self):
        unmatched = "the server did not take the matched settings: max_running 64 asked, the startup log reports 48"
        for kw, why, ran in (
            ({"startup": self.LINE + "\n"}, f"ABORT: the server log shows a failure: {self.LINE}", False),
            ({"during": self.LINE + "\n"}, f"ABORT: the server log shows a failure after start-up: {self.LINE}", True),
            ({"sets": MATCHED, "observed": {"log": self.LOG}}, f"ABORT: {unmatched}", False),
            ({"held": ["0 (40000 MiB used)"]}, "GPU 0 (40000 MiB used) not free after its nsys server stopped", True),
        ):
            with self.subTest(why):
                raised, status, measured_pass, stops = self.serve(**kw)
                self.assertIsInstance(raised, RunStopped)
                self.assertEqual((status["status"], status["reason"].startswith(why)), ("failed", True))
                self.assertEqual((measured_pass, stops), (ran, 1))
        ok = (None, {"status": "ok", "reason": None}, True, 1)
        self.assertEqual(self.serve(), ok)
        self.assertEqual(self.serve(sets=MATCHED, observed={"log": {**self.LOG, "max_running": 64}}), ok)


class InProcessEnv(unittest.TestCase):
    def test_a_server_point_after_an_in_process_one_drops_its_exports(self):
        grid = load("hardware.visible_devices=0", "hardware.link_profile=pcie", "mode.return_outputs=text")
        served = load(
            "hardware.backend=cuda",
            "hardware.link_profile=nvlink",
            "hardware.visible_devices=1",
            "mode.grid=null",
            "hardware.server_env=inherit",
        )
        exported = set()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter"),
            mock.patch.object(runner, "finalize_run"),
            mock.patch.object(runner.serve, "run"),
        ):
            runner.run_one(grid, Path(td, "a"), exported)
            in_process = {k: os.environ[k] for k in exported}
            runner.run_one(served, Path(td, "b"), exported)
        spec = start.call_args.args[0]
        self.assertEqual(in_process["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(in_process["NCCL_PROTO"], "Simple")
        self.assertEqual(spec.env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(set(spec.env_drop), exported - set(spec.env))
        self.assertIn("NCCL_PROTO", spec.env_drop)
        self.assertEqual(spec.child_argv(["x"])[:3], ["env", "-u", spec.env_drop[0]])

    def test_controlled_server_drops_engine_env(self):
        in_process = ["hardware.link_profile=pcie", "mode.return_outputs=text", "engine.env={VLLM_QB_IN_PROCESS: 1}"]
        grid = load("hardware.visible_devices=0", *in_process)
        controlled = load(
            "hardware.backend=cuda", "hardware.link_profile=nvlink", "hardware.visible_devices=1", "mode.grid=null"
        )
        exported: set = set()

        def measure(trace, driver, *rest):
            if hasattr(driver, "llm"):
                driver.llm()  # an in-process run builds its engine

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True),
            mock.patch.dict(sys.modules, {"vllm": SimpleNamespace(LLM=mock.Mock())}),
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter"),
            mock.patch.object(runner, "finalize_run"),
            mock.patch.object(runner.serve, "run", side_effect=measure),
        ):
            runner.run_one(grid, Path(td, "a"), exported)
            set_by_the_engine = os.environ.get("VLLM_QB_IN_PROCESS")
            runner.run_one(controlled, Path(td, "b"), exported)
        spec = start.call_args.args[0]
        self.assertEqual((set_by_the_engine, spec.env_clear), ("1", True))
        self.assertNotIn("VLLM_QB_IN_PROCESS", spec.env)


class ProbeMode(unittest.TestCase):
    def test_clearing_never_follows_a_dir_swapped_for_a_symlink(self):
        # The dir was decided while it was a dir, then swapped for a symlink before it was emptied.
        with tempfile.TemporaryDirectory() as td:
            results, elsewhere = Path(td, "results"), Path(td, "elsewhere")
            out = results / "p"
            results.mkdir()
            elsewhere.mkdir()
            (elsewhere / "keep.txt").write_text("mine\n")
            out.symlink_to(elsewhere)
            with self.assertRaisesRegex(ConfigError, "symlink"):
                runner.clear_run_dir(out)
            self.assertEqual([p.name for p in elsewhere.iterdir()], ["keep.txt"])
            self.assertTrue(out.is_symlink())
            self.assertEqual(sorted(p.name for p in results.iterdir()), ["p"])


def test_overwrite_during_release_fails_the_point(tmp_path):
    cfg = load("hardware.backend=cpu", "hardware.visible_devices=0", "mode.grid=null")
    out = tmp_path / cfg.run_name
    with measured(lambda trace, driver, mode, writer, workload: writer.finish({"requests": 4})) as (_, stopped):
        stopped.side_effect = lambda: runner.clear_run_dir(out)
        failed = runner.run_configs([cfg], results_dir=tmp_path)
    assert [point.run for point in failed] == [cfg.run_name]
    assert "run record replaced" in failed[0].reason
    assert not out.exists()


def test_interrupted_shared_release(tmp_path):
    server = runner.launcher.Handle("vllm", "url", 1, tmp_path, mock.Mock())
    cfg = load("hardware.backend=cpu")
    names = ["replaced", "missing", "original"]
    for name in names:
        results.RunWriter(tmp_path / name, cfg, release_id="first").finish({"requests": 4})
    replaced = tmp_path / "replaced"
    runner.clear_run_dir(replaced)
    (tmp_path / "missing" / "run.json").unlink()
    results.RunWriter(replaced, cfg, release_id="later").finish({"requests": 7})

    failed = []
    with (
        mock.patch.object(server, "stop", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        runner.stop_shared(server, names, tmp_path, failed, "first")
    doc = json.loads((tmp_path / "original" / "run.json").read_text())
    assert doc["run_status"]["status"] == "aborted" and doc["summary"] == {"requests": 4}
    assert [point.run for point in failed] == ["replaced", "missing"]
    doc = json.loads((replaced / "run.json").read_text())
    assert doc["run_status"]["status"] == "finalizing" and doc["summary"] == {"requests": 7}
    results.finalize_run(replaced, "later")
    assert json.loads((replaced / "run.json").read_text())["run_status"]["status"] == "ok"


def test_nested_runners_cannot_clear_each_other(tmp_path):
    outer, inner = (load(f"run_name={name}", "hardware.backend=cpu") for name in ("outer", "inner"))
    root_dir = tmp_path / "assigned"
    point = root_dir / "outer"
    point.mkdir(parents=True)
    root_dir.chmod(0o555)
    tmp_path.chmod(0o333)
    try:
        for owner, root, rival, rival_root in ((outer, root_dir, inner, point), (inner, point, outer, root_dir)):

            def try_overwrite(*args, **kwargs):
                with mock.patch.object(runner, "prepare_runs", return_value=[]) as prepare:
                    with pytest.raises(ConfigError, match="active"):
                        runner.run_configs([rival], results_dir=rival_root, overwrite=True)
                    prepare.assert_not_called()
                return []

            with mock.patch.object(runner, "prepare_runs", side_effect=try_overwrite):
                assert runner.run_configs([owner], results_dir=root) == []
        assert list(root_dir.iterdir()) == [point]
        with mock.patch.object(runner, "prepare_runs", return_value=[]):
            assert runner.run_configs([inner], results_dir=tmp_path / "fresh") == []
        with pytest.raises(ConfigError, match="no read permissions"):
            runner.clear_run_dir(tmp_path)
    finally:
        tmp_path.chmod(0o755)
        root_dir.chmod(0o755)


def test_removed_results_alias(tmp_path):
    cfg = load("hardware.backend=cpu", "hardware.visible_devices=0", "mode.grid=null")
    store = tmp_path / "store"
    store.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(store, target_is_directory=True)

    def measure(trace, driver, mode, writer, workload):
        alias.unlink()
        writer.finish({"requests": 4})

    with measured(measure):
        assert runner.run_configs([cfg], results_dir=alias) == []
    record = json.loads((store / cfg.run_name / "run.json").read_text())
    assert record["run_status"]["status"] == "ok" and record["summary"] == {"requests": 4}


AS_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root lists and opens every directory")


@contextlib.contextmanager
def chmodded(path, mode):
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(mode)
    try:
        yield path
    finally:
        path.chmod(0o755)


def test_results_root_on_read_only_mount(tmp_path, monkeypatch):
    mount = (tmp_path / "rw").resolve()
    mount.mkdir()
    above = {(st.st_dev, st.st_ino) for st in map(os.stat, mount.parents)}
    made, locked = [], []
    real_mkdir, real_flock = os.mkdir, fcntl.flock

    def read_only_above(path, *args, **kwargs):
        made.append(Path(path))
        if not Path(path).resolve().is_relative_to(mount):
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(path))
        return real_mkdir(path, *args, **kwargs)

    def flock(fd, operation):
        locked.append((os.fstat(fd).st_dev, os.fstat(fd).st_ino))
        return real_flock(fd, operation)

    monkeypatch.setattr(os, "mkdir", read_only_above)
    monkeypatch.setattr(fcntl, "flock", flock)
    cfg = load("hardware.backend=cpu")
    with mock.patch.object(runner, "prepare_runs", return_value=[]):
        assert runner.run_configs([cfg], results_dir=mount / "results") == []
    assert made == [mount / "results", mount / "results" / cfg.run_name]
    assert locked and not above & set(locked)


@AS_ROOT
def test_results_root_in_unlistable_dir(tmp_path):
    # As a 0o733 drop box owned by someone else reads to this user: it may make entries, not list them.
    cfg = load("hardware.backend=cpu")
    with chmodded(tmp_path / "drop", 0o373) as drop, mock.patch.object(runner, "prepare_runs", return_value=[]):
        assert runner.run_configs([cfg], results_dir=drop / "results") == []
    assert (tmp_path / "drop" / "results" / cfg.run_name).is_dir()


@AS_ROOT
def test_results_root_below_traverse_only_dir(tmp_path):
    # As a 0o711 home owned by someone else reads to this user.
    cfg = load("hardware.backend=cpu")
    (tmp_path / "home" / "mine").mkdir(parents=True)
    with chmodded(tmp_path / "home", 0o171) as home, mock.patch.object(runner, "prepare_runs", return_value=[]):
        assert runner.run_configs([cfg], results_dir=home / "mine" / "results") == []
    assert (tmp_path / "home" / "mine" / "results" / cfg.run_name).is_dir()


def test_overwrite_refuses_nested_active_run(tmp_path):
    outer, inner = (load(f"run_name={name}", "hardware.backend=cpu") for name in ("outer", "inner"))
    point = tmp_path / "outer"
    (point / "nested").mkdir(parents=True)
    (point / "run.json").write_text("{}")
    real_prepare = runner.prepare_runs

    def overwrite_outer(*args, **kwargs):
        with mock.patch.object(runner, "prepare_runs", real_prepare):
            with pytest.raises(ConfigError, match="active"):
                runner.run_configs([outer], results_dir=tmp_path, overwrite=True)
        return []

    with mock.patch.object(runner, "prepare_runs", side_effect=overwrite_outer) as prepare:
        assert runner.run_configs([inner], results_dir=point / "nested" / "results") == []
    prepare.assert_called_once()
    assert (point / "nested" / "results" / "inner").is_dir() and (point / "run.json").is_file()


def test_clear_restores_point_with_active_run(tmp_path):
    point = tmp_path / "p"
    (point / "nested").mkdir(parents=True)
    (point / "run.json").write_text("{}")
    with contextlib.ExitStack() as other_run:
        runner.lock_directory(point / "nested", other_run, shared=True)
        with pytest.raises(ConfigError, match=f"{point / 'nested'}: another qbench run is active here"):
            runner.clear_run_dir(point)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p"]
    assert sorted(p.name for p in point.iterdir()) == ["nested", "run.json"]


def test_lock_directory_modes(tmp_path):
    with contextlib.ExitStack() as first, contextlib.ExitStack() as second:
        runner.lock_directory(tmp_path, first, shared=True)
        runner.lock_directory(tmp_path, second, shared=True)
        with contextlib.ExitStack() as rival, pytest.raises(ConfigError, match="active here"):
            runner.lock_directory(tmp_path, rival)
    with contextlib.ExitStack() as exclusive:
        runner.lock_directory(tmp_path, exclusive)
        for shared in (False, True):
            with contextlib.ExitStack() as rival, pytest.raises(ConfigError, match="active here"):
                runner.lock_directory(tmp_path, rival, shared=shared)
    with contextlib.ExitStack() as after:
        runner.lock_directory(tmp_path, after)


def test_lock_directory_refuses_swaps(tmp_path, monkeypatch):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    (tmp_path / "file").write_text("")
    for path in (tmp_path / "link", tmp_path / "file"):
        with contextlib.ExitStack() as locks, pytest.raises(ConfigError, match="symlink or is not a directory"):
            runner.lock_directory(path, locks)
    real_flock = fcntl.flock

    def swap_then_lock(fd, operation):
        (tmp_path / "real").rename(tmp_path / "old")
        (tmp_path / "real").mkdir()
        return real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", swap_then_lock)
    with contextlib.ExitStack() as locks, pytest.raises(ConfigError, match="replaced while being reserved"):
        runner.lock_directory(tmp_path / "real", locks)


@AS_ROOT
def test_lock_directory_unopenable(tmp_path):
    with chmodded(tmp_path / "closed", 0o311) as closed, contextlib.ExitStack() as locks:
        with pytest.raises(ConfigError, match=f"cannot lock directory {closed}: .*Permission denied"):
            runner.lock_directory(closed, locks)


def test_enospc_on_run_json_fails_the_point(tmp_path):
    cfg = load("hardware.backend=cpu", "hardware.visible_devices=0", "mode.grid=null")
    real_write = results.write_atomic
    for refused_writes, recorded in ((1, True), (None, False)):
        refusals = []

        def full_disk(path, text):
            if Path(path).name == "run.json" and (refused_writes is None or len(refusals) < refused_writes):
                refusals.append(path)
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
            real_write(path, text)

        root = tmp_path / str(refused_writes)
        with (
            measured(lambda trace, driver, mode, writer, workload: writer.finish({"requests": 4})),
            mock.patch.object(results, "write_atomic", side_effect=full_disk),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            (failed,) = runner.run_configs([cfg], results_dir=root)
        assert (failed.status, failed.code) == ("failed", 1)
        assert failed.reason.startswith("OSError: [Errno 28] No space left on device"), failed.reason
        record = root / cfg.run_name / "run.json"
        assert record.exists() == recorded
        if recorded:
            status = json.loads(record.read_text())["run_status"]
            assert (status["status"], status["reason"]) == ("failed", failed.reason)


class PointSetup(unittest.TestCase):
    def test_code_read_before_a_pull(self):
        cfg = load("hardware.backend=cpu", "hardware.visible_devices=0", "mode.grid=null")
        read_once = results.code_version
        read_once.cache_clear()
        self.addCleanup(read_once.cache_clear)
        tree = ["loaded"]

        def pull(cfgs):
            tree[0] = "pulled"

        with (
            tempfile.TemporaryDirectory() as td,
            measured(lambda trace, driver, mode, writer, workload: writer.finish({"requests": 4})),
            mock.patch.object(runner, "code_version", read_once),
            mock.patch.object(results, "code_version", read_once),
            mock.patch.object(results, "source_sha256", side_effect=lambda: tree[0]),
            mock.patch.object(runner, "refuse_held_pins", side_effect=pull),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(runner.run_configs([cfg], results_dir=td), [])
            doc = json.loads((Path(td) / cfg.run_name / "run.json").read_text())
        self.assertEqual(doc["provenance"]["bench_source_sha256"], "loaded")

    def test_torchrun_probe_refused(self):
        cfg = Config(EngineCfg(), WorkloadCfg(), ModeCfg(mode="probe", probe="collective"), HardwareCfg(), run_name="p")
        with self.assertRaisesRegex(ConfigError, "torch.distributed.run"):
            runner.check_probe(cfg)


def test_truncate_checkpoint_skips_subdirs(tmp_path):
    src = tmp_path / "src"
    (src / "original").mkdir(parents=True)  # Llama's consolidated weights
    (src / "config.json").write_text(
        '{"text_config": {"linear_attn_config": {"full_attn_layers": [], "kda_layers": []}}}'
    )
    (src / "model.safetensors.index.json").write_text('{"metadata": {}, "weight_map": {}}')
    truncate_checkpoint.build(str(src), str(tmp_path / "cut"))
    assert not (tmp_path / "cut" / "original").exists()


@pytest.mark.parametrize("case", ["disk", "kv", "kv-refusal", "numeric", "hub", "layout", "target", "flags", "score"])
def test_prelaunch_observations(case, tmp_path, monkeypatch, capsys):
    # K and V of 8 layers of 4 KV heads 8192 wide at 16 bits: 1 MiB a token. 16 GiB less 8 of weights leave 8 GiB.
    dense = {"hidden_size": 8192, "num_attention_heads": 1, "num_key_value_heads": 4, "num_hidden_layers": 8}
    (geometry := tmp_path / "config.json").write_text(json.dumps(dense))
    free = mock.Mock(return_value=SimpleNamespace(free=123))
    start = mock.Mock(side_effect=StopIteration)
    monkeypatch.setattr(shutil, "disk_usage", free)
    monkeypatch.setattr(launcher, "start", start)
    monkeypatch.setattr(launcher, "gpu_memory", lambda: [("0", "GPU-aaaa", 0.0), ("1", "GPU-bbbb", 0.0)])
    monkeypatch.setattr(runner, "build_trace", mock.Mock())
    pool = [*MATCHED, "mode.grid=null", "engine.weights_gib=8", "engine.gpu_util=1", "engine.kv_cache_dtype=float16"]
    labels = {"basis": "configured", "room_bound": "zero-reserve upper bound", "runtime": "unverified"}
    explicit, pending = "engine.kv_bytes_per_token=1048576", {"expect": (None, None), "why": "pending"}

    def run(*opts, path=tmp_path, kib=8, name="GPU", expect=(8, 8), error=StopIteration, why="", late=False):
        sets = ["hardware.backend=cuda", "hardware.visible_devices=0", *pool, f"engine.kv_cache_tokens={kib * 1024}"]
        (cfg,) = loader.load(LLAMA, [*sets, f"engine.model={path}", *opts], env={})
        # nvidia-smi names the GPU and reads 16 GiB; late leaves run_one's reading, before the check's, without one.
        readings = iter([(name, None)] if late else [])
        reading = (name, 16 * runner.GIB if name and cfg.hardware.backend == "cuda" else None)
        smi = mock.Mock(side_effect=lambda backend: next(readings, reading))
        monkeypatch.setattr(launcher, "accelerator", smi)
        start.reset_mock()
        out = Path(tempfile.mkdtemp(dir=tmp_path))
        runner.refuse_held_pins([cfg])  # admission, as prepare_runs runs it before the first point
        with pytest.raises(BaseException) as raised:
            runner.run_one(cfg, out)
        record = json.loads((out / "run.json").read_text())
        disk, kv = (record["provenance"].get("preflight", {}).get(k, {}) for k in ("model_disk", "matched_kv"))
        assert isinstance(raised.value, error) and start.call_count == (error is StopIteration)
        assert (kv.get("need_gib"), kv.get("room_gib")) == expect and labels.items() <= kv.items()
        assert why in f"{kv.get('reason')} | {kv.get('room_reason')}"
        read = path == tmp_path and not isinstance(free.side_effect, OSError)
        assert disk == {"path": str(path), "free_bytes": free.return_value.free} if read else list(disk) == ["reason"]
        spec = start.call_args.args[0] if start.called else None
        launch = spec and (spec.server_argv, spec.env)
        return SimpleNamespace(error=raised.value, record=record, disk=disk, kv=kv, launch=launch, reads=smi.call_count)

    if case == "disk":
        for released in (123, 0):
            free.return_value.free = released
            run()
            assert free.call_args.args == (str(tmp_path),)
            assert ("zero free bytes" in capsys.readouterr().out) == (released == 0)
        with mock.patch.object(runner, "print", create=True, side_effect=(signal := runner.Signalled(143))):
            assert run(error=runner.Signalled, **pending).error is signal  # stopped in the zero-space warning
        for stats, why in (([PermissionError("denied")], "PermissionError"), ([os.stat(tmp_path), OSError()], "free")):
            with mock.patch.object(runner.os, "stat", side_effect=stats) as lookup:
                assert why in str(runner.model_disk(str(tmp_path), "local")) and lookup.call_count == 1
        with chmodded(tmp_path / "locked", 0o000):
            denied = run(explicit, path=tmp_path / "locked" / "model").disk["reason"]
        assert "PermissionError" in denied and "no path" in run(explicit, path=tmp_path / "missing").disk["reason"]
    elif case == "kv":
        for kib in (7, 8):  # below the room and level with it, where the check still passes
            run(kib=kib, expect=(kib, 8))
        run("engine.kv_cache_dtype=unknown", expect=(None, None), why="no width for KV dtype unknown")
        for kib, error in ((8, StopIteration), (9, ConfigError)):
            late = run(kib=kib, expect=(kib, 8), error=error, late=True)
            assert (late.reads, late.kv.get("gpu0_bytes")) == (2, 16 * runner.GIB)
        geometry.unlink()
        run(explicit)
    elif case == "kv-refusal":
        for opts, unreadable in (([], None), ([], OSError("disk unreadable")), ([explicit], None)):
            free.side_effect = unreadable
            refused = run(*opts, kib=9, expect=(9, 8), error=ConfigError, why="ConfigError").error
            assert "needs 9.0 GiB; beside 8 GiB of weights, 1 GPU(s) at gpu_util 1 hold 8.0 GiB" in str(refused)
    elif case == "numeric":
        run("engine.weights_gib=null", expect=(None, None), why="engine.weights_gib=None")
        assert run("engine.kv_cache_dtype=auto", "engine.dtype=half").kv == run("engine.kv_cache_dtype=auto").kv
        run("engine.kv_bytes_per_token=null")  # the dense formula, as the check does
        tiny, huge = 8 * 1024 * 128 / runner.GIB, f"engine.weights_gib={10**310}"  # head_dim 1: 128 bytes a token
        for shape, opts, expect, error, why in (
            ({**dense, "head_dim": 1}, [], (tiny, 8), StopIteration, ""),
            ({**dense, "head_dim": True}, [], (tiny, 8), StopIteration, ""),
            ({**dense, "num_key_value_heads": 1.5}, [], (3.0, 8), StopIteration, ""),
            ({**dense, "num_attention_heads": 0}, [], (None, None), ZeroDivisionError, "ZeroDivisionError"),
            ({}, [huge], (None, None), StopIteration, "KeyError"),
            (dense, [huge], (8, None), OverflowError, "OverflowError"),
        ):
            geometry.write_text(json.dumps(shape))
            run(*opts, expect=expect, error=error, why=why)
        real_open, outcomes = open, []  # each open of config.json takes the next outcome; None reads the file

        def flaky_open(file, *args, **kwargs):
            if str(file).endswith("config.json") and outcomes and (failure := outcomes.pop(0)):
                raise failure
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr("builtins.open", flaky_open)
        for read_then_reopen, kib, expect, error, why in (
            ([None, PermissionError("reopened")], 9, (9, 8), ConfigError, "ConfigError"),
            ([OSError("flaky disk"), None], 9, (None, None), StopIteration, "OSError"),
            ([runner.Signalled(143)], 8, (None, None), runner.Signalled, "Signalled"),
        ):
            outcomes[:] = read_then_reopen
            run(kib=kib, expect=expect, error=error, why=why)
            assert len(outcomes) == len(read_then_reopen) - 1  # config.json opened once, by the check
    elif case == "hub":
        hub = "org/offline"
        offline = mock.patch("socket.socket.connect", side_effect=AssertionError)
        with offline, mock.patch.object(type(os.environ), "__setitem__", side_effect=AssertionError):
            run(explicit, "engine.env.LMCACHE_CONFIG_FILE=/fixture", "engine.env.VLLM_USE_MODELSCOPE=1", path=hub)
        shell = run(explicit, "engine.env.TRITON_CACHE_DIR=/fixture")
        monkeypatch.setenv("TRITON_CACHE_DIR", "/fixture")
        same = run(explicit)
        assert (same.kv, same.launch) == (shell.kv, shell.launch) and "HF_HOME" not in same.launch[1]
        (tmp_path / "cache/hub/models--org--offline/refs/main").mkdir(parents=True)
        run(explicit, f"hardware.hf_home={tmp_path}/cache", path=hub, error=IsADirectoryError, **pending)
    elif case == "layout":
        index = tmp_path / "model.safetensors.index.json"
        revision = run().record["provenance"]["weights_revision"]
        index.mkdir()
        assert revision and run().record["provenance"]["weights_revision"] == revision
        index.rmdir()
        # A blob on another filesystem, which reads differently from the model directory.
        free.side_effect = lambda path: SimpleNamespace(free=123 if path == str(tmp_path) else 456)
        (tmp_path / "other.safetensors").symlink_to(Path(__file__))
        for content in ('{"weight_map":', '{"weight_map":{"a":"missing.bin"}}'):
            index.write_text(content)
            run()
        geometry.unlink()
        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("unreadable index")):
            run(explicit, error=PermissionError, **pending)
    elif case == "target":
        for pin in ("GPU-aaaa", " 0 ", " GPU-aaaa "):  # admission resolves each to GPU 0 after stripping
            assert run(f'hardware.visible_devices="{pin}"').kv == run().kv
        (elsewhere := tmp_path / "elsewhere").mkdir()
        (link := tmp_path / "mount" / "model").parent.mkdir()
        link.symlink_to(elsewhere)  # a docker model path that leaves its mount, with no geometry
        docker = ["hardware.launcher=docker", "engine.image=image", explicit]
        for pin in ("0", "1"):
            run(*docker, f"hardware.visible_devices={pin}", path=link, expect=(8, None), why="docker")
        for opts, why in (
            (["hardware.visible_devices=1"], "to ('1',)"),
            (["hardware.visible_devices=null"], "to None"),
            (["hardware.visible_devices=0,GPU-aaaa"], "to ('0', '0')"),
            (["engine.tp=2", "hardware.visible_devices=0,1"], "to ('0', '1')"),
        ):
            run(*opts, expect=(8, None), why=why)
        for backend, name, warned in (("rocm", "AMD Instinct MI300X", False), ("cuda", "", True), ("cpu", "", False)):
            run(f"hardware.backend={backend}", name=name, expect=(None, None), why="no GPU memory reading")
            assert ("no accelerator name" in capsys.readouterr().out) == warned
    elif case == "flags":
        plain = run()
        logged = run("engine.extra.vllm.enable_log_requests=true")
        assert "--enable-log-requests" in logged.launch[0] and logged.kv == plain.kv
        inert = ["engine.extra.vllm.no_enable_log_requests=true", "engine.extra.vllm.uvicorn-log-level=warning"]
        offload = ["engine.env.NO_COLOR=1", "engine.extra.vllm.load_format=pt", 'engine.extra.vllm.cpu-offload-gb="2"']
        assert run(*inert, *offload).kv == plain.kv
        bad = ["engine.extra.vllm.cpu-offload-gb=2", "engine.extra.vllm.cpu_offload_gb=3"]
        with pytest.raises(Exception, match="duplicate flag"):
            run(*bad)
    else:
        record = run().record
        pre, fixtures = record["provenance"]["preflight"], comparisons.FidelityCoverage()
        fixtures.root = tmp_path
        anchor, floor = fixtures.anchor(), fixtures.run_dir("floor", engine="reference")
        for point in (fixtures.run_dir("plain"), fixtures.run_dir("labelled", provenance={"preflight": pre})):
            assert fixtures.verdicts([point, anchor, "--floor", floor], 0) == ["PASS", "PASS"]
        missing = fixtures.run_dir("missing", checkpoint=None, provenance={"preflight": pre})
        assert fixtures.verdicts([missing, anchor], 1) == ["WITHHELD"]
        a, b = (comparisons.serving_run(tmp_path, n) for n in ("a", "b"))
        before = comparisons.serving(a, b).render()
        comparisons.edit_run(b, {"provenance.preflight": pre})
        assert comparisons.serving(a, b).render() == before
        assert "preflight" not in record["config"]["engine"]["extra"]


def test_recorded_context_estimate(capsys, tmp_path):
    from quettabench.workloads.base import Request
    from quettabench.workloads.live import RealTrace

    cfg = load("mode.timeout=300", "engine.max_model_len=960", "mode.ignore_eos=true", "workload.kind=sessions")
    for ids, output, reason in (
        ([], 1, None),
        ([7] * 1000, 1, "cannot hold"),
        ([], 961, "cannot hold 961 requested output tokens"),
        ([], None, "no output length"),
        ([], 100000, "cannot cover"),
    ):
        request = Request(ids, len(ids), output_length=output, metadata={"planned_total_context_tokens": 1000})
        trace = RealTrace([request], "", "local")
        digest = trace.workload_hash()
        try:
            runner.check_requests(cfg, trace)
            assert reason is None and "tokenizer" in capsys.readouterr().out
        except ConfigError as exc:
            assert reason and reason in str(exc)
        assert digest == trace.workload_hash()

    source = str(REPO / "tests/golden/fixtures/hash_trace.jsonl")
    refused = load("mode.grid=null", "hardware.launcher=attach", "engine.max_model_len=1", f"workload.source={source}")
    with pytest.raises(ConfigError, match="cannot hold"):
        runner.run_one(refused, tmp_path / "refused")
    fit = json.loads((tmp_path / "refused/run.json").read_text())["provenance"]["tokenizer_fit"]
    assert fit["minimum"] is fit["maximum"] is None and fit["below_one"] == fit["at_least_one"] == 0


if __name__ == "__main__":
    unittest.main()
