"""qbench run without a GPU: dry runs, sweeps, probe runs, run dir rules."""

import contextlib
import dataclasses
import functools
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import huggingface_hub
import yaml

from quettabench import cli, profiler, runner
from quettabench.config import loader
from quettabench.config.schema import Config, ConfigError, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.engines import launcher
from quettabench.engines.base import LaunchSpec
from quettabench.metrics import results
from quettabench.metrics.results import RunStopped
from quettabench.probes.base import ProbeRow, emit
from quettabench.workloads import live
from quettabench.workloads.sessions import TrajectorySessionTrace
from tests.contracts import helpers
from tests.golden._harness import REPO


def setUpModule():
    """An empty env so a caller's NCCL_*, GPU_UTIL or CUDA_VISIBLE_DEVICES never moves a result."""
    patch = mock.patch.dict(os.environ, {}, clear=True)
    patch.start()
    unittest.addModuleCleanup(patch.stop)


RUNS = sorted((REPO / "configs" / "runs").glob("*.yaml"))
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

    def test_matrix_is_one_run_per_point(self):
        run = {
            "model": "llama31_8b",
            "workload": {"kind": "grid"},
            "mode": {"grid": "smoke"},
            "matrix": {"engine.tp": [1, 2]},
        }
        with scratch_configs("sweep", run) as (path, _):
            out, exit_msg = qbench("run", str(path), "--dry-run", "--set", "engine.model=/w")
        self.assertIsNone(exit_msg)
        self.assertEqual([line for line in out.splitlines() if line.startswith("==")], ["== sweep-tp1", "== sweep-tp2"])
        self.assertIn("launch = server", out)

    def test_refusal_is_the_exit_message(self):
        _, exit_msg = qbench("run", str(RUNS[0].with_name("llama.yaml")), "--dry-run", "--set", "mode.grid=nope")
        self.assertIn("unknown grid 'nope'", exit_msg)


class GpuPick(unittest.TestCase):
    def child_env(self, *sets):
        (cfg,) = loader.load(
            RUNS[0].with_name("llama-tp2.yaml"), ["engine.model=/w", "hardware.backend=cuda", *sets], env={}
        )
        adapter = mock.Mock(
            **{"needs_server.return_value": False, "translate.return_value": LaunchSpec(adapter="x", bench_argv=("b",))}
        )
        with (
            mock.patch.object(runner.base, "get", return_value=adapter),
            mock.patch.object(
                runner.launcher, "idle_gpus", side_effect=lambda n, b, pinned=None: pinned or "3,5"
            ) as idle,
            mock.patch.object(runner.env_map, "export") as export,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter"),
            mock.patch.object(runner.serve, "run"),
            tempfile.TemporaryDirectory() as td,
        ):
            runner.run_one(cfg, Path(td))
        export.assert_not_called()
        return adapter.driver.call_args.args[0].env["CUDA_VISIBLE_DEVICES"], idle.call_args

    def test_idle_gpus_for_tp_times_pp(self):
        gpus, idle = self.child_env("engine.pp=2")
        self.assertEqual((gpus, idle.args), ("3,5", (4, "cuda")))

    def test_caller_devices_win_once_they_are_seen_idle(self):
        gpus, idle = self.child_env("hardware.visible_devices=6,7")
        self.assertEqual((gpus, idle.kwargs["pinned"]), ("6,7", "6,7"))


class ReuseServer(unittest.TestCase):
    def run_matrix(self, matrix, reset=True, reuse=True):
        run = {
            "model": "llama31_8b",
            "workload": {"source": "chat-singleturn"},
            "mode": {"reset_prefix_cache": reset},
            "hardware": {"visible_devices": "0"},
            "matrix": matrix,
        }

        def start(spec, out, **kw):
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "engine.json").write_text("{}")
            return launcher.Handle("vllm", "http://127.0.0.1:1", 1, Path(out), mock.Mock())

        with (
            scratch_configs("sweep", run) as (path, td),
            mock.patch.object(runner.launcher, "start", side_effect=start) as started,
            mock.patch.object(launcher.Handle, "stop") as stop,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter") as writer,
            mock.patch.object(runner.serve, "run") as served,
        ):
            runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True, reuse_server=reuse)
            copied = sorted(p.parent.name for p in Path(td).glob("*/engine.json"))
        return started, stop, served, writer, copied

    def test_points_that_differ_only_in_mode_share_one_server(self):
        started, stop, served, writer, copied = self.run_matrix({"mode.concurrency": [1, 4, 16]})
        self.assertEqual((started.call_count, served.call_count, stop.call_count), (1, 3, 1))
        self.assertEqual(copied, ["sweep-concurrency1", "sweep-concurrency16", "sweep-concurrency4"])
        self.assertIn(
            mock.call("server_started_by", "sweep-concurrency1"),
            writer.return_value.provenance.__setitem__.call_args_list,
        )

    def test_each_engine_config_gets_its_own_server(self):
        started, stop, served, _, _ = self.run_matrix({"engine.gpu_util": [0.8, 0.9], "mode.concurrency": [1, 4]})
        self.assertEqual((started.call_count, served.call_count, stop.call_count), (2, 4, 2))

    def test_without_the_flag_every_point_starts_a_server(self):
        started, stop, _, _, _ = self.run_matrix({"mode.concurrency": [1, 4]}, reuse=False)
        self.assertEqual((started.call_count, stop.call_count), (2, 2))

    def test_reuse_needs_a_prefix_cache_reset(self):
        with self.assertRaisesRegex(ConfigError, "set mode.reset_prefix_cache=true"):
            self.run_matrix({"mode.concurrency": [1, 4]}, reset=False)


class AttachProvenance(unittest.TestCase):
    def test_an_attached_server_records_what_it_answered_and_not_the_clients_env(self):
        run = {"model": "llama31_8b", "workload": {"source": "test"}, "hardware": {"launcher": "attach"}}

        def attach(spec, out, **kw):
            Path(out).mkdir(parents=True, exist_ok=True)
            return launcher.Attached(Path(out), "http://127.0.0.1:1", served_models=["m"], server_version="0.31.0")

        with (
            scratch_configs("att", run) as (path, td),
            mock.patch.object(runner.launcher, "attach", side_effect=attach),
            mock.patch.object(runner.launcher, "idle_gpus") as idle,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter") as writer,
            mock.patch.object(runner.serve, "run"),
        ):
            writer.return_value.provenance = {}
            runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True)
        prov = writer.return_value.provenance
        idle.assert_not_called()  # the attached server already holds its GPUs
        self.assertEqual(
            [prov[k] for k in ("launch_env", "inherited_env", "weights_revision", "server_env")],
            [None, None, None, "unknown (attached)"],
        )
        self.assertEqual(
            prov["attached_server"], {"endpoint": "http://127.0.0.1:1", "models": ["m"], "version": "0.31.0"}
        )
        # What the server got is observed, not assumed: nothing answers on port 1 here, and it says so.
        observed = prov["server_observed"]
        self.assertEqual((observed["version"], observed["models"]), (None, []))
        self.assertIn("qbench did not start the server", observed["log"]["why"])


class ScoredWeights(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name)
        (self.model / "config.json").write_text("{}")

    def test_vllm_model_redirect_withholds_the_scored_checkpoint(self):
        helpers.write_safetensors(self.model / "model.safetensors", "w")
        key = "VLLM_MODEL_REDIRECT_PATH"
        for adapter, shell, option, withheld in (
            ("vllm", "", "", False),
            ("vllm", "/redirect.json", "", True),
            ("vllm", "", "/redirect.json", True),
            ("reference", "/redirect.json", "", False),
        ):
            with self.subTest(adapter=adapter, shell=shell, option=option), mock.patch.dict(os.environ, {key: shell}):
                spec = LaunchSpec(adapter, engine_kwargs={"model": str(self.model)}, env={key: option})
                writer = SimpleNamespace(provenance={})
                runner.pin_scored_weights(spec, None, writer)
                self.assertEqual(writer.provenance.get("scored_checkpoint_rule"), "checkpoint-allowlist-v1")
                if withheld:
                    self.assertIsNone(writer.provenance["scored_checkpoint"])
                    self.assertIn(key, writer.provenance["scored_checkpoint_why"])
                else:
                    self.assertTrue(writer.provenance["scored_checkpoint"].startswith("sha256:"))
                    self.assertIsNone(writer.provenance["scored_checkpoint_why"])

    def test_vllm_modelscope_redirect_only_affects_hub_ids(self):
        key = "VLLM_USE_MODELSCOPE"
        revision = "a" * 40
        for model in ("org/model", str(self.model)):
            for shell, option, enabled in (
                ("", "0", False),
                ("false", "", False),
                ("", "1", True),
                (" True ", "", True),
                ("0", "1", True),
                ("1", "0", False),
            ):
                remote = model == "org/model"
                identity = f"hub:{model}@{revision}" if remote else "sha256:" + "a" * 64
                spec = LaunchSpec("vllm", engine_kwargs={"model": model}, env={key: option})
                writer = SimpleNamespace(provenance={})
                with (
                    self.subTest(model=model, shell=shell, option=option),
                    mock.patch.dict(os.environ, {key: shell}),
                    mock.patch.object(runner, "scored_checkpoint", return_value=(identity, None)) as score,
                ):
                    pinned = runner.pin_scored_weights(spec, revision, writer)
                    if remote:
                        self.assertEqual(pinned.engine_kwargs["revision"], revision)
                    if remote and enabled:
                        score.assert_not_called()
                        self.assertIsNone(writer.provenance["scored_checkpoint"])
                        self.assertIn(key, writer.provenance["scored_checkpoint_why"])
                    else:
                        score.assert_called_once()
                        self.assertEqual(writer.provenance["scored_checkpoint"], identity)

    def test_pt_loader_cannot_attest_to_unselected_safetensors(self):
        (self.model / "model.safetensors").write_bytes(b"reference")
        (self.model / "model.pt").write_bytes(b"engine")
        spec = LaunchSpec("vllm", engine_kwargs={"model": str(self.model), "load_format": "pt"})
        writer = SimpleNamespace(provenance={})
        runner.pin_scored_weights(spec, None, writer)
        self.assertIsNone(writer.provenance.get("scored_checkpoint"))

    def test_unverified_hub_loaders_keep_the_revision_pin_and_a_reason(self):
        revision = "a" * 40
        for engine, options, reason in (
            ("vllm", {"load_format": "pt"}, "pt"),
            ("vllm", {"model_weights": "s3://bucket/other"}, "model_weights"),
            ("vllm", {"future_loader_option": False}, "future_loader_option"),
            ("vllm", {"load_format": "fastsafetensors"}, "fastsafetensors"),
            ("vllm", {"load_format": "npcache"}, "npcache"),
            ("vllm", {"load_format": "transformers"}, "transformers"),
            ("vllm", {"hf_overrides": {"model_type": "custom"}}, "hf_overrides"),
            ("vllm", {"hf_config_path": "/alternate"}, "hf_config_path"),
            ("vllm", {"config_format": "mistral"}, "config_format"),
            ("vllm", {"code_revision": "another"}, "code_revision"),
            ("vllm", {"hf_overrides": {}}, "hf_overrides"),
            ("sglang", {}, "sglang"),
        ):
            with self.subTest(engine=engine, options=options):
                spec = LaunchSpec(engine, engine_kwargs={"model": "org/example", "revision": "main", **options})
                writer = SimpleNamespace(provenance={})
                pinned = runner.pin_scored_weights(spec, revision, writer, self.model)
                self.assertEqual(pinned.engine_kwargs, {**spec.engine_kwargs, "revision": revision})
                self.assertIsNone(writer.provenance["scored_checkpoint"])
                self.assertIn(reason, writer.provenance["scored_checkpoint_why"])

    def test_hub_requires_the_complete_pinned_tree_under_hf_home(self):
        revision = "a" * 40
        repo = "org/example"
        store = self.model / "hub" / "models--org--example"
        (store / "refs").mkdir(parents=True)
        (store / "refs/main").write_text(revision)
        root = store / "snapshots" / revision
        root.mkdir(parents=True)
        (root / "config.json").write_text("{}")
        (root / "model.safetensors").write_bytes(b"weights")
        (root / "docs").mkdir()
        (root / "docs/readme.md").write_text("help")

        def check(why=None):
            weights, _ = runner.serve.weights_revision(repo, None, str(self.model))
            self.assertEqual(weights, revision)
            for engine, options in (("reference", {}), ("vllm", {}), ("vllm", {"load_format": "safetensors"})):
                with self.subTest(engine=engine, options=options, why=why):
                    spec = LaunchSpec(engine, engine_kwargs={"model": repo, **options})
                    writer = SimpleNamespace(provenance={})
                    pinned = runner.pin_scored_weights(spec, weights, writer, self.model)
                    self.assertEqual(pinned.engine_kwargs["revision"], revision)
                    if why:
                        self.assertIsNone(writer.provenance["scored_checkpoint"])
                        self.assertIn(why, writer.provenance["scored_checkpoint_why"])
                    else:
                        self.assertEqual(writer.provenance["scored_checkpoint"], f"hub:{repo}@{revision}")
                        self.assertIsNone(writer.provenance["scored_checkpoint_why"])

        check("tree")
        if not hasattr(huggingface_hub, "get_cached_repo_tree"):
            self.skipTest("this Hub client cannot verify a complete snapshot")
        (store / "trees").mkdir()

        for malformed in (
            [],
            {"files": []},
            {"format_version": 1, "files": {"config.json": []}},
            {"format_version": 1, "files": {"config.json": {"size": 2, "blob_id": "b" * 40, "xet_hash": 7}}},
        ):
            (store / "trees" / f"{revision}.json").write_text(json.dumps(malformed))
            check("tree")

        def write_tree():
            tree = {
                p.relative_to(root).as_posix(): {"blob_id": "b" * 40, "size": p.stat().st_size}
                for p in root.rglob("*")
                if p.is_file()
            }
            (store / "trees" / f"{revision}.json").write_text(json.dumps({"format_version": 1, "files": tree}))

        write_tree()
        check()
        with mock.patch.object(huggingface_hub, "get_cached_repo_tree", side_effect=TypeError("client signature")):
            with self.assertRaisesRegex(TypeError, "client signature"):
                spec = LaunchSpec("reference", engine_kwargs={"model": repo})
                runner.pin_scored_weights(spec, revision, SimpleNamespace(provenance={}), self.model)
        (root / "docs/readme.md").unlink()
        check("incomplete")
        (root / "docs/readme.md").write_text("truncated")
        check("incomplete")
        (root / "docs/readme.md").write_text("help")
        (root / "new.safetensors").touch()
        check("tree")
        with mock.patch.object(huggingface_hub, "get_cached_repo_tree", None):
            check("installed Hub client")

        for revision, adapter in (("b" * 40, False), ("c" * 40, True)):
            (store / "refs/main").write_text(revision)
            root = store / "snapshots" / revision
            root.mkdir()
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "part.safetensors"}}))
            helpers.write_safetensors(root / "part.safetensors", "w")
            if adapter:
                (root / "adapter_config.json").write_text("{}")
            write_tree()
            check("adapter_config.json" if adapter else None)


class MatrixEnv(unittest.TestCase):
    def test_each_point_gets_its_own_gpus_and_pins(self):
        run = {
            "model": "llama31_8b",
            "mode": {"grid": None},
            "hardware": {"backend": "cuda", "link_profile": "pcie"},
            "matrix": {"engine.tp": [1, 2]},
        }
        idle = {1: "4", 2: "6,7"}
        with (
            scratch_configs("sweep", run) as (path, td),
            mock.patch.object(runner.launcher, "idle_gpus", side_effect=lambda n, backend, pinned=None: idle[n]),
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner.env_map, "export") as export,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter"),
            mock.patch.object(runner.serve, "run"),
        ):
            runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True)
        envs = [c.args[0].env for c in start.call_args_list]
        self.assertEqual([e["CUDA_VISIBLE_DEVICES"] for e in envs], ["4", "6,7"])
        self.assertEqual([e["NCCL_PROTO"] for e in envs], ["Simple", "Simple"])
        export.assert_not_called()

    def test_in_process_points_that_differ_are_refused(self):
        run = {
            "model": "llama31_8b",
            "workload": {"kind": "grid"},
            "mode": {"grid": "smoke", "return_outputs": "text"},
            "matrix": {"engine.tp": [1, 2]},
        }
        with (
            scratch_configs("sweep", run) as (path, td),
            self.assertRaisesRegex(ConfigError, "one process cannot change them"),
        ):
            runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True)


SHELL = {
    "PATH": "/venv/bin:/usr/bin",
    "HOME": "/home/q",
    "CUDA_HOME": "/usr/local/cuda",
    "CUDA_VISIBLE_DEVICES": "7",
    "VLLM_LOGGING_LEVEL": "DEBUG",
    "HF_TOKEN": "hf_secret",
    "SSH_AUTH_SOCK": "/tmp/agent",
    "AWS_SECRET_ACCESS_KEY": "aws",
    "PWD": "/somewhere",
}


class ControlledServerEnv(unittest.TestCase):
    def served(self, *sets):
        load = functools.partial(loader.load, RUNS[0].with_name("llama.yaml"), env={})
        (cfg,) = load(["engine.model=/w", "hardware.visible_devices=1", "mode.grid=null", *sets])
        return cfg

    def launch(self, cfg):
        prov: dict = {}
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, SHELL, clear=True),
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner.serve, "run"),
        ):
            runner.serve_one(cfg, Path(td), set(), mock.Mock(provenance=prov))
        return start.call_args.args[0], prov

    def test_the_allowlist_keeps_what_a_server_needs_and_nothing_else(self):
        with mock.patch.dict(os.environ, SHELL, clear=True):
            kept = runner.env_map.controlled_server_env()
        self.assertEqual(
            sorted(kept), ["CUDA_HOME", "CUDA_VISIBLE_DEVICES", "HF_TOKEN", "HOME", "PATH", "VLLM_LOGGING_LEVEL"]
        )

    def test_a_controlled_server_starts_from_an_empty_environment(self):
        spec, prov = self.launch(self.served("hardware.backend=cuda", "engine.env={VLLM_USE_RUST_FRONTEND: 1}"))
        argv = spec.child_argv(list(spec.server_argv))
        self.assertEqual(argv[:2], ["env", "-i"])
        given = dict(a.split("=", 1) for a in argv[2 : argv.index(spec.server_argv[0])])
        self.assertEqual(given["PATH"], "/venv/bin:/usr/bin")
        self.assertEqual(given["VLLM_USE_RUST_FRONTEND"], "1")  # engine.env on top
        self.assertEqual(given["CUDA_VISIBLE_DEVICES"], "1")  # the run's pin beats the shell's 7
        self.assertNotIn("SSH_AUTH_SOCK", given)
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", given)
        # run.json gets exactly that environment, its secrets redacted.
        self.assertEqual(prov["server_env"], "controlled")
        self.assertEqual(prov["launch_env"], runner.redact(given))
        self.assertEqual(prov["launch_env"]["HF_TOKEN"], "REDACTED")
        self.assertIsNone(prov["inherited_env"])

    def test_inherit_keeps_the_shell_and_records_what_it_passes(self):
        spec, prov = self.launch(self.served("hardware.server_env=inherit"))
        self.assertFalse(spec.env_clear)
        self.assertEqual(spec.child_argv(["x"])[0], "env")
        self.assertNotEqual(spec.child_argv(["x"])[1], "-i")
        self.assertEqual(prov["server_env"], "inherit")
        self.assertEqual(prov["inherited_env"]["VLLM_LOGGING_LEVEL"], "DEBUG")

    def test_the_dry_run_shows_the_controlled_argv_with_secrets_redacted(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, SHELL, clear=True), contextlib.redirect_stdout(out):
            runner.dry_run(self.served(), Path("r"))
        line = next(x for x in out.getvalue().splitlines() if x.startswith("server = "))
        self.assertTrue(line.startswith("server = env -i "))
        self.assertIn("PATH=/venv/bin:/usr/bin", line)
        self.assertIn("HF_TOKEN=REDACTED", line)
        self.assertNotIn("hf_secret", line)
        self.assertNotIn("SSH_AUTH_SOCK", line)


class InProcessEnv(unittest.TestCase):
    def test_export_replaces_what_the_process_holds(self):
        with mock.patch.dict(os.environ, {"NCCL_PROTO": "LL"}, clear=True):
            names = runner.env_map.export({"NCCL_PROTO": "Simple", "NCCL_ALGO": ""})
            self.assertEqual((os.environ["NCCL_PROTO"], names), ("Simple", ["NCCL_PROTO"]))
            self.assertNotIn("NCCL_ALGO", os.environ)

    def test_a_server_point_after_an_in_process_one_drops_its_exports(self):
        load = functools.partial(loader.load, RUNS[0].with_name("llama.yaml"), env={})
        (grid,) = load(
            ["engine.model=/w", "hardware.visible_devices=0", "hardware.link_profile=pcie", "mode.return_outputs=text"]
        )
        (served,) = load(
            [
                "engine.model=/w",
                "hardware.backend=cuda",
                "hardware.link_profile=nvlink",
                "hardware.visible_devices=1",
                "mode.grid=null",
                "hardware.server_env=inherit",
            ]
        )
        exported = set()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter"),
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

    def test_a_multi_point_in_process_matrix_names_its_gpus(self):
        run = {
            "model": "llama31_8b",
            "workload": {"kind": "grid"},
            "mode": {"grid": "smoke", "return_outputs": "text"},
            "matrix": {"engine.gpu_util": [0.8, 0.9]},
        }
        with scratch_configs("sweep", run) as (path, td):
            with self.assertRaisesRegex(ConfigError, "set hardware.visible_devices"):
                runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True)
            with mock.patch.object(runner, "run_one") as run_one:
                runner.main(
                    path, ["engine.model=/w", "hardware.visible_devices=0"], results_dir=td, allow_unverified=True
                )
        self.assertEqual(run_one.call_count, 2)

    def test_probe_points_count_as_in_process(self):
        probe = {"mode": "probe", "probe": "gemm", "probe_args": "--gpu-label A100"}
        for matrix, sets, refused in (
            ({"mode.probe_args": ["--gpu-label A", "--gpu-label B"]}, [], "set hardware.visible_devices"),
            ({"mode.probe_args": ["--gpu-label A", "--gpu-label B"]}, ["hardware.visible_devices=0"], None),
            ({"hardware.visible_devices": ["0", "1"]}, [], "one process cannot change"),
        ):
            with (
                self.subTest(sets=sets, matrix=matrix),
                scratch_configs("p", {"mode": probe, "matrix": matrix}) as (path, td),
                mock.patch.object(runner, "run_one") as run_one,
            ):
                if refused:
                    with self.assertRaisesRegex(ConfigError, refused):
                        runner.main(path, sets, results_dir=td, allow_unverified=True)
                else:
                    runner.main(path, sets, results_dir=td, allow_unverified=True)
                self.assertEqual(run_one.call_count, 0 if refused else 2)
        (grid,) = loader.load(
            RUNS[0].with_name("llama.yaml"),
            ["engine.model=/w", "hardware.visible_devices=0", "mode.return_outputs=text"],
            env={},
        )
        (gemm,) = loader.load(
            RUNS[0].with_name("llama.yaml"),
            ["hardware.visible_devices=1", "mode.mode=probe", "mode.probe=gemm", "mode.grid=null"],
            env={},
        )
        with self.assertRaisesRegex(ConfigError, "one process cannot change"):
            runner.refuse_mixed_in_process([grid, gemm])


class ReadyTimeout(unittest.TestCase):
    def test_hardware_ready_timeout_reaches_the_launcher(self):
        (cfg,) = loader.load(
            RUNS[0].with_name("llama.yaml"),
            ["engine.model=/w", "hardware.visible_devices=0", "mode.grid=null", "hardware.ready_timeout_s=10800"],
            env={},
        )
        with (
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner.env_map, "export"),
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter"),
            mock.patch.object(runner.serve, "run"),
            tempfile.TemporaryDirectory() as td,
        ):
            runner.run_one(cfg, Path(td))
        self.assertEqual(start.call_args.kwargs["timeout_s"], 10800)
        self.assertEqual(start.call_args.kwargs["backend"], "local")

    def test_trace_is_built_before_the_server_launches(self):
        (cfg,) = loader.load(
            RUNS[0].with_name("llama.yaml"), ["engine.model=/w", "hardware.visible_devices=0", "mode.grid=null"], env={}
        )
        with (
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner, "build_trace", side_effect=ValueError("bad")),
            tempfile.TemporaryDirectory() as td,
            self.assertRaisesRegex(ValueError, "bad"),
        ):
            runner.run_one(cfg, Path(td))
        start.assert_not_called()

    def test_dry_run_shows_it(self):
        out, _ = qbench(
            "run",
            str(RUNS[0].with_name("llama.yaml")),
            "--dry-run",
            "--set",
            "engine.model=/w",
            "--set",
            "hardware.ready_timeout_s=3600",
        )
        self.assertIn("hardware.ready_timeout_s = 3600  (cli)", out.splitlines())


class DockerDryRun(unittest.TestCase):
    def test_dry_run_prints_the_docker_command(self):
        out, exit_msg = qbench(
            "run",
            str(RUNS[0].with_name("llama-tp1-docker.yaml")),
            "--dry-run",
            "--set",
            "engine.model=/w",
            "--set",
            "hardware.hf_home=/hf",
            "--set",
            "hardware.backend=cuda",
        )
        self.assertIsNone(exit_msg)
        self.assertIn("hardware.launcher = 'docker'  (run)", out.splitlines())
        (line,) = [x for x in out.splitlines() if x.startswith("docker = ")]
        self.assertRegex(
            line,
            r"^docker = docker run -d --pull=never --init --name "
            r"qbench-llama-tp1-docker-\d+-[0-9a-f]{6} "
            r"--gpus '\"device=0\"' ",
        )
        self.assertTrue(
            line.endswith(
                "vllm/vllm-openai:v0.26.0 serve /w --port 8000 "
                "--tensor-parallel-size 1 --dtype float16 --max-model-len "
                "9216 --gpu-memory-utilization 0.9 "
                "--no-enable-prefix-caching --enable-chunked-prefill "
                "--trust-remote-code --enable-prompt-tokens-details"
            )
        )

    def test_run_hands_the_launcher_docker_and_the_gpus(self):
        (cfg,) = loader.load(
            RUNS[0].with_name("llama-tp1-docker.yaml"),
            ["engine.model=/w", "hardware.backend=cuda", "hardware.visible_devices=3,5"],
            env={},
        )
        with (
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner.env_map, "export"),
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner, "RunWriter"),
            mock.patch.object(runner.serve, "run"),
            tempfile.TemporaryDirectory() as td,
        ):
            runner.run_one(cfg, Path(td))
        kw = start.call_args.kwargs
        self.assertEqual((kw["backend"], kw["cfg"], kw["gpus"]), ("docker", cfg, "3,5"))

    def test_dry_run_prints_no_secret(self):
        run = yaml.safe_load(RUNS[0].with_name("llama-tp1-docker.yaml").read_text())
        run["engine"]["extra"] = {"vllm": {"api_key": "sk-live"}}
        with scratch_configs("secret", run) as (path, _):
            out, exit_msg = qbench("run", str(path), "--dry-run", "--set", "engine.model=/w")
        self.assertIsNone(exit_msg)
        self.assertNotIn("sk-live", out)
        self.assertIn("engine.extra.vllm = {'api_key': 'REDACTED'}  (run)", out.splitlines())
        docker = next(ln for ln in out.splitlines() if ln.startswith("docker = ")).split()
        self.assertEqual(docker[docker.index("VLLM_API_KEY") - 1], "-e")

    def test_docker_without_an_image_is_refused(self):
        _, exit_msg = qbench(
            "run",
            str(RUNS[0].with_name("llama-tp1-docker.yaml")),
            "--dry-run",
            "--set",
            "engine.model=/w",
            "--set",
            "engine.image=null",
        )
        self.assertIn("hardware.launcher=docker needs engine.image", exit_msg)

    def test_docker_needs_a_launched_server(self):
        _, exit_msg = qbench(
            "run",
            str(RUNS[0].with_name("llama-tp1.yaml")),
            "--dry-run",
            "--set",
            "engine.model=/w",
            "--set",
            "hardware.launcher=docker",
            "--set",
            "mode.return_outputs=text",
        )
        self.assertIn("needs a launched server", exit_msg)


def session_trace(td):
    sessions = []
    for s in range(2):
        history, turns = [], []
        for t in range(3):
            history = [*history, {"role": "user", "content": f"s{s} t{t}"}]
            turns.append({"turn_idx": t, "messages": history, "prompt_tokens": 4 + 2 * t, "osl_tokens": 3})
            history = [*history, {"role": "assistant", "content": f"reply {t}"}]
        sessions.append({"session_id": f"S{s}", "turns": turns})
    path = Path(td, "t.jsonl")
    path.write_text("".join(json.dumps(x) + "\n" for x in sessions))
    with contextlib.redirect_stdout(io.StringIO()):
        return TrajectorySessionTrace(str(path), min_turns=3, num_sessions=2)


class ChatOverHttp(unittest.TestCase):
    def test_sessions_on_vllm_go_over_chat_with_the_whole_conversation(self):
        (cfg,) = loader.load(
            RUNS[0].with_name("llama.yaml"),
            ["engine.model=/w", "hardware.visible_devices=0", "mode.grid=null", "mode.warmup=0", "mode.concurrency=2"],
            env={},
        )
        with tempfile.TemporaryDirectory() as td, helpers.serve() as (endpoint, posts):
            trace = session_trace(td)
            handle = launcher.Handle("vllm", endpoint, 0, Path(td), mock.Mock())
            with (
                mock.patch.object(runner.launcher, "start", return_value=handle),
                mock.patch.object(handle, "stop"),
                mock.patch.object(runner, "build_trace", return_value=trace),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner.run_one(cfg, Path(td, "run"))
            rows = [json.loads(x) for x in Path(td, "run", "requests.jsonl").read_text().splitlines()]
        self.assertEqual({path for path, _ in posts}, {"/v1/chat/completions"})
        sent = sorted(json.dumps(body["messages"]) for _, body in posts)
        self.assertEqual(sent, sorted(json.dumps(r.messages) for r in trace.requests()))
        self.assertEqual(max(len(body["messages"]) for _, body in posts), 5)
        self.assertEqual([r["success"] for r in rows], [True] * 6)


class FailureRecord(unittest.TestCase):
    def setUp(self):
        """run_probe exports CUDA_VISIBLE_DEVICES into os.environ; undo it per test."""
        patch = mock.patch.dict(os.environ, {}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def run_raising(self, sets=("hardware.visible_devices=0",), **patches):
        (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), ["engine.model=/w", "mode.grid=null", *sets], env={})
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner.launcher, "start", **patches.get("start", {})),
            mock.patch.object(runner.serve, "run", **patches.get("serve", {})),
        ):
            out = Path(td, "run")
            with self.assertRaises(BaseException) as raised:
                runner.run_one(cfg, out)
            doc = json.loads((out / "run.json").read_text())
            files = sorted(p.name for p in out.iterdir())
        return raised.exception, doc, files

    def test_a_failed_launch_is_recorded(self):
        exc, doc, files = self.run_raising(start={"side_effect": RuntimeError("no health")})
        self.assertIsInstance(exc, RuntimeError)
        self.assertEqual(doc["run_status"], {"status": "failed", "reason": "RuntimeError: no health"})
        self.assertEqual(files, ["requests.jsonl", "run.json"])

    def test_translate_gpu_pick_and_env_export_failures_are_recorded(self):
        targets = {
            "translate": (runner.base.get("vllm"), "translate", ()),
            "idle_gpus": (runner.launcher, "idle_gpus", ("hardware.backend=cuda", "hardware.visible_devices=null")),
            "export": (runner.env_map, "export", ("mode.grid=llama_single", "mode.return_outputs=text")),
        }
        for name, (obj, attr, sets) in targets.items():
            with self.subTest(name), mock.patch.object(obj, attr, side_effect=OSError(name)):
                exc, doc, files = self.run_raising(sets=("hardware.visible_devices=0", *sets))
            self.assertIsInstance(exc, OSError)
            self.assertEqual(doc["run_status"], {"status": "failed", "reason": f"OSError: {name}"})
            self.assertEqual(files, ["requests.jsonl", "run.json"])

    def test_ctrl_c_mid_run_is_aborted_and_the_server_stops(self):
        handle = mock.Mock(gpu="H200", endpoint="http://127.0.0.1:1")
        exc, doc, _ = self.run_raising(start={"return_value": handle}, serve={"side_effect": KeyboardInterrupt()})
        self.assertIsInstance(exc, KeyboardInterrupt)
        self.assertEqual(doc["run_status"]["status"], "aborted")
        self.assertEqual(doc["provenance"]["gpu"], "H200")
        handle.stop.assert_called_once_with()

    def test_a_probe_whose_gpu_pick_fails_is_recorded(self):
        with (
            scratch_configs("p", {"mode": {"mode": "probe", "probe": "fake"}}) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": mock.Mock()}),
            mock.patch.object(runner.launcher, "idle_gpus", side_effect=RuntimeError("busy")),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = runner.main(path, results_dir=td / "results", allow_unverified=True)
            doc = json.loads((td / "results" / "p" / "run.json").read_text())
        self.assertEqual(doc["run_status"], {"status": "failed", "reason": "RuntimeError: busy"})
        self.assertEqual((code, out.getvalue()), (1, "FAILED p (failed): RuntimeError: busy\n"))

    def test_a_probe_that_raises_is_recorded(self):
        probe = mock.Mock(**{"main.side_effect": ValueError("bad shape")})
        with (
            scratch_configs("p", {"mode": {"mode": "probe", "probe": "fake"}}) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": probe}),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            code = runner.main(path, results_dir=td / "results", allow_unverified=True)
            doc = json.loads((td / "results" / "p" / "run.json").read_text())
        self.assertEqual(doc["run_status"], {"status": "failed", "reason": "ValueError: bad shape"})
        self.assertEqual(code, 1)
        self.assertIn("Traceback", err.getvalue())  # a crash keeps its traceback though the matrix goes on


class NsysWindowRun(unittest.TestCase):
    def test_the_ended_window_is_written_into_a_finished_run_json(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "run.json").write_text(json.dumps({"provenance": {"finished": "t"}}))
            window = mock.Mock()
            window.end.return_value = {"captured": True, "started_s": 1800.2, "stopped_s": 1871.9}
            writer = mock.Mock(provenance={})
            runner.end_window(window, writer, out)
            provenance = json.loads((out / "run.json").read_text())["provenance"]
        self.assertEqual(provenance["nsys_window"], window.end.return_value)
        self.assertEqual(provenance["finished"], "t")
        self.assertEqual(writer.provenance["nsys_window"], window.end.return_value)

    def test_a_window_on_a_server_another_run_started_is_refused(self):
        sets = ["engine.model=<MODEL>", "allow_unverified=true", "hardware.backend=cpu", "hardware.link_profile=nvlink"]
        sets += ["engine.instrumentation=nsys", "engine.nsys_start_s=10"]
        shared = mock.Mock(spec=launcher.Handle)
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(ConfigError, "needs a server of its own"):
            helpers.publish_trace(td, "terminalbench89", helpers.agent_sessions())
            (cfg,) = loader.load(
                REPO / "configs/runs/xval-llama-terminalbench.yaml", sets, env={"QBENCH_TRACE_ROOT": td}
            )
            runner.serve_one(cfg, Path(td), {}, mock.Mock(provenance={}), server=shared)
        shared.stop.assert_not_called()


def measuring_probe():
    """A probe module whose main records one row, as every probe run that measured something does."""
    probe = mock.Mock()
    probe.main.side_effect = lambda argv: emit(ProbeRow("fake", "fake/A100.csv", {"n": 1}, {"us": 2.0}, "eager"))
    return probe


class ProbeMode(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ, {}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_probe_that_exits_fails_its_point_at_once_and_the_matrix_goes_on(self):
        # argparse on bad probe_args, or a probe refusing its device, exits; the FAILED line is out before the next
        # point starts, so a matrix stopped later still shows it. A kill or a hangup stops every point.
        run = {"mode": {"mode": "probe", "probe": "fake"}, "matrix": {"mode.probe_args": ["--bad", "--good"]}}
        printed = []

        def main(argv):
            if "--bad" in argv:
                raise SystemExit("fake: unrecognized arguments: --bad")
            printed.append(sys.stdout.getvalue())
            emit(ProbeRow("fake", "fake/A100.csv", {"n": 1}, {"us": 2.0}, "eager"))

        probe = mock.Mock()
        probe.main.side_effect = main
        sets = ("--set", "hardware.visible_devices=0")
        with scratch_configs("p", run) as (path, td), mock.patch.dict(sys.modules, {"quettabench.probes.fake": probe}):
            out, exit_msg = qbench("run", str(path), *sets, "--allow-unverified", "--results-dir", str(td / "results"))
            statuses = sorted(
                json.loads((d / "run.json").read_text())["run_status"]["status"] for d in (td / "results").iterdir()
            )
            probe.main.side_effect = lambda argv: (_ for _ in ()).throw(runner.Signalled(128 + signal.SIGTERM))
            _, killed = qbench("run", str(path), *sets, "--allow-unverified", "--results-dir", str(td / "again"))
        self.assertEqual((exit_msg, statuses), ("1", ["failed", "ok"]))
        self.assertIn("(failed): fake exited: fake: unrecognized arguments: --bad", printed[0])
        self.assertEqual(killed, str(128 + signal.SIGTERM))
        self.assertEqual(probe.main.call_count, 3)  # the kill stopped the matrix at its first point

    def test_probe_gets_its_flags_and_the_run_dir(self):
        run = {"mode": {"mode": "probe", "probe": "fake", "probe_args": "--gpu-label A100 --wide"}}
        probe = measuring_probe()
        with (
            scratch_configs("gemm-a100", run) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": probe}),
        ):
            _, exit_msg = qbench("run", str(path), "--allow-unverified", "--results-dir", str(td / "results"))
            doc = json.loads((td / "results" / "gemm-a100" / "run.json").read_text())
        self.assertIsNone(exit_msg)
        argv = ["--gpu-label", "A100", "--wide", "--out", str(td / "results" / "gemm-a100")]
        probe.main.assert_called_once_with(argv)
        self.assertEqual(doc["summary"], {"probe": "fake", "argv": argv})

    def test_a_probe_run_that_records_nothing_fails(self):
        run = {"mode": {"mode": "probe", "probe": "fake", "probe_args": "--gpu-label A100"}}
        with (
            scratch_configs("p", run) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": mock.Mock()}),
        ):
            out, exit_msg = qbench("run", str(path), "--allow-unverified", "--results-dir", str(td / "results"))
            status = json.loads((td / "results" / "p" / "run.json").read_text())["run_status"]
        self.assertEqual(exit_msg, "1")
        why = "fake: the run recorded no rows and wrote no output of its own, so it measured nothing"
        self.assertIn(f"FAILED p (failed): {why}", out)
        self.assertEqual(status, {"status": "failed", "reason": why})

    def test_probe_runs_on_the_runs_gpus(self):
        seen = []

        def import_probe(name):
            seen.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
            return measuring_probe()

        for hardware, idle, gpus in (({"visible_devices": "2,3"}, None, "2,3"), ({}, "5", "5")):
            run = {"mode": {"mode": "probe", "probe": "fake"}, "hardware": hardware}
            with (
                self.subTest(gpus=gpus),
                scratch_configs("p", run) as (path, td),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.dict(sys.modules, {"quettabench.probes.fake": mock.Mock()}),
                mock.patch.object(runner.importlib, "import_module", side_effect=import_probe),
                mock.patch.object(launcher, "idle_gpus", side_effect=lambda n, b, pinned=None: pinned or idle) as pick,
            ):
                runner.main(path, results_dir=td / "results", allow_unverified=True)
                doc = json.loads((td / "results" / "p" / "run.json").read_text())
            self.assertEqual(seen.pop(), gpus)
            self.assertEqual(doc["provenance"]["launch_env"], {"CUDA_VISIBLE_DEVICES": gpus})
            self.assertEqual(pick.call_args.kwargs["pinned"], hardware.get("visible_devices"))

    def test_a_run_dir_with_a_run_is_refused_without_overwrite(self):
        run = {"mode": {"mode": "probe", "probe": "fake"}}
        old_files = (
            "run.json",
            "requests.jsonl",
            "engine.json",
            "server.log",
            "bench.log",
            "run.json.tmp",
            "nsys.sqlite",
            "nsys-512x8.nsys-rep",
        )
        with (
            scratch_configs("p", run) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": measuring_probe()}),
        ):
            out = td / "results" / "p"
            (out / "gemm").mkdir(parents=True)
            for name in old_files:
                (out / name).write_text("old\n")
            (out / "gemm" / "table.csv").write_text("old\n")
            (out / "profile.json").write_text(json.dumps({"metrics": {"old": 1}}))
            argv = ("run", str(path), "--allow-unverified", "--results-dir", str(td / "results"))
            _, refused = qbench(*argv)
            self.assertEqual((out / "requests.jsonl").read_text(), "old\n")
            _, exit_msg = qbench(*argv, "--overwrite")
            left = sorted(p.name for p in out.iterdir())
            rows = (out / "requests.jsonl").read_text()
            doc = json.loads((out / "run.json").read_text())
            prof = profiler.profile(out, ["cost"], gpu_cost_hr=1.0)
        self.assertIn(
            f"{out} already holds a run (no readable run.json: a run still going, or one killed); remove that dir",
            refused,
        )
        self.assertIsNone(exit_msg)
        self.assertEqual(left, ["requests.jsonl", "rows.jsonl", "run.json"])
        self.assertEqual(rows, "")
        self.assertEqual(doc["summary"]["probe"], "fake")
        self.assertNotIn("metrics", prof)
        self.assertEqual(prof["sources_run"], ["cost"])

    def test_overwrite_never_empties_a_dir_qbench_did_not_make(self):
        run = {"mode": {"mode": "probe", "probe": "fake"}}
        with (
            scratch_configs("p", run) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": mock.Mock()}),
        ):
            results, elsewhere = td / "results", td / "elsewhere"
            elsewhere.mkdir()
            (elsewhere / "run.json").write_text("{}")
            (elsewhere / "keep.txt").write_text("mine\n")
            results.mkdir()
            (results / "p").symlink_to(elsewhere)
            argv = ("run", str(path), "--allow-unverified", "--results-dir", str(results), "--overwrite")
            _, linked = qbench(*argv)
            self.assertEqual(sorted(p.name for p in elsewhere.iterdir()), ["keep.txt", "run.json"])
            (results / "p").unlink()
            (results / "p").mkdir()
            (results / "p" / "notes.txt").write_text("mine\n")
            _, foreign = qbench(*argv)
            self.assertEqual([p.name for p in (results / "p").iterdir()], ["notes.txt"])
        self.assertIn("is a symlink", linked)
        self.assertIn("holds no run.json, requests.jsonl or engine.json", foreign)

    def test_only_a_run_dir_directly_under_results_is_ever_emptied(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td, "results")
            for out in (Path(td, "x"), results, results / "a" / "b", results / ".." / "x"):
                out.mkdir(parents=True, exist_ok=True)
                (out / "run.json").write_text("{}")
                with self.subTest(out=str(out)), self.assertRaisesRegex(ConfigError, "not a run dir directly under"):
                    runner.holds_run(out, results)
                self.assertTrue((out / "run.json").exists())
                (out / "run.json").unlink()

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

    def test_clearing_leaves_no_dir_behind(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td, "results")
            (results / "p" / "sub").mkdir(parents=True)
            (results / "p" / "run.json").write_text("{}")
            (results / "p" / "sub" / "x").write_text("1")
            runner.clear_run_dir(results / "p")
            self.assertEqual(list(results.iterdir()), [])

    def test_an_interrupted_clear_leaves_no_run_export_reads(self):
        from quettabench.export import quettasim

        with tempfile.TemporaryDirectory() as td:
            results = Path(td, "results")
            (results / "p" / "ncu" / "gemm").mkdir(parents=True)
            (results / "p" / "ncu" / "gemm" / "H100.csv").write_text("M,N,K\n")
            (results / "p" / "run.json").write_text(json.dumps({"run_status": {"status": "ok"}}))
            (results / "p" / "requests.jsonl").write_text("")
            with (
                mock.patch.object(runner.shutil, "rmtree", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                runner.clear_run_dir(results / "p")
            (aside,) = results.iterdir()
            self.assertTrue(aside.name.startswith(".clearing-"))
            self.assertEqual([p.name for p in aside.iterdir()], ["ncu"])
            (aside / "run.json").write_text(json.dumps({"run_status": {"status": "ok"}}))
            quettasim.run_dirs.cache_clear()
            self.assertEqual(quettasim.run_dirs(results), {})
            quettasim.run_dirs.cache_clear()

    def test_a_failed_run_is_replaced_without_overwrite(self):
        run = {"mode": {"mode": "probe", "probe": "fake"}}
        with (
            scratch_configs("p", run) as (path, td),
            mock.patch.dict(sys.modules, {"quettabench.probes.fake": mock.Mock()}),
        ):
            out = td / "results" / "p"
            out.mkdir(parents=True)
            argv = ("run", str(path), "--allow-unverified", "--results-dir", str(td / "results"))
            # An ok run here holds no config, so it is not this point's.
            for status, refused in (("failed", False), ("aborted", False), ("ok", True), ("partial", True)):
                (out / "run.json").write_text(json.dumps({"run_status": {"status": status}}))
                (out / "requests.jsonl").write_text("old\n")
                _, exit_msg = qbench(*argv)
                with self.subTest(status):
                    self.assertEqual("already holds a run" in (exit_msg or ""), refused)
                    self.assertEqual((out / "requests.jsonl").read_text(), "old\n" if refused else "")

    def test_a_name_that_is_no_probe_is_refused(self):
        for name in ("nope", "base", "_timing", "../cli"):
            with self.subTest(name), scratch_configs("p", {"mode": {"mode": "probe", "probe": name}}) as (path, td):
                _, exit_msg = qbench("run", str(path), "--allow-unverified", "--results-dir", str(td / "results"))
                self.assertFalse((td / "results").exists())
            self.assertIn("is not a module under quettabench/probes/ with a main", exit_msg)
        self.assertTrue(runner.is_probe("gemm"))

    def test_probe_mode_needs_a_probe(self):
        with scratch_configs("bare", {"mode": {"mode": "probe"}}) as (path, _):
            _, exit_msg = qbench("run", str(path), "--dry-run", "--allow-unverified")
        self.assertIn("mode=probe needs mode.probe", exit_msg)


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


@contextlib.contextmanager
def measured(serve_run, source="c0ffee", build="vllm 1.0", gpu="Test GPU", weights="w1"):
    """Every run point launched as handle_at and measured by serve_run, on a host whose engine build, GPU name and
    weights revision are those given, from quettabench code whose source hashes to source."""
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


class EngineBuild(unittest.TestCase):
    """What a launch would run and what it takes from the shell, told before it starts, for the rerun check."""

    def cfg(self, *sets):
        (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), ["engine.model=/w", "mode.grid=null", *sets], env={})
        return cfg

    def test_a_python_names_its_engine_package_version_and_an_image_its_id(self):
        local = self.cfg("hardware.provision.py=/venv/bin/python")
        docker = self.cfg("hardware.launcher=docker", "engine.image=vllm/vllm-openai:v0.34.0")
        done = mock.Mock(returncode=0, stdout="0.34.0\n")
        with mock.patch.object(runner.subprocess, "run", return_value=done) as run:
            self.assertEqual(runner.engine_build(local), "vllm 0.34.0")
            argv = run.call_args.args[0]
            done.stdout = "sha256:abc\n"
            self.assertEqual(runner.engine_build(docker), "image vllm/vllm-openai:v0.34.0 sha256:abc")
        self.assertEqual((argv[:2], argv[-1]), (["/venv/bin/python", "-c"], "vllm"))

    def test_an_engine_that_cannot_be_told_before_launch_is_none(self):
        cfgs = [self.cfg(), self.cfg("hardware.launcher=attach"), self.cfg("hardware.provision.py=/venv/bin/python")]
        with mock.patch.object(runner.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="")):
            self.assertEqual([runner.engine_build(c) for c in cfgs], [None, None, None])

    def test_the_servers_shell_env_leaves_out_the_gpu_picks(self):
        cfgs = (
            self.cfg(),
            self.cfg("hardware.launcher=docker", "engine.image=i"),
            self.cfg("hardware.launcher=attach"),
        )
        shell = {"VLLM_USE_V1": "1", "CUDA_VISIBLE_DEVICES": "3", "UNRELATED": "x"}
        with mock.patch.dict(os.environ, shell, clear=True):
            self.assertEqual([runner.shell_env(c) for c in cfgs], [{"VLLM_USE_V1": "1"}, {}, None])


class PinnedGpus(unittest.TestCase):
    def test_pinned_gpus_another_process_holds_are_refused_once_before_the_first_point(self):
        def cfg(devices, launch="local", name="p"):
            hardware = HardwareCfg(backend="cuda", visible_devices=devices, launcher=launch)
            return Config(EngineCfg(), WorkloadCfg(), ModeCfg(), hardware, run_name=name)

        smi = mock.Mock(stdout="0, GPU-a0, 70000\n1, GPU-b1, 3\n")
        with mock.patch.object(launcher.subprocess, "run", return_value=smi) as run:
            runner.refuse_held_pins([cfg("1"), cfg("1", name="q"), cfg("0", "attach")])
            looks = run.call_count  # one look per pinned list; an attached server's GPU is its own
            with self.assertRaisesRegex(
                ConfigError,
                r"visible_devices=1,0: GPU 0 \(70000 MiB used\); 7: GPU 7 \(nvidia-smi lists no such GPU\); free",
            ):
                runner.refuse_held_pins([cfg("1,0"), cfg("7")])
        self.assertEqual(looks, 1)


class KeepGoing(unittest.TestCase):
    """A matrix runs every point: one that stops is recorded in its run.json, listed at the end and makes the exit
    non-zero. Ctrl-C, SIGTERM and SIGHUP still stop the whole matrix."""

    def sweep(self, middle, reuse=False):
        """The three points of SWEEP; the middle one's measured pass does middle(writer)."""
        ran = []

        def serve_run(trace, driver, mode, writer, workload):
            ran.append(mode.concurrency)
            if mode.concurrency == 4:
                middle(writer)
            writer.finish({})

        out, err = io.StringIO(), io.StringIO()
        raised = None
        with (
            scratch_configs("sweep", SWEEP) as (path, td),
            measured(serve_run) as (started, stopped),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            try:
                code = runner.main(path, ["engine.model=/w"], results_dir=td, allow_unverified=True, reuse_server=reuse)
            except BaseException as e:
                code, raised = None, e
            statuses = {
                p.name: json.loads((p / "run.json").read_text())["run_status"]
                for p in td.iterdir()
                if (p / "run.json").exists()
            }
        return {
            "code": code,
            "raised": raised,
            "ran": ran,
            "statuses": statuses,
            "out": out.getvalue(),
            "err": err.getvalue(),
            "started": started.call_count,
            "stopped": stopped.call_count,
        }

    def test_a_point_that_stops_is_listed_and_the_next_points_still_run(self):
        why = "ABORT: 1 of 4 agents had not finished a first play at the 60 s deadline"
        got = self.sweep(lambda writer: writer.stop(None, "aborted", why, 1))
        self.assertEqual(got["ran"], [1, 4, 16])
        self.assertEqual(got["code"], 1)
        self.assertEqual(got["statuses"]["sweep-concurrency4"], {"status": "aborted", "reason": why})
        self.assertEqual([got["statuses"][f"sweep-concurrency{c}"]["status"] for c in (1, 16)], ["ok", "ok"])
        self.assertEqual(got["out"].splitlines()[-1], f"FAILED sweep-concurrency4 (aborted): {why}")
        self.assertEqual(got["stopped"], 3)  # each point's own server

    def test_a_crash_is_listed_with_its_traceback_and_the_next_points_still_run(self):
        def crash(writer):
            raise RuntimeError("boom")

        got = self.sweep(crash)
        self.assertEqual((got["ran"], got["code"]), ([1, 4, 16], 1))
        self.assertEqual(got["statuses"]["sweep-concurrency4"], {"status": "failed", "reason": "RuntimeError: boom"})
        self.assertIn("Traceback", got["err"])
        self.assertIn("FAILED sweep-concurrency4 (failed): RuntimeError: boom", got["out"])

    def test_ctrl_c_and_a_kill_or_hangup_stop_the_whole_matrix(self):
        for stop in (KeyboardInterrupt(), SystemExit(128 + signal.SIGTERM), SystemExit(128 + signal.SIGHUP)):
            with self.subTest(stop=type(stop).__name__):

                def interrupt(writer, stop=stop):
                    raise stop

                got = self.sweep(interrupt)
                self.assertIs(got["raised"], stop)
                self.assertEqual(got["ran"], [1, 4])
                self.assertNotIn("sweep-concurrency16", got["statuses"])
                self.assertEqual(got["stopped"], 2)  # the interrupted point's server is stopped too

    def test_a_point_that_fails_on_a_shared_server_hands_the_next_point_a_fresh_one(self):
        got = self.sweep(lambda writer: writer.stop(None, "aborted", "ABORT: x", 1), reuse=True)
        self.assertEqual(got["ran"], [1, 4, 16])
        self.assertEqual((got["started"], got["stopped"]), (2, 2))


class Rerun(unittest.TestCase):
    """A matrix run again keeps each point's ok run shown to be this point's (config, trace, code, engine build, GPU,
    weights and the server's shell environment), runs again the points that ended aborted or failed, and refuses
    every other leftover, naming the dir and the fields, unless --overwrite."""

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.trace = self.root / "t.jsonl"
        self.trace.write_text('{"prompt_len": 8, "output_length": 4}\n')

    def run_sweep(self, *sets, ended=None, overwrite=False, **host):
        """Run SWEEP on self.trace on a host as measured() takes it; ended maps a concurrency to the status its
        run.json ends with. Returns the concurrencies measured and stdout."""
        ran = []

        def serve_run(trace, driver, mode, writer, workload):
            ran.append(mode.concurrency)
            writer.finish({}, status=(ended or {}).get(mode.concurrency, "ok"))

        run = {**SWEEP, "workload": {"source": str(self.trace)}}
        with (
            scratch_configs("sweep", run) as (path, _),
            measured(serve_run, **host),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            cfgs = loader.load(path, ["engine.model=/w", "allow_unverified=true", *sets], env={})
            runner.run_configs(cfgs, results_dir=self.root / "results", overwrite=overwrite)
        return ran, out.getvalue()

    def run_json(self, concurrency):
        return self.root / "results" / f"sweep-concurrency{concurrency}" / "run.json"

    def test_ok_points_are_kept_and_the_points_that_stopped_run_again(self):
        self.assertEqual(self.run_sweep(ended={4: "aborted", 16: "failed"})[0], [1, 4, 16])
        ran, out = self.run_sweep()
        self.assertEqual(ran, [4, 16])
        self.assertIn("SKIP sweep-concurrency1: ", out)
        self.assertEqual(self.run_sweep()[0], [])
        provenance = json.loads(self.run_json(1).read_text())["provenance"]
        self.assertEqual(
            [provenance[k] for k in ("bench_sha", "bench_dirty", "trace_sha256")],
            ["c0ffee", False, runner.sha256_file(self.trace)],
        )
        self.assertEqual(
            [provenance[k] for k in list(runner.RERUN_IDENTITY)[:4]], ["c0ffee", "vllm 1.0", "Test GPU", "w1"]
        )
        self.assertIsInstance(provenance["server_shell_env"], dict)
        self.assertEqual(provenance["workload_profile"], {})  # a trace file, which its sha256 holds

    def test_a_launch_resolves_its_weights_revision_once(self):
        def serve_run(trace, driver, mode, writer, workload):
            writer.finish({})

        run = {**SWEEP, "workload": {"source": str(self.trace)}}
        with (
            scratch_configs("sweep", run) as (path, _),
            measured(serve_run),
            mock.patch.object(runner.serve, "weights_revision", return_value=(None, "/w is not cached")) as weights,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cfgs = loader.load(path, ["engine.model=/w", "allow_unverified=true"], env={})
            runner.run_configs(cfgs, results_dir=self.root / "results")
        provenance = json.loads(self.run_json(1).read_text())["provenance"]
        self.assertEqual(weights.call_count, 3)  # one per point
        self.assertEqual(
            (provenance["weights_revision"], provenance["weights_revision_why"]), (None, "/w is not cached")
        )

    def test_a_setting_that_only_decides_when_a_run_gives_up_keeps_the_point(self):
        self.run_sweep()
        ran, out = self.run_sweep("hardware.ready_timeout_s=60", "mode.stall_abort_s=60")
        self.assertEqual(ran, [])
        self.assertIn("SKIP sweep-concurrency1: ", out)

    def test_an_ok_point_shown_to_differ_is_refused_until_overwrite(self):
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
        with (
            mock.patch.dict(os.environ, {"VLLM_ATTENTION_BACKEND": "FLASHINFER"}),
            self.assertRaisesRegex(ConfigError, "server_shell_env differs in VLLM_ATTENTION_BACKEND"),
        ):
            self.run_sweep()
        self.trace.write_text('{"prompt_len": 9, "output_length": 4}\n')
        with self.assertRaisesRegex(ConfigError, "its trace's sha256 is not this one's") as refused:
            self.run_sweep()
        self.assertEqual(str(refused.exception).count("already holds a run"), 3)  # every point, in one message
        self.assertEqual(self.run_sweep(overwrite=True)[0], [1, 4, 16])

    def test_a_point_whose_workload_profile_changed_is_refused(self):
        # A profile's caps, system prompt and sample size reach the requests but not the config or the trace's sha256.
        run = {**SWEEP, "workload": {"source": "chat-singleturn"}}
        profile = live.PROFILES["chat-singleturn"]

        def sweep():
            ran = []

            def serve_run(trace, driver, mode, writer, workload):
                ran.append(mode.concurrency)
                writer.finish({})

            with (
                scratch_configs("sweep", run) as (path, _),
                measured(serve_run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cfgs = loader.load(path, ["engine.model=/w"], env={})
                runner.run_configs(cfgs, results_dir=self.root / "results")
            return ran

        self.assertEqual(sweep(), [1, 4, 16])
        self.assertEqual(json.loads(self.run_json(1).read_text())["provenance"]["workload_profile"]["isl_tokens"], 2048)
        self.assertEqual(sweep(), [])
        edited = dataclasses.replace(profile, isl_tokens=512, system_prompt="another prompt")
        with (
            mock.patch.dict(live.PROFILES, {"chat-singleturn": edited}),
            self.assertRaisesRegex(ConfigError, "workload_profile differs in isl_tokens, system_prompt"),
        ):
            sweep()

    def test_a_server_that_inherits_the_whole_shell_cannot_be_shown_unchanged(self):
        # Only the allowlisted variables a controlled launch passes are recorded; an inherited shell passes any.
        self.run_sweep("hardware.server_env=inherit")
        with (
            mock.patch.dict(os.environ, {"FLASHINFER_DISABLE_VERSION_CHECK": "1"}),
            self.assertRaisesRegex(ConfigError, "server_shell_env cannot be checked"),
        ):
            self.run_sweep("hardware.server_env=inherit")
        self.assertIsNone(json.loads(self.run_json(1).read_text())["provenance"]["server_shell_env"])

    def test_what_a_rerun_checks_is_what_the_run_recorded_from_one_table(self):
        self.run_sweep()
        with mock.patch.dict(runner.RERUN_IDENTITY, {"engine_build": lambda c: "vllm 2.0"}):
            with self.assertRaisesRegex(ConfigError, "engine_build 'vllm 1.0' vs 'vllm 2.0'"):
                self.run_sweep()
            self.assertEqual(self.run_sweep(overwrite=True)[0], [1, 4, 16])
            self.assertEqual(json.loads(self.run_json(1).read_text())["provenance"]["engine_build"], "vllm 2.0")
            self.assertEqual(self.run_sweep()[0], [])

    def test_an_ok_point_that_cannot_be_checked_is_refused_and_kept(self):
        # An engine found on PATH, or a run.json from before a field was recorded: never re-measured on its own.
        self.run_sweep()
        with self.assertRaisesRegex(ConfigError, "engine_build cannot be checked") as refused:
            self.run_sweep(build=None)
        self.assertIn(f"{self.run_json(1).parent} already holds a run", str(refused.exception))
        self.assertIn("remove that dir to run the point again, or pass --overwrite", str(refused.exception))
        doc = json.loads(self.run_json(4).read_text())
        del doc["provenance"]["weights_revision"]
        self.run_json(4).write_text(json.dumps(doc))
        with self.assertRaisesRegex(ConfigError, "weights_revision cannot be checked"):
            self.run_sweep()
        self.assertEqual(json.loads(self.run_json(1).read_text())["run_status"]["status"], "ok")

    def test_a_partial_run_or_one_without_run_json_is_refused_and_nothing_is_emptied(self):
        self.run_sweep(ended={1: "failed", 4: "partial"})
        self.run_json(16).unlink()  # a run still going, or one killed
        with self.assertRaises(ConfigError) as refused:
            self.run_sweep()
        self.assertIn(
            f"{self.run_json(4).parent} already holds a run (it ended partial); remove that dir",
            str(refused.exception),
        )
        self.assertIn(
            f"{self.run_json(16).parent} already holds a run (no readable run.json: a run still going, or one killed)",
            str(refused.exception),
        )
        self.assertTrue(self.run_json(1).exists())  # the failed point is emptied only once nothing is refused


def jsonl_trace(root, *rows):
    path = Path(root, "t.jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


class PreLaunchRefusals(unittest.TestCase):
    """A request the Config cannot serve is refused when the trace is built, before the server starts."""

    def build(self, rows, *sets):
        with tempfile.TemporaryDirectory() as td:
            source = jsonl_trace(td, *rows)
            (cfg,) = loader.load(
                RUNS[0].with_name("llama.yaml"),
                ["engine.model=/w", "mode.grid=null", "workload.kind=live", f"workload.source={source}", *sets],
                env={},
            )
            return runner.build_trace(cfg)

    def test_a_request_without_an_output_length_under_ignore_eos_is_refused(self):
        rows = ({"prompt_len": 8, "output_length": 4}, {"prompt_len": 8})
        self.assertEqual(len(self.build(rows).requests()), 2)
        for flag in ("mode.ignore_eos=true", "mode.exact_output_length=true"):
            with self.subTest(flag), self.assertRaisesRegex(ConfigError, "request 1 of the trace has no output length"):
                self.build(rows, flag)

    def test_a_grid_trace_is_hashed_from_the_file_trace_file_names_as_the_rerun_check_hashes_it(self):
        with tempfile.TemporaryDirectory() as td:
            corpus, other = Path(td, "corpus.txt"), Path(td, "other.txt")
            corpus.write_text("words")
            other.write_text("other words")
            (cfg,) = loader.load(
                RUNS[0].with_name("llama.yaml"),
                [
                    "engine.model=/w",
                    "workload.prompt_mode=corpus",
                    f"workload.source={corpus}",
                    "mode.return_outputs=text",
                ],
                env={},
            )
            self.assertEqual(runner.build_trace(cfg).file_sha256, runner.sha256_file(corpus))
            with mock.patch.object(runner, "trace_file", return_value=str(other)):
                self.assertEqual(runner.build_trace(cfg).file_sha256, runner.sha256_file(other))
            with mock.patch.object(runner, "trace_file", return_value=None):
                self.assertIsNone(runner.build_trace(cfg).file_sha256)

    def test_a_matched_kv_pool_its_gpus_cannot_hold_beside_the_weights_is_refused_before_launch(self):
        # 819,200 tokens of Llama 8B's 128 KiB each are 100 GiB; with 15 GiB of weights they need 115 GiB.
        h200 = 143771 * 2**20
        matched = [
            "engine.model=/w",
            "mode.grid=null",
            "engine.settings=matched",
            "engine.kv_cache_tokens=819200",
            "engine.max_running=64",
            "engine.prefill_chunk_tokens=8192",
            "engine.prefix_caching=true",
            "engine.kv_bytes_per_token=131072",
            "engine.weights_gib=15",
        ]

        def check(*sets, gpu_bytes=h200):
            (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), [*matched, *sets], env={})
            with mock.patch.object(runner.launcher, "accelerator", return_value=("H200", gpu_bytes)):
                runner.refuse_unfit_pool(cfg)

        check("engine.gpu_util=0.85")  # 104.3 GiB beside the weights: the 27 Nov H200 run's setting
        with self.assertRaisesRegex(
            ConfigError,
            r"kv_cache_tokens=819200 needs 100.0 GiB; beside 15 GiB of weights, 1 GPU\(s\) at gpu_util 0.8 hold 97.3",
        ):
            check("engine.gpu_util=0.8")
        with self.assertRaisesRegex(ConfigError, "at gpu_util 1.0 hold"):
            check(gpu_bytes=80 * 2**30)
        check("engine.gpu_util=0.8", gpu_bytes=None)  # no GPU memory to tell: the startup log's check stands
        check("engine.gpu_util=0.8", "engine.weights_gib=null")

    def test_a_matched_pool_is_sized_at_its_kv_dtypes_bytes_per_element(self):
        # Llama 3.1 8B keeps 32 layers of 8 KV heads of 128: 64 KiB a token in fp8, 128 KiB in bf16. So 1,638,400 fp8
        # tokens are 100 GiB, which 0.85 of an H200 holds beside 15 GiB of weights.
        shape = {"hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "num_hidden_layers": 32}
        h200 = 143771 * 2**20
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text(json.dumps({**shape, "head_dim": 128}))

            def check(kv_dtype):
                sets = [f"engine.model={model}", "mode.grid=null", "engine.settings=matched", "engine.max_running=64"]
                sets += ["engine.prefill_chunk_tokens=8192", "engine.prefix_caching=true", "engine.weights_gib=15"]
                sets += ["engine.gpu_util=0.85", "engine.kv_cache_tokens=1638400", f"engine.kv_cache_dtype={kv_dtype}"]
                (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), sets, env={})
                with mock.patch.object(runner.launcher, "accelerator", return_value=("H200", h200)):
                    runner.refuse_unfit_pool(cfg)

            check("fp8")
            with self.assertRaisesRegex(ConfigError, "kv_cache_tokens=1638400 needs 200.0 GiB"):
                check("auto")
            check("nvfp4")  # scales beside its values: left to the startup log's check

    def test_an_auto_kv_pool_on_a_checkpoint_naming_its_kv_dtype_is_left_to_the_startup_log(self):
        # vLLM's auto takes a modelopt checkpoint's kv_cache_quant_algo, so 2 bytes an element would refuse a pool that
        # fits; from config.json's quantization_config or, from older exports, hf_quant_config.json.
        shape = {"hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "num_hidden_layers": 32}
        fp8_kv = {"quant_method": "modelopt", "quantization": {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8"}}
        h200 = 143771 * 2**20
        for where in ("config.json", "hf_quant_config.json", None):
            with self.subTest(where), tempfile.TemporaryDirectory() as model:
                config = {**shape, "head_dim": 128}
                if where == "config.json":
                    config["quantization_config"] = fp8_kv
                elif where:
                    Path(model, where).write_text(json.dumps({"producer": {"name": "modelopt"}, **fp8_kv}))
                Path(model, "config.json").write_text(json.dumps(config))
                sets = [f"engine.model={model}", "mode.grid=null", "engine.settings=matched", "engine.max_running=64"]
                sets += ["engine.prefill_chunk_tokens=8192", "engine.prefix_caching=true", "engine.weights_gib=15"]
                sets += ["engine.gpu_util=0.85", "engine.kv_cache_tokens=1638400"]
                (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), sets, env={})
                with mock.patch.object(runner.launcher, "accelerator", return_value=("H200", h200)):
                    if where:
                        runner.refuse_unfit_pool(cfg)
                    else:
                        with self.assertRaisesRegex(ConfigError, "kv_cache_tokens=1638400 needs 200.0 GiB"):
                            runner.refuse_unfit_pool(cfg)

    def test_an_auto_kv_pool_on_a_checkpoint_vllm_takes_no_kv_dtype_from_is_sized_at_the_models_dtype(self):
        # vLLM 0.34 takes a KV dtype only from a modelopt config (utils/torch_utils.py:463-536); a compressed-tensors
        # kv_cache_scheme under auto leaves the cache at the model's 2 bytes, as the grid sizes it (allocated_kv_dtype).
        shape = {"hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "num_hidden_layers": 32}
        scheme = {"type": "float", "num_bits": 8, "dynamic": False}
        quant = {"quant_method": "compressed-tensors", "kv_cache_scheme": scheme}
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text(json.dumps({**shape, "head_dim": 128, "quantization_config": quant}))
            sets = [f"engine.model={model}", "mode.grid=null", "engine.settings=matched", "engine.max_running=64"]
            sets += ["engine.prefill_chunk_tokens=8192", "engine.prefix_caching=true", "engine.weights_gib=15"]
            sets += ["engine.gpu_util=0.85", "engine.kv_cache_tokens=1638400"]
            (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), sets, env={})
            self.assertEqual(runner.serve.allocated_kv_dtype(cfg.engine), cfg.engine.dtype)
            with (
                mock.patch.object(runner.launcher, "accelerator", return_value=("H200", 143771 * 2**20)),
                self.assertRaisesRegex(ConfigError, "kv_cache_tokens=1638400 needs 200.0 GiB"),
            ):
                runner.refuse_unfit_pool(cfg)

    def test_the_pool_check_reads_the_pinned_revision_from_the_runs_own_hub_cache(self):
        # refs/main holds the 16-bit checkpoint and refs/fp8-kv one that names an FP8 KV, which vLLM's auto takes: the
        # pool of a run pinned to fp8-kv is left to the startup log, as for any checkpoint naming its KV dtype.
        shape = {"hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "num_hidden_layers": 32}
        fp8_kv = {"quant_method": "modelopt", "quantization": {"kv_cache_quant_algo": "FP8"}}
        h200 = 143771 * 2**20
        with tempfile.TemporaryDirectory() as hf_home:
            repo = Path(hf_home, "hub", "models--demo--tiny")
            for ref, config in (("main", shape), ("fp8-kv", {**shape, "quantization_config": fp8_kv})):
                commit = f"{ref.replace('-', '')}0000"
                Path(repo, "refs").mkdir(parents=True, exist_ok=True)
                Path(repo, "refs", ref).write_text(commit)
                Path(repo, "snapshots", commit).mkdir(parents=True)
                Path(repo, "snapshots", commit, "config.json").write_text(json.dumps({**config, "head_dim": 128}))

            def check(revision):
                sets = ["engine.model=demo/tiny", f"engine.revision={revision}", f"hardware.hf_home={hf_home}"]
                sets += ["mode.grid=null", "engine.settings=matched", "engine.max_running=64", "engine.weights_gib=15"]
                sets += ["engine.prefill_chunk_tokens=8192", "engine.prefix_caching=true", "engine.gpu_util=0.85"]
                (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), [*sets, "engine.kv_cache_tokens=1638400"], env={})
                with mock.patch.object(runner.launcher, "accelerator", return_value=("H200", h200)):
                    runner.refuse_unfit_pool(cfg)

            check("fp8-kv")
            with self.assertRaisesRegex(ConfigError, "kv_cache_tokens=1638400 needs 200.0 GiB"):
                check("main")

    def named(self, root, *sets):
        (cfg,) = loader.load(
            RUNS[0].with_name("llama.yaml"),
            ["engine.model=/w", "mode.grid=null", f"workload.trace_root={root}", *sets],
            env={},
        )
        return cfg

    def test_a_named_trace_is_held_to_its_pin_by_the_sha256_its_reader_took(self):
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache() as cache:
            sidecar = helpers.publish_trace(root, "t", [{"prompt_len": 8, "output_length": 4}], fmt="jsonl")
            cfg = self.named(root, "workload.trace=t", "workload.kind=live")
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
            with (
                mock.patch.object(runner.traces.TraceSource, "fetch", return_value=changed),
                self.assertRaisesRegex(ConfigError, f"is not {sidecar['sha256']}, the trace t pins"),
            ):
                runner.build_trace(cfg)

    def test_a_named_trace_that_cannot_be_fetched_stops_the_matrix_before_any_point(self):
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache():
            sidecar = helpers.publish_trace(root, "t", [{"prompt_len": 8, "output_length": 4}], fmt="jsonl")
            Path(root, "traces", sidecar["file"]).unlink()
            cfgs = loader.load(
                RUNS[0].with_name("llama.yaml"),
                [
                    "engine.model=/w",
                    "mode.grid=null",
                    "workload.kind=live",
                    "workload.trace=t",
                    f"workload.trace_root={root}",
                ],
                env={},
            )
            with (
                mock.patch.object(runner, "run_one") as run_one,
                self.assertRaisesRegex(ConfigError, "no such trace file"),
            ):
                runner.run_configs(cfgs, results_dir=Path(root, "results"))
        run_one.assert_not_called()

    def test_preflight_checks_each_declared_size_for_two_names_sharing_cached_bytes(self):
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache():
            rows = [{"prompt_len": 8, "output_length": 4}]
            helpers.publish_trace(root, "good", rows, fmt="jsonl")
            other = helpers.publish_trace(root, "other", rows, fmt="jsonl")
            side = Path(root, "traces", ".qbench", other["file"] + ".json")
            side.write_text(json.dumps({**other, "bytes": other["bytes"] + 1}))
            cfgs = [self.named(root, "workload.kind=live", f"workload.trace={name}") for name in ("good", "other")]
            with (
                mock.patch.object(runner, "run_one") as run_one,
                self.assertRaisesRegex(ConfigError, "sidecar declares"),
            ):
                runner.run_configs(cfgs, results_dir=Path(root, "results"))
            run_one.assert_not_called()

    def test_a_run_on_a_retired_trace_or_a_bare_file_is_marked_not_comparable(self):
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache():
            old = helpers.publish_trace(
                root, "t", [{"prompt_len": 8, "output_length": 4}], "jsonl", "retired/t.jsonl", "retired"
            )
            with self.assertRaisesRegex(ConfigError, "t has no live version, only retired ones: retired/t.jsonl"):
                self.named(root, "workload.trace=t", "workload.kind=live")
            pinned = runner.build_trace(self.named(root, f"workload.trace=t@{old['sha256'][:8]}", "workload.kind=live"))
            self.assertEqual(pinned.not_comparable, f"trace t@{old['sha256'][:12]} is retired: {old['retired_reason']}")
            bare = self.named(root, "workload.kind=live", f"workload.source={root}/traces/retired/t.jsonl")
            bare = runner.build_trace(bare)
            self.assertRegex(bare.not_comparable, "is a file, not a named trace")

    def test_a_named_trajectory_replays_the_session_window_its_run_sets_before_the_sample(self):
        def turn(output):
            return {"messages": [{"role": "user", "content": "x"}], "prompt_tokens": 10, "osl_tokens": output}

        # Sessions of 1, 3 and 5 recorded turns; the fourth turn of the five outputs 9 tokens.
        rows = [
            {"session_id": "one", "turns": [turn(4)]},
            {"session_id": "three", "turns": [turn(4)] * 3},
            {"session_id": "five", "turns": [turn(4)] * 3 + [turn(9), turn(4)]},
        ]
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache():
            helpers.publish_trace(root, "agents", rows)
            helpers.publish_trace(root, "t", [{"prompt_len": 8, "output_length": 4}], fmt="jsonl")
            agents = ["workload.trace=agents", "workload.kind=sessions", "mode.concurrency=1"]

            def lengths(*window):
                with contextlib.redirect_stdout(io.StringIO()):
                    trace = runner.build_trace(self.named(root, *agents, *window))
                return sorted(len(s) for s in trace.sessions())

            self.assertEqual(lengths(), [1, 3, 5])
            # Two sessions reach 2 turns once the five is cut before its 9-token output, so a sample of two fits.
            window = [
                "workload.min_turns=2",
                "workload.max_turns=4",
                "workload.stratified=true",
                "workload.num_sessions=2",
            ]
            self.assertEqual(lengths(*window, "workload.osl_tokens=8"), [3, 3])
            # 4 output tokens, 10 prompt tokens and the 256-token margin fit a 270-token context; 9 do not.
            self.assertEqual(lengths(*window, "workload.isl_tokens=270"), [3, 3])
            self.assertEqual(lengths("workload.min_turns=3", "workload.max_turns=3"), [3, 3])
            with self.assertRaisesRegex(
                ConfigError, "workload.min_turns choose the sessions of a named trajectory trace"
            ):
                self.named(root, "workload.trace=t", "workload.kind=live", "workload.min_turns=2")
            with self.assertRaisesRegex(ConfigError, "workload.max_turns=2 is below workload.min_turns=3"):
                self.named(root, *agents, "workload.min_turns=3", "workload.max_turns=2")

    def test_a_run_that_fails_before_its_server_binds_still_records_its_gpu(self):
        (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), ["engine.model=/w", "mode.grid=null"], env={})
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(runner.launcher, "accelerator", return_value=("NVIDIA H200", 143771 * 2**20)),
            mock.patch.object(runner, "serve_one", side_effect=RuntimeError("launch failed before bind")),
        ):
            with self.assertRaises(RuntimeError):
                runner.run_one(cfg, Path(td) / "r")
            doc = json.loads(Path(td, "r", "run.json").read_text())
        self.assertEqual((doc["provenance"]["gpu"], doc["run_status"]["status"]), ("NVIDIA H200", "failed"))

    def test_the_xval_yaml_replays_the_window_of_its_27_nov_run(self):
        # Sessions of 20 steps or more, each to its 39th, under the old profile's caps: on the archived 74-session
        # bytes that is 34 sessions, 980 turns and 2,373,453 output tokens, where the whole trace is 74, 1,563 and
        # 4,146,255.
        with tempfile.TemporaryDirectory() as root:
            helpers.publish_trace(root, "terminalbench89", helpers.agent_sessions())
            (cfg,) = loader.load(
                RUNS[0].with_name("xval-llama-terminalbench.yaml"), [], env={"QBENCH_TRACE_ROOT": root}
            )
        window = tuple(getattr(cfg.workload, k) for k in ("min_turns", "max_turns", "isl_tokens", "osl_tokens"))
        self.assertEqual(window, (20, 39, 131072, 49152))

    def test_a_session_run_needs_a_timeout_that_covers_its_longest_recorded_turn(self):
        # The longest turn records 8192 output tokens: 1638.4 s at 200 ms a token.
        turns = [
            {"messages": [{"role": "user", "content": "x"}], "prompt_tokens": 10, "osl_tokens": n} for n in (4, 8192)
        ]
        with tempfile.TemporaryDirectory() as root, helpers.trace_cache():
            helpers.publish_trace(root, "agent", [{"session_id": "s", "turns": turns}])
            helpers.publish_trace(root, "long", [{"prompt_len": 8, "output_length": 8192}], fmt="jsonl")
            agent = ["workload.trace=agent", "workload.kind=sessions", "mode.concurrency=1"]
            with self.assertRaisesRegex(
                ConfigError,
                r"mode.timeout=1638 s cannot cover the trace's longest turn, 8192 output tokens .*\(1638 s\)",
            ):
                runner.build_trace(self.named(root, *agent, "mode.timeout=1638"))
            self.assertEqual(len(runner.build_trace(self.named(root, *agent, "mode.timeout=1639")).requests()), 2)
            # A single request that times out fails alone; no session ends with it, so the default timeout stands.
            single = self.named(root, "workload.trace=long", "workload.kind=live")
            self.assertEqual(len(runner.build_trace(single).requests()), 1)

    def test_a_request_longer_than_max_model_len_is_refused(self):
        rows = ({"prompt_len": 8000, "output_length": 200}, {"prompt_len": 100, "output_length": 10})
        self.assertEqual(len(self.build(rows, "engine.max_model_len=8200").requests()), 2)
        with self.assertRaisesRegex(
            ConfigError, "max_model_len=8192 cannot hold .* 8000 prompt tokens as recorded and 200 output tokens"
        ):
            self.build(rows, "engine.max_model_len=8192")

    def test_a_trajectory_turn_is_measured_by_its_recorded_prompt_count(self):
        with tempfile.TemporaryDirectory() as td:
            trace = session_trace(td)
        for limit in (11, 10):  # the last turn: 8 recorded prompt and 3 output tokens
            sets = ["engine.model=/w", f"engine.max_model_len={limit}"]
            (cfg,) = loader.load(RUNS[0].with_name("llama.yaml"), sets, env={})
            if limit == 11:
                runner.check_requests(cfg, trace)
            else:
                with self.assertRaisesRegex(
                    ConfigError, "longest request, 8 prompt tokens as recorded and 3 output tokens"
                ):
                    runner.check_requests(cfg, trace)

    def test_a_recycled_replay_of_a_trace_that_fills_replies_live_is_refused_before_launch(self):
        run = {
            "model": "llama31_8b",
            "workload": {"kind": "sessions", "source": "chat-multiturn-short", "salt_run": "x"},
            "mode": {"duration_s": 60, "concurrency": 2, "reset_prefix_cache": True, "timeout": 10000},
        }
        live = mock.Mock(live_replies=True, **{"sessions.return_value": [1, 2, 3]})
        with (
            scratch_configs("rec", run) as (path, _),
            mock.patch.object(runner, "session_trace", return_value=live),
        ):
            (cfg,) = loader.load(path, ["engine.model=/w", "allow_unverified=true"], env={})
            with self.assertRaisesRegex(ConfigError, "fills its replies from the engine"):
                runner.profile_trace(cfg, runner.get_profile(cfg.workload.source))
            live.live_replies = False
            self.assertIs(runner.profile_trace(cfg, runner.get_profile(cfg.workload.source)), live)


class ServerChecks(unittest.TestCase):
    """What a launched server shows before and after the measured pass: a failure line in its log stops the run
    before it measures, one written during the pass fails the finished run, and an nsys server that keeps its GPUs
    after stop fails the point; run.json says failed each time, so no rerun keeps it."""

    LINE = "(EngineCore_DP0 pid=7) ERROR 11-29 10:00:00 [multiproc_executor.py:1223] WorkerProc hit an exception."

    def serve(self, startup="", during="", held=(), sets=(), observed=None):
        """Run llama on a never-contacted server whose log holds startup before the measured pass and gains during
        in it, whose observed settings are observed, and whose stop() finds the GPUs held still in use. Returns
        (exception, run_status, measured, stops)."""
        (cfg,) = loader.load(
            RUNS[0].with_name("llama.yaml"),
            ["engine.model=/w", "hardware.visible_devices=0", "hardware.backend=cpu", "mode.grid=null", *sets],
            env={},
        )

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
            run_json = Path(td, "run", "run.json")
            status = json.loads(run_json.read_text())["run_status"] if run_json.exists() else None
        return raised, status, measured_pass.called, stopped.call_count

    def test_a_failure_line_in_the_server_log_stops_the_run_before_it_measures(self):
        raised, status, ran, stops = self.serve(startup=self.LINE + "\n")
        self.assertIsInstance(raised, RunStopped)
        self.assertEqual(status, {"status": "failed", "reason": f"ABORT: the server log shows a failure: {self.LINE}"})
        self.assertEqual((ran, stops), (False, 1))
        self.assertEqual(self.serve(startup="INFO ready\n")[:3], (None, {"status": "ok", "reason": None}, True))

    def test_a_failure_line_written_during_the_measured_pass_fails_the_finished_run(self):
        raised, status, ran, stops = self.serve(startup="INFO ready\n", during=self.LINE + "\n")
        why = f"ABORT: the server log shows a failure after start-up: {self.LINE}"
        self.assertIsInstance(raised, RunStopped)
        self.assertEqual(status, {"status": "failed", "reason": why})
        self.assertEqual((ran, stops), (True, 1))

    def test_a_matched_run_whose_server_reports_other_settings_stops_before_it_measures(self):
        matched = [
            "engine.settings=matched",
            "engine.kv_cache_tokens=819200",
            "engine.max_running=64",
            "engine.prefill_chunk_tokens=8192",
            "engine.prefix_caching=true",
        ]
        log = {
            "kv_cache_tokens": [819200],
            "max_concurrency": [{"tokens_per_request": 9216, "x": 88.89}],
            "max_running": 48,
            "prefill_chunk_tokens": 8192,
            "prefix_caching": True,
        }
        raised, status, ran, stops = self.serve(sets=matched, observed={"log": log})
        why = "ABORT: the server did not take the matched settings: max_running 64 asked, the startup log reports 48"
        self.assertIsInstance(raised, RunStopped)
        self.assertEqual(status, {"status": "failed", "reason": why})
        self.assertEqual((ran, stops), (False, 1))
        ok = (None, {"status": "ok", "reason": None}, True)
        took = {"log": {**log, "max_running": 64}}
        self.assertEqual(self.serve(sets=matched, observed=took)[:3], ok)
        # Without engine.max_model_len the pool is read in the length the log states.
        self.assertEqual(self.serve(sets=[*matched, "engine.max_model_len=null"], observed=took)[:3], ok)
        # vLLM reads the pool back in whole requests of that length: 12,800 blocks at 10,000 tokens are 815,286.
        short = [*matched, "engine.max_model_len=10000"]
        at_10k = {"log": {**took["log"], "max_concurrency": [{"tokens_per_request": 10000, "x": 81.53}]}}
        self.assertEqual(self.serve(sets=short, observed=at_10k)[1]["status"], "failed")
        held = {"log": {**at_10k["log"], "kv_cache_tokens": [815286]}}
        self.assertEqual(self.serve(sets=short, observed=held)[:3], ok)

    def test_each_look_at_a_shared_servers_log_reads_only_what_it_gained(self):
        # A point on a shared server answers for the lines written in its own pass, not an earlier point's.
        with tempfile.TemporaryDirectory() as td:
            handle = handle_at(None, td)
            log = Path(td, "server.log")
            log.write_text(self.LINE + "\nINFO first point done\n")
            first = runner.new_log_failures(handle)
            second = runner.new_log_failures(handle)
            with log.open("a") as f:
                f.write("INFO second point\n" + self.LINE.replace("pid=7", "pid=8") + "\nERROR half a li")
            third = runner.new_log_failures(handle)
        self.assertEqual((first, second), ([self.LINE], []))
        self.assertEqual(third, [self.LINE.replace("pid=7", "pid=8")])

    def test_an_nsys_server_that_keeps_its_gpus_fails_the_point_in_its_run_json(self):
        raised, status, ran, stops = self.serve(held=["0 (40000 MiB used)"])
        why = "GPU 0 (40000 MiB used) not free after its nsys server stopped; stop what holds it"
        self.assertTrue(ran)
        self.assertIsInstance(raised, RunStopped)
        self.assertEqual(status, {"status": "failed", "reason": why})
        self.assertEqual(stops, 1)

    def test_a_point_on_a_shared_server_takes_that_servers_gpus(self):
        # A pick would see them held by the shared server itself and refuse them, or record others.
        for pinned in ("", "3"):
            (cfg,) = loader.load(
                RUNS[0].with_name("llama.yaml"),
                ["engine.model=/w", f"hardware.visible_devices={pinned or 'null'}", "hardware.backend=cuda"]
                + ["mode.grid=null"],
                env={},
            )
            writer = mock.Mock(provenance={})
            with (
                self.subTest(pinned=pinned),
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(runner.launcher, "idle_gpus") as pick,
                mock.patch.object(runner.observe, "observe_server", return_value={"log_failures": None}),
                mock.patch.object(runner, "build_trace"),
                mock.patch.object(runner.serve, "run"),
            ):
                shared = handle_at(None, td)
                shared.devices = "3"
                runner.serve_one(cfg, Path(td, "run"), set(), writer, server=shared)
            pick.assert_not_called()
            self.assertEqual(writer.provenance["launch_env"]["CUDA_VISIBLE_DEVICES"], "3")


class SignalUnwind(unittest.TestCase):
    """A kill or a dropped ssh runs the cleanup Ctrl-C runs, which is what stops the server."""

    def test_python_m_xval_unwinds_as_qbench_does(self):
        child = (
            "import runpy, signal, sys\n"
            "sys.argv = ['xval', '--help']\n"
            "try:\n"
            "    runpy.run_module('quettabench.xval', run_name='__main__')\n"
            "except SystemExit:\n"
            "    pass\n"
            "print(*(signal.getsignal(s).__qualname__ for s in (signal.SIGTERM, signal.SIGHUP)))\n"
        )
        done = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, cwd=REPO)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split()[-2:], ["unwind_on_signals.<locals>.exit_with"] * 2)

    CHILD = (
        "import subprocess, sys, time\n"
        "from quettabench import cli\n"
        "cli.unwind_on_signals()\n"
        "server = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "try:\n"
        # Ready only inside the try, so a signal sent once the parent reads the pid always reaches the cleanup.
        "    print(server.pid, flush=True)\n"
        "    time.sleep(60)\n"
        "except BaseException:\n"
        "    server.kill()\n"
        "    server.wait()\n"
        "    raise\n"
    )

    def test_term_and_hup_stop_the_child(self):
        for sig in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(sig=sig):
                proc = subprocess.Popen([sys.executable, "-c", self.CHILD], stdout=subprocess.PIPE, text=True, cwd=REPO)
                server = int(proc.stdout.readline())
                proc.send_signal(sig)
                self.assertEqual(proc.wait(timeout=10), 128 + sig)
                proc.stdout.close()
                with self.assertRaises(ProcessLookupError):
                    os.kill(server, 0)


if __name__ == "__main__":
    unittest.main()
