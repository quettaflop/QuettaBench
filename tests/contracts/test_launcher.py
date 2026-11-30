"""start/health/engine.json/stop on a fake server; no child survives stop."""

import contextlib
import dataclasses
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import pytest

from quettabench import compare, provision, runner
from quettabench.config import loader
from quettabench.config.schema import ConfigError, EngineCfg
from quettabench.engines import base, drivers, launcher, observe, vllm
from quettabench.engines.base import LaunchSpec
from quettabench.profiling import engine_side
from tests.contracts import helpers

FAKE = Path(__file__).with_name("fake_server.py")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A reparented zombie no longer runs; count it dead.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return not stat.split(") ")[1].startswith("Z")


class LocalLauncher(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.state = self.dir / "state.json"
        self.port = free_port()

    def start(self, **kw):
        """A port taken before the bind (exit 98) is retried on a fresh one."""
        for _ in range(5):
            try:
                handle = launcher.start(self.spec(**kw), self.dir / "run", timeout_s=30, poll_s=0.1)
            except RuntimeError as e:
                if "exited with 98" not in str(e):
                    raise
                self.port = free_port()
                continue
            self.assertEqual(json.loads(self.state.read_text())["port"], self.port)
            return handle
        self.fail("no free port in 5 tries")

    def spec(self, **kw):
        return LaunchSpec(
            adapter="fake",
            port=self.port,
            health_path="/health",
            server_argv=(sys.executable, str(FAKE), str(self.port), str(self.state)),
            env={"FAKE_MARK": "from-spec", "HF_TOKEN": "secret", "DB_SECRET": "secret"},
            **kw,
        )

    def test_only_an_nsys_armed_launch_waits_for_its_report(self):
        for instrumentation, report in (("nsys", str((self.dir / "run").resolve() / "nsys")), ("none", "")):
            with self.subTest(instrumentation):
                handle = self.start(instrumentation=instrumentation)
                handle.stop()
                self.assertEqual(handle.nsys_report, report)

    def test_engine_json_holds_no_engine_kwarg_or_argv_secret(self):
        handle = self.start(engine_kwargs={"api_key": "sk-live"})
        handle.stop(grace_s=5)
        record = json.loads((self.dir / "run" / "engine.json").read_text())
        self.assertEqual(record["launch_spec"]["engine_kwargs"], {"api_key": "REDACTED"})
        self.assertNotIn("sk-live", json.dumps(record))

    def test_start_health_engine_json_stop(self):
        handle = self.start()
        state = json.loads(self.state.read_text())
        self.assertEqual(state["mark"], "from-spec")
        record = json.loads((self.dir / "run" / "engine.json").read_text())
        self.assertEqual(record["adapter"], "fake")
        self.assertEqual(record["endpoint"], f"http://127.0.0.1:{self.port}")
        self.assertEqual(record["pid"], handle.pid)
        self.assertEqual(record["instrumentation"], "none")
        self.assertEqual(
            record["launch_spec"]["env"], {"FAKE_MARK": "from-spec", "HF_TOKEN": "REDACTED", "DB_SECRET": "REDACTED"}
        )
        self.assertNotIn("secret", (self.dir / "run" / "engine.json").read_text())
        self.assertTrue(alive(state["child_pid"]))
        handle.stop(grace_s=5)
        self.assertFalse(alive(handle.pid))
        self.assertFalse(alive(state["child_pid"]))

    def test_server_that_dies_fails_fast(self):
        spec = LaunchSpec(adapter="fake", port=self.port, server_argv=(sys.executable, "-c", "raise SystemExit(4)"))
        with self.assertRaisesRegex(RuntimeError, "exited with 4"):
            launcher.start(spec, self.dir / "dead", timeout_s=30, poll_s=0.1)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "no server"):
            launcher.start(LaunchSpec(adapter="quettaserve"), self.dir)

    def foreign_server(self):
        helpers.stub_server(self, self.port, **helpers.FOREIGN)

    def test_a_server_already_on_the_port_is_refused_before_launch(self):
        self.foreign_server()
        with mock.patch.object(launcher.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, f"port {self.port} already answers"):
                launcher.start(self.spec(served_name="m"), self.dir / "run", timeout_s=30, poll_s=0.1)
        popen.assert_not_called()

    def test_a_foreign_server_that_binds_while_ours_loads_is_refused_and_ours_stopped(self):
        pidfile = self.dir / "pid"
        sleeper = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        spec = LaunchSpec(adapter="fake", port=self.port, served_name="m", server_argv=(sys.executable, "-c", sleeper))
        self.foreign_server()
        with (
            mock.patch.object(launcher, "port_taken", return_value=False),
            mock.patch.object(launcher, "FOREIGN_GRACE_S", 0.3),
            self.assertRaisesRegex(RuntimeError, "another server answers on .*still starting"),
        ):
            launcher.start(spec, self.dir / "run", timeout_s=30, poll_s=0.1)
        self.assertFalse(alive(int(pidfile.read_text())))

    def test_our_server_passes_once_it_lists_the_token(self):
        handle = self.start(served_name="llama")
        argv = json.loads((self.dir / "run" / "engine.json").read_text())["launch_spec"]["server_argv"]
        self.assertEqual(argv[-3], "--served-model-name")
        self.assertEqual(argv[-2], "llama")
        self.assertRegex(argv[-1], "^qbench-[0-9a-f]{16}$")
        handle.stop(grace_s=5)

    def test_the_token_follows_a_served_name_the_argv_already_sets(self):
        spec = LaunchSpec(
            adapter="vllm",
            served_name="llama",
            server_argv=("vllm", "serve", "--served-model-name", "llama", "--port", "1"),
        )
        self.assertEqual(
            launcher.tagged(spec, "tok").server_argv,
            ("vllm", "serve", "--served-model-name", "llama", "tok", "--port", "1"),
        )

    def test_a_server_with_one_served_name_answers_to_the_token_alone(self):
        spec = LaunchSpec(adapter="sglang", served_name="llama", single_served_name=True, server_argv=("python3",))
        self.assertEqual(launcher.tagged(spec, "tok").server_argv, ("python3", "--served-model-name", "tok"))
        named = dataclasses.replace(spec, server_argv=("python3", "--served-model-name", "llama", "--port", "1"))
        self.assertEqual(
            launcher.tagged(named, "tok").server_argv, ("python3", "--served-model-name", "tok", "--port", "1")
        )


DOCKER_YAML = launcher.REPO / "configs" / "runs" / "llama-tp1-docker.yaml"


def docker_spec(*sets):
    (cfg,) = loader.load(
        DOCKER_YAML,
        ["engine.model=/hf/llama", "hardware.backend=cuda", "hardware.link_profile=nvlink", *sets],
        env={"HF_HOME": "/hf"},
    )
    return cfg, vllm.ADAPTER.translate(cfg)


def keyed_docker_spec(key):
    cfg, _ = docker_spec()
    extra = {**cfg.engine.extra, "vllm": {**cfg.engine.extra.get("vllm", {}), "api_key": key}}
    cfg = dataclasses.replace(cfg, engine=dataclasses.replace(cfg.engine, extra=extra))
    return cfg, vllm.ADAPTER.translate(cfg)


NAME = "qbench-llama-tp1-docker-77-abcdef"


def fixed_name(case):
    for name, value in (("getpid", 77), ("urandom", b"\xab\xcd\xef")):
        patch = mock.patch.object(launcher.os, name, return_value=value)
        patch.start()
        case.addCleanup(patch.stop)


class NsysReport(unittest.TestCase):
    def test_stop_waits_until_nothing_writes_the_report(self):
        calls = iter([[7], [7], []])
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text("")
            launcher.wait_for_report("/r/nsys", log, poll_s=0.0, writers=lambda report: next(calls))
            self.assertEqual(next(calls, "done"), "done")
            self.assertEqual(log.read_text(), "")

    def test_a_writer_past_the_deadline_is_logged_not_waited_on_forever(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            launcher.wait_for_report("/r/nsys", log, timeout_s=0.0, poll_s=0.0, writers=lambda report: [7])
            self.assertIn("nsys still writing /r/nsys after 0.0 s", log.read_text())

    def test_the_writers_are_the_processes_naming_the_report(self):
        with tempfile.TemporaryDirectory() as td:
            report = str(Path(td) / "nsys")
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", report])
            try:
                self.assertEqual(launcher.report_writers(report), [child.pid])
            finally:
                child.kill()
                child.wait()
            self.assertEqual(launcher.report_writers(report), [])

    def test_a_launch_armed_with_nsys_stops_through_the_report_wait(self):
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
            handle = launcher.Handle("vllm", "http://x", proc.pid, Path(td), proc, nsys_report=f"{td}/nsys")
            with mock.patch.object(launcher, "wait_for_report") as wait:
                handle.stop(grace_s=1)
            wait.assert_called_once_with(f"{td}/nsys", Path(td) / "server.log")


class Timers:
    """threading.Timer stand-in: fire() runs what a delay would have, cancelled ones never run."""

    def __init__(self):
        self.made = []

    def __call__(self, delay, fn):
        timer = mock.Mock(delay=delay, fn=fn, cancelled=False)
        timer.cancel.side_effect = lambda: setattr(timer, "cancelled", True)
        self.made.append(timer)
        return timer

    def fire(self, i):
        if not self.made[i].cancelled:
            self.made[i].fn()


class NsysWindowTimer(unittest.TestCase):
    def window(self, td, writes_report=True, start_rc=0):
        calls = []

        def run(argv, **kwargs):
            calls.append(argv[1:])
            if argv[1] == "stop" and writes_report:
                Path(td, "nsys.nsys-rep").write_bytes(b"rep")
            return mock.Mock(returncode=start_rc if argv[1] == "start" else 0)

        timers = Timers()
        w = launcher.NsysWindow("qbench-s", f"{td}/nsys", 1800, 60, Path(td, "nsys-window.log"), run=run, timer=timers)
        return w, timers, calls

    def test_the_window_starts_and_stops_the_session_at_its_seconds(self):
        with tempfile.TemporaryDirectory() as td:
            w, timers, calls = self.window(td)
            w.begin()
            self.assertEqual([t.delay for t in timers.made], [1800])
            timers.fire(0)
            self.assertEqual([t.delay for t in timers.made], [1800, 60])
            timers.fire(1)
            record = w.end()
        self.assertEqual(
            calls,
            [
                ["start", "--session=qbench-s", "-o", f"{td}/nsys", "--force-overwrite=true"],
                ["stop", "--session=qbench-s"],
            ],
        )
        self.assertTrue(record["captured"])
        self.assertNotIn("error", record)

    def test_a_run_that_ends_before_the_window_captures_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            w, timers, calls = self.window(td)
            w.begin()
            record = w.end()
            timers.fire(0)
        self.assertEqual(calls, [])
        self.assertFalse(record["captured"])
        self.assertNotIn("started_s", record)

    def test_a_run_that_ends_inside_the_window_stops_the_capture_once(self):
        with tempfile.TemporaryDirectory() as td:
            w, timers, calls = self.window(td)
            w.begin()
            timers.fire(0)
            record = w.end()
            timers.fire(1)
        self.assertTrue(timers.made[1].cancelled)
        self.assertEqual([c[0] for c in calls], ["start", "stop"])
        self.assertTrue(record["captured"])

    def test_a_failed_start_is_recorded_and_never_stopped(self):
        with tempfile.TemporaryDirectory() as td:
            w, timers, calls = self.window(td, start_rc=1)
            w.begin()
            timers.fire(0)
            record = w.end()
        self.assertEqual(len(timers.made), 1)
        self.assertEqual([c[0] for c in calls], ["start"])
        self.assertEqual(record["error"], "nsys start failed; see nsys-window.log")

    def test_a_stop_that_leaves_no_report_is_not_a_capture(self):
        with tempfile.TemporaryDirectory() as td:
            w, timers, calls = self.window(td, writes_report=False)
            w.begin()
            timers.fire(0)
            record = w.end()
        self.assertFalse(record["captured"])
        self.assertIn("wrote no report", record["error"])


class Attach(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.port = free_port()

    def spec(self, served_name="other"):
        return LaunchSpec(
            adapter="fake", port=self.port, health_path="/health", served_name=served_name, env={"HF_TOKEN": "secret"}
        )

    def serve(self):
        helpers.stub_server(self, self.port, **helpers.FOREIGN)

    def test_attach_measures_the_running_server_and_leaves_it_running(self):
        self.serve()
        handle = launcher.attach(self.spec(), self.dir / "run", timeout_s=5, poll_s=0.1)
        self.assertEqual(handle.endpoint, f"http://127.0.0.1:{self.port}")
        handle.stop()
        self.assertTrue(launcher.port_taken(self.port))
        record = json.loads((self.dir / "run" / "engine.json").read_text())
        self.assertTrue(record["attached"])
        self.assertEqual(record["served_models"], ["other"])
        self.assertEqual((handle.served_models, handle.server_version), (["other"], record["server_version"]))
        self.assertEqual(record["expected_launch_spec"]["env"], {"HF_TOKEN": "REDACTED"})

    def test_attach_refuses_a_server_that_does_not_serve_the_model(self):
        self.serve()
        with self.assertRaisesRegex(RuntimeError, r"serves \['other'\], not mine"):
            launcher.attach(self.spec("mine"), self.dir / "run", timeout_s=5, poll_s=0.1)

    def test_attach_refuses_an_empty_port(self):
        with self.assertRaisesRegex(RuntimeError, "nothing healthy on"):
            launcher.attach(self.spec(), self.dir / "run", timeout_s=0.3, poll_s=0.1)

    def test_attach_sends_the_servers_key_on_discovery(self):
        # A server started with --api-key answers /health to anyone and /v1/models only with the key: discovery
        # must carry the key the yaml configured, or a healthy keyed server reads as serving nothing.
        helpers.stub_server(self, self.port, key="k", **helpers.FOREIGN)
        keyed = LaunchSpec(
            adapter="fake", port=self.port, served_name="other", env={"VLLM_API_KEY": "k"}, api_key_env="VLLM_API_KEY"
        )
        handle = launcher.attach(keyed, self.dir / "run", timeout_s=5, poll_s=0.1)
        self.assertEqual(handle.served_models, ["other"])
        self.assertEqual(
            json.loads((self.dir / "run" / "engine.json").read_text())["expected_launch_spec"]["env"],
            {"VLLM_API_KEY": "REDACTED"},
        )
        with self.assertRaisesRegex(RuntimeError, r"serves \[\], not other"):
            launcher.attach(self.spec(), self.dir / "run2", timeout_s=5, poll_s=0.1)


class DockerArgv(unittest.TestCase):
    def setUp(self):
        fixed_name(self)

    def test_a_containers_env_is_its_e_set_and_run_json_records_that(self):
        cfg, spec = keyed_docker_spec("sk-1")
        argv = launcher.docker_argv(spec, cfg, "2", "/r/run")
        given = {argv[i + 1].split("=", 1)[0] for i, a in enumerate(argv) if a == "-e"}
        self.assertEqual(given, set(launcher.docker_env(spec, cfg)))
        self.assertEqual(
            runner.server_env_record(cfg, spec, "docker"),
            {
                "server_env": "docker -e",
                "launch_env": runner.redact(launcher.docker_env(spec, cfg)),
                "inherited_env": None,
            },
        )
        self.assertEqual(runner.server_env_record(cfg, spec, "docker")["launch_env"]["VLLM_API_KEY"], "REDACTED")

    def test_example_yaml_argv(self):
        cfg, spec = docker_spec()
        repo = str(launcher.REPO)
        self.assertEqual(
            launcher.docker_argv(spec, cfg, "2", "/r/run"),
            [
                "docker",
                "run",
                "-d",
                "--pull=never",
                "--init",
                "--name",
                NAME,
                "--gpus",
                '"device=2"',
                "--ipc=host",
                "--shm-size=16g",
                "-p",
                "8000:8000",
                "-v",
                "/hf:/hf:ro",
                "-v",
                f"{repo}:{repo}:ro",
                "-v",
                "/r/run:/r/run",
                "-e",
                "VLLM_SERVER_DEV_MODE=1",
                "-e",
                "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1",
                "-e",
                "NCCL_IB_DISABLE=1",
                "-e",
                "HF_HOME=/hf",
                "--entrypoint",
                "vllm",
                "vllm/vllm-openai:v0.26.0",
                "serve",
                "/hf/llama",
                "--port",
                "8000",
                "--tensor-parallel-size",
                "1",
                "--dtype",
                "float16",
                "--max-model-len",
                "9216",
                "--gpu-memory-utilization",
                "0.9",
                "--no-enable-prefix-caching",
                "--enable-chunked-prefill",
                "--trust-remote-code",
                "--enable-prompt-tokens-details",
            ],
        )

    def test_shm_size_and_collective_pins_come_from_hardware(self):
        cfg, spec = docker_spec("hardware.shm_size=64g", "hardware.link_profile=pcie")
        argv = launcher.docker_argv(spec, cfg, "0,1", "/r/run")
        self.assertIn("--shm-size=64g", argv)
        self.assertIn('"device=0,1"', argv)
        self.assertIn("NCCL_PROTO=Simple", argv)

    def test_provisioned_model_dir_is_mounted(self):
        cfg, spec = docker_spec("engine.model=/cache/models/llama")
        argv = launcher.docker_argv(spec, cfg, "0", "/r/run")
        self.assertIn(
            "/cache/models/llama:/cache/models/llama:ro", [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
        )
        cfg, spec = docker_spec("engine.model=meta-llama/Llama-3.1-8B")
        self.assertNotIn(
            "meta-llama/Llama-3.1-8B:meta-llama/Llama-3.1-8B:ro", launcher.docker_argv(spec, cfg, "0", "/r/run")
        )

    def test_a_secret_env_goes_by_name_only(self):
        """docker run -e NAME takes NAME from the client's env: the key is never in argv."""
        cfg, spec = keyed_docker_spec("sk-live")
        argv = launcher.docker_argv(spec, cfg, "0", "/r/run")
        self.assertEqual(argv[argv.index("VLLM_API_KEY") - 1], "-e")
        self.assertNotIn("sk-live", " ".join(argv))
        self.assertEqual(launcher.docker_secrets(spec), {"VLLM_API_KEY": "sk-live"})

    def test_missing_image_is_a_config_error(self):
        cfg, spec = docker_spec("engine.image=null")
        with self.assertRaisesRegex(ConfigError, "needs engine.image"):
            launcher.docker_argv(spec, cfg, "0", "/r/run")


class DockerStart(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        fixed_name(self)
        patch = mock.patch.object(launcher, "port_taken", return_value=False)
        patch.start()
        self.addCleanup(patch.stop)

    def run_mock(self, docker_rc=0, created="c0ffee\n"):
        def run(argv, **kw):
            if argv[:2] == ["docker", "run"]:
                return mock.Mock(returncode=docker_rc, stdout=created, stderr="no such image")
            return mock.Mock(returncode=0, stdout="", stderr="")

        return mock.patch.object(launcher.subprocess, "run", side_effect=run)

    @staticmethod
    def docker_calls(run):
        return [c.args[0] for c in run.call_args_list if c.args[0][0] == "docker"][1:]

    def start(self, cfg, spec):
        return launcher.start(spec, self.dir / "run", backend="docker", cfg=cfg, gpus="0")

    def test_start_logs_engine_json_and_stop(self):
        cfg, spec = docker_spec()
        proc = mock.Mock(pid=4242, **{"poll.return_value": None})
        with (
            self.run_mock() as run,
            mock.patch.object(launcher.subprocess, "Popen", return_value=proc) as popen,
            mock.patch.object(launcher, "wait_healthy") as healthy,
        ):
            handle = self.start(cfg, spec)
            ours = launcher.tagged(spec, "qbench-abcdef")
            self.assertEqual(run.call_args_list[0].args[0], launcher.docker_argv(ours, cfg, "0", self.dir / "run"))
            self.assertEqual(popen.call_args.args[0], ["docker", "logs", "-f", NAME])
            self.assertEqual(popen.call_args.kwargs["stdout"].name, str(self.dir / "run" / "server.log"))
            healthy.assert_called_once()
            self.assertEqual(healthy.call_args.args[:4], (proc, "http://127.0.0.1:8000/health", 1800, 1.0))
            record = json.loads((self.dir / "run" / "engine.json").read_text())
            self.assertEqual(
                (record["pid"], record["container"], record["container_id"], record["image"]),
                (proc.pid, NAME, "c0ffee", "vllm/vllm-openai:v0.26.0"),
            )
            self.assertEqual((handle.pid, handle.container_id), (proc.pid, "c0ffee"))
            handle.stop(grace_s=5)
            self.assertEqual(
                self.docker_calls(run), [["docker", "stop", "-t", "5", NAME], ["docker", "rm", "-f", NAME]]
            )
            proc.wait.assert_called_once_with(timeout=15)

    def test_docker_run_gets_the_secret_in_its_env(self):
        cfg, spec = keyed_docker_spec("sk-live")
        proc = mock.Mock(pid=4242, **{"poll.return_value": None})
        with (
            self.run_mock() as run,
            mock.patch.object(launcher.subprocess, "Popen", return_value=proc),
            mock.patch.object(launcher, "wait_healthy"),
        ):
            self.start(cfg, spec)
        docker_run = run.call_args_list[0]
        self.assertEqual(docker_run.kwargs["env"]["VLLM_API_KEY"], "sk-live")
        self.assertNotIn("sk-live", " ".join(docker_run.args[0]))
        self.assertNotIn("sk-live", (self.dir / "run" / "engine.json").read_text())

    def test_stop_kills_a_log_stream_that_does_not_end(self):
        cfg, spec = docker_spec()
        proc = mock.Mock(pid=4242, **{"wait.side_effect": [launcher.subprocess.TimeoutExpired("logs", 15), 0]})
        with (
            self.run_mock() as run,
            mock.patch.object(launcher.subprocess, "Popen", return_value=proc),
            mock.patch.object(launcher, "wait_healthy"),
        ):
            self.start(cfg, spec).stop(grace_s=5)
        proc.kill.assert_called_once_with()
        self.assertEqual(run.call_args.args[0], ["docker", "rm", "-f", NAME])

    def test_container_name_is_made_docker_safe_and_unique(self):
        self.assertEqual(launcher.container_name("a/b c:d_e.f-g"), "qbench-a-b-c-d_e.f-g-77-abcdef")
        mock.patch.stopall()
        self.assertNotEqual(launcher.container_name("r"), launcher.container_name("r"))

    def test_unhealthy_container_is_stopped(self):
        cfg, spec = docker_spec()
        with (
            self.run_mock() as run,
            mock.patch.object(launcher.subprocess, "Popen"),
            mock.patch.object(launcher, "wait_healthy", side_effect=TimeoutError("late")),
        ):
            with self.assertRaises(TimeoutError):
                self.start(cfg, spec)
        self.assertEqual([argv[:2] for argv in self.docker_calls(run)], [["docker", "stop"], ["docker", "rm"]])

    def test_failed_docker_run_and_missing_image(self):
        cfg, spec = docker_spec()
        with self.run_mock(docker_rc=125) as run, mock.patch.object(launcher.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "docker run exited with 125: no such image"):
                self.start(cfg, spec)
        popen.assert_not_called()
        self.assertEqual(self.docker_calls(run), [["docker", "logs", NAME], ["docker", "rm", "-f", NAME]])
        self.assertEqual(run.call_args_list[1].kwargs["stdout"].name, str(self.dir / "run" / "server.log"))
        self.assertEqual((self.dir / "run" / "server.log").read_text(), "no such image")

    def test_a_docker_run_that_printed_no_id_is_still_cleaned_by_name(self):
        cfg, spec = docker_spec()
        with (
            self.run_mock(docker_rc=125, created="") as run,
            self.assertRaisesRegex(RuntimeError, "docker run exited with 125"),
        ):
            self.start(cfg, spec)
        self.assertEqual(self.docker_calls(run), [["docker", "logs", NAME], ["docker", "rm", "-f", NAME]])
        cfg, spec = docker_spec("engine.image=null")
        with self.run_mock() as run, self.assertRaisesRegex(ConfigError, "needs engine.image"):
            self.start(cfg, spec)
        run.assert_not_called()


class NoProxy(unittest.TestCase):
    def test_endpoints_are_reached_directly(self):
        dead_proxy = {
            "http_proxy": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "no_proxy": "",
            "NO_PROXY": "",
        }
        with helpers.serve() as (endpoint, _), mock.patch.dict(os.environ, dead_proxy):
            self.assertIn("process_open_fds", engine_side.scrape_metrics(endpoint))
            with launcher.urlopen(endpoint + "/metrics", timeout=5) as resp:
                self.assertEqual(resp.status, 200)


SMI = "0, GPU-a0, 70000\n1, GPU-b1, 3\n2, GPU-c2, 999\n3, GPU-d3, 1000\n"


class IdleGpus(unittest.TestCase):
    def test_non_cuda_takes_the_pinned_devices_else_the_first_n(self):
        self.assertEqual(launcher.idle_gpus(3, "rocm"), "0,1,2")
        self.assertEqual(launcher.idle_gpus(2, "cpu"), "0,1")
        self.assertEqual(launcher.idle_gpus(2, "rocm", pinned="4,5"), "4,5")

    def test_non_cuda_points_ignore_devices_a_cuda_nsys_server_left_held(self):
        for backend in ("cpu", "rocm", "tpu", "neuron"):
            with (
                self.subTest(backend=backend),
                mock.patch.object(launcher, "LEFT_HELD", {"0"}),
                mock.patch.object(launcher, "gpu_memory", side_effect=FileNotFoundError("nvidia-smi")) as memory,
            ):
                self.assertEqual(launcher.idle_gpus(2, backend, pinned="1,0"), "1,0")
                self.assertEqual(launcher.idle_gpus(2, backend), "0,1")
                self.assertEqual(launcher.LEFT_HELD, {"0"})
                memory.assert_not_called()

    def test_cuda_rechecks_the_same_retained_gpu_by_index_or_uuid(self):
        for held, pin in (("0", "GPU-a0"), ("GPU-a0", "0")):
            with (
                self.subTest(held=held, pin=pin),
                mock.patch.object(launcher, "LEFT_HELD", {held}),
                mock.patch.object(launcher, "gpu_memory", return_value=[("0", "GPU-a0", 50000.0)]) as memory,
            ):
                with self.assertRaisesRegex(ConfigError, "50000 MiB used.*still held"):
                    launcher.idle_gpus(1, "cuda", pinned=pin)
                self.assertEqual(launcher.LEFT_HELD, {held})
                memory.return_value = [("0", "GPU-a0", 2.0)]
                self.assertEqual(launcher.idle_gpus(1, "cuda", pinned=pin), pin)
                self.assertEqual(launcher.LEFT_HELD, set())

    def test_cuda_only_refuses_unlisted_aliases_when_their_identity_is_uncertain(self):
        # Either listed identifier reveals the index/UUID pair. Missing both leaves the overlap unknown.
        for held, pin in (("GPU-a0", "7"), ("7", "GPU-a0")):
            with (
                self.subTest(held=held, pin=pin),
                mock.patch.object(launcher, "LEFT_HELD", {held}),
                mock.patch.object(launcher, "gpu_memory", return_value=[("0", "GPU-a0", 50000.0)]) as memory,
            ):
                self.assertEqual(launcher.idle_gpus(1, "cuda", pinned=pin), pin)
                memory.return_value = [("1", "GPU-b1", 50000.0)]
                with self.assertRaisesRegex(ConfigError, f"cannot tell whether {pin} names.*{held}") as error:
                    launcher.idle_gpus(1, "cuda", pinned=pin)
                self.assertNotIn("still held", str(error.exception))
                self.assertEqual(launcher.LEFT_HELD, {held})

    def test_unreported_uuid_cannot_resolve_a_retained_alias(self):
        for held, pin in (("GPU-a0", "1"), ("1", "GPU-a0")):
            with (
                self.subTest(held=held, pin=pin),
                mock.patch.object(launcher, "LEFT_HELD", {held}),
                mock.patch.object(launcher, "gpu_memory", return_value=[("1", "[N/A]", 0.0)]),
                self.assertRaisesRegex(ConfigError, "cannot tell whether"),
            ):
                launcher.idle_gpus(1, "cuda", pinned=pin)

    def test_unavailable_inventory_names_both_cuda_identifiers_when_a_pin_might_alias_a_hold(self):
        for outcome in (
            FileNotFoundError("nvidia-smi"),
            subprocess.TimeoutExpired("nvidia-smi", 60),
            subprocess.CalledProcessError(9, "nvidia-smi"),
            PermissionError("nvidia-smi"),
            subprocess.CompletedProcess("nvidia-smi", 0, stdout="0, GPU-a0, [N/A]\n"),
        ):
            error = type(outcome) if isinstance(outcome, Exception) else ValueError
            for held, pin in (("GPU-a0", "1"), ("1", "GPU-a0")):
                with (
                    self.subTest(error=error.__name__, held=held, pin=pin),
                    mock.patch.object(launcher, "LEFT_HELD", {held}),
                    mock.patch.object(launcher.subprocess, "run", side_effect=[outcome, outcome]) as smi,
                ):
                    other = "2" if held.isdecimal() else "GPU-b1"
                    self.assertEqual(launcher.idle_gpus(1, "cuda", pinned=other), other)
                    smi.assert_not_called()
                    with self.assertRaisesRegex(
                        ConfigError, f"cannot tell whether {pin} names the retained GPU {held}"
                    ):
                        launcher.idle_gpus(1, "cuda", pinned=pin)
                    with self.assertRaisesRegex(
                        ConfigError, f"cannot check whether retained GPU {held} is free"
                    ) as exact:
                        launcher.idle_gpus(1, "cuda", pinned=held)
                    self.assertIs(type(exact.exception.__cause__), error)
                    self.assertIn("nvidia-smi failed:", str(exact.exception))
                    self.assertEqual(launcher.LEFT_HELD, {held})

    def test_cuda_picks_gpus_under_1000_mib(self):
        with mock.patch.object(launcher.subprocess, "run", return_value=mock.Mock(stdout=SMI)) as smi:
            self.assertEqual(launcher.idle_gpus(2, "cuda"), "1,2")
            with self.assertRaisesRegex(RuntimeError, "NEED 3 FREE GPUS, have: 1 2"):
                launcher.idle_gpus(3, "cuda")
        self.assertIn("--query-gpu=index,uuid,memory.used", smi.call_args.args[0])

    def test_pinned_gpus_are_taken_as_named(self):
        # Whether another process holds them is checked once before a matrix (runner.refuse_held_pins): checked here,
        # a later point would find this process's own CUDA context on them. The loader refuses too few.
        with mock.patch.object(launcher.subprocess, "run") as smi:
            self.assertEqual(launcher.idle_gpus(2, "cuda", pinned="1,0"), "1,0")
            self.assertEqual(launcher.idle_gpus(1, "cuda", pinned="GPU-b1"), "GPU-b1")
        smi.assert_not_called()


class GpuRelease(unittest.TestCase):
    def handle(self, **kw):
        return launcher.Handle("vllm", "http://127.0.0.1:1", 1, Path("r"), mock.Mock(), **kw)

    def test_an_nsys_server_that_keeps_its_gpus_after_stop_is_named(self):
        nsys = self.handle(nsys_report="/r/nsys", devices="0,1")
        memory = [[("0", "GPU-a0", 50000.0), ("1", "GPU-b1", 2.0)], [("0", "GPU-a0", 3.0), ("1", "GPU-b1", 2.0)]]
        with (
            mock.patch.object(launcher, "gpu_memory", side_effect=[memory[0], memory[0], memory[1]]),
            mock.patch.object(launcher.time, "sleep"),
        ):
            self.assertEqual(launcher.unreleased_gpus(nsys, wait_s=0), ["0 (50000 MiB used)"])
            self.assertEqual(launcher.unreleased_gpus(nsys, wait_s=60), [])  # freed on the second look

    def test_stop_names_the_gpus_an_nsys_server_kept_and_raises_nothing(self):
        # Every path that stops a server checks, a failed point's and a shared server's too; a run's own failure stays
        # the one reported.
        nsys = self.handle(nsys_report="/r/nsys", devices="0")
        with (
            mock.patch.object(launcher.Handle, "_signal_group", return_value=False),
            mock.patch.object(launcher, "wait_for_report"),
            mock.patch.object(launcher, "LEFT_HELD", set()),
            mock.patch.object(launcher, "unreleased_gpus", return_value=["0 (50000 MiB used)"]) as check,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            nsys.stop()
            self.handle(devices="0").stop()
        self.assertEqual(nsys.held_gpus, ["0 (50000 MiB used)"])
        self.assertIn("GPU 0 (50000 MiB used) not free after its nsys server stopped", out.getvalue())
        check.assert_called_once_with(nsys)  # a server without an nsys capture is not waited on

    def test_gpus_nvidia_smi_cannot_report_on_count_as_held_and_stop_raises_nothing(self):
        nsys = self.handle(nsys_report="/r/nsys", devices="0,1")
        for error in (
            subprocess.CalledProcessError(9, "nvidia-smi"),
            subprocess.TimeoutExpired("nvidia-smi", launcher.NVIDIA_SMI_TIMEOUT_S),
            FileNotFoundError("nvidia-smi"),
        ):
            with (
                self.subTest(type(error).__name__),
                mock.patch.object(launcher.subprocess, "run", side_effect=error),
                mock.patch.object(launcher.Handle, "_signal_group", return_value=False),
                mock.patch.object(launcher, "wait_for_report"),
                mock.patch.object(launcher, "LEFT_HELD", set()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                nsys.stop()
                self.assertEqual(len(nsys.held_gpus), 1)
                self.assertTrue(nsys.held_gpus[0].startswith("0,1 (nvidia-smi failed: "))
        with mock.patch.object(launcher.subprocess, "run", return_value=mock.Mock(stdout="0, GPU-a0, 3\n")) as smi:
            launcher.gpu_memory()
        self.assertEqual(smi.call_args.kwargs["timeout"], launcher.NVIDIA_SMI_TIMEOUT_S)

    def test_a_later_point_pinned_to_gpus_an_nsys_server_kept_is_checked_again(self):
        # The matrix's opening check (runner.refuse_held_pins) came before the nsys point left them held.
        held = [("0", "GPU-a0", 50000.0), ("1", "GPU-b1", 2.0)]
        freed = [("0", "GPU-a0", 3.0), ("1", "GPU-b1", 2.0)]
        nsys = self.handle(nsys_report="/r/nsys", devices="0")
        with (
            mock.patch.object(launcher, "LEFT_HELD", set()),
            mock.patch.object(launcher, "unreleased_gpus", return_value=["0 (50000 MiB used)"]),
            mock.patch.object(launcher, "gpu_memory", side_effect=[held, freed]) as memory,
            mock.patch.object(launcher.Handle, "_signal_group", return_value=False),
            mock.patch.object(launcher, "wait_for_report"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            nsys.stop()
            self.assertEqual(launcher.LEFT_HELD, {"0"})
            self.assertEqual(launcher.idle_gpus(1, "cuda", pinned="1"), "1")  # not one it kept: no look
            memory.assert_not_called()
            with self.assertRaisesRegex(ConfigError, r"visible_devices=0: GPU 0 \(50000 MiB used\) still held"):
                launcher.idle_gpus(1, "cuda", pinned="0")
            self.assertEqual(launcher.idle_gpus(1, "cuda", pinned="0"), "0")  # freed since
            self.assertEqual(launcher.LEFT_HELD, set())

    def test_cpu_nsys_stop_does_not_record_a_cuda_hold(self):
        cpu = self.handle(backend="cpu", nsys_report="/r/nsys", devices="0")
        with (
            mock.patch.object(launcher.Handle, "_signal_group", return_value=False),
            mock.patch.object(launcher, "wait_for_report"),
            mock.patch.object(launcher, "LEFT_HELD", {"1"}),
            mock.patch.object(launcher, "gpu_memory", side_effect=FileNotFoundError("nvidia-smi")) as memory,
        ):
            cpu.stop()
            self.assertEqual(cpu.held_gpus, [])
            self.assertEqual(launcher.LEFT_HELD, {"1"})
            memory.assert_not_called()

    def test_only_a_local_cuda_nsys_server_is_checked(self):
        with mock.patch.object(launcher, "gpu_memory") as memory:
            for handle in (
                self.handle(devices="0"),
                self.handle(nsys_report="/r/nsys"),
                self.handle(nsys_report="/r/nsys", devices="0", backend="rocm"),
                launcher.NoServer(Path("r")),
            ):
                self.assertEqual(launcher.unreleased_gpus(handle), [])
        memory.assert_not_called()

    def test_a_launch_records_the_gpus_it_started_on(self):
        spec = LaunchSpec(adapter="x", server_argv=("x",), port=free_port())
        proc = mock.Mock(pid=4242, **{"poll.return_value": None})
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(launcher.subprocess, "Popen", return_value=proc),
            mock.patch.object(launcher, "wait_healthy"),
            mock.patch.object(launcher, "accelerator", return_value=("H200", None)),
        ):
            handle = launcher.start(spec, td, gpus="2,3")
        self.assertEqual(handle.devices, "2,3")


def tools_on_path(td, **outputs):
    for tool, out in outputs.items():
        script = Path(td, tool)
        script.write_text(f"#!/bin/sh\nprintf '{out}'\n")
        script.chmod(0o755)
    return mock.patch.dict(os.environ, {"PATH": td})


class Backends(unittest.TestCase):
    def test_visible_env_per_backend(self):
        self.assertEqual(launcher.visible_env("cuda", "0,1"), ({"CUDA_VISIBLE_DEVICES": "0,1"}, ()))
        self.assertEqual(
            launcher.visible_env("rocm", "2"), ({"HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}, ())
        )
        self.assertEqual(
            launcher.visible_env("tpu", "0,1,2,3"),
            (
                {
                    "TPU_VISIBLE_CHIPS": "0,1,2,3",
                    "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,4,1",
                    "TPU_PROCESS_BOUNDS": "1,1,1",
                },
                (),
            ),
        )
        self.assertEqual(
            launcher.visible_env("neuron", "0,1"), ({"NEURON_VISIBLE_DEVICES": "0,1"}, ("NEURON_RT_VISIBLE_CORES",))
        )

    def test_rocm_is_detected_from_rocm_smi_or_amd_smi(self):
        for tool in ("rocm-smi", "amd-smi"):
            with self.subTest(tool=tool), tempfile.TemporaryDirectory() as td, tools_on_path(td, **{tool: ""}):
                self.assertEqual(loader.detect_backend(None), "rocm")

    def child_spec(self, backend, *sets):
        (cfg,) = loader.load(
            DOCKER_YAML,
            [
                "engine.model=/w",
                f"hardware.backend={backend}",
                "engine.dtype=bfloat16",
                "mode.grid=null",
                "hardware.visible_devices=0,1",
                *sets,
            ],
            env={},
        )
        idle = [(str(i), f"GPU-{i}", 0.0) for i in range(2)]
        with (
            mock.patch.object(runner.launcher, "start") as start,
            mock.patch.object(runner.launcher, "gpu_memory", return_value=idle),
            mock.patch.object(runner, "build_trace"),
            mock.patch.object(runner.serve, "run"),
            tempfile.TemporaryDirectory() as td,
        ):
            runner.serve_one(cfg, Path(td), set(), mock.Mock(provenance={}))
        return start.call_args.args[0]

    def test_the_server_gets_its_backends_devices(self):
        # The yaml's image is the container's; a local server takes none.
        for backend, sets in (
            ("rocm", ["hardware.launcher=local", "engine.image=null"]),
            ("tpu", ["hardware.launcher=docker"]),
            ("neuron", ["hardware.launcher=local", "engine.image=null"]),
        ):
            with self.subTest(backend=backend):
                spec = self.child_spec(backend, *sets, "hardware.server_env=inherit")
                want, unset = launcher.visible_env(backend, "0,1")
                self.assertEqual({k: spec.env[k] for k in want}, want)
                self.assertEqual(set(unset) <= set(spec.env_drop), True)
        # Controlled, a name to unset is simply not in the empty environment, even when the shell has it.
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7"}):
            spec = self.child_spec("neuron", "hardware.launcher=local", "engine.image=null")
        want, unset = launcher.visible_env("neuron", "0,1")
        self.assertTrue(spec.env_clear)
        self.assertEqual({k: spec.env[k] for k in want}, want)
        self.assertFalse(set(unset) & set(spec.env) - set(want))
        self.assertNotIn("CUDA_VISIBLE_DEVICES", self.child_spec("cuda", "hardware.launcher=docker").env)

    def test_docker_device_flags_per_backend(self):
        fixed_name(self)
        flags = {
            "rocm": [
                "--group-add=video",
                "--cap-add=SYS_PTRACE",
                "--security-opt",
                "seccomp=unconfined",
                "--device",
                "/dev/kfd",
                "--device",
                "/dev/dri",
            ],
            "tpu": ["--privileged", "--net=host"],
            "neuron": [
                "--device=/dev/neuron0",
                "--device=/dev/neuron1",
                "--device=/dev/neuron10",
                "--cap-add",
                "SYS_ADMIN",
                "--cap-add",
                "IPC_LOCK",
            ],
        }
        devices = ["/dev/neuron10", "/dev/neuron1", "/dev/neuron0"]
        for backend, want in flags.items():
            with self.subTest(backend=backend), mock.patch.object(launcher.glob, "glob", return_value=devices):
                cfg, spec = docker_spec(f"hardware.backend={backend}", "engine.dtype=bfloat16")
                argv = launcher.docker_argv(spec, cfg, "0,1", "/r/run")
                self.assertEqual(argv[7 : 7 + len(want)], want)
                self.assertNotIn("--gpus", argv)
                self.assertEqual("-p" in argv, backend != "tpu")
        cfg, spec = docker_spec("hardware.backend=neuron")
        with (
            mock.patch.object(launcher.glob, "glob", return_value=[]),
            self.assertRaisesRegex(ConfigError, "no /dev/neuron"),
        ):
            launcher.docker_argv(spec, cfg, "0", "/r/run")

    def test_accelerator_identity_per_backend(self):
        with (
            tempfile.TemporaryDirectory() as td,
            tools_on_path(
                td,
                **{
                    "nvidia-smi": "NVIDIA H200, 143771\n",
                    "amd-smi": "ASIC:\n    MARKET_NAME: AMD Instinct MI300X\n",
                    "neuron-ls": "instance-type: trn2.48xlarge\ninstance-id: i-0\n",
                },
            ),
        ):
            self.assertEqual(launcher.accelerator("cuda"), ("NVIDIA H200", 143771 << 20))
            self.assertEqual(launcher.accelerator("rocm"), ("AMD Instinct MI300X", None))
            self.assertEqual(launcher.accelerator("neuron"), ("trn2.48xlarge", None))
            self.assertEqual(launcher.accelerator("tpu"), ("", None))
        with tempfile.TemporaryDirectory() as td, tools_on_path(td):
            for backend in ("cuda", "rocm", "neuron", "tpu", "cpu"):
                self.assertEqual(launcher.accelerator(backend), ("", None))
        handle = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:1", backend="rocm")
        (cfg,) = loader.load(DOCKER_YAML, ["engine.model=/w", "hardware.backend=rocm", "mode.grid=null"], env={})
        driver = vllm.ADAPTER.driver(vllm.ADAPTER.translate(cfg), handle)
        with mock.patch.object(drivers.launcher, "accelerator", return_value=("MI300X", None)) as acc:
            self.assertEqual(driver.device(), ("MI300X", None))
        acc.assert_called_once_with("rocm")

    def test_cuda_only_refusals(self):
        def load(*sets):
            return loader.load(DOCKER_YAML.with_name("llama.yaml"), ["engine.model=/w", *sets], env={})

        with self.assertRaisesRegex(ConfigError, "TPU has no fp16; set engine.dtype=bfloat16"):
            load("hardware.backend=tpu")
        for backend in ("rocm", "neuron", "tpu"):
            with self.subTest(backend=backend):
                hw = [f"hardware.backend={backend}", "engine.dtype=bfloat16"]
                with self.assertRaisesRegex(ConfigError, f"nsys traces CUDA; hardware.backend={backend}"):
                    load(*hw, "engine.instrumentation=nsys")
                (probe,) = load(*hw, "mode.mode=probe", "mode.probe=gemm", "mode.grid=null")
                with self.assertRaisesRegex(ConfigError, "the kernel probes time CUDA kernels"):
                    runner.check_probe(probe)
                (ref,) = load(*hw, "engine.name=reference")
                with self.assertRaisesRegex(ConfigError, "reference: runs transformers on cuda:0"):
                    drivers.REFERENCE.translate(ref)
                plan = provision.Plan(True)
                with self.assertRaisesRegex(ConfigError, "nccl_lib is CUDA's NCCL"):
                    provision.machine(plan, {"cache_root": "/tmp/q", "nccl_lib": "/n"}, True, backend)


VLLM_LOG = (
    "INFO 10-19 02:00:00 [core.py:69] Initializing a V1 LLM engine (v0.31.0) with config: model='m', "
    "speculative_config=SpeculativeConfig(method='dspark', num_spec_tokens=5), tokenizer='m', "
    "tensor_parallel_size=8, pipeline_parallel_size=1, data_parallel_size=1, enable_prefix_caching=True, "
    "chunked_prefill_enabled=True, compilation_config={'level': 3, 'cudagraph_capture_sizes': [64, 32, 16, 8], "
    "'max_capture_size': 64}\n"
    "INFO 10-19 02:05:00 [kv_cache_utils.py:1087] GPU KV cache size: 1,234,567 tokens\n"
    "INFO 10-19 02:05:00 [kv_cache_utils.py:1091] Maximum concurrency for 1,048,576 tokens per request: 1.18x\n"
)
# Built from the f-strings in SGLang 0.5.22: entrypoints/engine.py (server_args), managers/scheduler.py (the pool
# line, once per data-parallel rank) and cuda_graph_setup.py (the capture line).
SGLANG_LOG = (
    "[2026-10-26 02:00:00] server_args={'model_path': 'm', 'tp_size': 4, 'pp_size': 1, 'dp_size': 2, "
    "'ep_size': 4, 'chunked_prefill_size': 8192, 'disable_radix_cache': False, 'page_size': 1, "
    "'enable_hierarchical_cache': False, 'speculative_algorithm': 'EAGLE', "
    "'cuda_graph_config': {'decode': {'backend': 'full', 'bs': [1, 2, 4, 8]}}}\n"
    "[2026-10-26 02:03:00 DP0 TP0 EP0] Capture target verify CUDA graph begin. backend=full, num_tokens_per_req=4, "
    "avail mem=20.00 GB\n"
    "[2026-10-26 02:03:30 DP0 TP0 EP0] Capture target verify CUDA graph end. bs=[1, 2, 4, 8], elapsed=30.00 s, "
    "mem usage=1.00 GB, avail mem=19.00 GB.\n"
    "[2026-10-26 02:04:00 DP0 TP0 EP0] max_total_num_tokens=1234567, chunked_prefill_size=8192, "
    "max_prefill_tokens=16384, max_running_requests=64, context_len=262144, available_gpu_mem=18.00 GB\n"
    "[2026-10-26 02:04:00 DP1 TP0 EP0] max_total_num_tokens=1234560, chunked_prefill_size=8192, "
    "max_prefill_tokens=16384, max_running_requests=64, context_len=262144, available_gpu_mem=18.00 GB\n"
)

# A vLLM v0.34.0 startup log of a matched run, abridged to the lines qbench reads, each built from its format string:
# the non-default args (entrypoints/common/startup.py:94-96), whose decode graph cap the dotted flag passes as a
# compilation config (utils/argparse_utils.py:461-500), the token budget (config/scheduler.py:353-357), the engine
# config (v1/engine/core.py:153-157, config/vllm.py:2890-2925), whose compilation config holds the capture sizes
# resolved for that cap and max_num_seqs=64 on a non-SM100 GPU (config/vllm.py:2398-2450, 2558-2700;
# config/compilation.py:78-86, 122-126), the pinned pool beside the 13,096 blocks the 27 Nov H200 run measured
# (v1/core/kv_cache_planning.py:1627-1631), and the pool, int(12800 / cdiv(131072, 64) * 131072) tokens
# (v1/core/kv_cache_utils.py:1141-1175).
DECODE_SIZES = "[1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64]"
PREFILL_SIZES = "[1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]"
ALL_SIZES = (
    "[1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]"
)
VLLM_034_LOG = (
    "(APIServer pid=1) INFO 11-29 10:00:00 [startup.py:96] non-default args: {'model_tag': 'm', 'model': 'm', "
    "'max_model_len': 131072, 'block_size': 64, 'enable_prefix_caching': True, 'num_gpu_blocks_override': 12800, "
    "'max_num_batched_tokens': 8192, 'max_num_seqs': 64, "
    "'compilation_config': {'max_decode_cudagraph_capture_requests': 64}}\n"
    "(APIServer pid=1) INFO 11-29 10:00:04 [scheduler.py:354] Chunked prefill is enabled with "
    "max_num_batched_tokens=8192.\n"
    "(EngineCore pid=90) INFO 11-29 10:00:09 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: "
    "model='m', speculative_config=None, tokenizer='m', dtype=torch.bfloat16, max_seq_len=131072, "
    "tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, enable_prefix_caching=True, "
    "enable_chunked_prefill=True, pooler_config=None, compilation_config={'cudagraph_capture_sizes': "
    f"{ALL_SIZES}, 'prefill_cudagraph_capture_token_sizes': {PREFILL_SIZES}, "
    f"'max_prefill_cudagraph_capture_tokens': 128, 'decode_cudagraph_capture_request_sizes': {DECODE_SIZES}, "
    "'max_decode_cudagraph_capture_requests': 64, 'max_cudagraph_capture_size': 128}\n"
    "(EngineCore pid=90) INFO 11-29 10:01:30 [kv_cache_planning.py:1627] Overriding num_gpu_blocks=13096 with "
    "num_gpu_blocks_override=12800\n"
    "(EngineCore pid=90) INFO 11-29 10:01:31 [kv_cache_utils.py:1168] GPU KV cache size: 819,200 tokens, Maximum "
    "concurrency for 131,072 tokens per request: 6.25x\n"
)
MATCHED_ENGINE = EngineCfg(
    settings="matched",
    kv_cache_tokens=819200,
    max_running=64,
    prefill_chunk_tokens=8192,
    prefix_caching=True,
    max_model_len=131072,
    graph_max_batch=64,
)


class ServerObserved(unittest.TestCase):
    def test_the_startup_log_gives_the_settings_the_server_runs_with(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text(VLLM_LOG)
            got = observe.log_settings(log, "vllm")
            missing = observe.log_settings(Path(td) / "gone.log", "vllm")
        self.assertEqual(
            got,
            {
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "expert_parallel": None,  # not in this line: unknown, not False
                "chunked_prefill": True,
                "prefix_caching": True,
                "speculative_config": "SpeculativeConfig(method='dspark', num_spec_tokens=5)",
                "cudagraph_capture_sizes": [64, 32, 16, 8],
                "kv_cache_tokens": [1234567],
                "max_concurrency": [{"tokens_per_request": 1048576, "x": 1.18}],
                "max_running": None,  # max_num_seqs only in the non-default args line, when set
                "prefill_chunk_tokens": None,
                "graph_max_batch": None,
                "kv_pool_fit": None,
                "cpu_kv_tier": None,  # no non-default args line to tell
            },
        )
        self.assertIn("no server log", missing["why"])

    def test_the_sglang_startup_log_gives_the_same_settings_from_its_own_lines(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text(SGLANG_LOG)
            got = observe.log_settings(log, "sglang")
            as_vllm = observe.log_settings(log, "vllm")
            log.write_text(SGLANG_LOG.replace("'chunked_prefill_size': 8192", "'chunked_prefill_size': -1"))
            unchunked = observe.log_settings(log, "sglang")
        self.assertEqual(
            got,
            {
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 2,
                "expert_parallel": True,
                "chunked_prefill": True,
                "prefix_caching": True,
                "speculative_config": "EAGLE",
                "cudagraph_capture_sizes": [1, 2, 4, 8],
                "kv_cache_tokens": [1234567, 1234560],
                "max_concurrency": None,  # SGLang prints no such line
                "max_running": 64,
                "prefill_chunk_tokens": 8192,
                "kv_pool_fit": None,
                "page_size": 1,
                "cpu_kv_tier": False,
            },
        )
        self.assertFalse(unchunked["chunked_prefill"])
        self.assertEqual(as_vllm["tensor_parallel_size"], None)
        # compare takes SGLang's decode graph cap from its capture sizes, and leaves out the pool fit, whose measured
        # side moves between launches.
        self.assertEqual(set(got) ^ set(compare.SERVER_LOG_KEYS), {"graph_max_batch", "kv_pool_fit"})
        self.assertIn("no startup log settings for quettaserve", observe.log_settings(log, "quettaserve")["why"])

    def test_a_matched_run_reads_each_pinned_setting_back_from_the_startup_log(self):
        def read(text, adapter="vllm"):
            with tempfile.TemporaryDirectory() as td:
                log = Path(td) / "server.log"
                log.write_text(text)
                return observe.log_settings(log, adapter)

        def unmatched(engine, log, adapter="vllm"):
            return observe.unmatched(engine, log, base.get(adapter).logged_pool(engine, log))

        took = read(VLLM_034_LOG)
        self.assertEqual(
            {k: took[k] for k in ("kv_cache_tokens", "max_running", "prefill_chunk_tokens", "kv_pool_fit")},
            {
                "kv_cache_tokens": [819200],
                "max_running": 64,
                "prefill_chunk_tokens": 8192,
                "kv_pool_fit": {"pinned": 12800, "measured": 13096},
            },
        )
        self.assertEqual(unmatched(MATCHED_ENGINE, took), [])
        # Without engine.max_model_len vLLM takes the model's, which the pool's line states.
        self.assertEqual(unmatched(dataclasses.replace(MATCHED_ENGINE, max_model_len=None), took), [])
        # 12,800 blocks at max_model_len 10,000 are 81.53 requests of 157 blocks: vLLM reports 815,286 tokens.
        short_len = dataclasses.replace(MATCHED_ENGINE, max_model_len=10000)
        at_10k = VLLM_034_LOG.replace("131,072 tokens per request: 6.25x", "10,000 tokens per request: 81.53x").replace(
            "'max_model_len': 131072", "'max_model_len': 10000"
        )
        self.assertEqual(unmatched(short_len, read(at_10k.replace("819,200 tokens", "815,286 tokens"))), [])
        self.assertEqual(
            unmatched(short_len, read(at_10k)),
            ["kv_cache_tokens 819200 asked (read as 815286), the startup log reports [819200]"],
        )
        # What the server resolved, not what qbench passed: the scheduler's budget, a spec-decode cut to the running
        # requests and a pool over the blocks its memory holds.
        resolved = read(
            VLLM_034_LOG.replace(
                "enabled with max_num_batched_tokens=8192", "enabled with max_num_batched_tokens=4096"
            ).replace("Overriding num_gpu_blocks=13096", "Overriding num_gpu_blocks=12000")
            + "(APIServer pid=1) WARNING 11-29 10:00:05 [vllm.py:2310] The dflash draft pass fits at most 48 requests "
            "within max_num_batched_tokens=8192. Overriding max_num_active_seqs from 64 to 48.\n"
        )
        self.assertEqual(
            unmatched(MATCHED_ENGINE, resolved),
            [
                "max_running 64 asked, the startup log reports 48",
                "prefill_chunk_tokens 8192 asked, the startup log reports 4096",
                "the KV pool pinned, 12800, is over the 12000 the server's memory holds",
            ],
        )
        # SGLang states its cap exactly, so every data-parallel rank must hold just that.
        pinned = dataclasses.replace(MATCHED_ENGINE, kv_cache_tokens=1234567)
        both = read(SGLANG_LOG.replace("max_total_num_tokens=1234560", "max_total_num_tokens=1234567"), "sglang")
        self.assertEqual(unmatched(pinned, both, "sglang"), [])
        self.assertEqual(
            unmatched(pinned, read(SGLANG_LOG, "sglang"), "sglang"),
            ["kv_cache_tokens 1234567 asked, the startup log reports [1234567, 1234560]"],
        )
        # On pages of 64 tokens (trtllm_mha on SM100) the cap holds whole pages: 1,234,560 tokens.
        paged = read(
            SGLANG_LOG.replace("'page_size': 1,", "'page_size': 64,").replace(
                "max_total_num_tokens=1234567", "max_total_num_tokens=1234560"
            ),
            "sglang",
        )
        self.assertEqual(unmatched(pinned, paged, "sglang"), [])
        self.assertEqual(observe.unmatched(MATCHED_ENGINE, {"why": "no server log"}, 819200), ["no server log"])

    def test_the_largest_decode_graph_is_read_apart_from_the_prefill_graphs(self):
        # A cap asked over max_num_seqs captures up to max_num_seqs (config/vllm.py:2655-2660): the engine config line
        # states what was captured, the args line only what was asked.
        asked_512 = VLLM_034_LOG.replace(
            "{'max_decode_cudagraph_capture_requests': 64}", "{'max_decode_cudagraph_capture_requests': 512}"
        )
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text(VLLM_034_LOG)
            got = observe.log_settings(log, "vllm")
            log.write_text(asked_512)
            capped = observe.log_settings(log, "vllm")
        self.assertEqual((got["graph_max_batch"], max(got["cudagraph_capture_sizes"])), (64, 128))
        self.assertEqual(capped["graph_max_batch"], 64)

    def test_a_kv_tier_in_host_memory_is_read_from_each_engines_args(self):
        offloaded = VLLM_034_LOG.replace("'max_num_seqs': 64, ", "'max_num_seqs': 64, 'kv_offloading_size': 64.0, ")
        hicache = SGLANG_LOG.replace("'enable_hierarchical_cache': False", "'enable_hierarchical_cache': True")
        cases = [(VLLM_034_LOG, "vllm", False), (offloaded, "vllm", True), (SGLANG_LOG, "sglang", False)]
        cases.append((hicache, "sglang", True))
        for text, adapter, tier in cases:
            with self.subTest(adapter=adapter, tier=tier), tempfile.TemporaryDirectory() as td:
                log = Path(td) / "server.log"
                log.write_text(text)
                self.assertIs(observe.log_settings(log, adapter)["cpu_kv_tier"], tier)

    def test_the_log_lines_that_say_the_server_failed(self):
        # Built from the f-strings in SGLang 0.5.23: kernels/ops/layernorm/norm.py and managers/scheduler.py.
        failing = (
            "[2026-11-27 21:09:00 TP0] Failed to load JIT QK-Norm kernel: CUDA compiler and CUDA toolkit headers are "
            "incompatible\n"
            "[2026-11-27 21:18:00 TP0] Scheduler hit an exception: Traceback (most recent call last):\n"
            '  File "scheduler.py", line 6360, in run_scheduler_process\n'
        )
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text(SGLANG_LOG + failing)
            got, end = observe.log_failures(log, "sglang")
            not_read = observe.log_failures(log, "quettaserve")
            log.write_text(SGLANG_LOG)
            clean = observe.log_failures(log, "sglang")[0]
            gone = observe.log_failures(Path(td) / "gone.log", "sglang", 5)
        self.assertEqual(got, failing.splitlines()[:2])
        self.assertEqual(end, len((SGLANG_LOG + failing).encode()))
        self.assertEqual((not_read, clean, gone), ((None, 0), [], (None, 5)))

    def test_vllm_034s_failure_lines_are_read_and_its_benign_fallbacks_are_not(self):
        # Built from the format strings vLLM v0.34.0 logs, at the lines observe.LOG_FAILURES cites.
        failing = [
            "(EngineCore_DP0 pid=7) ERROR 11-29 10:00:01 [multiproc_executor.py:1223] WorkerProc hit an exception.",
            "ERROR 11-29 10:00:02 [multiproc_executor.py:404] Worker proc VllmWorker-0 died unexpectedly (exit code: "
            "-9), shutting down executor.",
            "(EngineCore_DP0 pid=7) ERROR 11-29 10:00:03 [core.py:1759] EngineCore encountered a fatal error.",
            "WARNING 11-29 10:00:04 [cuda.py:287] Failed to import from vllm._C_stable_libtorch: ImportError('x')",
            "WARNING 11-29 10:00:05 [flashinfer.py:107] FlashInfer kernels are disabled: flashinfer-cubin is not "
            "installed and nvcc (CUDA_HOME, CUDA_PATH, PATH or /usr/local/cuda) or ninja (PATH) is missing.",
            "WARNING 11-29 10:00:06 [custom_all_reduce.py:430] MNNVL multimem reduce-scatter symmetric-memory "
            "allocation failed on at least one rank; falling back to NCCL.",
        ]
        benign = [
            "WARNING 11-29 10:00:07 [cuda.py:902] NUMA detection failed, falling back to CPU-affinity-based detection",
            "INFO 11-29 10:00:08 [cuda.py:400] Using FLASH_ATTN backend.",
        ]
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text("".join(line + "\n" for line in benign + failing) + "ERROR half a li")
            got, end = observe.log_failures(log, "vllm")
            again = observe.log_failures(log, "vllm", end)
        self.assertEqual(got, failing)
        self.assertEqual(again, ([], end))  # the half-written last line waits for the next look

    def test_the_process_on_the_port_gives_its_argv_and_environment_with_secrets_redacted(self):
        port = free_port()
        code = f"import socket, time; s = socket.socket(); s.bind(('127.0.0.1', {port})); s.listen(); time.sleep(30)"
        env = {**os.environ, "QB_TEST_TOKEN": "secret", "QB_PLAIN": "x"}
        proc = subprocess.Popen([sys.executable, "-c", code], env=env)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        for _ in range(100):
            if observe.listening_pid(port):
                break
            time.sleep(0.05)
        self.assertEqual(observe.listening_pid(port), proc.pid)
        got = observe.process_argv_and_env(proc.pid)
        self.assertEqual(got["argv"][:2], [sys.executable, "-c"])
        self.assertEqual((got["env"]["QB_TEST_TOKEN"], got["env"]["QB_PLAIN"]), ("REDACTED", "x"))

    def test_an_attached_server_records_what_it_answers_and_its_listening_process(self):
        endpoint = helpers.stub_server(
            self, version="0.31.0", models=["m"], server_info={"version": "0.5.22", "tp_size": 1}
        )
        got = observe.observe_server(endpoint, "vllm")
        self.assertEqual((got["version"], got["models"]), ("0.31.0", ["m"]))
        self.assertEqual(observe.observe_server(endpoint, "sglang")["version"], "0.5.22")
        self.assertEqual(got["process"]["pid"], os.getpid())  # the stub listens in this test process
        self.assertIn("qbench did not start the server", got["log"]["why"])
        boxed = observe.observe_server(endpoint, "vllm", container="qbench-x")
        self.assertIn("container qbench-x", boxed["process"]["why"])


if __name__ == "__main__":
    unittest.main()


CPU_PICKS = {
    "NVIDIA_VISIBLE_DEVICES": "void",
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "MUSA_VISIBLE_DEVICES": "",
    "MLU_VISIBLE_DEVICES": "",
    "XPU_VISIBLE_DEVICES": "",
    "HABANA_VISIBLE_MODULES": "",
    "HABANA_VISIBLE_DEVICES": "",
    "ZE_AFFINITY_MASK": "",
    "ONEAPI_DEVICE_SELECTOR": "*:cpu",
    "NEURON_RT_VISIBLE_CORES": "",
    "NEURON_VISIBLE_DEVICES": "",
    "ASCEND_RT_VISIBLE_DEVICES": "",
    "TPU_VISIBLE_CHIPS": "",
    "PJRT_DEVICE": "CPU",
    "JAX_PLATFORMS": "cpu",
    "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
}


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize("environment", ["inherit", "controlled"])
def test_cpu_server_overrides_shell_and_engine_gpu_selection(engine, environment, monkeypatch):
    for key in CPU_PICKS:
        monkeypatch.setenv(key, "7")
    spec = Backends().child_spec(
        "cpu",
        f"engine.name={engine}",
        "hardware.launcher=local",
        "engine.image=null",
        f"hardware.server_env={environment}",
        "engine.env={CUDA_VISIBLE_DEVICES: '9', ONEAPI_DEVICE_SELECTOR: 'level_zero:gpu'}",
    )
    expected = {
        **CPU_PICKS,
        **(
            {"VLLM_TARGET_DEVICE": "cpu"} if engine == "vllm" else {"SGLANG_USE_CPU_ENGINE": "1", "SGLANG_PLATFORM": ""}
        ),
    }
    lines = subprocess.check_output(spec.child_argv(["/usr/bin/printenv", *expected]), text=True).splitlines()
    assert lines == list(expected.values())
    assert all(os.environ[key] == "7" for key in CPU_PICKS)
    if engine == "sglang":
        argv = spec.server_argv
        assert argv[argv.index("--device") + 1] == "cpu" and argv.count("--device") == 1


def test_cpu_container_requests_no_vendor_devices_and_beats_image_defaults(tmp_path):
    cfg, spec = docker_spec("hardware.backend=cpu")
    cmd = launcher.docker_argv(spec, cfg, "2", tmp_path)
    assert "--runtime=runc" in cmd
    assert {"--gpus", "--device", "--privileged"}.isdisjoint(cmd)
    assert all("/dev/" not in arg for arg in cmd)
    actual = dict(cmd[i + 1].split("=", 1) for i in range(len(cmd)) if cmd[i] == "-e")
    assert actual.items() >= {**CPU_PICKS, "NVIDIA_VISIBLE_DEVICES": "void", "VLLM_TARGET_DEVICE": "cpu"}.items()


@pytest.mark.parametrize("mount", ["/", "/dev", "/dev/dri", "/dev/neuron0"])
def test_cpu_container_refuses_device_mounts_including_symlinks(mount, tmp_path):
    cfg, spec = docker_spec("hardware.backend=cpu")
    link = tmp_path / "cache"
    link.symlink_to(mount)
    cfg = dataclasses.replace(cfg, hardware=dataclasses.replace(cfg.hardware, hf_home=str(link)))
    with pytest.raises(ConfigError, match="mount"):
        launcher.docker_argv(spec, cfg, "", tmp_path)


def test_cpu_attach_has_no_gpu_inventory_and_keeps_server_environment_unknown(tmp_path):
    cfg, _ = docker_spec("hardware.backend=cpu", "hardware.launcher=attach", "mode.grid=null", "engine.image=null")
    adapter = base.get(cfg.engine.name)
    spec = adapter.translate(cfg)
    with (
        mock.patch.object(launcher, "urlopen") as urlopen,
        mock.patch.object(launcher, "served_models", return_value=[spec.served_name]),
        mock.patch.object(launcher, "server_version", return_value="v"),
        mock.patch.object(launcher, "tool_lines", side_effect=AssertionError("hardware inventory")),
        mock.patch.object(runner, "build_trace"),
        mock.patch.object(runner.serve, "run"),
        mock.patch.object(runner.observe, "observe_server", return_value={}),
        mock.patch.object(adapter, "driver", wraps=adapter.driver) as driver,
    ):
        urlopen.return_value.__enter__.return_value.status = 200
        writer = mock.Mock(provenance={})
        runner.serve_one(cfg, tmp_path, set(), writer)
        _, handle = driver.call_args.args[:2]
        assert adapter.driver(spec, handle).device() == ("", None)
        assert handle.backend == "cpu"
        assert writer.provenance["launch_env"] is None


@pytest.mark.parametrize(
    "device", ["cpu", "cuda", "npu", "tpu", "gpu_using_cpu_tensors", "cpu_using_gpu_tensors", "unresolved"]
)
def test_cpu_vllm_checks_the_server_interpreters_platform_before_serving(device, tmp_path):
    py = tmp_path / "python3"
    py.symlink_to(sys.executable)
    pkg = tmp_path / "vllm"
    (pkg / "entrypoints" / "cli").mkdir(parents=True)
    (pkg / "__init__.py").touch()
    tensor_type = {"gpu_using_cpu_tensors": "cpu", "cpu_using_gpu_tensors": "cuda"}.get(device, device)
    (pkg / "platforms.py").write_text(
        "from types import SimpleNamespace\n"
        f"current_platform = SimpleNamespace(device_type={tensor_type!r}, device_name={device!r}, "
        f"is_cpu=lambda: {device in ('cpu', 'cpu_using_gpu_tensors')})\n"
        if device != "unresolved"
        else "raise RuntimeError('competing plug-ins')\n"
    )
    metadata = tmp_path / "vllm-0.26.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: vllm\nVersion: 0.26.0\n")
    entered = tmp_path / "entered"
    (pkg / "entrypoints/cli/main.py").write_text(
        f"from pathlib import Path\nimport sys\ndef main(): Path({str(entered)!r}).write_text(sys.argv[1])\n"
    )
    executable = tmp_path / "bin"
    executable.mkdir()
    (executable / "python3").symlink_to(py)
    console = executable / "vllm"
    console.write_text(f"#!{py}\nfrom vllm.entrypoints.cli.main import main\nmain()\n")
    console.chmod(0o755)
    cfg, _ = docker_spec(
        "hardware.backend=cpu",
        "hardware.launcher=local",
        "engine.image=null",
        f"hardware.provision.py={executable / 'python3'}",
    )
    spec = vllm.ADAPTER.translate(cfg)
    proc = subprocess.run(
        spec.child_argv(spec.server_argv),
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    if device == "cpu":
        assert proc.returncode == 0 and entered.read_text() == "serve"
    else:
        assert proc.returncode != 0 and not entered.exists()
        assert "0.26.0" in proc.stderr and "CPU build" in proc.stderr and "VLLM_TARGET_DEVICE" in proc.stderr
        assert (device if device != "unresolved" else "competing plug-ins") in proc.stderr


def test_any_managed_cpu_server_gets_the_masks_before_its_first_instruction(tmp_path, monkeypatch):
    cfg, _ = docker_spec("hardware.backend=cpu", "hardware.launcher=local", "engine.image=null")
    for key in CPU_PICKS:
        monkeypatch.setenv(key, "7")
    port = free_port()
    dump = tmp_path / "env.json"
    start = tmp_path / "start.py"
    start.write_text(
        "import json, os, runpy, sys\n"
        f"open({str(dump)!r}, 'w').write(json.dumps(dict(os.environ)))\n"
        f"sys.argv[0] = {str(FAKE)!r}\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    spec = LaunchSpec(
        adapter="custom", port=port, server_argv=(sys.executable, str(start), str(port), str(tmp_path / "state"))
    )
    handle = launcher.start(spec, tmp_path, cfg=cfg, gpus="7", timeout_s=10, poll_s=0.05)
    try:
        assert not handle.devices and handle.backend == "cpu"
        assert json.loads(dump.read_text()).items() >= CPU_PICKS.items()
    finally:
        handle.stop()


@pytest.mark.parametrize("kind", ["inherit", "controlled", "docker"])
def test_cpu_server_masks_unknown_vendor_selectors_and_prefixes(kind, monkeypatch, tmp_path):
    shell = [
        "NOVEL_VISIBLE_DEVICES",
        "ANOTHER_VISIBLE_CORES",
        "ABC_VISIBLE_CHIPS",
        "DEF_VISIBLE_MODULES",
        "MUSA_OPT",
        "MLU_NAME",
        "XPU_MODE",
        "XPU_API_TOKEN",
    ]
    supplied = ["XPU_API_TOKEN", "ENGINE_VISIBLE_DEVICES", "OTHER_VISIBLE_CORES"]
    for key in shell:
        monkeypatch.setenv(key, "5")
    monkeypatch.setenv("MY_VISIBLE_DEVICE_LIMIT", "unchanged")
    sets = [
        "engine.env={XPU_API_TOKEN: secret, ENGINE_VISIBLE_DEVICES: '7', OTHER_VISIBLE_CORES: '8', MY_VISIBLE_DEVICE_LIMIT: unchanged}"
    ]
    if kind == "docker":
        cfg, spec = docker_spec("hardware.backend=cpu", *sets)
        argv = launcher.docker_argv(spec, cfg, "", tmp_path)
        values = dict(argv[i + 1].split("=", 1) for i in range(len(argv)) if argv[i] == "-e")
    else:
        spec = Backends().child_spec(
            "cpu", "hardware.launcher=local", "engine.image=null", f"hardware.server_env={kind}", *sets
        )
        values = dict(
            row.split("=", 1)
            for row in subprocess.check_output(spec.child_argv(["/usr/bin/env"]), text=True).splitlines()
        )
    for key in shell + supplied:
        assert values.get(key) == ""
    assert values["MY_VISIBLE_DEVICE_LIMIT"] == "unchanged"


@pytest.mark.parametrize("extra", ["'device=cuda': true", "'devi=cuda': true", "skip_tokenizer_init: '--dev=cuda'"])
def test_cpu_sglang_refuses_extra_tokens_which_select_a_device(extra):
    with pytest.raises(base.UnsupportedField, match="table field"):
        cfg, _ = docker_spec("hardware.backend=cpu", "engine.name=sglang", f"engine.extra.sglang={{{extra}}}")
        base.get("sglang").translate(cfg)


@pytest.mark.parametrize(
    ("selected", "overlap", "expected"),
    [
        (None, False, "tokenizer"),
        ("tokenizer", False, "tokenizer"),
        (",", False, ","),
        ("accelerator", False, None),
        ("missing", False, None),
        (None, True, None),
        ("tokenizer", True, None),
    ],
)
def test_cpu_sglang_preserves_general_hooks_in_the_server_interpreter(selected, overlap, expected, tmp_path):
    # Distribution metadata is present only in the target interpreter. Both groups share SGLang's one name filter.
    (tmp_path / "hooks.py").write_text("def register(): pass\ndef activate(): pass\n")
    dist = tmp_path / "hooks-1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: hooks\nVersion: 1\n")
    (dist / "entry_points.txt").write_text(
        "[sglang.srt.plugins]\ntokenizer = hooks:register\n[sglang.srt.platforms]\naccelerator = hooks:activate\n"
        + ("tokenizer = hooks:activate\n" if overlap else "")
    )
    package = tmp_path / "sglang"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "launch_server.py").write_text(
        "import os, sys\nprint(os.environ['SGLANG_PLUGINS'], sys.argv[sys.argv.index('--device')+1])\n"
    )
    py = tmp_path / "python3"
    py.symlink_to(sys.executable)
    cfg, _ = docker_spec(
        "hardware.backend=cpu",
        "engine.name=sglang",
        "hardware.launcher=local",
        "engine.image=null",
        f"hardware.provision.py={py}",
    )
    spec = base.get("sglang").translate(cfg)
    assert spec.server_argv[0] == str(py)
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(tmp_path)}
    if selected is not None:
        env["SGLANG_PLUGINS"] = selected
    proc = subprocess.run(spec.child_argv(spec.server_argv), cwd=tmp_path, env=env, capture_output=True, text=True)
    if expected is None:
        assert proc.returncode and not proc.stdout
        assert "Choose installed general plugins" in proc.stderr and (selected or "tokenizer") in proc.stderr
    else:
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == f"{expected} cpu"


def test_cpu_sglang_refuses_an_explicit_external_platform():
    with pytest.raises(base.UnsupportedField, match="env.SGLANG_PLATFORM=accelerator.*native platform"):
        cfg, _ = docker_spec("hardware.backend=cpu", "engine.name=sglang", "engine.env={SGLANG_PLATFORM: accelerator}")
        base.get("sglang").translate(cfg)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_cpu_image_masks_image_only_selectors_before_engine_import(engine, tmp_path):
    cfg, _ = docker_spec("hardware.backend=cpu", f"engine.name={engine}")
    spec = base.get(engine).translate(cfg)
    argv = launcher.docker_argv(spec, cfg, "", tmp_path)
    command = [argv[argv.index("--entrypoint") + 1], *argv[argv.index(spec.image) + 1 :]]
    forwarded = dict(argv[i + 1].split("=", 1) for i, arg in enumerate(argv) if arg == "-e")
    selectors = [
        "IMAGE_VISIBLE_DEVICES",
        "ALT_VISIBLE_CORES",
        "ASIC_VISIBLE_CHIPS",
        "NEW_VISIBLE_MODULES",
        "MUSA_IMAGE_HINT",
        "MLU_IMAGE_HINT",
        "XPU_IMAGE_HINT",
    ]
    package = tmp_path / engine
    package.mkdir()
    (package / "__init__.py").write_text(
        f"import os, json\nprint(json.dumps([os.environ.get(k) for k in {selectors!r}]))\nraise SystemExit(0)\n"
    )
    if engine == "vllm":
        metadata = tmp_path / "vllm-0.26.0.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: vllm\nVersion: 0.26.0\n")
    image = {"PATH": os.environ["PATH"], "PYTHONPATH": str(tmp_path), **dict.fromkeys(selectors, "3")}
    assert not set(selectors).intersection(forwarded)
    proc = subprocess.run(command, cwd=tmp_path, env={**image, **forwarded}, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [""] * len(selectors)


@pytest.mark.parametrize("extra", ["use_ray: true", "'use-ray': true", "skip_tokenizer_init: '--use-ra'"])
def test_cpu_sglang_refuses_ray_placement_that_reserves_gpus(extra):
    cfg, _ = docker_spec("hardware.backend=cpu", "engine.name=sglang", f"engine.extra.sglang={{{extra}}}")
    with pytest.raises(base.UnsupportedField, match="use_ray.*GPU"):
        base.get("sglang").translate(cfg)


def test_cpu_sglang_accepts_disabled_ray_and_cuda_keeps_its_ray_flag():
    for backend, value, expected in [("cpu", "false", False), ("cuda", "true", True)]:
        cfg, _ = docker_spec(
            f"hardware.backend={backend}", "engine.name=sglang", f"engine.extra.sglang.use_ray={value}"
        )
        assert ("--use-ray" in base.get("sglang").translate(cfg).server_argv) is expected


@pytest.mark.parametrize("kind", ["inherit", "configured", "image"])
def test_cpu_sglang_refuses_opt_in_metal_worker_before_import(kind, tmp_path):
    values = ["engine.env={SGLANG_USE_MLX: YES}"] if kind == "configured" else []
    cfg, _ = docker_spec("hardware.backend=cpu", "engine.name=sglang", *values)
    spec = base.get("sglang").translate(cfg)
    package = tmp_path / "sglang"
    package.mkdir()
    (package / "__init__.py").write_text("print('entered native SGLang')\nraise SystemExit(0)\n")
    environment = {"PATH": os.environ["PATH"], "PYTHONPATH": str(tmp_path), "SGLANG_USE_MLX": "y"}
    if kind == "image":
        argv = launcher.docker_argv(spec, cfg, "", tmp_path)
        command = [argv[argv.index("--entrypoint") + 1], *argv[argv.index(spec.image) + 1 :]]
        environment.update(dict(argv[i + 1].split("=", 1) for i, arg in enumerate(argv) if arg == "-e"))
    else:
        command = spec.child_argv(spec.server_argv)
    proc = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert proc.returncode != 0 and not proc.stdout
    assert "SGLANG_USE_MLX" in proc.stderr and "CPU" in proc.stderr


def test_cpu_sglang_refuses_an_explicit_tokenizer_hook_with_a_missing_dependency(tmp_path):
    dist = tmp_path / "broken-1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: broken\nVersion: 1\n")
    (dist / "entry_points.txt").write_text("[sglang.srt.plugins]\ntokenizer = tokenizer_module:register\n")
    (tmp_path / "tokenizer_module.py").write_text("import missing_tokenizer_dependency\n")
    package = tmp_path / "sglang"
    package.mkdir()
    (package / "__init__.py").write_text("print('native startup')\nraise SystemExit(0)\n")
    cfg, _ = docker_spec("hardware.backend=cpu", "engine.name=sglang", "engine.env={SGLANG_PLUGINS: tokenizer}")
    spec = base.get("sglang").translate(cfg)
    proc = subprocess.run(
        spec.child_argv(spec.server_argv),
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and not proc.stdout
    assert "tokenizer" in proc.stderr and "missing_tokenizer_dependency" in proc.stderr
