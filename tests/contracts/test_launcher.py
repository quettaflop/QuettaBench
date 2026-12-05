"""start/health/engine.json/stop on a fake server; no child survives stop."""

import dataclasses
import http.client
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import pytest

from quettabench import runner
from quettabench.config import loader
from quettabench.config.schema import ConfigError, EngineCfg
from quettabench.engines import base, launcher, observe
from quettabench.engines.base import LaunchSpec
from quettabench.metrics.results import RunStopped
from tests.contracts import helpers

FAKE = Path(__file__).with_name("fake_server.py")
DOCKER_YAML = launcher.REPO / "configs" / "runs" / "llama-tp1-docker.yaml"
NAME = "qbench-llama-tp1-docker-77-abcdef"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid):
    """A reparented zombie no longer runs; count it dead."""
    try:
        return not Path(f"/proc/{pid}/stat").read_text().split(") ")[1].startswith("Z")
    except FileNotFoundError:
        return False


def docker_spec(*sets, api_key=None):
    (cfg,) = loader.load(
        DOCKER_YAML,
        ["engine.model=/hf/llama", "hardware.backend=cuda", "hardware.link_profile=nvlink", *sets],
        env={"HF_HOME": "/hf"},
    )
    if api_key:
        extra = {**cfg.engine.extra, "vllm": {**cfg.engine.extra.get("vllm", {}), "api_key": api_key}}
        cfg = dataclasses.replace(cfg, engine=dataclasses.replace(cfg.engine, extra=extra))
    return cfg, base.get(cfg.engine.name).translate(cfg)


def child_spec(backend, *sets):
    sets = ["engine.model=/w", f"hardware.backend={backend}", "engine.dtype=bfloat16", "mode.grid=null", *sets]
    (cfg,) = loader.load(DOCKER_YAML, ["hardware.visible_devices=0,1", *sets], env={})
    with (
        mock.patch.object(runner.launcher, "start") as start,
        mock.patch.object(runner.launcher, "gpu_memory", return_value=[("0", "GPU-0", 0.0), ("1", "GPU-1", 0.0)]),
        mock.patch.object(runner, "build_trace"),
        mock.patch.object(runner.serve, "run"),
        tempfile.TemporaryDirectory() as td,
    ):
        runner.serve_one(cfg, Path(td), set(), mock.Mock(provenance={}))
    return start.call_args.args[0]


def fixed_name(case):
    for name, value in (("getpid", 77), ("urandom", b"\xab\xcd\xef")):
        patch = mock.patch.object(launcher.os, name, return_value=value)
        patch.start()
        case.addCleanup(patch.stop)


def given_env(argv):
    return dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "-e" and "=" in argv[i + 1])


def write_tree(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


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

    def test_start_health_engine_json_stop(self):
        handle = self.start(served_name="llama", engine_kwargs={"api_key": "sk-live"})
        state = json.loads(self.state.read_text())
        self.assertEqual(state["mark"], "from-spec")
        text = (self.dir / "run" / "engine.json").read_text()
        record = json.loads(text)
        self.assertEqual(
            (record["adapter"], record["endpoint"], record["pid"], record["instrumentation"]),
            ("fake", f"http://127.0.0.1:{self.port}", handle.pid, "none"),
        )
        self.assertEqual(
            record["launch_spec"]["env"], {"FAKE_MARK": "from-spec", "HF_TOKEN": "REDACTED", "DB_SECRET": "REDACTED"}
        )
        self.assertNotIn("secret", text)
        self.assertNotIn("sk-live", text)
        # Our server answers to a token among its served names, which a foreign server on the port does not.
        self.assertEqual(record["launch_spec"]["server_argv"][-3:-1], ["--served-model-name", "llama"])
        self.assertRegex(record["launch_spec"]["server_argv"][-1], "^qbench-[0-9a-f]{16}$")
        self.assertTrue(alive(state["child_pid"]))
        handle.stop(grace_s=5)
        self.assertFalse(alive(handle.pid))
        self.assertFalse(alive(state["child_pid"]))

    def test_secrets_go_in_the_environment(self):
        # An inheriting one too, which ran under `env HF_TOKEN=... <server>`; a dropped name stays out of either.
        for env_clear in (True, False):
            with (
                mock.patch.dict(os.environ, {"QB_DROPPED": "1", "QB_SHELL": "1"}),
                mock.patch.object(subprocess, "Popen", wraps=subprocess.Popen) as popen,
            ):
                self.start(env_clear=env_clear, env_drop=("QB_DROPPED",)).stop(grace_s=5)
            call = next(call for call in popen.call_args_list if str(FAKE) in call.args[0])
            argv, env = call.args[0], call.kwargs["env"]
            self.assertFalse(any("secret" in arg for arg in argv))
            self.assertEqual(
                (env["HF_TOKEN"], "QB_DROPPED" in env, "QB_SHELL" in env), ("secret", False, not env_clear)
            )

    def test_a_dead_server_or_taken_port_fails_fast(self):
        spec = LaunchSpec(adapter="fake", port=self.port, server_argv=(sys.executable, "-c", "raise SystemExit(4)"))
        with self.assertRaisesRegex(RuntimeError, "exited with 4"):
            launcher.start(spec, self.dir / "dead", timeout_s=30, poll_s=0.1)
        with self.assertRaisesRegex(ValueError, "no server"):
            launcher.start(LaunchSpec(adapter="quettaserve"), self.dir)
        # A server already on the port is refused before launch.
        helpers.stub_server(self, self.port, **helpers.FOREIGN)
        with mock.patch.object(launcher.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, f"port {self.port} already answers"):
                launcher.start(self.spec(served_name="m"), self.dir / "run", timeout_s=30, poll_s=0.1)
        popen.assert_not_called()

    def test_attach_measures_the_running_server_and_leaves_it_running(self):
        helpers.stub_server(self, self.port, **helpers.FOREIGN)
        spec = LaunchSpec(adapter="fake", port=self.port, served_name="other", env={"HF_TOKEN": "secret"})
        handle = launcher.attach(spec, self.dir / "run", timeout_s=5, poll_s=0.1)
        handle.stop()
        self.assertTrue(launcher.port_taken(self.port))
        record = json.loads((self.dir / "run" / "engine.json").read_text())
        self.assertEqual((record["attached"], record["served_models"]), (True, ["other"]))
        self.assertEqual(record["expected_launch_spec"]["env"], {"HF_TOKEN": "REDACTED"})
        with self.assertRaisesRegex(RuntimeError, r"serves \['other'\], not mine"):
            launcher.attach(dataclasses.replace(spec, served_name="mine"), self.dir / "run2", timeout_s=5, poll_s=0.1)


class Docker(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        fixed_name(self)

    def test_example_yaml_argv(self):
        cfg, spec = docker_spec()
        repo = launcher.REPO
        argv = (
            f'docker run -d --pull=never --init --name {NAME} --gpus "device=2" --ipc=host --shm-size=16g '
            f"-p 127.0.0.1:8000:8000 -v /hf:/hf:ro -v {repo}:{repo}:ro -v /r/run:/r/run -e VLLM_SERVER_DEV_MODE=1 "
            "-e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 -e NCCL_IB_DISABLE=1 -e HF_HOME=/hf --entrypoint vllm "
            "vllm/vllm-openai:v0.26.0 serve /hf/llama --port 8000 --tensor-parallel-size 1 --dtype float16 "
            "--max-model-len 9216 --gpu-memory-utilization 0.9 --no-enable-prefix-caching --enable-chunked-prefill "
            "--trust-remote-code --enable-prompt-tokens-details"
        )
        self.assertEqual(launcher.docker_argv(spec, cfg, "2", "/r/run"), argv.split())
        cfg, spec = docker_spec("hardware.shm_size=64g", "hardware.link_profile=pcie")
        argv = launcher.docker_argv(spec, cfg, "0,1", "/r/run")
        self.assertEqual({"--shm-size=64g", '"device=0,1"', "NCCL_PROTO=Simple"} - set(argv), set())
        # engine.env beats the link profile's pin, as on a local launch.
        cfg, spec = docker_spec("hardware.link_profile=pcie", "engine.env={NCCL_PROTO: LL}")
        self.assertEqual(given_env(launcher.docker_argv(spec, cfg, "0", "/r/run"))["NCCL_PROTO"], "LL")

    def test_a_secret_env_goes_by_name_only(self):
        cfg, spec = docker_spec(api_key="sk-live")
        argv = launcher.docker_argv(spec, cfg, "0", "/r/run")
        self.assertEqual(argv[argv.index("VLLM_API_KEY") - 1], "-e")
        self.assertNotIn("sk-live", " ".join(argv))
        record = runner.server_env_record(cfg, spec, "docker")
        self.assertEqual((record["server_env"], record["inherited_env"]), ("docker -e", None))
        self.assertEqual(record["launch_env"], runner.redact(launcher.docker_env(spec, cfg)))
        self.assertEqual(record["launch_env"]["VLLM_API_KEY"], "REDACTED")

    def test_docker_device_flags_per_backend(self):
        flags = {
            "rocm": "--group-add=video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --device /dev/kfd "
            "--device /dev/dri",
            "tpu": "--privileged --net=host",
            "neuron": "--device=/dev/neuron0 --device=/dev/neuron1 --device=/dev/neuron10 --cap-add SYS_ADMIN "
            "--cap-add IPC_LOCK",
            "cpu": "--runtime=runc",
        }
        devices = ["/dev/neuron10", "/dev/neuron1", "/dev/neuron0"]
        for backend, want in flags.items():
            with self.subTest(backend=backend), mock.patch.object(launcher.glob, "glob", return_value=devices):
                cfg, spec = docker_spec(f"hardware.backend={backend}", "engine.dtype=bfloat16")
                argv = launcher.docker_argv(spec, cfg, "0,1", "/r/run")
                self.assertEqual(argv[7 : 7 + len(want.split())], want.split())
                self.assertNotIn("--gpus", argv)
                self.assertEqual("-p" in argv, backend != "tpu")

    def run_mock(self, docker_rc=0):
        def run(argv, **kw):
            if argv[:2] == ["docker", "run"]:
                return mock.Mock(returncode=docker_rc, stdout="c0ffee\n", stderr="no such image")
            return mock.Mock(returncode=0, stdout="", stderr="")

        return mock.patch.object(launcher.subprocess, "run", side_effect=run)

    def start(self, cfg, spec):
        with mock.patch.object(launcher, "port_taken", return_value=False):
            return launcher.start(spec, self.dir / "run", backend="docker", cfg=cfg, gpus="0")

    def test_start_logs_engine_json_and_stop(self):
        cfg, spec = docker_spec(api_key="sk-live")
        proc = mock.Mock(pid=4242, **{"poll.return_value": None})
        with (
            self.run_mock() as run,
            mock.patch.object(launcher.subprocess, "Popen", return_value=proc) as popen,
            mock.patch.object(launcher, "wait_healthy") as healthy,
        ):
            handle = self.start(cfg, spec)
            docker_run = run.call_args_list[0]
            ours = launcher.tagged(spec, "qbench-abcdef")
            self.assertEqual(docker_run.args[0], launcher.docker_argv(ours, cfg, "0", self.dir / "run"))
            self.assertEqual(docker_run.kwargs["env"]["VLLM_API_KEY"], "sk-live")  # through its env, not its argv
            self.assertEqual(popen.call_args.args[0], ["docker", "logs", "-f", NAME])
            self.assertEqual(healthy.call_args.args[:4], (proc, "http://127.0.0.1:8000/health", 1800, 1.0))
            record = json.loads((self.dir / "run" / "engine.json").read_text())
            self.assertEqual(
                (record["pid"], record["container"], record["container_id"], record["image"]),
                (4242, NAME, "c0ffee", "vllm/vllm-openai:v0.26.0"),
            )
            handle.stop(grace_s=5)
            stops = [["docker", "stop", "-t", "5", NAME], ["docker", "rm", "-f", NAME]]
            self.assertEqual([c.args[0] for c in run.call_args_list if c.args[0][0] == "docker"][1:], stops)
            proc.wait.assert_called_once_with(timeout=15)

    def test_an_unhealthy_or_failed_container_is_removed(self):
        cfg, spec = docker_spec()
        for rc, failure, calls in (
            (0, TimeoutError, [["docker", "stop"], ["docker", "rm"]]),
            (125, RuntimeError, [["docker", "logs"], ["docker", "rm"]]),
        ):
            with (
                self.subTest(rc=rc),
                self.run_mock(docker_rc=rc) as run,
                mock.patch.object(launcher.subprocess, "Popen") as popen,
                mock.patch.object(launcher, "wait_healthy", side_effect=TimeoutError("late")),
                self.assertRaises(failure),
            ):
                self.start(cfg, spec)
            self.assertEqual([c.args[0][:2] for c in run.call_args_list if c.args[0][0] == "docker"][1:], calls)
            self.assertEqual(popen.called, rc == 0)
        self.assertEqual((self.dir / "run" / "server.log").read_text(), "no such image")


class Gpus(unittest.TestCase):
    def handle(self, **kw):
        return launcher.Handle("vllm", "http://127.0.0.1:1", 1, Path("r"), mock.Mock(), **kw)

    def test_cuda_picks_gpus_under_1000_mib(self):
        smi = mock.Mock(stdout="0, GPU-a0, 70000\n1, GPU-b1, 3\n2, GPU-c2, 999\n3, GPU-d3, 1000\n")
        with mock.patch.object(launcher.subprocess, "run", return_value=smi) as run:
            self.assertEqual(launcher.idle_gpus(2, "cuda"), "1,2")
            with self.assertRaisesRegex(RuntimeError, "NEED 3 FREE GPUS, have: 1 2"):
                launcher.idle_gpus(3, "cuda")
            self.assertIn("--query-gpu=index,uuid,memory.used", run.call_args.args[0])
            run.reset_mock()
            # Whether another process holds a pin is checked once before the matrix (runner.refuse_held_pins).
            self.assertEqual(launcher.idle_gpus(2, "cuda", pinned="1,0"), "1,0")
            run.assert_not_called()
        self.assertEqual((launcher.idle_gpus(3, "rocm"), launcher.idle_gpus(2, "rocm", pinned="4,5")), ("0,1,2", "4,5"))

    def test_visible_env_per_backend(self):
        tpu = {"TPU_VISIBLE_CHIPS": "0,1,2,3", "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,4,1", "TPU_PROCESS_BOUNDS": "1,1,1"}
        for backend, devices, want in (
            ("cuda", "0,1", ({"CUDA_VISIBLE_DEVICES": "0,1"}, ())),
            ("rocm", "2", ({"HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}, ())),
            ("tpu", "0,1,2,3", (tpu, ())),
            ("neuron", "0,1", ({"NEURON_VISIBLE_DEVICES": "0,1"}, ("NEURON_RT_VISIBLE_CORES",))),
        ):
            with self.subTest(backend):
                self.assertEqual(launcher.visible_env(backend, devices), want)

    def test_the_accelerator_name(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"PATH": td}):
            self.assertEqual(launcher.accelerator("cuda"), ("", None))  # no nvidia-smi
            Path(td, "nvidia-smi").write_text("#!/bin/sh\nprintf 'NVIDIA H200, 143771\\n'\n")
            Path(td, "nvidia-smi").chmod(0o755)
            self.assertEqual(launcher.accelerator("cuda"), ("NVIDIA H200", 143771 << 20))


# From the f-strings in SGLang 0.5.22: entrypoints/engine.py (server_args), managers/scheduler.py (one pool line a rank).
SGLANG_LOG = (
    "[2026-10-26 02:00:00] server_args={'model_path': 'm', 'tp_size': 4, 'pp_size': 1, 'dp_size': 2, "
    "'ep_size': 4, 'chunked_prefill_size': 8192, 'disable_radix_cache': False, 'page_size': 1, "
    "'enable_hierarchical_cache': False, 'speculative_algorithm': 'EAGLE', "
    "'cuda_graph_config': {'decode': {'backend': 'full', 'bs': [1, 2, 4, 8]}}}\n"
    "[2026-10-26 02:04:00 DP0 TP0 EP0] max_total_num_tokens=1234567, chunked_prefill_size=8192, "
    "max_prefill_tokens=16384, max_running_requests=64, context_len=262144, available_gpu_mem=18.00 GB\n"
    "[2026-10-26 02:04:00 DP1 TP0 EP0] max_total_num_tokens=1234560, chunked_prefill_size=8192, "
    "max_prefill_tokens=16384, max_running_requests=64, context_len=262144, available_gpu_mem=18.00 GB\n"
)
# A vLLM v0.34.0 startup log of a matched run, abridged to the lines qbench reads, each built from its format string
# (entrypoints/common/startup.py, config/scheduler.py, v1/engine/core.py, v1/core/kv_cache_planning.py and
# kv_cache_utils.py): the pool is int(12800 / cdiv(131072, 64) * 131072) tokens of the 13,096 blocks measured.
DECODE_SIZES = "[1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64]"
ALL_SIZES = DECODE_SIZES[:-1] + ", 72, 80, 88, 96, 104, 112, 120, 128]"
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
    f"enable_chunked_prefill=True, pooler_config=None, compilation_config={{'cudagraph_capture_sizes': {ALL_SIZES}, "
    f"'decode_cudagraph_capture_request_sizes': {DECODE_SIZES}, 'max_decode_cudagraph_capture_requests': 64, "
    "'max_cudagraph_capture_size': 128}\n"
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


def log_settings(text, adapter="vllm"):
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "server.log"
        log.write_text(text)
        return observe.log_settings(log, adapter)


class ServerObserved(unittest.TestCase):
    def test_keyed_discovery_reads_models_and_version(self):
        endpoint = helpers.stub_server(self, version="1", models=["model"], key="secret")
        spec = LaunchSpec(adapter="vllm", api_key_env="VLLM_API_KEY", env={"VLLM_API_KEY": "secret"})
        result = observe.observe_server(endpoint, "vllm", container="test", headers=launcher.discovery_headers(spec))
        self.assertEqual((result["version"], result["models"]), ("1", ["model"]))
        # A reply that is not HTTP, or a null model list, reads as no answer.
        with mock.patch.object(launcher, "urlopen", side_effect=http.client.BadStatusLine("x")):
            self.assertIsNone(launcher.server_version(endpoint + "/version", 1))
        null = mock.MagicMock()
        null.__enter__.return_value = io.BytesIO(b'{"data": null}')
        with mock.patch.object(launcher, "urlopen", return_value=null):
            self.assertEqual(launcher.served_models(endpoint + "/v1/models", 1), [])

    def test_closed_fds_and_non_utf8_proc_bytes(self):
        table = "head\n 2: 00000000:1F40 00000000:0000 0A 0 0 0 0 0 78"
        with (
            mock.patch.object(Path, "read_text", return_value=table),
            mock.patch.object(observe.glob, "glob", return_value=["/proc/42/fd"]),
            mock.patch.object(os, "listdir", return_value=["1", "2"]),
            mock.patch.object(os, "readlink", side_effect=[FileNotFoundError(), "socket:[78]"]),
        ):
            self.assertEqual(observe.listening_pid(8000), 42)
        with mock.patch.object(Path, "read_bytes", side_effect=[b"vllm\x00bad\xff", b"CUDA_TEST=x\xff"]):
            observed = observe.process_argv_and_env(42)
        self.assertEqual(observed["argv"], ["vllm", "bad\ufffd"])
        self.assertEqual(observed["env"]["CUDA_TEST"], "x\ufffd")

    def test_the_startup_log_gives_the_settings_the_server_runs_with(self):
        self.assertEqual(
            log_settings(VLLM_034_LOG),
            {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "expert_parallel": None,  # not in this line: unknown, not False
                "chunked_prefill": True,
                "prefix_caching": True,
                "speculative_config": "None",
                "cudagraph_capture_sizes": json.loads(ALL_SIZES),
                "max_running": 64,
                "prefill_chunk_tokens": 8192,
                "graph_max_batch": 64,  # the largest decode graph, not the largest capture
                "kv_pool_fit": {"pinned": 12800, "measured": 13096},
                "cpu_kv_tier": False,
                "kv_cache_tokens": [819200],
                "max_concurrency": [{"tokens_per_request": 131072, "x": 6.25}],
            },
        )
        offloaded = VLLM_034_LOG.replace("'max_num_seqs': 64, ", "'max_num_seqs': 64, 'kv_offloading_size': 64.0, ")
        self.assertIs(log_settings(offloaded)["cpu_kv_tier"], True)

    def test_a_matched_run_reads_its_settings_from_the_log(self):
        def unmatched(engine, log, adapter="vllm"):
            return observe.unmatched(engine, log, base.get(adapter).logged_pool(engine, log))

        self.assertEqual(unmatched(MATCHED_ENGINE, log_settings(VLLM_034_LOG)), [])
        # What the server resolved: the scheduler's budget, a spec-decode cut and a pool over what its memory holds.
        resolved = VLLM_034_LOG.replace(
            "enabled with max_num_batched_tokens=8192", "enabled with max_num_batched_tokens=4096"
        )
        resolved = resolved.replace("Overriding num_gpu_blocks=13096", "Overriding num_gpu_blocks=12000") + (
            "(APIServer pid=1) WARNING 11-29 10:00:05 [vllm.py:2310] The dflash draft pass fits at most 48 requests "
            "within max_num_batched_tokens=8192. Overriding max_num_active_seqs from 64 to 48.\n"
        )
        self.assertEqual(
            unmatched(MATCHED_ENGINE, log_settings(resolved)),
            [
                "max_running 64 asked, the startup log reports 48",
                "prefill_chunk_tokens 8192 asked, the startup log reports 4096",
                "the KV pool pinned, 12800, is over the 12000 the server's memory holds",
            ],
        )
        # SGLang states its cap exactly, so every data-parallel rank must hold just that.
        pinned = dataclasses.replace(MATCHED_ENGINE, kv_cache_tokens=1234567)
        self.assertEqual(
            unmatched(pinned, log_settings(SGLANG_LOG, "sglang"), "sglang"),
            ["kv_cache_tokens 1234567 asked, the startup log reports [1234567, 1234560]"],
        )
        self.assertEqual(observe.unmatched(MATCHED_ENGINE, {"why": "no server log"}, 819200), ["no server log"])
        hicache = SGLANG_LOG.replace("'enable_hierarchical_cache': False", "'enable_hierarchical_cache': True")
        self.assertEqual([log_settings(t, "sglang")["cpu_kv_tier"] for t in (SGLANG_LOG, hicache)], [False, True])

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

    def test_only_a_listening_socket_names_the_server(self):
        for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
            with self.subTest(host=host):
                try:
                    listener = socket.create_server((host, 0), family=family)
                except OSError as e:
                    self.skipTest(f"cannot listen on {host}: {e}")
                port = listener.getsockname()[1]
                client = socket.create_connection((host, port))
                accepted, _ = listener.accept()
                self.addCleanup(client.close)
                self.addCleanup(accepted.close)
                self.assertEqual(observe.listening_pid(port), os.getpid())
                listener.close()
                # The accepted connection still holds the port, as a server's open requests do after it stops.
                self.assertIsNone(observe.listening_pid(port))

    def test_a_shared_socket_names_the_lowest_pid(self):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        code = "import sys; print('ready', flush=True); sys.stdin.read()"
        worker = subprocess.Popen(
            [sys.executable, "-c", code],
            pass_fds=[listener.fileno()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(worker.wait)
        self.addCleanup(worker.stdout.close)
        self.addCleanup(worker.stdin.close)
        self.assertEqual(worker.stdout.readline(), "ready\n")
        self.assertEqual(observe.listening_pid(listener.getsockname()[1]), min(os.getpid(), worker.pid))

    def test_unreadable_proc_tables_are_skipped(self):
        def proc_net(path):
            if path.name == "tcp6":
                raise FileNotFoundError(2, "No such file or directory", str(path))
            return "head\n 0: 00000000:1F40 00000000:0000 0A 0 0 0 0 0 78\n"

        def fds(fd_dir):
            if fd_dir == "/proc/7/fd":
                raise PermissionError(13, "Permission denied", fd_dir)
            return ["3"]

        with (
            mock.patch.object(Path, "read_text", autospec=True, side_effect=proc_net),
            mock.patch.object(observe.glob, "glob", return_value=["/proc/7/fd", "/proc/42/fd"]),
            mock.patch.object(os, "listdir", side_effect=fds),
            mock.patch.object(os, "readlink", return_value="socket:[78]"),
        ):
            self.assertEqual(observe.listening_pid(8000), 42)

    def test_a_process_record_redacts_secrets(self):
        code = "import sys; print('ready', flush=True); sys.stdin.read()"
        argv = [sys.executable, "-c", code, "--api-key", "sk-live", "--model", "m", "--hf-token=hf-live"]
        env = {"PATH": os.environ.get("PATH", ""), "QB_PLAIN": "a=b", "HF_TOKEN": "hf-live"}
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.stdin.close)
        self.assertEqual(proc.stdout.readline(), "ready\n")
        self.assertEqual(
            observe.process_argv_and_env(proc.pid),
            {
                "pid": proc.pid,
                "argv": [*argv[:3], "--api-key", "REDACTED", "--model", "m", "--hf-token=REDACTED"],
                "env": {"PATH": env["PATH"], "QB_PLAIN": "a=b", "HF_TOKEN": "REDACTED"},
            },
        )

    def test_an_unreadable_process_is_recorded_with_why(self):
        pid = 4194304  # the kernel's PID_MAX_LIMIT, which no process can have
        self.assertEqual(
            observe.process_argv_and_env(pid), {"pid": pid, "why": f"/proc/{pid} unreadable: No such file or directory"}
        )

    def test_attach_records_the_listening_process(self):
        endpoint = helpers.stub_server(self, version="0.31.0", models=["m"])
        got = observe.observe_server(endpoint, "vllm")
        self.assertEqual((got["version"], got["models"]), ("0.31.0", ["m"]))
        self.assertEqual(got["process"]["pid"], os.getpid())  # the stub listens in this test process
        self.assertEqual(got["log"], {"why": "no server log: qbench did not start the server"})
        boxed = observe.observe_server(endpoint, "vllm", container="qbench-x")
        why = "the server runs in container qbench-x; its argv and env are the container's"
        self.assertEqual(boxed["process"], {"why": why})
        nobody = observe.observe_server(f"http://127.0.0.1:{free_port()}", "vllm")
        self.assertEqual(nobody["process"], {"why": "no process of this user listens on the server's port"})


# One selector per mechanism: a CUDA mask, NVIDIA's runtime, another vendor's mask and a named CPU.
CPU_PICKS = {
    "NVIDIA_VISIBLE_DEVICES": "void",
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ONEAPI_DEVICE_SELECTOR": "*:cpu",
}


@pytest.mark.parametrize(("engine", "environment"), [("vllm", "controlled"), ("sglang", "inherit")])
def test_cpu_server_overrides_gpu_selection(engine, environment, monkeypatch):
    for key in CPU_PICKS:
        monkeypatch.setenv(key, "7")
    spec = child_spec(
        "cpu",
        f"engine.name={engine}",
        "hardware.launcher=local",
        "engine.image=null",
        f"hardware.server_env={environment}",
        "engine.env={CUDA_VISIBLE_DEVICES: '9', ONEAPI_DEVICE_SELECTOR: 'level_zero:gpu'}",
    )
    own = {"VLLM_TARGET_DEVICE": "cpu"} if engine == "vllm" else {"SGLANG_USE_CPU_ENGINE": "1", "SGLANG_PLATFORM": ""}
    expected = {**CPU_PICKS, **own}
    lines = subprocess.check_output(spec.child_argv(["/usr/bin/printenv", *expected]), text=True).splitlines()
    assert lines == list(expected.values())
    if engine == "sglang":
        argv = spec.server_argv
        assert argv[argv.index("--device") + 1] == "cpu" and argv.count("--device") == 1


def test_cpu_container_gets_no_devices(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cfg, spec = docker_spec("hardware.backend=cpu")
    cmd = launcher.docker_argv(spec, cfg, "2", tmp_path)
    assert {"--gpus", "--device", "--privileged"}.isdisjoint(cmd)
    assert all("/dev/" not in arg for arg in cmd)
    assert given_env(cmd).items() >= {**CPU_PICKS, "VLLM_TARGET_DEVICE": "cpu"}.items()
    link = tmp_path / "cache"
    link.symlink_to("/dev/dri")
    cfg = dataclasses.replace(cfg, hardware=dataclasses.replace(cfg.hardware, hf_home=str(link)))
    with pytest.raises(ConfigError, match="exposes host devices"):
        launcher.docker_argv(spec, cfg, "", tmp_path)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_cpu_image_masks_its_selectors(engine, tmp_path):
    cfg, spec = docker_spec("hardware.backend=cpu", f"engine.name={engine}")
    argv = launcher.docker_argv(spec, cfg, "", tmp_path)
    command = [argv[argv.index("--entrypoint") + 1], *argv[argv.index(spec.image) + 1 :]]
    forwarded = given_env(argv)
    selectors = ["IMAGE_VISIBLE_DEVICES", "ASIC_VISIBLE_CHIPS", "XPU_IMAGE_HINT"]
    write_tree(
        tmp_path,
        {
            f"{engine}/__init__.py": (
                "from config import engine_sentinel\n"
                f"import os, json\nprint(json.dumps([os.environ.get(k) for k in {selectors!r}]))\n"
            ),
            "config.py": "engine_sentinel = True\n",
            "vllm-0.26.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: vllm\nVersion: 0.26.0\n",
        },
    )
    image = {"PATH": os.environ.get("PATH", os.defpath), "PYTHONPATH": str(tmp_path), **dict.fromkeys(selectors, "3")}
    assert not set(selectors).intersection(forwarded)
    proc = subprocess.run(command, cwd=tmp_path, env={**image, **forwarded}, capture_output=True, text=True)
    assert json.loads(proc.stdout.splitlines()[0]) == [""] * len(selectors), proc.stderr


@pytest.mark.parametrize("device", ["cpu", "cuda", "unresolved"])
def test_cpu_vllm_needs_a_cpu_build(device, tmp_path):
    platform = (
        f"current_platform = SimpleNamespace(device_type={device!r}, device_name={device!r}, "
        f"is_cpu=lambda: {device == 'cpu'})\n"
    )
    write_tree(
        tmp_path,
        {
            "vllm/__init__.py": "",
            "vllm/platforms.py": "from types import SimpleNamespace\n" + platform
            if device != "unresolved"
            else "raise RuntimeError('competing plug-ins')\n",
            "vllm-0.26.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: vllm\nVersion: 0.26.0\n",
            "vllm/entrypoints/cli/main.py": "import sys\ndef main(): print('entered', sys.argv[1])\n",
        },
    )
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python3").symlink_to(sys.executable)
    console = tmp_path / "bin" / "vllm"
    console.write_text(f"#!{tmp_path / 'bin' / 'python3'}\nfrom vllm.entrypoints.cli.main import main\nmain()\n")
    console.chmod(0o755)
    sets = ("hardware.backend=cpu", "hardware.launcher=local", "engine.image=null")
    _, spec = docker_spec(*sets, f"hardware.provision.py={tmp_path / 'bin' / 'python3'}")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    proc = subprocess.run(spec.child_argv(spec.server_argv), env=env, capture_output=True, text=True)
    if device == "cpu":
        assert proc.returncode == 0 and proc.stdout == "entered serve\n", proc.stderr
    else:
        assert proc.returncode != 0 and not proc.stdout
        assert "CPU build" in proc.stderr


@pytest.mark.parametrize(
    ("sets", "refused"),
    [
        ("engine.extra.sglang={'device=cuda': true}", "table field"),
        ("engine.extra.sglang={use_ray: true}", "use_ray.*GPU"),
        ("engine.env={SGLANG_PLATFORM: accelerator}", "env.SGLANG_PLATFORM=accelerator.*native platform"),
    ],
)
def test_cpu_sglang_refuses_device_settings(sets, refused):
    with pytest.raises(base.UnsupportedField, match=refused):
        docker_spec("hardware.backend=cpu", "engine.name=sglang", sets)


@pytest.mark.parametrize(
    ("selected", "overlap", "expected"), [(None, False, "tokenizer"), ("accelerator", False, None), (None, True, None)]
)
def test_cpu_sglang_refuses_platform_plugins(selected, overlap, expected, tmp_path):
    # Distribution metadata is present only in the target interpreter. Both groups share SGLang's one name filter.
    write_tree(
        tmp_path,
        {
            "hooks.py": "def register(): pass\ndef activate(): pass\n",
            "hooks-1.dist-info/METADATA": "Metadata-Version: 2.1\nName: hooks\nVersion: 1\n",
            "hooks-1.dist-info/entry_points.txt": "[sglang.srt.plugins]\ntokenizer = hooks:register\n"
            "[sglang.srt.platforms]\naccelerator = hooks:activate\n"
            + ("tokenizer = hooks:activate\n" if overlap else ""),
            "sglang/__init__.py": "",
            "sglang/launch_server.py": "import os, sys\nprint(os.environ['SGLANG_PLUGINS'], sys.argv[sys.argv.index('--device')+1])\n",
        },
    )
    (tmp_path / "python3").symlink_to(sys.executable)
    sets = ("hardware.backend=cpu", "engine.name=sglang", "hardware.launcher=local", "engine.image=null")
    _, spec = docker_spec(*sets, f"hardware.provision.py={tmp_path / 'python3'}")
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONPATH": str(tmp_path),
        **({"SGLANG_PLUGINS": selected} if selected else {}),
    }
    proc = subprocess.run(spec.child_argv(spec.server_argv), cwd=tmp_path, env=env, capture_output=True, text=True)
    if expected is None:
        assert proc.returncode and not proc.stdout
        assert (selected or "tokenizer") in proc.stderr
    else:
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == f"{expected} cpu"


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

    def test_the_window_starts_and_stops_on_time(self):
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

    def test_a_run_ending_in_the_window_stops_once(self):
        with tempfile.TemporaryDirectory() as td:
            w, timers, calls = self.window(td)
            w.begin()
            timers.fire(0)
            record = w.end()
            timers.fire(1)
        self.assertTrue(timers.made[1].cancelled)
        self.assertEqual([c[0] for c in calls], ["start", "stop"])
        self.assertTrue(record["captured"])


class IdleGpus(unittest.TestCase):
    def test_a_retained_gpu_is_rechecked(self):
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


class ResolvedStartupSettings(unittest.TestCase):
    def test_device_cache_and_scheduled_prefill(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "server.log"
            for device in ("GPU", "CPU", "TPU"):
                log.write_text(f"{device} KV cache size: 12,300 tokens")
                self.assertEqual(observe.log_settings(log, "vllm")["kv_cache_tokens"], [12300])
            log.write_text("server_args={'chunked_prefill_size': None}\nchunked_prefill_size=8192")
            self.assertIs(observe.log_settings(log, "sglang")["chunked_prefill"], True)


def test_interrupted_docker_capture_removes_the_container(tmp_path):
    proc = mock.Mock()
    proc.poll.return_value = None
    h = launcher.Handle("vllm", "url", 1, tmp_path, proc, container="owned", nsys_report="capture")
    with (
        mock.patch.object(subprocess, "run", side_effect=KeyboardInterrupt) as stop,
        mock.patch.object(launcher, "remove") as remove,
        pytest.raises(KeyboardInterrupt),
    ):
        h.stop()
    assert str(launcher.NSYS_REPORT_WAIT_S) in stop.call_args.args[0]
    proc.kill.assert_called_once()
    remove.assert_called_once_with("owned")


def test_nsys_window_bounds_missing_and_stalled_tool(tmp_path):
    for error in (FileNotFoundError("nsys"), subprocess.TimeoutExpired("nsys", 1)):
        run = mock.Mock(side_effect=error)
        w = launcher.NsysWindow("s", tmp_path / "r", 1, 1, tmp_path / "log", run=run, timer=mock.Mock())
        initial = w.begin()
        w._start()
        record = w.end()
        assert "error" in record and "error" not in initial
        assert run.call_args.kwargs["timeout"] == launcher.NSYS_REPORT_WAIT_S


def test_unknown_gpu_memory_and_retained_uuid_prefix():
    memory = [("0", "GPU-aabbcc", None), ("1", "GPU-ccbbdd", 0)]
    with (
        mock.patch.object(launcher, "gpu_memory", return_value=memory),
        mock.patch.object(launcher, "LEFT_HELD", {"GPU-aabbcc"}),
    ):
        assert launcher.idle_gpus(1, "cuda") == "1"
        with pytest.raises(ConfigError, match="still held"):
            launcher.idle_gpus(1, "cuda", "GPU-aab")
    with mock.patch.object(launcher, "tool_lines", return_value=["MIG GPU, [N/A]"]):
        assert launcher.accelerator() == ("MIG GPU", None)


def docker_handle(out, proc=None):
    """A container's handle whose `docker logs -f` client has exited."""
    proc = proc or mock.Mock(**{"poll.return_value": 0})
    return launcher.Handle("vllm", "http://127.0.0.1:1", 4242, Path(out), proc, container="qbench-x")


def test_a_docker_stop_that_outlives_its_grace_falls_through_to_removal_and_raises_nothing(tmp_path, capsys):
    calls = []

    def docker(rm_hangs):
        def run(argv, **kw):
            calls.append((argv[1], kw.get("timeout")))
            if argv[1] == "stop" or rm_hangs:
                raise subprocess.TimeoutExpired(argv, kw["timeout"])
            return mock.Mock(returncode=0, stdout="", stderr="")

        return run

    handle = docker_handle(tmp_path)
    with mock.patch.object(launcher.subprocess, "run", side_effect=docker(rm_hangs=False)):
        handle.stop(grace_s=1)
    assert calls == [("stop", 11), ("rm", launcher.DOCKER_TIMEOUT_S)]
    handle.proc.wait.assert_not_called()  # `docker logs -f` cannot end while the container runs
    assert (handle.left_running, launcher.stop_failure(handle)) == ([], None)
    assert "WARNING: docker stop qbench-x did not return in 11 s; removing it" in capsys.readouterr().out
    handle = docker_handle(tmp_path)
    with mock.patch.object(launcher.subprocess, "run", side_effect=docker(rm_hangs=True)):
        handle.stop(grace_s=1)
    left = f"docker rm -f qbench-x did not return in {launcher.DOCKER_TIMEOUT_S} s"
    assert handle.left_running == [left]
    assert launcher.stop_failure(handle) == f"{left}; the server may still hold its GPUs and port"
    assert f"WARNING: {left}" in capsys.readouterr().out


def test_a_container_its_stop_could_not_remove_fails_the_point_that_had_finished(tmp_path):
    (cfg,) = loader.load(
        launcher.REPO / "configs" / "runs" / "llama.yaml",
        ["engine.model=/w", "hardware.backend=cpu", "hardware.visible_devices=0", "mode.grid=null"],
        env={},
    )
    left = "docker rm -f qbench-x exited 1: Error response from daemon: removal in progress"

    def started(spec, out, **kw):
        Path(out, "server.log").write_text("")
        Path(out, "engine.json").write_text("{}")
        return docker_handle(out)

    def stop(handle, *args, **kwargs):
        handle.left_running = [left]

    with (
        mock.patch.object(runner.launcher, "start", side_effect=started),
        mock.patch.object(launcher.Handle, "stop", autospec=True, side_effect=stop),
        mock.patch.object(runner.observe, "observe_server", return_value={}),
        mock.patch.object(runner, "build_trace"),
        mock.patch.object(runner.serve, "run", side_effect=lambda trace, driver, mode, writer, w: writer.finish({})),
        pytest.raises(RunStopped, match="removal in progress; the server may still hold its GPUs and port"),
    ):
        runner.run_one(cfg, tmp_path / "run")
    status = json.loads((tmp_path / "run" / "run.json").read_text())["run_status"]
    assert status["status"] == "failed" and status["reason"].startswith(left)


def interrupted_once(then=None):
    """Raises KeyboardInterrupt on the first call and calls through to then after it, as a Ctrl-C would land once."""
    calls = []

    def call(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return then(*args, **kwargs)

    return call


def test_an_interrupt_while_start_names_the_gpu_or_builds_the_handle_leaves_no_server(tmp_path):
    spawned, real_popen = [], subprocess.Popen

    def popen(*args, **kwargs):
        spawned.append(real_popen(*args, **kwargs))
        return spawned[-1]

    code = "import time; time.sleep(120)"
    sleeper = LaunchSpec(adapter="fake", port=free_port(), server_argv=(sys.executable, "-c", code))
    try:
        for name, stand_in in (("accelerator", interrupted_once()), ("Handle", interrupted_once(launcher.Handle))):
            with (
                mock.patch.object(launcher, name, side_effect=stand_in),
                mock.patch.object(launcher.subprocess, "Popen", side_effect=popen),
                pytest.raises(KeyboardInterrupt),
            ):
                launcher.start(sleeper, tmp_path / name, timeout_s=5, poll_s=0.1)
            assert [p.args for p in spawned if p.poll() is None] == []
    finally:
        for p in spawned:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


def test_an_interrupt_while_docker_run_waits_removes_the_container(tmp_path):
    calls = []

    def run(argv, **kw):
        calls.append(argv[:3])
        if argv[:2] == ["docker", "run"]:
            raise KeyboardInterrupt  # the daemon may still create and start the container
        return mock.Mock(returncode=0, stdout="", stderr="")

    cfg, spec = docker_spec()
    with (
        mock.patch.object(launcher.subprocess, "run", side_effect=run),
        mock.patch.object(launcher, "port_taken", return_value=False),
        mock.patch.object(launcher, "container_name", return_value="qbench-x"),
        pytest.raises(KeyboardInterrupt),
    ):
        launcher.start(spec, tmp_path / "run", backend="docker", cfg=cfg, gpus="0")
    assert calls == [["docker", "run", "-d"], ["docker", "rm", "-f"]]


class StuckProcess:
    """A process SIGKILL does not end, as one in uninterruptible sleep: a wait without a bound never returns."""

    pid = 4243

    def poll(self):
        return None

    def kill(self):
        pass

    def wait(self, timeout=None):
        if timeout is None:
            raise AssertionError("an unbounded wait on a process SIGKILL does not end")
        raise subprocess.TimeoutExpired("server", timeout)


def test_a_process_sigkill_does_not_end_is_reported_not_waited_on(tmp_path, capsys):
    handle = launcher.Handle("vllm", "http://127.0.0.1:1", 4243, tmp_path, StuckProcess(), devices="0")
    with mock.patch.object(launcher.os, "killpg") as killpg, mock.patch.object(launcher, "LEFT_HELD", set()) as held:
        handle.stop(grace_s=0)
    assert held == {"0"}  # the next CUDA point pinned to it checks it is free
    left = f"pid 4243 still running {launcher.KILL_WAIT_S} s after SIGKILL"
    assert killpg.call_args_list[-1] == mock.call(4243, signal.SIGKILL)
    assert handle.left_running == [f"server {left}"]
    assert launcher.stop_failure(handle) == f"server {left}; the server may still hold its GPUs and port"
    assert f"WARNING: server {left}" in capsys.readouterr().out
    # A container's `docker logs -f` client holds nothing of the server's: it is printed and the stop goes on.
    handle = docker_handle(tmp_path, StuckProcess())
    with mock.patch.object(launcher.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")):
        handle.stop(grace_s=1)
    assert (handle.left_running, f"WARNING: docker logs client {left}" in capsys.readouterr().out) == ([], True)


def test_a_failed_docker_run_keeps_its_error_when_docker_logs_and_rm_hang(tmp_path, capsys):
    def run(argv, **kw):
        if kw.get("timeout") is None:
            raise AssertionError(f"{' '.join(argv[:2])} with no bound")
        if argv[:2] == ["docker", "run"]:
            return mock.Mock(returncode=125, stdout="", stderr="no such image")
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    cfg, spec = docker_spec()
    with (
        mock.patch.object(launcher.subprocess, "run", side_effect=run),
        mock.patch.object(launcher, "port_taken", return_value=False),
        mock.patch.object(launcher, "container_name", return_value="qbench-x"),
        pytest.raises(RuntimeError, match="docker run exited with 125: no such image"),
    ):
        launcher.start(spec, tmp_path / "run", backend="docker", cfg=cfg, gpus="0")
    out = capsys.readouterr().out
    assert f"WARNING: docker rm -f qbench-x did not return in {launcher.DOCKER_TIMEOUT_S} s" in out


def test_a_containers_port_is_published_on_loopback_only():
    for backend, published in (("cuda", True), ("rocm", True), ("cpu", True), ("tpu", False)):
        cfg, spec = docker_spec(f"hardware.backend={backend}", "engine.dtype=bfloat16")
        argv = launcher.docker_argv(spec, cfg, "0", "/r/run")
        ports = [v for flag, v in zip(argv, argv[1:]) if flag == "-p"]
        assert ports == (["127.0.0.1:8000:8000"] if published else []), backend


if __name__ == "__main__":
    unittest.main()
