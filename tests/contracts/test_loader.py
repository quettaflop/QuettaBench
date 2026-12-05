"""The rules config/loader.py and config/schema.py enforce at load."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from quettabench.config import loader
from quettabench.config.loader import ConfigError, load, parse_set
from quettabench.config.schema import CHOICES, config_diff
from quettabench.engines import base as engine_base
from quettabench.workloads.traces import TraceSource
from tests.contracts import helpers

MODEL = {
    "name": "Toy-1B",
    "dtype": "bfloat16",
    "weights_gib": 2,
    "max_model_len": 4096,
    "attention": "dense",
    "verified": True,
}
HARDWARE = {
    "world": 8,
    "timing_steps": 100,
    "max_seq_headroom": 28,
    "collective": {"NCCL_ALGO": "ring", "NCCL_PROTO": "Simple"},
    "provision": {"cache_root": "/c"},
}
GRIDS = {"grids": {"toy": [[100, 1], [1024, 8], [4000, 1]]}, "step_points": [60, 230, 400]}


class LoaderRules(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "configs"
        self.write("models/toy.yaml", MODEL)
        self.write("hardware/pcie.yaml", HARDWARE)
        self.write("hardware/nvlink.yaml", {**HARDWARE, "collective": {"NCCL_ALGO": ""}})
        self.write("grids.yaml", GRIDS)

    def write(self, rel, data):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data))
        return path

    def load(self, run=None, overrides=(), env=None, model=None):
        self.write("models/toy.yaml", {**MODEL, **(model or {})})
        path = self.write("runs/r.yaml", {"model": "toy", **(run or {})})
        return load(path, overrides, env={"QBENCH_LINK_PROFILE": "pcie", **(env or {})})

    def one(self, *args, **kwargs):
        configs = self.load(*args, **kwargs)
        self.assertEqual(len(configs), 1)
        return configs[0]

    def assertRefusals(self, *cases):
        """Each (run, --set items, refusal): load refuses with a message matching refusal."""
        for run, sets, refusal in cases:
            with self.subTest(refusal), self.assertRaisesRegex(ConfigError, refusal):
                self.load(run, sets.split())

    def test_set_value_types(self):
        for opt in (
            "engine.tp=2.5",
            "engine.kv_cache_tokens=819200.0",
            "engine.tp=null",
            "mode.min_success_rate=.nan",
            "mode.stall_abort_s=.inf",
            "hardware.launcher=docker",
            "hardware.collective={ARBITRARY: '1'}",
        ):
            with self.subTest(opt=opt), self.assertRaises(ConfigError):
                self.load(overrides=[opt])
        with self.assertRaisesRegex(ConfigError, "ARBITRARY"):
            self.load({"matrix": {"hardware.collective": [{"ARBITRARY": "1"}]}})

    def test_cpu_ignores_visible_devices(self):
        config = Path(__file__).resolve().parents[2] / "configs/runs/llama.yaml"
        env = {"CUDA_VISIBLE_DEVICES": "0"}
        point = ["engine.tp=2", "mode.grid=null"]
        (cfg,) = load(config, [*point, "hardware.backend=cpu"], env=env)
        self.assertEqual(cfg.engine.tp, 2)
        with self.assertRaisesRegex(ConfigError, "names 1 GPUs"):
            load(config, [*point, "hardware.backend=cuda"], env=env)

    def test_origin_recorded_for_each_level(self):
        cfg = self.one({"engine": {"tp": 2}}, ["mode.concurrency=4"], {"GPU_UTIL": "0.8"})
        o = cfg.origins
        self.assertEqual(o["mode.warmup"], "default")
        self.assertEqual(o["hardware.collective.NCCL_ALGO"], "hardware")
        self.assertEqual(o["engine.dtype"], "model")
        self.assertEqual(o["engine.tp"], "run")
        self.assertEqual(o["engine.gpu_util"], "env")
        self.assertEqual(o["mode.concurrency"], "cli")
        self.assertEqual((cfg.engine.tp, cfg.engine.gpu_util, cfg.mode.concurrency), (2, 0.8, 4))

    def test_cli_beats_env_beats_run_beats_model_beats_hardware(self):
        run = {"engine": {"pp": 2, "dtype": "float16"}, "hardware": {"collective": {"NCCL_PROTO": "LL"}}}
        cfg = self.one(run, ["engine.pp=4"], {"QBENCH_PP": "3", "NCCL_ALGO": "tree"})
        self.assertEqual(cfg.engine.pp, 4)
        self.assertEqual(cfg.engine.dtype, "float16")
        self.assertEqual(cfg.origins["engine.dtype"], "run")
        self.assertEqual(cfg.hardware.collective["NCCL_ALGO"], "tree")
        self.assertEqual(cfg.hardware.collective["NCCL_PROTO"], "LL")
        self.assertEqual(self.one(run, env={"QBENCH_PP": "3"}).engine.pp, 3)

    def test_caller_env_wins_for_each_collective_pin(self):
        pins = {"NCCL_P2P_LEVEL": ("SYS", "NVL"), "LLMSRV_TWOSHOT_MIN_BYTES": ("0", "65536")}
        collective = {**HARDWARE["collective"], **{k: yaml_value for k, (yaml_value, _) in pins.items()}}
        self.write("hardware/pcie.yaml", {**HARDWARE, "collective": collective})
        for key, (yaml_value, caller) in pins.items():
            with self.subTest(key):
                self.assertEqual(self.one().hardware.collective[key], yaml_value)
                cfg = self.one(env={key: caller})
                origin = cfg.origins[f"hardware.collective.{key}"]
                self.assertEqual((cfg.hardware.collective[key], origin), (caller, "env"))

    def test_env_lands_in_provenance_and_hardware(self):
        cfg = self.one(env={"QS_SHA": "1234567", "CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual((cfg.provenance["engine_sha"], cfg.origins["provenance.engine_sha"]), ("1234567", "env"))
        self.assertEqual(cfg.hardware.visible_devices, "0")
        self.assertEqual(self.one({"hardware": {"visible_devices": 3}}).hardware.visible_devices, "3")
        self.assertIsNone(self.one().hardware.visible_devices)

    def test_link_profile(self):
        self.assertEqual(self.one(env={"QBENCH_LINK_PROFILE": "nvlink"}).hardware.collective, {"NCCL_ALGO": ""})
        path = self.write("runs/r.yaml", {"model": "toy"})
        with mock.patch("shutil.which", return_value=None):
            cfg = load(path, env={})[0]
        self.assertEqual((cfg.hardware.backend, cfg.hardware.link_profile), ("cpu", "nvlink"))

    def test_unknown_key_names_file_and_key(self):
        for rel, call, key in (
            ("runs/r.yaml", lambda: self.load({"engine": {"tpp": 2}}), "engine.tpp"),
            ("runs/r.yaml", lambda: self.load({"engines": {}}), "engines"),
            (
                "runs/r.yaml",
                lambda: self.load({"hardware": {"collective": {"NCCL_X": 1}}}),
                "hardware.collective.NCCL_X",
            ),
            ("runs/r.yaml", lambda: self.load({"matrix": {"engine.tpp": [1]}}), "engine.tpp"),
            ("models/toy.yaml", lambda: self.load(model={"maxlen": 1}), "maxlen"),
            ("models/toy.yaml", lambda: self.load(model={"compare": {"x": 1}}), "compare.x"),
            ("--set", lambda: self.load(overrides=["engine.tensor_parallel=2"]), "engine.tensor_parallel"),
        ):
            with self.subTest(key=key), self.assertRaises(ConfigError) as ctx:
                call()
            self.assertIn(rel, str(ctx.exception))
            self.assertIn(repr(key), str(ctx.exception))
        self.write("hardware/pcie.yaml", {**HARDWARE, "nics": 2})
        with self.assertRaisesRegex(ConfigError, r"pcie\.yaml: unknown key 'nics'"):
            self.load()
        self.write("hardware/pcie.yaml", HARDWARE)
        self.write("grids.yaml", {**GRIDS, "cells": []})
        with self.assertRaisesRegex(ConfigError, r"grids\.yaml: unknown key 'cells'"):
            self.load()

    def test_bad_values_are_config_errors(self):
        self.assertEqual((self.one().mode.ttft_idle_s, self.one().mode.stall_abort_s), (30, 900.0))
        cfg = self.one(overrides=["mode.ttft_idle_s=8.25", "mode.stall_abort_s=60"])
        self.assertEqual((cfg.mode.ttft_idle_s, cfg.mode.stall_abort_s), (8.25, 60))
        self.one(overrides=["mode.grid=null", "engine.max_running=8", "mode.concurrency=8"])
        self.assertRefusals(
            ({}, "mode.ttft_idle_s=0", r"mode.ttft_idle_s must be in \(0"),
            ({}, "mode.ttft_idle_s=.inf", "mode.ttft_idle_s must be finite"),
            ({}, "mode.stall_abort_s=0", r"mode.stall_abort_s must be in \(0, inf\], got 0"),
            ({}, "mode.stall_abort_s=soon", "mode.stall_abort_s must be a number"),
            ({}, "engine.gpu_util=1.5", r"engine.gpu_util must be in \(0, 1\]"),
            ({}, "mode.duration_s=1e3", "mode.duration_s must be a number, got '1e3'"),
            ({}, "mode.concurrency=x", "mode.concurrency must be a number, got 'x'"),
            ({}, "engine.prefix_caching=disabled", "engine.prefix_caching must be true or false"),
            ({}, "workload.num_sessions=0", "workload.num_sessions must be a positive integer, got 0"),
            ({}, "workload.num_sessions=1.5", "workload.num_sessions must be a positive integer, got 1.5"),
            ({}, "mode.grid=null engine.max_running=4 mode.concurrency=8", "max_running=4 is below mode.concurrency"),
            ({}, "engine.model=123", "engine.model must be a string, got 123"),
            ({}, "workload.salt_run=1", "workload.salt_run must be a string, got 1"),
            ({}, "workload.trace=2026", "workload.trace must be a string"),
            ({}, "workload.trace=t workload.trace_root=1", "workload.trace_root must be a string"),
            ({}, "engine.tp=0", r"engine.tp must be in \[1, inf\], got 0"),
            ({"engine": {"ep": True, "num_experts": 8}}, "engine.tp=0", r"engine.tp must be in \[1, inf\], got 0"),
            ({}, "engine.pp=-1", r"engine.pp must be in \[1, inf\], got -1"),
            ({}, "workload.speed=0", r"workload.speed must be in \(0, inf\], got 0"),
            ({}, "engine.port=70000", r"engine.port must be in \[1, 65535\]"),
            ({}, "mode.timeout=0", r"mode.timeout must be in \(0, inf\]"),
            ({}, "mode.max_kv_fraction=1.5", r"mode.max_kv_fraction must be in \(0, 1\]"),
            ({}, "hardware.provision.quettaserve_commit=1234567", "quettaserve_commit must be a string, got 1234567"),
            ({}, "provenance.engine_commit=0123456", "provenance.engine_commit must be a string, got 42798"),
            ({}, "engine.env.NCCL_IB_DISABLE=null", "engine.env.NCCL_IB_DISABLE cannot be null"),
        )
        self.assertEqual(self.one(overrides=["engine.model='123'"]).engine.model, "123")
        collective = self.one(overrides=["hardware.collective.NCCL_IB_DISABLE=1"]).hardware.collective
        self.assertEqual(collective["NCCL_IB_DISABLE"], "1")

    def test_engine_and_backend_refusals(self):
        self.assertRefusals(
            ({"engine": {"name": "trtllm"}}, "", r"unknown name 'trtllm'; .*vllm.*quettaserve"),
            ({}, "workload.salt=prefix", "unknown salt 'prefix'; use"),
            ({}, "workload.salt=cache_salt engine.name=quettaserve", "engine.name=quettaserve does not take it"),
            ({}, "mode.chunk_usage=true engine.name=quettaserve", "engine.name=quettaserve does not take it"),
            ({}, "engine.name=quettaserve hardware.backend=rocm", "quettaserve runs on CUDA only.*rocm"),
            ({}, "engine.name=sglang hardware.backend=neuron", "sglang runs on CUDA and ROCm only.*neuron"),
            ({}, "mode.grid=toy mode.return_outputs=text hardware.backend=tpu", "hardware.backend=tpu has no CUDA"),
            ({}, "engine.image=lmsysorg/sglang:v0.5.23 hardware.launcher=attach", "engine.image runs only under"),
            ({}, "engine.image=--privileged hardware.launcher=docker", "engine.image '--privileged' starts with '-'"),
            ({}, "engine.model=--host=0.0.0.0", "engine.model '--host=0.0.0.0' starts with '-'"),
            ({}, "hardware.provision.hf_id=-x", "hardware.provision.hf_id '-x' starts with '-'"),
        )
        self.assertEqual(sorted(CHOICES["engine.name"]), sorted(engine_base._ADAPTERS))
        self.one(overrides=["workload.salt=cache_salt", "mode.chunk_usage=true"])
        sets = ["engine.name=sglang", "hardware.backend=rocm", "workload.salt=cache_salt", "mode.chunk_usage=true"]
        cfg = self.one(overrides=sets)
        self.assertEqual((cfg.engine.name, cfg.workload.salt, cfg.mode.chunk_usage), ("sglang", "cache_salt", True))
        self.assertEqual(self.one(overrides=["engine.image=i", "hardware.launcher=docker"]).engine.image, "i")
        self.one({"mode": {"grid": "toy", "return_outputs": "text"}}, ["hardware.backend=cuda"])

    def test_nsys_window(self):
        cfg = self.one(overrides=["engine.instrumentation=nsys", "engine.nsys_start_s=1800"])
        self.assertEqual((cfg.engine.nsys_start_s, cfg.engine.nsys_length_s), (1800, 60.0))
        nsys = "engine.instrumentation=nsys engine.nsys_start_s=0"
        self.assertRefusals(
            ({}, "engine.nsys_start_s=1800", "set engine.instrumentation=nsys"),
            ({}, "engine.instrumentation=nsys engine.nsys_start_s=-1", r"nsys_start_s must be in \[0"),
            ({}, f"{nsys} engine.nsys_length_s=0", "nsys_length_s"),
            ({}, f"{nsys} hardware.launcher=attach", "launcher=local"),
            ({}, f"{nsys} mode.grid=toy", "a grid run has no such clock"),
        )

    def traces(self):
        """A trace root holding a trajectory trace, agent, and a request trace, prefill; returns the root."""
        root = self.root.parent / "store"
        turn = {"messages": [{"role": "user", "content": "x"}], "prompt_tokens": 10, "osl_tokens": 4}
        helpers.publish_trace(root, "agent", [{"session_id": "s", "turns": [turn]}])
        helpers.publish_trace(root, "prefill", [{"prompt_len": 8000, "output_length": 1}], fmt="jsonl")
        return root

    def test_trajectory_trace(self):
        root = self.traces()
        agent = f"workload.trace_root={root} workload.trace=agent"
        cfg = self.one(overrides=agent.split())
        values = (cfg.workload.kind, cfg.mode.exact_output_length, cfg.engine.prefix_caching)
        self.assertEqual(values, ("sessions", True, True))
        self.assertEqual({cfg.origins[p] for p in ("workload.kind", "engine.prefix_caching")}, {"trace"})
        # A request trace replays single requests, with no recorded lengths to keep and no prefix caching asked.
        cfg = self.one(overrides=[f"workload.trace_root={root}", "workload.trace=prefill"])
        values = (cfg.workload.kind, cfg.mode.exact_output_length, cfg.engine.prefix_caching)
        self.assertEqual(values, ("live", False, None))
        self.assertRefusals(
            ({}, f"{agent} mode.exact_output_length=false", "exact_output_length=False contradicts trace agent"),
            ({}, f"{agent} workload.kind=live", "workload.kind=live contradicts trace agent, a trajectory trace"),
            ({}, f"{agent} engine.prefix_caching=false", "prefix_caching=False contradicts trace agent"),
            ({}, "workload.trace=agent", "workload.trace=agent needs workload.trace_root .*QBENCH_TRACE_ROOT"),
            ({}, f"{agent} workload.source=chat-singleturn", "workload.trace and workload.source both name"),
            ({}, f"{agent} mode.grid=toy", "a grid takes its prompts from workload.source"),
            ({}, f"workload.trace_root={root} workload.trace=nobody", "no trace named nobody under"),
        )

    def test_local_trajectory(self):
        workload = {"source": "/tmp/sessions.jsonl", "kind": "sessions", "min_turns": 2, "max_turns": 3}
        run = {"workload": workload, "mode": {"grid": None}}
        cfg = self.one(run)
        self.assertTrue(cfg.engine.prefix_caching)
        self.assertTrue(cfg.mode.exact_output_length)
        with self.assertRaisesRegex(ConfigError, "exact_output_length.*trajectory file"):
            self.one(run, ["mode.exact_output_length=false"])

    def test_named_trace_resolves_once(self):
        root = self.traces()
        cfg = self.one(overrides=["workload.trace=agent"], env={"QBENCH_TRACE_ROOT": str(root)})
        sha = cfg.trace["sha256"]
        self.assertEqual((cfg.workload.trace, cfg.origins["workload.trace"]), (f"agent@{sha}", "trace root"))
        self.assertEqual(
            cfg.trace, self.one(overrides=[f"workload.trace=agent@{sha[:8]}", f"workload.trace_root={root}"]).trace
        )
        # Where the bytes come from shapes nothing the run measured: the sidecar's sha256 pins them.
        here, moved = (
            self.one(overrides=["workload.trace=agent", f"workload.trace_root={r}"]) for r in (root, f"{root}/.")
        )
        self.assertEqual(config_diff(here.to_dict(), moved.to_dict()), [])
        # Nor does how compare reads it: QBENCH_ALLOW_METHOD_MISMATCH from the shell fills compare.*.
        switched = self.one(env={"QBENCH_ALLOW_METHOD_MISMATCH": "1"})
        self.assertEqual(config_diff(self.one().to_dict(), switched.to_dict(), skip=("origins",)), [])
        matrix = {"matrix": {"mode.concurrency": [1, 2]}}
        with mock.patch.object(TraceSource, "resolve", autospec=True, side_effect=TraceSource.resolve) as resolve:
            configs = self.load(matrix, ["workload.trace=agent", f"workload.trace_root={root}"])
        self.assertEqual((resolve.call_count, len(configs), configs[0].trace), (1, 2, configs[1].trace))

    def test_topology_rules(self):
        cuda = {"backend": "cuda", "visible_devices": "4,5"}
        self.assertRefusals(
            ({"engine": {"serving_style": "disagg:2p"}}, "", "unknown serving_style 'disagg:2p'; use aggregated"),
            ({"engine": {"serving_style": "ep0dp2"}}, "", "ep_dp needs >=1 expert-parallel and >=1 data-parallel"),
            ({"engine": {"tp": 2, "pp": 2}, "hardware": cuda}, "", "names 2 GPUs; the engine runs on 4"),
        )
        with self.assertRaisesRegex(ConfigError, "ep=3 does not divide 256 experts"):
            self.load({"engine": {"tp": 3}}, model={"ep": True, "num_experts": 256})
        self.one({"engine": {"tp": 8}}, model={"ep": True, "num_experts": 256})
        self.one({"engine": {"tp": 3}}, model={"ep": True})
        self.assertEqual(self.one({"engine": {"tp": 2}, "hardware": {**cuda, "visible_devices": "1,0"}}).engine.tp, 2)
        # An attached server holds its own GPUs.
        attached = {"engine": {"tp": 2}, "hardware": {**cuda, "visible_devices": "3", "launcher": "attach"}}
        self.assertEqual(self.one(attached).hardware.visible_devices, "3")

    def test_model_facts_required(self):
        with self.assertRaisesRegex(ConfigError, "is not validated yet; pass --allow-unverified"):
            self.load(model={"verified": False})
        self.assertFalse(self.one(model={"verified": False}, overrides=["allow_unverified=true"]).engine.verified)
        for attention in ("mla", "hybrid"):
            with self.subTest(attention), self.assertRaisesRegex(ConfigError, "needs kv_bytes_per_token"):
                self.load(model={"attention": attention})
        self.assertEqual(self.one(model={"attention": "mla", "kv_bytes_per_token": 7}).engine.kv_bytes_per_token, 7)
        with self.assertRaisesRegex(ConfigError, "a grid run needs engine.weights_gib"):
            self.load({"mode": {"grid": "toy"}}, model={"weights_gib": None})
        self.assertIsNone(self.one(model={"weights_gib": None}).engine.weights_gib)

    def test_workload_refusals(self):
        self.assertEqual(self.one({"workload": {"source": "t/run.jsonl"}}).workload.source, "t/run.jsonl")
        self.one({"workload": {"source": "chat-singleturn", "num_requests": 50}})
        burst = {"source": "test", "arrival": "burst:4x8@0.5"}
        self.one({"mode": {"load": "open"}, "workload": {**burst, "num_requests": 32}})
        self.assertRefusals(
            ({"workload": {"source": "random-1k"}}, "", "names a synthetic workload"),
            ({"workload": {"source": "/t/trace.jsonl", "num_requests": 50}}, "", "a shorter source file"),
            ({"workload": {"kind": "sessions", "num_requests": 50}}, "", "workload.num_sessions"),
            ({"workload": {"prompt_mode": "random"}}, "", "unknown prompt_mode 'random'; use distinct, clone"),
            ({"mode": {"goodput_sweep": True, "sla_ttft_ms": 1.0}}, "", "goodput sweep needs"),
            ({"mode": {"goodput_sweep": True}}, "mode.load=open workload.arrival=poisson:2", "goodput sweep needs"),
            ({"mode": {"grid": "toy"}}, "workload.prompt_mode=corpus", "a timing grid runs over HTTP"),
            (
                {"mode": {"load": "open"}, "workload": {**burst, "num_requests": 33}},
                "",
                "covers 32 requests but the trace has 33; raise the burst count or size in workload.arrival",
            ),
        )

    def test_serve_profile(self):
        cfg = self.one({"mode": {"serve_profile": "stress-test"}})
        forced = (cfg.mode.ignore_eos, cfg.engine.prefix_caching, cfg.origins["mode.ignore_eos"])
        self.assertEqual(forced, (True, False, "run"))
        for profile in ("single-turn", "multi-turn"):
            cfg = self.one(overrides=[f"mode.serve_profile={profile}"])
            self.assertEqual((cfg.engine.prefix_caching, cfg.origins["engine.prefix_caching"]), (True, "cli"))
        with self.assertRaisesRegex(ConfigError, "engine.prefix_caching=True contradicts"):
            self.load({"mode": {"serve_profile": "stress-test"}, "engine": {"prefix_caching": True}})

    def test_serve_and_grid_defaults(self):
        serve = self.one({})
        self.assertEqual(
            (serve.engine.settings, serve.engine.gpu_util, serve.engine.prefix_caching), ("stock", None, None)
        )
        grid = self.one({"mode": {"grid": "toy"}})
        self.assertEqual((grid.engine.gpu_util, grid.engine.prefix_caching), (0.9, False))
        self.assertEqual([grid.origins[p] for p in ("engine.gpu_util", "engine.prefix_caching")], ["grid", "grid"])
        self.assertEqual(self.one({"mode": {"grid": "toy"}, "engine": {"gpu_util": 0.8}}).engine.gpu_util, 0.8)
        with self.assertRaisesRegex(ConfigError, "a grid run measures at a set engine.gpu_util; cli set it to null"):
            self.load({"mode": {"grid": "toy"}}, ["engine.gpu_util=null"])

    def test_workload_profile_turns_on_prefix_caching(self):
        cfg = self.one({"workload": {"source": "chat-singleturn"}})
        self.assertEqual((cfg.engine.prefix_caching, cfg.origins["engine.prefix_caching"]), (True, "profile"))
        with self.assertRaisesRegex(ConfigError, "contradicts workload profile chat-singleturn"):
            self.load({"workload": {"source": "chat-singleturn"}}, ["engine.prefix_caching=false"])
        self.assertFalse(
            self.one({"workload": {"source": "chat-singleturn"}, "mode": {"grid": "toy"}}).engine.prefix_caching
        )
        for origin in ("default", "model", "hardware"):
            values = {"workload.source": "chat-singleturn", "mode.grid": None, "engine.prefix_caching": False}
            origins = {"engine.prefix_caching": origin}
            loader._replay_needs(values, origins, None, "w")
            self.assertEqual((values["engine.prefix_caching"], origins["engine.prefix_caching"]), (True, "profile"))

    def test_matched_settings(self):
        matched = dict(
            settings="matched", kv_cache_tokens=65536, max_running=16, prefill_chunk_tokens=2048, prefix_caching=True
        )
        self.assertEqual(self.one({"engine": matched}).engine.kv_cache_tokens, 65536)
        for name in ("kv_cache_tokens", "max_running", "prefill_chunk_tokens", "prefix_caching"):
            with self.subTest(name), self.assertRaisesRegex(ConfigError, f"; set engine.{name}$"):
                self.load({"engine": {k: v for k, v in matched.items() if k != name}})
        for elsewhere in ({"hardware": {"launcher": "attach"}}, {"mode": {"grid": "toy", "return_outputs": "logits"}}):
            with self.subTest(elsewhere), self.assertRaisesRegex(ConfigError, "needs a server qbench launches"):
                self.load({"engine": matched, **elsewhere})
        with self.assertRaisesRegex(ConfigError, "unknown settings 'pinned'; use stock or matched"):
            self.load({"engine": {"settings": "pinned"}})

    def test_open_and_closed_load(self):
        for arrival in ("poisson:5", "ramp:1:10", "burst:4x8@0.5", "trace"):
            self.one({"mode": {"load": "open"}, "workload": {"arrival": arrival}})
        self.one({"workload": {"arrival": "trace"}})
        open_trace = {"mode": {"load": "open"}, "workload": {"kind": "sessions", "arrival": "trace"}}
        self.one({**open_trace, "workload": {**open_trace["workload"], "use_recorded_arrivals": True}})
        self.assertRefusals(
            ({"mode": {"load": "open"}}, "", "open load needs a rate-bearing arrival"),
            ({"workload": {"arrival": "poisson:5"}}, "", "is open-loop offered load"),
            (open_trace, "", "set workload.use_recorded_arrivals=true"),
        )

    def test_malformed_arrival(self):
        specs = ("poisson", "poisson:0", "poisson:inf", "ramp:1", "ramp:-1:5", "steady:3", "uniform", "burst:4x8")
        for spec in specs + ("burst:0x8@0.5", "burst:4x8@nan", "burst:-2x8@0.5"):
            with self.subTest(spec), self.assertRaisesRegex(ConfigError, "arrival"):
                self.load({"mode": {"load": "open"}, "workload": {"arrival": spec}})

    def test_empty_step_points_are_refused(self):
        self.write("grids.yaml", {**GRIDS, "step_points": []})
        with self.assertRaisesRegex(ConfigError, "step_points needs at least two distinct values"):
            self.load()

    def test_grid_cells_over_maxlen_are_kept_and_flagged(self):
        cfg = self.one({"mode": {"grid": "toy"}})
        self.assertEqual(cfg.grid.cells, ((100, 1), (1024, 8), (4000, 1)))
        self.assertEqual(cfg.grid.step_points, (60, 230, 400))
        self.assertEqual(cfg.grid.cells_over_maxlen, ((4000, 1),))
        self.assertIsNone(self.one().grid)
        with self.assertRaisesRegex(ConfigError, "unknown grid 'nope'"):
            self.load({"mode": {"grid": "nope"}})

    def test_matrix_expands_cartesian_product_with_suffixed_names(self):
        configs = self.load({"matrix": {"engine.tp": [1, 2], "mode.concurrency": [4, 8]}})
        got = [(c.run_name, c.engine.tp, c.mode.concurrency) for c in configs]
        self.assertEqual(
            got,
            [
                ("r-tp1-concurrency4", 1, 4),
                ("r-tp1-concurrency8", 1, 8),
                ("r-tp2-concurrency4", 2, 4),
                ("r-tp2-concurrency8", 2, 8),
            ],
        )
        self.assertEqual(configs[0].origins["engine.tp"], "run")
        configs = self.load({"matrix": {"engine.model": ["/w/llama", "../x"]}})
        self.assertEqual([c.run_name for c in configs], ["r-model_w_llama", "r-model.._x"])

    def test_matrix_points_with_one_run_name_are_refused(self):
        with self.assertRaisesRegex(ConfigError, "points share run_name"):
            self.load({"matrix": {"engine.tp": [1, 1]}})
        with self.assertRaisesRegex(ConfigError, "hardware.world must be a number, got '8'"):
            self.load({"matrix": {"engine.port": [1], "mode.load": ["closed"], "hardware.world": [8, "8"]}})

    def test_joined_matrix_axis(self):
        matrix = {"mode.concurrency+engine.extra.vllm.max_num_seqs": [[8, 64], [32, 256]], "engine.tp": [1, 2]}

        def points(*sets):
            return [
                (c.run_name, c.mode.concurrency, c.engine.extra["vllm"]["max_num_seqs"], c.engine.tp)
                for c in self.load({"matrix": matrix}, sets)
            ]

        self.assertEqual(
            points(),
            [
                ("r-tp1-concurrency8-max_num_seqs64", 8, 64, 1),
                ("r-tp1-concurrency32-max_num_seqs256", 32, 256, 1),
                ("r-tp2-concurrency8-max_num_seqs64", 8, 64, 2),
                ("r-tp2-concurrency32-max_num_seqs256", 32, 256, 2),
            ],
        )
        chosen = points("mode.concurrency+engine.extra.vllm.max_num_seqs=[[32, 256]]", "engine.tp=2")
        self.assertEqual(chosen, [("r-tp2-concurrency32-max_num_seqs256", 32, 256, 2)])
        for bad in ([[8]], [8, 32]):
            with self.subTest(bad), self.assertRaisesRegex(ConfigError, "lists 2 values, one per path"):
                self.load({"matrix": {"mode.concurrency+engine.tp": bad}})
        with self.assertRaisesRegex(ConfigError, "matrix: unknown key 'engine.tpp'"):
            self.load({"matrix": {"mode.concurrency+engine.tpp": [[8, 1]]}})
        # A path that is no axis keeps its meaning: it overrides every point.
        got = [(c.run_name, c.mode.warmup) for c in self.load({"matrix": {"engine.tp": [1, 2]}}, ["mode.warmup=5"])]
        self.assertEqual(got, [("r-tp1", 5), ("r-tp2", 5)])

    def test_matrix_point_beats_env(self):
        matrix = {"matrix": {"mode.concurrency+engine.gpu_util": [[4, 0.8]]}}
        for sets, util in (([], 0.8), (["mode.concurrency+engine.gpu_util=[[4, 0.85]]"], 0.85)):
            (cfg,) = self.load(matrix, sets, {"GPU_UTIL": "0.7"})
            self.assertEqual((cfg.run_name, cfg.engine.gpu_util), (f"r-concurrency4-gpu_util{util}", util))
        for sets in (["mode.concurrency=16"], ["mode.concurrency+engine.gpu_util=[[4, 0.8]]", "mode.concurrency=16"]):
            (cfg,) = self.load(matrix, sets)
            self.assertEqual((cfg.run_name, cfg.mode.concurrency), ("r-concurrency16-gpu_util0.8", 16))
        with self.assertRaisesRegex(ConfigError, "--set engine.extra.vllm overlaps matrix axis"):
            self.load({"matrix": {"engine.extra.vllm.max_num_seqs": [64]}}, ["engine.extra.vllm={enforce_eager: true}"])

    def test_one_engine_flag_is_set_inside_its_extra_block(self):
        run = {"engine": {"extra": {"vllm": {"language_model_only": True, "max_num_seqs": 8}}}}
        cfg = self.one(run, ["engine.extra.vllm.max_num_seqs=64", "engine.extra.vllm.served_model_name=m"])
        self.assertEqual(
            cfg.engine.extra["vllm"], {"language_model_only": True, "max_num_seqs": 64, "served_model_name": "m"}
        )
        self.assertEqual(cfg.origins["engine.extra.vllm.max_num_seqs"], "cli")
        # A whole block from a higher layer replaces a flag a lower layer set.
        cfg = self.one(
            {"engine": {"extra": {"vllm": {"max_num_seqs": 64}}}}, ["engine.extra.vllm={enforce_eager: true}"]
        )
        self.assertEqual(cfg.engine.extra["vllm"], {"enforce_eager": True})
        with self.assertRaisesRegex(ConfigError, "unknown key 'engine.extra.vllm.a.b'"):
            self.load(overrides=["engine.extra.vllm.a.b=1"])
        with self.assertRaisesRegex(ConfigError, "engine.extra.vllm is not a mapping"):
            self.load({"engine": {"extra": {"vllm": "x"}}}, ["engine.extra.vllm.max_num_seqs=64"])

    def test_set_merges_into_extra_axis(self):
        run = {"matrix": {"engine.extra.vllm": [{"swap_space": 1, "n": n} for n in (2, 4)]}}
        for n, cfg in zip((2, 4), self.load(run, ["engine.extra.vllm.swap_space=8"]), strict=True):
            self.assertEqual(cfg.engine.extra["vllm"], {"swap_space": 8, "n": n})
            self.assertIn("swap_space___8", cfg.run_name)

    def test_set_parses_scalars_the_yaml_way(self):
        self.assertEqual(parse_set("engine.tp=2"), ("engine.tp", 2))
        self.assertEqual(parse_set("engine.gpu_util=0.85"), ("engine.gpu_util", 0.85))
        self.assertEqual(parse_set("engine.ep=true"), ("engine.ep", True))
        self.assertEqual(parse_set("engine.quant=null"), ("engine.quant", None))
        self.assertEqual(parse_set("engine.serving_style=disagg:1p1d"), ("engine.serving_style", "disagg:1p1d"))
        with self.assertRaisesRegex(ConfigError, "expected key=value"):
            parse_set("engine.tp")

    def test_cli_can_clear_a_string_map_entry(self):
        for path in ("hardware.collective.NCCL_ALGO", "hardware.provision.py", "provenance.engine_sha", "engine.env.X"):
            with self.subTest(path):
                cfg = self.one(overrides=[f"{path}="]).to_dict()
                for key in path.split("."):
                    cfg = cfg[key]
                self.assertEqual(cfg, "")
                with self.assertRaises(ConfigError):
                    self.load(overrides=[f"{path}=null"])

    def test_invalid_yaml(self):
        with self.assertRaisesRegex(ConfigError, r"--set 'engine.env=\{A: \[\}': not valid yaml: .*line 1, column 6"):
            parse_set("engine.env={A: [}")
        run = self.root / "runs" / "r.yaml"
        run.parent.mkdir()
        run.write_text("model: toy\nengine: {tp: [\n")
        with self.assertRaisesRegex(ConfigError, r"r\.yaml: not valid yaml: .*line 3, column 1"):
            load(run, env={})

    def test_non_mapping_section(self):
        self.assertRefusals(
            ({"mode": "serve"}, "", "r.yaml: mode must be a mapping, got 'serve'"),
            ({"engine": ["tp"]}, "", r"r.yaml: engine must be a mapping, got \['tp'\]"),
            ({"matrix": ["engine.tp"]}, "", r"r.yaml: matrix must be a mapping, got \['engine.tp'\]"),
        )

    def test_every_stock_run_yaml_loads(self):
        # The xval yaml names a trace; this resolver stands in for its trace root.
        sidecar = helpers.trace_sidecar("terminalbench89", helpers.trace_bytes(helpers.agent_sessions()))
        refused = {"qwen": "attention=hybrid needs kv_bytes_per_token"}
        for path in sorted((Path(__file__).resolve().parents[2] / "configs" / "runs").glob("*.yaml")):
            with self.subTest(path.stem), mock.patch("shutil.which", return_value=None):
                if path.stem in refused:
                    with self.assertRaisesRegex(ConfigError, refused[path.stem]):
                        load(path, ["allow_unverified=true"], env={})
                    continue
                self.assertTrue(load(path, ["allow_unverified=true"], env={}, resolve=lambda *_: dict(sidecar)))

    def test_run_name_rules(self):
        cfg = self.one(overrides=["run_name=a.b_c-1"])
        self.assertEqual((cfg.run_name, cfg.origins["run_name"]), ("a.b_c-1", "cli"))
        self.assertEqual(self.one(overrides=[f"run_name={'x' * 200}"]).run_name, "x" * 200)
        for name in ("..", "/tmp/x", "a/../..", "probes", "Probes", "", "-x", ".hidden", "a b", "trailing.", "x" * 201):
            with self.subTest(name=name), self.assertRaisesRegex(ConfigError, "run_name"):
                self.load(overrides=[f"run_name={name}"])
        with self.assertRaisesRegex(ConfigError, "run_name"):
            self.write("runs/probes.yaml", {"model": "toy"})
            load(self.root / "runs" / "probes.yaml", env={"QBENCH_LINK_PROFILE": "pcie"})

    def test_dump_lists_every_leaf_with_origin(self):
        text = self.one({"engine": {"tp": 2}}).dump()
        self.assertIn("engine.tp = 2  (run)", text)
        self.assertIn("hardware.collective.NCCL_ALGO = 'ring'  (hardware)", text)
        self.assertNotIn("(", self.one().dump(origins=False))


if __name__ == "__main__":
    unittest.main()
