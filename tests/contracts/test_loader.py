"""The rules config/loader.py enforces at load, one test each."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from quettabench.config import loader
from quettabench.config.loader import ConfigError, load, parse_set
from quettabench.config.schema import CHOICES, config_diff
from quettabench.engines import base as engine_base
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
    def test_cpu_server_ignores_inherited_gpu_count_while_cuda_refuses(self):
        config = Path(__file__).resolve().parents[2] / "configs/runs/llama.yaml"
        env = {"CUDA_VISIBLE_DEVICES": "0"}
        point = ["engine.tp=2", "mode.grid=null"]
        (cfg,) = load(config, [*point, "hardware.backend=cpu"], env=env)
        self.assertEqual(cfg.engine.tp, 2)
        with self.assertRaisesRegex(ConfigError, "names 1 GPUs"):
            load(config, [*point, "hardware.backend=cuda"], env=env)

    def test_ttft_activity_idle_label_takes_a_positive_finite_cutoff(self):
        self.assertEqual(self.one({}, []).mode.ttft_idle_s, 30)
        self.assertEqual(self.one({}, ["mode.ttft_idle_s=8.25"]).mode.ttft_idle_s, 8.25)
        for value in ("0", "-1", "false", ".nan", ".inf", "bad"):
            with self.subTest(value), self.assertRaisesRegex(ConfigError, "mode.ttft_idle_s"):
                self.one({}, [f"mode.ttft_idle_s={value}"])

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

    def test_visible_devices_is_a_string_even_when_yaml_reads_a_number(self):
        self.assertEqual(self.one(overrides=["hardware.visible_devices=0"]).hardware.visible_devices, "0")
        self.assertEqual(self.one({"hardware": {"visible_devices": 3}}).hardware.visible_devices, "3")
        self.assertIsNone(self.one().hardware.visible_devices)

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
        pins = {
            "NCCL_P2P_LEVEL": ("SYS", "NVL"),
            "NCCL_IB_DISABLE": ("1", "0"),
            "NCCL_SOCKET_IFNAME": ("", "eth0"),
            "LLMSRV_NO_NVLS": ("1", "0"),
            "LLMSRV_TWOSHOT_MIN_BYTES": ("0", "65536"),
        }
        self.write(
            "hardware/pcie.yaml",
            {**HARDWARE, "collective": {**HARDWARE["collective"], **{k: yaml_v for k, (yaml_v, _) in pins.items()}}},
        )
        for key, (yaml_value, caller) in pins.items():
            with self.subTest(key):
                self.assertEqual(self.one().hardware.collective[key], yaml_value)
                cfg = self.one(env={key: caller})
                self.assertEqual(cfg.hardware.collective[key], caller)
                self.assertEqual(cfg.origins[f"hardware.collective.{key}"], "env")

    def test_a_capture_window_needs_an_nsys_capture_qbench_starts_on_a_serve_run(self):
        cfg = self.one(overrides=["engine.instrumentation=nsys", "engine.nsys_start_s=1800"])
        self.assertEqual((cfg.engine.nsys_start_s, cfg.engine.nsys_length_s), (1800, 60.0))
        for sets, refusal in (
            (["engine.nsys_start_s=1800"], "set engine.instrumentation=nsys"),
            (["engine.instrumentation=nsys", "engine.nsys_start_s=-1"], r"nsys_start_s must be in \[0"),
            (["engine.instrumentation=nsys", "engine.nsys_start_s=0", "engine.nsys_length_s=0"], "nsys_length_s"),
            (["engine.instrumentation=nsys", "engine.nsys_start_s=0", "hardware.launcher=attach"], "launcher=local"),
            (["engine.instrumentation=nsys", "engine.nsys_start_s=0", "mode.grid=toy"], "a grid run has no such clock"),
        ):
            with self.subTest(sets=sets), self.assertRaisesRegex(ConfigError, refusal):
                self.one(overrides=sets)

    def test_an_image_is_refused_unless_the_server_runs_in_docker(self):
        image = "engine.image=lmsysorg/sglang:v0.5.23"
        self.assertEqual(
            self.one(overrides=[image, "hardware.launcher=docker"]).engine.image, "lmsysorg/sglang:v0.5.23"
        )
        for launcher in ("local", "attach"):
            with self.subTest(launcher), self.assertRaisesRegex(ConfigError, "engine.image runs only under"):
                self.one(overrides=[image, f"hardware.launcher={launcher}"])

    def test_link_profile_picks_the_hardware_yaml(self):
        cfg = self.one(env={"QBENCH_LINK_PROFILE": "nvlink"})
        self.assertEqual(cfg.hardware.collective, {"NCCL_ALGO": ""})

    def test_auto_link_profile_detects_like_captured_config(self):
        path = self.write("runs/r.yaml", {"model": "toy"})
        with mock.patch("shutil.which", return_value=None):
            cfg = load(path, env={})[0]
        self.assertEqual((cfg.hardware.backend, cfg.hardware.link_profile), ("cpu", "nvlink"))

    def test_unknown_key_names_file_and_key(self):
        cases = [
            ("runs/r.yaml", lambda: self.load({"engine": {"tpp": 2}}), "engine.tpp"),
            ("runs/r.yaml", lambda: self.load({"engines": {}}), "engines"),
            ("models/toy.yaml", lambda: self.load(model={"maxlen": 1}), "maxlen"),
            ("models/toy.yaml", lambda: self.load(model={"quettaserve": {"ok": "x"}}), "ok"),
            ("models/toy.yaml", lambda: self.load(model={"compare": {"x": 1}}), "compare.x"),
            (
                "runs/r.yaml",
                lambda: self.load({"hardware": {"collective": {"NCCL_X": 1}}}),
                "hardware.collective.NCCL_X",
            ),
        ]
        for rel, call, key in cases:
            with self.subTest(key=key), self.assertRaises(ConfigError) as ctx:
                call()
            self.assertIn(rel, str(ctx.exception))
            self.assertIn(repr(key), str(ctx.exception))

    def test_unknown_key_in_hardware_and_grids_yaml(self):
        self.write("hardware/pcie.yaml", {**HARDWARE, "nics": 2})
        with self.assertRaisesRegex(ConfigError, r"pcie\.yaml: unknown key 'nics'"):
            self.load()
        self.write("hardware/pcie.yaml", HARDWARE)
        self.write("grids.yaml", {**GRIDS, "cells": []})
        with self.assertRaisesRegex(ConfigError, r"grids\.yaml: unknown key 'cells'"):
            self.load()

    def test_cache_salt_is_refused_on_an_engine_that_does_not_take_it(self):
        with self.assertRaisesRegex(ConfigError, "engine.name=quettaserve does not take it"):
            self.load(overrides=["workload.salt=cache_salt", "engine.name=quettaserve"])
        self.assertEqual(self.one(overrides=["workload.salt=cache_salt"]).workload.salt, "cache_salt")
        sglang = self.one(overrides=["workload.salt=cache_salt", "engine.name=sglang"])
        self.assertEqual((sglang.engine.name, sglang.workload.salt), ("sglang", "cache_salt"))
        with self.assertRaisesRegex(ConfigError, "unknown salt 'prefix'; use"):
            self.load(overrides=["workload.salt=prefix"])

    def traces(self):
        """A trace root holding a trajectory trace, agent, and a request trace, prefill; returns the root."""
        root = self.root.parent / "store"
        turn = {"messages": [{"role": "user", "content": "x"}], "prompt_tokens": 10, "osl_tokens": 4}
        helpers.publish_trace(root, "agent", [{"session_id": "s", "turns": [turn]}])
        helpers.publish_trace(root, "prefill", [{"prompt_len": 8000, "output_length": 1}], fmt="jsonl")
        return root

    def test_a_trajectory_trace_replays_as_sessions_with_its_recorded_lengths_and_prefix_caching(self):
        root = self.traces()
        agent = [f"workload.trace_root={root}", "workload.trace=agent"]
        cfg = self.one(overrides=agent)
        values = (cfg.workload.kind, cfg.mode.exact_output_length, cfg.engine.prefix_caching)
        self.assertEqual(values, ("sessions", True, True))
        self.assertEqual({cfg.origins[p] for p in ("workload.kind", "engine.prefix_caching")}, {"trace"})
        with self.assertRaisesRegex(ConfigError, "exact_output_length=False contradicts trace agent, whose turns"):
            self.load(overrides=[*agent, "mode.exact_output_length=false"])
        with self.assertRaisesRegex(ConfigError, "workload.kind=live contradicts trace agent, a trajectory trace"):
            self.load(overrides=[*agent, "workload.kind=live"])
        with self.assertRaisesRegex(ConfigError, "prefix_caching=False contradicts trace agent, which requires"):
            self.load(overrides=[*agent, "engine.prefix_caching=false"])
        # A request trace replays single requests, with no recorded lengths to keep and no prefix caching asked.
        cfg = self.one(overrides=[f"workload.trace_root={root}", "workload.trace=prefill"])
        self.assertEqual(
            (cfg.workload.kind, cfg.mode.exact_output_length, cfg.engine.prefix_caching), ("live", False, None)
        )

    def test_a_named_trace_is_pinned_to_the_version_it_resolves(self):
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

    def test_a_named_trace_needs_a_root_and_replaces_source(self):
        root = self.traces()
        with self.assertRaisesRegex(ConfigError, "workload.trace=agent needs workload.trace_root .*QBENCH_TRACE_ROOT"):
            self.load(overrides=["workload.trace=agent"])
        both = ["workload.trace=agent", f"workload.trace_root={root}", "workload.source=chat-singleturn"]
        with self.assertRaisesRegex(ConfigError, "workload.trace and workload.source both name what to replay"):
            self.load(overrides=both)
        with self.assertRaisesRegex(ConfigError, "a grid takes its prompts from workload.source"):
            self.load(overrides=["workload.trace=agent", f"workload.trace_root={root}", "mode.grid=toy"])
        with self.assertRaisesRegex(ConfigError, "no trace named nobody under"):
            self.load(overrides=["workload.trace=nobody", f"workload.trace_root={root}"])

    def test_chunk_usage_is_refused_on_an_engine_that_does_not_take_it(self):
        with self.assertRaisesRegex(ConfigError, "engine.name=quettaserve does not take it"):
            self.load(overrides=["mode.chunk_usage=true", "engine.name=quettaserve"])
        self.assertTrue(self.one(overrides=["mode.chunk_usage=true"]).mode.chunk_usage)
        self.assertTrue(self.one(overrides=["mode.chunk_usage=true", "engine.name=sglang"]).mode.chunk_usage)

    def test_unknown_set_key(self):
        with self.assertRaisesRegex(ConfigError, r"--set: unknown key 'engine.tensor_parallel'"):
            self.load(overrides=["engine.tensor_parallel=2"])

    def test_malformed_serving_style_keeps_parse_serving_style_message(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load({"engine": {"serving_style": "disagg:2p"}})
        self.assertEqual(
            str(ctx.exception),
            "unknown serving_style 'disagg:2p'; use aggregated, disagg:<P>p<D>d, afd:<A>a<F>f, or ep<N>dp<M>",
        )

    def test_zero_ep_or_dp_degree_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "ep_dp needs >=1 expert-parallel and >=1 data-parallel: 'ep0dp2'"):
            self.load({"engine": {"serving_style": "ep0dp2"}})

    def test_ep_degree_must_divide_known_expert_count(self):
        with self.assertRaisesRegex(ConfigError, "ep=3 does not divide 256 experts"):
            self.load({"engine": {"tp": 3}}, model={"ep": True, "num_experts": 256})
        self.one({"engine": {"tp": 8}}, model={"ep": True, "num_experts": 256})
        self.one({"engine": {"tp": 3}}, model={"ep": True})

    def test_unverified_needs_allow_unverified(self):
        with self.assertRaisesRegex(ConfigError, "is not validated yet; pass --allow-unverified"):
            self.load(model={"verified": False})
        cfg = self.one(model={"verified": False}, overrides=["allow_unverified=true"])
        self.assertFalse(cfg.engine.verified)

    def test_mla_and_hybrid_need_kv_bytes_per_token(self):
        for attention in ("mla", "hybrid"):
            with self.subTest(attention), self.assertRaisesRegex(ConfigError, "needs kv_bytes_per_token"):
                self.load(model={"attention": attention})
        self.assertEqual(
            self.one(model={"attention": "mla", "kv_bytes_per_token": 24768}).engine.kv_bytes_per_token, 24768
        )

    def test_bad_enum_value(self):
        with self.assertRaisesRegex(ConfigError, "unknown prompt_mode 'random'; use distinct, clone, corpus or trace"):
            self.load(env={"PROMPT_MODE": "random"})

    def test_synthetic_workload_source_is_refused(self):
        self.assertEqual(
            self.one({"workload": {"source": "random-traces/run.jsonl"}}).workload.source, "random-traces/run.jsonl"
        )
        for source in ("random-1k", "synthetic"):
            with self.subTest(source), self.assertRaisesRegex(ConfigError, "names a synthetic workload"):
                self.load(run={"workload": {"source": source}})

    def test_stress_test_forces_ignore_eos_and_no_prefix_caching(self):
        cfg = self.one({"mode": {"serve_profile": "stress-test"}})
        self.assertTrue(cfg.mode.ignore_eos)
        self.assertFalse(cfg.engine.prefix_caching)
        self.assertEqual(cfg.origins["mode.ignore_eos"], "run")

    def test_single_and_multi_turn_force_prefix_caching(self):
        for profile in ("single-turn", "multi-turn"):
            with self.subTest(profile):
                cfg = self.one(overrides=[f"mode.serve_profile={profile}"])
                self.assertTrue(cfg.engine.prefix_caching)
                self.assertEqual(cfg.origins["engine.prefix_caching"], "cli")

    def test_explicit_setting_against_serve_profile_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "engine.prefix_caching=True contradicts"):
            self.load({"mode": {"serve_profile": "stress-test"}, "engine": {"prefix_caching": True}})

    def test_a_serve_run_leaves_memory_and_prefix_caching_to_the_engine_and_a_grid_keeps_its_own(self):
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

    def test_matched_settings_need_every_pinned_value_and_a_server_qbench_launches(self):
        matched = {
            "settings": "matched",
            "kv_cache_tokens": 65536,
            "max_running": 16,
            "prefill_chunk_tokens": 2048,
            "prefix_caching": True,
        }
        self.assertEqual(self.one({"engine": matched}).engine.kv_cache_tokens, 65536)
        for name in ("kv_cache_tokens", "max_running", "prefill_chunk_tokens", "prefix_caching"):
            with self.subTest(name), self.assertRaisesRegex(ConfigError, f"; set engine.{name}$"):
                self.load({"engine": {k: v for k, v in matched.items() if k != name}})
        for elsewhere in ({"hardware": {"launcher": "attach"}}, {"mode": {"grid": "toy", "return_outputs": "logits"}}):
            with self.subTest(elsewhere), self.assertRaisesRegex(ConfigError, "needs a server qbench launches"):
                self.load({"engine": matched, **elsewhere})
        with self.assertRaisesRegex(ConfigError, "unknown settings 'pinned'; use stock or matched"):
            self.load({"engine": {"settings": "pinned"}})

    def test_a_memory_fraction_is_over_0_and_at_most_1(self):
        for value in (0, 1.5):
            with self.subTest(value), self.assertRaisesRegex(ConfigError, r"engine.gpu_util must be in \(0, 1\]"):
                self.load({}, [f"engine.gpu_util={value}"])

    def test_only_a_true_third_range_value_leaves_the_low_bound_out(self):
        for flag in (False, None, 0):
            with self.subTest(flag), mock.patch.dict(loader.RANGES, {"mode.warmup": (0, None, flag)}):
                self.assertEqual(self.one(overrides=["mode.warmup=0"]).mode.warmup, 0)
        with mock.patch.dict(loader.RANGES, {"mode.warmup": (0, None, True)}):
            with self.assertRaisesRegex(ConfigError, r"mode.warmup must be in \(0, inf\]"):
                self.load({}, ["mode.warmup=0"])

    def test_pinned_gpus_too_few_for_the_engine_are_refused_at_load(self):
        with self.assertRaisesRegex(ConfigError, r"visible_devices=3 names 1 GPUs; the engine runs on 2"):
            self.load({"engine": {"tp": 2}, "hardware": {"backend": "cuda", "visible_devices": "3"}})
        with self.assertRaisesRegex(ConfigError, "names 2 GPUs; the engine runs on 4"):
            self.load({"engine": {"tp": 2, "pp": 2}, "hardware": {"backend": "cuda", "visible_devices": "4,5"}})
        self.assertEqual(
            self.one({"engine": {"tp": 2}, "hardware": {"backend": "cuda", "visible_devices": "1,0"}}).engine.tp, 2
        )
        # An attached server holds its own GPUs.
        attached = {"engine": {"tp": 2}, "hardware": {"backend": "cuda", "visible_devices": "3", "launcher": "attach"}}
        self.assertEqual(self.one(attached).hardware.visible_devices, "3")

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

    def test_open_loop_needs_rate_arrival_and_closed_loop_forbids_it(self):
        with self.assertRaisesRegex(ConfigError, "open load needs a rate-bearing arrival"):
            self.load({"mode": {"load": "open"}})
        with self.assertRaisesRegex(ConfigError, "is open-loop offered load"):
            self.load({"workload": {"arrival": "poisson:5"}})
        for arrival in ("poisson:5", "ramp:1:10", "burst:4x8@0.5", "trace"):
            self.one({"mode": {"load": "open"}, "workload": {"arrival": arrival}})
        self.one({"workload": {"arrival": "trace"}})

    def test_open_loop_sessions_need_recorded_arrivals_for_trace(self):
        open_trace = {"mode": {"load": "open"}, "workload": {"kind": "sessions", "arrival": "trace"}}
        with self.assertRaisesRegex(ConfigError, "set workload.use_recorded_arrivals=true"):
            self.load(open_trace)
        open_trace["workload"]["use_recorded_arrivals"] = True
        self.one(open_trace)

    def test_num_requests_is_refused_where_it_sizes_nothing(self):
        for workload, use in (
            ({"source": "/t/trace.jsonl"}, "a shorter source file"),
            ({"kind": "sessions", "source": "chat-multiturn-short"}, "workload.num_sessions"),
        ):
            with self.subTest(use=use), self.assertRaisesRegex(ConfigError, use):
                self.load({"workload": {**workload, "num_requests": 50}})
        self.one({"workload": {"source": "chat-singleturn", "num_requests": 50}})

    def test_num_sessions_must_be_a_positive_integer(self):
        for bad in (0, -2, 1.5, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ConfigError, "workload.num_sessions must be"):
                self.load({"workload": {"kind": "sessions", "num_sessions": bad}})
        self.one({"workload": {"kind": "sessions", "num_sessions": 3}})

    def test_malformed_arrival(self):
        for spec in (
            "poisson",
            "poisson:0",
            "ramp:1",
            "burst:4x8",
            "steady:3",
            "uniform",
            "poisson:nan",
            "poisson:inf",
            "ramp:-1:5",
            "burst:0x8@0.5",
            "burst:4x0@0.5",
            "burst:4x8@-1",
            "burst:4x8@nan",
            "burst:-2x8@0.5",
        ):
            with self.subTest(spec), self.assertRaisesRegex(ConfigError, "arrival"):
                self.load({"mode": {"load": "open"}, "workload": {"arrival": spec}})

    def test_a_burst_must_cover_the_drawn_requests(self):
        run = {"mode": {"load": "open"}, "workload": {"source": "test", "arrival": "burst:4x8@0.5", "num_requests": 33}}
        with self.assertRaisesRegex(
            ConfigError, "covers 32 requests but the trace has 33; raise the burst count or size in workload.arrival"
        ):
            self.load(run)
        self.one({**run, "workload": {**run["workload"], "num_requests": 32}})

    def test_bad_values_are_config_errors(self):
        with self.assertRaisesRegex(ConfigError, "mode.concurrency must be a number, got 'x'"):
            self.load(overrides=["mode.concurrency=x"])
        for run in (
            {"mode": {"goodput_sweep": True, "sla_ttft_ms": 1.0}},
            {"mode": {"goodput_sweep": True, "load": "open"}, "workload": {"arrival": "poisson:2"}},
        ):
            with self.subTest(run), self.assertRaisesRegex(ConfigError, "goodput sweep needs"):
                self.load(run)
        with self.assertRaisesRegex(ConfigError, "a timing grid runs over HTTP with no tokenizer"):
            self.load({"mode": {"grid": "toy"}, "workload": {"prompt_mode": "corpus"}})
        for backend in ("rocm", "tpu", "neuron"):
            with self.subTest(backend), self.assertRaisesRegex(ConfigError, f"hardware.backend={backend} has no CUDA"):
                self.load(
                    {"mode": {"grid": "toy", "return_outputs": "text"}},
                    [f"hardware.backend={backend}", "engine.dtype=bfloat16"],
                )
        self.one({"mode": {"grid": "toy", "return_outputs": "text"}}, ["hardware.backend=cuda"])

    def test_quettaserve_is_cuda_only(self):
        for backend in ("rocm", "tpu", "neuron"):
            with (
                self.subTest(backend),
                self.assertRaisesRegex(ConfigError, f"quettaserve runs on CUDA only.*{backend}"),
            ):
                self.load(overrides=["engine.name=quettaserve", f"hardware.backend={backend}", "engine.dtype=bfloat16"])

    def test_sglang_runs_on_cuda_and_rocm_only(self):
        for backend in ("tpu", "neuron"):
            with (
                self.subTest(backend),
                self.assertRaisesRegex(ConfigError, f"sglang runs on CUDA and ROCm only.*{backend}"),
            ):
                self.load(overrides=["engine.name=sglang", f"hardware.backend={backend}", "engine.dtype=bfloat16"])
        for backend in ("cuda", "rocm"):
            self.assertEqual(
                self.one(overrides=["engine.name=sglang", f"hardware.backend={backend}"]).engine.name, "sglang"
            )

    def test_empty_step_points_are_refused(self):
        self.write("grids.yaml", {**GRIDS, "step_points": []})
        with self.assertRaisesRegex(ConfigError, "step_points needs at least two distinct values"):
            self.load()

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

    def test_matrix_points_with_one_run_name_are_refused(self):
        with self.assertRaisesRegex(ConfigError, "points share run_name"):
            self.load({"matrix": {"engine.tp": [1, 1]}})
        with self.assertRaisesRegex(ConfigError, "hardware.world must be a number, got '8'"):
            self.load({"matrix": {"engine.port": [1], "mode.load": ["closed"], "hardware.world": [8, "8"]}})

    def test_a_value_of_the_wrong_type_is_refused_at_load(self):
        for item, message in (
            ("mode.duration_s=1e3", "mode.duration_s must be a number, got '1e3'"),
            ("engine.prefix_caching=disabled", "engine.prefix_caching must be true or false"),
            ("engine.tp=two", "engine.tp must be a number"),
            ("engine.kv_cache_tokens=64k", "engine.kv_cache_tokens must be a number"),
        ):
            with self.subTest(item), self.assertRaisesRegex(ConfigError, message):
                self.one({}, [item])

    def test_the_stall_limit_is_seconds_over_zero(self):
        self.assertEqual(self.one({}, []).mode.stall_abort_s, 900.0)
        self.assertEqual(self.one({}, ["mode.stall_abort_s=60"]).mode.stall_abort_s, 60)
        for value, why in (
            ("0", r"in \(0, inf\], got 0"),
            ("-5", r"in \(0, inf\]"),
            ("null", "a number"),
            ("soon", "a number"),
        ):
            with self.subTest(value), self.assertRaisesRegex(ConfigError, f"mode.stall_abort_s must be {why}"):
                self.one({}, [f"mode.stall_abort_s={value}"])

    def test_a_server_cap_below_the_agents_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "max_running=4 is below mode.concurrency=8"):
            self.one({}, ["mode.grid=null", "engine.max_running=4", "mode.concurrency=8"])
        self.one({}, ["mode.grid=null", "engine.max_running=8", "mode.concurrency=8"])

    def test_one_engine_flag_is_set_inside_its_extra_block(self):
        run = {"engine": {"extra": {"vllm": {"language_model_only": True, "max_num_seqs": 8}}}}
        cfg = self.one(run, ["engine.extra.vllm.max_num_seqs=64", "engine.extra.vllm.served_model_name=m"])
        self.assertEqual(
            cfg.engine.extra["vllm"], {"language_model_only": True, "max_num_seqs": 64, "served_model_name": "m"}
        )
        self.assertEqual(cfg.origins["engine.extra.vllm.max_num_seqs"], "cli")
        # A whole block from a higher layer replaces a flag a lower layer set.
        cfg = self.one(
            {"matrix": {"engine.extra.vllm.max_num_seqs": [64]}}, ["engine.extra.vllm={enforce_eager: true}"]
        )
        self.assertEqual(cfg.engine.extra["vllm"], {"enforce_eager": True})
        with self.assertRaisesRegex(ConfigError, "unknown key 'engine.extra.vllm.a.b'"):
            self.load(overrides=["engine.extra.vllm.a.b=1"])
        with self.assertRaisesRegex(ConfigError, "engine.extra.vllm is not a mapping"):
            self.load({"engine": {"extra": {"vllm": "x"}}}, ["engine.extra.vllm.max_num_seqs=64"])

    def test_a_matrix_axis_of_joined_paths_moves_them_together(self):
        matrix = {"mode.concurrency+engine.extra.vllm.max_num_seqs": [[8, 64], [32, 256]], "engine.tp": [1, 2]}
        got = [
            (c.run_name, c.mode.concurrency, c.engine.extra["vllm"]["max_num_seqs"], c.engine.tp)
            for c in self.load({"matrix": matrix})
        ]
        self.assertEqual(
            got,
            [
                ("r-tp1-concurrency8-max_num_seqs64", 8, 64, 1),
                ("r-tp1-concurrency32-max_num_seqs256", 32, 256, 1),
                ("r-tp2-concurrency8-max_num_seqs64", 8, 64, 2),
                ("r-tp2-concurrency32-max_num_seqs256", 32, 256, 2),
            ],
        )
        for bad in ([[8]], [8, 32], [[8, 1, 2]]):
            with self.subTest(bad), self.assertRaisesRegex(ConfigError, "lists 2 values, one per path"):
                self.load({"matrix": {"mode.concurrency+engine.tp": bad}})
        with self.assertRaisesRegex(ConfigError, "matrix: unknown key 'engine.tpp'"):
            self.load({"matrix": {"mode.concurrency+engine.tpp": [[8, 1]]}})

    def test_a_set_naming_a_matrix_axis_replaces_its_choices(self):
        matrix = {"mode.concurrency+engine.extra.vllm.max_num_seqs": [[8, 64], [32, 256]], "engine.tp": [1, 2]}
        got = [
            (c.run_name, c.mode.concurrency, c.engine.extra["vllm"]["max_num_seqs"], c.engine.tp)
            for c in self.load(
                {"matrix": matrix}, ["mode.concurrency+engine.extra.vllm.max_num_seqs=[[32, 256]]", "engine.tp=2"]
            )
        ]
        self.assertEqual(got, [("r-tp2-concurrency32-max_num_seqs256", 32, 256, 2)])
        with self.assertRaisesRegex(ConfigError, "lists 2 values, one per path"):
            self.load({"matrix": matrix}, ["mode.concurrency+engine.extra.vllm.max_num_seqs=32"])
        # A path that is no axis keeps its meaning: it overrides every point.
        got = [(c.run_name, c.mode.warmup) for c in self.load({"matrix": {"engine.tp": [1, 2]}}, ["mode.warmup=5"])]
        self.assertEqual(got, [("r-tp1", 5), ("r-tp2", 5)])

    def test_matrix_key_is_checked(self):
        with self.assertRaisesRegex(ConfigError, "matrix: unknown key 'engine.tpp'"):
            self.load({"matrix": {"engine.tpp": [1]}})

    def test_grid_cells_over_maxlen_are_kept_and_flagged(self):
        cfg = self.one({"mode": {"grid": "toy"}})
        self.assertEqual(cfg.grid.cells, ((100, 1), (1024, 8), (4000, 1)))
        self.assertEqual(cfg.grid.step_points, (60, 230, 400))
        self.assertEqual(cfg.grid.cells_over_maxlen, ((4000, 1),))
        self.assertIsNone(self.one().grid)
        with self.assertRaisesRegex(ConfigError, "unknown grid 'nope'"):
            self.load({"mode": {"grid": "nope"}})

    def test_a_grid_run_needs_weights_gib(self):
        with self.assertRaisesRegex(ConfigError, "a grid run needs engine.weights_gib"):
            self.load({"mode": {"grid": "toy"}}, model={"weights_gib": None})
        self.assertIsNone(self.one(model={"weights_gib": None}).engine.weights_gib)

    def test_set_parses_scalars_the_yaml_way(self):
        self.assertEqual(parse_set("engine.tp=2"), ("engine.tp", 2))
        self.assertEqual(parse_set("engine.gpu_util=0.85"), ("engine.gpu_util", 0.85))
        self.assertEqual(parse_set("engine.ep=true"), ("engine.ep", True))
        self.assertEqual(parse_set("engine.quant=null"), ("engine.quant", None))
        self.assertEqual(parse_set("engine.serving_style=disagg:1p1d"), ("engine.serving_style", "disagg:1p1d"))
        with self.assertRaisesRegex(ConfigError, "expected key=value"):
            parse_set("engine.tp")

    def test_run_name_from_set(self):
        cfg = self.one(overrides=["run_name=mine"])
        self.assertEqual((cfg.run_name, cfg.origins["run_name"]), ("mine", "cli"))

    def test_a_run_name_that_is_no_plain_dir_name_is_refused(self):
        for name in (
            "..",
            ".",
            "/tmp/x",
            "a/../..",
            "probes",
            "compare",
            "baselines",
            "Probes",
            "",
            "-x",
            ".hidden",
            "a b",
            "a\\b",
            "trailing.",
            "x" * 201,
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ConfigError, "run_name"):
                self.load(overrides=[f"run_name={name}"])
        with self.assertRaisesRegex(ConfigError, "run_name"):
            self.write("runs/probes.yaml", {"model": "toy"})
            load(self.root / "runs" / "probes.yaml", env={"QBENCH_LINK_PROFILE": "pcie"})
        self.assertEqual(self.one(overrides=["run_name=a.b_c-1"]).run_name, "a.b_c-1")
        self.assertEqual(self.one(overrides=[f"run_name={'x' * 200}"]).run_name, "x" * 200)

    def test_matrix_suffixes_keep_to_the_run_name_charset(self):
        configs = self.load({"matrix": {"engine.model": ["/w/llama", "../x"]}})
        self.assertEqual([c.run_name for c in configs], ["r-model_w_llama", "r-model.._x"])

    def test_an_engine_without_an_adapter_is_refused_at_load(self):
        for name in ("trtllm", "lmdeploy"):
            with (
                self.subTest(name),
                self.assertRaisesRegex(ConfigError, rf"unknown name '{name}'; .*vllm.*quettaserve"),
            ):
                self.load({"engine": {"name": name}})
        self.assertEqual(sorted(CHOICES["engine.name"]), sorted(engine_base._ADAPTERS))

    def test_env_lands_in_provenance_and_hardware(self):
        cfg = self.one(env={"QS_SHA": "1234567", "CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(cfg.provenance["engine_sha"], "1234567")
        self.assertEqual(cfg.origins["provenance.engine_sha"], "env")
        self.assertEqual(cfg.hardware.visible_devices, "0")

    def test_dump_lists_every_leaf_with_origin(self):
        text = self.one({"engine": {"tp": 2}}).dump()
        self.assertIn("engine.tp = 2  (run)", text)
        self.assertIn("hardware.collective.NCCL_ALGO = 'ring'  (hardware)", text)
        self.assertNotIn("(", self.one().dump(origins=False))


if __name__ == "__main__":
    unittest.main()
