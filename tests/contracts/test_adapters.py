"""Engine adapters: LaunchSpec data and the vllm, sglang and quettaserve translations."""

import contextlib
import dataclasses
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from quettabench import cli
from quettabench.config import loader
from quettabench.config.schema import ConfigError
from quettabench.engines import base, drivers, launcher, quettaserve, sglang, vllm as vllm_adapter
from quettabench.engines.drivers import HttpDriver, InProcessDriver
from quettabench.profiling import engine_side
from quettabench.workloads.base import Request
from quettabench.workloads.grid import GridTrace
from tests.contracts import helpers
from tests.golden._harness import ENV_OVERRIDE, FIXTURES, REPO


class LaunchSpecTests(unittest.TestCase):
    def test_frozen(self):
        spec = base.LaunchSpec(adapter="x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.port = 1

    def test_child_argv_sets_and_drops_env(self):
        spec = base.LaunchSpec(adapter="x", env={"A": "1", "B": "two"}, env_drop=("C",))
        self.assertEqual(spec.child_argv(["run", "--x"]), ["env", "-u", "C", "A=1", "B=two", "run", "--x"])

    def test_unknown_engine(self):
        with self.assertRaisesRegex(ValueError, "unknown engine 'nope'"):
            base.get("nope")

    def test_unsupported_field_names_engine_and_field(self):
        err = base.UnsupportedField("vllm", "kv_cache_dtype", "no flag")
        self.assertEqual((err.engine, err.field), ("vllm", "kv_cache_dtype"))
        self.assertIn("kv_cache_dtype", str(err))


GOLDEN = json.loads((FIXTURES / "engine_args.json").read_text())
RUNS = REPO / "configs" / "runs"
PINNED = ["engine.model=<MODEL>", "allow_unverified=true", "hardware.backend=cpu", "hardware.link_profile=nvlink"]


# The loader refuses qwen without kv_bytes_per_token; it is not a launch field, so any value unblocks the snapshot.
UNBLOCK = {"qwen": ["engine.kv_bytes_per_token=1"]}


def engine_spec_for(name, env=None, sets=()):
    sets = [*PINNED, *UNBLOCK.get(name, ()), *sets]
    (cfg,) = loader.load(RUNS / f"{name}.yaml", sets, env=env or {})
    return vllm_adapter.ADAPTER.translate(cfg)


class KwargsMatchGridFit(unittest.TestCase):
    def test_every_run_yaml(self):
        for name in sorted(GOLDEN):
            with self.subTest(name=name):
                self.assertEqual(engine_spec_for(name).engine_kwargs, GOLDEN[name]["grid_fit"])

    def test_env_override(self):
        for name in sorted(GOLDEN):
            with self.subTest(name=name):
                self.assertEqual(
                    engine_spec_for(name, env=ENV_OVERRIDE, sets=["mode.return_outputs=text"]).engine_kwargs,
                    GOLDEN[name]["grid_fit_env_override"],
                )

    def test_nograph(self):
        for name in sorted(GOLDEN):
            with self.subTest(name=name):
                spec = engine_spec_for(name, sets=["engine.cudagraph=false", "mode.return_outputs=text"])
                self.assertEqual(spec.engine_kwargs, GOLDEN[name]["grid_fit_nograph"])
                self.assertIn("--enforce-eager", spec.server_argv)


class ServerArgv(unittest.TestCase):
    def test_llama_is_the_vllm_serve_argv(self):
        spec = engine_spec_for("llama", sets=["hardware.backend=cuda"])
        self.assertEqual(
            list(spec.server_argv),
            [
                "vllm",
                "serve",
                "<MODEL>",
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
        self.assertEqual(spec.env, {"VLLM_SERVER_DEV_MODE": "1", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"})
        self.assertEqual((spec.health_path, spec.port), ("/health", 8000))

    def test_pp_is_pipeline_parallel_size(self):
        spec = engine_spec_for("glm53", sets=["engine.pp=2"])
        argv = list(spec.server_argv)
        self.assertEqual(argv[argv.index("--pipeline-parallel-size") + 1], "2")
        self.assertEqual(spec.engine_kwargs["pipeline_parallel_size"], 2)
        self.assertNotIn("--pipeline-parallel-size", engine_spec_for("glm53").server_argv)

    def test_quant_is_read_from_the_checkpoint_on_the_server(self):
        spec = engine_spec_for("glm53")
        self.assertNotIn("--quantization", spec.server_argv)
        self.assertEqual(spec.engine_kwargs["quantization"], "fp8")

    def test_kv_cache_dtype_is_the_vllm_flag(self):
        argv = list(engine_spec_for("deepseek").server_argv)
        self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "fp8_ds_mla")
        self.assertNotIn("--kv-cache-dtype", engine_spec_for("llama").server_argv)

    def test_provisioned_venv_runs_its_own_vllm(self):
        spec = engine_spec_for("llama", sets=["hardware.backend=cuda", "hardware.provision.py=/venv/bin/python3"])
        self.assertEqual(list(spec.server_argv[:2]), ["/venv/bin/vllm", "serve"])

    def test_h200_campaign_flags(self):
        argv = list(
            engine_spec_for(
                "llama",
                sets=[
                    "engine.kv_cache_dtype=fp8",
                    "engine.ep=true",
                    "engine.gpu_util=0.95",
                    "engine.max_running=32",
                    "engine.prefill_chunk_tokens=4096",
                ],
            ).server_argv
        )
        for pair in (
            ["--kv-cache-dtype", "fp8"],
            ["--gpu-memory-utilization", "0.95"],
            ["--max-num-seqs", "32"],
            ["--max-num-batched-tokens", "4096"],
        ):
            i = argv.index(pair[0])
            self.assertEqual(argv[i : i + 2], pair)
        self.assertIn("--enable-expert-parallel", argv)

    def test_expert_parallel_and_prefix_caching_switches(self):
        argv = engine_spec_for("glm53flash", sets=["engine.quant=null", "engine.prefix_caching=true"]).server_argv
        self.assertIn("--enable-expert-parallel", argv)
        self.assertIn("--enable-prefix-caching", argv)

    def test_nsys_prefix_traces_each_kernel_inside_a_cuda_graph(self):
        spec = engine_spec_for("llama", sets=["engine.instrumentation=nsys", "run_name=r1"])
        self.assertEqual(
            list(spec.server_argv[:8]),
            [
                "nsys",
                "profile",
                "-t",
                "cuda,nvtx",
                "--cuda-graph-trace=node",
                "-o",
                str(Path("results/r1/nsys").resolve()),
                "--force-overwrite=true",
            ],
        )

    def test_nsys_writes_into_the_run_dir_kernel_summary_reads(self):
        (cfg,) = loader.load(RUNS / "llama.yaml", [*PINNED, "engine.instrumentation=nsys"], env={})
        with tempfile.TemporaryDirectory() as td:
            argv = vllm_adapter.ADAPTER.translate(cfg, Path(td, "r")).server_argv
            out = Path(argv[argv.index("-o") + 1])
            self.assertTrue(out.is_absolute())
            self.assertEqual(out.with_suffix(".nsys-rep").name, engine_side.TRACE_FILES["nsys"][0])
            self.assertEqual(out.parent, Path(td, "r").resolve())

    def test_a_capture_window_launches_the_server_under_an_idle_nsys_session(self):
        sets = ["engine.instrumentation=nsys", "engine.nsys_start_s=1800", "run_name=r1"]
        with tempfile.TemporaryDirectory() as root:
            helpers.publish_trace(root, "terminalbench89", helpers.agent_sessions())
            spec = engine_spec_for("xval-llama-terminalbench", sets=[*sets, f"workload.trace_root={root}"])
        session = base.nsys_session(Path("results/r1/nsys").resolve())
        self.assertEqual(
            list(spec.server_argv[:6]),
            ["nsys", "launch", "-t", "cuda,nvtx", "--cuda-graph-trace=node", f"--session-new={session}"],
        )
        self.assertNotEqual(session, base.nsys_session(Path("results/r2/nsys").resolve()))

    def test_torch_instrumentation_is_unsupported(self):
        with self.assertRaises(base.UnsupportedField):
            engine_spec_for("llama", sets=["engine.instrumentation=torch"])

    def test_layers_is_unsupported(self):
        with self.assertRaisesRegex(base.UnsupportedField, "layers=2"):
            engine_spec_for("llama", sets=["engine.layers=2"])

    def test_disagg_is_unsupported(self):
        with self.assertRaises(base.UnsupportedField):
            engine_spec_for("llama", sets=["engine.serving_style=disagg:1p1d"])

    def test_afd_is_unsupported(self):
        with self.assertRaisesRegex(base.UnsupportedField, "serving_style=afd:2a6f"):
            engine_spec_for("llama", sets=["engine.serving_style=afd:2a6f"])


class Extra(unittest.TestCase):
    def test_scalar_extra_appended_last_on_both_sides(self):
        spec = engine_spec_for("llama", sets=["engine.extra.vllm={gdn_prefill_backend: triton}"])
        self.assertEqual(list(spec.server_argv[-2:]), ["--gdn-prefill-backend", "triton"])
        self.assertEqual(spec.engine_kwargs["gdn_prefill_backend"], "triton")

    def test_bad_shape_raises(self):
        for value in ("{speculative_config: {k: 1}}", "{tp: [1, 2]}", "notamapping", "{tensor_parallel_size: 2}"):
            with self.subTest(value=value), self.assertRaises(base.UnsupportedField):
                engine_spec_for("llama", sets=[f"engine.extra.vllm={value}"])

    def test_a_flag_the_field_table_owns_is_refused_even_when_this_run_emits_none(self):
        for engine, key in (("vllm", "kv_cache_dtype"), ("sglang", "quantization"), ("vllm", "enable_expert_parallel")):
            with self.subTest(engine=engine, key=key), self.assertRaises(base.UnsupportedField):
                (cfg,) = loader.load(
                    RUNS / "llama.yaml", [*PINNED, f"engine.name={engine}", f"engine.extra.{engine}.{key}=fp8"], env={}
                )
                base.get(engine).translate(cfg)


def engine_with(engine, **fields):
    """llama on engine with these EngineCfg fields, as translate gets them; set here, an extra block may hold a dotted
    key, which a --set path cannot name."""
    (cfg,) = loader.load(RUNS / "llama.yaml", [*PINNED, f"engine.name={engine}"], env={})
    return dataclasses.replace(cfg, engine=dataclasses.replace(cfg.engine, **fields))


def with_extra(engine, extra):
    return engine_with(engine, extra={engine: extra})


class TableFlags(unittest.TestCase):
    """What a field-table row sets, at any value, no extra block may set as well (law 5), so a config that says one
    thing never ran another."""

    PROBES = (None, True, False, 1, 64, 0.5, "auto", "aggregated", "fp8")

    @classmethod
    def emitted(cls, fields):
        keys = set()
        for row in fields.values():
            for emit in row if isinstance(row, tuple) else (row,):
                for value in cls.PROBES:
                    try:
                        out = emit(value)
                    except (base.UnsupportedField, TypeError, ValueError):
                        continue
                    # A dotted flag (--compilation-config.x) is its JSON flag's, as extra_fragments reads it.
                    keys |= (
                        set(out)
                        if isinstance(out, dict)
                        else {a[2:].split(".")[0].replace("-", "_") for a in out if a[:2] == "--"}
                    )
        return keys

    def test_every_flag_and_key_a_row_can_emit_is_one_an_extra_may_not_set(self):
        for adapter in (vllm_adapter, sglang):
            with self.subTest(adapter.__name__):
                self.assertEqual(self.emitted(adapter.FIELDS) - adapter.TABLE_FLAGS, set())

    def test_an_extra_cannot_turn_cuda_graphs_off_while_the_config_says_on(self):
        routes = {
            "vllm": [
                {"compilation_config": '{"cudagraph_mode": "NONE"}'},
                {"compilation_config.cudagraph_mode": "NONE"},
                {"optimization_level": 0},
                {"enforce": True},
                {"cudagraph_capture_sizes": 8},
            ],
            "sglang": [
                {"disable_decode_cuda_graph": True},
                {"cuda_graph_config": '{"decode": {"backend": "disabled"}}'},
                {"cuda_graph_backend_dec": "disabled"},
                {"cuda_graph_bs_decode": 8},
                {"debug_cuda_graph": True},
            ],
        }
        for engine, extras in routes.items():
            for extra in extras:
                with (
                    self.subTest(engine=engine, extra=extra),
                    self.assertRaisesRegex(base.UnsupportedField, "a table field"),
                ):
                    base.get(engine).translate(with_extra(engine, extra))

    def test_a_flag_file_or_another_name_for_a_table_flag_is_refused(self):
        # A --config file sets any flag; each other name is one the engine's own parser maps to a table row.
        routes = {
            "vllm": [
                {"config": "/x.yaml"},
                {"device_memory_utilization": 0.5},
                {"no_enable_chunked_prefill": True},
                {"disable_chunked_prefill": True},
                {"disable_prefix_caching": True},
                {"no_enforce_eager": True},
                {"max_num_active_seqs": 8},
                {"no_enable_extensible_kv_cache": True},
            ],
            "sglang": [
                {"config": "/x.yaml"},
                {"tensor_parallel_size": 2},
                {"pipeline_parallel_size": 2},
                {"expert_parallel_size": 2},
            ],
        }
        for engine, extras in routes.items():
            for extra in extras:
                with (
                    self.subTest(engine=engine, extra=extra),
                    self.assertRaisesRegex(base.UnsupportedField, "a table field"),
                ):
                    base.get(engine).translate(with_extra(engine, extra))

    def test_a_flag_that_only_starts_with_a_table_flag_is_the_engines_own(self):
        vllm_argv = vllm_adapter.ADAPTER.translate(with_extra("vllm", {"data_parallel_size": 2})).server_argv
        sglang_argv = sglang.ADAPTER.translate(with_extra("sglang", {"disable_cuda_graph_padding": True})).server_argv
        self.assertEqual(vllm_argv[-2:], ("--data-parallel-size", "2"))
        self.assertEqual(sglang_argv[-1], "--disable-cuda-graph-padding")


class EngineSettings(unittest.TestCase):
    """stock leaves each engine its own default for what the yaml leaves unset; a KV pool in tokens and a largest CUDA
    graph batch reach each engine as it takes them, or are refused before launch."""

    def test_unset_memory_and_prefix_caching_pass_no_flag(self):
        unset = {"gpu_util": None, "prefix_caching": None}
        vllm_spec = vllm_adapter.ADAPTER.translate(engine_with("vllm", **unset))
        sglang_argv = sglang.ADAPTER.translate(engine_with("sglang", **unset)).server_argv
        for name in ("--gpu-memory-utilization", "--enable-prefix-caching", "--no-enable-prefix-caching"):
            self.assertNotIn(name, vllm_spec.server_argv)
        self.assertFalse({"gpu_memory_utilization", "enable_prefix_caching"} & set(vllm_spec.engine_kwargs))
        for name in ("--mem-fraction-static", "--disable-radix-cache"):
            self.assertNotIn(name, sglang_argv)

    def test_a_kv_pool_in_tokens_reaches_each_engine_its_own_way(self):
        vllm_spec = vllm_adapter.ADAPTER.translate(engine_with("vllm", kv_cache_tokens=819200))
        vllm_argv = list(vllm_spec.server_argv)
        sglang_argv = list(sglang.ADAPTER.translate(engine_with("sglang", kv_cache_tokens=819200)).server_argv)
        self.assertEqual(
            [flag_value(vllm_argv, f) for f in ("--block-size", "--num-gpu-blocks-override")], ["64", "12800"]
        )
        self.assertEqual(
            {k: vllm_spec.engine_kwargs[k] for k in ("block_size", "num_gpu_blocks_override")},
            {"block_size": 64, "num_gpu_blocks_override": 12800},
        )
        self.assertEqual(flag_value(sglang_argv, "--max-total-tokens"), "819200")
        with self.assertRaisesRegex(base.UnsupportedField, "blocks of 64 tokens"):
            vllm_adapter.ADAPTER.translate(engine_with("vllm", kv_cache_tokens=1000))

    def test_a_largest_graph_batch_an_engine_would_capture_otherwise_is_refused(self):
        for engine, fields, why in (
            ("vllm", {"graph_max_batch": 64, "max_running": 32}, "no decode batch over max_running=32"),
            ("vllm", {"graph_max_batch": 64, "prefill_chunk_tokens": 32}, "no batch over its token budget"),
            ("sglang", {"graph_max_batch": 64, "max_running": 32}, "no decode batch over its request pool"),
        ):
            with self.subTest(engine=engine, **fields), self.assertRaisesRegex(base.UnsupportedField, why):
                base.get(engine).translate(engine_with(engine, **fields))

    def test_the_largest_graph_batch_caps_vllms_decode_graphs_only_as_sglangs_flag_does(self):
        # vLLM 0.34's request grid ends at the cap, so a size off its old token pattern is captured as asked; the
        # deprecated --max-cudagraph-capture-size would cap its prefill graphs too.
        for size in (1, 7, 100, 264):
            spec = vllm_adapter.ADAPTER.translate(engine_with("vllm", graph_max_batch=size))
            argv = list(spec.server_argv)
            self.assertEqual(flag_value(argv, "--compilation-config.max_decode_cudagraph_capture_requests"), str(size))
            self.assertNotIn("--max-cudagraph-capture-size", argv)
            self.assertEqual(spec.engine_kwargs["compilation_config"], {"max_decode_cudagraph_capture_requests": size})
        sglang_argv = list(base.get("sglang").translate(engine_with("sglang", graph_max_batch=100)).server_argv)
        self.assertEqual(flag_value(sglang_argv, "--cuda-graph-max-bs-decode"), "100")
        self.assertNotIn("--cuda-graph-max-bs-prefill", sglang_argv)


class GridDriver(unittest.TestCase):
    """mode.return_outputs picks how a grid run reaches vLLM."""

    def cfg(self, *sets):
        (cfg,) = loader.load(RUNS / "llama.yaml", [*PINNED, *sets], env={})
        return cfg

    def test_a_returns_grid_is_in_process(self):
        adapter = vllm_adapter.ADAPTER
        for return_outputs in ("text", "logits"):
            with self.subTest(return_outputs=return_outputs):
                cfg = self.cfg(f"mode.return_outputs={return_outputs}")
                self.assertFalse(adapter.needs_server(cfg))
                driver = adapter.driver(adapter.translate(cfg), launcher.NoServer(Path("r")))
                self.assertIsInstance(driver, InProcessDriver)

    def test_pp_and_eager_timing_grids_launch_the_server(self):
        adapter = vllm_adapter.ADAPTER
        for setting, flag in (
            ("engine.pp=2", "--pipeline-parallel-size"),
            ("engine.cudagraph=false", "--enforce-eager"),
        ):
            with self.subTest(setting=setting):
                cfg = self.cfg(setting)
                spec = adapter.translate(cfg)
                self.assertTrue(adapter.needs_server(cfg))
                self.assertIn(flag, spec.server_argv)

    def test_a_timing_grid_launches_the_server(self):
        cfg = self.cfg()
        adapter = vllm_adapter.ADAPTER
        spec = adapter.translate(cfg)
        self.assertTrue(adapter.needs_server(cfg))
        self.assertEqual(spec.server_argv, engine_spec_for("llama").server_argv)
        handle = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000")
        driver = adapter.driver(spec, handle)
        self.assertIsInstance(driver, HttpDriver)
        self.assertEqual(driver.url, "http://127.0.0.1:8000/v1/completions")

    def test_a_grid_trace_goes_to_completions_without_building_its_prompts(self):
        spec = vllm_adapter.ADAPTER.translate(self.cfg())
        handle = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000")
        with mock.patch.object(GridTrace, "requests", side_effect=AssertionError("built every cell")):
            driver = vllm_adapter.ADAPTER.driver(spec, handle, GridTrace([(100, 1)], [60, 230], "distinct", 4096))
        self.assertEqual(driver.url, "http://127.0.0.1:8000/v1/completions")

    def test_the_driver_asks_for_the_served_model_name(self):
        spec = vllm_adapter.ADAPTER.translate(self.cfg("engine.extra.vllm={served_model_name: llama}"))
        self.assertEqual(spec.server_argv[-2:], ("--served-model-name", "llama"))
        driver = vllm_adapter.ADAPTER.driver(spec, launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000"))
        self.assertEqual(driver.model, "llama")
        self.assertEqual(spec.served_name, "llama")

    def test_the_launch_token_is_a_second_served_name_and_requests_keep_the_first(self):
        spec = vllm_adapter.ADAPTER.translate(self.cfg())
        tagged = launcher.tagged(spec, "tok")
        self.assertEqual(tagged.server_argv[-3:], ("--served-model-name", spec.engine_kwargs["model"], "tok"))
        driver = vllm_adapter.ADAPTER.driver(tagged, launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000"))
        self.assertEqual(driver.model, spec.served_name)

    def test_no_max_model_len_flag_when_unset(self):
        spec = vllm_adapter.ADAPTER.translate(self.cfg("engine.max_model_len=null"))
        self.assertNotIn("--max-model-len", spec.server_argv)
        self.assertNotIn("max_model_len", spec.engine_kwargs)

    def test_engine_env_reaches_the_server_launch_on_top_of_the_adapters_own(self):
        spec = vllm_adapter.ADAPTER.translate(self.cfg("engine.env={VLLM_USE_RUST_FRONTEND: 1, PYTHONUNBUFFERED: 1}"))
        self.assertEqual((spec.env["VLLM_USE_RUST_FRONTEND"], spec.env["PYTHONUNBUFFERED"]), ("1", "1"))
        self.assertEqual(spec.env["VLLM_SERVER_DEV_MODE"], "1")
        argv = spec.child_argv(list(spec.server_argv))
        self.assertIn("VLLM_USE_RUST_FRONTEND=1", argv[: argv.index(spec.server_argv[0])])

    def test_the_driver_sends_the_servers_api_key(self):
        cfg = self.cfg()
        handle = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000")
        keyed = dataclasses.replace(cfg, engine=dataclasses.replace(cfg.engine, extra={"vllm": {"api_key": "sk-1"}}))
        drivers = {
            name: vllm_adapter.ADAPTER.driver(vllm_adapter.ADAPTER.translate(c), handle)
            for name, c in (("plain", cfg), ("keyed", keyed))
        }
        self.assertEqual({n: d.api_key for n, d in drivers.items()}, {"plain": "test", "keyed": "sk-1"})

    def test_chat_requests_go_to_chat_completions(self):
        spec = vllm_adapter.ADAPTER.translate(self.cfg())
        handle = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000")
        chat = mock.Mock(**{"requests.return_value": [Request([], 3, messages=[{"role": "user"}])]})
        ids = mock.Mock(**{"requests.return_value": [Request([1, 2], 2, messages=[{"role": "user"}])]})
        urls = {
            name: vllm_adapter.ADAPTER.driver(spec, handle, trace).url
            for name, trace in (("chat", chat), ("ids", ids), ("none", None))
        }
        self.assertEqual(
            urls,
            {
                "chat": "http://127.0.0.1:8000/v1/chat/completions",
                "ids": "http://127.0.0.1:8000/v1/completions",
                "none": "http://127.0.0.1:8000/v1/completions",
            },
        )


def sglang_cfg(*sets):
    (cfg,) = loader.load(RUNS / "llama.yaml", [*PINNED, "engine.name=sglang", *sets], env={})
    return cfg


def sglang_spec(*sets):
    return sglang.ADAPTER.translate(sglang_cfg(*sets))


def flag_value(argv, name):
    return argv[argv.index(name) + 1]


SHARED_LIMITS = (
    "engine.max_running=48",
    "engine.prefill_chunk_tokens=8192",
    "engine.graph_max_batch=32",
    "engine.revision=abc123",
)


class SharedSchedulerLimits(unittest.TestCase):
    def test_each_engine_gets_one_setting_under_its_own_flag(self):
        vllm_spec = engine_spec_for("llama", sets=list(SHARED_LIMITS))
        sglang_argv = list(sglang_spec(*SHARED_LIMITS).server_argv)
        flags = {
            "vllm": (
                "--max-num-seqs",
                "--max-num-batched-tokens",
                "--compilation-config.max_decode_cudagraph_capture_requests",
                "--revision",
            ),
            "sglang": ("--max-running-requests", "--chunked-prefill-size", "--cuda-graph-max-bs-decode", "--revision"),
        }
        for engine, argv in (("vllm", list(vllm_spec.server_argv)), ("sglang", sglang_argv)):
            got = [flag_value(argv, name) for name in flags[engine]]
            self.assertEqual(got, ["48", "8192", "32", "abc123"], engine)
        self.assertEqual(
            {k: vllm_spec.engine_kwargs[k] for k in ("max_num_seqs", "max_num_batched_tokens", "revision")},
            {"max_num_seqs": 48, "max_num_batched_tokens": 8192, "revision": "abc123"},
        )

    def test_unset_leaves_the_engine_default_and_no_flag(self):
        for argv in (list(engine_spec_for("llama").server_argv), list(sglang_spec().server_argv)):
            for name in ("--max-num-seqs", "--max-running-requests", "--cuda-graph-max-bs-decode", "--revision"):
                self.assertNotIn(name, argv)

    def test_extra_may_not_carry_them_either(self):
        for engine, key in (("vllm", "max_num_seqs"), ("sglang", "cuda_graph_max_bs_decode"), ("sglang", "revision")):
            with self.subTest(engine=engine, key=key), self.assertRaises(base.UnsupportedField):
                (cfg,) = loader.load(
                    RUNS / "llama.yaml", [*PINNED, f"engine.name={engine}", f"engine.extra.{engine}.{key}=8"], env={}
                )
                base.get(engine).translate(cfg)

    def test_a_graph_size_with_graphs_off_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "graph_max_batch sizes CUDA graphs"):
            loader.load(RUNS / "llama.yaml", [*PINNED, "engine.graph_max_batch=64", "engine.cudagraph=false"], env={})


class SglangArgv(unittest.TestCase):
    def test_llama_is_the_sglang_launch_server_argv(self):
        spec = sglang_spec("hardware.backend=cuda")
        self.assertEqual(
            list(spec.server_argv),
            [
                "python3",
                "-m",
                "sglang.launch_server",
                "--model-path",
                "<MODEL>",
                "--port",
                "8000",
                "--tp-size",
                "1",
                "--dtype",
                "float16",
                "--context-length",
                "9216",
                "--mem-fraction-static",
                "0.9",
                "--disable-radix-cache",
                "--trust-remote-code",
                "--enable-metrics",
                "--enable-cache-report",
            ],
        )
        self.assertEqual((spec.env, spec.health_path, spec.port, spec.api_key_env), ({}, "/health", 8000, ""))

    def test_the_switches_map_to_sglang_flags(self):
        argv = list(
            sglang_spec(
                "engine.tp=4",
                "engine.pp=2",
                "engine.ep=true",
                "engine.prefix_caching=true",
                "engine.cudagraph=false",
                "engine.kv_cache_dtype=fp8_e4m3",
                "engine.max_model_len=null",
            ).server_argv
        )
        self.assertEqual((flag_value(argv, "--pp-size"), flag_value(argv, "--ep-size")), ("2", "4"))
        self.assertEqual(flag_value(argv, "--kv-cache-dtype"), "fp8_e4m3")
        self.assertEqual(flag_value(argv, "--cuda-graph-backend-decode"), "disabled")
        self.assertEqual(flag_value(argv, "--cuda-graph-backend-prefill"), "disabled")
        for absent in ("--disable-radix-cache", "--context-length", "--disable-cuda-graph"):
            self.assertNotIn(absent, argv)
        plain = sglang_spec().server_argv
        for absent in ("--pp-size", "--ep-size", "--kv-cache-dtype", "--cuda-graph-backend-decode"):
            self.assertNotIn(absent, plain)

    def test_a_dtype_sglang_does_not_take_is_refused_before_launch(self):
        for setting in ("engine.kv_cache_dtype=fp8", "engine.kv_cache_dtype=fp8_ds_mla", "engine.dtype=fp8"):
            with self.subTest(setting), self.assertRaisesRegex(base.UnsupportedField, "SGLang takes one of"):
                sglang_spec(setting)

    def test_extra_scalars_are_flags_after_the_table_and_may_not_restate_it(self):
        spec = sglang_spec(
            "engine.extra.sglang={schedule_conservativeness: 0.8, enable_hierarchical_cache: true, x: false}"
        )
        self.assertEqual(
            list(spec.server_argv[-3:]), ["--schedule-conservativeness", "0.8", "--enable-hierarchical-cache"]
        )
        self.assertNotIn("--x", spec.server_argv)
        for value in ("{tp_size: 2}", "{mem_fraction_static: 0.5}", "{enable_metrics: true}", "{bs: [1, 2]}"):
            with self.subTest(value=value), self.assertRaises(base.UnsupportedField):
                sglang_spec(f"engine.extra.sglang={value}")

    def test_fields_sglang_cannot_carry_are_refused(self):
        for setting, field in (
            ("engine.instrumentation=torch", "instrumentation=torch"),
            ("engine.layers=2", "layers=2"),
            ("engine.serving_style=disagg:1p1d", "serving_style=disagg:1p1d"),
            ("mode.return_outputs=text", "return_outputs=text"),
            ("engine.extra.sglang={api_key: sk-1}", "extra.sglang.api_key"),
        ):
            with self.subTest(setting), self.assertRaisesRegex(base.UnsupportedField, field):
                sglang_spec(setting)

    def test_the_launch_token_replaces_the_one_served_name_and_requests_keep_the_model(self):
        spec = sglang_spec()
        tagged = launcher.tagged(spec, "tok")
        self.assertEqual(tagged.server_argv[-2:], ("--served-model-name", "tok"))
        named = sglang_spec("engine.extra.sglang={served_model_name: llama}")
        self.assertEqual(named.served_name, "llama")
        self.assertEqual(launcher.tagged(named, "tok").server_argv[-2:], ("--served-model-name", "tok"))
        handle = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000")
        drivers = [sglang.ADAPTER.driver(launcher.tagged(s, "tok"), handle) for s in (spec, named)]
        self.assertEqual([d.model for d in drivers], ["<MODEL>", "llama"])

    def test_every_run_reaches_sglang_over_http(self):
        cfg = sglang_cfg()
        self.assertTrue(sglang.ADAPTER.needs_server(cfg))
        handle = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000")
        chat = mock.Mock(**{"requests.return_value": [Request([], 3, messages=[{"role": "user"}])]})
        drivers = {
            name: sglang.ADAPTER.driver(sglang_spec(), handle, trace)
            for name, trace in (("chat", chat), ("none", None))
        }
        self.assertEqual(drivers["chat"].url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(drivers["none"].url, "http://127.0.0.1:8000/v1/completions")
        self.assertEqual({d.backend_name for d in drivers.values()}, {"sglang"})

    def test_a_container_binds_every_interface_and_a_local_server_only_loopback(self):
        self.assertNotIn("--host", sglang_spec().server_argv)
        argv = list(sglang_spec("hardware.launcher=docker", "engine.image=lmsysorg/sglang:v0.5.22").server_argv)
        self.assertEqual(flag_value(argv, "--host"), "0.0.0.0")

    def test_the_provisioned_python_runs_sglang_and_nsys_prefixes_it(self):
        spec = sglang_spec(
            "hardware.backend=cuda",
            "hardware.provision.py=/venv/bin/python3",
            "engine.instrumentation=nsys",
            "run_name=r1",
        )
        self.assertEqual(list(spec.server_argv[:3]), ["nsys", "profile", "-t"])
        self.assertEqual(list(spec.server_argv[8:11]), ["/venv/bin/python3", "-m", "sglang.launch_server"])


def quettaserve_spec(name, cell, link="nvlink", sets=()):
    sets = ["allow_unverified=true", "hardware.backend=cuda", f"hardware.link_profile={link}", *sets]
    (cfg,) = loader.load(RUNS / f"{name}.yaml", sets, env={})
    return quettaserve.ADAPTER.translate(cfg, cell=cell)


DS = ["engine.model=/ckpt/ds", "engine.extra.quettaserve_config=/ckpt/ds/config.json"]
QW = ["engine.model=/ckpt/qw"]


class DeepseekMoe(unittest.TestCase):
    def test_nvlink_cell(self):
        spec = quettaserve_spec("deepseek", (1024, 16), sets=DS)
        self.assertEqual(
            spec.env,
            {
                "XVAL_LINK_PROFILE": "nvlink",
                "NCCL_IB_DISABLE": "1",
                "DS_CFG": "/ckpt/ds/config.json",
                "DS_CKPT": "/ckpt/ds",
                "DS_WORLD": "8",
                "DS_TIMING_STEPS": "100",
                "DS_BATCH": "16",
                "DS_BENCH_PROMPT": "1024",
                "DS_MAX_SEQ": "1152",
            },
        )
        self.assertEqual(spec.env_drop, ("DS_LAYERS",))
        self.assertEqual(
            list(spec.bench_argv),
            ["cargo", "test", "-p", "deepseek", "--test", "batch_bench", "--release", "--", "--nocapture"],
        )
        self.assertEqual(spec.cwd, ".")
        self.assertEqual(spec.ok_pattern, r"^\[batch_bench\] (?=.*\blayers=all\b)(?=.*\bmax_seq=1152\b)")
        self.assertEqual(spec.log_header, ">>> ctx=1024 bs=16 world=8 max_seq=1152 link=nvlink nccl=auto/auto")
        self.assertEqual(spec.server_argv, ())

    def test_nsys_writes_one_report_per_cell_in_the_run_dir(self):
        (cfg,) = loader.load(
            RUNS / "deepseek.yaml",
            [
                "allow_unverified=true",
                "hardware.backend=cuda",
                "hardware.link_profile=nvlink",
                "engine.instrumentation=nsys",
                *DS,
            ],
            env={},
        )
        spec = quettaserve.ADAPTER.translate(cfg, "/abs/run")
        outs = [c.bench_argv[c.bench_argv.index("-o") + 1] for _, _, c in spec.cells]
        self.assertEqual(outs, [f"/abs/run/nsys-{ctx}x{bs}" for ctx, bs in cfg.grid.cells])

    def test_pcie_exports_every_nonempty_collective_var(self):
        spec = quettaserve_spec("deepseek", (8192, 64), link="pcie", sets=DS)
        self.assertEqual(
            spec.env,
            {
                "XVAL_LINK_PROFILE": "pcie",
                "NCCL_ALGO": "allreduce:tree;allgather:ring",
                "NCCL_PROTO": "Simple",
                "NCCL_P2P_LEVEL": "SYS",
                "NCCL_IB_DISABLE": "1",
                "LLMSRV_NO_NVLS": "1",
                "LLMSRV_TWOSHOT_MIN_BYTES": "0",
                "DS_CFG": "/ckpt/ds/config.json",
                "DS_CKPT": "/ckpt/ds",
                "DS_WORLD": "8",
                "DS_TIMING_STEPS": "100",
                "DS_BATCH": "64",
                "DS_BENCH_PROMPT": "8192",
                "DS_MAX_SEQ": "8320",
            },
        )
        self.assertTrue(spec.log_header.endswith("nccl=allreduce:tree;allgather:ring/Simple"))

    def test_layers_sets_ds_layers_and_its_pass_pattern(self):
        spec = quettaserve_spec("deepseek", (1024, 16), sets=[*DS, "engine.layers=6"])
        self.assertEqual(spec.env["DS_LAYERS"], "6")
        self.assertEqual(spec.env_drop, ())
        self.assertEqual(spec.ok_pattern, r"^\[batch_bench\] (?=.*\blayers=6\b)(?=.*\bmax_seq=1152\b)")

    def test_a_cell_counts_only_a_result_that_echoes_what_its_child_was_asked(self):
        # A child asked for 1 layer that printed layers=13 once passed: the pattern matched layers=1 as a prefix.
        spec = quettaserve_spec("deepseek", (1024, 16), sets=[*DS, "engine.layers=1"])
        ok, cell = re.compile(spec.ok_pattern), (1024, 16, 8)
        line = (
            "[batch_bench] world=8 bs=16 max_seq={seq} layers={layers} prompt=1024 steps=92: median 1.000 ms/step, "
            "mean 1.0, best 1.0 -> 1.0 tok/s (median)"
        )
        self.assertTrue(drivers.is_cell_result(line.format(seq=1152, layers=1), cell, ok))
        for seq, layers in ((1152, 13), (4096, 1)):
            with self.subTest(seq=seq, layers=layers), self.assertRaisesRegex(drivers.BenchFailed, "expected cell"):
                drivers.is_cell_result(line.format(seq=seq, layers=layers), cell, ok)

    def test_layers_without_batch_bench_is_unsupported(self):
        with self.assertRaisesRegex(base.UnsupportedField, "only batch_bench reads QW_LAYERS"):
            quettaserve_spec("qwen3", (4096, 4), sets=[*QW, "engine.layers=6"])

    def test_moe_without_cfg_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "DS_CFG"):
            quettaserve_spec("deepseek", (1024, 1), sets=["engine.model=/ckpt/ds"])

    def test_afd_is_unsupported(self):
        with self.assertRaisesRegex(base.UnsupportedField, "serving_style=afd:2a6f"):
            quettaserve_spec("deepseek", (1024, 1), sets=[*DS, "engine.serving_style=afd:2a6f"])

    def test_fields_the_bench_cannot_carry_are_refused(self):
        for field, shown in (
            ("engine.pp=2", "pp=2"),
            ("engine.cudagraph=false", "cudagraph=False"),
            ("engine.prefix_caching=true", "prefix_caching=True"),
        ):
            with self.subTest(field), self.assertRaisesRegex(base.UnsupportedField, shown):
                quettaserve_spec("deepseek", (1024, 1), sets=[*DS, field])
        # Model yaml facts (dtype, kv_cache_dtype, ep) describe the checkpoint.
        self.assertTrue(quettaserve_spec("deepseek", (1024, 1), sets=DS).bench_argv)

    def test_a_grid_yaml_may_spell_out_what_the_grid_runs_at(self):
        # gpu_util sizes the grid's KV SKIP plan, which the bench is timed under; a grid's own 0.9 and prefix caching
        # off are what it runs at either way.
        grid = ["engine.gpu_util=0.9", "engine.prefix_caching=false"]
        self.assertTrue(quettaserve_spec("deepseek", (1024, 1), sets=[*DS, *grid]).bench_argv)
        self.assertTrue(quettaserve_spec("deepseek", (1024, 1), sets=[*DS, "engine.gpu_util=0.8"]).bench_argv)
        (ref,) = loader.load(
            RUNS / "llama.yaml",
            [*PINNED, "engine.name=reference", "engine.dtype=bfloat16", "hardware.backend=cuda", *grid],
            env={},
        )
        self.assertEqual(drivers.REFERENCE.translate(ref).engine_kwargs["dtype"], "bfloat16")

    def test_cli_refuses_pp_on_quettaserve(self):
        with (
            self.assertRaises(SystemExit) as e,
            mock.patch.dict(os.environ, {}, clear=True),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cli.main(
                [
                    "run",
                    str(RUNS / "deepseek.yaml"),
                    "--dry-run",
                    "--allow-unverified",
                    "--set",
                    "engine.name=quettaserve",
                    "--set",
                    "engine.pp=2",
                    "--set",
                    "engine.cudagraph=false",
                    "--set",
                    "engine.model=/x",
                    "--set",
                    "engine.extra.quettaserve_config=/c",
                ]
            )
        self.assertIn("quettaserve: pp=2 has no launch flag", str(e.exception.code))

    def test_prebuilt_binary_and_qs_dir(self):
        spec = quettaserve_spec(
            "deepseek", None, sets=[*DS, "engine.extra.bench_bin=/b/batch_bench", "engine.extra.quettaserve_dir=/qs"]
        )
        self.assertEqual(list(spec.bench_argv), ["/b/batch_bench", "--nocapture"])
        self.assertEqual(spec.cwd, "/qs")
        self.assertNotIn("DS_BATCH", spec.env)


class Qwen3Gdn(unittest.TestCase):
    def test_rust_kernels_without_a_gdn_dir(self):
        spec = quettaserve_spec("qwen3", (4096, 4), sets=QW)
        self.assertEqual(
            spec.env,
            {
                "XVAL_LINK_PROFILE": "nvlink",
                "NCCL_IB_DISABLE": "1",
                "QS_KERNELS": "rust",
                "QS_CUSTOM_AR": "1",
                "QW_MODE": "graph",
                "QW_CKPT": "/ckpt/qw",
                "QW_WORLD": "4",
                "QW_TIMING_STEPS": "100",
                "QW_BATCH": "4",
                "QW_BENCH_PROMPT": "4096",
                "QW_MAX_SEQ": "4224",
            },
        )
        self.assertEqual(spec.env_drop, ())
        self.assertEqual(
            list(spec.bench_argv),
            ["cargo", "test", "-p", "qwen", "--test", "decode_loop", "--release", "--", "--nocapture"],
        )
        self.assertEqual(spec.ok_pattern, "^LOOP ")
        self.assertEqual(
            spec.log_header,
            ">>> ctx=4096 bs=4 world=4 max_seq=4224 link=nvlink nccl=auto/auto kern=rust ar=1 mode=graph gdn_dir=none",
        )

    def test_exact_kernels_and_eager_with_a_gdn_dir(self):
        spec = quettaserve_spec("qwen3", (1024, 1), sets=[*QW, "engine.extra.gdn_dir=/gdn"])
        self.assertEqual(
            {k: spec.env[k] for k in ("QS_KERNELS", "QS_VLLM_GDN_DIR", "QW_MODE")},
            {"QS_KERNELS": "exact", "QS_VLLM_GDN_DIR": "/gdn", "QW_MODE": "eager"},
        )

    def test_single_rank_has_no_custom_all_reduce(self):
        spec = quettaserve_spec("qwen3", (1024, 1), sets=[*QW, "engine.tp=1"])
        self.assertNotIn("QS_CUSTOM_AR", spec.env)
        self.assertIn(" ar=0 ", spec.log_header)


class OkPattern(unittest.TestCase):
    def test_takes_the_result_lines_the_workload_records_took(self):
        # The records' batch_bench pattern ended in layers=all, which also took layers=allx; translate now adds each
        # field the child echoes, matched whole (test_a_cell_counts_only_a_result_that_echoes_what_its_child_was_asked).
        records = json.loads((FIXTURES / "config_workloads.json").read_text())
        for name in ("deepseek", "qwen3"):
            bench = records[name]["cleared"]["captured_config"]["workload"]["bench"]
            self.assertTrue(bench["ok"].startswith(quettaserve.OK_BY_TEST[bench["test"]]))


if __name__ == "__main__":
    unittest.main()
