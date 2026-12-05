"""Engine adapters: LaunchSpec data and the vllm, sglang and quettaserve translations."""

import contextlib
import dataclasses
import io
import os
import re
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
from tests.golden._harness import REPO

RUNS = REPO / "configs" / "runs"
PINNED = ["engine.model=<MODEL>", "allow_unverified=true", "hardware.backend=cpu", "hardware.link_profile=nvlink"]
SERVER = launcher.NoServer(Path("r"), endpoint="http://127.0.0.1:8000")


def config(*sets, engine="vllm", name="llama"):
    (cfg,) = loader.load(RUNS / f"{name}.yaml", [*PINNED, f"engine.name={engine}", *sets], env={})
    return cfg


def translate(engine, *sets, name="llama"):
    return base.get(engine).translate(config(*sets, engine=engine, name=name))


def engine_with(engine, **fields):
    """llama on engine with these EngineCfg fields, as translate gets them; set here, an extra block may hold a dotted
    key, which a --set path cannot name."""
    cfg = config(engine=engine)
    return dataclasses.replace(cfg, engine=dataclasses.replace(cfg.engine, **fields))


def flags(argv, *names):
    return [argv[argv.index(name) + 1] for name in names]


class LaunchSpecTests(unittest.TestCase):
    def test_extra_cannot_introduce_a_second_option(self):
        for engine in ("vllm", "sglang"):
            for name, value in (
                ("config=/tmp/other", True),
                ("kv_cache_dtype=fp8", True),
                ("other", "--kv-cache-dtype=fp8"),
                ("other", "-cc"),
                ("other", "--1"),
                ("other", "-q"),
            ):
                with self.subTest(engine=engine, name=name, value=value), self.assertRaises(base.UnsupportedField):
                    base.get(engine).translate(engine_with(engine, extra={engine: {name: value}}))
        spec = translate("vllm", "engine.extra.vllm={api-key: key, served-model-name: custom}")
        self.assertEqual((spec.env["VLLM_API_KEY"], spec.served_name), ("key", "custom"))
        self.assertNotIn("key", spec.server_argv)
        with self.assertRaises(base.UnsupportedField):
            translate("sglang", "engine.extra.sglang={api-key: key}")

    def test_child_argv_sets_and_drops_env(self):
        spec = base.LaunchSpec(adapter="x", env={"A": "1", "B": "two"}, env_drop=("C",))
        self.assertEqual(spec.child_argv(["run", "--x"]), ["env", "-u", "C", "A=1", "B=two", "run", "--x"])

    def test_engine_env_reaches_the_server_launch_on_top_of_the_adapters_own(self):
        spec = translate("vllm", "engine.env={VLLM_USE_RUST_FRONTEND: 1}", "engine.extra.vllm={api_key: sk-1}")
        self.assertEqual(
            {k: spec.env[k] for k in ("VLLM_USE_RUST_FRONTEND", "VLLM_SERVER_DEV_MODE")},
            {k: "1" for k in ("VLLM_USE_RUST_FRONTEND", "VLLM_SERVER_DEV_MODE")},
        )
        argv = spec.child_argv(list(spec.server_argv))
        self.assertIn("VLLM_USE_RUST_FRONTEND=1", argv[: argv.index(spec.server_argv[0])])
        # The key goes in the env, never on argv, where the startup log would print it.
        self.assertEqual((spec.env["VLLM_API_KEY"], "sk-1" in spec.server_argv), ("sk-1", False))

    def test_frozen(self):
        spec = base.LaunchSpec(adapter="x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.port = 1

    def test_unsupported_field_names_engine_and_field(self):
        err = base.UnsupportedField("vllm", "kv_cache_dtype", "no flag")
        self.assertEqual((err.engine, err.field), ("vllm", "kv_cache_dtype"))
        self.assertIn("kv_cache_dtype", str(err))


class ServerArgv(unittest.TestCase):
    def test_llama_is_the_vllm_serve_argv(self):
        spec = translate("vllm", "hardware.backend=cuda")
        expected = (
            "vllm serve <MODEL> --port 8000 --tensor-parallel-size 1 --dtype float16 --max-model-len 9216 "
            "--gpu-memory-utilization 0.9 --no-enable-prefix-caching --host 127.0.0.1 --enable-chunked-prefill "
            "--trust-remote-code --enable-prompt-tokens-details"
        )
        self.assertEqual(list(spec.server_argv), expected.split())
        self.assertEqual(spec.env, {"VLLM_SERVER_DEV_MODE": "1", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"})
        self.assertEqual((spec.health_path, spec.port), ("/health", 8000))

    def test_llama_is_the_sglang_launch_server_argv(self):
        spec = translate("sglang", "hardware.backend=cuda")
        expected = (
            "python3 -m sglang.launch_server --model-path <MODEL> --port 8000 --tp-size 1 --dtype float16 "
            "--context-length 9216 --mem-fraction-static 0.9 --disable-radix-cache --trust-remote-code "
            "--enable-metrics --enable-cache-report"
        )
        self.assertEqual(list(spec.server_argv), expected.split())
        self.assertEqual((spec.env, spec.health_path, spec.port, spec.api_key_env), ({}, "/health", 8000, ""))

    def test_each_setting_reaches_each_engine_under_its_own_flag(self):
        shared = ["engine.pp=2", "engine.ep=true", "engine.prefix_caching=true", "engine.max_running=48"]
        shared += ["engine.prefill_chunk_tokens=8192", "engine.revision=abc123"]
        cases = {
            "vllm": (
                ["engine.kv_cache_dtype=fp8", "engine.gpu_util=0.95", "engine.graph_max_batch=32"],
                "--pipeline-parallel-size 2 --kv-cache-dtype fp8 --gpu-memory-utilization 0.95 --max-num-seqs 48 "
                "--max-num-batched-tokens 8192 --revision abc123 "
                "--compilation-config.max_decode_cudagraph_capture_requests 32",
                ["--enable-expert-parallel", "--enable-prefix-caching"],
            ),
            "sglang": (
                [
                    "engine.tp=4",
                    "engine.kv_cache_dtype=fp8_e4m3",
                    "engine.cudagraph=false",
                    "engine.max_model_len=null",
                ],
                "--pp-size 2 --ep-size 4 --kv-cache-dtype fp8_e4m3 --max-running-requests 48 "
                "--chunked-prefill-size 8192 --revision abc123 --cuda-graph-backend-decode disabled "
                "--cuda-graph-backend-prefill disabled",
                [],
            ),
        }
        for engine, (own, expected, switches) in cases.items():
            with self.subTest(engine):
                argv = list(translate(engine, *shared, *own).server_argv)
                pairs = expected.split()
                self.assertEqual(flags(argv, *pairs[::2]), pairs[1::2])
                self.assertTrue(set(switches) <= set(argv))
                self.assertFalse({"--disable-radix-cache", "--context-length", "--disable-cuda-graph"} & set(argv))
        kwargs = translate("vllm", *shared).engine_kwargs
        expected = {
            "pipeline_parallel_size": 2,
            "max_num_seqs": 48,
            "max_num_batched_tokens": 8192,
            "revision": "abc123",
        }
        self.assertEqual({k: kwargs[k] for k in expected}, expected)
        self.assertIn("--enforce-eager", translate("vllm", "engine.cudagraph=false").server_argv)

    def test_what_the_yaml_leaves_unset_passes_no_flag(self):
        unset = {"gpu_util": None, "prefix_caching": None, "max_model_len": None}
        absent = {
            "vllm": "--gpu-memory-utilization --enable-prefix-caching --no-enable-prefix-caching --max-model-len "
            "--max-num-seqs --revision --pipeline-parallel-size --kv-cache-dtype",
            "sglang": "--mem-fraction-static --disable-radix-cache --context-length --max-running-requests "
            "--cuda-graph-max-bs-decode --revision --pp-size --ep-size --kv-cache-dtype",
        }
        for engine, names in absent.items():
            spec = base.get(engine).translate(engine_with(engine, **unset))
            with self.subTest(engine):
                self.assertFalse(set(names.split()) & set(spec.server_argv))
        kwargs = vllm_adapter.ADAPTER.translate(engine_with("vllm", **unset)).engine_kwargs
        self.assertFalse({"gpu_memory_utilization", "enable_prefix_caching", "max_model_len"} & set(kwargs))
        # The server reads the quantization from the checkpoint; in-process vLLM is told.
        glm = translate("vllm", name="glm53")
        self.assertEqual((glm.engine_kwargs["quantization"], "--quantization" in glm.server_argv), ("fp8", False))

    def test_kv_pool_and_graph_batch_flags(self):
        vllm = vllm_adapter.ADAPTER.translate(engine_with("vllm", kv_cache_tokens=819200, graph_max_batch=100))
        argv = list(vllm.server_argv)
        self.assertEqual(flags(argv, "--block-size", "--num-gpu-blocks-override"), ["64", "12800"])
        self.assertEqual(flags(argv, "--compilation-config.max_decode_cudagraph_capture_requests"), ["100"])
        # The deprecated --max-cudagraph-capture-size would cap vLLM's prefill graphs too.
        self.assertNotIn("--max-cudagraph-capture-size", argv)
        self.assertEqual((vllm.engine_kwargs["block_size"], vllm.engine_kwargs["num_gpu_blocks_override"]), (64, 12800))
        sglang_argv = list(
            sglang.ADAPTER.translate(engine_with("sglang", kv_cache_tokens=819200, graph_max_batch=100)).server_argv
        )
        self.assertEqual(flags(sglang_argv, "--max-total-tokens", "--cuda-graph-max-bs-decode"), ["819200", "100"])
        self.assertNotIn("--cuda-graph-max-bs-prefill", sglang_argv)

    def test_nsys_traces_each_kernel_inside_a_cuda_graph_into_the_run_dir(self):
        argv = list(vllm_adapter.ADAPTER.translate(config("engine.instrumentation=nsys"), Path("/abs/r")).server_argv)
        expected = "nsys profile -t cuda,nvtx --cuda-graph-trace=node -o /abs/r/nsys --force-overwrite=true"
        self.assertEqual(" ".join(argv[:8]), expected)
        self.assertEqual(Path(argv[6]).with_suffix(".nsys-rep").name, engine_side.TRACE_FILES["nsys"][0])

    def test_provisioned_venv_runs_its_own_vllm(self):
        spec = engine_spec_for("llama", sets=["hardware.backend=cuda", "hardware.provision.py=/venv/bin/python3"])
        self.assertEqual(list(spec.server_argv[:2]), ["/venv/bin/vllm", "serve"])

    def test_nsys_prefix_is_prof_sh(self):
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


class Refusals(unittest.TestCase):
    """A value an engine has no flag for, or would not take as given, stops the launch; it is never dropped."""

    def test_a_field_an_engine_cannot_carry_is_refused(self):
        cases = [
            ("vllm", ["engine.instrumentation=torch"], "instrumentation=torch"),
            ("vllm", ["engine.layers=2"], "layers=2"),
            ("vllm", ["engine.serving_style=afd:2a6f"], "serving_style=afd:2a6f"),
            ("vllm", {"kv_cache_tokens": 1000}, "blocks of 64 tokens"),
            ("vllm", {"graph_max_batch": 64, "max_running": 32}, "no decode batch over max_running=32"),
            ("vllm", {"graph_max_batch": 64, "prefill_chunk_tokens": 32}, "no batch over its token budget"),
            ("sglang", ["engine.serving_style=disagg:1p1d"], "serving_style=disagg:1p1d"),
            ("sglang", ["mode.return_outputs=text"], "return_outputs=text"),
            ("sglang", ["engine.extra.sglang={api_key: sk-1}"], "extra.sglang.api_key"),
            ("sglang", ["engine.kv_cache_dtype=fp8"], "SGLang takes one of"),
            ("sglang", {"graph_max_batch": 64, "max_running": 32}, "no decode batch over its request pool"),
        ]
        for engine, change, why in cases:
            with self.subTest(engine=engine, change=change), self.assertRaisesRegex(base.UnsupportedField, why):
                cfg = engine_with(engine, **change) if isinstance(change, dict) else config(*change, engine=engine)
                base.get(engine).translate(cfg)

    def test_abbreviated_or_non_string_keys_are_refused(self):
        # argparse reads --api-ke as --api-key; SGLang's keys keep SGLang's reason.
        for engine, extra, why in (
            ("vllm", {"api_ke": "sk"}, "extra.vllm.api_ke"),
            ("sglang", {"api_ke": "sk"}, "argv is not secret"),
            ("sglang", {"admin_api_key": "sk"}, "argv is not secret"),
            ("vllm", {"api_key": False}, "non-empty string"),
        ):
            with self.subTest(engine=engine, extra=extra), self.assertRaisesRegex(base.UnsupportedField, why):
                base.get(engine).translate(engine_with(engine, extra={engine: extra}))

    def test_an_extra_that_names_a_secret_is_refused(self):
        # Any local user reads argv, and each engine's startup log prints it.
        for engine, key in (("vllm", "hf_token"), ("vllm", "hf_tok"), ("sglang", "ssl_keyfile_password")):
            with self.subTest(engine=engine, key=key), self.assertRaisesRegex(base.UnsupportedField, "not secret"):
                base.get(engine).translate(engine_with(engine, extra={engine: {key: "hf_x"}}))

        extra = {
            "enable_forward_pass_metrics": True,
            "kt_max_deferred_experts_per_token": 2,
            "bucket_time_to_first_token": 0.5,
        }
        spec = sglang.ADAPTER.translate(engine_with("sglang", extra={"sglang": extra}))
        for key in extra:
            self.assertIn("--" + key.replace("_", "-"), spec.server_argv)

    def test_prefill_throttles_need_stock_settings(self):
        for engine, keys in (
            ("vllm", ("max_num_scheduled_tokens", "long_prefill_token_threshold", "prefill_schedule_interval")),
            ("sglang", ("prefill_decode_interval", "prefill_decode_interval_min_bs")),
        ):
            for key in keys:
                with self.subTest(engine=engine, key=key):
                    fields = {engine: {key: 4}}
                    cfg = engine_with(engine, extra=fields)
                    self.assertIn("--" + key.replace("_", "-"), base.get(engine).translate(cfg).server_argv)
                    with self.assertRaisesRegex(base.UnsupportedField, "matched"):
                        base.get(engine).translate(engine_with(engine, settings="matched", extra=fields))

    def test_an_extra_flag_follows_the_table_but_may_not_set_what_it_owns(self):
        refused = {
            "vllm": "kv_cache_dtype enable_expert_parallel max_num_seqs compilation_config.cudagraph_mode config "
            "no_enable_chunked_prefill device_memory_utilization optimization_level "
            "kv_cache_dtype_skip_layers quantization_config",
            "sglang": "quantization cuda_graph_max_bs_decode revision tp_size disable_decode_cuda_graph "
            "tensor_parallel_size config",
        }
        for engine, keys in refused.items():
            for extra in ({key: 1} for key in keys.split()):
                with (
                    self.subTest(engine=engine, extra=extra),
                    self.assertRaisesRegex(base.UnsupportedField, "a table field"),
                ):
                    base.get(engine).translate(engine_with(engine, extra={engine: extra}))
        for extra in ({"speculative_config": {"k": 1}}, {"tp": [1, 2]}, "notamapping"):
            with self.subTest(extra=extra), self.assertRaises(base.UnsupportedField):
                vllm_adapter.ADAPTER.translate(engine_with("vllm", extra={"vllm": extra}))
        # A flag that only starts with a table flag's name is the engine's own.
        vllm = vllm_adapter.ADAPTER.translate(
            engine_with("vllm", extra={"vllm": {"gdn_prefill_backend": "triton", "data_parallel_size": 2}})
        )
        self.assertEqual(list(vllm.server_argv[-4:]), ["--gdn-prefill-backend", "triton", "--data-parallel-size", "2"])
        self.assertEqual(vllm.engine_kwargs["gdn_prefill_backend"], "triton")
        extra = {"schedule_conservativeness": 0.8, "enable_hierarchical_cache": True, "x": False}
        argv = sglang.ADAPTER.translate(engine_with("sglang", extra={"sglang": extra})).server_argv
        self.assertEqual(list(argv[-3:]), ["--schedule-conservativeness", "0.8", "--enable-hierarchical-cache"])
        self.assertIn(
            "--no-enable-tf32-matmul", translate("sglang", "engine.extra.sglang.enable_tf32_matmul=false").server_argv
        )
        self.assertNotIn(
            "--no-aggregate-engine-logging",
            translate("vllm", "engine.extra.vllm.aggregate_engine_logging=false").server_argv,
        )
        with self.assertRaisesRegex(base.UnsupportedField, "dotted"):
            vllm_adapter.ADAPTER.translate(engine_with("vllm", extra={"vllm": {"speculative_config.x": False}}))
        # A false switch is turned off, not dropped: vLLM 0.34 turns async scheduling on when it is unset.
        spec = vllm_adapter.ADAPTER.translate(engine_with("vllm", extra={"vllm": {"async_scheduling": False}}))
        self.assertEqual(spec.server_argv[-1], "--no-async-scheduling")

    def test_table_flags_cover_every_emitted_flag(self):
        for adapter in (vllm_adapter, sglang):
            emitted = set()
            for row in adapter.FIELDS.values():
                for emit in row if isinstance(row, tuple) else (row,):
                    for value in (None, True, False, 1, 64, 0.5, "auto", "aggregated", "fp8"):
                        try:
                            out = emit(value)
                        except (base.UnsupportedField, TypeError, ValueError):
                            continue
                        # A dotted flag (--compilation-config.x) is its JSON flag's, as extra_fragments reads it.
                        named = out if isinstance(out, dict) else [a[2:].split(".")[0] for a in out if a[:2] == "--"]
                        emitted |= {name.replace("-", "_") for name in named}
            with self.subTest(adapter.__name__):
                self.assertEqual(emitted - adapter.TABLE_FLAGS, set())


class Drivers(unittest.TestCase):
    def test_each_run_reaches_its_engine_by_its_own_driver_and_endpoint(self):
        chat = mock.Mock(**{"requests.return_value": [Request([], 3, messages=[{"role": "user"}])]})
        for return_outputs in ("text", "logits"):
            cfg = config(f"mode.return_outputs={return_outputs}")
            self.assertFalse(vllm_adapter.ADAPTER.needs_server(cfg))
            spec = vllm_adapter.ADAPTER.translate(cfg)
            self.assertIsInstance(vllm_adapter.ADAPTER.driver(spec, launcher.NoServer(Path("r"))), InProcessDriver)
        for engine in ("vllm", "sglang"):
            cfg = config(engine=engine)
            spec = base.get(engine).translate(cfg)
            with self.subTest(engine):
                self.assertTrue(base.get(engine).needs_server(cfg))
                urls = [base.get(engine).driver(spec, SERVER, trace).url for trace in (None, chat)]
                self.assertEqual(
                    urls, [f"http://127.0.0.1:8000/v1/{path}" for path in ("completions", "chat/completions")]
                )
                self.assertIsInstance(base.get(engine).driver(spec, SERVER), HttpDriver)

    def test_the_launch_token_names_the_server_and_requests_keep_the_model_name(self):
        vllm = translate("vllm")
        tagged = launcher.tagged(vllm, "tok")
        self.assertEqual(tagged.server_argv[-3:], ("--served-model-name", "<MODEL>", "tok"))
        self.assertEqual(vllm_adapter.ADAPTER.driver(tagged, SERVER).model, "<MODEL>")
        # SGLang takes one served name, so the token replaces it.
        for spec, model in (
            (translate("sglang"), "<MODEL>"),
            (translate("sglang", "engine.extra.sglang={served_model_name: llama}"), "llama"),
        ):
            tagged = launcher.tagged(spec, "tok")
            self.assertEqual(tagged.server_argv[-2:], ("--served-model-name", "tok"))
            self.assertEqual(sglang.ADAPTER.driver(tagged, SERVER).model, model)

    def test_served_model_name_needs_its_full_flag(self):
        # tagged() puts the launch token after --served-model-name: a bare flag broke it, and an abbreviation hid it.
        for engine, extra in (("sglang", {"served_model_name": True}), ("vllm", {"served_model": "llama"})):
            with self.subTest(engine=engine, extra=extra), self.assertRaises(base.UnsupportedField):
                base.get(engine).translate(engine_with(engine, extra={engine: extra}))


def quettaserve_spec(name, cell, link="nvlink", sets=()):
    sets = ["allow_unverified=true", "hardware.backend=cuda", f"hardware.link_profile={link}", *sets]
    (cfg,) = loader.load(RUNS / f"{name}.yaml", sets, env={})
    return quettaserve.ADAPTER.translate(cfg, cell=cell)


DS = ["engine.model=/ckpt/ds", "engine.extra.quettaserve_config=/ckpt/ds/config.json"]
QW = ["engine.model=/ckpt/qw"]


class QuettaServe(unittest.TestCase):
    def test_a_deepseek_cell_is_one_batch_bench_run_with_the_link_pins(self):
        spec = quettaserve_spec("deepseek", (1024, 16), sets=DS)
        ds = {"DS_CFG": "/ckpt/ds/config.json", "DS_CKPT": "/ckpt/ds", "DS_WORLD": "8", "DS_TIMING_STEPS": "100"}
        ds.update(DS_BATCH="16", DS_BENCH_PROMPT="1024", DS_MAX_SEQ="1152")
        self.assertEqual(spec.env, {"XVAL_LINK_PROFILE": "nvlink", "NCCL_IB_DISABLE": "1", **ds})
        self.assertEqual(spec.env_drop, ("DS_LAYERS",))
        bench = "cargo test -p deepseek --test batch_bench --release -- --nocapture"
        self.assertEqual(" ".join(spec.bench_argv), bench)
        self.assertEqual(spec.log_header, ">>> ctx=1024 bs=16 world=8 max_seq=1152 link=nvlink nccl=auto/auto")
        pcie = quettaserve_spec("deepseek", (8192, 64), link="pcie", sets=DS).env
        self.assertEqual((pcie["NCCL_ALGO"], pcie["NCCL_PROTO"]), ("allreduce:tree;allgather:ring", "Simple"))

    def test_a_cell_result_must_echo_its_request(self):
        # A child asked for 1 layer that printed layers=13 once passed: the pattern matched layers=1 as a prefix.
        spec = quettaserve_spec("deepseek", (1024, 16), sets=[*DS, "engine.layers=1"])
        self.assertEqual((spec.env["DS_LAYERS"], spec.env_drop), ("1", ()))
        ok, cell = re.compile(spec.ok_pattern), (1024, 16, 8)
        line = "[batch_bench] world=8 bs=16 max_seq={} layers={} prompt=1024 steps=92: median 1.000 ms/step"
        self.assertTrue(drivers.is_cell_result(line.format(1152, 1), cell, ok))
        for seq, layers in ((1152, 13), (4096, 1)):
            with self.subTest(seq=seq, layers=layers), self.assertRaisesRegex(drivers.BenchFailed, "expected cell"):
                drivers.is_cell_result(line.format(seq, layers), cell, ok)

    def test_qwen_runs_rust_kernels_under_graphs_or_exact_kernels_eager(self):
        rust = quettaserve_spec("qwen3", (4096, 4), sets=QW)
        self.assertEqual((rust.env["QS_KERNELS"], rust.env["QW_MODE"], rust.ok_pattern), ("rust", "graph", "^LOOP "))
        exact = quettaserve_spec("qwen3", (1024, 1), sets=[*QW, "engine.extra.gdn_dir=/gdn"]).env
        self.assertEqual((exact["QS_KERNELS"], exact["QS_VLLM_GDN_DIR"], exact["QW_MODE"]), ("exact", "/gdn", "eager"))

    def test_fields_the_bench_cannot_carry_are_refused(self):
        refused = ["pp=2", "cudagraph=False", "prefix_caching=True", "serving_style=afd:2a6f"]
        for setting, shown in zip(
            ("engine.pp=2", "engine.cudagraph=false", "engine.prefix_caching=true", "engine.serving_style=afd:2a6f"),
            refused,
        ):
            with self.subTest(setting), self.assertRaisesRegex(base.UnsupportedField, shown):
                quettaserve_spec("deepseek", (1024, 1), sets=[*DS, setting])
        with self.assertRaisesRegex(base.UnsupportedField, "only batch_bench reads QW_LAYERS"):
            quettaserve_spec("qwen3", (4096, 4), sets=[*QW, "engine.layers=6"])
        with self.assertRaisesRegex(ConfigError, "DS_CFG"):
            quettaserve_spec("deepseek", (1024, 1), sets=["engine.model=/ckpt/ds"])
        # A grid's own 0.9 and prefix caching off are what it runs at either way.
        grid = ["engine.gpu_util=0.9", "engine.prefix_caching=false"]
        self.assertTrue(quettaserve_spec("deepseek", (1024, 1), sets=[*DS, *grid]).bench_argv)

    def test_cli_refuses_pp_on_quettaserve(self):
        sets = "engine.name=quettaserve engine.pp=2 engine.cudagraph=false engine.model=/x"
        argv = ["run", str(RUNS / "deepseek.yaml"), "--dry-run", "--allow-unverified"]
        argv += [a for item in [*sets.split(), "engine.extra.quettaserve_config=/c"] for a in ("--set", item)]
        with (
            self.assertRaises(SystemExit) as e,
            mock.patch.dict(os.environ, {}, clear=True),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cli.main(argv)
        self.assertIn("quettaserve: pp=2 has no launch flag", str(e.exception.code))


class ListenAddress(unittest.TestCase):
    def test_a_launched_server_listens_on_loopback_unless_its_container_has_a_network_of_its_own(self):
        # vLLM's dev mode mounts routes no API key guards, /collective_rpc among them.
        host = {
            ("vllm", "local", "cuda"): ["127.0.0.1"],
            ("vllm", "docker", "cuda"): [],  # every interface of its own network; docker publishes on loopback
            ("vllm", "docker", "tpu"): ["127.0.0.1"],  # a tpu container shares the host's network
            ("sglang", "local", "cuda"): [],  # SGLang's default is 127.0.0.1
            ("sglang", "docker", "cuda"): ["0.0.0.0"],
        }
        for (engine, launch, backend), want in host.items():
            sets = [f"hardware.launcher={launch}", f"hardware.backend={backend}", "hardware.visible_devices=0"]
            with self.subTest(engine=engine, launch=launch, backend=backend):
                image = ["engine.image=img"] if launch == "docker" else []
                argv = translate(engine, *sets, *image, "engine.dtype=bfloat16").server_argv
                self.assertEqual([v for flag, v in zip(argv, argv[1:]) if flag == "--host"], want)
        # An extra host repeating the loopback, as the serving probes pin it, is passed once.
        argv = vllm_adapter.ADAPTER.translate(engine_with("vllm", extra={"vllm": {"host": "127.0.0.1"}})).server_argv
        self.assertEqual([v for flag, v in zip(argv, argv[1:]) if flag == "--host"], ["127.0.0.1"])

    def test_a_non_loopback_host_is_refused(self):
        # vLLM binds every interface for a missing, empty or wildcard host, and argparse reads --hos as --host.
        for extra in ({"host": False}, {"host": "0.0.0.0"}, {"hos": "127.0.0.1"}):
            with self.subTest(extra=extra), self.assertRaises(base.UnsupportedField):
                vllm_adapter.ADAPTER.translate(engine_with("vllm", extra={"vllm": extra}))


# The loader refuses qwen without kv_bytes_per_token; it is not a launch field, so any value unblocks the snapshot.
UNBLOCK = {"qwen": ["engine.kv_bytes_per_token=1"]}


def engine_spec_for(name, env=None, sets=()):
    sets = [*PINNED, *UNBLOCK.get(name, ()), *sets]
    (cfg,) = loader.load(RUNS / f"{name}.yaml", sets, env=env or {})
    return vllm_adapter.ADAPTER.translate(cfg)


class GridDriver(unittest.TestCase):
    """mode.return_outputs picks how a grid run reaches vLLM."""

    def cfg(self, *sets):
        (cfg,) = loader.load(RUNS / "llama.yaml", [*PINNED, *sets], env={})
        return cfg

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

    def test_single_rank_has_no_custom_all_reduce(self):
        spec = quettaserve_spec("qwen3", (1024, 1), sets=[*QW, "engine.tp=1"])
        self.assertNotIn("QS_CUSTOM_AR", spec.env)
        self.assertIn(" ar=0 ", spec.log_header)


if __name__ == "__main__":
    unittest.main()
