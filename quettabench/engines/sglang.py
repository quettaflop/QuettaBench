"""SGLang adapter: one field table gives the `python -m sglang.launch_server` argv (flags as of SGLang 0.5.23)."""

from pathlib import Path

from quettabench.config.schema import ConfigError
from quettabench.engines import launcher
from quettabench.engines.base import (
    EngineAdapter,
    LaunchSpec,
    UnsupportedField,
    extra_fragments,
    flag,
    managed_cpu_server,
    matching_flag,
    normalized_extra,
    nsys_argv,
    read_by_name,
    register,
    unless,
)
from quettabench.engines.drivers import HttpDriver
from quettabench.engines.vllm import chat_requests

SERVER_MODULE = "sglang.launch_server"
# Metrics mounts /metrics; cache report puts usage.prompt_tokens_details.cached_tokens in every reply.
SERVER_FLAGS = ("--trust-remote-code", "--enable-metrics", "--enable-cache-report")
# The choices SGLang's server_args.py accepts; anything else stops the server at argument parsing.
DTYPES = ("auto", "half", "float16", "bfloat16", "float", "float32")
KV_CACHE_DTYPES = ("auto", "fp8_e5m2", "fp8_e4m3", "mxfp8", "bf16", "bfloat16", "nvfp4", "fp4_mx_block16")


def one_of(choices, field_name, name, default=None):
    """The flag when the value is one SGLang accepts, nothing at default; anything else is refused before launch."""

    def to_argv(v):
        if v == default:
            return []
        if v not in choices:
            raise UnsupportedField("sglang", f"{field_name}={v}", f"SGLang takes one of {', '.join(choices)}")
        return [name, str(v)]

    return to_argv


def cuda_graphs(v):
    """The per-phase backends replace the deprecated --disable-cuda-graph; both phases off is what it did."""
    return [] if v else ["--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled"]


def aggregated_only(v):
    if v != "aggregated":
        raise UnsupportedField("sglang", f"serving_style={v}", "no launch splits the GPUs into pools")
    return []


# EngineCfg field -> argv fragment; a None value leaves SGLang's own default. ep is a switch here and a size in SGLang,
# so translate adds it with tp.
FIELDS = {
    "model": flag("--model-path"),
    "port": flag("--port"),
    "tp": flag("--tp-size"),
    "pp": unless(1, "--pp-size"),
    "ep": lambda v: [],
    "dtype": one_of(DTYPES, "dtype", "--dtype"),
    "kv_cache_dtype": one_of(KV_CACHE_DTYPES, "kv_cache_dtype", "--kv-cache-dtype", default="auto"),
    "quant": lambda v: [],  # server reads it from the checkpoint
    "max_model_len": unless(None, "--context-length"),
    "gpu_util": unless(None, "--mem-fraction-static"),
    "prefix_caching": lambda v: ["--disable-radix-cache"] if v is False else [],
    # A cap: a pool the memory cannot hold comes out smaller (srt/mem_cache/kv_cache_configurator.py:3096-3105).
    "kv_cache_tokens": unless(None, "--max-total-tokens"),
    "cudagraph": cuda_graphs,
    "serving_style": aggregated_only,
    "max_running": unless(None, "--max-running-requests"),
    "prefill_chunk_tokens": unless(None, "--chunked-prefill-size"),
    "graph_max_batch": unless(None, "--cuda-graph-max-bs-decode"),  # 0.5.23 splits --cuda-graph-max-bs by phase
    "revision": unless(None, "--revision"),
}

# SGLang takes these keys on argv only, and its startup log prints its server_args with them.
KEY_FLAGS = ("api_key", "admin_api_key")

# Every flag the table and translate can set, whether or not this run's value emits one: engine.extra may not set
# them (law 5). quantization belongs to engine.quant, which SGLang reads from the checkpoint.
CPU_FLAGS = frozenset({"device"})
TABLE_FLAGS = frozenset(
    {
        *KEY_FLAGS,
        "model_path",
        "port",
        "host",
        "tp_size",
        "pp_size",
        "ep_size",
        "dtype",
        "kv_cache_dtype",
        "quantization",
        "context_length",
        "mem_fraction_static",
        "disable_radix_cache",
        "disable_cuda_graph",
        "cuda_graph_backend_decode",
        "cuda_graph_backend_prefill",
        "max_running_requests",
        "chunked_prefill_size",
        "cuda_graph_max_bs_decode",
        "revision",
        "max_total_tokens",
        # Second ways to CUDA graphs on, off and their decode sizes (srt/arg_groups/fields/exec_.py:606-690).
        "cuda_graph_config",
        "disable_decode_cuda_graph",
        "disable_prefill_cuda_graph",
        "cuda_graph_bs_decode",
        "debug_cuda_graph",
        # A whole file of flags, merged under the command line's (srt/server_args.py:683-690,
        # srt/utils/server_args_config_parser.py:75-105), and the parallel sizes' aliases
        # (srt/arg_groups/fields/parallel.py:45-64, 281-286).
        "config",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "expert_parallel_size",
    }
)


MATCHED_PREFILL = {"prefill_decode_interval", "prefill_decode_interval_min_bs"}
# SGLang 0.5.23 arg_groups/fields declares these BooleanOptionalAction; ordinary bool fields use store_true.
NEGATABLE = {
    "--dcp-replicate-q-proj",
    "--dllm-fdfo",
    "--enable-decoder-swa-bounded-replay",
    "--enable-dsa-fused-indexer",
    "--enable-fused-qk-norm-rope",
    "--enable-tf32-matmul",
    "--enable-tp-lm-head-all-to-all",
    "--experts-shared-outer-loras",
    "--lora-strict-loading",
    "--mm-enable-dp-encoder",
    "--ple-offload-embedding",
    "--speculative-enable-w4a4-mxfp4-megamoe",
}


def bool_flag(name, value):
    if value:
        return [name]
    return ["--no-" + name[2:]] if name in NEGATABLE else []


class SglangAdapter(EngineAdapter):
    name = "sglang"
    supports = frozenset(FIELDS) | {
        "extra",
        "instrumentation",
        "nsys_start_s",
        "nsys_length_s",
        "image",
        "env",
        "settings",
    }

    def translate(self, cfg, run_dir=None):
        self.refuse_unsupported(cfg)
        engine = cfg.engine
        if engine.model is None:
            raise ConfigError("sglang: engine.model is required to launch")
        if engine.instrumentation == "torch":
            raise UnsupportedField("sglang", "instrumentation=torch", "no profiler env var in the repo")
        if engine.layers is not None:
            raise UnsupportedField(
                "sglang",
                f"layers={engine.layers}",
                "layer-truncated runs load a truncated checkpoint dir as engine.model",
            )
        if cfg.mode.return_outputs != "none":
            raise UnsupportedField(
                "sglang", f"return_outputs={cfg.mode.return_outputs}", "qbench builds no SGLang engine in-process"
            )
        if None not in (engine.graph_max_batch, engine.max_running) and engine.graph_max_batch > engine.max_running:
            raise UnsupportedField(
                "sglang",
                f"graph_max_batch={engine.graph_max_batch}",
                f"SGLang captures no decode batch over its request pool, max_running={engine.max_running} "
                "(srt/model_executor/runner/base_cuda_graph_runner.py:78-101)",
            )
        extra = normalized_extra("sglang", engine.extra.get("sglang", {}))
        for key in extra:
            flag = matching_flag(key, KEY_FLAGS)
            if flag:
                raise UnsupportedField(
                    "sglang",
                    f"extra.sglang.{key}",
                    f"SGLang reads its key from --{flag.replace('_', '-')} only, and argv is not secret",
                )
        argv = [a for name, to_argv in FIELDS.items() for a in to_argv(getattr(engine, name))]
        if engine.ep:
            argv += ["--ep-size", str(engine.tp)]
        env = {str(k): str(v) for k, v in engine.env.items()}
        module = ["-m", SERVER_MODULE]
        cpu_flags: frozenset[str] = frozenset()
        if managed_cpu_server(cfg):
            if env.get("SGLANG_PLATFORM"):
                raise UnsupportedField(
                    "sglang", f"env.SGLANG_PLATFORM={env['SGLANG_PLATFORM']}", "use the native platform for CPU serving"
                )
            argv += ["--device", "cpu"]
            env.update(SGLANG_USE_CPU_ENGINE="1", SGLANG_PLATFORM="")
            module = [str(Path(__file__).resolve().parents[1] / "sglang_cpu.py")]
            cpu_flags = CPU_FLAGS
        if launcher.own_network(cfg):
            # SGLang binds 127.0.0.1 by default, which a container's published port does not reach.
            argv += ["--host", "0.0.0.0"]
        argv += SERVER_FLAGS
        taken = {a[2:].replace("-", "_") for a in argv if a.startswith("--")}
        matched_prefill = MATCHED_PREFILL if engine.settings == "matched" else ()
        extra_argv, _ = extra_fragments("sglang", extra, taken | TABLE_FLAGS | cpu_flags, bool_flag, matched_prefill)
        if cpu_flags and any(
            "--use-ray".startswith(arg.partition("=")[0].replace("_", "-"))
            for arg in extra_argv
            if arg.startswith("--")
        ):
            raise UnsupportedField(
                "sglang", "extra.sglang.use_ray", "SGLang Ray reserves a GPU for each CPU server rank"
            )
        py = cfg.hardware.provision.get("py") or "python3"
        server = [py, *module, *argv, *extra_argv]
        if engine.instrumentation == "nsys":
            server = nsys_argv(cfg, run_dir) + server
        return LaunchSpec(
            adapter=self.name,
            server_argv=tuple(server),
            env=env,
            health_path="/health",
            served_name=str(read_by_name("sglang", extra, "served_model_name") or engine.model),
            single_served_name=True,
            port=engine.port,
            image=engine.image,
            instrumentation=engine.instrumentation,
            timeout_s=cfg.mode.timeout,
        )

    def needs_server(self, cfg):
        """Every run, a grid included: SGLang is only reached over HTTP."""
        return True

    def logged_pool(self, engine, log):
        """SGLang 0.5.23 rounds a pool its cap sets down to its page size (srt/mem_cache/kv_cache_configurator.py:
        3212-3227, srt/model_executor/pool_configurator.py:649-653), the page its server_args state: 1 on CUDA unless
        an attention backend needs more, 64 under trtllm_mha and 128 under fa4 on SM100 (srt/arg_groups/overrides.py:
        1174-1187, 1273-1296, 1341-1363)."""
        page = log.get("page_size") or 1
        return engine.kv_cache_tokens // page * page

    def driver(self, spec, handle, trace=None):
        endpoint = "chat" if chat_requests(trace) else "completions"
        path = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
        return HttpDriver(
            endpoint,
            "sglang",
            url=handle.endpoint + path,
            model=spec.served_name,
            timeout=spec.timeout_s,
            accelerator=getattr(handle, "backend", "cuda"),
        )


ADAPTER = register(SglangAdapter())
