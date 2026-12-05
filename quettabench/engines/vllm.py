"""vLLM adapter: one field table gives the `vllm serve` argv and in-process kwargs."""

from pathlib import Path

from quettabench.config import env_map
from quettabench.config.schema import ConfigError
from quettabench.engines import launcher
from quettabench.engines.base import (
    EngineAdapter,
    LaunchSpec,
    UnsupportedField,
    extra_fragments,
    flag,
    kw,
    kw_when,
    managed_cpu_server,
    normalized_extra,
    nothing,
    nsys_argv,
    read_by_name,
    register,
    switch,
    switch_off,
    unless,
)
from quettabench.engines.drivers import HttpDriver, InProcessDriver
from quettabench.workloads.grid import GridTrace
from quettabench.workloads.sessions import SessionTrace

SERVER_CMD = "serve"
# --enable-prompt-tokens-details puts cached_tokens in each usage block, as SGLang's --enable-cache-report does.
SERVER_FLAGS = ("--enable-chunked-prefill", "--trust-remote-code", "--enable-prompt-tokens-details")
SERVER_ENV = {
    "VLLM_SERVER_DEV_MODE": "1",  # mounts /reset_prefix_cache
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",  # sizes KV after graph capture
}
KWARGS = {"disable_log_stats": True, "trust_remote_code": True}
# extra.vllm.api_key goes in this env var: the startup log would print --api-key.
API_KEY_ENV = "VLLM_API_KEY"


def aggregated_only(v):
    if v != "aggregated":
        raise UnsupportedField("vllm", f"serving_style={v}", "no launch splits the GPUs into pools")
    return {}


# vLLM 0.34.0 sizes its KV pool in blocks of 64 tokens by default (config/cache.py:185). A pool asked for in tokens
# reaches it as a block count, so the adapter also pins the block size the count is in, which vLLM keeps as given
# (platforms/interface.py:777-791).
BLOCK_TOKENS = 64


def kv_pool(v):
    """engine.kv_cache_tokens as the block count vLLM allocates in place of the one it profiles
    (v1/core/kv_cache_planning.py:288-294, 1612-1633)."""
    if v is None:
        return {}
    if v % BLOCK_TOKENS:
        raise UnsupportedField(
            "vllm", f"kv_cache_tokens={v}", f"vLLM holds its KV pool in blocks of {BLOCK_TOKENS} tokens"
        )
    return {"block_size": BLOCK_TOKENS, "num_gpu_blocks_override": v // BLOCK_TOKENS}


# engine.graph_max_batch caps vLLM 0.34.0's decode CUDA graphs in requests, as SGLang's --cuda-graph-max-bs-decode
# caps its own: the deprecated --max-cudagraph-capture-size would also cap its prefill and mixed graphs, in tokens
# (config/vllm.py:2598-2670). Its request grid ends at the cap, so any size up to max_num_seqs is captured as asked
# (config/vllm.py:2655-2660, config/compilation.py:78-86, 122-126).
DECODE_GRAPHS = "max_decode_cudagraph_capture_requests"


# EngineCfg field -> (argv fragment, kwargs fragment). A None value leaves vLLM's own default.
FIELDS = {
    "model": (lambda v: [], kw("model")),  # positional
    "port": (flag("--port"), nothing),
    "tp": (flag("--tensor-parallel-size"), kw("tensor_parallel_size")),
    "pp": (unless(1, "--pipeline-parallel-size"), kw("pipeline_parallel_size")),
    "ep": (switch("--enable-expert-parallel"), kw_when("enable_expert_parallel", bool)),
    "dtype": (flag("--dtype"), kw("dtype")),
    "kv_cache_dtype": (unless("auto", "--kv-cache-dtype"), kw_when("kv_cache_dtype", lambda v: v != "auto")),
    "quant": (lambda v: [], kw_when("quantization", bool)),  # server reads it from the checkpoint
    "max_model_len": (unless(None, "--max-model-len"), kw_when("max_model_len", lambda v: v is not None)),
    "gpu_util": (unless(None, "--gpu-memory-utilization"), kw_when("gpu_memory_utilization", lambda v: v is not None)),
    "prefix_caching": (
        lambda v: [] if v is None else ["--enable-prefix-caching" if v else "--no-enable-prefix-caching"],
        kw_when("enable_prefix_caching", lambda v: v is not None),
    ),
    "kv_cache_tokens": (
        lambda v: [a for k, n in kv_pool(v).items() for a in ("--" + k.replace("_", "-"), str(n))],
        kv_pool,
    ),
    "cudagraph": (
        switch_off("--enforce-eager"),
        lambda v: {} if v else {"compilation_config": {"cudagraph_mode": "NONE"}},
    ),
    "serving_style": (lambda v: [], aggregated_only),
    "max_running": (unless(None, "--max-num-seqs"), kw_when("max_num_seqs", lambda v: v is not None)),
    "prefill_chunk_tokens": (
        unless(None, "--max-num-batched-tokens"),
        kw_when("max_num_batched_tokens", lambda v: v is not None),
    ),
    "graph_max_batch": (
        unless(None, f"--compilation-config.{DECODE_GRAPHS}"),
        lambda v: {} if v is None else {"compilation_config": {DECODE_GRAPHS: v}},
    ),
    "revision": (unless(None, "--revision"), kw_when("revision", lambda v: v is not None)),
}


def spellings(flags) -> frozenset:
    """Each flag with the other names vLLM 0.34.0's parser takes for a switch: --no-<flag>, and --disable-x for
    --enable-x and back (utils/argparse_utils.py:120-144, 179)."""
    named = set(flags)
    for name in flags:
        for prefix, inverse in (("enable_", "disable_"), ("disable_", "enable_")):
            if name.startswith(prefix):
                named.add(inverse + name.removeprefix(prefix))
    return frozenset(named | {"no_" + name for name in named})


# Every flag the table can set, whether or not this run's value emits one, in every spelling: engine.extra may not set
# them (law 5), so an xval cannot give one engine fp8 KV or a quantization through its extra block.
TABLE_FLAGS = spellings(
    {
        "model",
        "port",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "enable_expert_parallel",
        "dtype",
        "kv_cache_dtype",
        "quantization",
        "quantization_config",
        "max_model_len",
        "gpu_memory_utilization",
        "enable_prefix_caching",
        "enforce_eager",
        "max_num_seqs",
        "max_num_batched_tokens",
        "revision",
        "block_size",
        "num_gpu_blocks_override",
        "compilation_config",
        # SERVER_FLAGS, which every launch carries
        "enable_chunked_prefill",
        "trust_remote_code",
        "enable_prompt_tokens_details",
        # Other inputs vLLM's parser takes that would override a setting a row owns.
        "config",
        "device_memory_utilization",
        "kv_cache_memory_bytes",
        "enable_extensible_kv_cache",
        "max_num_active_seqs",
        "optimization_level",
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
        # Keeps named layers' KV cache out of kv_cache_dtype (config/cache.py:292-294).
        "kv_cache_dtype_skip_layers",
        "api_key",
    }
)


MATCHED_PREFILL = spellings({"max_num_scheduled_tokens", "long_prefill_token_threshold", "prefill_schedule_interval"})
# vLLM 0.34 engine/arg_utils.py uses store_true for these extras and BooleanOptionalAction for dataclass bools.
STORE_TRUE = {"--aggregate-engine-logging", "--data-parallel-multi-port-external-lb"}


def bool_flag(name, value):
    if "." in name:
        if not value:
            raise UnsupportedField("vllm", f"extra.vllm.{name[2:]}", "false is unsupported for a dotted flag")
        return [name + "=true"]
    if value:
        return [name]
    return [] if name in STORE_TRUE else ["--no-" + name[2:]]


class VllmAdapter(EngineAdapter):
    name = "vllm"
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
            raise ConfigError("vllm: engine.model is required to launch")
        if engine.instrumentation == "torch":
            raise UnsupportedField("vllm", "instrumentation=torch", "no profiler env var in the repo")
        if engine.layers is not None:
            raise UnsupportedField(
                "vllm",
                f"layers={engine.layers}",
                "layer-truncated runs load a truncated checkpoint dir as engine.model",
            )
        # The matched pool is read back from vLLM's KV cache size line (logged_pool).
        if engine.settings == "matched" and engine.attention == "hybrid":
            raise ConfigError(
                "vllm: engine.settings=matched cannot read a hybrid model's KV pool back: the startup log counts its "
                "requests over several KV cache groups"
            )
        graphs = engine.graph_max_batch
        if None not in (graphs, engine.max_running) and graphs > engine.max_running:
            raise UnsupportedField(
                "vllm",
                f"graph_max_batch={graphs}",
                f"vLLM captures no decode batch over max_running={engine.max_running} (config/vllm.py:2655-2660)",
            )
        if None not in (graphs, engine.prefill_chunk_tokens) and graphs > engine.prefill_chunk_tokens:
            raise UnsupportedField(
                "vllm",
                f"graph_max_batch={graphs}",
                f"vLLM captures no batch over its token budget, prefill_chunk_tokens={engine.prefill_chunk_tokens} "
                "(config/vllm.py:2681-2690)",
            )
        argv, kwargs = [], dict(KWARGS)
        for name, (to_argv, to_kwargs) in FIELDS.items():
            value = getattr(engine, name)
            argv += to_argv(value)
            kwargs.update(to_kwargs(value))
        extra = normalized_extra("vllm", engine.extra.get("vllm", {}))
        api_key = read_by_name("vllm", extra, "api_key")
        extra.pop("api_key", None)
        matched_prefill = MATCHED_PREFILL if engine.settings == "matched" else ()
        extra_argv, extra_kwargs = extra_fragments("vllm", extra, set(kwargs) | TABLE_FLAGS, bool_flag, matched_prefill)
        kwargs.update(extra_kwargs)
        env = {**SERVER_ENV, **{str(k): str(v) for k, v in engine.env.items()}}
        if api_key is not None:
            env[API_KEY_ENV] = api_key
        host = read_by_name("vllm", extra, "host")
        if host not in (None, "127.0.0.1"):
            raise UnsupportedField("vllm", f"extra.vllm.host={host}", "a server listens on 127.0.0.1 only")
        listen = [] if launcher.own_network(cfg) or host else ["--host", "127.0.0.1"]
        py = cfg.hardware.provision.get("py")
        vllm_bin = str(Path(py).with_name("vllm")) if py else "vllm"
        executable = [vllm_bin]
        if managed_cpu_server(cfg):
            # v0.31 and v0.34 honor the target. Earlier builds can still resolve an accelerator.
            env["VLLM_TARGET_DEVICE"] = "cpu"
            executable = [py or "python3", str(Path(__file__).resolve().parents[1] / "vllm_cpu.py")]
        server = [*executable, SERVER_CMD, engine.model, *argv, *listen, *SERVER_FLAGS, *extra_argv]
        if engine.instrumentation == "nsys":
            server = nsys_argv(cfg, run_dir) + server
        return LaunchSpec(
            adapter=self.name,
            server_argv=tuple(server),
            engine_kwargs=kwargs,
            env=env,
            health_path="/health",
            served_name=str(read_by_name("vllm", extra, "served_model_name") or engine.model),
            api_key_env=API_KEY_ENV,
            port=engine.port,
            image=engine.image,
            instrumentation=engine.instrumentation,
            timeout_s=cfg.mode.timeout,
        )

    def check_scoring_loader(self, spec) -> None:
        # In-process export overrides the shell only for nonempty engine.env entries.
        env = {**env_map.server_env(), **{k: v for k, v in spec.env.items() if v}}
        if env.get("VLLM_MODEL_REDIRECT_PATH"):
            raise ValueError("VLLM_MODEL_REDIRECT_PATH can redirect the vLLM scoring checkpoint")
        if (
            env.get("VLLM_USE_MODELSCOPE", "").strip().lower() in ("1", "true")
            and not Path(spec.engine_kwargs["model"]).is_dir()
        ):
            raise ValueError("VLLM_USE_MODELSCOPE can redirect the vLLM scoring checkpoint")
        # The table owns the launch settings. Of the extras, only the served name and the checked format are supported.
        unknown = spec.engine_kwargs.keys() - TABLE_FLAGS - KWARGS.keys() - {"served_model_name", "load_format"}
        if unknown:
            raise ValueError(f"unverified vLLM scoring option: {', '.join(sorted(unknown))}")
        loader = spec.engine_kwargs.get("load_format", "auto")
        if loader not in ("auto", "safetensors"):
            raise ValueError(f"vLLM load_format={loader!r} has no verified checkpoint selection")

    def needs_server(self, cfg):
        """A grid run with mode.return_outputs builds vllm.LLM itself."""
        return cfg.mode.grid is None or cfg.mode.return_outputs == "none"

    def logged_pool(self, engine, log):
        """vLLM 0.34.0 logs its pool as its blocks over the blocks one request of its max_model_len takes, times that
        length, rounded down (v1/core/kv_cache_utils.py:1082-1115, 1141-1175; v1/kv_cache_interface.py:654-659): below
        the tokens pinned when the length is no multiple of the block. The length is the one the log states beside the
        pool, the model's own when engine.max_model_len is unset; None when the log states none."""
        lengths = [c["tokens_per_request"] for c in log.get("max_concurrency") or ()]
        if not lengths:
            return None
        per_request = -(-lengths[0] // BLOCK_TOKENS)
        return int(engine.kv_cache_tokens // BLOCK_TOKENS / per_request * lengths[0])

    def driver(self, spec, handle, trace=None):
        """InProcessDriver when nothing was launched."""
        if handle.endpoint is None:
            return InProcessDriver(spec)
        endpoint = "chat" if chat_requests(trace) else "completions"
        path = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
        return HttpDriver(
            endpoint,
            url=handle.endpoint + path,
            model=spec.engine_kwargs.get("served_model_name") or spec.engine_kwargs["model"],
            api_key=spec.env.get(API_KEY_ENV, "test"),
            timeout=spec.timeout_s,
            accelerator=getattr(handle, "backend", "cuda"),
        )


def chat_requests(trace):
    if trace is None or isinstance(trace, GridTrace):
        return False
    if isinstance(trace, SessionTrace):
        return True
    requests = trace.requests()
    return bool(requests) and all(r.messages and not r.prompt_token_ids for r in requests)


ADAPTER = register(VllmAdapter())
