"""vLLM adapter: one field table gives the `vllm serve` argv and in-process kwargs."""

from pathlib import Path

from quettabench.config.schema import ConfigError
from quettabench.engines.base import (
    EngineAdapter,
    LaunchSpec,
    UnsupportedField,
    extra_fragments,
    flag,
    kw,
    kw_when,
    nothing,
    nsys_argv,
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


# EngineCfg field -> (argv fragment, kwargs fragment).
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
    "gpu_util": (flag("--gpu-memory-utilization"), kw("gpu_memory_utilization")),
    "prefix_caching": (
        lambda v: ["--enable-prefix-caching" if v else "--no-enable-prefix-caching"],
        kw("enable_prefix_caching"),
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
        unless(None, "--max-cudagraph-capture-size"),
        kw_when("max_cudagraph_capture_size", lambda v: v is not None),
    ),
    "revision": (unless(None, "--revision"), kw_when("revision", lambda v: v is not None)),
}

# Every flag the table can set, whether or not this run's value emits one: engine.extra may not set them (law 5),
# so an xval cannot give one engine fp8 KV or a quantization through its extra block.
TABLE_FLAGS = frozenset(
    {
        "model",
        "port",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "enable_expert_parallel",
        "dtype",
        "kv_cache_dtype",
        "quantization",
        "max_model_len",
        "gpu_memory_utilization",
        "enable_prefix_caching",
        "no_enable_prefix_caching",
        "enforce_eager",
        "max_num_seqs",
        "max_num_batched_tokens",
        "max_cudagraph_capture_size",
        "revision",
        # SERVER_FLAGS, which every launch carries
        "enable_chunked_prefill",
        "trust_remote_code",
        "enable_prompt_tokens_details",
    }
)


class VllmAdapter(EngineAdapter):
    name = "vllm"
    supports = frozenset(FIELDS) | {"extra", "instrumentation", "nsys_start_s", "nsys_length_s", "image", "env"}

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
        argv, kwargs = [], dict(KWARGS)
        for name, (to_argv, to_kwargs) in FIELDS.items():
            value = getattr(engine, name)
            argv += to_argv(value)
            kwargs.update(to_kwargs(value))
        extra = engine.extra.get("vllm", {})
        extra_argv, extra_kwargs = extra_fragments("vllm", extra, set(kwargs) | TABLE_FLAGS)
        kwargs.update(extra_kwargs)
        env = {**SERVER_ENV, **{str(k): str(v) for k, v in engine.env.items()}}
        if extra.get("api_key") is not None:
            env[API_KEY_ENV] = str(extra["api_key"])
        py = cfg.hardware.provision.get("py")
        vllm_bin = str(Path(py).with_name("vllm")) if py else "vllm"
        server = [vllm_bin, SERVER_CMD, engine.model, *argv, *SERVER_FLAGS, *extra_argv]
        if engine.instrumentation == "nsys":
            server = nsys_argv(cfg, run_dir) + server
        return LaunchSpec(
            adapter=self.name,
            server_argv=tuple(server),
            engine_kwargs=kwargs,
            env=env,
            health_path="/health",
            served_name=str(extra.get("served_model_name") or engine.model),
            api_key_env=API_KEY_ENV,
            port=engine.port,
            image=engine.image,
            instrumentation=engine.instrumentation,
            timeout_s=cfg.mode.timeout,
        )

    def needs_server(self, cfg):
        """A grid run with mode.return_outputs builds vllm.LLM itself."""
        return cfg.mode.grid is None or cfg.mode.return_outputs == "none"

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
    """A session trace goes to chat unless its prompts are hash blocks, which are token ids."""
    if trace is None or isinstance(trace, GridTrace):
        return False
    if isinstance(trace, SessionTrace):
        return not any(r.block_ids is not None for r in trace.requests())
    requests = trace.requests()
    return bool(requests) and all(r.messages and not r.prompt_token_ids for r in requests)


ADAPTER = register(VllmAdapter())
