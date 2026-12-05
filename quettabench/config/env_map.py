"""Environment variables to Config fields; the only os.environ reads and writes."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from quettabench.config.schema import ConfigError

FLAG_VALUES = {"1": True, "true": True, "yes": True, "on": True, "0": False, "false": False, "no": False, "off": False}


def _flag(raw):
    """On or off, in any case; any other value is refused, so a typo reads as neither."""
    try:
        return FLAG_VALUES[raw.strip().lower()]
    except KeyError:
        raise ValueError(raw) from None


def _attn_ffn(raw):
    """'attn=N,ffn=M' as afd:<N>a<M>f; a missing or extra key raises ValueError."""
    pools = dict(part.split("=", 1) for part in raw.split(","))
    if set(pools) != {"attn", "ffn"}:
        raise ValueError(raw)
    return f"afd:{int(pools['attn'])}a{int(pools['ffn'])}f"


# Two vars for one field with different values are refused.
CLASHES = {"QBENCH_TRACE": "QBENCH_CORPUS", "QBENCH_AFD": "QBENCH_SERVING_STYLE"}


# env var -> (Config path, converter, description).
ENV_MAP: dict[str, tuple[str, Callable[[str], Any], str]] = {
    "QBENCH_LINK_PROFILE": ("hardware.link_profile", str, "interconnect profile name"),
    "QBENCH_BACKEND": ("hardware.backend", str, "GPU backend override"),
    "QBENCH_PP": ("engine.pp", int, "pipeline-parallel size"),
    "QBENCH_EVAL_DECODE_POS": ("mode.eval_decode_pos", int, "decode position where ms/step is evaluated"),
    "QBENCH_CORPUS": ("workload.source", str, "prompt source: text corpus"),
    "QBENCH_TRACE": ("workload.source", str, "prompt source: trace"),
    "QBENCH_TRACE_ROOT": ("workload.trace_root", str, "where named traces live: s3://<bucket>[/<prefix>] or a folder"),
    "QBENCH_QUANT": ("engine.quant", str, "weight quantization"),
    "QBENCH_SERVING_STYLE": ("engine.serving_style", str, "serving style"),
    "QBENCH_AFD": ("engine.serving_style", _attn_ffn, "attention/FFN disaggregated pools"),
    "QBENCH_ALLOW_METHOD_MISMATCH": (
        "compare.allow_method_mismatch",
        _flag,
        "accept a table whose method differs from the header",
    ),
    "QBENCH_FIT_ATTEMPTS": ("mode.fit_attempts", int, "fit passes per grid cell, best r2 kept"),
    "PROMPT_MODE": ("workload.prompt_mode", str, "how prompts are built"),
    "GPU_UTIL": ("engine.gpu_util", float, "engine GPU memory fraction"),
    "ENABLE_EP": ("engine.ep", _flag, "expert parallelism on"),
    "NCCL_ALGO": ("hardware.collective.NCCL_ALGO", str, "NCCL algorithm pin"),
    "NCCL_PROTO": ("hardware.collective.NCCL_PROTO", str, "NCCL protocol pin"),
    # The caller's value beats the hardware yaml for the collective pins.
    "NCCL_P2P_LEVEL": ("hardware.collective.NCCL_P2P_LEVEL", str, "NCCL P2P level pin"),
    "NCCL_IB_DISABLE": ("hardware.collective.NCCL_IB_DISABLE", str, "NCCL InfiniBand off switch"),
    "NCCL_SOCKET_IFNAME": ("hardware.collective.NCCL_SOCKET_IFNAME", str, "NCCL socket interface pin"),
    "LLMSRV_NO_NVLS": ("hardware.collective.LLMSRV_NO_NVLS", str, "disables NVLink SHARP in the engine"),
    "LLMSRV_TWOSHOT_MIN_BYTES": (
        "hardware.collective.LLMSRV_TWOSHOT_MIN_BYTES",
        str,
        "engine two-shot allreduce size threshold",
    ),
    "QS_SHA": ("provenance.engine_sha", str, "QuettaServe commit"),
    "DS_ENGINE_SHA": ("provenance.engine_sha", str, "engine commit, used when QS_SHA is unset"),
    "CUDA_VISIBLE_DEVICES": ("hardware.visible_devices", str, "GPU ids the run may use"),
    "HF_HOME": ("hardware.hf_home", str, "Hugging Face cache dir"),
    # Not a field: input to backend auto-detection.
    "TPU_NAME": ("detect.tpu_name", str, "TPU name"),
    # Not a field: bench_sha where there is no .git (the docker image sets it).
    "QBENCH_SHA": ("detect.bench_sha", str, "bench commit baked into the docker image"),
}


def read_env(env=None, only=None):
    """Clashing vars with different values raise ConfigError."""
    if env is None:
        env = os.environ
    out: dict[str, Any] = {}
    for var, (path, convert, _) in ENV_MAP.items():
        if only is not None and var not in only:
            continue
        raw = env.get(var)
        if raw is None or raw == "":
            continue
        try:
            value = convert(raw)
        except ValueError:
            raise ConfigError(f"env {var}={raw!r}: not a valid {convert.__name__.lstrip('_')}") from None
        if path in out:
            if var in CLASHES and out[path] != value:
                raise ConfigError(f"env {CLASHES[var]} and {var} are both set; unset one")
            continue
        out[path] = value
    return out


# Inherited variables that change how a server runs: which libraries it loads, how it schedules, communicates
# and caches. A launched server sees these besides its LaunchSpec.env.
SERVER_ENV_PREFIXES = (
    "VLLM_",
    "SGLANG_",
    "SGL_",
    "NCCL_",
    "CUDA_",
    "PYTORCH_",
    "TORCH",
    "HF_",
    "TRANSFORMERS_",
    "OMP_",
    "LD_LIBRARY_PATH",
)
# Where a process keeps its caches and builds or writes debug output. Such a path may differ between runs and
# engines without affecting server parity or xval setup.
LOCATION_ENV = ("TORCH_HOME", "TORCH_EXTENSIONS_DIR", "HF_HOME", "HF_HUB_CACHE")
LOCATION_ENV_SUFFIXES = ("_CACHE_DIR", "_CACHE_PATH", "_CACHE_ROOT", "_DEBUG_FILE", "_DUMP_FILE")


def location_env(name) -> bool:
    return name in LOCATION_ENV or name.endswith(LOCATION_ENV_SUFFIXES)


# What a controlled launch (hardware.server_env=controlled) takes from the shell; everything else is left out.
CONTROLLED_ENV_NAMES = ("PATH", "HOME", "USER", "LANG", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "PYTHONPATH")
CONTROLLED_ENV_PREFIXES = (
    "CUDA_",
    "NCCL_",
    "NVSHMEM_",
    "UCX_",
    "VLLM_",
    "SGLANG_",
    "SGL_",
    "HF_",
    "TRANSFORMERS_",
    "TORCH",
    "PYTORCH_",
    "TRITON_",
    "FLASHINFER_",
    "OMP_",
)


def controlled_server_env():
    """Filter the shell down to what a controlled (env -i) launch passes on."""
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if k in CONTROLLED_ENV_NAMES or k.startswith(CONTROLLED_ENV_PREFIXES)
    }


def server_env():
    """The inherited variables a launched server runs with, for run.json provenance."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(SERVER_ENV_PREFIXES)}


def cache_home() -> Path:
    """$XDG_CACHE_HOME, or ~/.cache when it is unset."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def torchrun_rank():
    rank = os.environ.get("RANK")
    return int(rank) if rank not in (None, "") else None


# Empty CUDA and ROCr masks hide those devices. Several other runtimes still auto-discover
# with empty selectors, so the engine must also select CPU before platform/plugin initialization.
CPU_SERVER_ENV = {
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

DEVICE_SELECTORS = ("_VISIBLE_DEVICES", "_VISIBLE_CORES", "_VISIBLE_CHIPS", "_VISIBLE_MODULES")
DEVICE_PREFIXES = ("MUSA_", "MLU_", "XPU_")


def cpu_server_env(configured):
    """Hide inherited and configured vendor selectors, then set the runtime-specific CPU choices."""
    names = sorted(os.environ.keys() | configured.keys())
    cleared = {name: "" for name in names if name.endswith(DEVICE_SELECTORS) or name.startswith(DEVICE_PREFIXES)}
    return {**cleared, **CPU_SERVER_ENV}


def apply_cpu_server_env():
    """Recheck in the server interpreter, where image-only device selectors are finally visible."""
    os.environ.update(cpu_server_env({}))


def with_env(values):
    """For a child that takes a secret through env rather than argv."""
    return {**os.environ, **{k: str(v) for k, v in values.items()}}


def export(values):
    """Returns the names set."""
    names = []
    for var, value in values.items():
        if value:
            os.environ[var] = str(value)
            names.append(var)
    return names
