"""What a running server actually got, as opposed to what the yaml asked for: its process's argv and environment,
the version it reports (version_url) and what it answers on /v1/models, and the settings its startup log reports and
the lines in it that say it failed. Call observe_server() once the server is healthy; run.json keeps the result as
provenance.server_observed."""

import glob
import os
import re
from collections.abc import Callable
from pathlib import Path

from quettabench.config.schema import MATCHED
from quettabench.engines.launcher import served_models, server_version, version_url
from quettabench.metrics.results import redact, redact_argv

# The startup log's settings are in its first lines; a long run's log can run to gigabytes.
LOG_HEAD_BYTES = 4 << 20

# A setting is read from the first line one of its patterns matches, the patterns tried in order, and parsed from
# that line's groups.
Pattern = str | tuple[str, ...]

# Flags that give a server a KV tier in host memory beside its GPU pool, as each startup log lists them: vLLM 0.34.0's
# KV offloading or a KV connector among its non-default args (config/vllm.py:1072-1105); SGLang 0.5.23's hierarchical
# cache, LMCache, FlexKV or a radix cache backend of its own in its server_args (srt/arg_groups/fields/memory.py:90-101,
# 256-275).
VLLM_CPU_KV = re.compile(r"'kv_offloading_size'|'kv_transfer_config'")
SGLANG_CPU_KV = re.compile(
    r"'(?:enable_hierarchical_cache|enable_lmcache|enable_flexkv)': True|'radix_cache_backend': '"
)


# vLLM startup log lines (0.31, 0.34). max_running is read as passed, from the non-default args line, or where
# speculative decoding lowers it: 0.34 logs the max_num_seqs it resolves only at debug level. The largest decode CUDA
# graph is read from the engine config line, 0.34's max_decode_cudagraph_capture_requests or else 0.31's one shared
# cap: the args line holds the cap as asked, which vLLM lowers to max_num_seqs (config/vllm.py:2655-2660).
VLLM_LOG_SETTINGS: dict[str, tuple[Pattern, Callable]] = {
    "tensor_parallel_size": (r"tensor_parallel_size=(\d+)", int),
    "pipeline_parallel_size": (r"pipeline_parallel_size=(\d+)", int),
    "data_parallel_size": (r"data_parallel_size=(\d+)", int),
    "expert_parallel": (r"enable_expert_parallel=(True|False)", lambda v: v == "True"),
    "chunked_prefill": (r"(?:enable_chunked_prefill|chunked_prefill_enabled)=(True|False)", lambda v: v == "True"),
    "prefix_caching": (r"enable_prefix_caching=(True|False)", lambda v: v == "True"),
    "speculative_config": (r"speculative_config=(None|\w+\([^()]*\)|\{[^{}]*\})", str),
    "cudagraph_capture_sizes": (
        r"""['"]cudagraph_capture_sizes['"]: \[([\d, ]*)\]""",
        lambda v: [int(x) for x in v.split(",") if x.strip()],
    ),
    "max_running": (
        (r"Overriding max_num_active_seqs from \d+ to (\d+)", r"(?:'max_num_seqs': |max_num_seqs=)(\d+)"),
        int,
    ),
    "prefill_chunk_tokens": (r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)", int),
    "graph_max_batch": (
        (
            r"compilation_config=\{.*'max_decode_cudagraph_capture_requests': (\d+)",
            r"compilation_config=\{.*'max_cudagraph_capture_size': (\d+)",
        ),
        int,
    ),
    "kv_pool_fit": (
        r"Overriding num_gpu_blocks=(\d+) with num_gpu_blocks_override=(\d+)",
        lambda measured, pinned: {"pinned": int(pinned), "measured": int(measured)},
    ),
    "cpu_kv_tier": (r"non-default args: (\{.*\})", lambda args: bool(VLLM_CPU_KV.search(args))),
}
# SGLang logs its resolved ServerArgs as a dict (`server_args={'tp_size': 4, ...}`) and the target model's
# decode graph sizes as `Capture target decode CUDA graph end. bs=[...]` (`target verify` under spec decoding;
# 0.5.23 model_executor/model_runner_components/cuda_graph_setup.py:750-792), whose largest compare takes as the
# decode graph cap. A pool cap its memory cannot hold is logged with the tokens it holds
# (mem_cache/kv_cache_configurator.py:3099-3104); one it can, rounded down to the page size (sglang.logged_pool).
SGLANG_LOG_SETTINGS: dict[str, tuple[Pattern, Callable]] = {
    "tensor_parallel_size": (r"'tp_size': (\d+)", int),
    "pipeline_parallel_size": (r"'pp_size': (\d+)", int),
    "data_parallel_size": (r"'dp_size': (\d+)", int),
    "expert_parallel": (r"'ep_size': (\d+)", lambda v: int(v) > 1),
    # -1 turns chunked prefill off.
    "chunked_prefill": ((r"\bchunked_prefill_size=(-?\d+)", r"'chunked_prefill_size': (-?\d+)"), lambda v: int(v) > 0),
    "prefix_caching": (r"'disable_radix_cache': (True|False)", lambda v: v == "False"),
    "speculative_config": (r"'speculative_algorithm': ([^,}]+)", lambda v: v.strip("'")),
    "cudagraph_capture_sizes": (
        r"Capture target (?:decode|verify) CUDA graph end\. bs=\[([\d, ]*)\]",
        lambda v: [int(x) for x in v.split(",") if x.strip()],
    ),
    # The scheduler's resolved limits (`max_total_num_tokens=..., chunked_prefill_size=..., max_running_requests=...`),
    # not server_args, where None means a default the scheduler fills in later.
    "max_running": (r"\bmax_running_requests=(\d+)", int),
    "prefill_chunk_tokens": (r"\bchunked_prefill_size=(-?\d+)", int),
    "kv_pool_fit": (
        r"max_total_tokens=(\d+) is larger than the profiled value (\d+)",
        lambda pinned, measured: {"pinned": int(pinned), "measured": int(measured)},
    ),
    "page_size": (r"'page_size': (\d+)", int),
    "cpu_kv_tier": (r"server_args=(\{.*\})", lambda args: bool(SGLANG_CPU_KV.search(args))),
}
LOG_SETTINGS = {"vllm": VLLM_LOG_SETTINGS, "sglang": SGLANG_LOG_SETTINGS}
# Lines after which a server is not the engine its flags describe. SGLang 0.5.23: a manager process died ("Scheduler
# hit an exception", srt/managers/scheduler.py:6372, and the tokenizer, detokenizer and data-parallel managers alike),
# or a JIT kernel failed to build and a slower path took its place ("Failed to load JIT ... kernel", kernels/ops/).
# vLLM 0.34.0: a worker or the engine core failed ("WorkerProc hit an exception.",
# v1/executor/multiproc_executor.py:1223; "Worker proc %s died unexpectedly", :404-409; "EngineCore encountered a fatal
# error.", v1/engine/core.py:1759, 3089), its CUDA kernel extension did not import ("Failed to import from
# vllm._C_stable_libtorch", platforms/cuda.py:287-289), FlashInfer's kernels are off for want of a toolchain
# (utils/flashinfer.py:107-112), or MNNVL collectives fell back to NCCL
# (distributed/device_communicators/custom_all_reduce.py:430-434, 450-454).
LOG_FAILURES = {
    "sglang": re.compile(r"hit an exception|Failed to load JIT"),
    "vllm": re.compile(
        r"WorkerProc hit an exception|Worker proc \S+ died unexpectedly|EngineCore encountered a fatal error"
        r"|Failed to import from vllm\._C|FlashInfer kernels are disabled|failed on at least one rank; falling back"
    ),
}
# Lines a server prints once per engine (per data-parallel rank): every match, in order. SGLang prints no maximum
# concurrency line.
KV_TOKENS = {
    "vllm": re.compile(r"\b\w+ KV cache size: ([\d,]+) tokens"),
    "sglang": re.compile(r"max_total_num_tokens=(\d+)"),
}
MAX_CONCURRENCY = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x")


def log_settings(path, adapter) -> dict:
    """Read the parallel and cache settings from the server's startup log, for run.json."""
    if adapter not in LOG_SETTINGS:
        return {"why": f"qbench reads no startup log settings for {adapter}"}
    try:
        with open(path, "rb") as f:
            text = f.read(LOG_HEAD_BYTES).decode("utf-8", "replace")
    except OSError as e:
        return {"why": f"no server log: {e.strerror}"}
    out = {}
    for name, (patterns, parse) in LOG_SETTINGS[adapter].items():
        found = (re.search(p, text) for p in ((patterns,) if isinstance(patterns, str) else patterns))
        m = next((m for m in found if m), None)
        out[name] = parse(*m.groups()) if m else None
    out["kv_cache_tokens"] = [int(m.group(1).replace(",", "")) for m in KV_TOKENS[adapter].finditer(text)] or None
    out["max_concurrency"] = [
        {"tokens_per_request": int(m.group(1).replace(",", "")), "x": float(m.group(2))}
        for m in MAX_CONCURRENCY.finditer(text)
    ] or None
    return out


def unmatched(engine, log, pool) -> list[str]:
    """Each MATCHED setting an engine.settings=matched run asked for that the server's startup log does not report,
    or reports otherwise. pool is what the log reports for engine.kv_cache_tokens (the adapter's logged_pool), which
    every data-parallel rank's line must show; a pool the server says its memory cannot hold fails as well."""
    if "why" in log:
        return [log["why"]]
    off = []
    for name in MATCHED:
        asked, got = getattr(engine, name), log.get(name)
        held = bool(got) and all(reported == pool for reported in got) if name == "kv_cache_tokens" else got == asked
        if not held:
            read_as = f" (read as {pool})" if name == "kv_cache_tokens" and pool != asked else ""
            off.append(f"{name} {asked!r} asked{read_as}, the startup log reports {got!r}")
    fit = log.get("kv_pool_fit")
    if fit and fit["pinned"] > fit["measured"]:
        off.append(f"the KV pool pinned, {fit['pinned']}, is over the {fit['measured']} the server's memory holds")
    return off


def log_failures(path, adapter, start=0) -> tuple[list | None, int]:
    """The server log's lines from byte start on that say the server failed (LOG_FAILURES), and the byte after the
    last whole line read, where the next look starts; (None, start) when qbench knows no such lines for the engine or
    cannot read the log."""
    if adapter not in LOG_FAILURES:
        return None, start
    found, end = [], start
    try:
        with open(path, "rb") as f:
            f.seek(start)
            for raw in f:
                if not raw.endswith(b"\n"):
                    break  # still being written; the next look reads it whole
                end += len(raw)
                line = raw.decode("utf-8", "replace")
                if LOG_FAILURES[adapter].search(line):
                    found.append(line.strip())
    except OSError:
        return None, start
    return found, end


def listening_pid(port) -> int | None:
    """Find the server process on a port qbench did not start (attach)."""
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            cols = row.split()
            # 0A is TCP_LISTEN.
            if len(cols) > 9 and cols[3] == "0A" and int(cols[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(f"socket:[{cols[9]}]")
    pids = []
    for fd_dir in glob.glob("/proc/[0-9]*/fd") if inodes else ():
        try:
            entries = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in entries:
            try:
                if os.readlink(os.path.join(fd_dir, fd)) in inodes:
                    pids.append(int(fd_dir.split("/")[2]))
                    break
            except OSError:
                continue
    return min(pids) if pids else None


def process_argv_and_env(pid) -> dict:
    """Record what a server process actually runs with, secrets redacted."""
    try:
        argv = [a.decode(errors="replace") for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
        pairs = [
            e.decode(errors="replace").partition("=")
            for e in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            if e
        ]
    except OSError as e:
        return {"pid": pid, "why": f"/proc/{pid} unreadable: {e.strerror}"}
    return {"pid": pid, "argv": redact_argv(argv), "env": redact({k: v for k, _, v in pairs})}


def observe_server(endpoint, adapter, pid=None, log=None, container="", headers=None) -> dict:
    """Observe the running server for run.json; pass pid and log when qbench started it."""
    out: dict = {
        "version": server_version(version_url(endpoint, adapter), 10, headers),
        "models": served_models(endpoint + "/v1/models", 10, headers),
    }
    if container:
        out["process"] = {"why": f"the server runs in container {container}; its argv and env are the container's"}
    else:
        pid = pid or listening_pid(int(endpoint.rsplit(":", 1)[1]))
        out["process"] = (
            process_argv_and_env(pid) if pid else {"why": "no process of this user listens on the server's port"}
        )
    out["log"] = log_settings(log, adapter) if log else {"why": "no server log: qbench did not start the server"}
    return out
