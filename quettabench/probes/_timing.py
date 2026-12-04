"""Probe device layer (backend, sync, names, event timing), CUDA-graph replay and NCU durations."""

from __future__ import annotations

import csv
import importlib.util
import io
import re
import statistics as st
import subprocess
import sys
import time
from collections.abc import Callable
from typing import TypeVar

import torch

Reduced = TypeVar("Reduced")


def backend() -> str:
    """cuda, rocm, cpu, or tpu / neuron when their torch plugin is installed (probes refuse those)."""
    if torch.cuda.is_available():
        return "rocm" if torch.version.hip else "cuda"
    for name, module in (("tpu", "torch_xla"), ("neuron", "torch_neuronx")):
        if importlib.util.find_spec(module):
            return name
    return "cpu"


def require_backend(what: str, *supported: str) -> None:
    if backend() not in supported:
        raise SystemExit(f"{what} runs on {', '.join(supported)}, not {backend()}")


def require_ncu() -> None:
    if backend() != "cuda":
        raise SystemExit(f"--ncu needs cuda; the {backend()} kernel profiler (rocprofv3) is not wired yet")


def device() -> str:
    """ROCm builds of torch use the cuda device type."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def l2_bytes() -> int:
    """0 without a GPU."""
    return getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) if torch.cuda.is_available() else 0


def device_capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability()


def device_count() -> int:
    return torch.cuda.device_count()


def set_device(index: int) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_device(index)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def time_once_ms(fn) -> float:
    """One synced call; the caller runs any barrier first."""
    if not torch.cuda.is_available():
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1000.0
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


def event_time_us(fn, warmup: int, reps: int, reduce: Callable[[list[float]], Reduced]) -> Reduced:
    """Warmup calls, then reduce over reps timed calls."""
    for _ in range(warmup):
        fn()
    sync()
    return reduce([time_once_ms(fn) * 1000.0 for _ in range(reps)])


def loop_time_us(call, iters: int, warmup: int) -> float:
    """Per-call time of back-to-back calls timed as one span."""
    for _ in range(warmup):
        call()
    sync()

    def span():
        for _ in range(iters):
            call()

    return time_once_ms(span) / iters * 1000.0


def graph_time_us(fn, *, warmup: int = 10, reps: int = 50, reduce=min, min_calls: int = 1) -> float:
    """fn must be shape-static with inputs pre-allocated; without a GPU it is eager timing.

    Each graph holds at least min_calls calls of fn.
    """
    if not torch.cuda.is_available():
        return event_time_us(fn, warmup, reps, reduce)
    for _ in range(3):
        fn()
    # Capture iters ops per graph to amortize the ~6us launch.
    torch.cuda.synchronize()
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    fn()
    e0.record()
    torch.cuda.synchronize()
    est_us = s0.elapsed_time(e0) * 1000.0
    iters = max(min_calls, 32 if est_us < 30.0 else (8 if est_us < 200.0 else 1))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)

    # No shared pool: one pool handle dies with the first graph and trips a CUDACachingAllocator assert.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    del g
    return reduce(ts) / iters


def graph_median_us(fn, **kw) -> float:
    return graph_time_us(fn, reduce=st.median, **kw)


# --csv implies --print-units base (ns for a time); any other prefix is scaled to us all the same.
TIME_UNITS_TO_US = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3}


class NcuMiss(RuntimeError):
    """ncu could not profile this one shape (the profiled process failed, or ncu did): the next shape may profile."""


def ncu_or_miss(label, measure):
    """measure() for one shape, or None after an ncu MISS line naming why, so a sweep goes on to its next shape."""
    try:
        value = measure()
    except NcuMiss as e:
        print(f"  ncu MISS {label}: {e}", flush=True)
        return None
    if value is None:
        print(f"  ncu MISS {label}: no kernel it times was parsed", flush=True)
    return value


def ncu_kernel_metrics(inner: str, ncu_bin: str, metrics: tuple[str, ...]) -> list[tuple[str, dict[str, float]]]:
    """One (kernel name, {metric: value}) per profiled launch, in launch order; a time metric is in us. No counter
    access stops the sweep, since no shape can profile; any other failure is this shape's NcuMiss."""
    cmd = [
        ncu_bin,
        "--csv",
        "--metrics",
        ",".join(metrics),
        "--target-processes",
        "all",
        sys.executable,
        "-c",
        inner,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    lines = result.stdout.splitlines()
    # ncu names the cause on an ==ERROR== line on either stream, and may still exit 0 with the profiled process.
    errors = [line.strip() for line in (*lines, *result.stderr.splitlines()) if "==ERROR==" in line]
    if denied := next((line for line in errors if "ERR_NVGPUCTRPERM" in line), None):
        raise RuntimeError(f"ncu: {denied}")
    if errors:
        raise NcuMiss(errors[0])
    if result.returncode:
        raise NcuMiss(f"ncu exited {result.returncode}: {result.stderr.strip() or result.stdout.strip()}")
    hdr = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if hdr is None:
        return []
    launches: dict[str, tuple[str, dict[str, float]]] = {}
    for r in csv.DictReader(io.StringIO("\n".join(lines[hdr:]))):
        if r.get("Metric Name") not in metrics:
            continue
        raw = r["Metric Value"].strip()
        if raw.lower() in ("n/a", ""):
            continue
        value = float(raw.replace(",", ""))
        value *= TIME_UNITS_TO_US.get(r.get("Metric Unit") or "", 1.0)
        launches.setdefault(r["ID"], (r.get("Kernel Name", ""), {}))[1][r["Metric Name"]] = value
    return list(launches.values())


def ncu_kernel_durations(inner: str, ncu_bin: str) -> list[tuple[str, float]]:
    return [
        (name, values["gpu__time_duration.sum"])
        for name, values in ncu_kernel_metrics(inner, ncu_bin, ("gpu__time_duration.sum",))
        if "gpu__time_duration.sum" in values
    ]


def ncu_metric_names(ncu_bin: str) -> set[str]:
    """Full metric names, including the rollups available on the target GPU."""
    result = subprocess.run(
        [ncu_bin, "--query-metrics", "--query-metrics-mode", "all"], capture_output=True, text=True, check=True
    )
    return set(re.findall(r"^\s*([a-z][a-z0-9]*__[a-z0-9_]+(?:\.[a-z0-9_]+)+)\b", result.stdout, re.MULTILINE))


def ncu_min_op_us(inner: str, ncu_bin: str, reps: int, exclude: tuple[str, ...] = ("at::",)) -> float | None:
    """Per-invocation sum of the op's kernels (minus `exclude`), min over reps."""
    durs = [us for kn, us in ncu_kernel_durations(inner, ncu_bin) if not any(t in kn for t in exclude)]
    if not durs or reps <= 0 or len(durs) % reps != 0:
        return None
    n = len(durs) // reps
    groups = [sum(durs[i * n : (i + 1) * n]) for i in range(reps)]
    return min(groups)
