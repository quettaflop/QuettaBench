#!/usr/bin/env python3
"""Softmax timing of the kernels that run it on its own: the sampler's and MoE routing's."""

from __future__ import annotations

import argparse
import functools
import statistics as st

import torch

from quettabench.probes import _timing
from quettabench.probes._timing import event_time_us, graph_median_us
from quettabench.probes.base import Probe, ProbeRow, add_output_args, run_recorded

TABLES = ("standalone",)
DTYPE_BYTES = {"bfloat16": 2, "float32": 4}
# Llama-2, Llama-3, Qwen2/Qwen3 and Gemma-3 vocabularies.
VOCABS = [32000, 128256, 151936, 262144]
SAMPLER_BATCH = [1, 8, 32, 128, 256, 512]
# (n_experts, top_k) of Mixtral, OLMoE and Qwen3-MoE, and a 256-expert router.
ROUTERS = [(8, 2), (64, 8), (128, 8), (256, 8)]
ROUTING_DECODE = [1, 8, 32, 128, 256]
ROUTING_PREFILL = [1024, 4096, 8192, 16384]
REPS, WARMUP = 30, 5

time_call = functools.partial(event_time_us, warmup=WARMUP, reps=REPS, reduce=st.median)


def softmax_bytes(rows, cols, in_dtype):
    """One read of the input and one float32 write, as softmax(dtype=float32) moves them."""
    return rows * cols * (DTYPE_BYTES[in_dtype] + DTYPE_BYTES["float32"])


def topk_softmax_bytes(rows, cols, top_k, in_dtype):
    """Gating read, then fp32 weights and two int32 index tensors written; no workspace below 257 experts."""
    return rows * cols * DTYPE_BYTES[in_dtype] + rows * top_k * 12


def gb_per_s(nbytes, us):
    """Bytes per us is MB/s; a thousandth of it is GB/s."""
    return round(nbytes / us / 1e3, 1) if us > 0 else None


def topk_softmax_call(tokens, n_experts, top_k, in_dtype, dev):
    """vLLM's MoE routing kernel on random gating logits, outputs allocated once; moe.py fits it too.

    Raises ImportError where vLLM is not installed.
    """
    # Imported here: vLLM is optional and only the routing rows call it.
    import vllm
    from vllm import _custom_ops as ops

    gating = torch.randn(tokens, n_experts, device=dev, dtype=getattr(torch, in_dtype))
    weights = torch.empty(tokens, top_k, device=dev, dtype=torch.float32)
    ids = torch.empty(tokens, top_k, device=dev, dtype=torch.int32)
    token_expert = torch.empty_like(ids)
    return (lambda: ops.topk_softmax(weights, ids, token_expert, gating, True)), vllm.__version__


def standalone_points():
    for vocab in VOCABS:
        for batch in SAMPLER_BATCH:
            for dtype in DTYPE_BYTES:
                yield "standalone", "sampler", "torch.softmax", "decode", batch, vocab, None, dtype
    for n_experts, top_k in ROUTERS:
        for phase, axis in (("decode", ROUTING_DECODE), ("prefill", ROUTING_PREFILL)):
            for tokens in axis:
                for dtype in DTYPE_BYTES:
                    yield "standalone", "routing", "torch.softmax", phase, tokens, n_experts, None, dtype
                    yield "standalone", "routing", "vllm.topk_softmax", phase, tokens, n_experts, top_k, dtype


class SoftmaxProbe(Probe):
    """One row per standalone point."""

    def __init__(self, a):
        self.a = a
        self.dev = torch.device(_timing.device())

    def grid(self):
        a = self.a
        if "standalone" in a.tables:
            yield from standalone_points()

    def run_point(self, point):
        table, *rest = point
        return self.standalone(*rest)

    def standalone(self, op, impl, phase, rows, cols, top_k, in_dtype):
        a = self.a
        # Decode routing runs inside vLLM's CUDA graph; the sampler runs after it, eager (gpu_model_runner.py:4566).
        timing = "graph_replay" if (op, phase) == ("routing", "decode") else "eager"
        key = {"op": op, "impl": impl, "phase": phase, "rows": rows, "cols": cols, "top_k": top_k}
        key |= {"in_dtype": in_dtype, "out_dtype": "float32"}
        table = f"softmax/{a.gpu_label}_standalone.csv"
        value: dict = {}
        try:
            if impl == "vllm.topk_softmax":
                fn, value["vllm_version"] = topk_softmax_call(rows, cols, top_k, in_dtype, self.dev)
                nbytes = topk_softmax_bytes(rows, cols, top_k, in_dtype)
            else:
                x = torch.randn(rows, cols, device=self.dev, dtype=getattr(torch, in_dtype))
                fn = lambda: torch.softmax(x, dim=-1, dtype=torch.float32)  # noqa: E731
                nbytes = softmax_bytes(rows, cols, in_dtype)
            us = graph_median_us(fn) if timing == "graph_replay" else time_call(fn)
        except (ImportError, AttributeError, RuntimeError) as e:
            print(f"  skip {impl} {op} {phase} {rows}x{cols} {in_dtype}: {type(e).__name__}: {e}", flush=True)
            return ProbeRow("softmax", table, key, {"skipped": f"{type(e).__name__}: {e}"}, timing)
        _timing.empty_cache()
        print(f"{impl} {op} {phase} {rows}x{cols} {in_dtype}: {us:.2f} us", flush=True)
        value |= {"latency_us": round(us, 3), "bytes": nbytes, "gb_per_s": gb_per_s(nbytes, us)}
        return ProbeRow("softmax", table, key, value, timing)


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_output_args(ap)
    ap.add_argument(
        "--tables",
        default="standalone",
        help=f"comma-separated, of {', '.join(TABLES)}",
    )
    a = ap.parse_args(argv)
    a.tables = [t.strip() for t in a.tables.split(",") if t.strip()]
    unknown = [t for t in a.tables if t not in TABLES]
    if unknown:
        ap.error(f"unknown --tables {unknown}; use {','.join(TABLES)}")
    _timing.require_backend("softmax", "cuda", "rocm")
    print(f"[softmax] {_timing.device_name()} | tables={','.join(a.tables)}", flush=True)
    n = SoftmaxProbe(a).run()
    print(f"[softmax] {n} rows under softmax/{a.gpu_label}_*.csv", flush=True)


if __name__ == "__main__":
    run_recorded(main, "softmax")
