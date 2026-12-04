#!/usr/bin/env python3
"""Softmax timing: standalone softmax kernels, attention with softmax as its own pass, the fused kernel's pipe mix.

Softmax inside a fused attention kernel has no kernel boundary, so nothing here gives it a time: the split table
times an unfused stand-in beside the fused kernel, and the mix table reports instruction shares.
"""

from __future__ import annotations

import argparse
import functools
import importlib.metadata
import os
import statistics as st

import torch

from quettabench.probes import _timing
from quettabench.probes._timing import event_time_us, graph_median_us
from quettabench.probes.base import Probe, ProbeRow, add_output_args, run_recorded

TABLES = ("standalone", "attention_split", "attention_mix")
DTYPE_BYTES = {"bfloat16": 2, "float32": 4}
# Llama-2, Llama-3, Qwen2/Qwen3 and Gemma-3 vocabularies.
VOCABS = [32000, 128256, 151936, 262144]
SAMPLER_BATCH = [1, 8, 32, 128, 256, 512]
# (n_experts, top_k) of Mixtral, OLMoE and Qwen3-MoE, and a 256-expert router.
ROUTERS = [(8, 2), (64, 8), (128, 8), (256, 8)]
ROUTING_DECODE = [1, 8, 32, 128, 256]
ROUTING_PREFILL = [1024, 4096, 8192, 16384]
REPS, WARMUP = 30, 5
# NCU replays every kernel once per metric pass, hence a curated prefill axis beside flash_attn's NCU decode axes.
SEQ_NCU = [512, 2048, 8192]
NCU_REPS = 5  # Calls per point; the cheapest is warm steady state.
DURATION = "gpu__time_duration.sum"
# ncu metric -> attention_mix column. exp runs as MUFU.EX2 on the XU pipe, which also runs conversions and rsqrt.
MIX_METRICS = {
    DURATION: "duration_us",
    "sm__inst_executed.sum": "inst_executed",
    "sm__inst_executed_pipe_xu.sum": "xu_inst",
    "sm__inst_executed_pipe_fma.sum": "fma_inst",
    "sm__inst_executed_pipe_alu.sum": "alu_inst",
    "sm__inst_executed_pipe_tensor.sum": "tensor_inst",
    "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active": "xu_pipe_inst_pct",
    "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active": "fma_pipe_inst_pct",
    "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active": "alu_pipe_inst_pct",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active": "tensor_pipe_cycles_pct",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active": "fma_pipe_cycles_pct",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active": "alu_pipe_cycles_pct",
    "sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_active": "xu_pipe_cycles_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.pct_of_peak_sustained_elapsed": "shared_throughput_pct",
}
# Named in the Nsight Compute docs or NVIDIA's training material; the rest follow the documented pipe names and
# rollups but were not checked against an installed ncu. Each run keeps only those its ncu lists.
VERIFIED_METRICS = (DURATION, "sm__inst_executed.sum", "sm__inst_executed_pipe_tensor.sum")
UNVERIFIED_METRICS = tuple(m for m in MIX_METRICS if m not in VERIFIED_METRICS)
PIPES = ("xu", "fma", "alu", "tensor")

time_call = functools.partial(event_time_us, warmup=WARMUP, reps=REPS, reduce=st.median)


def softmax_bytes(rows, cols, in_dtype):
    """What softmax(dtype=float32) moves: a non-float32 input is first cast to a float32 copy (read it, write that),
    then softmax reads float32 and writes float32 (ATen's fused half-to-float path takes only float16 on CUDA, and no
    row here is float16), so a bfloat16 row's time and bytes include the cast."""
    cast = DTYPE_BYTES[in_dtype] + DTYPE_BYTES["float32"] if in_dtype != "float32" else 0
    return rows * cols * (cast + 2 * DTYPE_BYTES["float32"])


def topk_softmax_bytes(rows, cols, top_k, in_dtype):
    """Gating read, then fp32 weights and two int32 index tensors written; no workspace below 257 experts."""
    return rows * cols * DTYPE_BYTES[in_dtype] + rows * top_k * 12


def gb_per_s(nbytes, us):
    """Bytes per us is MB/s; a thousandth of it is GB/s."""
    return round(nbytes / us / 1e3, 1) if us > 0 else None


def vllm_version():
    """The installed vLLM distribution's version; None without one."""
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def topk_softmax_call(tokens, n_experts, top_k, in_dtype, dev):
    """vLLM's MoE routing kernel on random gating logits, outputs allocated once; moe.py fits it too.

    Raises ImportError where vLLM is not installed, and RuntimeError where its topk_softmax takes no renormalize
    argument (pyproject allows vLLM builds from before it had one), so both callers record the kernel as skipped.
    """
    # Imported here: vLLM is optional and only the routing rows call it.
    from vllm import _custom_ops as ops

    gating = torch.randn(tokens, n_experts, device=dev, dtype=getattr(torch, in_dtype))
    weights = torch.empty(tokens, top_k, device=dev, dtype=torch.float32)
    ids = torch.empty(tokens, top_k, device=dev, dtype=torch.int32)
    token_expert = torch.empty_like(ids)

    def call():
        return ops.topk_softmax(weights, ids, token_expert, gating, True)

    try:
        call()
    except TypeError as e:
        raise RuntimeError(f"this vLLM's topk_softmax takes no renormalize argument ({e})") from None
    return call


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


def unfused_gb(a, q_len, kv, batch):
    """Every tensor the split allocates: both K/V copies (the fused layout and the unfused one), the scores and the
    timed softmax's output, the query, the fused query and the unfused and fused outputs."""
    kv_bytes = 2 * 2 * batch * kv * a.n_kv_heads * a.head_dim * 2
    score_bytes = 2 * batch * a.n_heads * q_len * kv * 2
    query_and_output_bytes = 4 * batch * a.n_heads * q_len * a.head_dim * 2
    return (kv_bytes + score_bytes + query_and_output_bytes) / 1e9


def attention_points(a, table, ncu_axes=False):
    """flash_attn's decode axes (its NCU axes for the mix table); prefill is one sequence of each length."""
    # Imported here: flash_attn imports vLLM's flash kernel, which only the attention tables need.
    from quettabench.probes import flash_attn

    kv_axis = [int(x) for x in a.kv_axis.split(",")] if a.kv_axis else None
    batch_axis = [int(x) for x in a.batch_axis.split(",")] if a.batch_axis else None
    for kv in kv_axis or (flash_attn.KV_NCU if ncu_axes else flash_attn.KV_AXIS):
        for batch in batch_axis or (flash_attn.BATCH_NCU if ncu_axes else flash_attn.BATCH_AXIS):
            if unfused_gb(a, 1, kv, batch) <= a.max_mem_gb:
                yield table, "decode", kv, batch
    for seq in SEQ_NCU if ncu_axes else flash_attn.SEQ_AXIS:
        if unfused_gb(a, seq, seq, 1) <= a.max_mem_gb:
            yield table, "prefill", seq, 1


def split_value(qk_us, softmax_us, pv_us, fused_us):
    unfused_us = qk_us + softmax_us + pv_us
    return {
        "qk_us": round(qk_us, 3),
        "softmax_us": round(softmax_us, 3),
        "pv_us": round(pv_us, 3),
        "unfused_us": round(unfused_us, 3),
        "softmax_share_pct": round(100.0 * softmax_us / unfused_us, 2),
        "fused_us": round(fused_us, 3),
        "fused_over_unfused": round(fused_us / unfused_us, 4),
    }


def pipe_mix(launches, reps):
    """The cheapest of reps fused-attention calls: counts summed over its kernels, rates weighted by duration.

    None when the launches, torch's own dropped, do not split into reps equal calls.
    """
    launches = [metrics for name, metrics in launches if "at::" not in name]
    if not launches or len(launches) % reps:
        return None
    per_call = len(launches) // reps
    calls = [launches[i * per_call : (i + 1) * per_call] for i in range(reps)]
    call = min(calls, key=lambda kernels: sum(m.get(DURATION, 0.0) for m in kernels))
    value: dict = {"kernels_per_call": per_call}
    for metric, column in MIX_METRICS.items():
        kernels = [m for m in call if metric in m]
        if not kernels:
            continue
        if "pct_of_peak" in metric:
            # Over the kernels ncu gave a value for: one it printed n/a for is unknown, not 0%.
            weighted = sum(m[metric] * m.get(DURATION, 0.0) for m in kernels)
            duration_us = sum(m.get(DURATION, 0.0) for m in kernels)
            value[column] = round(weighted / duration_us, 2) if duration_us else None
        else:
            value[column] = round(sum(m[metric] for m in kernels), 3)
    total = value.get("inst_executed")
    for pipe in PIPES:
        count = value.get(f"{pipe}_inst")
        value[f"{pipe}_inst_share_pct"] = round(100.0 * count / total, 2) if total and count is not None else None
    return value


def fused_inner(a, phase, n, batch) -> str:
    """The script ncu profiles: NCU_REPS calls of the split table's fused kernel at one shape."""
    q_len = 1 if phase == "decode" else n
    return (
        "import torch;from quettabench.probes import _timing;"
        "from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func;"
        f"d=torch.device('{_timing.device()}');t=torch.bfloat16;"
        f"q=torch.randn({batch * q_len},{a.n_heads},{a.head_dim},device=d,dtype=t);"
        f"k=torch.randn({batch * n},{a.n_kv_heads},{a.head_dim},device=d,dtype=t);v=torch.randn_like(k);"
        f"cq=torch.arange(0,{(batch + 1) * q_len},{q_len},dtype=torch.int32,device=d);"
        f"ck=torch.arange(0,{(batch + 1) * n},{n},dtype=torch.int32,device=d);"
        f"f=lambda:flash_attn_varlen_func(q,k,v,{q_len},cq,{n},cu_seqlens_k=ck,causal=False,fa_version={a.fa_version});"
        f"[f() for _ in range({NCU_REPS})];_timing.sync()"
    )


def mix_metrics(ncu_bin):
    """The MIX_METRICS this ncu lists, and those it does not; a run without the duration metric is refused."""
    listed = _timing.ncu_metric_names(ncu_bin)
    kept = tuple(m for m in MIX_METRICS if m in listed)
    if DURATION not in kept:
        raise SystemExit(f"{ncu_bin} --query-metrics does not list {DURATION}; is this ncu able to profile here?")
    return kept, tuple(m for m in MIX_METRICS if m not in kept)


def vllm_fa_version(requested):
    """0 picks as vLLM 0.31.0 does (fa_utils.py:99-107): FA3 on sm90, FA4 on sm100 when built, else FA2."""
    if requested:
        return requested
    # Imported here: only the attention tables need vLLM's flash kernel.
    from vllm.vllm_flash_attn.flash_attn_interface import is_fa_version_supported

    major = _timing.device_capability()[0]
    if major == 9 and is_fa_version_supported(3):
        return 3
    if major == 10 and is_fa_version_supported(4):
        return 4
    return 2


class SoftmaxProbe(Probe):
    """The ncu rows first, so a host without counter access stops before anything is timed; then the standalone
    rows and the attention rows of one head config."""

    def __init__(self, a):
        self.a = a
        self.dev = torch.device(_timing.device())

    def grid(self):
        a = self.a
        if "attention_mix" in a.tables:
            yield from attention_points(a, "attention_mix", ncu_axes=True)
        if "standalone" in a.tables:
            yield from standalone_points()
        if "attention_split" in a.tables:
            yield from attention_points(a, "attention_split")

    def run_point(self, point):
        table, *rest = point
        if table == "standalone":
            return self.standalone(*rest)
        return self.attention_split(*rest) if table == "attention_split" else self.attention_mix(*rest)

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
                fn = topk_softmax_call(rows, cols, top_k, in_dtype, self.dev)
                value["vllm_version"] = vllm_version()
                nbytes = topk_softmax_bytes(rows, cols, top_k, in_dtype)
            else:
                x = torch.randn(rows, cols, device=self.dev, dtype=getattr(torch, in_dtype))
                fn = lambda: torch.softmax(x, dim=-1, dtype=torch.float32)  # noqa: E731
                nbytes = softmax_bytes(rows, cols, in_dtype)
            us = graph_median_us(fn) if timing == "graph_replay" else time_call(fn)
        except (ImportError, AttributeError, RuntimeError) as e:
            why = f"{type(e).__name__}: {e}"
            print(f"  skip {impl} {op} {phase} {rows}x{cols} {in_dtype}: {why}", flush=True)
            return ProbeRow("softmax", table, key, {"skipped": why}, timing) if impl == "vllm.topk_softmax" else None
        _timing.empty_cache()
        print(f"{impl} {op} {phase} {rows}x{cols} {in_dtype}: {us:.2f} us", flush=True)
        value |= {"latency_us": round(us, 3), "bytes": nbytes, "gb_per_s": gb_per_s(nbytes, us)}
        return ProbeRow("softmax", table, key, value, timing)

    def attention_key(self, phase, n, batch):
        a = self.a
        return {
            "head_config": a.head_config,
            "phase": phase,
            "batch": batch,
            "q_len": 1 if phase == "decode" else n,
            "kv_len": n,
            "n_heads": a.n_heads,
            "n_kv_heads": a.n_kv_heads,
            "head_dim": a.head_dim,
            "causal": False,
            "dtype": "bfloat16",
            "fa_version": a.fa_version,
        }

    def split_calls(self, phase, n, batch):
        """QK^T, softmax and PV as three ops, then the fused kernel, on one shape; the 1/sqrt(d) scale is left out."""
        # Imported here: only the attention tables need vLLM's flash kernel.
        from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

        a, dev, dt = self.a, self.dev, torch.bfloat16
        q_len = 1 if phase == "decode" else n
        # A KV head's query group is one matrix: (batch, kv heads, group * q_len, head_dim).
        rows = a.n_heads // a.n_kv_heads * q_len
        q = torch.randn(batch, a.n_kv_heads, rows, a.head_dim, device=dev, dtype=dt)
        k = torch.randn(batch, a.n_kv_heads, n, a.head_dim, device=dev, dtype=dt)
        v = torch.randn_like(k)
        scores = torch.empty(batch, a.n_kv_heads, rows, n, device=dev, dtype=dt)
        torch.matmul(q, k.transpose(-1, -2), out=scores)
        out = torch.empty_like(q)
        fq = torch.randn(batch * q_len, a.n_heads, a.head_dim, device=dev, dtype=dt)
        fk = torch.randn(batch * n, a.n_kv_heads, a.head_dim, device=dev, dtype=dt)
        fv = torch.randn_like(fk)
        cu_q = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=dev)
        cu_k = torch.arange(0, (batch + 1) * n, n, dtype=torch.int32, device=dev)
        return (
            lambda: torch.matmul(q, k.transpose(-1, -2), out=scores),
            lambda: torch.softmax(scores, dim=-1),
            # PV takes the scores as its P: a matmul's time does not depend on the values, and probabilities kept
            # apart would stand beside the timed softmax's output as a third score-sized tensor.
            lambda: torch.matmul(scores, v, out=out),
            lambda: flash_attn_varlen_func(
                fq, fk, fv, q_len, cu_q, n, cu_seqlens_k=cu_k, causal=False, fa_version=self.a.fa_version
            ),
        )

    def attention_split(self, phase, n, batch):
        # Decode is CUDA-graphed in serving and prefill is not, as in flash_attn.
        timing = "graph_replay" if phase == "decode" else "eager"
        timer = graph_median_us if phase == "decode" else time_call
        qk_us, softmax_us, pv_us, fused_us = (timer(fn) for fn in self.split_calls(phase, n, batch))
        _timing.empty_cache()
        value = split_value(qk_us, softmax_us, pv_us, fused_us)
        print(f"split {phase} n={n} b={batch}: softmax {value['softmax_share_pct']}% of unfused", flush=True)
        return ProbeRow(
            "softmax",
            f"softmax/{self.a.gpu_label}_attention_split.csv",
            self.attention_key(phase, n, batch),
            value,
            timing,
        )

    def attention_mix(self, phase, n, batch):
        """Instruction shares, not times: the XU share bounds the exp work inside the fused kernel."""
        a = self.a
        try:
            launches = _timing.ncu_kernel_metrics(fused_inner(a, phase, n, batch), a.ncu_bin, a.mix_metrics)
        except _timing.NcuMiss as e:
            print(f"  ncu MISS {phase} n={n} b={batch}: {e}", flush=True)
            return None
        value = pipe_mix(launches, NCU_REPS)
        if value is None:
            print(f"  ncu MISS {phase} n={n} b={batch}: {len(launches)} launches", flush=True)
            return None
        value["metrics_missing"] = " ".join(a.mix_missing)
        print(f"mix {phase} n={n} b={batch}: xu {value['xu_inst_share_pct']}% of instructions", flush=True)
        key = self.attention_key(phase, n, batch)
        return ProbeRow("softmax", f"softmax/{a.gpu_label}_attention_mix.csv", key, value, "ncu")


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_output_args(ap)
    ap.add_argument(
        "--tables",
        default="standalone,attention_split",
        help=f"comma-separated, of {', '.join(TABLES)}; attention_mix needs --ncu",
    )
    ap.add_argument("--n-heads", type=int, default=32)
    ap.add_argument("--n-kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--head-config", default="tp1", help="grid tag, e.g. tp1/tp2/tp4 (head config)")
    ap.add_argument(
        "--fa-version", type=int, default=0, help="0=as vLLM picks it (FA3 on sm90, FA4 on sm100, else FA2)"
    )
    ap.add_argument("--max-mem-gb", type=float, default=40.0)
    ap.add_argument("--kv-axis", default=None, help="comma-separated decode kv_len axis override")
    ap.add_argument("--batch-axis", default=None, help="comma-separated decode batch axis override")
    ap.add_argument("--ncu", action="store_true", help="also the attention_mix table, read by ncu")
    ap.add_argument("--ncu-bin", default=os.environ.get("NCU_BIN", "ncu"))
    a = ap.parse_args(argv)
    a.tables = [t.strip() for t in a.tables.split(",") if t.strip()]
    if a.ncu and "attention_mix" not in a.tables:
        a.tables.append("attention_mix")
    unknown = [t for t in a.tables if t not in TABLES]
    if unknown:
        ap.error(f"unknown --tables {unknown}; use {','.join(TABLES)}")
    if "attention_mix" in a.tables and not a.ncu:
        ap.error("--tables attention_mix needs --ncu: its pipe counts come from ncu")
    if a.n_heads % a.n_kv_heads:
        ap.error(f"--n-heads {a.n_heads} is not a multiple of --n-kv-heads {a.n_kv_heads}")
    _timing.require_backend("softmax", "cuda", "rocm")
    if a.ncu:
        _timing.require_ncu()
        a.mix_metrics, a.mix_missing = mix_metrics(a.ncu_bin)
        if a.mix_missing:
            print(f"[softmax] this ncu does not list {', '.join(a.mix_missing)}; their columns stay empty", flush=True)
    if "attention_split" in a.tables or "attention_mix" in a.tables:
        a.fa_version = vllm_fa_version(a.fa_version)
    print(f"[softmax] {_timing.device_name()} | tables={','.join(a.tables)} | fa_version={a.fa_version}", flush=True)
    n = SoftmaxProbe(a).run()
    print(f"[softmax] {n} rows under softmax/{a.gpu_label}_*.csv", flush=True)


if __name__ == "__main__":
    run_recorded(main, "softmax")
