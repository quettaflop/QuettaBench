"""Profiler sources read from the engine side: /metrics, armed traces, nsys kernel tables, probe wrappers."""

import importlib
import json
import re
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from quettabench.engines import launcher
from quettabench.metrics.results import require_ok_run, write_atomic
from quettabench.metrics.summary import PERCENTILE_METHOD, counter_total, parse_prometheus, percentile

# vLLM renamed gpu_prefix_cache_* to prefix_cache_*; the old names are still read.
# (hits, queries) in tokens. SGLang's pair counts each finished request's prompt and its cached part, every cache tier
# summed as usage.cached_tokens reports it; its sglang:cache_hit_rate is a windowed gauge and is not read.
PREFIX_CACHE_COUNTERS = (
    ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
    ("vllm:gpu_prefix_cache_hits", "vllm:gpu_prefix_cache_queries"),
    ("sglang:cached_tokens", "sglang:prompt_tokens"),
)

# Imported on demand: it needs QuettaSim, which the GPU-free profiler must not.
FRONTEND = "quettabench.profiling.client_side"

# nsys writes <out>.nsys-rep, or <out>.qdrep before 2021.4.
TRACE_FILES = {
    "nsys": ("nsys.nsys-rep", "nsys.qdrep", "nsys.rep"),
    "torch": ("torch_trace.json",),
}


def prefix_cache_hit_rate(metrics):
    for hits_name, queries_name in PREFIX_CACHE_COUNTERS:
        hits, queries = counter_total(metrics, hits_name), counter_total(metrics, queries_name)
        if hits is not None and queries:
            return hits / queries
    return None


def scrape_metrics(endpoint, timeout_s=10):
    with launcher.urlopen(f"{endpoint}/metrics", timeout=timeout_s) as resp:
        return parse_prometheus(resp.read().decode())


def metrics_section(metrics):
    samples = {}
    for key, value in metrics.items():
        if isinstance(key, tuple):
            name, labels = key
            key = name + "{" + ",".join(f'{k}="{v}"' for k, v in labels) + "}"
        samples[key] = value
    return {"samples": samples, "prefix_cache_hit_rate": prefix_cache_hit_rate(metrics)}


def collect_armed_traces(results_dir, instrumentation):
    """`missing` is true when none exist yet."""
    names = TRACE_FILES.get(instrumentation, ())
    found = [n for n in names if (Path(results_dir) / n).exists()]
    return {"instrumentation": instrumentation, "files": found, "missing": bool(names) and not found}


# First match wins; the kimi_* patterns are QuettaServe kernel symbols.
# vLLM 0.31.0 topk_softmax launches topkGating, or moeSoftmax then moeTopK when the expert count has no
# specialization (csrc/libtorch_stable/moe/topk_softmax_kernels.cu:280, 80, 165, dispatch at 679-745).
KERNEL_FAMILIES = [
    (r"moeSoftmax|topkGating", "softmax (MoE routing)"),
    (r"kimi_moe_gemv", "expert MXFP4 GEMV (ours, fused)"),
    (r"Marlin", "expert MXFP4 GEMM (vLLM MARLIN)"),
    (r"moe_align|moe_sum|count_and_sort_expert|group_topk|kimi_moe_topk", "MoE routing / scatter"),
    (r"kimi_kda_decode|kimi_attn_res", "KDA / attention (fused)"),
    (r"kimi_(rmsnorm|situ|moe_combine)", "act / norm (fused)"),
    (r"kimi_(scatter_rows|copy|causal_mask)", "cache/state plumbing"),
    (r"kda_decode_fusion|MLADecode|attn_res_kernel|flash|fmha|attn_", "KDA / attention (fused)"),
    # torch's softmax_warp_forward and cunn_SoftMaxForward, the samplers' softmax, unfused attention.
    (r"softmax", "softmax (standalone)"),
    (r"situ_and_mul|rmsnorm_kernel|rms_norm|_fused_q_kv", "act / norm (fused)"),
    (
        r"one_shot|nccl|AllReduce|Allreduce|allreduce|all_reduce|"
        r"cross_device_reduce|AllGather|all_gather",
        "collective (TP)",
    ),
    (
        r"nvjet|cutlass|cute_|(sgemm|hgemm|gemv|gemm)|nn_|xmma|sm90_|ampere_|"
        r"^gemmk1|splitKreduce|dot_kernel|reduce_1Block",
        "GEMM / GEMV (library)",
    ),
    (r"index_select|is_u32|gather", "index_select / gather"),
    (r"ucopy|copy2d|ccopy|scopy|bcopy|copy_", "copy / cat"),
    (r"cast|convert", "dtype cast"),
    (
        r"affine|mul|add|sub|div|binary|ub[a-z]*_|bfloat|maximum|minimum|neg|"
        r"floor|exp|sigmoid|silu|sqr|sqrt|recip|where|powf|elu|relu|gelu|tanh",
        "elementwise",
    ),
    (r"reduce|sum|max_|min_|layernorm|argmax|fast_", "reduce / norm"),
    (r"sort|topk", "sort / top-k"),
    (r"fill|memset", "fill"),
]
FAMILY_NOTES = {
    "softmax (MoE routing)": "topkGating also runs topk_sigmoid routing; its short name does not say which",
    "KDA / attention (fused)": "softmax runs inside these kernels with no kernel boundary, so it has no time here",
}


def _merged(intervals):
    out: list[list] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def per_call(count, total_ns, durations_ns):
    """Per-call figures over the launches the window holds whole; a subtracted window (durations None) has no calls
    of its own, so its mean is the totals' and it has no percentiles."""
    p50 = p99 = None
    mean = total_ns / 1e3 / max(count, 1) if durations_ns is None else None
    if durations_ns:
        p50 = percentile(durations_ns, 50) / 1e3
        p99 = percentile(durations_ns, 99) / 1e3
        mean = sum(durations_ns) / len(durations_ns) / 1e3
    return {
        "calls": count,
        "total_ms": total_ns / 1e6,
        "us_per_call_mean": mean,
        "us_per_call_p50": p50,
        "us_per_call_p99": p99,
    }


def nsys_sqlite(results_dir, nsys="nsys"):
    """The run's armed nsys trace as <results_dir>/nsys.sqlite, exported on first use."""
    results_dir = Path(results_dir)
    db = results_dir / "nsys.sqlite"
    if not db.exists():
        rep = next((results_dir / n for n in TRACE_FILES["nsys"] if (results_dir / n).exists()), None)
        if rep is None:
            raise ValueError(f"no armed nsys trace in {results_dir}")
        # A temp file keeps an interrupted export from leaving a db; nsys refuses an existing -o path.
        part = db.with_name("nsys.partial.sqlite")
        part.unlink(missing_ok=True)
        subprocess.run([nsys, "export", "--type", "sqlite", "-o", str(part), str(rep)], check=True)
        part.replace(db)
    return db


def nvtx_range(con, name):
    try:
        rows = [
            r
            for r in con.execute(
                "SELECT e.start, e.end FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id = e.textId "
                "WHERE e.text = ? OR s.value = ?",
                (name, name),
            )
            if r[1] is not None
        ]
    except sqlite3.OperationalError as e:
        raise ValueError(f"no NVTX events in the trace ({e}); was it captured with -t nvtx?") from None
    if len(rows) != 1:
        raise ValueError(f"NVTX range {name!r} occurs {len(rows)} times; expected once")
    start, end = rows[0]
    if end <= start:
        raise ValueError(f"NVTX range {name!r} ends at {end}, not after its start {start}: it never closed or is empty")
    return rows[0]


# A window is an NVTX range's name or START:END in seconds from the capture's first kernel: a server's own capture has
# no NVTX range around the part of a run worth drawing.
SPAN = re.compile(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)")


def capture_window(con, window):
    m = SPAN.fullmatch(window)
    if not m:
        return nvtx_range(con, window)
    start_s, end_s = float(m.group(1)), float(m.group(2))
    if end_s <= start_s:
        raise ValueError(f"window {window!r} ends before it starts")
    t0 = con.execute("SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    if t0 is None:
        raise ValueError("no kernel rows in the trace; was it captured with -t cuda?")
    return t0 + round(start_s * 1e9), t0 + round(end_s * 1e9)


def kernel_columns(con):
    """The kernel table's columns, the one naming a kernel for display and the one telling kernels apart (its
    demangled name); which exist differs across nsys versions."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    short = next((c for c in ("shortName", "demangledName", "nameId", "name") if c in cols), None)
    if short is None:
        raise ValueError("no named kernel rows in the trace; was it captured with -t cuda?")
    return cols, short, "demangledName" if "demangledName" in cols else short


def kernel_names_sql(short, full):
    """The SELECT columns and joins for a kernel's display name and full name."""
    return (
        "COALESCE(s.value, 'unknown'), COALESCE(f.value, s.value, 'unknown')",
        f" LEFT JOIN StringIds s ON s.id = k.{short} LEFT JOIN StringIds f ON f.id = k.{full}",
    )


def whole_graphs(con) -> str | None:
    """Why a capture cannot be tallied or drawn kernel by kernel: nsys traced some CUDA graphs as one unit
    (--cuda-graph-trace=graph, its default), so their kernels are not in it and every window would read short."""
    try:
        n, busy = con.execute("SELECT COUNT(*), SUM(end - start) FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchone()
    except sqlite3.OperationalError:
        return None
    if not n:
        return None
    return (
        f"{n} CUDA graph launches ({busy / 1e9:.1f} s of GPU time) were traced whole, so their kernels are not in "
        "this capture; capture again through qbench, which passes nsys --cuda-graph-trace=node"
    )


def kernel_family(name, full_name=None):
    """The short name decides, unless it says nothing: every CUTLASS kernel, FlashAttention 3's included, is
    `device_kernel`, and nsys cuts a long Triton name with "...". The full name is not the default, since its template
    arguments (c10::BFloat16, FillFunctor) match families the kernel is not in."""
    if full_name and (name == "device_kernel" or name.endswith("...")):
        name = full_name
    return next((f for pat, f in KERNEL_FAMILIES if re.search(pat, name, re.I)), "other")


def kernel_summary(results_dir, steps, window=None, subtract=None, top=25, gap_us=20.0, nsys="nsys"):
    """A family's share_pct is of the summed kernel time in the window, not of its wall span."""
    with closing(sqlite3.connect(nsys_sqlite(results_dir, nsys))) as con:
        if why := whole_graphs(con):
            raise ValueError(why)

        def nvtx(name):
            return capture_window(con, name)

        _, short, full = kernel_columns(con)
        names, joins = kernel_names_sql(short, full)
        shown: dict[str, str] = {}

        def tally(win):
            """win None means everything."""
            bound, args = (" WHERE k.end > ? AND k.start < ?", win) if win else ("", ())
            kernels: dict[str, list[int]] = {}
            calls: dict[str, list[int]] = {}
            devices: dict[int, list[tuple]] = {}
            mem: dict[str, list[int]] = {}
            for s, e, dev, short_name, name in con.execute(
                f"SELECT k.start, k.end, k.deviceId, {names} FROM CUPTI_ACTIVITY_KIND_KERNEL k{joins}" + bound,
                args,
            ):
                # A launch the window cuts adds its clipped time to the totals, but no call to the percentiles.
                whole = not win or (win[0] <= s and e <= win[1])
                if win:
                    s, e = max(s, win[0]), min(e, win[1])
                shown[name] = short_name
                k = kernels.setdefault(name, [0, 0])
                k[0], k[1] = k[0] + 1, k[1] + e - s
                if whole:
                    calls.setdefault(name, []).append(e - s)
                devices.setdefault(dev, []).append((s, e))
            for table, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
                try:
                    rows = con.execute(f"SELECT start, end FROM {table} k" + bound, args).fetchall()
                except sqlite3.OperationalError:
                    continue
                for s, e in rows:
                    if win:
                        s, e = max(s, win[0]), min(e, win[1])
                    m = mem.setdefault(kind, [0, 0])
                    m[0], m[1] = m[0] + 1, m[1] + e - s
            return kernels, calls, devices, mem

        win = nvtx(window) if window else None
        kernels, calls, devices, mem = tally(win)
        if not kernels:
            raise ValueError("no kernel rows in the trace; was it captured with -t cuda?")
        if subtract:
            less_kernels, _, _, less_mem = tally(nvtx(subtract))
            for totals, less in ((kernels, less_kernels), (mem, less_mem)):
                for name, (c, d) in less.items():
                    count, duration = totals.get(name, [0, 0])
                    # Launches that all cancel are dropped below, so their clipped times need not agree.
                    if count < c or (count > c and duration < d):
                        raise ValueError(f"subtracted window exceeds {name!r} in the main window")
                    totals[name] = [count - c, duration - d]
            kernels = {name: v for name, v in kernels.items() if v[0] > 0}
            mem = {kind: v for kind, v in mem.items() if v[0] > 0}
    if steps <= 0 or not any(d > 0 for _, d in kernels.values()):
        raise ValueError("kernel summary needs positive steps and positive kernel time")
    n = steps
    total_ns = sum(d for _, d in kernels.values())
    families: dict[str, list[int]] = {}
    family_calls: dict[str, list[int]] = {}
    for name, (c, d) in kernels.items():
        fam = kernel_family(shown[name], name)
        f = families.setdefault(fam, [0, 0])
        f[0], f[1] = f[0] + c, f[1] + d
        family_calls.setdefault(fam, []).extend(calls.get(name, ()))
    out = {
        "window": window or "whole capture",
        "subtract": subtract,
        "steps": n,
        "launches_per_step": sum(c for c, _ in kernels.values()) / n,
        "kernel_ms_per_step": total_ns / 1e6 / n,
        "per_call_percentile_method": PERCENTILE_METHOD,
        "families": [
            {
                "family": f,
                "launches_per_step": c / n,
                "ms_per_step": d / 1e6 / n,
                "share_pct": 100.0 * d / total_ns,
                **per_call(c, d, None if subtract else family_calls[f]),
                **({"note": FAMILY_NOTES[f]} if f in FAMILY_NOTES else {}),
            }
            for f, (c, d) in sorted(families.items(), key=lambda kv: -kv[1][1])
        ],
        "kernels": [
            {
                "kernel": shown.get(name, name),
                "full_name": name,
                "launches_per_step": c / n,
                "ms_per_step": d / 1e6 / n,
                "us_per_call": per_call(c, d, None if subtract else calls.get(name, []))["us_per_call_mean"],
            }
            for name, (c, d) in sorted(kernels.items(), key=lambda kv: -kv[1][1])[:top]
        ],
        "memops": [{"kind": k, "per_step": c / n, "ms_per_step": d / 1e6 / n} for k, (c, d) in sorted(mem.items())],
        "devices": None,
    }
    if not subtract:
        lo = win[0] if win else min(s for iv in devices.values() for s, _ in iv)
        hi = win[1] if win else max(e for iv in devices.values() for _, e in iv)
        out["span_ms_per_step"] = (hi - lo) / 1e6 / n
        out["devices"] = []
        for dev in sorted(devices):
            merged = _merged(devices[dev])
            union = sum(e - s for s, e in merged)
            gaps = [b[0] - a[1] for a, b in zip(merged, merged[1:]) if b[0] - a[1] >= gap_us * 1000]
            out["devices"].append(
                {
                    "device": dev,
                    "sum_ms_per_step": sum(e - s for s, e in devices[dev]) / 1e6 / n,
                    "union_ms_per_step": union / 1e6 / n,
                    "busy_pct": 100.0 * union / (hi - lo),
                    "gaps_per_step": len(gaps) / n,
                    "idle_ms_per_step": sum(gaps) / 1e6 / n,
                }
            )
    return out


def with_defaults(argv, defaults):
    argv = list(argv or ())
    for flag, value in defaults.items():
        if value is not None and flag not in argv:
            argv += [flag, str(value)]
    return argv


def serving_frontend(endpoint, model, argv=()):
    probe = importlib.import_module(FRONTEND)
    a = probe.frontend_parser().parse_args(with_defaults(argv, {"--base-url": f"{endpoint}/v1", "--model": model}))
    return probe.frontend_probe(a)


def pd_proxy_overhead(endpoint, model, argv=()):
    probe = importlib.import_module(FRONTEND)
    a = probe.pd_proxy_overhead_parser().parse_args(with_defaults(argv, {"--proxy-url": endpoint, "--model": model}))
    return {"rows": probe.pd_proxy_overhead_probe(a)}


def kv_transfer(run_dir):
    """Read as JSON since the probe module needs torch; only a run that ended ok, as export reads it, since a crashed
    or killed sweep leaves the rows it measured before it stopped."""
    try:
        require_ok_run(run_dir)
    except ValueError as e:
        raise ValueError(f"{run_dir}: {e}; the sweep did not finish successfully") from None
    path = Path(run_dir) / "rows.jsonl"
    with path.open() as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {"rows_jsonl": str(path), "rows": [{**r["key"], **r["value"]} for r in rows if r["probe"] == "kv_transfer"]}


# Perfetto loads a trace json of this many events in a few seconds; a whole-run capture holds far more.
TIMELINE_MAX_EVENTS = 1_000_000
TIMELINE_FILE = "kernels.trace.json"
# CUPTI kernel columns copied into each event's args when the export has them.
LAUNCH_COLUMNS = (
    "gridX",
    "gridY",
    "gridZ",
    "blockX",
    "blockY",
    "blockZ",
    "registersPerThread",
    "staticSharedMemory",
    "dynamicSharedMemory",
)


def kernel_timeline(results_dir, window=None, nsys="nsys", max_events=TIMELINE_MAX_EVENTS):
    """Every kernel, memcpy and memset of the window as a Chrome trace json, one process per GPU and one thread per
    CUDA stream, each kernel tagged with its family, so ui.perfetto.dev shows where a step's time goes.

    A capture over max_events is refused, not cut: a timeline missing events reads as idle GPU time.
    """
    results_dir = Path(results_dir)
    with closing(sqlite3.connect(nsys_sqlite(results_dir, nsys))) as con:
        if why := whole_graphs(con):
            raise ValueError(why)
        cols, short, full = kernel_columns(con)
        names, joins = kernel_names_sql(short, full)
        win = capture_window(con, window) if window else None
        bound, args = (" WHERE k.end > ? AND k.start < ?", win) if win else ("", ())
        first, last = con.execute("SELECT MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        span_s = (last - first) / 1e9 if first is not None else 0.0
        tables = {name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        count = sum(
            con.execute(f"SELECT COUNT(*) FROM {table} k" + bound, args).fetchone()[0]
            for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
            if table in tables
        )
        if count > max_events:
            raise ValueError(
                f"{count} events is over {max_events}; name an NVTX range or a span of seconds into the "
                f"capture with --kernel-window, as 60:61 (this capture's kernels span {span_s:.0f} s)"
            )
        stream = "k.streamId" if "streamId" in cols else "0"
        launch = [c for c in LAUNCH_COLUMNS if c in cols]
        rows = con.execute(
            f"SELECT k.start, k.end, k.deviceId, {stream}, {names}"
            + "".join(f", k.{c}" for c in launch)
            + f" FROM CUPTI_ACTIVITY_KIND_KERNEL k{joins}"
            + bound,
            args,
        ).fetchall()
        mem = []
        for table, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
            table_cols = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
            if not table_cols:
                continue
            table_stream = "k.streamId" if "streamId" in table_cols else "0"
            mem += [
                (s, e, dev, st, kind)
                for s, e, dev, st in con.execute(
                    f"SELECT k.start, k.end, k.deviceId, {table_stream} FROM {table} k" + bound, args
                )
            ]
    if not rows:
        raise ValueError("no kernel rows in the trace; was it captured with -t cuda?")
    t0 = win[0] if win else min(min(r[0] for r in rows), min((m[0] for m in mem), default=rows[0][0]))
    events = []
    families: dict[str, int] = {}
    for s, e, dev, st, name, full_name, *launch_values in rows:
        if win:
            s, e = max(s, win[0]), min(e, win[1])
        fam = kernel_family(name, full_name)
        families[fam] = families.get(fam, 0) + 1
        events.append(
            {
                "name": name,
                "cat": fam,
                "ph": "X",
                "ts": (s - t0) / 1e3,
                "dur": (e - s) / 1e3,
                "pid": dev,
                "tid": st,
                "args": {"family": fam, **dict(zip(launch, launch_values))},
            }
        )
    for s, e, dev, st, kind in mem:
        if win:
            s, e = max(s, win[0]), min(e, win[1])
        events.append(
            {"name": kind, "cat": kind, "ph": "X", "ts": (s - t0) / 1e3, "dur": (e - s) / 1e3, "pid": dev, "tid": st}
        )
    devices = sorted({r[2] for r in rows} | {m[2] for m in mem})
    streams = sorted({(r[2], r[3]) for r in rows} | {(m[2], m[3]) for m in mem})
    events += [{"name": "process_name", "ph": "M", "pid": d, "args": {"name": f"GPU {d}"}} for d in devices]
    events += [
        {"name": "thread_name", "ph": "M", "pid": d, "tid": st, "args": {"name": f"stream {st}"}} for d, st in streams
    ]
    write_atomic(results_dir / TIMELINE_FILE, json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}))
    return {
        "file": TIMELINE_FILE,
        "window": window or "whole capture",
        "kernels": len(rows),
        "memops": len(mem),
        "devices": devices,
        "streams": len(streams),
        "kernels_per_family": dict(sorted(families.items(), key=lambda kv: -kv[1])),
        "open_with": "https://ui.perfetto.dev",
    }
