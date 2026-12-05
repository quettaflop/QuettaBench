"""Pair two measured runs cell by cell: a ratio or a withhold per row."""

import argparse
import calendar
import dataclasses
import json
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from quettabench.config import env_map, loader
from quettabench.config.schema import MATCHED, ConfigError, config_diff, serving_style_compatible
from quettabench.engines.checkpoint import CHECKPOINT_RULE
from quettabench.engines.launcher import LAUNCH_TOKEN
from quettabench.metrics.summary import percentile

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
COMPARE_DIR = REPO / "results" / "compare"
ENV = ("QBENCH_QUANT", "QBENCH_SERVING_STYLE", "NCCL_ALGO", "NCCL_PROTO", "QBENCH_ALLOW_METHOD_MISMATCH")


GROUP_PREF = ("decode_batch_paged", "decode_batch", "decode_graph", "decode")
POINT_RE = re.compile(
    r"(?P<group>decode_batch_paged|decode_batch|decode_graph_tp\d+|decode_graph|decode_tp\d+|decode)"
    r"/(?P<param>\d+(?:x\d+)?)"
    r"\s*\n?\s*time:\s*\[[\d.]+ \w+ (?P<mid>[\d.]+) (?P<unit>ms|s|us|µs|ns)"
)
MS = {"ns": 1e-6, "us": 1e-3, "µs": 1e-3, "ms": 1.0, "s": 1e3}
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


@dataclass
class Side:
    rows: list
    header: dict
    notes: list = field(default_factory=list)


def header(**known):
    keys = (
        "gpu",
        "engine",
        "version",
        "model",
        "dtype",
        "grid",
        "graph_mode",
        "method",
        "kv_cache_dtype",
        "quant",
        "serving_style",
        "nccl_algo",
        "nccl_proto",
        "prompt_mode",
        "eval_pos",
        "step_points",
        "timestamp",
        "bench_sha",
        "engine_sha",
        "workload_hash",
        "comm_bound_bs",
        "not_comparable",
        "workload_mix",
        "latency_rules",
        "settings",
        "kv_cache_tokens",
        "layers",
    )
    unknown = set(known) - set(keys)
    if unknown:
        raise KeyError(f"not a Side header key: {sorted(unknown)}")
    return {k: known.get(k) for k in keys}


def row(ctx, bs, tp, ms_per_step, *, group, kv, measured, ms_at_eval=None, eval_pos=None, r2=None, mode="graph"):
    return {
        "ctx": ctx,
        "bs": bs,
        "tp": tp,
        "group": group,
        "ms_per_step": ms_per_step,
        "ms_at_eval": ms_at_eval,
        "eval_pos": eval_pos,
        "r2": r2,
        "kv": kv,
        "mode": mode,
        "measured": measured,
    }


def age_days(side, now):
    return (now - calendar.timegm(time.strptime(side.header["timestamp"], UTC_FORMAT))) / 86400


def _loop_points(text, notes):
    """From LOOP lines; eager rows get their own group."""
    pts = {}
    gdns = set()
    for line in text.splitlines():
        if not line.startswith("LOOP "):
            continue
        d = dict(re.findall(r"(\w+)=([\w.]+)", line))
        key = (int(d["ctx"]), int(d["bs"]), int(d.get("tp", "1")))
        group = "decode_loop_eager" if d.get("mode") == "eager" else "decode_loop"
        pts[key] = (float(d["ms_per_step"]), group, d.get("kv"))
        if d.get("gdn"):
            gdns.add(d["gdn"])
    if gdns:
        notes.append(f"engine gdn kernel(s): {', '.join(sorted(gdns))}")
    return pts


def _batch_bench_points(text, notes, include_truncated=False):
    """kv is "?"; ms is the median graph-replay step."""
    pts = {}
    truncated = unparsed = 0
    for line in text.splitlines():
        if not line.startswith("[batch_bench] "):
            continue
        d = dict(re.findall(r"(\w+)=([\w.]+)", line))
        ms = re.search(r"median ([\d.]+) ms/step", line)
        if not ms or "layers" not in d:
            unparsed += 1
            continue
        if d["layers"] != "all" and not include_truncated:
            truncated += 1
            continue
        key = (int(d["prompt"]), int(d["bs"]), int(d.get("world", "1")))
        pts[key] = (float(ms.group(1)), "batch_bench", d.get("kv", "?"))
    if truncated:
        notes.append(f"ignored {truncated} truncated-model batch_bench line(s) (layers != all)")
    if unparsed:
        notes.append(f"ignored {unparsed} unparsed batch_bench line(s)")
    return pts


def bench_result_points(text, notes, *, include_truncated=False):
    """The batch_bench and LOOP result lines in text, by (ctx, bs, tp)."""
    return {**_batch_bench_points(text, notes, include_truncated), **_loop_points(text, notes)}


def bench_log_points(path):
    """Criterion groups sync every step, so their ratios are withheld."""
    text = Path(path).read_text()
    notes: list[str] = []
    points = bench_result_points(text, notes)
    if points:
        return points, "loop", notes
    pref = {name: i for i, name in enumerate(GROUP_PREF)}
    by_key: dict[tuple[int, int, int], tuple] = {}
    for m in POINT_RE.finditer(text):
        p = m.group("param")
        ctx, bs = (int(v) for v in p.split("x")) if "x" in p else (int(p), 1)
        group = m.group("group")
        base, _, tp_suffix = group.partition("_tp")
        tp = int(tp_suffix) if tp_suffix else 1
        ms = float(m.group("mid")) * MS[m.group("unit")]
        prev = by_key.get((ctx, bs, tp))
        # Later entry wins: an appended log supersedes stale runs.
        if prev is None or pref[base] <= pref.get(prev[1].partition("_tp")[0], 99):
            by_key[(ctx, bs, tp)] = (ms, group, None)
    return by_key, "criterion", notes


def measured_row(key, ms, group, kv):
    ctx, bs, tp = key
    return row(
        ctx, bs, tp, ms, group=group, kv=kv, measured=True, mode="eager" if group == "decode_loop_eager" else "graph"
    )


ENGINE_FACTS = {
    "engine.quant": "quant",
    "engine.serving_style": "serving_style",
    "hardware.collective.NCCL_ALGO": "nccl_algo",
    "hardware.collective.NCCL_PROTO": "nccl_proto",
}


def engine_facts(values):
    return {key: values[path] for path, key in ENGINE_FACTS.items() if path in values}


def read_bench_log(path, engine_facts=None):
    """NCCL, quant and style come from engine_facts, else None."""
    points, method, notes = bench_log_points(path)
    rows = [measured_row(key, *point) for key, point in points.items()]
    facts = engine_facts or {}
    return Side(rows, header(engine="quettaserve", method=method, **facts), notes)


def comm_bound_bs(model):
    """None means never comm-bound."""
    for run in sorted((CONFIGS / "runs").glob("*.yaml")):
        raw = loader.read_yaml(run)
        if not raw.get("model"):
            continue
        spec = loader.read_yaml(CONFIGS / "models" / f"{raw['model']}.yaml")
        bs = (spec.get("compare") or {}).get("comm_bound_bs")
        if (run.stem == model or spec.get("name") == model) and bs is not None:
            return int(bs)
    return None


def read_baseline(path):
    """ms stays None without ms_at_eval."""
    b = json.loads(Path(path).read_text())
    rows = [
        row(
            p["ctx"],
            p["bs"],
            p.get("tp", 1),
            p["ms_per_step"],
            group="slope",
            kv=p.get("kv", b.get("dtype", "?")),
            measured=False,
            ms_at_eval=p.get("ms_at_eval"),
            eval_pos=p.get("eval_pos"),
            r2=p.get("r2"),
            mode="eager" if b["mode"] == "NOGRAPH" else "graph",
        )
        for p in b["points"]
    ]
    return Side(
        rows,
        header(
            gpu=b["gpu"],
            engine="vllm",
            version=b["vllm"],
            model=b.get("model", "?"),
            dtype=b.get("dtype", "?"),
            grid=b.get("grid", "?"),
            graph_mode=b["mode"],
            method=b.get("method", "slope"),
            kv_cache_dtype=b.get("kv_cache_dtype"),
            quant=b.get("quant", b.get("dtype", "?")),
            serving_style=b.get("serving_style", "aggregated"),
            nccl_algo=b.get("nccl_algo"),
            nccl_proto=b.get("nccl_proto"),
            prompt_mode=b.get("prompt_mode"),
            eval_pos=b.get("eval_pos"),
            step_points=b.get("step_points"),
            timestamp=b["recorded_utc"],
            bench_sha=b.get("bench_sha"),
            engine_sha=b.get("engine_sha"),
            comm_bound_bs=comm_bound_bs(b.get("model", "")),
            # A vLLM grid baseline ran at the grid's 0.9 and prefix caching off, as a stock grid does now.
            settings="stock",
            layers=b.get("layers"),
        ),
    )


def _utc(iso):
    return datetime.fromisoformat(iso).strftime(UTC_FORMAT) if iso else None


def _fitted_row(step, kv, mode):
    """Rounded as the grid RESULT line prints it."""
    ms_eval = step.get("ms_at_eval")
    return row(
        step["ctx"],
        step["bs"],
        step["tp"],
        round(step["ms_per_step"], 3),
        group="slope",
        kv=kv,
        measured=False,
        ms_at_eval=None if ms_eval is None else round(ms_eval, 3),
        eval_pos=step.get("eval_pos"),
        r2=round(step["r2"], 5),
        mode=mode,
    )


def json_lines(path):
    """A jsonl file's rows, one at a time; a line that is not JSON, as a run killed mid-append leaves, is refused by
    file and line, so the comparison it feeds is withheld naming it."""
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError:
                    raise ConfigError(f"{path}:{number} is not JSON; was its run cut short mid-write?") from None


def json_record(path):
    """A run.json read whole; one that is not JSON is refused by file."""
    try:
        return json.loads(Path(path).read_text())
    except ValueError:
        raise ConfigError(f"{path} is not JSON") from None


def read_rows(results_dir):
    path = Path(results_dir) / "requests.jsonl"
    if not path.exists():
        return []
    return list(json_lines(path))


def not_comparable(run) -> str | None:
    """Keep a run out of comparisons: a status other than ok, a trace that is retired or that no sidecar pins, or, in a
    run.json from before named traces, a file data/MANIFEST.json did not list as it was."""
    validity = (run.get("summary") or {}).get("validity") or {}
    if validity.get("latency_valid") is False:
        return f"latency not valid: {'; '.join(validity.get('reasons') or [])}"
    status = run.get("run_status") or {}
    if status.get("status", "ok") != "ok":
        return f"run status {status['status']}: {status.get('reason')}"
    trace = (run.get("summary") or {}).get("trace") or {}
    if trace.get("comparable") is False:
        return trace.get("not_comparable") or "its trace is not comparable"
    manifest = trace.get("manifest") or {}
    listing = manifest.get("manifest", "data/MANIFEST.json")
    if manifest.get("listed") is False:
        return f"{manifest.get('file')} is not listed in {listing}"
    if manifest.get("comparable") is False:
        return f"{manifest.get('file')} is not the file {listing} lists"
    return None


# Environment names that change what a server computes or how fast: the launch's own and the libraries under it.
SERVER_ENV = (*env_map.SERVER_ENV_PREFIXES, "NVSHMEM_", "UCX_", "TRITON_", "FLASHINFER_", "PYTHONPATH", "LD_PRELOAD")
SERVER_LOG_KEYS = (
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "data_parallel_size",
    "expert_parallel",
    "chunked_prefill",
    "prefix_caching",
    "speculative_config",
    "cudagraph_capture_sizes",
    "kv_cache_tokens",
    "max_running",
    "prefill_chunk_tokens",
    "graph_max_batch",
    "page_size",
    "cpu_kv_tier",
)
# SERVER_LOG_KEYS an engine's startup log can leave out, so two read logs that both lack one show no difference
# there. Both engines log the KV pool at every start, so a read log without it was misread and is not covered here.
UNLOGGED_SETTINGS = {
    "vllm": ("expert_parallel", "max_running", "cudagraph_capture_sizes", "graph_max_batch", "page_size"),
    "sglang": ("graph_max_batch", "cudagraph_capture_sizes"),
}


def server_facts(run) -> dict:
    """The server facts server_parity compares; --port, --host and each launch's own token are dropped, so two launches
    of one server still match."""
    prov = run.get("provenance") or {}
    seen = prov.get("server_observed") or {}
    proc, log = seen.get("process") or {}, seen.get("log") or {}
    argv = ["<launch token>" if LAUNCH_TOKEN.fullmatch(a) else a for a in proc.get("argv") or []]
    for flag in ("--port", "--host"):
        if flag in argv:
            del argv[argv.index(flag) : argv.index(flag) + 2]
    env = proc.get("env")
    image = {}
    if prov.get("server_env") == "docker -e":
        ref = proc.get("image") or ((run.get("config") or {}).get("engine") or {}).get("image") or ""
        built = re.fullmatch(r"image (.+) (sha256:[0-9a-f]{64})", prov.get("engine_build") or "")
        pinned = re.fullmatch(r".+@(sha256:[0-9a-f]{64})", ref)
        # Docker inspect gives a local image ID; an explicitly pinned registry ref gives a manifest digest.
        image["image digest"] = built[2] if built and built[1] == ref else pinned[1] if pinned and not built else None
    return {
        "argv": argv or None,
        **image,
        **{
            f"env {k}": v
            for k, v in (env or {}).items()
            if k.startswith(SERVER_ENV) and k != "CUDA_VISIBLE_DEVICES" and not env_map.location_env(k)
        },
        "env": "observed" if env is not None else None,
        "version": seen.get("version"),
        "weights_revision": prov.get("weights_revision"),
        **{k: log.get(k) for k in SERVER_LOG_KEYS},
    }


def server_parity(a, b) -> list[str]:
    """Name each server difference that blocks ranking two runs; a fact one run did not observe counts as a difference,
    and so does one neither did, but for a setting both startup logs were read for and both runs' engines can leave
    out (UNLOGGED_SETTINGS)."""
    unseen = [
        side for side, run in (("ours", a), ("theirs", b)) if not (run.get("provenance") or {}).get("server_observed")
    ]
    if unseen:
        return [f"server not observed in {' and '.join(unseen)} (a run made before server_observed)"]
    fa, fb = server_facts(a), server_facts(b)
    logs_read = all("why" not in (run["provenance"]["server_observed"].get("log") or {"why": ""}) for run in (a, b))
    engines = [((run.get("config") or {}).get("engine") or {}).get("name") or "" for run in (a, b)]
    unlogged = set(UNLOGGED_SETTINGS.get(engines[0], ())) & set(UNLOGGED_SETTINGS.get(engines[1], ()))
    tolerance = SAME_ENGINE_KV_TOLERANCE if engines[0] == engines[1] else KV_TOLERANCE
    out = []
    for key in sorted(set(fa) | set(fb)):
        x, y = fa.get(key), fb.get(key)
        if x is None and y is None and logs_read and key in unlogged:
            continue  # neither engine's log prints it
        if x is None or y is None:
            out.append(f"{key}: not observed in {'both runs' if x is None and y is None else 'one run'}")
        elif key == "kv_cache_tokens" and abs(sum(x) - sum(y)) <= tolerance * max(sum(x), sum(y)):
            continue  # a stock pool is the blocks each start measures, which move between launches
        elif x != y:
            out.append(f"{key}: {x!r} vs {y!r}")
    return out


# Two windows asked the same of their servers when every p50 and mean here is within MIX_TOLERANCE.
MIX_FIELDS = ("input_tokens", "output_tokens", "uncached_prefill_tokens", "tool_wait_s", "session_turns")
# Run-to-run mix spread seen on repeated runs stays under this.
MIX_TOLERANCE = 0.05
# A difference below a field's floor is noise however large in proportion: with recorded waits off, the realized wait
# is the client's sub-millisecond turnaround, and 1.6 against 2.0 ms is 21% of nothing.
MIX_FLOORS = {"tool_wait_s": 0.05}
# Uncached prefill is the server cache's answer to the prompts, not what the window asked: engines cache at their own
# block size, so across engines it is a result, and only the fields asked of the server gate their mix.
ASKED_FIELDS = tuple(name for name in MIX_FIELDS if name != "uncached_prefill_tokens")


def mix_diff(a, b, fields=MIX_FIELDS) -> list[str]:
    """Name the mix fields where two windows differ past MIX_TOLERANCE, so every ratio is withheld."""
    if not a and not b:
        return []
    out = []
    for name in fields:
        x, y = (a or {}).get(name), (b or {}).get(name)
        if x is None or y is None:
            if x is not None or y is not None:
                out.append(f"{name}: in one run only")
            continue
        for stat in ("p50", "mean"):
            bar = max(MIX_TOLERANCE * max(abs(x[stat]), abs(y[stat])), MIX_FLOORS.get(name, 0.0))
            if abs(x[stat] - y[stat]) > bar:
                out.append(f"{name} {stat}: {x[stat]:g} vs {y[stat]:g}")
    return out


def latency_rules(run) -> dict:
    """How a serve run read its latencies, keyed by the run.json field that states it, for compare's rule gate:
    each section's percentile_method, serve's ttft_rule and tpot_rule and the schema version."""
    summary = run.get("summary") or {}
    rules = {"schema_version": run.get("schema_version"), "percentile_method": summary.get("percentile_method")}
    for name, section in summary.items():
        if name != "ttft_activity" and isinstance(section, dict):
            rules[f"{name}.percentile_method"] = section.get("percentile_method")
    for rule in ("ttft_rule", "tpot_rule"):
        rules[f"serve.{rule}"] = (summary.get("serve") or {}).get(rule)
    return rules


def settings_of(engine, grid=False) -> str:
    """A run.json config's engine.settings. A serve run from before it states the memory fraction and prefix caching
    its config recorded, which that day's defaults (0.9, off) filled when the yaml left them unset; such a grid ran
    at what a grid still fills, so it is stock."""
    if engine.get("settings") or grid:
        return engine.get("settings") or "stock"
    return f"unstated (before 29 Nov: gpu_util {engine.get('gpu_util')}, prefix_caching {engine.get('prefix_caching')})"


def rule_diff(a, b) -> list[str]:
    """Name each latency rule two serve runs state differently, a rule one run states and the other does not (a run
    from before the rule was recorded) included; a section one run lacks is not a rule difference, and a run that is
    not a serve run has no rules."""
    if a is None or b is None:
        return []

    def said(rule):
        return "unstated" if rule is None else repr(rule)

    return [f"{k}: {said(a[k])} vs {said(b[k])}" for k in sorted(set(a) & set(b)) if a[k] != b[k]]


def served_workload(summary) -> str | None:
    """The hash serve runs join on: plan_hash, shared by every run of one plan; a run.json without one falls back to
    expected."""
    served = summary.get("workload") or {}
    return served.get("plan_hash") or served.get("expected")


def grid_prompt_file(cfg, meta, prov) -> str | None:
    """Why a grid's timings cannot be ranked by the prompts it timed: they came from a file (prompt_mode trace or
    corpus) that no sidecar pins, as a run on workload.source is not comparable; None for synthetic prompts. FIDELITY
    and BAND hold scored prompts to their digests instead."""
    workload = cfg.get("workload") or {}
    if not {meta.get("prompt_mode"), workload.get("prompt_mode")} & {"trace", "corpus"}:
        return None
    sha = prov.get("trace_sha256")
    held = f"sha256 {sha[:12]}" if sha else "no sha256 recorded"
    return f"its prompts come from {workload.get('source') or 'a file'} ({held}), a file no sidecar pins"


def read_run(results_dir):
    """Cells take group, kv and method from the BenchDriver rows."""
    d = Path(results_dir)
    run = json_record(d / "run.json")
    prov, cfg = run["provenance"], run["config"]
    summary = run.get("summary") or {}
    grid = summary.get("grid") or {}
    meta = grid.get("meta") or {}
    engine = cfg["engine"]
    mode = meta.get("mode") or ("FULL" if engine.get("cudagraph", True) else "NOGRAPH")
    row_mode = "eager" if mode == "NOGRAPH" else "graph"
    kv = grid.get("kv") or prov.get("kv_cache_dtype")

    bench = {}
    for r in read_rows(d):
        if r.get("measured_ms_per_step") is not None:
            c = r["cell"]
            bench[(c["ctx"], c["bs"], c["tp"])] = r
    rows, methods = [], set()
    for step in run.get("steps") or []:
        if step.get("measured"):
            r = bench[(step["ctx"], step["bs"], step["tp"])]
            methods.add(r.get("method", "loop"))
            rows.append(
                measured_row((step["ctx"], step["bs"], step["tp"]), step["ms_per_step"], r.get("group"), r.get("kv"))
            )
        else:
            methods.add("slope")
            rows.append(_fitted_row(step, kv, row_mode))
    notes = bench_log_points(d / "bench.log")[2] if (d / "bench.log").exists() else []

    workload = (grid.get("trace") or {}).get("workload_hash") or served_workload(summary)
    return Side(
        rows,
        header(
            gpu=meta.get("gpu") or prov.get("gpu"),
            engine=prov.get("engine"),
            version=meta.get("vllm") or prov.get("engine_version"),
            model=meta.get("model") or engine.get("model_name") or "?",
            dtype=meta.get("dtype") or engine.get("dtype"),
            grid=meta.get("grid") or "?",
            graph_mode=mode,
            method="+".join(sorted(methods)) or None,
            kv_cache_dtype=kv,
            quant=meta.get("quant") or prov.get("quant"),
            serving_style=prov.get("serving_style"),
            nccl_algo=meta.get("nccl_algo") or prov.get("nccl_algo"),
            nccl_proto=meta.get("nccl_proto") or prov.get("nccl_proto"),
            prompt_mode=meta.get("prompt_mode"),
            eval_pos=meta.get("eval_pos"),
            step_points=meta.get("step_points"),
            timestamp=_utc(prov.get("finished")),
            bench_sha=prov.get("bench_sha"),
            engine_sha=prov.get("engine_sha"),
            workload_hash=workload,
            comm_bound_bs=(cfg.get("compare") or {}).get("comm_bound_bs"),
            not_comparable=not_comparable(run) or (grid_prompt_file(cfg, meta, prov) if grid else None),
            workload_mix=(summary.get("steady") or {}).get("workload_mix"),
            latency_rules=None if grid else latency_rules(run),
            settings=settings_of(engine, grid=bool(grid)),
            kv_cache_tokens=engine.get("kv_cache_tokens"),
            layers=engine.get("layers"),
        ),
        notes,
    )


# Near-tie gap: one bf16 step for logits in [16, 32).
NEAR_TIE_GAP = 0.125
AGREE_MIN = 4  # leading tokens that count as agreeing


def returned(rows, name):
    out: dict = {}
    seen: dict[tuple, int] = {}
    for i, r in enumerate(rows):
        if r.get(name) is None:
            continue
        cell = r.get("cell")
        if cell is not None:
            group = (cell["ctx"], cell["bs"], cell["tp"])
            n = seen[group] = seen.get(group, -1) + 1
            key = f"{group[0]}x{group[1]}" + (f"@tp{group[2]}" if group[2] != 1 else "") + f" #{n}"
        else:
            key = f"req {r.get('request_index', i)}"
        out[key] = r[name]
    return out


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def greedy(ours_rows, theirs_rows):
    a, b = returned(ours_rows, "token_ids"), returned(theirs_rows, "token_ids")
    rows = []
    for key in sorted(set(a) & set(b)):
        prefix, of = common_prefix(a[key], b[key]), min(len(a[key]), len(b[key]))
        rows.append(
            {
                "kind": "greedy",
                "request": key,
                "prefix": prefix,
                "of": of,
                "match_pct": 100.0 * prefix / of if of else 0.0,
            }
        )
    if rows:
        prefixes = [r["prefix"] for r in rows]
        rows.append(
            {
                "kind": "greedy_summary",
                "prompts": len(prefixes),
                "mean_prefix": statistics.mean(prefixes),
                "median_prefix": statistics.median(prefixes),
                "agree4plus": sum(1 for p in prefixes if p >= AGREE_MIN),
            }
        )
    return rows


def withheld_row(check, reason) -> dict:
    return {"kind": "withheld", "check": check, "verdict": "WITHHELD", "reason": reason}


def tie_set(tokens, winner) -> set | None:
    """The reference's tokens within NEAR_TIE_GAP of its winner at one position; None when it recorded no usable set."""
    if not isinstance(tokens, list) or not all(type(t) is int for t in tokens) or winner not in tokens:
        return None
    return set(tokens) if len(set(tokens)) > 1 else None


def logit(ours_rows, theirs_rows):
    """FIDELITY of ours against the reference theirs. A flip is a near tie only when the reference scored ours' token
    within NEAR_TIE_GAP of its winner; any other flip is a hard disagreement."""
    a, b = returned(ours_rows, "logits"), returned(theirs_rows, "logits")
    if not a and not b:
        return []
    if a.keys() != b.keys():
        return [withheld_row("FIDELITY", "the runs scored different prompts")]
    rows, total, agree, near_tie, untold, deltas = [], 0, 0, 0, 0, []
    for key in sorted(a):
        ours, ref = a[key], b[key]
        n = len(ref.get("argmax") or ())
        if not n or any(len(s.get(f) or ()) != n for s in (ours, ref) for f in ("argmax", "top2_gap", "logprob")):
            return [withheld_row("FIDELITY", f"{key}: the runs scored different positions")]
        ties = ref.get("near_tie_tokens") if isinstance(ref.get("near_tie_tokens"), dict) else {}
        for pos in range(n):
            total += 1
            deltas.append(abs(ours["logprob"][pos] - ref["logprob"][pos]))
            if ours["argmax"][pos] == ref["argmax"][pos]:
                agree += 1
                continue
            if ref["top2_gap"][pos] <= NEAR_TIE_GAP:
                tied = tie_set(ties.get(str(pos)), ref["argmax"][pos])
                if tied is None:
                    untold += 1
                    continue
                if ours["argmax"][pos] in tied:
                    near_tie += 1
                    continue
            rows.append(
                {
                    "kind": "logit_disagree",
                    "request": key,
                    "pos": pos,
                    "reference_gap": ref["top2_gap"][pos],
                    "reference": ref["argmax"][pos],
                    "ours": ours["argmax"][pos],
                }
            )
    hard = len(rows)
    if untold and not hard:
        return [withheld_row("FIDELITY", f"the reference recorded no near-tie tokens for {untold} flip(s)")]
    deltas.sort()
    rows.append(
        {
            "kind": "logit_summary",
            "positions": total,
            "argmax_agree": agree,
            "near_tie_flips": near_tie,
            "unresolved_flips": untold,
            "hard_disagreements": hard,
            "delta_mean": sum(deltas) / len(deltas),
            "delta_p95": percentile(deltas, 95),
            "delta_max": deltas[-1],
            "verdict": "PASS" if hard == 0 else "FAIL",
        }
    )
    return rows


# A checkpoint a logits run can be held to: a local checkpoint's sha256 or a Hugging Face commit.
VERIFIED_CHECKPOINT = re.compile(r"sha256:[0-9a-f]{64}|hub:[^@]+@[0-9a-f]{40}")
SCORE_DTYPES = {"float32": "fp32", "float": "fp32", "bfloat16": "bf16", "float16": "fp16", "half": "fp16"}


def check_scores(logits, n, cell):
    """ValueError unless logits holds n finite scores and token ids per field."""
    if not isinstance(logits, dict) or n < 1:
        raise ValueError(f"{cell}: no scored positions")
    if any(not isinstance(logits.get(f), list) or len(logits[f]) != n for f in ("argmax", "top2_gap", "logprob")):
        raise ValueError(f"{cell}: expected {n} scored positions per prompt")
    if any(type(t) is not int or t < 0 for t in logits["argmax"]):
        raise ValueError(f"{cell}: an argmax is not a token id")
    if any(type(v) not in (int, float) or not math.isfinite(v) for f in ("top2_gap", "logprob") for v in logits[f]):
        raise ValueError(f"{cell}: a score is not a finite number")
    if any(gap < 0 for gap in logits["top2_gap"]):
        raise ValueError(f"{cell}: a negative top-two gap")
    if any(v > 0 for v in logits["logprob"]):
        raise ValueError(f"{cell}: a positive log probability")


@dataclass
class ScoredRun:
    """A run dir read for FIDELITY and BAND; run is empty when the dir has no run.json."""

    path: str
    run: dict
    rows: list

    @classmethod
    def read(cls, path):
        f = Path(path) / "run.json"
        return cls(str(path), json_record(f) if f.is_file() else {}, read_rows(path))

    @property
    def config(self) -> dict:
        return self.run.get("config") or {}

    @property
    def engine(self) -> dict:
        return self.config.get("engine") or {}

    @property
    def provenance(self) -> dict:
        return self.run.get("provenance") or {}

    @property
    def identity(self) -> dict:
        """The recorded run and its location, including when reading an archived copy."""
        return {
            "path": self.path,
            "run_name": self.config.get("run_name"),
            "started": self.provenance.get("started"),
            "finished": self.provenance.get("finished"),
        }

    def measurement_identity(self):
        """Resolved directory and aware start/finish instants used to recognize another copy of the same run."""
        try:
            stamps = tuple(
                datetime.fromisoformat(str(self.provenance.get(key)).replace("Z", "+00:00"))
                for key in ("started", "finished")
            )
        except ValueError:
            return None
        if any(stamp.tzinfo is None for stamp in stamps):
            return None
        return Path(self.path).resolve(), stamps

    @property
    def grid(self) -> dict:
        return (self.run.get("summary") or {}).get("grid") or {}

    @property
    def scored(self) -> bool:
        """Set up to score logits, or holding scores."""
        return (
            (self.config.get("mode") or {}).get("return_outputs") == "logits"
            or self.engine.get("name") == "reference"
            or any(r.get("logits") is not None for r in self.rows)
        )

    @property
    def dtype(self) -> str | None:
        return SCORE_DTYPES.get(self.grid.get("score_dtype") or "")

    def coverage(self) -> tuple:
        """(tp, each grid cell's scored prompt digests in order); ValueError when anything is missing or malformed."""
        if (self.run.get("run_status") or {}).get("status") != "ok":
            raise ValueError("the run did not finish ok")
        if why := not_comparable(self.run):
            raise ValueError(why)
        extra = (self.engine.get("extra") or {}).get("vllm") or {}
        if self.engine.get("name") == "vllm" and any(
            str(extra.get(key)).lower() == "pt" for key in ("load_format", "load-format")
        ):
            raise ValueError("vLLM load_format=pt lacks a verified Transformers checkpoint")
        if not (self.provenance.get("engine_version") or self.provenance.get("engine_sha")):
            raise ValueError("engine version and commit are both unknown")
        grid = self.config.get("grid") or {}
        skipped = {tuple(c) for c in grid.get("cells_over_maxlen", ())}
        scored: dict[tuple, list] = {tuple(c): [] for c in grid.get("cells", ()) if tuple(c) not in skipped}
        if not scored:
            raise ValueError("no grid cell to score")
        tp = self.engine.get("tp", 1)
        for row in self.rows:
            cell = row.get("cell") or {}
            if cell.get("phase") != "logits":
                if row.get("logits") is not None:
                    raise ValueError("scores outside the logits phase")
                continue
            key = cell.get("ctx"), cell.get("bs")
            if key not in scored or cell.get("tp") != tp:
                raise ValueError(f"scores for {key[0]}x{key[1]} at tp={cell.get('tp')}, not a cell of this grid")
            ctx, bs = cell["ctx"], cell["bs"]
            if row.get("success") is not True or not row.get("sent_digest"):
                raise ValueError(f"{ctx}x{bs}: a prompt failed or has no sent digest")
            check_scores(row.get("logits"), ctx - 1, f"{ctx}x{bs}")
            scored[key].append(row["sent_digest"])
        for (ctx, bs), digests in scored.items():
            if len(digests) != bs:
                raise ValueError(f"{ctx}x{bs}: {len(digests)} of {bs} prompts scored")
        if self.grid.get("score_plan") != {f"{ctx}x{bs}": d for (ctx, bs), d in scored.items()}:
            raise ValueError("the scored prompts are not this run's score plan, in order")
        return tp, scored

    def ieee_matmul(self) -> bool:
        """Older or external writers can report IEEE rows even when their recorded environment forces TF32."""
        forced = any(
            (self.provenance.get(key) or {}).get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
            for key in ("launch_env", "inherited_env")
        )
        return not forced and all(
            row["logits"].get("cuda_matmul_precision") == "ieee" for row in self.rows if row.get("logits")
        )

    def checkpoints(self) -> set:
        """(checkpoint, layers) pairs the scores stand for; a layer-cut dir with its lineage also stands for the
        parent cut at that many layers."""
        loaded = self.provenance.get("scored_checkpoint")
        if not isinstance(loaded, str) or not VERIFIED_CHECKPOINT.fullmatch(loaded):
            return set()
        layers = self.engine.get("layers")
        pairs = {(loaded, layers)}
        lineage = self.provenance.get("scored_derivation")
        if layers is None and isinstance(lineage, dict) and lineage.get("child") == loaded:
            parent, cut = lineage.get("parent"), lineage.get("layers")
            if isinstance(parent, str) and VERIFIED_CHECKPOINT.fullmatch(parent) and type(cut) is int and cut > 0:
                pairs.add((parent, cut))
        return pairs


def fidelity_blocker(runs) -> str | None:
    """Why the runs' scores cannot be compared: each must be complete and score its own plan, all must score the same
    prompts, and all must have scored one verified checkpoint. None when they can."""
    first, coverage, shared = runs[0], None, None
    paths, timestamps = set(), set()
    for r in runs:
        if r.provenance.get("scored_checkpoint_rule") != CHECKPOINT_RULE:
            return f"{r.path}: scored before the checkpoint allow-list; rescore"
        try:
            mine = r.coverage()
        except ValueError as err:
            return f"{r.path}: {err}"
        identity = r.measurement_identity()
        if identity is None:
            return f"{r.path}: independent scoring runs require started and finished timestamps with time zones"
        path, stamps = identity
        if path in paths or stamps in timestamps:
            return f"{r.path}: comparison requires independent runs (repeated path or start and finish times)"
        paths.add(path)
        timestamps.add(stamps)
        if coverage is not None and mine != coverage:
            return f"{r.path}: scored other cells or prompts than {first.path}"
        coverage = mine
        checkpoints = r.checkpoints()
        if not checkpoints:
            why = r.provenance.get("scored_checkpoint_why") or "no verified checkpoint"
            return f"{r.path}: {why}"
        shared = checkpoints if shared is None else shared & checkpoints
        if not shared:
            return f"{r.path}: scored another checkpoint or layer cut than {first.path}"
    return None


def floor_blocker(candidate, anchor, floors) -> str | None:
    """Why the floor runs cannot bound the candidate: the anchor must be a float32 reference of a verified checkpoint,
    and every floor that same reference at the candidate's dtype. None when they can."""
    dtype = candidate.dtype
    if dtype is None:
        return f"{candidate.path}: the scoring dtype is unknown"
    if anchor.engine.get("name") != "reference" or anchor.dtype != "fp32":
        return f"{anchor.path}: the anchor must be a float32 reference run"
    checkpoint, version = anchor.provenance.get("scored_checkpoint"), anchor.provenance.get("engine_version")
    if not isinstance(checkpoint, str) or not VERIFIED_CHECKPOINT.fullmatch(checkpoint):
        return f"{anchor.path}: the anchor has no verified checkpoint"
    if not version:
        return f"{anchor.path}: the anchor's reference version is unknown"
    for floor in floors:
        if floor.engine.get("name") != "reference" or floor.dtype != dtype:
            return f"{floor.path}: a floor must be a reference run at the candidate's dtype {dtype}"
        if (floor.provenance.get("scored_checkpoint"), floor.engine.get("layers")) != (
            checkpoint,
            anchor.engine.get("layers"),
        ):
            return f"{floor.path}: checkpoint or layer cut differs from the anchor's"
        theirs = floor.provenance.get("engine_version"), floor.provenance.get("engine_sha")
        if theirs != (version, anchor.provenance.get("engine_sha")):
            return f"{floor.path}: reference version differs from the anchor's"
    for reference in (anchor, *floors):
        if not reference.ieee_matmul():
            return f"{reference.path}: BAND requires IEEE float32 cuBLAS matmul on every reference prompt"
    return None


def cell_flips(rows, anchor) -> dict | None:
    """Per grid cell (positions, argmax flips) against the indexed anchor; None unless the scored positions match."""
    ours = returned(rows, "logits")
    if not ours or ours.keys() != anchor.keys():
        return None
    counts: dict[str, tuple[int, int]] = {}
    for key, ref in anchor.items():
        pred, target = ours[key]["argmax"], ref["argmax"]
        if not target or len(pred) != len(target):
            return None
        cell = key.partition(" #")[0] if " #" in key else "ungrouped"
        positions, flips = counts.get(cell, (0, 0))
        counts[cell] = (positions + len(target), flips + sum(p != t for p, t in zip(pred, target)))
    return counts


def band_counts(rows, anchor_rows, floor_runs) -> dict:
    """PASS when rows flip the anchor's argmax no more than the worst floor run, over the grid and in every cell: a
    pooled count alone lets one cell's regression hide behind another cell's floor noise."""
    anchor = returned(anchor_rows, "logits")
    ours = cell_flips(rows, anchor)
    if not ours:
        return withheld_row("BAND", "the candidate's scored positions do not line up with the anchor's")
    floors = []
    for floor_rows in floor_runs:
        counts = cell_flips(floor_rows, anchor)
        if counts is None:
            return withheld_row("BAND", "a floor's scored positions do not line up with the anchor's")
        floors.append(counts)
    if not floors:
        return withheld_row("BAND", "no floor run")
    totals = [sum(n for _, n in f.values()) for f in floors]
    cells = [
        {"cell": cell, "positions": positions, "flips": n, "floor": max(f[cell][1] for f in floors)}
        for cell, (positions, n) in ours.items()
    ]
    flips = sum(c["flips"] for c in cells)
    passed = flips <= max(totals) and all(c["flips"] <= c["floor"] for c in cells)
    return {
        "kind": "band",
        "positions": sum(c["positions"] for c in cells),
        "flips": flips,
        "floor_flips": totals,
        "floor": max(totals),
        "cells": cells,
        "verdict": "PASS" if passed else "FAIL",
    }


def band(candidate, anchor, floors) -> dict:
    """BAND of the candidate against the anchor and floor ScoredRuns, withheld unless every run is complete and all
    scored the same prompts of one checkpoint."""
    reason = fidelity_blocker([anchor, candidate, *floors]) or floor_blocker(candidate, anchor, floors)
    row = withheld_row("BAND", reason) if reason else band_counts(candidate.rows, anchor.rows, [f.rows for f in floors])
    row["floor_runs"] = [floor.identity for floor in floors]
    return row


def compare_runs(ours_rows, theirs_rows):
    return greedy(ours_rows, theirs_rows) + logit(ours_rows, theirs_rows)


def render_agreement(rows):
    lines = []
    for r in rows:
        kind = r["kind"]
        if kind == "withheld":
            lines.append(f"{r['check']} verdict=WITHHELD: {r['reason']}")
        elif kind == "greedy":
            lines.append(f"AGREE {r['prefix']:2d}/{r['of']} tokens ({r['match_pct']:5.1f}%) | {r['request']}")
        elif kind == "greedy_summary":
            lines.append(
                f"SUMMARY prompts={r['prompts']} mean_prefix={r['mean_prefix']:.1f} "
                f"median_prefix={r['median_prefix']} "
                f"agree4plus={r['agree4plus']}/{r['prompts']}"
            )
        elif kind == "logit_disagree":
            lines.append(
                f"DISAGREE {r['request']} pos={r['pos']} "
                f"reference_gap={r['reference_gap']:.4f} "
                f"reference={r['reference']} ours={r['ours']}"
            )
        elif kind == "logit_summary":
            if r["positions"]:
                lines.append(
                    f"SUMMARY positions={r['positions']} "
                    f"argmax_agree={r['argmax_agree']} "
                    f"({100.0 * r['argmax_agree'] / r['positions']:.2f}%) "
                    f"near_tie_flips={r['near_tie_flips']} "
                    f"hard_disagreements={r['hard_disagreements']}"
                    + (f" unresolved_flips={r['unresolved_flips']}" if r.get("unresolved_flips") else "")
                )
            if r["delta_max"] is not None:
                lines.append(
                    f"SUMMARY true_token_logprob_delta mean={r['delta_mean']:.5f} "
                    f"p95={r['delta_p95']:.5f} max={r['delta_max']:.5f}"
                )
            lines.append(f"FIDELITY verdict={r['verdict']} hard_disagreements={r['hard_disagreements']}")
        elif kind == "band":
            lines += [
                f"BAND cell={c['cell']} flips={c['flips']} floor={c['floor']}"
                for c in r["cells"]
                if c["flips"] > c["floor"]
            ]
            lines.append(
                f"BAND verdict={r['verdict']} flips={r['flips']} floor={r['floor']} "
                f"floor_flips={','.join(map(str, r['floor_flips']))} "
                f"positions={r['positions']}"
            )
    return lines


STALE_DAYS = 14  # older vLLM captures draw a warning
LOW_R2 = 0.999  # a step fit below this r2 is flagged LOW R2
# Methods that time steady-state marginal decode; criterion groups do not.
MARGINAL = ("loop", "slope")
KV_SHORT = {"float16": "fp16", "bfloat16": "bf16", "half": "fp16"}


@dataclass
class Report:
    ours: Side
    theirs: Side
    age_days: float
    nccl_mismatch: bool
    serving: tuple  # (ours, theirs)
    quant: tuple  # (ours, theirs)
    serving_mismatch: bool
    quant_mismatch: bool
    method_matched: bool  # after allow_method_mismatch
    workload_mismatch: bool
    comm_bound_bs: int | None
    tps_without_theirs: list
    # (side, reason) for each side whose run cannot be compared at all: every ratio is withheld.
    not_comparable: list
    # How the two windows' workload mixes differ (mix_diff): every ratio is withheld when they do.
    mix_diff: list
    rows: list  # ratio None when withheld
    ours_only: list
    theirs_only: list
    agreement: list = field(default_factory=list)
    # Non-empty withholds the ranking.
    server_diff: list = field(default_factory=list)
    # How two serve runs read their latencies differently (rule_diff): every ratio is withheld unless forced.
    rule_diff: list = field(default_factory=list)
    # How two runs' engine.settings or KV pool differ (settings_diff): every ratio is withheld.
    settings_diff: list = field(default_factory=list)
    # How two grid run dirs' run.json record their shared setup, GPU or weights apart: every ratio is withheld.
    setup_diff: list = field(default_factory=list)

    @property
    def comparable(self):
        return self.method_matched and not (
            self.serving_mismatch
            or self.quant_mismatch
            or self.not_comparable
            or self.mix_diff
            or self.settings_diff
            or self.setup_diff
        )


def _short(kv):
    return KV_SHORT.get(kv, kv)


def _nccl_mismatch(ours, theirs):
    """theirs pins an algo (else proto) that ours pins differently."""
    o, t = ours.header, theirs.header
    if t["nccl_algo"] and o["nccl_algo"] and t["nccl_algo"] != o["nccl_algo"]:
        return True
    return bool(t["nccl_proto"] and o["nccl_proto"] and t["nccl_proto"] != o["nccl_proto"])


def pair_row(a, b, report):
    bs = a["bs"]
    ms_a = a["ms_at_eval"] or a["ms_per_step"]
    # Normalized to KV position: both columns at the same resident KV.
    ms_b = b["ms_at_eval"] or b["ms_per_step"]
    r2 = b["r2"] if b["r2"] is not None else float("nan")
    flags, withheld = [], []
    # Two fits read at different decode positions are two different quantities.
    if (
        a["ms_at_eval"] is not None
        and b["ms_at_eval"] is not None
        and (a["eval_pos"] is None or a["eval_pos"] != b["eval_pos"])
    ):
        flags.append(f"EVAL POS {a['eval_pos']}/{b['eval_pos']}")
        withheld.append("eval_pos")
    if r2 < LOW_R2:
        flags.append("LOW R2")
    # Older baselines: ms is the raw slope at the fit centroid, not eval_pos.
    if not b["ms_at_eval"]:
        flags.append("RAW")
    if a["kv"] and _short(a["kv"]) != _short(b["kv"]):
        flags.append(f"KV {_short(a['kv'])}/{_short(b['kv'])}")
        withheld.append("kv")
    if report.quant_mismatch:
        flags.append(f"QUANT {report.quant[1]}/{report.quant[0]}")
        withheld.append("quant")
    if report.comm_bound_bs is not None and bs >= report.comm_bound_bs:
        flags.append("COMM")
        withheld.append("comm")
    if a["mode"] == "eager":
        flags.append("EAGER")
    if not report.method_matched:
        withheld.append("method")
    if report.serving_mismatch:
        withheld.append("serving")
    if report.workload_mismatch:
        withheld.append("workload")
    if report.not_comparable:
        withheld.append("run")
    if report.mix_diff:
        withheld.append("mix")
    if report.settings_diff:
        withheld.append("settings")
    if report.setup_diff:
        withheld.append("setup")
    tps_a, tps_b = bs * 1000.0 / ms_a, bs * 1000.0 / ms_b
    return {
        "group": a["group"],
        "ctx": a["ctx"],
        "bs": bs,
        "tp": a["tp"],
        "ours_ms": ms_a,
        "theirs_ms": ms_b,
        "ours_tok_s": tps_a,
        "theirs_tok_s": tps_b,
        "ratio": None if withheld else tps_a / tps_b,
        "r2": r2,
        "flags": flags,
        "withheld": withheld,
    }


def pair(ours, theirs, allow_method_mismatch=False, now=0.0, setup=()):
    o, t = ours.header, theirs.header
    serving = (o["serving_style"] or "aggregated", t["serving_style"] or "aggregated")
    quant = (o["quant"] or t["quant"], t["quant"])
    hashes = (o["workload_hash"], t["workload_hash"])
    a = {(r["ctx"], r["bs"], r["tp"]): r for r in ours.rows}
    b = {(r["ctx"], r["bs"], r["tp"]): r for r in theirs.rows}
    comm = t["comm_bound_bs"] if t["comm_bound_bs"] is not None else o["comm_bound_bs"]
    rules = rule_diff(o.get("latency_rules"), t.get("latency_rules"))
    marginal = o["method"] in MARGINAL and t["method"] in MARGINAL
    report = Report(
        ours=ours,
        theirs=theirs,
        age_days=age_days(theirs, now),
        nccl_mismatch=_nccl_mismatch(ours, theirs),
        serving=serving,
        quant=quant,
        serving_mismatch=not serving_style_compatible(serving[1], serving[0]),
        quant_mismatch=quant[0] != quant[1],
        method_matched=(marginal and not rules) or bool(allow_method_mismatch),
        workload_mismatch=all(hashes) and hashes[0] != hashes[1],
        comm_bound_bs=None if comm is None else int(comm),
        tps_without_theirs=sorted({k[2] for k in a} - {k[2] for k in b}),
        mix_diff=mix_diff(o.get("workload_mix"), t.get("workload_mix")),
        not_comparable=[
            (side, h["not_comparable"]) for side, h in (("engine", o), ("vllm", t)) if h.get("not_comparable")
        ],
        rows=[],
        ours_only=sorted(set(a) - set(b)),
        theirs_only=sorted(set(b) - set(a)),
        rule_diff=rules,
        settings_diff=settings_diff(o, t),
        setup_diff=list(setup),
    )
    report.rows = [pair_row(a[k], b[k], report) for k in sorted(set(a) & set(b))]
    return report


def settings_diff(ours, theirs) -> list[str]:
    """Compare the layer cut for every grid. Raw bench logs do not state settings or KV pool size."""
    keys = ("layers",) if None in (ours["settings"], theirs["settings"]) else ("settings", "kv_cache_tokens", "layers")
    return [f"engine.{k} {ours[k]!r} vs {theirs[k]!r}" for k in keys if ours.get(k) != theirs.get(k)]


def _cells(keys):
    return ", ".join(f"{c}x{b}" + (f"@tp{t}" if t != 1 else "") for c, b, t in keys)


def render_preamble(report):
    t, o = report.theirs.header, report.ours.header
    lines = list(report.ours.notes) + list(report.theirs.notes)
    nccl = t["nccl_algo"] or t["nccl_proto"]
    lines.append(
        f"vLLM {t['timestamp']} ({report.age_days:.1f}d)  "
        f"vllm {t['version']}  {t['gpu']}  {t['model']}  "
        f"{t['dtype']}  grid {t['grid']}  {t['graph_mode']}"
        + (f"  bench {t['bench_sha'][:9]}" if t["bench_sha"] else "")
        + (f"  engine {t['engine_sha'][:9]}" if t["engine_sha"] else "")
        + (f"  prompts {t['prompt_mode']}" if t["prompt_mode"] else "")
        + (f"  eval_pos {t['eval_pos']}" if t["eval_pos"] else "")
        + (f"  nccl={t['nccl_algo']}/{t['nccl_proto']}" if nccl else "")
    )
    if report.age_days > STALE_DAYS:
        lines.append(f"WARNING: baseline older than {STALE_DAYS}d; re-run `just run configs/runs/<wl>.yaml`")
    if report.nccl_mismatch:
        lines.append(f"NCCL MISMATCH engine={o['nccl_algo']}/{o['nccl_proto']} vllm={t['nccl_algo']}/{t['nccl_proto']}")
    if report.serving_mismatch:
        lines.append(f"SERVING MISMATCH engine={report.serving[0]} vllm={report.serving[1]}; ratios withheld")
    if report.quant_mismatch:
        lines.append(f"QUANT MISMATCH engine={report.quant[0]} vllm={report.quant[1]}; ratios withheld")
    if report.workload_mismatch:
        lines.append(f"WORKLOAD MISMATCH engine={o['workload_hash']} vllm={t['workload_hash']}; ratios withheld")
    for side, why in report.not_comparable:
        lines.append(f"NOT COMPARABLE {side}: {why}; ratios withheld")
    lines += [f"MIX DIFF {d}; ratios withheld" for d in report.mix_diff]
    lines += [f"SETTINGS DIFF {d}; ratios withheld" for d in report.settings_diff]
    lines += [f"SETUP DIFF {d}; ratios withheld" for d in report.setup_diff]
    forced = "; forced by allow_method_mismatch" if report.method_matched else "; ratios withheld"
    lines += [f"RULE DIFF {d}{forced}" for d in report.rule_diff]
    lines += [f"SERVER DIFF {d}" for d in report.server_diff]
    if not report.method_matched or report.serving_mismatch or report.quant_mismatch:
        lines.append(
            "engine log times one synchronized step per iteration; the baseline "
            "is a pipelined slope. Not the same quantity, so ratios are withheld "
            "(QBENCH_ALLOW_METHOD_MISMATCH=1 to force)."
        )
    lines.append("")
    if report.tps_without_theirs:
        base_tps = sorted({r["tp"] for r in report.theirs.rows})
        lines.append(
            f"tp mismatch: engine rows at tp {report.tps_without_theirs} have no "
            f"baseline (baseline holds tp {base_tps}); capture one per tp"
        )
    return lines


def render_table(report):
    lines = [
        (
            f"{'group':<20} {'ctx':>6} {'bs':>4} {'tp':>4} {'ours ms':>10} {'vllm ms':>9} "
            f"{'ours tok/s':>12} {'vllm tok/s':>11} {'ratio':>7} {'r2':>7}"
        )
    ]
    for r in report.rows:
        ratio = f"{'--':>7}" if r["ratio"] is None else f"{r['ratio']:>6.2f}x"
        lines.append(
            f"{r['group']:<20} {r['ctx']:>6} {r['bs']:>4} {r['tp']:>4} {r['ours_ms']:>10.3f} "
            f"{r['theirs_ms']:>9.3f} {r['ours_tok_s']:>12.0f} {r['theirs_tok_s']:>11.0f} "
            f"{ratio} {r['r2']:>7.5f}" + "".join(f"  {f}" for f in r["flags"])
        )
    if any("comm" in r["withheld"] for r in report.rows):
        lines.append(
            f"\nCOMM = collective-bound (bs>={report.comm_bound_bs}): absolute ms is "
            f"dominated by the shared TP allreduce and is node/NCCL-specific; "
            f"cross-node reference anchoring is not meaningful for these cells."
        )
    if report.ours_only:
        lines.append(f"\nours-only: {_cells(report.ours_only)}")
    if report.theirs_only:
        lines.append(f"vLLM-only: {_cells(report.theirs_only)}")
    return lines


def render(report, grid=True):
    """No table when no cell pairs. grid False, for two serve runs, keeps only their server differences: the grid
    header and its gates say nothing of a serving table, which states its own."""
    lines = render_preamble(report) if grid else [f"SERVER DIFF {d}" for d in report.server_diff]
    if report.rows:
        lines += render_table(report)
    if report.agreement:
        lines += [""] + render_agreement(report.agreement)
    return "".join(line + "\n" for line in lines)


# Config paths an engine owns: how it is installed, reached and tuned. Everything else is the setup two engines must
# share before their serving numbers rank; extra holds one block per engine, each adapter reads only its own, and the
# adapters refuse an extra flag their field table owns.
ENGINE_OWNED = ("engine.name", "engine.image", "engine.env", "engine.extra", "engine.port", "hardware.provision")
# Config keys that name or describe a run rather than set it up.
RUN_IDENTITY = ("origins", "run_name", "provenance")
# Startup-log facts (SERVER_LOG_KEYS) two engines must have run alike: an engine default or an extra flag can set
# them past the config, and each changes what a token costs. Expert parallel is left out: the adapters' tables own it
# and vLLM 0.31 does not log it.
EFFECTIVE_SETUP = (
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "data_parallel_size",
    "prefix_caching",
    "chunked_prefill",
    "speculative_config",
    # The scheduler limits as the server resolved them (engine.max_running, prefill_chunk_tokens, graph_max_batch
    # set them, else each engine's default): unread counts as a difference, so pin them for an engine comparison.
    "max_running",
    "prefill_chunk_tokens",
    "graph_max_batch",
    # A KV tier in host memory (vLLM's KV offloading, SGLang's hierarchical cache and the like) serves prefixes the
    # GPU pool has evicted, which the other engine prefills again.
    "cpu_kv_tier",
)
# Each engine names its draft method its own way and SGLang counts no accepted tokens, so two engines' speculative
# setups cannot be shown to match, and acceptance decides what a token costs.
SPEC_ACROSS_ENGINES = (
    "speculative decoding on in both: method, draft length and acceptance are not comparable across engines"
)
# Each engine sizes and fills its host-memory KV tier its own way, so two tiers cannot be shown to match either.
CPU_KV_ACROSS_ENGINES = "a CPU KV tier on in both: each engine sizes and fills its own, so they are not comparable"


# engine.env is engine-owned (an install path or cache dir differs by engine), but these change how any engine runs
# its kernels and collectives, so two engines' runs must set them alike.
RUNTIME_ENV_PREFIXES = ("NCCL_", "TORCH", "PYTORCH_", "NVIDIA_TF32")
RUNTIME_ENV = ("CUDA_DEVICE_MAX_CONNECTIONS", "CUDA_LAUNCH_BLOCKING", "CUDA_MODULE_LOADING", "OMP_NUM_THREADS")


def runtime_env(config, provenance=None) -> dict:
    prov = provenance or {}
    env = ((prov.get("server_observed") or {}).get("process") or {}).get("env")
    if env is None and prov.get("server_env") in ("controlled", "docker -e"):
        env = prov.get("launch_env")
    if env is None:
        env = dict(((config or {}).get("engine") or {}).get("env") or {})
        env.update(prov.get("inherited_env") or {})
        for key in prov.get("launch_env_drop") or ():
            env.pop(key, None)
        env.update(prov.get("launch_env") or {})
    return {
        k: str(v)
        for k, v in env.items()
        if (k in RUNTIME_ENV or k.startswith(RUNTIME_ENV_PREFIXES)) and not env_map.location_env(k)
    }


def plan_key(row):
    """The key the plan gives a request: its session and turn, or a single-turn request's index. Two runs of one
    plan_hash share these keys; their planned_digest differs, since each run salts its plays itself."""
    if row.get("session_id") is not None:
        return f"{row['session_id']} turn {row.get('turn_index')}"
    return f"request {row.get('request_index')}"


def served_tokens(results_dir, field) -> dict:
    """What each successful request was planned as and served with, by its plan key: (planned digests, its
    input_tokens or output_tokens)."""
    out: dict = {}
    path = Path(results_dir) / "requests.jsonl"
    if path.exists():
        for row in json_lines(path):
            if row.get("success") and row.get(field) is not None:
                digests, tokens = out.setdefault(plan_key(row), (set(), set()))
                digests.add(row.get("planned_digest"))
                tokens.add(row[field])
    return out


def prompt_token_diff(baseline_dir, run_dir) -> list[str]:
    """Two runs of one plan served the same prompts only if every request both completed was served at the same prompt
    length: a chat template or tokenizer one engine applies differently changes it, and the 5% mix tolerance would
    let that pass."""
    a, b = served_tokens(baseline_dir, "input_tokens"), served_tokens(run_dir, "input_tokens")
    joined = [k for k in a if k in b]
    if not joined:
        return ["prompt tokens: no completed request of one run joins the other's by session and turn"]
    why = []
    planned = [k for k in joined if a[k][0] != b[k][0]]
    if planned:
        why.append(
            f"planned requests differ on {len(planned)} of {len(joined)} both served (first {planned[0]}): the runs "
            "salted their plays differently; set workload.salt_run"
        )
    served = [k for k in joined if a[k][1] != b[k][1]]
    if served and not planned:
        first = served[0]
        why.append(
            f"prompt tokens differ on {len(served)} of {len(joined)} requests both served (first {first}: "
            f"{sorted(a[first][1])} vs {sorted(b[first][1])}): the engines templated or tokenized the prompts differently"
        )
    return why


def output_token_diff(baseline, run) -> list[str]:
    """Serve's whole-run window has no workload mix, so the output lengths of the requests both runs completed stand
    in for it, within MIX_TOLERANCE; lengths neither run recorded count only where both runs pinned them."""
    a, b = served_tokens(baseline.path, "output_tokens"), served_tokens(run.path, "output_tokens")
    joined = [k for k in a if k in b]
    if not joined:
        unpinned = [r.path.name for r in (baseline, run) if not r.pins_output_lengths]
        if not unpinned:
            return []
        return [
            f"output tokens: none recorded for a request both runs completed, and unpinned in {', '.join(unpinned)} "
            "(mode.exact_output_length or mode.ignore_eos)"
        ]
    why = []
    for stat, read in (("p50", lambda v: percentile(v, 50)), ("mean", statistics.fmean)):
        x, y = (read([min(side[k][1]) for k in joined]) for side in (a, b))
        if abs(x - y) > MIX_TOLERANCE * max(abs(x), abs(y)):
            why.append(f"output tokens {stat}: {x:g} vs {y:g} over the {len(joined)} requests both completed")
    return why


# Two engines' KV pools, in tokens, within this share of each other: under KV pressure the larger pool preempts less,
# which ranks memory accounting (gpu_util means a different fraction to each engine), not serving.
KV_TOLERANCE = MIX_TOLERANCE
SAME_ENGINE_KV_TOLERANCE = 0.005


def owned_by_engine(path):
    return any(path == p or path.startswith(p + ".") for p in ENGINE_OWNED)


def setup_diff(a, b) -> list[str]:
    """Name every path of the shared setup two configs set differently: all but what names the run or what an engine
    owns (schema.config_diff)."""
    # The observed-idle cutoff labels a separate TTFT breakdown; it shapes none of the metrics ranked here.
    return config_diff(
        a, b, skip=RUN_IDENTITY + ENGINE_OWNED + ("mode.ttft_idle_s", "hardware.hf_home", "hardware.visible_devices")
    )


def measured_number(value):
    """JSON booleans and nonfinite/negative measurements cannot produce a ratio."""
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


@dataclass(frozen=True)
class Metric:
    label: str
    key: tuple  # path inside the window section
    higher_is_better: bool
    # Ranked only between runs of one engine: across engines it measures something other than the label says.
    within_engine: bool = False

    def read(self, section):
        value = section
        for k in self.key:
            value = value.get(k) if isinstance(value, dict) else None
        return value if measured_number(value) else None

    def advantage(self, value, baseline):
        """How many times better value is than baseline: above 1 is better, whichever way the metric points."""
        numerator, denominator = (value, baseline) if self.higher_is_better else (baseline, value)
        if numerator is None or not denominator:
            return None
        ratio = numerator / denominator
        return ratio if math.isfinite(ratio) else None


def _percentiles(label, key, names, within_engine=False):
    return tuple(Metric(f"{label} p{n.lstrip('p')} ms", (key, n), False, within_engine) for n in names)


# A chunk is as many tokens as the engine puts in one stream event (SGLang's stream_interval, vLLM's coalescing, a
# speculative step's accepted run), so two engines' gaps differ by how they stream as much as by how fast they decode.
CHUNK_GAP_ACROSS_ENGINES = "chunk gap ratios rank runs of one engine only: chunk size is each engine's streaming choice"


# A session run's numbers come from its steady window, a single-turn run's from serve's whole run (law 4 and the
# window rule in AGENTS.md). Percentile keys differ: steady writes 50, serve p50.
WINDOW_METRICS = {
    "steady": (
        *_percentiles("TTFT", "ttft_ms", ("50", "90", "99")),
        *_percentiles("TPOT", "tpot_ms", ("50", "90", "99")),
        *_percentiles("chunk gap", "chunk_gap_ms", ("50", "99"), within_engine=True),
        Metric("interactivity p90 tok/s", ("interactivity_p90_tok_s",), True),
        Metric("output tok/s", ("output_token_throughput",), True),
        Metric("requests/s", ("request_throughput",), True),
        Metric("sessions/h", ("sessions_per_hour",), True),
    ),
    "serve": (
        *_percentiles("TTFT", "ttft_ms", ("p50", "p90", "p99")),
        *_percentiles("TPOT", "tpot_ms", ("p50", "p90", "p99")),
        Metric("output tok/s", ("tok_s",), True),
        Metric("requests/s", ("req_s",), True),
    ),
}


@dataclass(frozen=True)
class ServeRun:
    """One serve run dir as the serving table reads it."""

    path: Path
    run: dict

    @classmethod
    def read(cls, path):
        path = Path(path)
        doc = json_record(path / "run.json")
        prov = doc.get("provenance") or {}
        observed = prov.get("server_observed") or {}
        process = observed.get("process") or {}
        docker_argv = prov.get("server_env") == "docker -e" and not process.get("argv")
        inherited = prov.get("inherited_env") is not None and process.get("env") is None
        if docker_argv or inherited:
            try:
                launch = json.loads((path / "engine.json").read_text())
            except (OSError, ValueError):
                launch = {}
            spec = launch.get("launch_spec") or {}
            if inherited and spec.get("env_drop"):
                prov["launch_env_drop"] = spec["env_drop"]
            if docker_argv and launch.get("container_id") and launch.get("image") and spec.get("server_argv"):
                observed["process"] = {
                    "argv": spec["server_argv"],
                    "env": prov.get("launch_env"),
                    "image": launch["image"],
                }
                # observed is a new dict when run.json has no server_observed, or an empty one.
                prov["server_observed"] = observed
        return cls(path, doc)

    @property
    def is_serve(self) -> bool:
        mode = (self.run.get("config") or {}).get("mode") or {}
        return mode.get("mode", "serve") == "serve" and not (self.summary.get("grid") or self.run.get("steps"))

    @property
    def summary(self) -> dict:
        return self.run.get("summary") or {}

    @property
    def provenance(self) -> dict:
        return self.run.get("provenance") or {}

    def recorded_engines(self) -> set[str]:
        config = (self.run.get("config") or {}).get("engine") or {}
        return {name for name in (self.provenance.get("engine"), config.get("name")) if isinstance(name, str) and name}

    @property
    def engine(self) -> str:
        return self.provenance.get("engine") or next(iter(self.recorded_engines()), "?")

    @property
    def window(self) -> str | None:
        return next((name for name in WINDOW_METRICS if name in self.summary), None)

    def inapplicable_latencies(self, window):
        """A missing decode or chunk measurement needs a complete request sample showing why."""
        section = self.summary[window]
        rows = [r for r in read_rows(self.path) if r.get("success") is True]
        expected = section.get("n")
        if window == "steady":
            start, end = section.get("start_s"), section.get("end_s")
            if not all(measured_number(t) for t in (start, end)):
                return set()
            expected = section.get("requests_inside")
            inside = []
            for row in rows:
                sent = row.get("sent_at_ms", row.get("semaphore_acquired_at_ms"))
                done = row.get("completed_at_ms")
                if not measured_number(sent) or not measured_number(done):
                    return set()
                if sent >= start * 1000 and start * 1000 < done <= end * 1000:
                    inside.append(row)
            rows = inside
        if not rows or type(expected) is not int or len(rows) != expected:
            return set()
        absent: set[str] = set()
        if all(type(n := row.get("output_tokens")) is int and 0 <= n < 2 for row in rows):
            absent.update(("tpot_ms", "interactivity_p90_tok_s"))
        if all(row.get("itl_ms") == [] for row in rows):
            absent.add("chunk_gap_ms")
        return absent

    @property
    def startup_log(self) -> dict:
        """observe.log_settings' record; {"why": ...} when qbench read no log, as for an attached server."""
        return (self.provenance.get("server_observed") or {}).get("log") or {"why": "server not observed"}

    @property
    def asked(self) -> dict:
        """engine.settings and the MATCHED values the config asked for."""
        engine = (self.run.get("config") or {}).get("engine") or {}
        return {"settings": settings_of(engine), **{name: engine.get(name) for name in MATCHED}}

    @property
    def pins_output_lengths(self) -> bool:
        mode = (self.run.get("config") or {}).get("mode") or {}
        return bool(mode.get("exact_output_length") or mode.get("ignore_eos"))

    @property
    def graphs_asked_off(self) -> bool:
        return ((self.run.get("config") or {}).get("engine") or {}).get("cudagraph") is False

    @property
    def effective_setup(self) -> dict | None:
        """What the server's startup log says it ran, speculative decoding as on or off (each engine names its own
        method); None when no log was read, so nothing about the server is known."""
        log = self.startup_log
        if "why" in log:
            return None
        out = {k: log.get(k) for k in EFFECTIVE_SETUP}
        if out["speculative_config"] is not None:
            out["speculative_config"] = "off" if out["speculative_config"] in ("None", "null") else "on"
        sizes = log.get("cudagraph_capture_sizes")
        # vLLM logs a decode graph cap with graphs off too; the config says eager only while no graph was captured.
        if self.graphs_asked_off and not sizes:
            out["graph_max_batch"] = 0
        elif out["graph_max_batch"] is None:
            # SGLang's log, or a vLLM run.json from before graph_max_batch was read: the largest graph is the cap.
            out["graph_max_batch"] = max(sizes) if sizes else None
        return out

    @property
    def kv_tokens(self) -> int | None:
        """The KV pool every engine (data parallel rank) reported, summed."""
        pools = self.startup_log.get("kv_cache_tokens")
        return sum(pools) if pools else None

    def facts(self) -> str:
        """The engine side of the run, shown beside the table: these differ between engines on purpose."""
        setup = self.effective_setup or {}
        version = self.provenance.get("engine_version") or "?"
        kv = self.startup_log.get("kv_cache_tokens") or "?"
        engine = (self.run.get("config") or {}).get("engine") or {}
        own = {
            k: v for k, v in (("env", engine.get("env")), ("extra", (engine.get("extra") or {}).get(self.engine))) if v
        }
        return f"{self.engine} {version}  KV tokens {kv}  spec {setup.get('speculative_config', '?')}" + "".join(
            f"  {k} {v}" for k, v in own.items()
        )

    def rule_diff_against(self, baseline) -> list[str]:
        return rule_diff(latency_rules(baseline.run), latency_rules(self.run))

    def withheld_against(self, baseline, allow_method_mismatch=False) -> list[str]:
        """Why this run's ratios against the baseline run are withheld: the gates pair() applies to serve runs, plus
        the setup an engine comparison must share. The baseline is checked for comparability as well."""
        why = [f"not comparable: {r}" for r in [not_comparable(self.run)] if r]
        if self is baseline:
            return why
        plans = tuple((r.summary.get("workload") or {}).get("plan_hash") for r in (baseline, self))
        if not all(plans) or plans[0] != plans[1]:
            why.append(f"plan {plans[0]} vs {plans[1]}: not the same requests")
        why += [f"setup {d}" for d in setup_diff(baseline.run.get("config") or {}, self.run.get("config") or {})]
        for key in ("gpu", "weights_revision"):
            if (
                not baseline.provenance.get(key)
                or not self.provenance.get(key)
                or baseline.provenance[key] != self.provenance[key]
            ):
                why.append(f"{key} {baseline.provenance.get(key)!r} vs {self.provenance.get(key)!r}")
        if self.engine == baseline.engine:
            why += [f"server {d}" for d in server_parity(baseline.run, self.run)]
        else:
            why += self.effective_diff(baseline) + prompt_token_diff(baseline.path, self.path)
        if not allow_method_mismatch:
            why += [f"rule {d}" for d in self.rule_diff_against(baseline)]
        steady = baseline.summary.get("steady") or {}, self.summary.get("steady") or {}
        fields = MIX_FIELDS if self.engine == baseline.engine else ASKED_FIELDS
        why += [f"mix {d}" for d in mix_diff(steady[0].get("workload_mix"), steady[1].get("workload_mix"), fields)]
        if baseline.window == self.window == "serve":
            why += [f"mix {d}" for d in output_token_diff(baseline, self)]
        return why

    def effective_diff(self, baseline) -> list[str]:
        """Two engines' startup setups; one that was not read is a difference, as in server_parity."""
        mine, theirs = self.effective_setup, baseline.effective_setup
        if mine is None or theirs is None:
            unseen = [r.path.name for r in (baseline, self) if r.effective_setup is None]
            return [f"server setup not observed in {', '.join(unseen)} (no startup log, as for an attached server)"]
        why = [
            f"server ran {k} {theirs[k]!r} vs {mine[k]!r}"
            for k in EFFECTIVE_SETUP
            if theirs[k] is None or mine[k] is None or theirs[k] != mine[k]
        ]
        why += [
            f"server captured CUDA graphs {run.startup_log['cudagraph_capture_sizes']} in {run.path.name}, whose "
            "engine.cudagraph is false"
            for run in (baseline, self)
            if run.graphs_asked_off and run.startup_log.get("cudagraph_capture_sizes")
        ]
        if theirs["speculative_config"] == mine["speculative_config"] == "on":
            why.append(SPEC_ACROSS_ENGINES)
        if theirs["cpu_kv_tier"] and mine["cpu_kv_tier"]:
            why.append(CPU_KV_ACROSS_ENGINES)
        env = (
            runtime_env(baseline.run.get("config"), baseline.provenance),
            runtime_env(self.run.get("config"), self.provenance),
        )
        why += [
            f"engine.env {k} {env[0].get(k)!r} vs {env[1].get(k)!r}"
            for k in sorted(set(env[0]) | set(env[1]))
            if env[0].get(k) != env[1].get(k)
        ]
        kv = baseline.kv_tokens, self.kv_tokens
        if None in kv:
            why.append(f"server KV pool {kv[0]!r} vs {kv[1]!r} tokens: not read from a startup log")
        elif abs(kv[0] - kv[1]) > KV_TOLERANCE * max(kv):
            why.append(
                f"server KV pool {kv[0]} vs {kv[1]} tokens, over {KV_TOLERANCE:.0%} apart: pin both with "
                "engine.kv_cache_tokens"
            )
        return why


@dataclass
class ServingComparison:
    """Serve runs of one plan side by side, each run's metrics as a ratio against the first run's."""

    runs: list
    labels: list
    window: str | None
    withheld: dict  # label -> reasons its ratios are withheld
    invalid: dict  # label -> why its window has no numbers
    rows: list
    forced_rules: dict = field(default_factory=dict)

    @classmethod
    def of(cls, runs, allow_method_mismatch=False):
        labels = run_labels(runs)
        windows = {run.window for run in runs}
        window = windows.pop() if len(windows) == 1 else None
        withheld = {label: run.withheld_against(runs[0], allow_method_mismatch) for label, run in zip(labels, runs)}
        forced_rules = {}
        if allow_method_mismatch:
            for label, run in zip(labels[1:], runs[1:]):
                if diffs := run.rule_diff_against(runs[0]):
                    forced_rules[label] = diffs
        if window is None:
            reason = f"window: {', '.join(f'{lb} {r.window}' for lb, r in zip(labels, runs))}"
            withheld = {label: [*why, reason] for label, why in withheld.items()}
        invalid = {
            label: section.get("reason") or "window not valid"
            for label, run in zip(labels, runs)
            if window and (not (section := run.summary.get(window) or {}) or not section.get("valid", True))
        }
        rows = []
        for metric in WINDOW_METRICS.get(window or "", ()):
            values = [None if lb in invalid else metric.read(run.summary[window]) for lb, run in zip(labels, runs)]
            across = metric.within_engine and any(run.engine != runs[0].engine for run in runs[1:])
            ratios = [
                None
                if withheld[lb] or withheld[labels[0]] or (metric.within_engine and run.engine != runs[0].engine)
                else metric.advantage(v, values[0])
                for lb, v, run in zip(labels[1:], values[1:], runs[1:])
            ]
            rows.append(
                {"metric": metric.label, "values": values, "vs_first": ratios}
                | ({"note": CHUNK_GAP_ACROSS_ENGINES} if across else {})
            )
        return cls(runs, labels, window, withheld, invalid, rows, forced_rules)

    @property
    def complete(self) -> bool:
        """Every run has numbers and every ratio stands."""
        if not self.window or self.invalid or any(self.withheld.values()):
            return False
        sections = [run.summary[self.window] for run in self.runs]
        if any((section.get("withheld") or {}).get("ttft_ms") for section in sections):
            return False
        inapplicable = {}
        for i, run in enumerate(self.runs[1:], 1):
            if not any(row["vs_first"][i - 1] is not None for row in self.rows):
                return False
            for metric, row in zip(WINDOW_METRICS[self.window], self.rows):
                if row["vs_first"][i - 1] is not None or (metric.within_engine and run.engine != self.runs[0].engine):
                    continue
                left, right = row["values"][0], row["values"][i]
                if left is not None and right is not None:
                    # An observed zero denominator has no finite ratio. Overflow from two positive values is invalid.
                    if (left if metric.higher_is_better else right) == 0:
                        continue
                    return False
                key = metric.key[0]
                for j, value in ((0, left), (i, right)):
                    if value is not None or sections[j].get(key) is not None:
                        return False
                    if key == "interactivity_p90_tok_s" and (sections[j].get("tpot_ms") or {}).get("90") == 0:
                        continue
                    if key not in ("tpot_ms", "interactivity_p90_tok_s", "chunk_gap_ms"):
                        return False
                    if j not in inapplicable:
                        inapplicable[j] = self.runs[j].inapplicable_latencies(self.window)
                    if key not in inapplicable[j]:
                        return False
        return True

    @property
    def settings(self) -> str:
        """matched, with its values, when every run asked for the same matched settings (each run checked its own
        server took them before it measured); else each run's settings and each MATCHED setting its server reported
        otherwise."""
        asked = [run.asked for run in self.runs]
        if asked[0]["settings"] == "matched" and all(a == asked[0] for a in asked):
            return "matched " + ", ".join(f"{name} {asked[0][name]}" for name in MATCHED)
        reported = {name: [run.startup_log.get(name) for run in self.runs] for name in MATCHED}
        differ = [
            f"{name} {' vs '.join(map(repr, got))}" for name, got in reported.items() if got.count(got[0]) < len(got)
        ]
        each = ", ".join(f"{label} {a['settings']}" for label, a in zip(self.labels, asked))
        return "not matched: " + "; ".join([each, *differ])

    def render(self) -> str:
        plan = served_workload(self.runs[0].summary)
        lines = [f"SERVING window {self.window or '--'}  plan {plan}  ratios: times better than {self.labels[0]}"]
        lines.append(f"SETTINGS {self.settings}")
        lines += [f"RUN {label:<12} {run.path.name}  {run.facts()}" for label, run in zip(self.labels, self.runs)]
        lines += [f"WITHHELD {label}: {why}" for label, reasons in self.withheld.items() for why in reasons]
        for label, diffs in self.forced_rules.items():
            lines += [f"RULE DIFF {d}; forced by allow_method_mismatch ({self.labels[0]} vs {label})" for d in diffs]
        lines += [f"NO WINDOW {label}: {why}" for label, why in self.invalid.items()]
        if self.rows:
            width = max(12, *(len(lb) + 2 for lb in self.labels))
            head = f"{'metric':<24}" + "".join(f"{lb:>{width}}" for lb in self.labels)
            head += "".join(f"{lb + ' x':>{width + 2}}" for lb in self.labels[1:])
            lines += ["", head]
            for row in self.rows:
                cells = "".join(f"{'--' if v is None else f'{v:.2f}':>{width}}" for v in row["values"])
                cells += "".join(f"{'--' if r is None else f'{r:.2f}x':>{width + 2}}" for r in row["vs_first"])
                lines.append(f"{row['metric']:<24}{cells}")
            lines += [f"NOTE {note}" for note in dict.fromkeys(r["note"] for r in self.rows if "note" in r)]
        return "".join(line + "\n" for line in lines)

    def to_json(self) -> dict:
        return {
            "window": self.window,
            "settings": self.settings,
            "runs": [{"label": lb, "dir": str(r.path), "engine": r.engine} for lb, r in zip(self.labels, self.runs)],
            "withheld": self.withheld,
            **({"forced_rules": self.forced_rules} if self.forced_rules else {}),
            "invalid": self.invalid,
            "rows": self.rows,
        }


def run_labels(runs) -> list[str]:
    """The engine names when they differ, else the run dir names, else the full paths: one label per run."""
    for labels in ([r.engine for r in runs], [r.path.name for r in runs], [str(r.path) for r in runs]):
        if len(set(labels)) == len(labels):
            return labels
    return [f"{i}:{r.path}" for i, r in enumerate(runs)]


def serving_of(paths, allow_method_mismatch=False) -> ServingComparison | None:
    """The serving table of serve run dirs, the first as the reference; None when any path is not one."""
    if not all((Path(p) / "run.json").is_file() for p in paths):
        return None
    runs = [ServeRun.read(p) for p in paths]
    return ServingComparison.of(runs, allow_method_mismatch) if all(r.is_serve for r in runs) else None


def recorded_setup_diff(ours, theirs) -> list[str]:
    """How two grid run dirs' run.json record what they ran apart: the shared setup (setup_diff), the GPU and the
    weights revision, one a run does not record counting as a difference. A run dir of no grid states none."""
    docs = []
    for path in (theirs, ours):
        try:
            docs.append(json_record(Path(path) / "run.json"))
        except FileNotFoundError:
            return []
    configs = [doc.get("config") or {} for doc in docs]
    if not all((config.get("mode") or {}).get("grid") for config in configs):
        return []
    why = setup_diff(*configs)
    for key in ("gpu", "weights_revision"):
        recorded = [(doc.get("provenance") or {}).get(key) for doc in docs]
        if not all(recorded) or recorded[0] != recorded[1]:
            why.append(f"{key} {recorded[0]!r} vs {recorded[1]!r}")
    return why


def pair_paths(ours, theirs, values, allow=False, floors=()):
    """The cell pairing of two inputs (run dirs, baselines or bench logs), with the recorded setup, server parity and
    agreement rows when both are run dirs; xval pairs each engine's grid run with the reference's here."""
    run_dirs = Path(ours).is_dir() and Path(theirs).is_dir()
    setup = recorded_setup_diff(ours, theirs) if run_dirs else []
    report = pair(read_side(ours, values), read_side(theirs, values), allow, now=time.time(), setup=setup)
    if run_dirs:
        # Serve runs only: a grid's bench is its own engine, with no server to observe.
        files = [Path(p) / "run.json" for p in (ours, theirs)]
        runs = [ServeRun.read(f.parent).run for f in files if f.is_file()]
        if len(runs) == 2 and not any((r.get("summary") or {}).get("grid") for r in runs):
            report.server_diff = server_parity(*runs)
        report.agreement = agreement(ours, theirs, floors)
    return report


def agreement(ours, theirs, floors=()) -> list:
    """Greedy and FIDELITY rows of ours against the reference theirs, and BAND against the floor runs. Scores are
    compared only between complete runs of one plan and one checkpoint; otherwise the verdict is WITHHELD."""
    candidate, reference = ScoredRun.read(ours), ScoredRun.read(theirs)
    if not (floors or candidate.scored or reference.scored):
        return compare_runs(candidate.rows, reference.rows)
    reason = fidelity_blocker([reference, candidate])
    rows = [withheld_row("FIDELITY", reason)] if reason else compare_runs(candidate.rows, reference.rows)
    if floors:
        rows.append(band(candidate, reference, [ScoredRun.read(f) for f in floors]))
    return rows


def verdicts(rows, check) -> list:
    """The verdicts rows give for check, FIDELITY or BAND."""
    kind = {"FIDELITY": "logit_summary", "BAND": "band"}[check]
    return [r["verdict"] for r in rows if r["kind"] == kind or r.get("check") == check]


def read_side(path, values):
    path = Path(path)
    if path.is_dir():
        return read_run(path)
    if path.read_text().lstrip().startswith("{"):
        return read_baseline(path)
    return read_bench_log(path, engine_facts(values))


def report_json(report):
    return json.loads(json.dumps(dataclasses.asdict(report), default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qbench compare", description=__doc__.splitlines()[0])
    ap.add_argument("ours", help="results/<run>/ dir, baselines/*.json, or bench log")
    ap.add_argument("theirs", help="results/<run>/ dir, baselines/*.json, or bench log")
    ap.add_argument(
        "--allow-method-mismatch", action="store_true", help="ratios even when the two sides time different quantities"
    )
    ap.add_argument(
        "--floor",
        action="append",
        default=[],
        metavar="RUN",
        help="a reference run at the engine's dtype; theirs is then the anchor "
        "and ours passes BAND within the worst floor run's argmax flips",
    )
    ap.add_argument(
        "--json", type=Path, default=None, help="report path (default results/compare/<ours>_vs_<theirs>.json)"
    )
    ap.add_argument(
        "--servers", action="store_true", help="only check that two run dirs measured the same server; exit 1 if not"
    )
    args = ap.parse_args(argv)
    for path in (args.ours, args.theirs, *args.floor):
        if not Path(path).exists():
            sys.exit(f"no results at {path}")
    if args.servers:
        if args.floor or args.json:
            ap.error("--servers takes no --floor or --json: it only compares the two servers")
        if not (Path(args.ours).is_dir() and Path(args.theirs).is_dir()):
            ap.error("--servers compares two run dirs")
        try:
            diff = server_parity(*(ServeRun.read(p).run for p in (args.ours, args.theirs)))
        except ConfigError as e:
            sys.exit(str(e))
        print("".join(f"SERVER DIFF {d}\n" for d in diff) or "SERVER PARITY same server\n", end="")
        sys.exit(1 if diff else 0)
    if args.floor and not all(Path(p).is_dir() for p in (args.ours, args.theirs, *args.floor)):
        ap.error("--floor compares logits runs: ours, theirs and every floor must be run dirs")

    values = env_map.read_env(only=ENV)
    allow = args.allow_method_mismatch or values.get("compare.allow_method_mismatch", False)
    try:
        report = pair_paths(args.ours, args.theirs, values, allow, args.floor)
        serving = serving_of([args.theirs, args.ours], allow)
    except ConfigError as e:
        sys.exit(str(e))
    if not report.ours.rows and not Path(args.ours).is_dir():
        print("".join(n + "\n" for n in report.ours.notes), end="")
        sys.exit(f"no engine rows parsed from {args.ours}")
    print(render(report, grid=bool(report.rows) or not serving) + (serving.render() if serving else ""), end="")

    a, b = (Path(p).name if Path(p).is_dir() else Path(p).stem for p in (args.ours, args.theirs))
    out = args.json or COMPARE_DIR / f"{a}_vs_{b}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = report_json(report) | ({"serving": serving.to_json()} if serving else {})
    out.write_text(json.dumps(doc, indent=2) + "\n")
    if not report.rows and not report.agreement and not serving:
        sys.exit("no overlapping (ctx, bs, tp) points")
    # A layer-cut candidate fails FIDELITY by design (bf16 router flips); its floor is the gate.
    gate = "BAND" if args.floor else "FIDELITY"
    if any(v in ("FAIL", "WITHHELD") for v in verdicts(report.agreement, gate)):
        sys.exit(1)


if __name__ == "__main__":
    main()
