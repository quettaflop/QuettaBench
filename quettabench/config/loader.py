"""Builds Configs; precedence: --set, a matrix point, env, run yaml, model yaml, hardware yaml, defaults."""

import itertools
import math
import re
import shutil
import subprocess
import typing
from pathlib import Path

import yaml

from quettabench.config import env_map
from quettabench.config.schema import (
    CHOICES,
    DICT_KEYS,
    GRID_ENGINE,
    MATCHED,
    NOT_ASKED,
    OTHER_ACCELERATORS,
    SECTIONS,
    Config,
    ConfigError,
    GridCfg,
    check_ep_legal,
    default_values,
    device_count,
    dict_field,
    parse_serving_style,
)
from quettabench.engines.base import managed_cpu_server
from quettabench.workloads import arrival, live, traces

MODEL_KEYS = {
    "name": "engine.model_name",
    "dtype": "engine.dtype",
    "tp": "engine.tp",
    "weights_gib": "engine.weights_gib",
    "max_model_len": "engine.max_model_len",
    "kv_cache_dtype": "engine.kv_cache_dtype",
    "kv_bytes_per_token": "engine.kv_bytes_per_token",
    "quant": "engine.quant",
    "ep": "engine.ep",
    "attention": "engine.attention",
    "num_experts": "engine.num_experts",
    "verified": "engine.verified",
    "quettaserve": "engine.extra.quettaserve",
    "provenance": "provenance",
    "compare": "compare",
}
QUETTASERVE_KEYS = ("crate", "test", "env_prefix", "family")
RUN_KEYS = ("model", "engine", "workload", "mode", "hardware", "matrix")
HARDWARE_FILE_KEYS = ("world", "timing_steps", "max_seq_headroom", "collective", "provision")
GRIDS_KEYS = ("grids", "step_points")
RATE_ARRIVALS = ("poisson", "ramp", "burst")
# Engines whose OpenAI server takes stream_options.continuous_usage_stats and cache_salt; SGLang has both
# (protocol.py StreamOptions and CompletionRequest/ChatCompletionRequest), its salt keyed into the radix tree.
REQUEST_FIELD_ENGINES = ("vllm", "sglang")
# Ranged paths whose None means the engine's own default.
UNSET_OK = (
    "engine.gpu_util",
    "engine.kv_cache_tokens",
    "engine.max_running",
    "engine.prefill_chunk_tokens",
    "engine.graph_max_batch",
    "engine.nsys_start_s",
    "workload.max_turns",
    "workload.isl_tokens",
    "workload.osl_tokens",
    "engine.max_model_len",
    "engine.layers",
    "engine.kv_bytes_per_token",
    "engine.weights_gib",
    "engine.num_experts",
    "workload.max_turn_index",
    "mode.warmup_concurrency",
    "mode.prefix_cache_block_size",
    "mode.sla_ttft_ms",
    "mode.sla_tpot_ms",
    "mode.eval_decode_pos",
)
# At most 200 chars (clear_run_dir's sibling name must fit in 255), no trailing '.'.
RUN_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,198}[A-Za-z0-9_-])?")
RESERVED_RUN_NAMES = ("probes", "compare", "baselines")
# A named trajectory trace's session window (schema.WorkloadCfg): which sessions replay, and how far.
SESSION_WINDOW = ("workload.min_turns", "workload.max_turns", "workload.isl_tokens", "workload.osl_tokens")
# Inclusive (low, high) bounds, None for none; a third value True excludes the low bound itself.
RANGES = {
    "engine.tp": (1, None),
    "engine.pp": (1, None),
    "workload.speed": (0, None, True),
    "mode.concurrency": (1, None),
    # vLLM takes a fraction in (0, 1] (config/cache.py:216).
    "engine.gpu_util": (0, 1, True),
    "engine.kv_cache_tokens": (1, None),
    "mode.duration_s": (0, None),
    "engine.max_running": (1, None),
    "engine.prefill_chunk_tokens": (1, None),
    "engine.graph_max_batch": (1, None),
    "engine.nsys_start_s": (0, None),
    "engine.nsys_length_s": (1, None),
    "workload.num_requests": (1, None),
    "mode.warmup": (0, None),
    "mode.discard_first": (0, None),
    "mode.min_success_rate": (0.0, 1.0),
    "workload.tool_wait_ms": (0.0, None),
    "workload.human_wait_ms": (0.0, None),
    "workload.min_turns": (1, None),
    "workload.max_turns": (1, None),
    "workload.isl_tokens": (1, None),
    "workload.osl_tokens": (1, None),
    # 0 would end every run at its first request.
    "mode.stall_abort_s": (0, None, True),
    "mode.ttft_idle_s": (0, None, True),
    "mode.timeout": (0, None, True),
    "hardware.ready_timeout_s": (0, None, True),
    "engine.port": (1, 65535),
    "hardware.world": (1, None),
    "hardware.timing_steps": (1, None),
    "hardware.max_seq_headroom": (0, None),
    "mode.fit_attempts": (1, None),
    "mode.fit_r2_stop": (0, 1, True),
    "mode.max_kv_fraction": (0, 1, True),
    "mode.eval_decode_pos": (0, None),
    "mode.temperature": (0, None),
    "mode.warmup_concurrency": (1, None),
    "mode.prefix_cache_block_size": (1, None),
    "mode.sla_ttft_ms": (0, None, True),
    "mode.sla_tpot_ms": (0, None, True),
    "engine.max_model_len": (1, None),
    "engine.layers": (1, None),
    "engine.kv_bytes_per_token": (1, None),
    "engine.weights_gib": (0, None, True),
    "engine.num_experts": (1, None),
    "workload.max_turn_index": (0, None),
}


def _nsys_window(values, where):
    """A capture window is timed on a serve run's clock and started by qbench on a server it launched itself."""
    if values["engine.nsys_start_s"] is None:
        return
    if values["engine.instrumentation"] != "nsys":
        raise ConfigError(f"{where}: engine.nsys_start_s times an nsys capture; set engine.instrumentation=nsys")
    if values["hardware.launcher"] != "local":
        raise ConfigError(
            f"{where}: engine.nsys_start_s needs hardware.launcher=local; qbench cannot start or stop the capture of a "
            f"server under {values['hardware.launcher']}"
        )
    if values["mode.grid"]:
        raise ConfigError(f"{where}: engine.nsys_start_s is seconds into a serve run; a grid run has no such clock")


def _matched(values, where):
    """engine.settings=matched needs every MATCHED setting, and a server whose startup log qbench reads to check
    them."""
    if values["engine.settings"] != "matched":
        return
    unset = [f"engine.{name}" for name in MATCHED if values[f"engine.{name}"] is None]
    if unset:
        raise ConfigError(
            f"{where}: engine.settings=matched pins {', '.join(MATCHED)} on every engine; set {', '.join(unset)}"
        )
    if values["hardware.launcher"] == "attach" or (values["mode.grid"] and values["mode.return_outputs"] != "none"):
        raise ConfigError(
            f"{where}: engine.settings=matched checks each setting in the server's startup log, so it needs a server "
            "qbench launches, not an attached one or vLLM built in this process"
        )


def _parse_yaml(text, where):
    try:
        return yaml.safe_load(text)
    except Exception as e:  # PyYAML's constructors raise ordinary exceptions on malformed scalars
        mark = getattr(e, "problem_mark", None)
        at = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        raise ConfigError(f"{where}: not valid yaml: {getattr(e, 'problem', None) or e}{at}") from None


def read_yaml(path):
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{path}: no such file") from None
    except (OSError, UnicodeError) as e:
        raise ConfigError(f"{path}: {e}") from None
    raw = _parse_yaml(text, path) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return raw


def _check_keys(raw, allowed, where):
    for key in raw:
        if key not in allowed:
            raise ConfigError(f"{where}: unknown key {key!r}")


def _check_path(path, where):
    if path in default_values():
        return
    df = dict_field(path)
    if df is not None:
        key = path[len(df) + 1 :]
        allowed = DICT_KEYS[df]
        if "." not in key and (allowed is None or key in allowed):
            return
        # engine.extra.<engine>.<flag> sets one flag in one engine's extra block
        engine, _, flag = key.partition(".")
        if df == "engine.extra" and engine and flag and "." not in flag:
            return
    raise ConfigError(f"{where}: unknown key {path!r}")


def _flatten(raw, prefix, where):
    out = {}
    for key, value in raw.items():
        path = f"{prefix}{key}"
        if dict_field(path) == path and isinstance(value, dict):
            for k, v in value.items():
                _check_path(f"{path}.{k}", where)
                out[f"{path}.{k}"] = v
        else:
            _check_path(path, where)
            out[path] = value
    return out


def _model_layer(path):
    raw = read_yaml(path)
    _check_keys(raw, MODEL_KEYS, path)
    block = raw.get("quettaserve", {})
    if not isinstance(block, dict) or not all(isinstance(value, str) for value in block.values()):
        raise ConfigError(f"{path}: quettaserve must map its fields to strings")
    _check_keys(block, QUETTASERVE_KEYS, f"{path} quettaserve")
    out = {}
    for key, value in raw.items():
        target = MODEL_KEYS[key]
        if target in DICT_KEYS:
            out.update(_flatten({target: value}, "", path))
        else:
            out[target] = value
    return out


def model_metadata(value):
    """Read model context without resolving a workload, a device or any weights."""
    path = Path(value)
    if path.suffix not in (".yaml", ".yml"):
        if path.name != value:
            raise ConfigError("provide a model key or a model YAML path")
        relative = Path("configs", "models", value + ".yaml")
        path = relative if relative.is_file() else Path(__file__).resolve().parents[2] / relative
    fields = _model_layer(path)
    values = default_values()
    _apply(values, {}, fields, str(path))
    _validate_fields(values, str(path), model_fields=fields)
    name, dtype = fields.get("engine.model_name"), fields.get("engine.dtype")
    if not name or not name.strip():
        raise ConfigError(f"{path}: expected a model name")
    return name, dtype


def _hardware_layer(configs, profile):
    path = configs / "hardware" / f"{profile}.yaml"
    raw = read_yaml(path)
    _check_keys(raw, HARDWARE_FILE_KEYS, path)
    return _flatten(raw, "hardware.", path)


def _read_grids(configs):
    path = configs / "grids.yaml"
    raw = read_yaml(path)
    _check_keys(raw, GRIDS_KEYS, path)
    step_points = raw.get("step_points") or []
    if len(set(step_points)) < 2:
        raise ConfigError(f"{path}: step_points needs at least two distinct values to fit a slope")
    return {k.lower(): v for k, v in raw.get("grids", {}).items()}, step_points


def parse_set(item):
    """c is parsed as a yaml scalar."""
    path, sep, text = item.partition("=")
    if not sep or not path:
        raise ConfigError(f"--set {item!r}: expected key=value")
    path = path.strip()
    string_entry = path.startswith(("hardware.collective.", "hardware.provision.", "provenance.", "engine.env."))
    if string_entry and not text.strip():
        return path, ""
    return path, _parse_yaml(text, f"--set {item!r}")


def arrival_kind(spec, num_requests=0):
    try:
        arrival.parse_arrival(str(spec), num_requests)
    except ValueError as e:
        raise ConfigError(
            f"arrival {spec!r}: {e}; use steady, trace, poisson:<r>, ramp:<a>:<b> or burst:<n>x<size>@<gap>, rates > 0"
        ) from None
    return str(spec).partition(":")[0]


def detect_backend(tpu_name):
    """nvidia-smi cuda, rocm-smi/amd-smi rocm, neuron-ls neuron, libtpu tpu, else cpu."""
    for tool, backend in (("nvidia-smi", "cuda"), ("rocm-smi", "rocm"), ("amd-smi", "rocm"), ("neuron-ls", "neuron")):
        if shutil.which(tool):
            return backend
    if tpu_name or Path("/lib/libtpu.so").exists():
        return "tpu"
    return "cpu"


def detect_link_profile(backend):
    """Non-cuda backends take nvlink: the profile without NCCL pins."""
    if backend != "cuda":
        return "nvlink"
    try:
        topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=False).stdout
    except OSError:
        topo = ""
    return "nvlink" if re.search(r"NV\d", topo) else "pcie"


def _apply(values, origins, layer, origin):
    for path, value in layer.items():
        df = dict_field(path)
        if df is not None and path == df:
            if not isinstance(value, dict):
                raise ConfigError(f"{origin}: {df} must be a mapping")
            for key in value:
                _check_path(f"{df}.{key}", origin)
        if df is not None and path != df:
            key, _, flag = path[len(df) + 1 :].partition(".")
            if flag:
                block = values[df].get(key) or {}
                if not isinstance(block, dict):
                    raise ConfigError(f"{origin}: {df}.{key} is not a mapping, so {path} cannot set a flag in it")
                value = {**block, flag: value}
            values[df] = {**values[df], key: value}
        else:
            values[path] = value
        origins[path] = origin


def _force(values, origins, path, value, by, where):
    """An explicit contrary setting is refused."""
    if values[path] != value and origins.get(path, "default") != "default":
        raise ConfigError(
            f"{where}: {path}={values[path]!r} contradicts mode.serve_profile={values['mode.serve_profile']}"
        )
    values[path] = value
    origins[path] = by


def _require(values, origins, path, value, what, by, where):
    """Set what the replayed workload needs of the run; a contrary value the yaml, env or --set asked for is refused."""
    if values[path] == value:
        return
    if origins.get(path, "default") not in NOT_ASKED:
        raise ConfigError(f"{where}: {path}={values[path]} contradicts {what}")
    values[path], origins[path] = value, by


def _replay_needs(values, origins, sidecar, where):
    """What the named trace or workload profile a point replays needs: prefix caching, and the exact output lengths of
    turns that carry recorded ones (a turn that stops short fails, it is not faster); a named trace also sets the
    workload kind its format replays as. The session window (SESSION_WINDOW) chooses a trajectory trace's sessions,
    and is refused on a point that replays anything else; a trace a report-only load leaves unresolved is not held to
    it."""
    source = values["workload.source"]
    defaults = default_values()
    window = {p: values.get(p, defaults[p]) for p in SESSION_WINDOW}
    asked = [p for p in SESSION_WINDOW if window[p] != defaults[p]]
    trajectory = sidecar["format"] == traces.TRAJECTORY if sidecar is not None else bool(values.get("workload.trace"))
    local_sessions = (
        source and source not in live.PROFILES and values["mode.grid"] is None and values["workload.kind"] == "sessions"
    )
    if asked and not (trajectory or local_sessions):
        raise ConfigError(
            f"{where}: {', '.join(asked)} choose the sessions of a named trajectory trace; this point replays "
            f"{values.get('workload.trace') or source or 'no trace'}"
        )
    low, high = window["workload.min_turns"], window["workload.max_turns"]
    if high is not None and high < low:
        raise ConfigError(
            f"{where}: workload.max_turns={high} is below workload.min_turns={low}, so no session would replay"
        )
    if sidecar is not None:
        label, by = f"trace {sidecar['name']}", "trace"
        caching, recorded = sidecar["prefix_caching_required"], sidecar["format"] == traces.TRAJECTORY
        kind = "sessions" if recorded else "live"
        _require(values, origins, "workload.kind", kind, f"{label}, a {sidecar['format']} trace", by, where)
    elif values["mode.grid"] is None and source in live.PROFILES:
        label, by = f"workload profile {source}", "profile"
        profile = live.get_profile(source)
        caching, recorded = profile.prefix_caching_required, profile.recorded_lengths
    elif local_sessions:
        label, by = f"trajectory file {source}", "workload"
        caching = recorded = True
    else:
        return
    if caching:
        _require(values, origins, "engine.prefix_caching", True, f"{label}, which requires prefix caching", by, where)
    if recorded:
        what = f"{label}, whose turns carry recorded output lengths"
        _require(values, origins, "mode.exact_output_length", True, what, by, where)


def catalog():
    """A named-trace resolver that reads each (trace root, spec) from the root once, so every load given one replays
    one version of each trace: a matrix's points, and xval's engines."""
    resolved: dict = {}

    def resolve(root, spec, run_name):
        if not root:
            raise ConfigError(
                f"workload.trace={spec} needs workload.trace_root (env QBENCH_TRACE_ROOT): "
                "s3://<bucket>[/<prefix>] or a local folder holding traces/"
            )
        if (root, spec) not in resolved:
            resolved[root, spec] = traces.TraceSource.from_root(root).resolve(spec)
        return resolved[root, spec]

    return resolve


def _named_trace(values, origins, resolve, where):
    """The sidecar of the trace workload.trace names, as resolve(root, spec, run_name) gives it, with the trace pinned
    to that version's full sha256; None when the point names no trace, or resolve leaves it unresolved."""
    for path in ("workload.trace", "workload.trace_root"):
        if not isinstance(values[path], str):
            raise ConfigError(f"{where}: {path} must be a string, got {values[path]!r}")
    spec = values["workload.trace"]
    if not spec:
        return None
    if values["workload.source"]:
        raise ConfigError(f"{where}: workload.trace and workload.source both name what to replay; set one")
    if values["mode.grid"] is not None:
        raise ConfigError(f"{where}: a grid takes its prompts from workload.source, not a named trace")
    try:
        sidecar = resolve(values["workload.trace_root"], spec, values["run_name"])
    except ConfigError as e:
        raise ConfigError(f"{where}: {e}") from None
    if sidecar is None:
        return None
    pin = f"{sidecar['name']}@{sidecar['sha256']}"
    if spec != pin:
        values["workload.trace"], origins["workload.trace"] = pin, "trace root"
    return sidecar


def _one_of(allowed):
    words = [str(a) for a in allowed]
    return ", ".join(words[:-1]) + " or " + words[-1]


def _validate_fields(values, where, *, model_fields=()):
    for path, allowed in CHOICES.items():
        if values[path] not in allowed:
            raise ConfigError(f"{where}: unknown {path.rsplit('.', 1)[-1]} {values[path]!r}; use {_one_of(allowed)}")
    for path, hint in ((f"{s}.{n}", t) for s, cls in SECTIONS.items() for n, t in typing.get_type_hints(cls).items()):
        value = values.get(path)
        # An optional field's annotation is `float | None`: its kind is the scalar type beside None.
        kinds = [t for t in (bool, int, float, str) if t is hint or t in typing.get_args(hint)]
        if value is None:
            if type(None) not in typing.get_args(hint):
                raise ConfigError(f"{where}: {path} cannot be null")
            continue
        if path in model_fields and (hint is str or str in typing.get_args(hint)) and not isinstance(value, str):
            raise ConfigError(f"{where}: {path} must be a string")
        # A mapping's annotation names its key type, not its kind; _apply holds it to a mapping.
        if not kinds or path in DICT_KEYS:
            continue
        kind = kinds[0]
        if (kind is float and type(value) not in (int, float)) or (kind is not float and type(value) is not kind):
            label = "true or false" if kind is bool else "a string" if kind is str else "a number"
            if kind is int and isinstance(value, float):
                label = "a positive integer" if path == "workload.num_sessions" else "an integer"
            raise ConfigError(f"{where}: {path} must be {label}, got {value!r}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError(f"{where}: {path} must be finite, got {value!r}")
    for path, (low, high, *flags) in RANGES.items():
        open_low = bool(flags and flags[0])
        value = values[path]
        if value is None and path in UNSET_OK:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: {path} must be a number, got {value!r}")
        below = low is not None and (value <= low if open_low else value < low)
        if below or (high is not None and value > high):
            raise ConfigError(
                f"{where}: {path} must be in {'(' if open_low else '['}{low}, {high or 'inf'}], got {value!r}"
            )


def _validate(values, origins, allow_unverified, sidecar, where):
    # yaml reads `visible_devices: 0` as int 0, which would read as unset.
    if values["hardware.visible_devices"] is not None:
        values["hardware.visible_devices"] = str(values["hardware.visible_devices"])
    # A collective pin is an environment value, which yaml reads as an int for `NCCL_IB_DISABLE: 1`.
    values["hardware.collective"] = {
        k: str(v) if type(v) is int else v for k, v in values["hardware.collective"].items()
    }
    for df in ("hardware.collective", "hardware.provision", "provenance"):
        for key, value in values[df].items():
            if type(value) is not str:
                raise ConfigError(f"{where}: {df}.{key} must be a string, got {value!r}")
    # A server env value is text: the adapters would pass a null on as "None".
    for key, value in values["engine.env"].items():
        if value is None:
            raise ConfigError(f"{where}: engine.env.{key} cannot be null")
    _validate_fields(values, where)
    # Schema rules raise ValueError; ConfigError makes the CLI print one line.
    try:
        parse_serving_style(values["engine.serving_style"])
        # num_experts None skips the check.
        if values["engine.ep"] and values["engine.num_experts"] is not None:
            check_ep_legal(values["engine.tp"], values["engine.num_experts"])
    except ValueError as e:
        raise ConfigError(str(e)) from None
    if not values["engine.verified"] and not allow_unverified:
        raise ConfigError(f"{where}: {values['run_name']} is not validated yet; pass --allow-unverified to bring it up")
    backend = values["hardware.backend"]
    if backend == "tpu" and values["engine.dtype"] in ("float16", "half"):
        raise ConfigError(f"{where}: TPU has no fp16; set engine.dtype=bfloat16")
    if values["engine.graph_max_batch"] is not None and not values["engine.cudagraph"]:
        raise ConfigError(f"{where}: engine.graph_max_batch sizes CUDA graphs, which engine.cudagraph=false turns off")
    if backend in OTHER_ACCELERATORS and values["engine.instrumentation"] == "nsys":
        raise ConfigError(f"{where}: nsys traces CUDA; hardware.backend={backend} has none")
    if values["hardware.launcher"] == "docker" and not values["engine.image"]:
        raise ConfigError(f"{where}: hardware.launcher=docker needs engine.image")
    if values["engine.image"] is not None and values["hardware.launcher"] != "docker":
        raise ConfigError(
            f"{where}: engine.image runs only under hardware.launcher=docker; a {values['hardware.launcher']} server "
            "would not use it"
        )
    argv_values = {p: values[p] for p in ("engine.image", "engine.model")}
    argv_values["hardware.provision.hf_id"] = values["hardware.provision"].get("hf_id")
    for path, value in argv_values.items():
        if isinstance(value, str) and value.startswith("-"):
            raise ConfigError(f"{where}: {path} {value!r} starts with '-', which a command line reads as an option")
    _nsys_window(values, where)
    if values["engine.name"] == "quettaserve" and backend in OTHER_ACCELERATORS:
        raise ConfigError(f"{where}: engine.name=quettaserve runs on CUDA only; hardware.backend={backend}")
    if values["engine.name"] == "sglang" and backend in ("tpu", "neuron"):
        raise ConfigError(f"{where}: engine.name=sglang runs on CUDA and ROCm only; hardware.backend={backend}")
    if values["mode.mode"] == "probe" and not values["mode.probe"]:
        raise ConfigError(f"{where}: mode=probe needs mode.probe, a quettabench.probes module")
    if values["engine.attention"] in ("mla", "hybrid") and values["engine.kv_bytes_per_token"] is None:
        raise ConfigError(
            f"{where}: attention={values['engine.attention']} needs kv_bytes_per_token; "
            "the dense per-head formula overestimates its KV"
        )
    profile = values["mode.serve_profile"]
    by = origins.get("mode.serve_profile", "default")
    if profile == "stress-test":
        _force(values, origins, "mode.ignore_eos", True, by, where)
        _force(values, origins, "engine.prefix_caching", False, by, where)
    elif profile in ("single-turn", "multi-turn"):
        _force(values, origins, "engine.prefix_caching", True, by, where)
    _replay_needs(values, origins, sidecar, where)
    if values["mode.grid"] is not None:
        for path, value in GRID_ENGINE.items():
            if values[path] is None and origins.get(path, "default") != "default":
                raise ConfigError(f"{where}: a grid run measures at a set {path}; {origins[path]} set it to null")
            if values[path] is None:
                values[path], origins[path] = value, "grid"
    _matched(values, where)
    # A single-turn profile draws num_requests; other sources set their own.
    source = values["workload.source"]
    if (
        source.split("-")[0] in ("random", "synthetic")
        and "/" not in source
        and not source.endswith((".jsonl", ".json"))
    ):
        raise ConfigError(
            f"{where}: workload.source={source!r} names a synthetic workload; qbench replays real traces only, "
            "so use a profile from configs/workloads.yaml or a JSONL path"
        )
    drawn = values["mode.grid"] is None and values["workload.kind"] == "live" and source in live.PROFILES
    if not drawn and origins.get("workload.num_requests", "default") != "default":
        use = (
            "workload.num_sessions"
            if values["workload.kind"] == "sessions"
            else "a shorter source file"
            if values["mode.grid"] is None
            else "the grid's cells"
        )
        raise ConfigError(
            f"{where}: workload.num_requests only sizes a single-turn profile; {values['workload.trace'] or source!r} "
            f"sets its own count, so use {use}"
        )
    arrival = arrival_kind(values["workload.arrival"], values["workload.num_requests"] if drawn else 0)
    if values["mode.load"] == "open" and arrival not in RATE_ARRIVALS + ("trace",):
        raise ConfigError(
            f"{where}: open load needs a rate-bearing arrival "
            f"(poisson, ramp, burst) or trace, got {values['workload.arrival']!r}"
        )
    sessions = values["workload.num_sessions"]
    if sessions is not None and (isinstance(sessions, bool) or not isinstance(sessions, int) or sessions < 1):
        raise ConfigError(f"{where}: workload.num_sessions must be a positive integer, got {sessions!r}")
    if (
        values["mode.load"] == "open"
        and arrival == "trace"
        and values["workload.kind"] == "sessions"
        and not values["workload.use_recorded_arrivals"]
    ):
        raise ConfigError(
            f"{where}: open-loop sessions with arrival=trace replay the recorded session starts; "
            "set workload.use_recorded_arrivals=true or a rate arrival (poisson, ramp, burst)"
        )
    if values["mode.load"] == "closed" and arrival in RATE_ARRIVALS:
        raise ConfigError(
            f"{where}: arrival {values['workload.arrival']!r} is open-loop "
            "offered load; set mode.load=open or arrival=steady"
        )
    running = values["engine.max_running"]
    if (
        running is not None
        and values["mode.grid"] is None
        and values["mode.load"] == "closed"
        and values["engine.serving_style"] == "aggregated"
        and running < values["mode.concurrency"]
    ):
        raise ConfigError(
            f"{where}: engine.max_running={running} is below mode.concurrency={values['mode.concurrency']}: the "
            "server would queue the rest and the run would time the queue; raise max_running or lower concurrency"
        )
    if values["mode.duration_s"] and values["mode.grid"] is None:
        if values["workload.kind"] != "sessions":
            raise ConfigError(f"{where}: mode.duration_s replays sessions until a deadline; this source has none")
        if values["mode.load"] != "closed" or values["workload.pacing"] != "per-session":
            raise ConfigError(
                f"{where}: mode.duration_s gives each agent plays until a deadline, which needs mode.load=closed and "
                "workload.pacing=per-session"
            )
    if values["mode.goodput_sweep"] and (
        values["mode.load"] != "open" or not (values["mode.sla_ttft_ms"] or values["mode.sla_tpot_ms"])
    ):
        raise ConfigError(f"{where}: goodput sweep needs open load and mode.sla_ttft_ms and/or sla_tpot_ms")
    if values["mode.chunk_usage"] and values["engine.name"] not in REQUEST_FIELD_ENGINES:
        raise ConfigError(
            f"{where}: mode.chunk_usage asks the server for continuous_usage_stats; "
            f"engine.name={values['engine.name']} does not take it"
        )
    if values["mode.pin_sampling"] and values["engine.name"] not in REQUEST_FIELD_ENGINES:
        raise ConfigError(
            f"{where}: mode.pin_sampling sets sampling fields in the request; "
            f"engine.name={values['engine.name']} does not take it"
        )
    if values["workload.salt_run"] is not None and not values["mode.reset_prefix_cache"]:
        raise ConfigError(
            f"{where}: workload.salt_run salts every run's plays alike, so an earlier run's cache would hit; "
            "set mode.reset_prefix_cache=true"
        )
    if values["workload.salt"] == "cache_salt" and values["engine.name"] not in REQUEST_FIELD_ENGINES:
        raise ConfigError(
            f"{where}: workload.salt=cache_salt sends the cache_salt request field; "
            f"engine.name={values['engine.name']} does not take it, so use workload.salt=text"
        )
    if values["mode.grid"] and values["workload.prompt_mode"] == "corpus" and values["mode.return_outputs"] == "none":
        raise ConfigError(
            f"{where}: prompt_mode=corpus tokenizes in-process, which only a "
            "mode.return_outputs run builds; a timing grid runs over HTTP with no tokenizer"
        )
    if values["mode.grid"] and values["mode.return_outputs"] != "none" and backend in OTHER_ACCELERATORS:
        raise ConfigError(
            f"{where}: mode.return_outputs={values['mode.return_outputs']} builds vLLM in-process, "
            f"which reads the device through torch.cuda; hardware.backend={backend} "
            "has no CUDA"
        )


def _grid(values, grids, step_points, where):
    name = values["mode.grid"]
    if name is None:
        return None
    if name.lower() not in grids:
        raise ConfigError(f"{where}: unknown grid {name!r}; grids: {', '.join(grids)}")
    if values["engine.weights_gib"] is None:
        raise ConfigError(
            f"{where}: a grid run needs engine.weights_gib (the model yaml sets it) for the KV share of each step"
        )
    cells = tuple(tuple(c) for c in grids[name.lower()])
    maxlen = values["engine.max_model_len"]
    over = tuple(c for c in cells if maxlen is not None and c[0] + max(step_points) + 2 > maxlen)
    return GridCfg(cells=cells, step_points=tuple(step_points), cells_over_maxlen=over)


def _build(values, origins, grid, sidecar):
    parts: dict[str, dict] = {s: {} for s in SECTIONS}
    for path, value in values.items():
        section, _, name = path.partition(".")
        if section in SECTIONS:
            parts[section][name] = value
    for path, value in values.items():
        if not (isinstance(value, dict) and value):
            origins.setdefault(path, "default")
    return Config(
        **{s: cls(**parts[s]) for s, cls in SECTIONS.items()},
        grid=grid,
        trace=sidecar,
        run_name=values["run_name"],
        provenance=values["provenance"],
        compare=values["compare"],
        origins=dict(sorted(origins.items())),
    )


def _resolve(upper, configs, grids, step_points, detect, allow_unverified, resolve, where, report_missing):
    values = default_values()
    origins: dict[str, str] = {}

    def pick(path):
        found = [layer[path] for _, layer in upper if path in layer]
        return found[-1] if found else values[path]

    backend = pick("hardware.backend")
    if backend == "auto":
        backend = detect_backend(detect.get("detect.tpu_name"))
    profile = pick("hardware.link_profile")
    if profile == "auto":
        profile = detect_link_profile(backend)
    if profile not in ("pcie", "nvlink"):
        raise ConfigError(f"{where}: unknown link profile {profile!r}; use pcie or nvlink")
    for origin, layer in [("hardware", _hardware_layer(configs, profile))] + upper:
        _apply(values, origins, layer, origin)
    values["hardware.backend"], values["hardware.link_profile"] = backend, profile
    sidecar = _named_trace(values, origins, resolve, where)
    if values["workload.trace"] and sidecar is None:
        if report_missing:
            # There is no run.json to compare. Its name and engine are all Point.report needs.
            return _build(values, origins, None, None)
        raise ConfigError(f"{where}: named trace has no sidecar")
    _validate(values, origins, allow_unverified, sidecar, where)
    cfg = _build(values, origins, _grid(values, grids, step_points, where), sidecar)
    pinned, need = cfg.hardware.visible_devices, device_count(cfg.engine)
    # An attached server holds its own devices. A managed CPU server uses no GPU pins.
    if (
        pinned
        and (cfg.mode.mode == "probe" or cfg.hardware.launcher != "attach")
        and len(pinned.split(",")) < need
        and not managed_cpu_server(cfg)
    ):
        raise ConfigError(
            f"{where}: hardware.visible_devices={pinned} names {len(pinned.split(','))} GPUs; the engine runs on {need}"
        )
    return cfg


def check_run_name(name, where):
    if not RUN_NAME.fullmatch(name):
        raise ConfigError(
            f"{where}: run_name {name!r} must match {RUN_NAME.pattern}; it names the dir results/<run_name>/"
        )
    if name.lower() in RESERVED_RUN_NAMES:
        raise ConfigError(f"{where}: run_name {name!r} is reserved; results/{name}/ belongs to another writer")


def load(run_yaml, overrides=(), env=None, resolve=None, *, report_missing=False):
    """env=None reads os.environ; the configs/ root is the run yaml's grandparent. resolve finds each named trace's
    sidecar: a catalog() of this load's own unless the caller shares one."""
    run_path = Path(run_yaml)
    configs = run_path.resolve().parents[1]
    raw = read_yaml(run_path)
    _check_keys(raw, RUN_KEYS, run_path)
    for key in (*SECTIONS, "matrix"):
        if not isinstance(raw.get(key) or {}, dict):
            raise ConfigError(f"{run_path}: {key} must be a mapping, got {raw[key]!r}")
    model = _model_layer(configs / "models" / f"{raw['model']}.yaml") if raw.get("model") else {}
    run = {}
    for section in SECTIONS:
        run.update(_flatten(raw.get(section) or {}, f"{section}.", run_path))
    matrix = dict(raw.get("matrix") or {})
    cli = dict(parse_set(item) for item in overrides)
    set_axes = [k for k in cli if k in matrix]
    for key in set_axes:
        choice = cli.pop(key)
        matrix[key] = choice if isinstance(choice, list) else [choice]
    set_paths = {p.strip() for key in set_axes for p in key.split("+")}
    # An axis is one path, or several joined by "+" that move together: each choice lists one value per path.
    axes = []
    for key, choices in matrix.items():
        paths = [p.strip() for p in key.split("+")]
        for path in paths:
            _check_path(path, f"{run_path} matrix")
        if not isinstance(choices, list) or not choices:
            raise ConfigError(f"{run_path} matrix: {key!r} needs a non-empty list")
        if len(paths) > 1 and any(not isinstance(c, list) or len(c) != len(paths) for c in choices):
            raise ConfigError(f"{run_path} matrix: each choice of {key!r} lists {len(paths)} values, one per path")
        axes.append([dict(zip(paths, c)) if len(paths) > 1 else {key: c} for c in choices])

    from_env = env_map.read_env(env)
    detect = {k: from_env.pop(k) for k in list(from_env) if k.startswith("detect.")}
    allow_unverified = bool(cli.pop("allow_unverified", False))
    for path in cli:
        _check_path(path, "--set")
    axis_paths = [p.strip() for key in matrix for p in key.split("+")]
    for path in cli:
        for axis in axis_paths:
            if axis.startswith(f"{path}.") or (path.startswith(f"{axis}.") and path.rpartition(".")[0] != axis):
                raise ConfigError(f"--set {path} overlaps matrix axis {axis!r}; set the axis or its paths instead")
    grids, step_points = _read_grids(configs)
    # Each named trace resolves once for the whole matrix, so its points replay one version even if the root changes.
    resolve = resolve or catalog()
    out = []
    for combo in itertools.product(*axes):
        point = {p: v for part in combo for p, v in part.items()}
        run_layer, matrix_layer = dict(run), {p: v for p, v in point.items() if p not in set_paths}
        cli_layer = {**{p: v for p, v in point.items() if p in set_paths}, **cli}
        named_point = {p: cli.get(p, v) for p, v in point.items()}
        for path, value in cli.items():
            parent, _, key = path.rpartition(".")
            if parent in named_point and isinstance(named_point[parent], dict):
                named_point[parent] = {**named_point[parent], key: value}
        named_by = cli_layer if "run_name" in cli else run_layer
        base = cli.get("run_name", run_path.stem)
        named_by["run_name"] = "-".join(
            ["" if base is None else str(base)]
            + [re.sub(r"[^A-Za-z0-9._-]", "_", f"{p.rsplit('.', 1)[-1]}{v}") for p, v in named_point.items()]
        )
        name = named_by["run_name"]
        check_run_name(name, f"{run_path} [{name}]")
        upper = [("model", model), ("run", run_layer), ("env", from_env), ("run", matrix_layer), ("cli", cli_layer)]
        where = f"{run_path} [{name}]"
        out.append(
            _resolve(upper, configs, grids, step_points, detect, allow_unverified, resolve, where, report_missing)
        )
    names = [cfg.run_name for cfg in out]
    shared = sorted({n for n in names if names.count(n) > 1})
    if shared:
        raise ConfigError(f"{run_path} matrix: points share run_name {shared}; each point needs its own results/<run>/")
    return out
