"""The boundary: an adapter turns one Config into one LaunchSpec."""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from quettabench.config import env_map
from quettabench.config.schema import GRID_ENGINE, NOT_ASKED, EngineCfg
from quettabench.metrics.results import SECRET_FLAGS

# {out} is the report path without extension. nsys traces a CUDA graph as one unit by default, which hides every kernel
# a vLLM or SGLang decode step runs. Node tracing lists each kernel, at a launch overhead the profiled run pays alone.
NSYS = ("nsys", "profile", "-t", "cuda,nvtx", "--cuda-graph-trace=node", "-o", "{out}", "--force-overwrite=true")
# With engine.nsys_start_s the server runs under `nsys launch`, which records nothing until qbench sends `nsys start`
# to the session (launcher.NsysWindow).
NSYS_LAUNCH = ("nsys", "launch", "-t", "cuda,nvtx", "--cuda-graph-trace=node", "--session-new={session}")


def nsys_report(cfg, run_dir, name="nsys"):
    return Path(run_dir if run_dir is not None else Path("results", cfg.run_name)).resolve() / name


def nsys_session(report):
    """One session per report path, so two servers on one host never share one."""
    return "qbench-" + hashlib.sha256(str(report).encode()).hexdigest()[:12]


def nsys_argv(cfg, run_dir, name="nsys"):
    out = nsys_report(cfg, run_dir, name)
    if cfg.engine.nsys_start_s is not None:
        return [a.format(session=nsys_session(out)) for a in NSYS_LAUNCH]
    return [a.format(out=out) for a in NSYS]


class UnsupportedField(ValueError):
    """A Config value the engine has no flag for."""

    def __init__(self, engine, field_name, why=""):
        self.engine, self.field = engine, field_name
        if why and field_name.startswith("extra."):
            super().__init__(f"{engine}: {field_name}: {why}")
        else:
            super().__init__(f"{engine}: {field_name} has no launch flag in use today" + (f" ({why})" if why else ""))


@dataclass(frozen=True)
class LaunchSpec:
    adapter: str
    server_argv: tuple = ()
    engine_kwargs: Mapping = field(default_factory=dict)
    bench_argv: tuple = ()
    env: Mapping = field(default_factory=dict)
    env_drop: tuple = ()
    cwd: str | None = None
    health_path: str = "/health"
    served_name: str = ""  # the model name requests send; set when the server can also answer to a launch token
    # True: the server takes one served name, so the launch token replaces it; it does not check a request's model.
    single_served_name: bool = False
    api_key_env: str = ""  # the env entry holding the server's bearer key, sent on discovery when attaching
    port: int = 8000
    instrumentation: str = "none"
    image: str | None = None
    ok_pattern: str | None = None  # bench stdout line that marks a finished cell
    log_header: str = ""  # the bench log's `>>> ctx= bs= ...` line for this cell
    cells: tuple = ()  # ((ctx, bs, per-cell spec), ...): one bench run each.
    timeout_s: int = 120  # client timeout per request, from mode.timeout
    # hardware.ready_timeout_s: how long a bench child may print nothing while it loads; None waits for it.
    ready_timeout_s: float | None = None
    # True: the child starts from an empty environment (env -i), so env is everything it gets.
    env_clear: bool = False

    def child_argv(self, argv):
        """The launch as an `env` command line, as --dry-run prints it; a launch passes child_env() instead."""
        unset = ["-i"] if self.env_clear else [a for name in self.env_drop for a in ("-u", name)]
        return ["env", *unset, *(f"{k}={v}" for k, v in self.env.items()), *argv]

    def child_env(self):
        """The environment a launched child gets through Popen(env=), which keeps env's secrets off its argv: the
        shell's without env_drop and with env on top, or env alone under env_clear."""
        if self.env_clear:
            return dict(self.env)
        return {k: v for k, v in env_map.with_env(self.env).items() if k in self.env or k not in self.env_drop}


# EngineCfg fields that describe the model or pick the adapter.
FACTS = frozenset({"name", "model_name", "kv_bytes_per_token", "weights_gib", "attention", "num_experts", "verified"})


def flag(name):
    return lambda v: [name, str(v)]


def switch(name):
    return lambda v: [name] if v else []


def switch_off(name):
    return lambda v: [] if v else [name]


def unless(default, name):
    """A flag only when the value differs from the engine's own default."""
    return lambda v: [] if v == default else [name, str(v)]


def kw(key):
    return lambda v: {key: v}


def kw_when(key, keep):
    return lambda v: {key: v} if keep(v) else {}


def nothing(v):
    return {}


SCALARS = (str, int, float, bool)


def normalized_extra(engine, extra):
    """Both CLI spellings refer to the same option, including the API key kept off argv."""
    if not isinstance(extra, dict):
        raise UnsupportedField(engine, f"extra.{engine}", "expected a mapping of flag: value")
    normalized = {}
    for key, value in extra.items():
        if not isinstance(key, str) or not key or key.startswith("-") or "=" in key:
            raise UnsupportedField(
                engine,
                f"extra.{engine}.{key}",
                "expected a flag name without a value; table fields may not be overridden",
            )
        name = key.replace("-", "_")
        if name in normalized:
            raise UnsupportedField(engine, f"extra.{engine}.{key}", "duplicate flag")
        normalized[name] = value
    return normalized


def matching_flag(key, flags):
    """Match a normalized extra against the long options its first component can select."""
    option = key.partition(".")[0]
    if option in flags:
        return option
    return next((flag for flag in flags if flag.startswith(option)), None)


def read_by_name(engine, extra, name):
    """The value of an extra qbench reads itself, None when unset; anything but a non-empty string is refused.
    argparse would take an abbreviated or dotted key as the same flag, unseen by qbench, so one is refused too."""
    for key in extra:
        if key != name and matching_flag(key, (name,)):
            raise UnsupportedField(engine, f"extra.{engine}.{key}", f"argparse reads it as {name}; write {name}")
    value = extra.get(name)
    if name in extra and not (isinstance(value, str) and value.strip()):
        raise UnsupportedField(engine, f"extra.{engine}.{name}", "expected a non-empty string")
    return value


def extra_fragments(engine, extra, taken, bool_flag, matched_prefill=()):
    """Render scalar extras without letting argparse reinterpret a key or value as a table-owned option."""
    argv: list[str] = []
    kwargs = {}
    for key, value in extra.items():
        if matching_flag(key, SECRET_FLAGS):
            raise UnsupportedField(engine, f"extra.{engine}.{key}", "argv is not secret")
        if matching_flag(key, matched_prefill):
            raise UnsupportedField(engine, f"extra.{engine}.{key}", "changes the matched prefill budget")
        owned = matching_flag(key, taken)
        if not isinstance(value, SCALARS) or owned:
            raise UnsupportedField(
                engine, f"extra.{engine}.{key}", "a table field" if owned else "value must be a scalar"
            )
        if isinstance(value, str) and value.startswith("-") and not value[1:].replace(".", "", 1).isdigit():
            raise UnsupportedField(engine, f"extra.{engine}.{key}", "an option cannot be passed as a flag value")
        option, dot, field = key.partition(".")
        name = "--" + option.replace("_", "-") + dot + field
        argv += bool_flag(name, value) if isinstance(value, bool) else [name, str(value)]
        kwargs[key] = value
    return argv, kwargs


class EngineAdapter(ABC):
    name = ""
    supports: frozenset = frozenset()
    benchmarked = True  # False: a scoring side only (reference), not an engine.

    def check_scoring_loader(self, spec) -> None:
        """Raise when the adapter cannot identify the weights selected by this launch."""
        raise ValueError(f"{self.name} has no verified scoring loader")

    def refuse_unsupported(self, cfg):
        defaults = EngineCfg()
        for f in fields(EngineCfg):
            value = getattr(cfg.engine, f.name)
            # A grid runs at GRID_ENGINE's values whether or not the yaml spells them out.
            path = f"engine.{f.name}"
            grid_fill = cfg.mode.grid is not None and path in GRID_ENGINE and value == GRID_ENGINE[path]
            if f.name in FACTS or f.name in self.supports or value == getattr(defaults, f.name) or grid_fill:
                continue
            asked = [
                o for p, o in cfg.origins.items() if (p == path or p.startswith(path + ".")) and o not in NOT_ASKED
            ]
            if asked:
                raise UnsupportedField(
                    self.name, f"{f.name}={value}", f"set by {asked[0]}; this engine has no way to carry it"
                )

    @abstractmethod
    def translate(self, cfg, run_dir=None) -> LaunchSpec:
        """run_dir is where the run writes (instrumentation lands there)."""

    @abstractmethod
    def driver(self, spec, handle, trace=None):
        """trace is the run's, for adapters whose endpoint depends on it."""

    def needs_server(self, cfg):
        """By default only a serve run."""
        return cfg.mode.grid is None

    def logged_pool(self, engine, log) -> int | None:
        """What the startup log (observe.log_settings' record of it) reports for the KV pool engine.kv_cache_tokens
        sets: the tokens as asked, unless the engine states its pool otherwise."""
        return engine.kv_cache_tokens


_ADAPTERS: dict[str, Any] = {}


def register(adapter):
    _ADAPTERS[adapter.name] = adapter
    return adapter


def get(name):
    if name not in _ADAPTERS:
        known = sorted(n for n, a in _ADAPTERS.items() if a.benchmarked)
        raise ValueError(f"unknown engine {name!r}; known: {', '.join(known)}")
    return _ADAPTERS[name]


def managed_cpu_server(cfg):
    """Only HTTP servers qbench starts, including grids served over HTTP."""
    return (
        cfg.hardware.backend == "cpu"
        and cfg.mode.mode != "probe"
        and cfg.hardware.launcher != "attach"
        and get(cfg.engine.name).needs_server(cfg)
    )
