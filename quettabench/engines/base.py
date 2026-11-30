"""The boundary: an adapter turns one Config into one LaunchSpec."""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from quettabench.config.schema import GRID_ENGINE, NOT_ASKED, EngineCfg

# {out} is the report path without extension. nsys traces a CUDA graph as one unit by default, which hides every kernel
# a vLLM or SGLang decode step runs: on the H200 capture, graph launches held 930 ms of a 1 s window and the kernels
# outside them 54 ms. Node tracing lists each kernel, at a launch overhead the profiled run pays alone.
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
        """Runs under `env` so env and env_drop apply without reading os.environ here."""
        unset = ["-i"] if self.env_clear else [a for name in self.env_drop for a in ("-u", name)]
        return ["env", *unset, *(f"{k}={v}" for k, v in self.env.items()), *argv]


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


def extra_fragments(engine, extra, taken, protected=()):
    """Extra scalars as flags after the table's; api_key never goes on argv, the adapter puts it in the env or refuses
    it. A key that reaches a flag the table sets is refused: the flag, a field inside it (vLLM's dotted
    --compilation-config.cudagraph_mode) or a prefix of it, which both engines' argparse expands to the flag (neither
    vLLM 0.34.0's parser, utils/argparse_utils.py:170-178, nor SGLang 0.5.23's, srt/server_args.py:679, turns
    allow_abbrev off)."""
    if not isinstance(extra, dict):
        raise UnsupportedField(engine, f"extra.{engine}", "expected a mapping of flag: value")
    argv, kwargs = [], {}
    for key, value in extra.items():
        # The engines read --max-num-seqs and --max_num_seqs alike, so the table's flags are refused in either spelling.
        key = key.replace("-", "_")
        if key == "api_key":
            continue
        owned = any(flag.startswith(key.split(".")[0]) for flag in taken)
        # argparse accepts --option=value and an option-shaped scalar as a separate token.
        if protected:
            candidates = [key]
            if isinstance(value, str) and value.startswith("--"):
                candidates.append(value[2:].replace("-", "_"))
            owned |= any(flag.startswith(token.partition("=")[0]) for token in candidates for flag in protected)
        if not isinstance(value, SCALARS) or owned:
            raise UnsupportedField(
                engine, f"extra.{engine}.{key}", "a table field" if owned else "value must be a scalar"
            )
        name = "--" + key.replace("_", "-")
        argv += [name] if value is True else [] if value is False else [name, str(value)]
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
