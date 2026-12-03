"""qbench run: a run yaml to results/<run>/, one Config per matrix point."""

import ast
import dataclasses
import importlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import traceback
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

from quettabench.config import env_map, loader
from quettabench.config.schema import OTHER_ACCELERATORS, ConfigError, config_diff, device_count
from quettabench.engines import base, launcher, observe
from quettabench.engines.checkpoint import (
    CHECKPOINT_RULE,
    hub_cache_dir,
    read_lineage,
    scored_checkpoint,
    snapshot_path,
)
from quettabench.metrics.results import (
    RUN_MARKERS,
    RunStopped,
    RunWriter,
    code_version,
    config_record,
    exit_status,
    finalize_run,
    redact,
    redact_argv,
    stamp_provenance,
)
from quettabench.metrics.step_fit import GIB
from quettabench.modes import serve
from quettabench.probes import base as probes_base
from quettabench.workloads import traces
from quettabench.workloads.base import sha256_file
from quettabench.workloads.grid import GridTrace
from quettabench.workloads.live import (
    PROFILES,
    TRAJECTORY_DATASETS,
    MooncakeTrace,
    PromptJsonlTrace,
    RealTrace,
    ShareGPTTrace,
    SmokeTrace,
    WorkloadProfile,
    get_profile,
)
from quettabench.workloads.sessions import (
    ShareGPTSessionTrace,
    TrajectorySessionTrace,
    TurnPacing,
    resolve_multi_turn_num_sessions,
)

# Refuse probes that need torchrun or whose output flag names a file.
TORCHRUN_PROBES = ("collective", "reparallel", "vllm_allreduce")
FILE_OUT_PROBES = ("serving_decode_grid", "serving_stage_split")

# Room left in the profile's isl_tokens window after a turn's prompt and output.
CONTEXT_SAFETY_MARGIN = 256
# A session's timeout must cover its longest turn at this pace, the floor; a server decoding slower than 5 tokens/s
# needs mode.timeout raised above it.
SLOWEST_TOKEN_S = 0.2
# A point whose last run ended with one of these runs again without --overwrite.
RERUN_STATUSES = ("aborted", "failed")
# The host GPU indices refuse_held_pins resolved each pinned cuda device list to, stripped as busy_gpus reads them.
ADMITTED_INDEX: dict[str, tuple] = {}
# What run.json's matched_kv numbers are: refuse_unfit_pool's arithmetic on the config, before the server allocates.
KV_LABELS = {"basis": "configured", "room_bound": "zero-reserve upper bound", "runtime": "unverified"}


class Signalled(SystemExit):
    """SIGTERM or SIGHUP, which cli.unwind_on_signals raises: it stops the whole matrix, as Ctrl-C does, where a
    probe's own SystemExit fails only its point."""


class Failed(NamedTuple):
    """A point that stopped: its run_name, its run.json's status and reason, and the exit code it gives qbench."""

    run: str
    status: str
    reason: str
    code: int


def single_turn_trace(profile, seed):
    d = profile.dataset
    if d == "test":
        return SmokeTrace()
    if d == "mooncake-trace":
        return MooncakeTrace(profile.file_path, seed=seed)
    if d == "jsonl":
        return PromptJsonlTrace(profile.file_path, seed=seed)
    if d == "sharegpt":
        return ShareGPTTrace(
            num_prompts=1000,
            seed=seed,
            system_prompt=profile.system_prompt,
            max_isl_tokens=profile.isl_tokens,
            max_osl_tokens=profile.osl_tokens,
            context_safety_margin_tokens=CONTEXT_SAFETY_MARGIN,
        )
    if d == "sharegpt-multi-turn" or d in TRAJECTORY_DATASETS:
        raise ValueError(f"Profile '{profile.name}' is multi-turn; run it with workload.kind=sessions")
    raise ValueError(f"Unknown dataset type: {d}")


def session_trace(profile, num_sessions, seed, **trace_kw):
    if profile.dataset == "sharegpt-multi-turn":
        return ShareGPTSessionTrace(
            min_turns=profile.min_turns,
            max_turns=profile.max_turns,
            num_sessions=num_sessions,
            seed=seed,
            system_prompt=profile.system_prompt,
            max_isl_tokens=profile.isl_tokens,
            max_osl_tokens=profile.osl_tokens,
            profile=profile,
            **trace_kw,
        )
    if profile.dataset in TRAJECTORY_DATASETS:
        return TrajectorySessionTrace(
            profile.file_path,
            min_turns=profile.min_turns,
            max_turns=profile.max_turns,
            num_sessions=num_sessions,
            seed=seed,
            max_isl_tokens=profile.isl_tokens,
            max_osl_tokens=profile.osl_tokens,
            context_safety_margin_tokens=CONTEXT_SAFETY_MARGIN,
            profile=profile,
            **trace_kw,
        )
    raise ValueError(f"Profile '{profile.name}' does not use a multi-turn dataset")


def trace_file(cfg) -> str | None:
    """The file a Config's requests come from; None when there is none (a grid of synthetic prompts, a profile
    without a file)."""
    w = cfg.workload
    if cfg.mode.grid is not None:
        return w.source if w.prompt_mode in ("trace", "corpus") else None
    return get_profile(w.source).file_path if w.source in PROFILES else w.source


def build_trace(cfg, tokenizer=None):
    """A named trace (cfg.trace, the sidecar the loader resolved) is read from its copy in the trace cache and must
    hash to the sha256 its sidecar pins; a file or profile given as workload.source has no sidecar, so a run on it is
    not comparable."""
    w = cfg.workload
    if cfg.mode.grid is not None:
        grid = GridTrace.from_config(cfg, tokenizer=tokenizer)
        # The file trace_file names, as keep_point hashes it.
        path = trace_file(cfg)
        grid.file_sha256 = sha256_file(path) if path and os.path.isfile(path) else None
        return grid
    if cfg.trace is not None:
        sidecar = cfg.trace
        path = str(traces.TraceSource.from_root(w.trace_root).fetch(sidecar))
        if sidecar["format"] == traces.TRAJECTORY:
            trace = trajectory_file(cfg, path, sidecar["name"])
        else:
            trace = RealTrace.from_jsonl(path, seed=w.seed)
        if trace.file_sha256 != sidecar["sha256"]:
            raise ConfigError(
                f"{path}: sha256 {trace.file_sha256} is not {sidecar['sha256']}, the trace {sidecar['name']} pins; "
                "remove it so the next run fetches it again"
            )
        trace.named, trace.not_comparable = sidecar["name"], traces.not_comparable(sidecar)
    elif w.source in PROFILES:
        profile = get_profile(w.source)
        if profile.refused:
            raise ConfigError(f"workload profile {w.source} cannot run: {profile.refused}")
        trace = profile_trace(cfg, profile)
    else:
        trace = (
            trajectory_file(cfg, w.source, w.source)
            if w.kind == "sessions"
            else RealTrace.from_jsonl(w.source, seed=w.seed)
        )
    if cfg.trace is None:
        path = trace_file(cfg)
        trace.not_comparable = (
            f"{path} is a file, not a named trace, so no sidecar pins what it held"
            if path
            else f"workload profile {w.source} is not a named trace, so no sidecar pins what it replays"
        )
    check_requests(cfg, trace)
    return trace


def trajectory_file(cfg, path, name):
    """Apply the run's session window and sampling to a local or cached trajectory."""
    w = cfg.workload
    profile = WorkloadProfile(
        name=name,
        isl_tokens=w.isl_tokens,
        osl_tokens=w.osl_tokens,
        dataset=TRAJECTORY_DATASETS[0],
        file_path=path,
        system_prompt="",
        mode="multi-turn",
        prefix_caching_required=True,
        min_turns=w.min_turns,
        max_turns=w.max_turns,
    )
    return profile_trace(cfg, profile)


def check_requests(cfg, trace):
    """Refuse before launch a request that would only fail once the model is loaded: one with no output length sent
    with ignore_eos, a known ID prompt and requested output exceeding the context, or an impossible session timeout."""
    requests = [*trace.requests(), *trace.warmup_requests(cfg.mode.warmup)]
    turn = max((r.max_tokens or 0 for r in requests), default=0)
    if cfg.workload.kind == "sessions" and cfg.mode.timeout < turn * SLOWEST_TOKEN_S:
        raise ConfigError(
            f"{cfg.run_name}: mode.timeout={cfg.mode.timeout} s cannot cover the trace's longest turn, {turn} output "
            f"tokens at {SLOWEST_TOKEN_S * 1000:g} ms a token ({turn * SLOWEST_TOKEN_S:.0f} s); a cut turn ends its "
            "session"
        )
    unbounded = next((r for r in requests if r.max_tokens is None and serve.sampling(cfg.mode, r)["ignore_eos"]), None)
    if unbounded is not None:
        raise ConfigError(
            f"{cfg.run_name}: request {unbounded.order} of the trace has no output length; under mode.ignore_eos or "
            "mode.exact_output_length it would decode to the context limit"
        )
    limit = cfg.engine.max_model_len
    if limit is not None and any(
        not r.prompt_token_ids and r.recorded_prompt_tokens + (r.max_tokens or 0) > limit for r in requests
    ):
        print(f"WARNING: recorded token counts exceed {limit}; the serving tokenizer can differ")
    longest = max(requests, key=lambda r: len(r.prompt_token_ids) + (r.max_tokens or 0), default=None)
    if limit is not None and longest is not None:
        prompt, output = len(longest.prompt_token_ids), longest.max_tokens or 0
        if prompt + output > limit:
            detail = f"{output} requested output tokens"
            if prompt:
                detail = f"the trace's longest request, {prompt} prompt tokens as recorded and {output} output tokens"
            raise ConfigError(
                f"{cfg.run_name}: engine.max_model_len={limit} cannot hold {detail}; raise it or replay shorter requests"
            )


def refuse_unfit_pool(cfg, kv=None):
    """Refuse before launch a matched KV pool its GPUs cannot hold beside the weights within engine.gpu_util of their
    memory (all of it when unset): a lower bound, with nothing set aside for activations or CUDA graphs. A pool this
    cannot size is left to the server's startup log, which observe.unmatched holds to what the server measured. kv
    gets what it read and worked out, or why it stopped."""
    kv = {} if kv is None else kv
    engine = cfg.engine
    if engine.settings != "matched" or engine.weights_gib is None:
        kv["reason"] = f"skipped: engine.settings={engine.settings}, engine.weights_gib={engine.weights_gib}"
        return
    if not engine.kv_bytes_per_token and engine.kv_cache_dtype not in serve.KV_ELEMENT_BYTES:
        kv["reason"] = f"skipped: the dense formula has no width for KV dtype {engine.kv_cache_dtype}"
        return  # the dense formula would size it as 16-bit, over what it holds
    gpu_bytes = kv["gpu0_bytes"] = launcher.accelerator(cfg.hardware.backend)[1]
    if not gpu_bytes:
        kv["reason"] = f"skipped: no GPU memory reading on hardware.backend={cfg.hardware.backend}"
        return
    hf_home = cfg.hardware.hf_home
    try:
        if (
            not engine.kv_bytes_per_token
            and engine.kv_cache_dtype == "auto"
            and serve.allocated_kv_dtype(engine, hf_home) != engine.dtype
        ):
            kv["reason"] = "skipped: vLLM's auto takes a modelopt checkpoint's KV dtype"
            return  # vLLM's auto takes a modelopt checkpoint's KV dtype, which the startup log's check then holds
        per_token = serve.resolve_kv_bytes_per_token(engine, hf_home)
    except (ValueError, OSError, KeyError) as exc:
        kv["reason"] = f"skipped: {type(exc).__name__}: {exc}"
        return
    need_gib = kv["need_gib"] = engine.kv_cache_tokens * per_token / GIB
    room_gib = kv["room_gib"] = serve.kv_room_gib(engine, gpu_bytes, device_count(engine), reserve_gib=0)
    if need_gib > room_gib:
        raise ConfigError(
            f"{cfg.run_name}: engine.kv_cache_tokens={engine.kv_cache_tokens} needs {need_gib:.1f} GiB; beside "
            f"{engine.weights_gib} GiB of weights, {device_count(engine)} GPU(s) at gpu_util {engine.gpu_util or 1.0} "
            f"hold {room_gib:.1f} GiB"
        )


def unattributable_room(cfg):
    """Why the nvidia-smi GPU 0 refuse_unfit_pool reads is not the server's GPU; None when admission resolved the pin to
    GPU 0 alone and the server runs natively."""
    if cfg.hardware.launcher != "local" or cfg.hardware.backend != "cuda":
        return f"a {cfg.hardware.launcher} {cfg.hardware.backend} server's GPU is not the host's nvidia-smi GPU 0"
    resolved = ADMITTED_INDEX.get(cfg.hardware.visible_devices)
    if resolved != ("0",):
        return f"admission resolved hardware.visible_devices={cfg.hardware.visible_devices!r} to {resolved}"
    return None


def model_disk(model, launcher_kind):
    """Free bytes on the filesystem of the local directory a native server loads engine.model from."""
    if launcher_kind != "local":
        return {"reason": f"a {launcher_kind} server reads engine.model through its own mounts"}
    try:
        free = shutil.disk_usage(model).free if stat.S_ISDIR(os.stat(model).st_mode) else None
    except FileNotFoundError:
        return {"reason": f"engine.model={model!r} is no path on this host"}
    except (OSError, TypeError, ValueError) as exc:
        return {"reason": f"engine.model={model!r}: {type(exc).__name__}: {exc}"}
    if free is None:
        return {"reason": f"engine.model={model!r} is not a directory"}
    return {"path": model, "free_bytes": free}


def profile_trace(cfg, profile):
    w = cfg.workload
    if w.kind == "sessions":
        pacing = TurnPacing(w.pacing, w.tool_wait_ms, w.human_wait_ms, w.use_recorded_waits, w.use_recorded_arrivals)
        sessions, _ = resolve_multi_turn_num_sessions(profile, w.num_sessions)
        trace = session_trace(
            profile,
            sessions,
            w.seed,
            warmup=cfg.mode.warmup,
            pacing=pacing,
            max_turn_index=w.max_turn_index,
            stratified=w.stratified,
        )
        loaded = len(trace.sessions())
        if cfg.mode.load == "closed" and cfg.mode.duration_s == 0 and cfg.mode.concurrency > loaded:
            raise ValueError(
                f"{w.source}: {loaded} sessions cannot keep {cfg.mode.concurrency} agents busy at once; "
                "lower mode.concurrency or widen the sample"
            )
        if cfg.mode.duration_s and trace.live_replies:
            raise ConfigError(
                f"{w.source}: mode.duration_s replays recorded plays; this trace fills its replies from the engine"
            )
        return trace
    trace = single_turn_trace(profile, w.seed)
    if (
        w.arrival == "trace"
        and isinstance(trace, MooncakeTrace)
        and trace.lap_ms == 0
        and w.num_requests > len(trace.records)
    ):
        # Every lap would land on the first lap's times; a lap length is not invented.
        raise ConfigError(
            f"workload.arrival=trace: {profile.name}'s timestamps span 0 ms, so "
            f"{w.num_requests} requests over its {len(trace.records)} records "
            "wrap with no lap length; lower workload.num_requests or use "
            "another arrival"
        )
    return trace.draw(w.num_requests, cfg.mode.warmup, profile)


def launch_spec_lines(spec):
    """Secrets are redacted."""
    lines = [f"spec.{k} = {v!r}" for k, v in redact(dataclasses.asdict(spec)).items() if k != "cells"]
    return lines + [
        f"cell ctx={ctx} bs={bs} = {shlex.join(map(str, redact(cell.child_argv(cell.bench_argv))))}"
        for ctx, bs, cell in spec.cells
    ]


def in_docker(cfg, adapter):
    """Refused when nothing is launched: the driver would run the engine on the host."""
    if cfg.hardware.launcher != "docker":
        return False
    if not adapter.needs_server(cfg):
        raise ConfigError(
            f"{cfg.run_name}: hardware.launcher=docker needs a launched server; "
            "a grid run with mode.return_outputs builds vLLM in this process"
        )
    return True


def dry_run(cfg, out):
    print(f"== {cfg.run_name}")
    print(cfg.dump(origins=True, scrub=redact))
    if cfg.mode.mode != "probe":
        adapter = base.get(cfg.engine.name)
        spec = controlled(cfg, adapter.translate(cfg, out), "docker" if in_docker(cfg, adapter) else "local")
        print("\n".join(launch_spec_lines(spec)))
        if spec.env_clear:
            print(f"server = {shlex.join(map(str, redact_argv(spec.child_argv(spec.server_argv))))}")
        print(f"launch = {'server' if adapter.needs_server(cfg) else 'none, the driver runs it'}")
        if in_docker(cfg, adapter) and spec.server_argv:
            # Dry run shows 0..n-1 unless visible_devices is set; a real run takes idle GPUs.
            gpus = cfg.hardware.visible_devices or ",".join(str(i) for i in range(device_count(cfg.engine)))
            argv = redact(launcher.docker_argv(spec, cfg, gpus, out))
            print(f"docker = {shlex.join(map(str, argv))}")


def is_probe(name):
    """Read from source so no probe (or torch) is imported."""
    module = sys.modules.get(f"quettabench.probes.{name}")
    if module is not None:
        return callable(getattr(module, "main", None))
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name or ""):
        return False
    path = Path(probes_base.__file__).with_name(f"{name}.py")
    if not path.is_file():
        return False
    return any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in ast.parse(path.read_text()).body)


def check_probe(cfg):
    name = cfg.mode.probe
    if cfg.hardware.backend in OTHER_ACCELERATORS:
        raise ConfigError(
            f"{cfg.run_name}: the kernel probes time CUDA kernels (CUDA graphs, "
            f"ncu, CUDA events); hardware.backend={cfg.hardware.backend} has none"
        )
    if not is_probe(name):
        raise ConfigError(f"{cfg.run_name}: mode.probe {name!r} is not a module under quettabench/probes/ with a main")
    if name in TORCHRUN_PROBES:
        raise ConfigError(
            f"{cfg.run_name}: probe {name} runs one process per rank under torchrun; launch it with "
            f"`python3 -m torch.distributed.run --nproc_per_node=<ranks> -m quettabench.probes.{name}` "
            "(docs/runbooks/probes.md), not mode: probe"
        )
    if name in FILE_OUT_PROBES:
        raise ConfigError(
            f"{cfg.run_name}: probe {name} takes output file paths, not a run dir --out; run it with `just probe`"
        )


def run_probe(cfg, out):
    """A probe's own SystemExit (argparse on bad probe_args, a probe refusing its device) fails the point, so the
    matrix goes on; Ctrl-C and Signalled stop it."""
    check_probe(cfg)
    argv = [*shlex.split(cfg.mode.probe_args), "--out", str(out)]
    writer = RunWriter(out, cfg)
    try:
        gpus = launcher.idle_gpus(device_count(cfg.engine), cfg.hardware.backend, pinned=cfg.hardware.visible_devices)
        env_map.export({"CUDA_VISIBLE_DEVICES": gpus})
        writer.provenance["launch_env"] = {"CUDA_VISIBLE_DEVICES": gpus}
        probe = importlib.import_module(f"quettabench.probes.{cfg.mode.probe}")
        with probes_base.run_config(cfg, writer):
            try:
                probe.main(argv)
            except Signalled:
                raise
            except SystemExit as e:
                if e.code not in (None, 0):
                    writer.stop(None, "failed", f"{cfg.mode.probe} exited: {e}", 1)
        if why := probes_base.nothing_measured(cfg.mode.probe, out):
            writer.stop(None, "failed", why, 1)
    except BaseException as e:
        writer.fail(e)
        raise
    writer.finish({"probe": cfg.mode.probe, "argv": redact(argv)})


def with_child_env(spec, pins, drop=()):
    """Names in drop (exported by an earlier in-process point) are unset in the child."""
    cells = tuple((ctx, bs, with_child_env(cell, pins, drop)) for ctx, bs, cell in spec.cells)
    env_drop = (*spec.env_drop, *sorted(set(drop) - set(pins) - set(spec.env_drop)))
    return dataclasses.replace(spec, env={**spec.env, **pins}, env_drop=env_drop, cells=cells)


def controlled(cfg, spec, backend, attached=False):
    """A local server under hardware.server_env=controlled starts from an empty environment with the shell's
    allowlisted variables and the spec's own env on top; otherwise the spec is unchanged."""
    if base.managed_cpu_server(cfg):
        spec = dataclasses.replace(spec, env={**spec.env, **env_map.cpu_server_env(spec.env)})
    if backend != "local" or attached or cfg.hardware.server_env != "controlled" or not spec.server_argv:
        return spec
    # A name the spec drops (another device family's, or an in-process point's export) stays out.
    shell = {k: v for k, v in env_map.controlled_server_env().items() if k not in spec.env_drop}
    return dataclasses.replace(spec, env={**shell, **spec.env}, env_clear=True, env_drop=())


def server_env_record(cfg, spec, backend) -> dict:
    """What run.json says the server's environment was: the exact env under a controlled launch, the -e set in a
    container, else the launch env and the inherited shell's server variables."""
    if spec.env_clear:
        return {"server_env": "controlled", "launch_env": redact(spec.env), "inherited_env": None}
    if backend == "docker":
        return {"server_env": "docker -e", "launch_env": redact(launcher.docker_env(spec, cfg)), "inherited_env": None}
    return {"server_env": "inherit", "launch_env": redact(spec.env), "inherited_env": redact(env_map.server_env())}


def in_process(cfg, adapter, spec):
    return not adapter.needs_server(cfg) and not spec.bench_argv


def pin_scored_weights(spec, weights, writer, hf_home=None):
    """Pin the Hub revision and record the checkpoint used for FIDELITY and BAND.
    The adapter must use a supported loader and the snapshot must have a complete canonical layout."""
    kw = spec.engine_kwargs
    model = kw["model"]
    local = Path(model).is_dir()
    if not local and not re.fullmatch(r"[0-9a-f]{40}", weights or ""):
        raise ConfigError(f"{model}: no locally pinned Hub commit for the scoring run")
    loaded, why = None, None
    try:
        base.get(spec.adapter).check_scoring_loader(spec)
        loaded, why = scored_checkpoint(
            model, kw.get("layers"), revision=None if local else weights, cache_dir=hub_cache_dir(hf_home)
        )
    except ValueError as exc:
        why = str(exc)
    if not local:
        root = snapshot_path(model, weights, hub_cache_dir(hf_home))
        kw = {**kw, "model": str(root), "revision": weights}
    if spec.adapter == "reference":
        kw = {**kw, "local_files_only": True}
    spec = dataclasses.replace(spec, engine_kwargs=kw)
    writer.provenance.update(
        scored_checkpoint=loaded, scored_checkpoint_why=why, scored_checkpoint_rule=CHECKPOINT_RULE
    )
    if local:
        writer.provenance["scored_derivation"] = read_lineage(model, loaded)
    return spec


def refuse_mixed_in_process(cfgs):
    """CUDA reads the first point's devices and pins for the whole process."""
    seen, unnamed, points = set(), False, 0
    for cfg in cfgs:
        adapter = None if cfg.mode.mode == "probe" else base.get(cfg.engine.name)
        if adapter is None or in_process(cfg, adapter, adapter.translate(cfg)):
            hw = cfg.hardware
            points += 1
            unnamed = unnamed or not hw.visible_devices
            seen.add(
                (
                    hw.visible_devices or device_count(cfg.engine),
                    tuple(sorted((k, v) for k, v in hw.collective.items() if v)),
                )
            )
    if len(seen) > 1:
        raise ConfigError(
            "in-process matrix points differ in GPUs or collective pins; "
            "one process cannot change them, so run each point on its own"
        )
    if points > 1 and unnamed:
        raise ConfigError(
            f"{points} in-process matrix points share this process; "
            "set hardware.visible_devices so they run on the same GPUs"
        )


def run_one(cfg, out, exported=None, server=None, keep=False, release_id=None):
    """exported collects env names in-process points put into this process; server is a shared Handle."""
    exported = set() if exported is None else exported
    if cfg.mode.mode == "probe":
        return run_probe(cfg, out)
    # Opened first so a run that raises still leaves run.json, with the GPU it was to run on when one can be read.
    release_id = release_id or uuid.uuid4().hex
    writer = RunWriter(out, cfg, release_id=release_id)
    if cfg.hardware.launcher != "attach":
        writer.provenance["gpu"] = launcher.accelerator(cfg.hardware.backend)[0]
    try:
        handle = serve_one(cfg, out, exported, writer, server, keep)
    except BaseException as e:
        try:
            writer.fail(e)
        except OSError as unwritten:
            # No run.json to promote: the point fails with its own error, not a missing record's.
            print(f"{out}: run.json not written: {unwritten}", flush=True)
        else:
            finalize_run(out, release_id, e)
        raise
    if server is None and not keep:
        finalize_run(out, release_id)
    return handle


def reuse_groups(cfgs):
    """Consecutive serve points with one engine and hardware config share a server."""
    groups: list[list] = []
    for cfg in cfgs:
        prev = groups[-1][-1] if groups else None
        if (
            prev
            and cfg.mode.mode == prev.mode.mode == "serve"
            and (cfg.engine, cfg.hardware) == (prev.engine, prev.hardware)
        ):
            groups[-1].append(cfg)
        else:
            groups.append([cfg])
    for group in groups:
        if len(group) > 1 and not all(c.mode.reset_prefix_cache for c in group):
            raise ConfigError(
                f"--reuse-server: {group[0].run_name} and {len(group) - 1} more points share a server; "
                "set mode.reset_prefix_cache=true so each starts with an empty prefix cache"
            )
    return groups


def nsys_window(cfg, spec, handle):
    """The capture window of a server this run launched under `nsys launch`, or None."""
    if cfg.engine.nsys_start_s is None or not isinstance(handle, launcher.Handle) or not handle.nsys_report:
        return None
    report = handle.nsys_report
    return launcher.NsysWindow(
        base.nsys_session(report),
        report,
        cfg.engine.nsys_start_s,
        cfg.engine.nsys_length_s,
        handle.results_dir / "nsys-window.log",
        path=spec.env.get("PATH") or env_map.controlled_server_env().get("PATH"),
    )


def end_window(window, writer, out):
    """Stopped before the server is: a capture still open when the server exits is lost."""
    if window is None:
        return
    record = window.end()
    writer.provenance["nsys_window"] = record
    if (out / "run.json").exists():
        stamp_provenance(out / "run.json", nsys_window=record)


def serve_one(cfg, out, exported, writer, server=None, keep=False):
    """keep leaves the server up and returns its Handle; the caller stops it."""
    adapter = base.get(cfg.engine.name)
    if adapter.needs_server(cfg):
        serve.record_tokenizer_fit(writer, ())
    shared = isinstance(server, launcher.Handle)
    if cfg.engine.nsys_start_s is not None and shared:
        raise ConfigError(f"{cfg.run_name}: engine.nsys_start_s needs a server of its own; this one is shared")
    kv: dict = {}
    if adapter.needs_server(cfg) and not shared and cfg.hardware.launcher != "attach":
        disk, kv = model_disk(cfg.engine.model, cfg.hardware.launcher), {**KV_LABELS, "reason": "pending"}
        writer.provenance["preflight"] = {"model_disk": disk, "matched_kv": kv}
        if disk.get("free_bytes") == 0:
            print(f"WARNING: {cfg.engine.model} has zero free bytes", flush=True)
        if not writer.provenance.get("gpu") and cfg.hardware.backend != "cpu":
            print(f"WARNING: no accelerator name on hardware.backend={cfg.hardware.backend}", flush=True)
    spec = adapter.translate(cfg, out)
    attached = adapter.needs_server(cfg) and cfg.hardware.launcher == "attach"
    # A shared or attached server already holds its GPUs, so none are picked for it.
    if base.managed_cpu_server(cfg):
        gpus = ""
    elif shared:
        gpus = server.devices
    elif attached:
        gpus = cfg.hardware.visible_devices or ""
    else:
        gpus = launcher.idle_gpus(device_count(cfg.engine), cfg.hardware.backend, pinned=cfg.hardware.visible_devices)
    backend = "docker" if in_docker(cfg, adapter) else "local"
    pins = {k: str(cfg.engine.env.get(k, v)) for k, v in cfg.hardware.collective.items() if v}
    visible, unset = launcher.visible_env(cfg.hardware.backend, gpus)
    # docker gives cuda its GPUs by --gpus; others read this env.
    if backend == "local" or cfg.hardware.backend in OTHER_ACCELERATORS:
        pins.update(visible)
    if in_process(cfg, adapter, spec):
        exported.update(env_map.export(pins))
    spec = with_child_env(spec, pins, {*exported, *unset})
    spec = controlled(cfg, spec, backend, attached)
    why: str | None
    if attached:
        # qbench did not start the server: its environment and weights are not the client's to report.
        weights, why = None, "qbench did not start the server"
        writer.provenance.update(launch_env=None, inherited_env=None, server_env="unknown (attached)")
    else:
        weights, why = serve.weights_revision(cfg.engine.model, cfg.engine.revision, cfg.hardware.hf_home)
        writer.provenance.update(server_env_record(cfg, spec, backend))
        if in_process(cfg, adapter, spec) and (cfg.mode.return_outputs == "logits" or not adapter.benchmarked):
            spec = pin_scored_weights(spec, weights, writer, cfg.hardware.hf_home)
    # writer.bind replaces the GPU recorded here with the one it reads off the server.
    writer.provenance.update(
        rerun_identity(cfg, weights_revision=weights, gpu=writer.provenance.get("gpu", "")), weights_revision_why=why
    )
    # A corpus grid needs the in-process driver's tokenizer.
    early_grid = cfg.mode.grid is not None and cfg.workload.prompt_mode != "corpus"
    trace = build_trace(cfg) if early_grid or adapter.needs_server(cfg) else None
    if not shared:
        try:
            kv.pop("reason", None)
            refuse_unfit_pool(cfg, kv)
        except BaseException as exc:
            kv["reason"] = type(exc).__name__
            raise
        finally:
            if "room_gib" in kv and (elsewhere := unattributable_room(cfg)):
                kv["room_reason"] = f"not attributable: {elsewhere}"
                del kv["room_gib"]
    if shared:
        handle = server
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(handle.results_dir / "engine.json", out / "engine.json")
        writer.provenance["server_started_by"] = handle.results_dir.name
    elif attached:
        handle = launcher.attach(spec, out)
        if cfg.hardware.backend == "cpu":
            handle.backend = "cpu"
        writer.provenance["server_started_by"] = "attached"
        writer.provenance["attached_server"] = {
            "endpoint": handle.endpoint,
            "models": handle.served_models,
            "version": handle.server_version,
        }
    elif adapter.needs_server(cfg):
        handle = launcher.start(spec, out, backend=backend, cfg=cfg, gpus=gpus, timeout_s=cfg.hardware.ready_timeout_s)
    else:
        handle = launcher.NoServer(out, gpu=writer.provenance.get("gpu", ""))
    window, retained, driver = None, False, None
    try:
        window = nsys_window(cfg, spec, handle)
        # What the server got, as against what the yaml asked for.
        if isinstance(handle, launcher.Handle):
            observed = writer.provenance["server_observed"] = observe.observe_server(
                handle.endpoint,
                spec.adapter,
                pid=None if handle.container else handle.pid,
                log=handle.results_dir / "server.log",
                container=handle.container,
                headers=launcher.discovery_headers(spec),
            )
            observed["log_failures"] = new_log_failures(handle)
            if observed["log_failures"]:
                reason = f"ABORT: the server log shows a failure: {observed['log_failures'][0]}"
                print(reason)
                writer.stop(None, "failed", reason, 1)
            if cfg.engine.settings == "matched" and (
                off := observe.unmatched(cfg.engine, observed["log"], adapter.logged_pool(cfg.engine, observed["log"]))
            ):
                reason = f"ABORT: the server did not take the matched settings: {'; '.join(off)}"
                print(reason)
                writer.stop(None, "failed", reason, 1)
        elif isinstance(handle, launcher.Attached):
            writer.provenance["server_observed"] = observe.observe_server(
                handle.endpoint, spec.adapter, headers=launcher.discovery_headers(spec)
            )
        driver = adapter.driver(spec, handle, trace)
        writer.bind(handle, driver)
        if trace is None:
            trace = build_trace(cfg, getattr(driver, "tokenizer", None))
        if window is not None:
            writer.provenance["nsys_window"] = window.begin()
        writer.provenance["trace_sha256"] = trace.file_sha256
        serve.run(trace, driver, cfg.mode, writer, cfg.workload)
        if isinstance(handle, launcher.Handle) and (late := new_log_failures(handle)):
            reason = f"ABORT: the server log shows a failure after start-up: {late[0]}"
            print(reason)
            raise RunStopped("failed", reason, 1)
        retained = keep
    finally:
        # What an in-process engine put in this process's env stays there; later launches drop it too.
        exported.update(getattr(driver, "exported", ()))
        try:
            end_window(window, writer, out)
        except BaseException:
            retained = False
            raise
        finally:
            if not shared and not retained:
                handle.stop()
    if not shared and not retained and (unstopped := launcher.stop_failure(handle)):
        raise RunStopped("failed", unstopped, 1)
    return handle


def new_log_failures(handle) -> list | None:
    """The failure lines (observe.log_failures) the server's log gained since the last look, so a point on a shared
    server answers only for its own."""
    lines, handle.log_read = observe.log_failures(handle.results_dir / "server.log", handle.adapter, handle.log_read)
    return lines


def recorded_run(out) -> tuple[str | None, dict]:
    """The run_status and run.json in out; (None, {}) when it holds no readable run.json with a status: a run still
    going, or one killed."""
    try:
        doc = json.loads((out / "run.json").read_text())
        return doc["run_status"]["status"], doc
    except (OSError, ValueError, KeyError, TypeError):
        return None, {}


def holds_run(out, results_dir) -> bool:
    """Whether out holds anything; a dir qbench did not make is refused, since qbench never empties one."""
    if out.is_symlink():
        raise ConfigError(f"{out} is a symlink; qbench empties only a run dir it made")
    if not out.is_dir() or not any(out.iterdir()):
        return False
    if out.resolve().parent != Path(results_dir).resolve():
        raise ConfigError(f"{out} is not a run dir directly under {results_dir}")
    if not any((out / marker).is_file() for marker in RUN_MARKERS):
        raise ConfigError(
            f"{out} holds no {', '.join(RUN_MARKERS[:-1])} or {RUN_MARKERS[-1]}; "
            "qbench did not make it, so it is never emptied"
        )
    return True


def clear_run_dir(out):
    """Empty a run dir prepare_runs decided to run again: requests.jsonl appends, so a run starts in an empty dir."""
    if out.lstat().st_mode & 0o444 == 0:
        raise ConfigError(f"{out}: a directory with no read permissions cannot be cleared safely")
    # os.rename moves the entry itself, never a symlink's target.
    aside = out.parent / f".clearing-{uuid.uuid4().hex}-{out.name}"
    os.rename(out, aside)
    if aside.is_symlink() or not aside.is_dir():
        os.rename(aside, out)
        raise ConfigError(f"{out} became a symlink or a file while being emptied; left as it is")
    try:
        # Again once moved aside: a run that started inside since prepare_runs checked.
        refuse_active_below(aside)
    except ConfigError as e:
        os.rename(aside, out)
        raise ConfigError(str(e).replace(str(aside), str(out))) from None
    # Markers first: a cut-short rmtree must not leave a dir that reads as a run.
    for marker in RUN_MARKERS:
        (aside / marker).unlink(missing_ok=True)
    shutil.rmtree(aside)


# Launched engines whose package carries the engine's name; its version in the server's Python names the build.
ENGINE_PACKAGES = ("vllm", "sglang")
PACKAGE_VERSION = "import importlib.metadata, sys; print(importlib.metadata.version(sys.argv[1]))"
# Chosen, not measured: docker and an importlib.metadata lookup answer within a second on a working host, and a hung
# docker daemon must not hold the matrix.
ENGINE_BUILD_TIMEOUT_S = 60


def engine_build(cfg) -> str | None:
    """The engine build a launch of cfg runs, told before it starts: the image docker holds for engine.image, or the
    engine package's version in hardware.provision.py, the Python the adapters launch it from. None where that cannot
    be told: an attached or in-process engine, one found on PATH, a probe, a Python or image that does not answer."""
    if cfg.mode.mode == "probe" or cfg.engine.name not in ENGINE_PACKAGES or cfg.hardware.launcher == "attach":
        return None
    adapter = base.get(cfg.engine.name)
    if not adapter.needs_server(cfg):
        return None
    if in_docker(cfg, adapter):
        image = cfg.engine.image or ""
        argv, label = ["docker", "image", "inspect", "--format", "{{.Id}}", image], f"image {image}"
    elif py := cfg.hardware.provision.get("py"):
        argv, label = [py, "-c", PACKAGE_VERSION, cfg.engine.name], cfg.engine.name
    else:
        return None
    try:
        done = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=ENGINE_BUILD_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = done.stdout.strip()
    return f"{label} {found}" if done.returncode == 0 and found else None


def shell_env(cfg) -> dict | None:
    """What a launch of cfg passes its server from qbench's own environment rather than from the config: the
    allowlisted variables controlled() passes (hardware.server_env=controlled), none into a container, each without
    the GPU picks a launch makes anew. None for an attached or in-process engine, and under server_env=inherit, which
    passes the whole shell: no record of it shows a later shell is the same."""
    if cfg.mode.mode == "probe" or cfg.hardware.launcher == "attach" or not base.get(cfg.engine.name).needs_server(cfg):
        return None
    if cfg.hardware.launcher == "docker":
        return {}
    if cfg.hardware.server_env == "inherit":
        return None
    picks, unset = launcher.visible_env(cfg.hardware.backend, "")
    return redact({k: v for k, v in env_map.controlled_server_env().items() if k not in picks and k not in unset})


def workload_profile(cfg) -> dict:
    """What a point replays beside its trace's sha256, as run.json holds it: a named trace's sidecar, or the
    configs/workloads.yaml profile, whose caps, system prompt, turns and sample size reach the requests. {} for a file
    or a grid."""
    if cfg.trace is not None:
        return json.loads(json.dumps(cfg.trace))
    source = cfg.workload.source
    if cfg.mode.grid is not None or source not in PROFILES:
        return {}
    return json.loads(json.dumps(dataclasses.asdict(get_profile(source))))


# Each provenance key an ok serve run.json records, with how a launch of the point now would record it (None where
# that cannot be told before launch): a rerun keeps the point only when every part is shown equal (docs/config.md).
RERUN_IDENTITY = {
    "bench_source_sha256": lambda c: code_version()["bench_source_sha256"],
    "engine_build": lambda c: engine_build(c),
    "gpu": lambda c: "" if c.hardware.launcher == "attach" else launcher.accelerator(c.hardware.backend)[0],
    "weights_revision": lambda c: serve.weights_revision(c.engine.model, c.engine.revision, c.hardware.hf_home)[0],
    "server_shell_env": lambda c: shell_env(c),
    "workload_profile": lambda c: workload_profile(c),
}


def names_no_gpu(cfg) -> bool:
    """A point whose run.json names no GPU by design: qbench reads none for an attached server, and none on a backend
    whose accelerator has no name."""
    return cfg.hardware.launcher == "attach" or cfg.hardware.backend in launcher.UNNAMED_BACKENDS


def rerun_identity(cfg, **known) -> dict:
    """This point's RERUN_IDENTITY now, a part the caller already holds taken from known. A probe point shows none:
    its kernels come from this process's own install, which no run records."""
    if cfg.mode.mode == "probe":
        return dict.fromkeys(RERUN_IDENTITY)
    return {key: known[key] if key in known else identify(cfg) for key, identify in RERUN_IDENTITY.items()}


def unlike_point(doc, cfg, trace_sha256, identity) -> tuple[list[str], list[str]]:
    """How an ok run.json falls short of this point now: what it shows to differ (config paths, as schema.config_diff
    reads them, the trace, RERUN_IDENTITY parts), and the identity parts either side cannot show."""
    prov = doc.get("provenance") or {}
    new_config = json.loads(json.dumps(config_record(cfg), default=str))
    differs = [f"config {d}" for d in config_diff(doc.get("config") or {}, new_config)]
    if cfg.mode.mode != "probe" and prov.get("trace_sha256") != trace_sha256:
        differs.append("its trace's sha256 is not this one's")
    unknown = []
    for key, now in identity.items():
        then = prov.get(key)
        if key == "gpu" and now == then == "" and names_no_gpu(cfg):
            continue
        if now in (None, "") or then in (None, ""):
            unknown.append(key)
        elif isinstance(now, dict) and isinstance(then, dict) and then != now:
            names = sorted(k for k in then.keys() | now.keys() if then.get(k) != now.get(k))
            differs.append(f"{key} differs in {', '.join(names)}")
        elif then != now:
            differs.append(f"{key} {then!r} vs {now!r}")
    return differs, unknown


def keep_point(out, cfg, hashes) -> bool:
    """For a run dir that holds a run, without --overwrite: True to keep its ok run, False to run again one that
    ended aborted or failed. The rest is refused, naming the dir and why: an ok run not shown to be this point's
    (every field that differs or cannot be checked), a partial run, or no readable run.json (a run still going, or one
    killed). hashes holds each trace file's sha256, taken once per matrix."""
    status, doc = recorded_run(out)
    if status in RERUN_STATUSES:
        return False
    if status == "ok":
        path = trace_file(cfg) if cfg.mode.mode != "probe" and cfg.trace is None else None
        if path and path not in hashes:
            hashes[path] = sha256_file(path) if os.path.isfile(path) else None
        sha = cfg.trace["sha256"] if cfg.trace is not None else hashes.get(path)
        differs, unknown = unlike_point(doc, cfg, sha, rerun_identity(cfg))
        if not differs and not unknown:
            return True
        detail = "; ".join(differs + [f"{key} cannot be checked" for key in unknown])
    elif status is None:
        detail = "no readable run.json: a run still going, or one killed"
    else:
        detail = f"it ended {status}"
    raise ConfigError(
        f"{out} already holds a run ({detail}); remove that dir to run the point again, or pass --overwrite to run "
        "every point again"
    )


def refuse_held_pins(cfgs):
    """Refuse pinned cuda GPUs (hardware.visible_devices) another process holds, once, before the first point: a later
    point would find this process's own CUDA context on them (an in-process engine, a probe). An attached server's
    GPUs are its own."""
    pinned = {
        c.hardware.visible_devices
        for c in cfgs
        if c.hardware.visible_devices
        and c.hardware.backend == "cuda"
        and (c.mode.mode == "probe" or c.hardware.launcher != "attach")
    }
    memory = {p: launcher.gpu_memory() for p in sorted(pinned)}
    held = [f"{p}: GPU {', '.join(busy)}" for p in sorted(pinned) if (busy := launcher.busy_gpus(p, memory[p]))]
    if held:
        raise ConfigError(f"hardware.visible_devices={'; '.join(held)}; free them or pin GPUs nothing else holds")
    ADMITTED_INDEX.update((p, tuple(launcher.gpu_alias(d.strip(), memory[p]) for d in p.split(","))) for p in pinned)


def failure(cfg, e) -> Failed:
    """The Failed entry of a point that raised e, as its run.json records it; a crash prints its traceback too."""
    if isinstance(e, RunStopped):
        return Failed(cfg.run_name, e.status, str(e), e.code)
    if not isinstance(e, (ConfigError, base.UnsupportedField)):
        traceback.print_exc()
    status, reason = exit_status(e)
    return Failed(cfg.run_name, status, reason, 1)


def main(
    run_yaml,
    overrides=(),
    dry=False,
    results_dir="results",
    allow_unverified=False,
    overwrite=False,
    reuse_server=False,
):
    """The first failed point's exit code; run_configs prints each failed point as it fails. allow_unverified lets the
    loader take a model whose yaml says verified: false."""
    sets = [*overrides, *(["allow_unverified=true"] if allow_unverified else [])]
    failed = run_configs(loader.load(run_yaml, sets), dry, results_dir, overwrite, reuse_server)
    return failed[0].code if failed else 0


def prepare_runs(cfgs, results_dir="results", overwrite=False, *, locks=None) -> list:
    """Decide every run dir before any is emptied or any point starts, and return the Configs to run. A dir that
    holds a run is kept when keep_point says so, emptied under --overwrite or when its point runs again, and refused
    otherwise, every refusal in one message; pinned GPUs are checked once (refuse_held_pins)."""
    for cfg in cfgs:
        if cfg.mode.mode == "probe":
            check_probe(cfg)
    refuse_mixed_in_process(cfgs)
    hashes: dict = {}
    todo, emptied, refused = [], [], []
    for cfg in cfgs:
        out = Path(results_dir) / cfg.run_name
        try:
            if holds_run(out, results_dir):
                if not overwrite and keep_point(out, cfg, hashes):
                    print(
                        f"SKIP {cfg.run_name}: {out} holds its ok run on this config, code, trace and setup", flush=True
                    )
                    continue
                emptied.append(out)
        except ConfigError as e:
            refused.append(str(e))
            continue
        todo.append(cfg)
    if refused:
        raise ConfigError("\n".join(refused))
    for out in emptied:
        refuse_active_below(out)
    # Each named trace into the trace cache once, so one that is missing or does not hash to its pin stops the matrix
    # before any point starts.
    fetched = set()
    for cfg in todo:
        if cfg.trace is None:
            if cfg.mode.mode == "probe":
                continue
            profile = PROFILES.get(cfg.workload.source) if cfg.mode.grid is None else None
            if profile and profile.file_path and profile.refused:
                raise ConfigError(f"workload profile {profile.name} cannot run: {profile.refused}")
            if (path := trace_file(cfg)) and not Path(path).is_file():
                raise ConfigError(
                    f"{cfg.run_name}: workload.source={cfg.workload.source!r}: missing file {path}; "
                    "provide its local path or use workload.trace=<name> with workload.trace_root"
                )
            continue
        pin = (cfg.workload.trace_root, cfg.trace["sha256"], cfg.trace["bytes"])
        if pin not in fetched:
            traces.TraceSource.from_root(cfg.workload.trace_root).fetch(cfg.trace)
            fetched.add(pin)
    refuse_held_pins(todo)
    for out in emptied:
        clear_run_dir(out)
        if locks is not None:
            # clear_run_dir moves the old inode aside. Claim a fresh empty point before any writer starts.
            reserve_point(out, locks, replacement=True)
    return todo


def stop_shared(server, completed, results_dir, failed, release_id):
    """The release belongs to each completed point that used this server."""
    error: BaseException | None = None
    try:
        server.stop()
        if reason := launcher.stop_failure(server):
            error = RunStopped("failed", reason, 1)
    except BaseException as e:
        error = e
        raise
    finally:
        for name in completed:
            point_error = error
            try:
                finalize_run(Path(results_dir) / name, release_id, error)
            except RunStopped as replaced:
                point_error = replaced
            if isinstance(point_error, RunStopped):
                failed.append(Failed(name, "failed", str(point_error), 1))
                print(f"FAILED {name} (failed): {point_error}", flush=True)
        completed.clear()


def run_configs(cfgs, dry=False, results_dir="results", overwrite=False, reuse_server=False):
    """Run loaded Configs in order, each into results/<run_name>/, and return the points that failed; xval hands its
    engines' Configs here. A point that fails is recorded in its run.json, printed as a FAILED line at once and the
    next one runs; Ctrl-C, SIGTERM and SIGHUP stop them all."""
    if dry:
        for cfg in cfgs:
            if cfg.mode.mode == "probe":
                check_probe(cfg)
        for cfg in cfgs:
            dry_run(cfg, Path(results_dir) / cfg.run_name)
        return []
    if not cfgs:
        return []
    code_version()
    root = Path(results_dir).resolve()
    with ExitStack() as locks:
        # Only the root and points are locked. The root's shared lock lets siblings run together and stops a
        # runner reserving it as a point; a point being emptied is checked for runs inside it (refuse_active_below).
        root.mkdir(parents=True, exist_ok=True)
        # A root this user cannot list (a drop box of preassigned points) cannot be locked; its points are.
        if os.access(root, os.R_OK):
            lock_directory(root, locks, shared=True)
        for name in sorted({cfg.run_name for cfg in cfgs}):
            reserve_point(root / name, locks)
        return run_points(cfgs, root, overwrite, reuse_server, locks)


def lock_directory(directory, locks, *, shared=False):
    import fcntl

    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        locks.callback(os.close, fd)
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(fd), os.stat(directory, follow_symlinks=False)):
            raise ConfigError(f"{directory} was replaced while being reserved; retry the run")
    except BlockingIOError as exc:
        raise ConfigError(f"{directory}: another qbench run is active here") from exc
    except NotADirectoryError as exc:
        raise ConfigError(f"{directory} is a symlink or is not a directory") from exc
    except OSError as exc:
        raise ConfigError(f"cannot lock directory {directory}: {exc}") from exc


def refuse_active_below(out):
    """Refuse to empty a point while another qbench run holds a directory inside it: its results root or a point."""
    with ExitStack() as held:
        for parent, dirs, _ in os.walk(out):
            for name in dirs:
                if not os.path.islink(inner := os.path.join(parent, name)):
                    lock_directory(Path(inner), held)


def reserve_point(out, locks, *, replacement=False):
    try:
        out.mkdir(exist_ok=not replacement)
    except FileExistsError as exc:
        raise ConfigError(f"{out}: another entry occupies the point being reserved") from exc
    lock_directory(out, locks)


def run_points(cfgs, results_dir, overwrite, reuse_server, locks):
    groups = reuse_groups(cfgs) if reuse_server else [[cfg] for cfg in cfgs]
    todo = {cfg.run_name for cfg in prepare_runs(cfgs, results_dir, overwrite, locks=locks)}
    exported: set[str] = set()
    failed: list[Failed] = []
    for group in groups:
        release_id = uuid.uuid4().hex
        shared = None
        completed: list[str] = []
        try:
            for cfg in (c for c in group if c.run_name in todo):
                try:
                    handle = run_one(
                        cfg,
                        Path(results_dir) / cfg.run_name,
                        exported,
                        server=shared,
                        release_id=release_id,
                        keep=len(group) > 1 and shared is None,
                    )
                # Not BaseException: Ctrl-C and cli's SIGTERM and SIGHUP exits stop the whole matrix.
                except Exception as e:
                    failed.append(failure(cfg, e))
                    print(f"FAILED {cfg.run_name} ({failed[-1].status}): {failed[-1].reason}", flush=True)
                    if shared is not None:
                        # The server may be why the point failed, so the next point starts its own.
                        server, shared = shared, None
                        stop_shared(server, completed, results_dir, failed, release_id)
                    continue
                if len(group) > 1:
                    completed.append(cfg.run_name)
                    shared = handle
        finally:
            if shared is not None:
                stop_shared(shared, completed, results_dir, failed, release_id)
    return failed
