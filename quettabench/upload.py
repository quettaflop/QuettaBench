"""Upload measured runs under runs/<gpu>, failed and partial attempts under archive/, or a named trace under traces/.
Use --resume after an interruption. It verifies the claim and existing files before creating missing objects."""

import argparse
import hashlib
import json
import mmap
import re
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from quettabench import compare
from quettabench.config import env_map
from quettabench.config.schema import MATCHED, ConfigError, EngineCfg
from quettabench.runner import lock_directory
from quettabench.workloads.live import RealTrace
from quettabench.workloads.sessions import TrajectorySessionTrace
from quettabench.workloads.traces import (
    CLAIMS,
    FORMATS,
    NAME_INDEX,
    RETIRED,
    SUMS,
    TRACES,
    TRAJECTORY,
    S3Bucket,
    check_sidecar,
    sidecar_key,
)

# The catalog's GPU folders under runs/, by the family provenance.gpu names.
GPU_FOLDERS = (
    ("b300", re.compile(r"\bB300\b")),
    ("b200", re.compile(r"\bB200\b")),
    ("h200", re.compile(r"\bH200\b")),
    ("h100", re.compile(r"\bH100\b")),
    ("rtx-pro-6000", re.compile(r"RTX PRO 6000")),
)
# A failed or partial run whose run.json names no GPU (it stopped before one was seen, or its server was attached) is
# kept here rather than under a GPU folder made up for it; the catalog reads runs/ only.
NO_GPU = "archive/failed-no-gpu"
PARTIAL_NO_GPU = "archive/partial-no-gpu"
# Original single-generation claim format, read when a name has no numbered claims.
LEGACY_LIVE_NAMES = f"{TRACES}/.qbench-live"
# Claims outside the catalog identify the immutable files of an interrupted publication.
UPLOAD_CLAIMS = ".qbench-uploads"
# S3's limit for one PUT, and qbench writes each object in one, so If-None-Match covers it whole.
MAX_OBJECT_BYTES = 5 * 2**30
# Keys that must never reach the bucket: Hugging Face, GitHub and AWS access key ids (long-term and temporary), and
# private keys.
SECRETS = re.compile(
    rb"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|A[KS]IA[0-9A-Z]{16}"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
# Writes to SHA256SUMS that lose a race before the upload gives up; each rereads what the other writer left.
SUMS_ATTEMPTS = 3
# A trace row's keys that say which reader replays it: a trajectory is agent sessions, a jsonl row one request.
FORMAT_KEYS = {TRAJECTORY: ("turns",), "jsonl": ("prompt_token_ids", "prompt_len", "input_length")}
# run.json's engine.dtype as a run name spells it.
PRECISION = {"bfloat16": "bf16", "float16": "fp16", "half": "fp16", "float32": "fp32"}


def gpu_folder(doc, run) -> str:
    gpu = doc["provenance"].get("gpu") or ""
    for folder, family in GPU_FOLDERS:
        if family.search(gpu):
            return folder
    raise ConfigError(
        f"{run}: run.json's provenance.gpu {gpu!r} is none of the catalog's GPU folders "
        f"({', '.join(f for f, _ in GPU_FOLDERS)}); add its family to upload.GPU_FOLDERS"
    )


def name_part(text) -> str:
    """Lower case, anything but a-z, 0-9, '.', '_' and '-' as '-'."""
    return re.sub(r"[^a-z0-9._-]", "-", str(text).lower())


def plain(value):
    """An integral float as the int it equals, so 3600 and 3600.0 name one point."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def run_name(doc) -> str:
    """A run's name in the catalog, built from its run.json and never from the dir it sits in, so two copies of one
    run land on one name: <model>__<precision>-<parallelism>[-ramkv]-<engine><version>__<workload>__c<concurrency>,
    as llama-3.1-8b-instruct__bf16-tp1-vllm0.34.0__terminalbench89__c8. The parallelism is spelled as the catalog's
    layout (tp4, tep8, dep8, tp4x2, tp8pp2); a run that never reached its server has no version."""
    cfg, prov = doc["config"], doc["provenance"]
    engine, workload, mode, hardware = (cfg.get(k) or {} for k in ("engine", "workload", "mode", "hardware"))
    model = engine.get("model_name") or str(engine.get("model") or "").rstrip("/").rpartition("/")[2]
    dtype = str(engine.get("dtype") or "")
    precision = engine.get("quant") or PRECISION.get(dtype, dtype)
    server = prov.get("engine") or engine.get("name")
    observed = prov.get("server_observed") or {}
    log = observed.get("log") or {}
    flags = (engine.get("extra") or {}).get(server) or {}
    tp, pp = int(engine.get("tp") or 1), int(engine.get("pp") or 1)
    dp_flag = "dp_size" if server == "sglang" else "data_parallel_size"
    dp = int(log.get("data_parallel_size") or flags.get(dp_flag) or flags.get(dp_flag.replace("_", "-")) or 1)
    if dp > 1 and tp == 1 and engine.get("ep"):
        layout = f"dep{dp}"
    else:
        layout = f"{'tep' if engine.get('ep') else 'tp'}{tp}" + (f"x{dp}" if dp > 1 else "")
    layout += f"pp{pp}" if pp > 1 else ""
    ramkv = "-ramkv" if log.get("cpu_kv_tier") else ""
    version = observed.get("version") if isinstance(observed.get("version"), str) else prov.get("engine_version")
    if mode.get("grid"):
        source = f"grid-{mode['grid']}"
    elif workload.get("trace"):
        source = str(workload["trace"])
    else:
        source = Path(str(workload.get("source") or "")).stem
    named = {"model": model, "precision": precision, "engine": server, "workload": source}
    if not mode.get("grid"):
        named["concurrency"] = mode.get("concurrency")
    missing = [what for what, value in named.items() if not value]
    if missing:
        raise ConfigError(f"it names no {', '.join(missing)}, which its name in the catalog is built from")
    parts = [name_part(model), name_part(f"{precision}-{layout}{ramkv}-{server}{version or ''}"), name_part(source)]
    if not mode.get("grid"):
        parts.append(f"c{int(mode['concurrency'])}")
    engine_defaults = EngineCfg()
    settings = (
        "settings",
        "kv_cache_dtype",
        "max_model_len",
        "layers",
        "gpu_util",
        "serving_style",
        "cudagraph",
        "graph_max_batch",
        "instrumentation",
        "revision",
        *MATCHED,
    )
    variants = {
        key: plain(fields[key])
        for fields, defaults in (
            (engine, {k: getattr(engine_defaults, k) for k in settings}),
            (
                mode,
                {
                    "load": "closed",
                    "goodput_sweep": False,
                    "duration_s": 0.0,
                    "sla_ttft_ms": None,
                    "sla_tpot_ms": None,
                    "return_outputs": "none",
                    "temperature": 0.0,
                    "pin_sampling": (cfg.get("trace") or {}).get("format") == TRAJECTORY,
                    **({"ignore_eos": False} if mode.get("grid") or not workload.get("source") else {}),
                    **({"eval_decode_pos": None} if mode.get("grid") else {}),
                },
            ),
            (
                workload,
                {
                    "arrival": "steady",
                    "speed": 1.0,
                    "seed": 42,
                    "salt": "text",
                    "min_turns": 1,
                    "max_turns": None,
                    "isl_tokens": None,
                    "osl_tokens": None,
                    "num_sessions": None,
                    "use_recorded_waits": False,
                    "prompt_mode": "distinct",
                    "use_recorded_arrivals": False,
                    "pacing": "per-session",
                    "tool_wait_ms": 0.0,
                    "human_wait_ms": 0.0,
                    "max_turn_index": None,
                },
            ),
            # A grid's own timing; a serve run never reads it.
            (hardware, {"link_profile": "nvlink", **({"timing_steps": 100} if mode.get("grid") else {})}),
        )
        for key, default in defaults.items()
        if fields.get(key, default) != default
    }
    collective = hardware.get("collective")
    if collective is not None:
        if not isinstance(collective, dict):
            raise ValueError("hardware.collective must be an object")
        pins = {k: str(v) for k, v in collective.items() if v}
        if pins != {"NCCL_IB_DISABLE": "1"}:
            variants["collective"] = pins
    spec = {k: v for k, v in flags.items() if k.replace("-", "_").startswith(("speculative", "draft_"))}
    if spec:
        variants["draft"] = spec
    if log.get("speculative_config") not in (None, "None", "null", ""):
        variants["speculative_config"] = log["speculative_config"]
    if variants:
        encoded = json.dumps(variants, sort_keys=True, separators=(",", ":")).encode()
        parts.append(hashlib.sha256(encoded).hexdigest()[:16])
    return "__".join(parts)


def run_record(run, record=None) -> dict:
    """A run dir's run.json, refused by name unless it is an object whose config and provenance (and run_status, when
    it has one) are objects."""
    try:
        doc = json.loads((record or run / "run.json").read_text())
    except (OSError, ValueError) as e:
        raise ConfigError(f"{run}: no readable run.json ({e})") from None
    if not isinstance(doc, dict) or not all(isinstance(doc.get(k), dict) for k in ("config", "provenance")):
        raise ConfigError(f"{run}: run.json is not a run record, an object whose config and provenance are objects")
    cfg, prov = doc["config"], doc["provenance"]
    for key in ("engine", "workload", "mode", "hardware"):
        if not isinstance(cfg.get(key, {}), dict):
            raise ConfigError(f"{run}: config.{key} must be an object")
    if not isinstance(doc.get("run_status", {}), dict):
        raise ConfigError(f"{run}: run_status must be an object")
    engine = cfg.get("engine", {})
    extra = engine.get("extra", {})
    server = prov.get("engine") or engine.get("name")
    if server is not None and not isinstance(server, str):
        raise ConfigError(f"{run}: engine name must be a string")
    if not isinstance(extra, dict):
        raise ConfigError(f"{run}: engine.extra must be an object")
    if not isinstance(extra.get(server, {}), dict):
        raise ConfigError(f"{run}: engine.extra.{server} must be an object")
    observed = prov.get("server_observed", {})
    if not isinstance(observed, dict) or not isinstance(observed.get("log", {}), dict):
        raise ConfigError(f"{run}: server_observed and its log must be objects")
    if prov.get("gpu") is not None and not isinstance(prov["gpu"], str):
        raise ConfigError(f"{run}: provenance.gpu must be a string")
    return doc


def attempt_name(doc, run) -> str:
    """Name a failed attempt by its configuration and full UTC start time."""
    name = doc["config"].get("run_name")
    try:
        started = datetime.fromisoformat(str(doc["provenance"].get("started", "")).replace("Z", "+00:00"))
    except ValueError:
        started = None
    if not isinstance(name, str) or not name or started is None or started.tzinfo is None:
        raise ConfigError(f"{run}: a failed attempt needs its run_name and start time with timezone")
    stamp = started.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{name_part(name)}__{stamp}"


def live_in(bucket, pin) -> bool:
    """Whether the bucket holds a live sidecar for the version of a trace a run pinned."""
    name, _, sha = pin.partition("@")
    return any(s["sha256"] == sha and s["status"] == "live" for s in bucket.sidecars(name))


def run_prefix(doc, run, bucket) -> str:
    """The measured point's catalog key, or an archive key named by attempt for a run that failed or ended partial,
    so the point's ok rerun can take the catalog key. A trace counts as the bucket holds it now, not as it was when the
    run replayed it."""
    if doc["config"].get("mode", {}).get("mode") == "probe":
        raise ConfigError(f"{run}: a probe run has no upload; probe results leave only by qbench export")
    status = doc.get("run_status", {}).get("status")
    if status == "finalizing":
        raise ConfigError(f"{run}: run.json is finalizing; upload after its server release checks finish")
    if status in ("failed", "aborted"):
        archive = f"archive/failed/{gpu_folder(doc, run)}" if doc["provenance"].get("gpu") else NO_GPU
        return f"{archive}/{attempt_name(doc, run)}"
    if status == "partial":
        archive = f"archive/partial/{gpu_folder(doc, run)}" if doc["provenance"].get("gpu") else PARTIAL_NO_GPU
        return f"{archive}/{attempt_name(doc, run)}"
    if status != "ok":
        raise ConfigError(f"{run}: run_status.status is {status!r}; an ok run is required for the live catalog")
    summary = doc.get("summary", {})
    if not isinstance(summary, dict) or not isinstance(summary.get("trace", {}), dict):
        raise ConfigError(f"{run}: summary and summary.trace must be objects")
    trace = summary.get("trace", {})
    cfg = doc["config"]
    workload, mode = cfg.get("workload", {}), cfg.get("mode", {})
    source, named = workload.get("source"), workload.get("trace")
    if any(value is not None and not isinstance(value, str) for value in (source, named)):
        raise ConfigError(f"{run}: workload.source and workload.trace must be strings")
    if mode.get("grid"):
        no_sidecar = workload.get("prompt_mode") in ("trace", "corpus")
    else:
        no_sidecar = bool(source)
    unpinned = named and not re.fullmatch(r".+@[0-9a-f]{64}", named)
    sidecar = cfg.get("trace")
    if sidecar is not None and not isinstance(sidecar, dict):
        raise ConfigError(f"{run}: config.trace must be a sidecar object")
    retired = sidecar is not None and sidecar.get("status") != "live"
    try:
        withheld = compare.not_comparable(doc)
    except (AttributeError, TypeError) as e:
        raise ConfigError(f"{run}: run.json's summary cannot be read as compare reads it: {e}") from None
    if (
        retired
        or withheld
        or trace.get("comparable", True) is not True
        or no_sidecar
        or unpinned
        or (named and not live_in(bucket, named))
    ):
        archive = "archive/non-comparable"
        gpu = gpu_folder(doc, run) if doc["provenance"].get("gpu") else "no-gpu"
        return f"{archive}/{gpu}/{attempt_name(doc, run)}"
    try:
        name = run_name(doc)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{run}: run.json cannot name it: {e}") from None
    return f"runs/{gpu_folder(doc, run)}/{name}"


class SourceVersion(NamedTuple):
    size: int
    device: int
    inode: int
    mtime_ns: int
    ctime_ns: int


def source_version(path) -> SourceVersion:
    stat = path.stat()
    return SourceVersion(stat.st_size, stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)


def check_sources(versions, directory=None):
    if directory is not None and set(directory.iterdir()) != versions.keys():
        raise ConfigError(f"{directory}: the file inventory changed during upload")
    for path, version in versions.items():
        if source_version(path) != version:
            raise ConfigError(f"{path} changed during upload")


@contextmanager
def staged_file(source, version):
    """Scan and hash a private copy. A provider reads only this copy, even if a run rewrites the original."""
    limit = version.size
    if limit > MAX_OBJECT_BYTES:
        raise ConfigError(f"{source} is {limit} bytes, over the {MAX_OBJECT_BYTES} one S3 PUT takes")
    with tempfile.TemporaryDirectory(prefix="qbench-upload-") as tmp:
        staged = Path(tmp, source.name)
        digest, size = hashlib.sha256(), 0
        with source.open("rb") as incoming, staged.open("wb") as saved:
            while chunk := incoming.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise ConfigError(f"{source} changed during upload")
                saved.write(chunk)
                digest.update(chunk)
        if size != limit or source_version(source) != version:
            raise ConfigError(f"{source} changed during upload")
        if size:
            with staged.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if SECRETS.search(data):
                    raise ConfigError(f"{source} holds what reads as an access key or a private key; not uploaded")
        try:
            yield staged, digest.hexdigest()
        except ConfigError as e:
            if str(e).startswith(str(staged)):
                raise ConfigError(str(source) + str(e).removeprefix(str(staged))) from None
            raise


def sha256_in_place(source, version) -> str:
    """The sha256 a claim lists for a file, read from the file itself and scanned as staged_file scans a copy; each
    read is searched with the end of the one before, so a key split between two reads is found whole."""
    if version.size > MAX_OBJECT_BYTES:
        raise ConfigError(f"{source} is {version.size} bytes, over the {MAX_OBJECT_BYTES} one S3 PUT takes")
    digest, size, tail = hashlib.sha256(), 0, b""
    with source.open("rb") as file:
        while chunk := file.read(1 << 20):
            size += len(chunk)
            if size > version.size:
                raise ConfigError(f"{source} changed during upload")
            digest.update(chunk)
            if SECRETS.search(tail + chunk):
                raise ConfigError(f"{source} holds what reads as an access key or a private key; not uploaded")
            tail = (tail + chunk)[-4096:]
    if size != version.size or source_version(source) != version:
        raise ConfigError(f"{source} changed during upload")
    return digest.hexdigest()


def expect_claim(bucket, key, dry, resume, digest, names) -> None:
    """The refusal claim() would give, told from the claim object, run.json's sha256 and the run's file names, before
    any other run file is read."""
    found = bucket.versioned(key)
    if resume and not found:
        raise ConfigError(f"{bucket.url(key)}: no matching upload claim to resume")
    if found and not resume:
        raise ConfigError(
            f"{bucket.url(key)}: upload claim already exists" + ("" if dry else "; normal upload stops here")
        )
    if found and resume:
        claimed = claim_record(bucket, key, found[0])
        if not isinstance(claimed, dict) or set(claimed) != names or claimed.get("run.json") != digest:
            raise ConfigError(f"{bucket.url(key)}: no matching upload claim to resume")


def claim(bucket, key, identity, dry, resume) -> None:
    """A new publication owns its key from its first PUT. Only an exact claim can resume it."""
    body = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    if resume or dry:
        found = bucket.versioned(key)
        if resume:
            if not found or found[0] != body:
                raise ConfigError(f"{bucket.url(key)}: no matching upload claim to resume")
            return
        if found:
            raise ConfigError(f"{bucket.url(key)}: upload claim already exists")
    print(f"{'would claim' if dry else 'claim'} {bucket.url(key)}")
    if not dry and not bucket.replace(key, body, None):
        raise ConfigError(f"{bucket.url(key)}: upload claim already exists; normal upload stops here")


def claim_record(bucket, key, body):
    """A claim object read back; one that is not JSON is refused by its key, as the trace claims are."""
    try:
        return json.loads(body)
    except ValueError:
        raise ConfigError(f"{bucket.url(key)}: upload claim is not JSON") from None


def claim_trace_file(bucket, key, sidecar, generation, dry, resume):
    """Reuse a filename reservation only when a different writer demonstrably won its immutable generation."""
    found = bucket.versioned(key)
    identity = {"generation": generation, "sidecar": sidecar} if generation else sidecar
    if not found:
        return claim(bucket, key, identity, dry, resume)
    saved, etag = found
    old = claim_record(bucket, key, saved)
    if resume:
        # Older filename claims contain just the sidecar.
        return claim(bucket, key, sidecar if old == sidecar else identity, dry, True)
    if isinstance(old, dict) and isinstance(old.get("sidecar"), dict) and isinstance(old.get("generation"), str):
        old_sidecar = old["sidecar"]
        old_name = old_sidecar.get("name")
        claim_key = old["generation"]
        if isinstance(old_name, str) and re.fullmatch(
            rf"{re.escape(CLAIMS)}/{re.escape(old_name)}/[1-9][0-9]*", claim_key
        ):
            winner = bucket.versioned(claim_key)
            if winner and claim_record(bucket, claim_key, winner[0]) != old_sidecar:
                body = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
                if dry or bucket.replace(key, body, etag):
                    return
    raise ConfigError(f"{bucket.url(key)}: upload claim already exists")


def upload_run(bucket, run, dry, resume) -> None:
    """Publish a run.json last. A resumed publication verifies all existing files before writing."""
    if run.is_symlink():
        raise ConfigError(f"{run} is a symlink; name the run dir itself")
    if not run.is_dir():
        raise ConfigError(f"{run} is not a run dir")
    paths = sorted(run.iterdir())
    links = [p.name for p in paths if p.is_symlink()]
    if links:
        raise ConfigError(f"{run} holds symlinks ({', '.join(links)}); qbench uploads only the files a run wrote")
    nested = [p.name for p in paths if not p.is_file()]
    if nested:
        raise ConfigError(f"{run} holds {', '.join(nested)}, not files; qbench uploads a run dir of files")
    versions = {p: source_version(p) for p in paths}
    record = run / "run.json"
    if record not in versions:
        raise ConfigError(f"{run}: no readable run.json")
    with staged_file(record, versions[record]) as (snapshot, digest), ExitStack() as locks:
        prefix = run_prefix(run_record(run, snapshot), run, bucket)
        # Shared, as a reader, to the end: a run writing this dir, or reserving it to empty it, holds it exclusively.
        lock_directory(run, locks, shared=True)
        check_sources(versions, run)
        kept = {key.removeprefix(f"{prefix}/") for key in bucket.keys(f"{prefix}/")}
        unexpected = kept - {p.name for p in paths}
        if "run.json" in kept or unexpected:
            name = "run.json" if "run.json" in kept else min(unexpected)
            raise ConfigError(f"{bucket.url(f'{prefix}/{name}')} already there; qbench upload never overwrites")
        if kept and not resume:
            raise ConfigError(f"{bucket.url(prefix)} already has files; use --resume with their original claim")
        claim_key = f"{UPLOAD_CLAIMS}/{prefix}.json"
        expect_claim(bucket, claim_key, dry, resume, digest, {p.name for p in paths})
        artifacts = [p for p in paths if p != record]
        manifest = {"run.json": digest, **{p.name: sha256_in_place(p, versions[p]) for p in artifacts}}
        check_sources(versions, run)
        claim(bucket, claim_key, manifest, dry, resume)
        for name in sorted(kept):
            key = f"{prefix}/{name}"
            if bucket.sha256(key) != manifest[name]:
                raise ConfigError(f"{bucket.url(key)} already there with other bytes; qbench upload never overwrites")
        for path in artifacts:
            key = f"{prefix}/{path.name}"
            if path.name in kept:
                print(f"keep {bucket.url(key)}: an earlier upload of this run wrote these bytes")
                continue
            print(f"{'would write' if dry else 'write'} {bucket.url(key)} ({versions[path].size} bytes)")
            if not dry:
                with staged_file(path, versions[path]) as (staged, sha256):
                    if sha256 != manifest[path.name]:
                        raise ConfigError(f"{path} changed during upload")
                    with staged.open("rb") as body:
                        bucket.create(key, body)
        check_sources(versions, run)
        key = f"{prefix}/run.json"
        print(f"{'would write' if dry else 'write'} {bucket.url(key)} ({versions[record].size} bytes)")
        if not dry:
            with snapshot.open("rb") as body:
                bucket.create(key, body)


def listed_sums(text, file) -> set[str]:
    """The sha256s a sha256sum listing gives file; a line that is not one is kept in the file but not read here."""
    out = set()
    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]) and parts[1].strip().removeprefix("*") == file:
            out.add(parts[0])
    return out


def checksum_update(bucket, file, sha256, found):
    text, etag = found if found else (b"", None)
    try:
        listed = listed_sums(text.decode(), file)
    except UnicodeDecodeError:
        raise ConfigError(f"{bucket.url(SUMS)} is not UTF-8 text; qbench appends to a listing it can read") from None
    if listed - {sha256}:
        others = ", ".join(sorted(listed - {sha256}))
        raise ConfigError(f"{bucket.url(SUMS)} lists {file} as {others}, not {sha256}; name the file otherwise")
    body = (
        None if listed else text + (b"" if not text or text.endswith(b"\n") else b"\n") + f"{sha256}  {file}\n".encode()
    )
    return body, etag


def add_checksum(bucket, file, sha256, update, dry) -> None:
    """Append one checksum over the version read, merging any concurrent additions."""
    for attempt in range(SUMS_ATTEMPTS):
        if attempt:
            update = checksum_update(bucket, file, sha256, bucket.versioned(SUMS))
        body, etag = update
        if body is None:
            print(f"{bucket.url(SUMS)} lists {file} already")
            return
        print(f"{'would add' if dry else 'add'} {sha256}  {file} to {bucket.url(SUMS)}")
        if dry or bucket.replace(SUMS, body, etag):
            return
    raise ConfigError(
        f"{bucket.url(SUMS)} changed under each of {SUMS_ATTEMPTS} attempts to add {file}: another upload is writing "
        "it; retry this trace upload with the same arguments and --resume"
    )


def trace_format(path) -> str:
    """The format a trace file's first row shows; a row no reader takes is refused, as is a line that is not JSON."""
    first = None
    with path.open() as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ConfigError(f"{path}:{number} is not JSON") from None
            if first is None:
                first = row
    if isinstance(first, dict):
        for fmt, keys in FORMAT_KEYS.items():
            if any(k in first for k in keys):
                return fmt
    raise ConfigError(
        f"{path}: its first row is not a trajectory ({', '.join(FORMAT_KEYS[TRAJECTORY])}) or a request "
        f"({', '.join(FORMAT_KEYS['jsonl'])})"
    )


def check_records(path, fmt) -> None:
    """Read every record through the reader a run replays the format with, leaving nothing out (no turn window, cap or
    sample), so a record it would refuse is refused here, by file and line, before anything is written."""
    try:
        if fmt == TRAJECTORY:
            TrajectorySessionTrace(
                str(path), min_turns=1, max_turns=None, num_sessions=None, max_isl_tokens=None, max_osl_tokens=None
            )
        else:
            RealTrace.from_jsonl(str(path))
    except ValueError as e:
        raise ConfigError(str(e)) from None


def live_generation(bucket, name, versions, resume) -> tuple[str, bool]:
    """The generation key and whether a pending claim already owns it."""
    claims = bucket.generations(name)
    number = max(claims, default=0)
    held = claims.get(number)
    if not held:
        legacy = bucket.versioned(f"{LEGACY_LIVE_NAMES}/{name}.json")
        if legacy:
            try:
                held = json.loads(legacy[0])
            except ValueError:
                held = None
            if (
                not isinstance(held, dict)
                or not isinstance(held.get("file"), str)
                or not isinstance(held.get("sha256"), str)
            ):
                raise ConfigError(f"invalid legacy live claim for {name}")
    if held:
        exact = next((s for s in versions if s["file"] == held["file"] and s["sha256"] == held["sha256"]), None)
        if exact is None or exact["status"] != "retired":
            if not number:
                raise ConfigError(f"legacy live claim for {name} has no retired sidecar for its exact file and digest")
            key = f"{CLAIMS}/{name}/{number}"
            if not resume:
                raise ConfigError(f"{bucket.url(key)}: upload claim already exists")
            return key, True
    return f"{CLAIMS}/{name}/{number + 1}", False


def upload_trace(bucket, path, name, status, reason, collected, prefix_caching, dry, resume) -> None:
    """Reserve the file, then the live name. Publishing the sidecar makes the trace visible."""
    source_versions = {path: source_version(path)}
    with staged_file(path, source_versions[path]) as (snapshot, digest):
        fmt = trace_format(snapshot)
        check_records(snapshot, fmt)
        file = path.name if status == "live" else f"{RETIRED}{path.name}"
        payload, side = f"{TRACES}/{file}", sidecar_key(file)
        sidecar = {
            "name": name,
            "file": file,
            "sha256": digest,
            "bytes": snapshot.stat().st_size,
            "format": fmt,
            "endpoint": FORMATS[fmt],
            "prefix_caching_required": fmt == TRAJECTORY or prefix_caching,
            "collected": collected,
            "status": status,
            "retired_reason": reason,
        }
        check_sidecar(sidecar, side)
        if SECRETS.search(json.dumps(sidecar).encode()):
            raise ConfigError(
                f"{side}: --collected or --retired-reason holds what reads as an access key or a private key; "
                "not uploaded"
            )
        if side in bucket.keys(side):
            raise ConfigError(f"{bucket.url(side)} already there; qbench upload never overwrites")
        versions = bucket.sidecars(name)
        live = [s for s in versions if s["status"] == "live"]
        if status == "live" and live:
            raise ConfigError(f"{name} already has a live version, {live[0]['file']} ({live[0]['sha256'][:12]})")
        kept = payload in bucket.keys(payload)
        if kept and not resume:
            raise ConfigError(f"{bucket.url(payload)} already there; use --resume with its original claim")
        update = checksum_update(bucket, file, sidecar["sha256"], bucket.versioned(SUMS))
        generation = live_generation(bucket, name, versions, resume) if status == "live" else None
        claim_trace_file(
            bucket, f"{UPLOAD_CLAIMS}/{payload}.json", sidecar, generation[0] if generation else None, dry, resume
        )
        if kept and bucket.sha256(payload) != sidecar["sha256"]:
            raise ConfigError(f"{bucket.url(payload)} already there with other bytes; qbench upload never overwrites")
        if generation:
            key, pending = generation
            claim(bucket, key, sidecar, dry, resume=pending)
        check_sources(source_versions)
        if kept:
            print(f"keep {bucket.url(payload)}: an earlier upload of this file wrote these bytes")
        else:
            print(f"{'would write' if dry else 'write'} {bucket.url(payload)} ({sidecar['bytes']} bytes)")
            if not dry:
                with snapshot.open("rb") as body:
                    bucket.create(payload, body)
        add_checksum(bucket, file, sidecar["sha256"], update, dry)
        print(f"{'would write' if dry else 'write'} {bucket.url(side)}: {json.dumps(sidecar)}")
        if not dry:
            check_sources(source_versions)
            # The index key alone identifies the owner. Recreating it during a resume is a harmless no-op.
            bucket.replace(f"{NAME_INDEX}/{name}/{file}", b"", None)
            check_sources(source_versions)
            bucket.create(side, (json.dumps(sidecar, indent=1) + "\n").encode())


def parser():
    ap = argparse.ArgumentParser(prog="qbench upload", description=__doc__)
    ap.add_argument("runs", nargs="*", metavar="RUN_DIR", help="results/<run>/ dirs, failed and partial runs too")
    ap.add_argument("--trace", metavar="FILE", help="upload this trace file instead, with --name")
    ap.add_argument("--name", help="the trace's name, what workload.trace resolves: a-z, 0-9, '.', '_' and '-'")
    ap.add_argument("--status", choices=("live", "retired"), default="live", help="retired goes under traces/retired/")
    ap.add_argument("--retired-reason", help="why a retired trace was replaced, for its sidecar")
    ap.add_argument("--collected", metavar="JSON", help="a JSON file of how the trace was collected, for its sidecar")
    ap.add_argument(
        "--prefix-caching-required",
        action="store_true",
        help="a jsonl trace's replay needs prefix caching on (a trajectory's always does)",
    )
    ap.add_argument("--root", help="s3://<bucket>[/<prefix>] (default: $QBENCH_TRACE_ROOT)")
    ap.add_argument(
        "--resume", action="store_true", help="finish an interrupted upload whose claim matches these files"
    )
    ap.add_argument("--dry-run", action="store_true", help="print what would be written; write nothing")
    return ap


def main(argv=None) -> int:
    """Exit 1 when a run dir or the trace was refused; the other run dirs still go up."""
    ap = parser()
    args = ap.parse_args(argv)
    if bool(args.trace) == bool(args.runs):
        ap.error("name run dirs, or one trace file with --trace FILE --name NAME")
    if args.trace and not args.name:
        ap.error("--trace needs --name, the name workload.trace resolves")
    trace_only = (args.name, args.retired_reason, args.collected, args.prefix_caching_required, args.status != "live")
    if args.runs and any(trace_only):
        ap.error("--name, --status, --retired-reason, --collected and --prefix-caching-required describe a --trace")
    if args.retired_reason and args.status != "retired":
        ap.error("--retired-reason says why a --status retired trace was replaced")
    root = args.root or env_map.read_env(only=("QBENCH_TRACE_ROOT",)).get("workload.trace_root")
    if not root or not root.startswith("s3://"):
        ap.error("qbench upload writes to a bucket: --root s3://<bucket>[/<prefix>], or QBENCH_TRACE_ROOT")
    try:
        bucket = S3Bucket(root)
        if args.trace:
            collected = json.loads(Path(args.collected).read_text()) if args.collected else None
            upload_trace(
                bucket,
                Path(args.trace),
                args.name,
                args.status,
                args.retired_reason,
                collected,
                args.prefix_caching_required,
                args.dry_run,
                args.resume,
            )
            return 0
    except (ConfigError, OSError, ValueError) as e:
        sys.exit(str(e))
    refused = 0
    for run in args.runs:
        try:
            upload_run(bucket, Path(run), args.dry_run, args.resume)
        except (ConfigError, OSError) as e:
            print(f"REFUSED {run}: {e}", file=sys.stderr)
            refused += 1
    return 1 if refused else 0
