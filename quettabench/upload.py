"""Upload measured runs under runs/<gpu>, failed and partial attempts under archive/, or a named trace under traces/.
Use --resume after an interruption. It verifies the claim and existing files before creating missing objects."""

import argparse
import json
import mmap
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from quettabench.config import env_map
from quettabench.config.schema import ConfigError
from quettabench.workloads.base import sha256_file
from quettabench.workloads.live import RealTrace
from quettabench.workloads.sessions import TrajectorySessionTrace
from quettabench.workloads.traces import (
    CLAIMS,
    FORMATS,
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
# Keys that must never reach the bucket: Hugging Face, GitHub and AWS access key ids, and private keys.
SECRETS = re.compile(
    rb"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}"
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


def run_name(doc) -> str:
    """A run's name in the catalog, built from its run.json and never from the dir it sits in, so two copies of one
    run land on one name: <model>__<precision>-<parallelism>[-ramkv]-<engine><version>__<workload>__c<concurrency>,
    as llama-3.1-8b-instruct__bf16-tp1-vllm0.34.0__terminalbench89__c8. The parallelism is spelled as the catalog's
    layout (tp4, tep8, dep8, tp4x2, tp8pp2); a run that never reached its server has no version."""
    cfg, prov = doc["config"], doc["provenance"]
    engine, workload, mode = (cfg.get(k) or {} for k in ("engine", "workload", "mode"))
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
    if workload.get("trace"):
        source = str(workload["trace"]).partition("@")[0]
    elif mode.get("grid"):
        source = f"grid-{mode['grid']}"
    else:
        source = Path(str(workload.get("source") or "")).stem
    named = {"model": model, "precision": precision, "engine": server, "workload": source}
    missing = [what for what, value in named.items() if not value] + (
        [] if mode.get("concurrency") else ["concurrency"]
    )
    if missing:
        raise ConfigError(f"it names no {', '.join(missing)}, which its name in the catalog is built from")
    return "__".join(
        [
            name_part(model),
            name_part(f"{precision}-{layout}{ramkv}-{server}{version or ''}"),
            name_part(source),
            f"c{int(mode['concurrency'])}",
        ]
    )


def run_record(run) -> dict:
    """A run dir's run.json, refused by name unless it is an object whose config and provenance (and run_status, when
    it has one) are objects."""
    try:
        doc = json.loads((run / "run.json").read_text())
    except (OSError, ValueError) as e:
        raise ConfigError(f"{run}: no readable run.json ({e})") from None
    if not isinstance(doc, dict) or not all(isinstance(doc.get(k), dict) for k in ("config", "provenance")):
        raise ConfigError(f"{run}: run.json is not a run record, an object whose config and provenance are objects")
    cfg, prov = doc["config"], doc["provenance"]
    for key in ("engine", "workload", "mode"):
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


def run_prefix(doc, run) -> str:
    """The measured point's catalog key, or an archive key named by attempt for a run that failed or ended partial,
    so the point's ok rerun can take the catalog key."""
    status = doc.get("run_status", {}).get("status")
    if status in ("failed", "aborted"):
        archive = f"archive/failed/{gpu_folder(doc, run)}" if doc["provenance"].get("gpu") else NO_GPU
        return f"{archive}/{attempt_name(doc, run)}"
    if status == "partial":
        archive = f"archive/partial/{gpu_folder(doc, run)}" if doc["provenance"].get("gpu") else PARTIAL_NO_GPU
        return f"{archive}/{attempt_name(doc, run)}"
    try:
        name = run_name(doc)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{run}: run.json cannot name it: {e}") from None
    return f"runs/{gpu_folder(doc, run)}/{name}"


def refuse_unsafe(path) -> None:
    """Refuse a file too large for one PUT, or one holding a key."""
    size = path.stat().st_size
    if size > MAX_OBJECT_BYTES:
        raise ConfigError(f"{path} is {size} bytes, over the {MAX_OBJECT_BYTES} one S3 PUT takes")
    if size:
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if SECRETS.search(data):
                raise ConfigError(f"{path} holds what reads as an access key or a private key; not uploaded")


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


def upload_run(bucket, run, dry, resume) -> None:
    """Publish a run.json last. A resumed publication verifies all existing files before writing."""
    if not run.is_dir():
        raise ConfigError(f"{run} is not a run dir")
    doc = run_record(run)
    paths = sorted(run.iterdir())
    nested = [p.name for p in paths if not p.is_file()]
    if nested:
        raise ConfigError(f"{run} holds {', '.join(nested)}, not files; qbench uploads a run dir of files")
    paths = [p for p in paths if p.name != "run.json"] + [run / "run.json"]
    for path in paths:
        refuse_unsafe(path)
    prefix = run_prefix(doc, run)
    manifest = {p.name: sha256_file(p) for p in paths}
    kept = set()
    for key in bucket.keys(f"{prefix}/"):
        name = key.removeprefix(f"{prefix}/")
        if name not in manifest or name == "run.json" or bucket.sha256(key) != manifest[name]:
            raise ConfigError(f"{bucket.url(key)} already there; qbench upload never overwrites")
        kept.add(name)
    if kept and not resume:
        raise ConfigError(f"{bucket.url(prefix)} already has files; use --resume with their original claim")
    claim(bucket, f"{UPLOAD_CLAIMS}/{prefix}.json", manifest, dry, resume)
    for path in paths:
        key = f"{prefix}/{path.name}"
        if path.name in kept:
            print(f"keep {bucket.url(key)}: an earlier upload of this run wrote these bytes")
            continue
        print(f"{'would write' if dry else 'write'} {bucket.url(key)} ({path.stat().st_size} bytes)")
        if not dry:
            with path.open("rb") as body:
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
    listed = listed_sums(text.decode(), file)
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
        "it; nothing was added, so run this upload again"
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
    fmt = trace_format(path)
    check_records(path, fmt)
    refuse_unsafe(path)
    file = path.name if status == "live" else f"{RETIRED}{path.name}"
    payload, side = f"{TRACES}/{file}", sidecar_key(file)
    sidecar = {
        "name": name,
        "file": file,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "format": fmt,
        "endpoint": FORMATS[fmt],
        "prefix_caching_required": fmt == TRAJECTORY or prefix_caching,
        "collected": collected,
        "status": status,
        "retired_reason": reason,
    }
    check_sidecar(sidecar, side)
    if side in bucket.keys(side):
        raise ConfigError(f"{bucket.url(side)} already there; qbench upload never overwrites")
    versions = [s for s in bucket.sidecars() if s["name"] == name]
    live = [s for s in versions if s["status"] == "live"]
    if status == "live" and live:
        raise ConfigError(f"{name} already has a live version, {live[0]['file']} ({live[0]['sha256'][:12]})")
    kept = payload in bucket.keys(payload)
    if kept and bucket.sha256(payload) != sidecar["sha256"]:
        raise ConfigError(f"{bucket.url(payload)} already there with other bytes; qbench upload never overwrites")
    if kept and not resume:
        raise ConfigError(f"{bucket.url(payload)} already there; use --resume with its original claim")
    update = checksum_update(bucket, file, sidecar["sha256"], bucket.versioned(SUMS))
    generation = live_generation(bucket, name, versions, resume) if status == "live" else None
    claim(bucket, f"{UPLOAD_CLAIMS}/{payload}.json", sidecar, dry, resume)
    if generation:
        key, pending = generation
        claim(bucket, key, sidecar, dry, resume=pending)
    add_checksum(bucket, file, sidecar["sha256"], update, dry)
    if kept:
        print(f"keep {bucket.url(payload)}: an earlier upload of this file wrote these bytes")
    else:
        print(f"{'would write' if dry else 'write'} {bucket.url(payload)} ({sidecar['bytes']} bytes)")
    print(f"{'would write' if dry else 'write'} {bucket.url(side)}: {json.dumps(sidecar)}")
    if not dry:
        if not kept:
            with path.open("rb") as body:
                bucket.create(payload, body)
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
