"""Named traces: a replay file under a trace root's traces/, found by name or name@sha256 through the sidecar beside it,
and copied once per sha256 into the local trace cache. `qbench fetch` prints that copy's path."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import uuid
from abc import ABC, abstractmethod
from contextlib import closing, contextmanager
from pathlib import Path

from ..config import env_map
from ..config.schema import ConfigError
from .base import sha256_file

TRACES = "traces"
# Sidecars sit in a folder of their own: the catalog lists every object directly under traces/ as a trace, and only
# those, so they stay out of its trace list.
SIDECARS = f"{TRACES}/.qbench"
CLAIMS = f"{SIDECARS}/claims"
NAME_INDEX = ".qbench-uploads/trace-names"
SUMS = f"{TRACES}/SHA256SUMS"
SIDECAR_KEYS = (
    "name",
    "file",
    "sha256",
    "bytes",
    "format",
    "endpoint",
    "prefix_caching_required",
    "collected",
    "status",
    "retired_reason",
)
NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
SHA_PREFIX = re.compile(r"[0-9a-f]{8,64}")
STATUSES = ("live", "retired")
# A published sidecar can be retired in place. A payload placed under retired/ can never be live.
RETIRED = "retired/"
TRAJECTORY = "trajectory"
# The endpoint each format replays on.
FORMATS = {TRAJECTORY: "/v1/chat/completions", "jsonl": "/v1/completions"}


def parse_spec(spec) -> tuple[str, str | None]:
    """A trace spec's name and sha256 prefix (None when it names no version)."""
    name, at, sha = spec.partition("@")
    if not NAME.fullmatch(name) or (at and not SHA_PREFIX.fullmatch(sha)):
        raise ConfigError(
            f"trace {spec!r} is not <name> or <name>@<sha256>: a name of a-z, 0-9, '.', '_' and '-', and 8 to 64 "
            "lowercase hex digits of the trace's sha256"
        )
    return name, sha or None


def sidecar_key(file) -> str:
    return f"{SIDECARS}/{file}.json"


def check_sidecar(doc, key) -> dict:
    """A sidecar as read from key, refused unless it holds SIDECAR_KEYS, each of its type, and sits beside its file."""
    if not isinstance(doc, dict) or set(doc) != set(SIDECAR_KEYS):
        got = sorted(doc) if isinstance(doc, dict) else type(doc).__name__
        raise ConfigError(f"sidecar {key}: its keys must be {', '.join(SIDECAR_KEYS)}; it has {got}")
    file = doc["file"]
    parts = file.split("/") if isinstance(file, str) else []
    if not parts or "" in parts or ".." in parts or parts[0] == ".qbench" or key != sidecar_key(file):
        raise ConfigError(f"sidecar {key}: file {file!r} is not the trace file beside it")
    if f"{TRACES}/{file}" == SUMS:
        raise ConfigError(f"sidecar {key}: {SUMS} is reserved for trace checksums")
    if key.startswith(f"{CLAIMS}/"):
        raise ConfigError(f"sidecar {key} would occupy a reserved trace claim key")
    nested = len(parts) > (3 if file.startswith(RETIRED) else 1)
    # What a SHA256SUMS line cannot hold as written; sha256sum reads a leading '*' as its binary-mode mark.
    unlistable = any(p.startswith("*") for p in parts) or "\\" in file or re.search(r"\s", file)
    if nested or "." in parts or unlistable or not file.isprintable():
        raise ConfigError(
            f"sidecar {key}: file {file!r} must be <file> or retired/<file> or retired/<campaign>/<file>, "
            "with no '.' segment, backslash, whitespace, control character or leading '*'"
        )
    wrong = []
    if not (isinstance(doc["name"], str) and NAME.fullmatch(doc["name"])):
        wrong.append("name is not a-z, 0-9, '.', '_' and '-'")
    if not (isinstance(doc["sha256"], str) and SHA256.fullmatch(doc["sha256"])):
        wrong.append("sha256 is not 64 lowercase hex digits")
    if isinstance(doc["bytes"], bool) or not isinstance(doc["bytes"], int) or doc["bytes"] < 0:
        wrong.append("bytes is not a size")
    if not isinstance(doc["format"], str) or doc["format"] not in FORMATS:
        wrong.append(f"format is not {' or '.join(FORMATS)}")
    elif doc["endpoint"] != FORMATS[doc["format"]]:
        wrong.append(f"endpoint is not {FORMATS[doc['format']]}, the one a {doc['format']} trace replays on")
    if not isinstance(doc["prefix_caching_required"], bool):
        wrong.append("prefix_caching_required is not true or false")
    elif doc["format"] == TRAJECTORY and not doc["prefix_caching_required"]:
        wrong.append("prefix_caching_required is false, but a trajectory's sessions replay on prefix caching")
    if doc["collected"] is not None and not isinstance(doc["collected"], dict):
        wrong.append("collected is not an object or null")
    if doc["status"] not in STATUSES:
        wrong.append(f"status is not {' or '.join(STATUSES)}")
    elif doc["status"] == "live" and file.startswith(RETIRED):
        wrong.append(f"status is live, but its file is under traces/{RETIRED}")
    if doc["retired_reason"] is not None and not isinstance(doc["retired_reason"], str):
        wrong.append("retired_reason is not text or null")
    if wrong:
        raise ConfigError(f"sidecar {key}: {'; '.join(wrong)}")
    return doc


def unlike(path, sidecar) -> str | None:
    """How a file falls short of the bytes its sidecar pins, by size and then sha256; None when it holds them."""
    size = path.stat().st_size
    if size != sidecar["bytes"]:
        return f"{size} bytes, not the {sidecar['bytes']} its sidecar declares"
    got = sha256_file(path)
    if got != sidecar["sha256"]:
        return f"sha256 {got} is not {sidecar['sha256']}, its sidecar's"
    return None


def not_comparable(sidecar) -> str | None:
    """Why a run replaying this trace cannot be ranked against another: a retired trace, run only by its pin."""
    if sidecar["status"] == "live":
        return None
    why = f": {sidecar['retired_reason']}" if sidecar["retired_reason"] else ""
    return f"trace {sidecar['name']}@{sidecar['sha256'][:12]} is retired{why}"


class TraceSource(ABC):
    """A trace root, s3://<bucket>[/<prefix>] or a local folder, holding traces/<file> and the sidecar
    traces/.qbench/<file>.json that names and describes it. Keys are paths under the root."""

    def __init__(self, root):
        self.root = root

    @staticmethod
    def from_root(root) -> "TraceSource":
        if root.startswith("s3://"):
            return S3Bucket(root)
        if "://" in root:
            raise ConfigError(f"trace root {root!r}: use s3://<bucket>[/<prefix>] or a local folder")
        return LocalFolder(root)

    @abstractmethod
    def keys(self, prefix) -> list[str]:
        """Every key under the root that starts with prefix."""

    @abstractmethod
    def read(self, key) -> bytes:
        """One object's bytes."""

    @abstractmethod
    def download(self, key, dest) -> None:
        """Write one object's bytes to the local file dest."""

    def url(self, key) -> str:
        return f"{self.root.rstrip('/')}/{key}"

    def sidecars(self, name) -> list[dict]:
        """Read this name's sidecars. Older unindexed files can identify their trace only in the sidecar itself."""
        keys = set(self.keys(f"{SIDECARS}/"))
        owned = set()
        foreign = set()
        for index in self.keys(f"{NAME_INDEX}/"):
            owner, slash, file = index.removeprefix(f"{NAME_INDEX}/").partition("/")
            if slash:
                if owner == name:
                    owned.add(sidecar_key(file))
                else:
                    foreign.add(sidecar_key(file))
        keys -= foreign - owned
        out = []
        for key in sorted(keys):
            if key.startswith(f"{CLAIMS}/") or not key.endswith(".json"):
                continue
            try:
                doc = json.loads(self.read(key))
            except ValueError:
                # A legacy filename does not identify a trace. A broken indexed record does.
                if key in owned:
                    raise ConfigError(f"sidecar {self.url(key)} is not JSON") from None
                continue
            if key in owned and (not isinstance(doc, dict) or doc.get("name") != name):
                raise ConfigError(f"sidecar {self.url(key)} does not name its indexed trace {name}")
            if isinstance(doc, dict) and doc.get("name") == name:
                out.append(check_sidecar(doc, key))
        return out

    def generations(self, name) -> dict:
        """Immutable name claims, numbered from 1. Each records the sidecar its publisher will create."""
        prefix = f"{CLAIMS}/{name}/"
        claims = {}
        for key in self.keys(prefix):
            number = key.removeprefix(prefix)
            if not re.fullmatch(r"[1-9][0-9]*", number):
                raise ConfigError(f"{self.url(key)}: invalid trace claim generation")
            try:
                doc = json.loads(self.read(key))
            except ValueError:
                raise ConfigError(f"{self.url(key)}: trace claim is not JSON") from None
            if not isinstance(doc, dict) or doc.get("name") != name or doc.get("status") != "live":
                raise ConfigError(f"{self.url(key)}: invalid live trace claim for {name}")
            claims[int(number)] = check_sidecar(doc, sidecar_key(doc.get("file")))
        return claims

    def resolve(self, spec) -> dict:
        """The sidecar spec names: the one live version of a bare name, or the version whose sha256 starts with the
        pinned prefix, whatever its status. Multiple live versions require numbered claims for all of them; the
        newest live generation wins. Other ambiguous or missing matches are refused."""
        name, sha = parse_spec(spec)
        versions = self.sidecars(name)
        hits = [s for s in versions if (s["sha256"].startswith(sha) if sha else s["status"] == "live")]
        if len(hits) == 1:
            return hits[0]
        if not sha and len(hits) > 1:
            claimed = {(doc["file"], doc["sha256"]): n for n, doc in sorted(self.generations(name).items())}
            if all((hit["file"], hit["sha256"]) in claimed for hit in hits):
                return max(hits, key=lambda hit: claimed[(hit["file"], hit["sha256"])])
        listed = "; ".join(f"{s['file']} ({s['sha256'][:12]}, {s['status']})" for s in versions)
        if not versions:
            raise ConfigError(f"no trace named {name} under {self.url(TRACES)}")
        if sha:
            raise ConfigError(
                f"{spec}: {len(hits) or 'no'} versions of {name} start with {sha}; its versions: {listed}"
            )
        if not hits:
            raise ConfigError(
                f"{name} has no live version, only retired ones: {listed}. Pin one as {name}@<sha256> to replay it; "
                "the run is marked not comparable"
            )
        raise ConfigError(f"{name} has {len(hits)} live versions: {listed}; pin one as {name}@<sha256>")

    def fetch(self, sidecar) -> Path:
        """The trace's bytes in the local cache, a file named by its sha256 that lands only once they hash to it and
        are the size its sidecar declares. A cached copy is checked the same way before it is used, and one that fails
        is fetched again."""
        dest = env_map.cache_home() / "qbench" / "traces" / sidecar["sha256"]
        if dest.is_file():
            why = unlike(dest, sidecar)
            if why is None:
                return dest
            print(f"{dest}: {why}; fetching it again", file=sys.stderr)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
        source = f"{TRACES}/{sidecar['file']}"
        try:
            self.download(source, part)
            if why := unlike(part, sidecar):
                raise ConfigError(f"{self.url(source)}: {why}; nothing cached")
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
        return dest


class LocalFolder(TraceSource):
    def keys(self, prefix):
        base = Path(self.root)
        folder = base / prefix.rpartition("/")[0]
        if not folder.is_dir():
            return []
        found = (p.relative_to(base).as_posix() for p in folder.rglob("*") if p.is_file())
        return sorted(key for key in found if key.startswith(prefix))

    def read(self, key):
        return (Path(self.root) / key).read_bytes()

    def download(self, key, dest):
        source = Path(self.root) / key
        if not source.is_file():
            raise ConfigError(f"{source}: no such trace file")
        shutil.copyfile(source, dest)


def conflicted(e) -> bool:
    """A conditional write refused: the object exists, or is no longer the version read (412), or another conditional
    write to it is in flight (409)."""
    return e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") in (409, 412)


def absent(e) -> bool:
    return e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404")


class S3Bucket(TraceSource):
    """A bucket root, read and written through boto3 with the standard AWS credential chain and region. boto3 is the
    s3 extra, imported here so a local root and the rest of qbench run without it."""

    def __init__(self, root):
        super().__init__(root)
        self.bucket, _, prefix = root.removeprefix("s3://").partition("/")
        if not self.bucket:
            raise ConfigError(f"trace root {root!r} names no bucket")
        self.prefix = prefix.strip("/")
        try:
            import boto3
            from botocore.exceptions import BotoCoreError, ClientError
        except ModuleNotFoundError:
            raise ConfigError(f"{root}: an s3:// root needs boto3; pip install -e '.[s3]'") from None
        self.client_error, self.sdk_error = ClientError, BotoCoreError
        self.client = boto3.client("s3")

    def key(self, key) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def call(self, op, key, **kwargs):
        """One S3 call on key. A missing key or a refused condition is left to the caller to read; any other error (no
        credentials, an endpoint out of reach, access denied) stops qbench with the bucket named."""
        try:
            return getattr(self.client, op)(Bucket=self.bucket, Key=self.key(key), **kwargs)
        except self.client_error as e:
            if absent(e) or conflicted(e):
                raise
            raise ConfigError(f"{self.url(key)}: {e}") from None
        except self.sdk_error as e:
            raise ConfigError(f"{self.url(key)}: {e}") from None

    def keys(self, prefix):
        cut = len(self.key(""))
        try:
            pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.key(prefix))
            return sorted(o["Key"][cut:] for page in pages for o in page.get("Contents", []))
        except (self.sdk_error, self.client_error) as e:
            raise ConfigError(f"{self.url(prefix)}: {e}") from None

    @contextmanager
    def object_body(self, key, optional=False):
        """Keep SDK failures, including incomplete reads, inside the named object's error boundary."""
        try:
            got = self.call("get_object", key)
        except self.client_error as e:
            if optional and absent(e):
                yield None
                return
            raise ConfigError(f"{self.url(key)}: {e}") from None
        try:
            with closing(got["Body"]):
                yield got
        except (self.sdk_error, self.client_error, OSError) as e:
            raise ConfigError(f"{self.url(key)}: {e}") from None

    def read(self, key):
        with self.object_body(key) as got:
            return got["Body"].read()

    def download(self, key, dest):
        with self.object_body(key) as got, open(dest, "wb") as file:
            shutil.copyfileobj(got["Body"], file, 1 << 20)

    def sha256(self, key) -> str | None:
        """The sha256 of an object's bytes, read through once; None when there is no such object."""
        with self.object_body(key, optional=True) as got:
            if got is None:
                return None
            digest = hashlib.sha256()
            while chunk := got["Body"].read(1 << 20):
                digest.update(chunk)
            return digest.hexdigest()

    def create(self, key, body) -> None:
        """Write a new object; one that is there already, or appears meanwhile, is refused by name (If-None-Match),
        unless it holds these bytes: the SDK retries a PUT whose reply timed out, and the retry meets the first."""
        try:
            self.call("put_object", key, Body=body, IfNoneMatch="*")
        except self.client_error:
            if self.sha256(key) != body_sha256(body):
                raise ConfigError(f"{self.url(key)} already exists; qbench upload never overwrites") from None

    def versioned(self, key) -> tuple[bytes, str] | None:
        """An object's bytes and the ETag that version carries; None when there is no such object."""
        with self.object_body(key, optional=True) as got:
            return (got["Body"].read(), got["ETag"]) if got is not None else None

    def replace(self, key, body, etag) -> bool:
        """Write key over the version etag names (If-Match), or create it when etag is None; False when another writer
        changed it since that version was read."""
        condition = {"IfNoneMatch": "*"} if etag is None else {"IfMatch": etag}
        try:
            self.call("put_object", key, Body=body, **condition)
        except self.client_error:
            # A create retried after its reply timed out meets its own first write.
            return etag is None and self.sha256(key) == body_sha256(body)
        return True


def body_sha256(body) -> str:
    """The sha256 of a PUT's body: bytes, or a file read again from its start."""
    if isinstance(body, bytes | bytearray):
        return hashlib.sha256(body).hexdigest()
    body.seek(0)
    digest = hashlib.sha256()
    while chunk := body.read(1 << 20):
        digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    """qbench fetch: each named trace into the trace cache, its path there printed."""
    ap = argparse.ArgumentParser(prog="qbench fetch", description=__doc__)
    ap.add_argument("traces", nargs="+", metavar="NAME[@SHA256]", help="a trace's name, or name@<8+ hex of its sha256>")
    ap.add_argument(
        "--root", help="s3://<bucket>[/<prefix>] or a local folder holding traces/ (default: $QBENCH_TRACE_ROOT)"
    )
    args = ap.parse_args(argv)
    root = args.root or env_map.read_env(only=("QBENCH_TRACE_ROOT",)).get("workload.trace_root")
    if not root:
        ap.error("name the trace root with --root or QBENCH_TRACE_ROOT")
    try:
        source = TraceSource.from_root(root)
        for spec in args.traces:
            print(source.fetch(source.resolve(spec)))
    except ConfigError as e:
        sys.exit(str(e))
    return 0
