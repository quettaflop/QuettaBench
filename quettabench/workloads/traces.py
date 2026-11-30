"""Named traces: a replay file under a trace root's traces/, found by name or name@sha256 through the sidecar beside it,
and copied once per sha256 into the local trace cache. `qbench fetch` prints that copy's path."""

import argparse
import json
import os
import re
import shutil
import sys
from abc import ABC, abstractmethod
from pathlib import Path

from ..config import env_map
from ..config.schema import ConfigError
from .base import sha256_file

TRACES = "traces"
# Sidecars sit in a folder of their own: the catalog lists every object directly under traces/ as a trace, and only
# those, so they stay out of its trace list.
SIDECARS = f"{TRACES}/.qbench"
CLAIMS = f"{SIDECARS}/claims"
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
    if key.startswith(f"{CLAIMS}/"):
        raise ConfigError(f"sidecar {key} would occupy a reserved trace claim key")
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
    """A local trace root holding traces/<file> and the sidecar
    traces/.qbench/<file>.json that names and describes it. Keys are paths under the root."""

    def __init__(self, root):
        self.root = root

    @staticmethod
    def from_root(root) -> "TraceSource":
        if "://" in root:
            raise ConfigError(f"trace root {root!r}: use a local folder")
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

    def sidecars(self) -> list[dict]:
        out = []
        for key in self.keys(f"{SIDECARS}/"):
            if key.startswith(f"{CLAIMS}/"):
                continue
            try:
                doc = json.loads(self.read(key))
            except ValueError:
                raise ConfigError(f"sidecar {self.url(key)} is not JSON") from None
            out.append(check_sidecar(doc, key))
        return out

    def resolve(self, spec) -> dict:
        """The sidecar spec names: the one live version of a bare name, or the version whose sha256 starts with the
        pinned prefix, whatever its status. None or several is refused, listing the name's versions."""
        name, sha = parse_spec(spec)
        versions = [s for s in self.sidecars() if s["name"] == name]
        hits = [s for s in versions if (s["sha256"].startswith(sha) if sha else s["status"] == "live")]
        if len(hits) == 1:
            return hits[0]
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
        part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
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


def main(argv=None) -> int:
    """qbench fetch: each named trace into the trace cache, its path there printed."""
    ap = argparse.ArgumentParser(prog="qbench fetch", description=__doc__)
    ap.add_argument("traces", nargs="+", metavar="NAME[@SHA256]", help="a trace's name, or name@<8+ hex of its sha256>")
    ap.add_argument("--root", help="a local folder holding traces/ (default: $QBENCH_TRACE_ROOT)")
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
