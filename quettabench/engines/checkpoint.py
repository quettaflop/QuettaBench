"""Which weights a logits run scored, so FIDELITY and BAND only compare runs of one checkpoint."""

import hashlib
import json
import re
from pathlib import Path

import huggingface_hub as hub
from huggingface_hub import errors

from quettabench.workloads.base import sha256_file

# Recorded with scored weights. Change this value when older checks can certify a different checkpoint.
CHECKPOINT_RULE = "checkpoint-allowlist-v1"
# Written by data/truncate_checkpoint.py beside a layer-cut dir: {"parent", "child", "layers"}.
LINEAGE = "qbench-lineage.json"
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


# Top-level metadata in a canonical Transformers directory. New file formats need an explicit review.
AUXILIARY = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "chat_template.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    ".gitattributes",
    ".gitignore",
    "LICENSE",
    "NOTICE",
    "README",
    LINEAGE,
}
INDEX = "model.safetensors.index.json"
FLAT = "model.safetensors"
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}


def hub_cache_dir(hf_home):
    """Hub client cache_dir for hardware.hf_home. An unset HF_HOME uses the client's default."""
    return str(Path(hf_home) / "hub") if hf_home else None


def checkpoint_files(root: Path, layers) -> tuple[set[Path], dict[str, set[str]]]:
    """The files hashed at this layer cut and the tensors declared in each indexed shard."""
    files = {root / "config.json", *root.glob("*.py")}
    index = root / INDEX
    if not index.is_file():
        return files | {root / FLAT}, {}
    data = json.loads(index.read_text())
    mapping = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{INDEX} needs a nonempty weight_map")
    shards: dict[str, set[str]] = {}
    selected = set()
    for tensor, name in mapping.items():
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".safetensors":
            raise ValueError(f"{INDEX} names a noncanonical shard {name!r}")
        shards.setdefault(name, set()).add(tensor)
        layer = LAYER.search(tensor)
        if layers is None or not layer or int(layer.group(1)) < layers:
            selected.add(root / name)
    if not selected:
        raise ValueError("no weights at the requested layer cut")
    if shards.keys() != {FLAT}:
        if (root / FLAT).exists():
            raise ValueError(f"{FLAT} conflicts with {INDEX}")
        files.add(index)
    return files | selected, shards


def hash_files(root, files) -> str:
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + bytes.fromhex(sha256_file(path)))
    return f"sha256:{digest.hexdigest()}"


def local_checkpoint(root, layers=None) -> str | None:
    """Hash the truncation tool's source or output. A partial parent can supply all files for its layer cut."""
    root = Path(root)
    try:
        files, _ = checkpoint_files(root, layers)
        return hash_files(root, files)
    except (OSError, ValueError):
        return None


def check_config_fields(fields):
    """JSON object hook: a nested text or vision config must also use the built-in loaders."""
    for key in ("configuration_files", "auto_map"):
        if key in fields:
            raise ValueError(f"config.json contains {key}")
    if fields.get("transformers_weights") is not None:
        raise ValueError("config.json contains a transformers_weights override")
    return fields


def shard_headers(path: Path | str) -> dict:
    """Read the safetensors header without loading tensor data."""
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        length = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 0 < length <= 100_000_000:
            raise ValueError(f"{path}: invalid safetensors header length")
        raw = stream.read(length)
    if len(raw) != length:
        raise ValueError(f"{path}: truncated safetensors header")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be an object")
    header.pop("__metadata__", None)
    return header


def auxiliary(path):
    return path.name in AUXILIARY or path.suffix in (".py", ".txt", ".md", ".tiktoken")


def check_subdirectory(path, root):
    """Nested download metadata is common. Look for alternate weights, following directory links once."""
    pending = [path]
    visited = set()
    while pending:
        directory = pending.pop()
        resolved = directory.resolve()
        if resolved in visited:
            continue
        visited.add(resolved)
        for entry in directory.iterdir():
            if entry.is_dir():
                pending.append(entry)
            elif entry.suffix.lower() in WEIGHT_SUFFIXES:
                raise ValueError(f"unsupported nested checkpoint file: {entry.relative_to(root)}")


def canonical_files(root: Path, layers) -> set[Path]:
    """Only built-in config and one complete, unambiguous top-level safetensors layout can identify scored weights."""
    config = json.loads((root / "config.json").read_text(), object_hook=check_config_fields)
    if not isinstance(config, dict):
        raise ValueError("config.json must be an object")
    files, shards = checkpoint_files(root, layers)
    present = set()
    for path in root.iterdir():
        if path.name.startswith("consolidated") or path.match("shard-*-model-*-of-*"):
            raise ValueError(f"alternate checkpoint layout: {path.name}")
        if path.is_dir() and path.suffix.lower() not in WEIGHT_SUFFIXES and path.name != INDEX:
            if path.name != "original":
                check_subdirectory(path, root)
            continue
        if not path.is_file():
            raise ValueError(f"checkpoint entry is not a regular file: {path.name}")
        if path.suffix == ".safetensors":
            present.add(path.name)
        elif path.name != INDEX and not auxiliary(path):
            raise ValueError(f"unsupported checkpoint file: {path.name}")
    expected = set(shards) if shards else {FLAT}
    if present != expected:
        raise ValueError(f"missing or unlisted safetensors: {', '.join(sorted(present ^ expected))}")
    for name, tensors in sorted(shards.items()):
        mismatch = shard_headers(root / name).keys() ^ tensors
        if mismatch:
            raise ValueError(f"{name}: tensor {min(mismatch)!r} disagrees with {INDEX}")
    return files


def cached_checkpoint_dir(model, revision, cache_dir) -> Path:
    """Require the complete file inventory at the immutable Hub commit. Every lookup is local."""
    tree_reader = getattr(hub, "get_cached_repo_tree", None)
    if tree_reader is None:
        raise ValueError("the installed Hub client cannot verify a cached repository tree")
    config = hub.try_to_load_from_cache(model, "config.json", revision=revision, cache_dir=cache_dir)
    if not isinstance(config, str):
        raise ValueError("incomplete Hub snapshot: missing config.json")
    root = Path(config).parent
    # Hub 1.30 assumes a mapping at these positions even when its on-disk inventory is malformed.
    inventory = root.parent.parent / "trees" / f"{revision}.json"
    if inventory.is_file():
        listing = json.loads(inventory.read_text())
        entries = listing.get("files") if isinstance(listing, dict) else None
        invalid_tree = "invalid cached repository tree for the pinned Hub commit"
        if not isinstance(entries, dict):
            raise ValueError(invalid_tree)
        for entry in entries.values():
            if not isinstance(entry, dict) or type(entry.get("size")) is not int:
                raise ValueError(invalid_tree)
            blob_id, xet_hash = entry.get("blob_id"), entry.get("xet_hash")
            if not isinstance(blob_id, str) or (xet_hash is not None and not isinstance(xet_hash, str)):
                raise ValueError(invalid_tree)
    try:
        tree = tree_reader(model, revision=revision, cache_dir=cache_dir)
    except errors.CachedRepoTreeNotFoundError as exc:
        raise ValueError("no cached repository tree for the pinned Hub commit") from exc
    expected = {entry.path: entry.size for entry in tree}
    cached = {path.relative_to(root).as_posix(): path.stat().st_size for path in root.rglob("*") if path.is_file()}
    if cached != expected:
        raise ValueError("incomplete Hub snapshot or files differ from the pinned repository tree")
    return root


def scored_checkpoint(model, layers, *, revision=None, cache_dir=None) -> tuple[str | None, str | None]:
    """Attest the canonical layout, or give the reason compare must withhold."""
    try:
        root = Path(model) if revision is None else cached_checkpoint_dir(model, revision, cache_dir)
        files = canonical_files(root, layers)
        return (hash_files(root, files) if revision is None else f"hub:{model}@{revision}"), None
    except (OSError, ValueError) as exc:
        return None, str(exc)


def read_lineage(root, child) -> dict | None:
    """root's lineage, only when it was written for the bytes that hash to child."""
    if not child:
        return None
    try:
        data = json.loads((Path(root) / LINEAGE).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("child") == child else None
