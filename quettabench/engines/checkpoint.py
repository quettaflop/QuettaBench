"""Which weights a logits run scored, so FIDELITY and BAND only compare runs of one checkpoint."""

import contextlib
import hashlib
import json
import os
import re
import time
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import huggingface_hub as hub
from huggingface_hub import constants, errors
from huggingface_hub.file_download import repo_folder_name

from quettabench.config import env_map

# Recorded with scored weights. Change this value when older checks can certify a different checkpoint.
CHECKPOINT_RULE = "checkpoint-allowlist-v2"
# Written by data/truncate_checkpoint.py beside a layer-cut dir: {"parent", "child", "layers"}.
LINEAGE = "qbench-lineage.json"
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


# Top-level metadata in a canonical Transformers directory. New file formats need an explicit review.
AUXILIARY = {
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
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
    "tiktoken.model",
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
    quant = root / "hf_quant_config.json"
    if quant.is_file():
        files.add(quant)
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


# Cache only large files, outside the model directory. Inode and ctime invalidate same-size replacements and rewrites.
CACHE_MIN_BYTES = 1 << 20


# A file changed this recently may change again within one timestamp tick, which the cache key cannot see.
RACY_NS = 2_000_000_000


def file_digests(path):
    stat = path.stat()
    key = [str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    cache = None
    if stat.st_size >= CACHE_MIN_BYTES:
        name = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        cache = env_map.cache_home() / "qbench" / "checkpoint-digests" / name
        try:
            values = cache.read_text().split()
            if len(values) == 2 and re.fullmatch("[0-9a-f]{64}", values[0]) and re.fullmatch("[0-9a-f]{40}", values[1]):
                return values[0], values[1]
        except OSError:
            pass
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {stat.st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
            git.update(chunk)
        final = os.fstat(f.fileno())
    if (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_size) != (
        final.st_dev,
        final.st_ino,
        final.st_ctime_ns,
        final.st_size,
    ) or not os.path.samestat(final, path.stat()):
        raise ValueError(f"{path} changed while hashing")
    result = sha.hexdigest(), git.hexdigest()
    if time.time_ns() - max(final.st_mtime_ns, final.st_ctime_ns) < RACY_NS:
        cache = None
    if cache is not None:
        tmp = None
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=cache.parent, delete=False) as out:
                tmp = Path(out.name)
                out.write(" ".join(result))
            tmp.replace(cache)
        except OSError:
            pass  # A read-only or full cache only makes the next attestation slower.
        finally:
            if tmp is not None:
                with contextlib.suppress(OSError):
                    tmp.unlink(missing_ok=True)
    return result


def hash_files(root, files) -> str:
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + bytes.fromhex(file_digests(path)[0]))
    return f"sha256:{digest.hexdigest()}"


def local_checkpoint(root, layers=None) -> str | None:
    """Hash the truncation tool's source or output. A partial parent can supply all files for its layer cut."""
    root = Path(root)
    try:
        files, _ = checkpoint_files(root, layers)
        return hash_files(root, files)
    except (OSError, ValueError):
        return None


# The repo's truncate_checkpoint tool retains the model classes from this source revision.
# moonshotai/Kimi-K3 f831ab66814297da540d832a5235f8e904f29d06
KIMI_LOADERS = {
    "kimi_k3": {
        "AutoConfig": "configuration_kimi_k3.KimiK3Config",
        "AutoModel": "modeling_kimi_k3.KimiK3ForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_kimi_k3.KimiK3ForConditionalGeneration",
    },
    "kimi_linear": {
        "AutoConfig": "configuration_kimi_k3.KimiLinearConfig",
        "AutoModel": "modeling_kimi_linear.KimiLinearModel",
        "AutoModelForCausalLM": "modeling_kimi_linear.KimiLinearForCausalLM",
    },
}
KIMI_CODE = {
    "configuration_kimi_k3.py": "735eb9ebe593e17d231e08e1df7f7be9b5ee0e079f511aa201f9572077b416ae",
    "modeling_kimi_k3.py": "b9171c96726eda55234c92ac8dfae7e24c512fda68968ae8f2c3782b42665ea2",
    "modeling_kimi_linear.py": "9e3564c70ac21854ce5a090cc946c5dc76b70d1050ef50840449181a20fff44a",
}


def check_config_fields(fields, root):
    """Object hook applied to the top-level config and every nested config."""
    if "configuration_files" in fields:
        raise ValueError("config.json contains configuration_files")
    if fields.get("transformers_weights") is not None:
        raise ValueError("config.json contains a transformers_weights override")
    if "auto_map" in fields:
        model = fields.get("model_type")
        if not isinstance(model, str) or model not in KIMI_LOADERS or fields["auto_map"] != KIMI_LOADERS[model]:
            raise ValueError("unsupported config.json auto_map")
        for name, digest in KIMI_CODE.items():
            if file_digests(root / name)[0] != digest:
                raise ValueError(f"{name} differs from the attested Kimi loader")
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
    """Require a known loader and an unambiguous index containing all weights needed for this cut."""
    config = json.loads((root / "config.json").read_text(), object_hook=partial(check_config_fields, root=root))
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
    required = {path.name for path in files if path.suffix == ".safetensors"}
    mismatch = (required - present) | (present - expected)
    if mismatch:
        raise ValueError(f"missing or unlisted safetensors: {', '.join(sorted(mismatch))}")
    for name in sorted(present & shards.keys()):
        mismatch = shard_headers(root / name).keys() ^ shards[name]
        if mismatch:
            raise ValueError(f"{name}: tensor {min(mismatch)!r} disagrees with {INDEX}")
    return files


def snapshot_path(model, revision, cache_dir):
    """The local path both scoring loaders receive, including when a download is incomplete."""
    return (
        Path(cache_dir or constants.HF_HUB_CACHE).expanduser().resolve()
        / repo_folder_name(repo_id=model, repo_type="model")
        / "snapshots"
        / revision
    )


def verify_blob(path, entry):
    sha, git = file_digests(path)
    if entry.blob_id in (sha, git):
        return
    # Hub LFS/Xet tree entries carry the Git object ID of the conventional LFS pointer.
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {entry.size}\n".encode()
    oid = hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer, usedforsecurity=False).hexdigest()
    if oid != entry.blob_id:
        raise ValueError(f"Hub blob differs from pinned tree: {entry.path}")


def cached_checkpoint_dir(model, revision, cache_dir) -> Path:
    """Require the complete file inventory at the immutable Hub commit. Every lookup is local."""
    tree_reader = getattr(hub, "get_cached_repo_tree", None)
    if tree_reader is None:
        raise ValueError("the installed Hub client cannot verify a cached repository tree")
    config = hub.try_to_load_from_cache(model, "config.json", revision=revision, cache_dir=cache_dir)
    if not isinstance(config, str):
        raise ValueError("incomplete Hub snapshot: missing config.json")
    root = snapshot_path(model, revision, cache_dir)
    if Path(config).parent.resolve() != root:
        raise ValueError("Hub cache resolved a different snapshot than the scoring loader")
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
    for entry in tree:
        verify_blob(root / entry.path, entry)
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
