#!/usr/bin/env python3
"""Pull the gitignored trajectory datasets into data/ (`just fetch`): the AgentX corpus from Hugging Face, the rest
from R2. A file whose sha256 differs from data/MANIFEST.json fails the fetch."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

PROFILE = os.environ.get("AWS_PROFILE", "r2")
ENDPOINT = os.environ.get("R2_ENDPOINT", "")
BUCKET = os.environ.get("R2_BUCKET", "quettabench-prod")
PREFIX = os.environ.get("R2_WORKLOADS_PREFIX", "campaign-2026-10/workloads")
DEST = Path(__file__).resolve().parent
MANIFEST = DEST / "MANIFEST.json"

# Used as fetched; RUNS are raw runs that build_trajectories.py turns into replay files.
DATASETS = ["coding_agent_prompts.jsonl"]
TRACES = ["dr9k-v4flash.jsonl", "dsqa-v4flash.jsonl"]
# Public files, downloaded as published with no credentials: name in data/ -> URL.
HF_FILES = {
    "agentx_062126.jsonl": "https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/main/traces.jsonl",
    "agentx_062126_256k.jsonl": (
        "https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/main/traces.jsonl"
    ),
}
# Directory under the workloads prefix -> directory in data/raw/.
RUNS = {
    "sources/swebench-verified_qwen38-flash-next_native_2026-09-10/qwen_native_c8": "swebench_native_c8",
    "sources/terminalbench-2-1_qwen38-flash-next_2026-08-27/jobs": "terminalbench_jobs",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest() -> dict:
    return json.loads(MANIFEST.read_text())["files"]


def verify(path: Path, expected: str) -> None:
    """Delete a fetched file and stop when its sha256 is not the manifest's."""
    got = sha256_of(path)
    if got != expected:
        path.unlink()
        sys.exit(f"{path.name}: sha256 {got} is not the manifest's {expected}; removed")


def aws_s3(*args: str) -> None:
    subprocess.run(
        ["aws", "--profile", PROFILE, "--endpoint-url", ENDPOINT, "s3", *args],
        check=True,
    )


def hf_download(name: str, expected: str) -> None:
    """Download one public file unless data/ already holds it with the manifest's sha256."""
    path = DEST / name
    if path.exists() and sha256_of(path) == expected:
        return
    with urllib.request.urlopen(HF_FILES[name]) as resp, path.open("wb") as f:
        shutil.copyfileobj(resp, f, 1 << 20)
    verify(path, expected)


def check() -> None:
    for name, entry in manifest().items():
        if not (DEST / name).exists():
            sys.exit(f"{name}: not in {DEST}; run just fetch")
        verify(DEST / name, entry["sha256"])
    print(f"every file in {MANIFEST.name} is in {DEST} with its sha256")


def main() -> None:
    if sys.argv[1:] == ["--check"]:
        check()
        return
    files = manifest()
    for name in HF_FILES:
        hf_download(name, files[name]["sha256"])
    if not ENDPOINT:
        sys.exit("R2_ENDPOINT is unset; run this as just fetch")
    for name in DATASETS + TRACES:
        aws_s3("cp", f"s3://{BUCKET}/{PREFIX}/{name}", str(DEST / name))
        verify(DEST / name, files[name]["sha256"])
    # A recorded run is many files; the sha256 of what it builds, checked by --check, covers them.
    for key, name in RUNS.items():
        aws_s3("sync", f"s3://{BUCKET}/{PREFIX}/{key}", str(DEST / "raw" / name))
    print(f"datasets in {DEST}, every sha256 as in {MANIFEST.name}; recorded runs in {DEST / 'raw'}")


if __name__ == "__main__":
    main()
