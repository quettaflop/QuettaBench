"""Every quettabench module imports on its own; the package never imports data/."""

import ast
import os
import pkgutil
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import quettabench
from tests.contracts import helpers

ROOT = Path(__file__).resolve().parents[2]
STUBS = ROOT / "tests" / "_stubs"
MODULES = sorted(
    m.name for m in pkgutil.walk_packages(quettabench.__path__, "quettabench.") if not m.name.endswith(".__main__")
)
# GPU-only or external packages the CPU suite lacks, and boto3, the s3 extra; any other missing module is a bug.
OPTIONAL_PACKAGES = {"torch", "vllm", "triton", "fla", "safetensors", "engine", "boto3", "botocore"}


def fresh_import(code):
    env = {**os.environ, "PYTHONPATH": str(STUBS)}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)


def test_profiling_then_profiler_imports():
    proc = fresh_import("import quettabench.profiling.engine_side; import quettabench.profiler")
    assert proc.returncode == 0, proc.stderr


NO_S3_SDK = "import sys; sys.modules.update(boto3=None, botocore=None); "


def test_qbench_and_a_local_fetch_run_without_boto3(tmp_path):
    """boto3 is the s3 extra: the command starts and a local trace root fetches without it; an s3:// root says how
    to install it."""
    sidecar = helpers.publish_trace(tmp_path / "store", "t", [{"prompt_len": 8, "output_length": 2}], "jsonl")
    cached = tmp_path / "cache" / "qbench" / "traces" / sidecar["sha256"]
    code = (
        NO_S3_SDK + "from quettabench import cli, upload; "
        "assert cli.main(['fetch', 't', '--root', sys.argv[1]]) == 0; "
        "cli.main(['fetch', 't', '--root', 's3://bucket'])"
    )
    env = {**os.environ, "PYTHONPATH": str(STUBS), "XDG_CACHE_HOME": str(tmp_path / "cache")}
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "store")], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert proc.stdout.strip() == str(cached), proc.stderr
    assert proc.returncode == 1 and "an s3:// root needs boto3; pip install -e '.[s3]'" in proc.stderr, proc.stderr
    help_proc = fresh_import(NO_S3_SDK + "from quettabench import cli; cli.main(['--help'])")
    assert help_proc.returncode == 0 and "upload" in help_proc.stdout, help_proc.stderr


def test_every_module_imports_alone():
    with ThreadPoolExecutor(max_workers=8) as pool:
        procs = dict(zip(MODULES, pool.map(lambda m: fresh_import(f"import {m}"), MODULES)))
    failures, skipped = [], []
    for name, proc in procs.items():
        if proc.returncode == 0:
            continue
        last = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ""
        missing = re.match(r"ModuleNotFoundError: No module named '([^']+)'", last)
        if missing and missing[1].split(".")[0] in OPTIONAL_PACKAGES:
            skipped.append(name)
        else:
            failures.append(f"{name}: {last}")
    assert not failures, failures
    if len(skipped) == len(MODULES):
        pytest.skip("no module importable here")


PACKAGE = Path(__file__).resolve().parents[2] / "quettabench"


def imported_modules(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


def test_package_never_imports_data():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for module in imported_modules(tree):
            if module.split(".")[0] == "data":
                offenders.append(f"{path.relative_to(PACKAGE.parent)}: {module}")
    assert not offenders, offenders
