"""Every quettabench module imports on its own; the package never imports data/; every torch call it makes takes
only arguments PyTorch documents."""

import ast
import functools
import importlib.util
import inspect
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
OPTIONAL_PACKAGES = {
    "torch",
    "vllm",
    "triton",
    "fla",
    "safetensors",
    "engine",
    "boto3",
    "botocore",
    "cv2",
    "mediapipe",
    "streameval",
}


def fresh_import(code):
    env = {**os.environ, "PYTHONPATH": str(STUBS)}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)


def test_profiling_then_profiler_imports():
    proc = fresh_import("import quettabench.profiling.engine_side; import quettabench.profiler")
    assert proc.returncode == 0, proc.stderr


NO_S3_SDK = "import sys; sys.modules.update(boto3=None, botocore=None); "


def test_boto3_is_optional(tmp_path):
    """qbench and a local fetch run without the s3 extra; an s3:// root says it needs boto3."""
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
    assert proc.returncode == 1 and "needs boto3" in proc.stderr, proc.stderr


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


TORCH_STUB = STUBS / "torch" / "__init__.py"


@functools.cache
def torch_stub():
    """tests/_stubs/torch under a name of its own, so it can sit beside a fake torch in sys.modules."""
    spec = importlib.util.spec_from_file_location("torch_signatures", TORCH_STUB)
    stub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stub)
    return stub


def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None


def torch_programs(tree):
    """The python -c programs a module builds that import torch, each f-string field read as 0."""
    pieces = {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in node.values}
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = "".join(part.value if isinstance(part, ast.Constant) else "0" for part in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in pieces:
            text = node.value
        else:
            continue
        if text.startswith("import torch"):
            yield node.lineno, ast.parse(text)


def torch_names(tree):
    """The names a module binds to torch or to a torch submodule, as torch spells them."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "torch":
                    names[alias.asname or "torch"] = alias.name if alias.asname else "torch"
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "torch":
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def tree_calls(tree):
    """(line, torch name, positional count, keyword names) of each torch call in tree, imported names included."""
    names = torch_names(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        head, _, rest = (dotted(node.func) or "").partition(".")
        if head in names:
            name = f"{names[head]}.{rest}" if rest else names[head]
            yield node.lineno, name, len(node.args), tuple(k.arg for k in node.keywords if k.arg)


@functools.cache
def torch_calls():
    """Every torch call quettabench makes, itself or in a python -c program it starts, with where it is."""
    calls = []
    for path in sorted(PACKAGE.rglob("*.py")):
        module = ast.parse(path.read_text(), filename=str(path))
        where = path.relative_to(PACKAGE.parent)
        for line, tree in ((None, module), *torch_programs(module)):
            for lineno, name, positional, keywords in tree_calls(tree):
                at = f"{where}:{lineno}" if line is None else f"{where}:{line} (python -c)"
                calls.append((at, name, positional, keywords))
    return tuple(calls)


def documented(name):
    """The stub's function or class for a torch name; None when the stub has no signature for it."""
    return functools.reduce(lambda obj, part: getattr(obj, part, None), name.split(".")[1:], torch_stub())


def refusal(target, positional, keywords):
    """Why no documented form of target (each of a stub function's overloads) takes the call, or None."""
    errors = []
    for form in getattr(target, "overloads", (target,)):
        try:
            inspect.signature(form).bind(*range(positional), **dict.fromkeys(keywords))
            return None
        except TypeError as e:
            errors.append(str(e))
    return "; ".join(errors)


def test_every_torch_call_takes_only_arguments_torch_documents():
    """A CPU test runs a mock torch that takes any argument; real torch refuses one its signature lacks, on the GPU."""
    calls, refused = torch_calls(), []
    for where, name, positional, keywords in calls:
        target = documented(name)
        if not callable(target):
            refused.append(f"{where}: {name} has no documented signature in tests/_stubs/torch")
            continue
        if why := refusal(target, positional, keywords):
            refused.append(f"{where}: {name}: {why}")
    assert {"torch.softmax", "torch.cuda.Event", "torch.distributed.all_reduce"} <= {name for _, name, *_ in calls}
    assert not refused, refused
