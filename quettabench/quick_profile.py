"""Report one native TP1 GEMM cell alongside the selected model configuration."""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from quettabench.config import loader
from quettabench.probes.base import run_id

SHAPE = {"M": 1, "N": 4096, "K": 4096}
SHAPE_NOTE = "The shape does not depend on the model."


def read_cell(path, label):
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise ValueError("expected exactly one native GEMM row")
    row = json.loads(lines[0])
    key = row["key"]
    value = row["value"]
    if (
        row["probe"] != "gemm"
        or not isinstance(row["table"], str)
        or row["table"].encode("utf-8", "surrogateescape") != f"gemm/{label}.csv".encode("utf-8", "surrogateescape")
        or row["timing"] != "eager"
        or key != SHAPE
        or any(type(n) is not int for n in key.values())
        or type(value["dtype_bytes"]) is not int
        or value["dtype_bytes"] != 2
    ):
        raise ValueError("native row differs from the requested BF16 eager cell")
    latency = value["latency_us"]
    if type(latency) not in (float, int) or not math.isfinite(latency) or latency <= 0:
        raise ValueError("invalid native latency_us")
    return {
        "latency_us": latency,
        "timing": row["timing"],
        "physical_device": None,
        "clock": None,
        "operation_dtype": None,
    }


def native_cell(directory, label):
    stamp = run_id(datetime.now(timezone.utc))
    raw = directory / "native"
    record = raw / "gemm" / stamp
    argv = [sys.executable, "-m", "quettabench.probes.gemm", f"--gpu-label={label}"]
    argv += ["--out", str(raw), "--run-id", stamp]
    argv += ["--dtype", "bf16", "--pairs", "4096:4096", "--m-axis", "1"]
    try:
        with (directory / "probe.log").open("w") as log:
            proc = subprocess.run(argv, cwd=Path(__file__).resolve().parents[1], stdout=log, stderr=subprocess.STDOUT)
    except OSError as exc:
        return "unavailable", f"could not start the native probe: {exc}", None
    try:
        status = json.loads((record / "run.json").read_text(encoding="utf-8"))["run_status"]
        if not isinstance(status, dict):
            raise ValueError("invalid native run status")
        if proc.returncode != 0 or status["status"] != "ok":
            reason = status.get("reason")
            if (
                proc.returncode > 0
                and isinstance(reason, str)
                and reason.startswith("SystemExit: gemm runs on cuda, rocm, cpu, not ")
            ):
                return "unsupported", reason, None
            return "unavailable", f"native probe exit {proc.returncode}, status {status['status']}; see probe.log", None
        return "ok", None, read_cell(record / "rows.jsonl", label)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        return "unavailable", f"invalid native evidence (exit {proc.returncode}): {exc}", None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qbench quick-profile", description=__doc__)
    parser.add_argument("--model", required=True, help="model key under configs/models or path to a model YAML")
    parser.add_argument("--gpu-label", required=True, help="operator label for the native probe")
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args(argv)
    label = args.gpu_label
    if not label.strip() or label in (".", "..") or Path(label).name != label or args.tp < 1:
        parser.error("provide a filename-safe GPU label and a positive tensor parallel size")
    root = Path("quick-profile-results")
    try:
        model, dtype = loader.model_metadata(args.model)
        display_label = label.encode("utf-8", "surrogateescape").decode("utf-8")
        for value in (model, dtype or ""):
            value.encode("utf-8")
        target = root.resolve()
        exports = (Path("results"), Path(__file__).resolve().parents[1] / "results")
        if (
            root.is_symlink()
            or any(parent.name == "results" for parent in target.parents)
            or any(target.is_relative_to(path.resolve(strict=path.is_symlink())) for path in exports)
        ):
            raise ValueError(f"{root} must be a dedicated output directory")
        root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="run-", dir=root)).resolve()
    except (OSError, RuntimeError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.tp == 1:
        status, reason, measurement = native_cell(directory, label)
    else:
        status, reason, measurement = "unsupported", "quick-profile supports TP1 only", None
    report = {
        "status": status,
        "reason": reason,
        "model": model,
        "configured_dtype": dtype,
        "gpu_label": display_label,
        "tp": args.tp,
        "requested_dtype": "bf16",
        "shape": SHAPE,
        "shape_note": SHAPE_NOTE,
        "measurement": measurement,
    }
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Quick profile",
        f"Model: {model}. Configured dtype: {dtype or 'unknown'}. Operator GPU label: {display_label}.",
        f"Synthetic BF16 GEMM, M=1, N=4096, K=4096. {SHAPE_NOTE}",
    ]
    if measurement is None:
        lines.append(f"{status}: {reason}")
    else:
        lines.append(
            f"Native {measurement['timing']} timing: {measurement['latency_us']} µs. "
            "Physical device, operation dtype and clock source are unknown."
        )
    (directory / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    if reason:
        print(f"{status}: {reason}", file=sys.stderr)
    print(directory / "report.json")
    return 0 if measurement is not None else 1
