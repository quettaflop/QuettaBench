"""The public wrapper reports only the raw cell produced by its own native probe."""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest

from quettabench import cli
from quettabench.export import quettasim
from quettabench.probes.base import record_dir

CELL = {"M": 1, "N": 4096, "K": 4096}
ROW = {
    "probe": "gemm",
    "table": "gemm/H200.csv",
    "key": CELL,
    "value": {"dtype_bytes": 2, "latency_us": 125},
    "timing": "eager",
}
DISCLOSURE = "The shape does not depend on the model."


@pytest.fixture
def practice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def run(*, rows=(ROW,), status="ok", reason=None, code=0, model="llama31_8b", tp=1, label="H200"):
        def probe(argv, **kwargs):
            calls.append(argv)
            assert argv[:3] == [sys.executable, "-m", "quettabench.probes.gemm"]
            assert "env" not in kwargs and "--graph" not in argv and "--ncu" not in argv
            for flag, value in (("--pairs", "4096:4096"), ("--m-axis", "1"), ("--dtype", "bf16")):
                assert argv[argv.index(flag) + 1] == value
            root = Path(argv[argv.index("--out") + 1])
            assert tmp_path / "quick-profile-results" in root.resolve().parents
            try:
                dest = record_dir("gemm", argv[3:])
            except SystemExit as exc:
                return subprocess.CompletedProcess(argv, exc.code)
            assert dest == root / "gemm" / argv[argv.index("--run-id") + 1]
            dest.mkdir(parents=True)
            (dest / "run.json").write_text(
                json.dumps({"summary": {"probe": "gemm"}, "run_status": {"status": status, "reason": reason}})
            )
            if rows is not None:
                raw = rows if isinstance(rows, str) else "".join(json.dumps(r) + "\n" for r in rows)
                (dest / "rows.jsonl").write_text(raw)
            return subprocess.CompletedProcess(argv, code)

        monkeypatch.setattr(subprocess, "run", probe)

        def reports():
            return set(Path("quick-profile-results").glob("*/report.json"))

        before = reports()
        exit_code = cli.main(["quick-profile", "--model", str(model), f"--gpu-label={label}", "--tp", str(tp)])
        (path,) = reports() - before
        return exit_code, json.loads(path.read_text()), path.with_suffix(".md").read_text()

    return run, calls


def test_native_cell(practice, monkeypatch):
    write = Path.write_text
    monkeypatch.setattr(Path, "write_text", lambda path, text, encoding=None: write(path, text, encoding or "ascii"))
    run, calls = practice
    models = Path(__file__).resolve().parents[2] / "configs/models"
    for config, name, dtype in (
        ("llama31_8b", "Llama-3.1-8B-Instruct", "float16"),
        (models / "deepseek_v41_flash.yaml", "DeepSeek-V4.1-Flash", "auto"),
    ):
        code, report, md = run(model=config)
        assert code == 0 and report["measurement"]["latency_us"] == ROW["value"]["latency_us"]
        assert report["shape"] == CELL and report["measurement"]["timing"] == ROW["timing"]
        assert report["requested_dtype"] == "bf16" and report["shape_note"] == DISCLOSURE
        assert report["model"] == name and report["configured_dtype"] == dtype
        assert all(text in md for text in (name, dtype, DISCLOSURE, "M=1, N=4096, K=4096", "BF16", "eager", "125 µs"))
    assert len(calls) == 2


def _write_locale_row():
    args = sys.argv[1:]
    label = args[0].removeprefix("--gpu-label=")
    dest = record_dir("gemm", args)
    dest.mkdir(parents=True)
    (dest / "run.json").write_text(json.dumps({"run_status": {"status": "ok"}}))
    row = dict(ROW, table=f"gemm/{label}.csv", value={"dtype_bytes": 2, "latency_us": 77.625})
    (dest / "rows.jsonl").write_text(json.dumps(row) + "\n")


def _run_locale_profile():
    native_run = subprocess.run

    def probe(argv, **kwargs):
        assert argv[:3] == [sys.executable, "-m", "quettabench.probes.gemm"]
        fixture = "from tests.contracts.test_quick_profile import _write_locale_row; _write_locale_row()"
        return native_run([argv[0], "-c", fixture, *argv[3:]], **kwargs)

    with patch.object(subprocess, "run", probe):
        return cli.main(sys.argv[1:])


@pytest.mark.parametrize("utf8", [0, 1])
def test_raw_provenance(tmp_path, utf8):
    parent = (
        "from tests.contracts.test_quick_profile import _run_locale_profile; raise SystemExit(_run_locale_profile())"
    )
    env = dict(
        os.environ,
        LC_ALL="C",
        PYTHONUTF8=str(1 - utf8),
        PYTHONCOERCECLOCALE="0",
        CUDA_VISIBLE_DEVICES="3,2",
        ROCR_VISIBLE_DEVICES="1,0",
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
    )
    argv = [sys.executable, "-X", f"utf8={utf8}", "-c", parent, "quick-profile", "--model", "llama31_8b"]
    result = subprocess.run([*argv, "--gpu-label", "Hé200".encode()], cwd=tmp_path, env=env, capture_output=True)
    assert result.returncode == 0, result.stderr
    (path,) = tmp_path.glob("quick-profile-results/*/report.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    md = path.with_suffix(".md").read_text(encoding="utf-8")
    assert report["gpu_label"] == "Hé200" and "Operator GPU label: Hé200" in md
    assert report["measurement"]["latency_us"] == 77.625 and "77.625 µs" in md
    assert "Physical device, operation dtype and clock source are unknown" in md
    measurement = report["measurement"]
    assert all(measurement[key] is None for key in ("physical_device", "operation_dtype", "clock"))


def test_model_context_only(practice, tmp_path):
    config = tmp_path / "quant.yaml"
    config.write_text("name: Llama-3.1-8B-Instruct\ndtype: float16\nquant: fp8\nattention: hybrid\n")
    code, report, _ = practice[0](model=config)
    assert code == 0 and report["configured_dtype"] == "float16" and report["shape"] == CELL
    assert all(key not in report for key in ("time_per_layer", "time_per_step", "attention_backend"))


def test_external_dependencies_absent(practice, monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setenv("HF_HOME", str(tmp_path / "conflicting-cache"))
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **kw: pytest.fail("raw GEMM resolved a checkpoint")
    )
    config = tmp_path / "model.yaml"
    config.write_text(f"name: {tmp_path}\n")
    code, first, _ = practice[0](model=config)
    (tmp_path / "config.json").symlink_to(tmp_path / "missing-checkpoint-config")
    second, report, _ = practice[0](model=config)
    assert code == second == 0 and report == first and report["measurement"]["latency_us"] == 125


def test_evidence_is_current(practice, tmp_path):
    stale = seed_export(tmp_path / "results")
    wrong = dict(ROW, key={**CELL, "K": 1024})
    invalid = [None, [], "[" * 10000 + "]" * 10000, [wrong], [ROW, ROW], [{}], [dict(ROW, timing="graph_replay")]]
    for width, us in [(1, 125), (2, 0), (2, -1), (2, float("nan")), (2, float("inf"))]:
        invalid.append([dict(ROW, value={"dtype_bytes": width, "latency_us": us})])
    assert practice[0]()[0] == 0
    for rows in invalid:
        code, report, md = practice[0](rows=rows)
        assert code != 0 and report["status"] == "unavailable" and report["measurement"] is None
        assert "unavailable" in md and "µs" not in md
    assert stale.read_text() == json.dumps(ROW) + "\n"


def seed_export(root):
    record = root / "probes/H200/gemm/previous"
    record.mkdir(parents=True)
    (record / "run.json").write_text(
        json.dumps({"config": {"mode": {"mode": "probe", "probe": "gemm"}}, "run_status": {"status": "ok"}})
    )
    rows = record / "rows.jsonl"
    rows.write_text(json.dumps(ROW) + "\n")
    return rows


def test_exit_and_output_ownership(practice):
    run, _ = practice
    seed_export(Path("results"))
    root = Path("results").resolve()
    selections = quettasim.found([root])
    assert selections and run()[0] == 0
    saved = {p: p.read_bytes() for p in Path("quick-profile-results").glob("*/report.*")}
    assert len(saved) == 2 and run()[0] == 0
    for code, status in [(1, "ok"), (-9, "ok"), (0, "failed")]:
        result, report, md = run(code=code, status=status)
        assert result != 0 and report["measurement"] is None and report["status"] == "unavailable"
        assert "unavailable:" in md and str(ROW["value"]["latency_us"]) not in md
    assert all(p.read_bytes() == data for p, data in saved.items())
    quettasim.run_dirs.cache_clear()
    assert quettasim.found([root]) == selections


@pytest.mark.parametrize("case", ("same", "loop", "checkout", "denied"))
def test_output_alias(practice, tmp_path, monkeypatch, case):
    private = tmp_path / "quick-profile-results"
    stale = seed_export(private)
    alias = tmp_path / "results"
    day = tmp_path / "store" / "day1"
    day.mkdir(parents=True)
    alias.symlink_to({"same": private, "loop": alias, "checkout": day.parent, "denied": day}[case])
    if case == "checkout":
        probe = import_module(cli.SUBCOMMANDS["quick-profile"])
        monkeypatch.setattr(probe, "__file__", str(tmp_path / "quettabench/quick_profile.py"))
        monkeypatch.chdir(day)
    if case == "denied":
        day.parent.chmod(0)
    try:
        with pytest.raises(SystemExit) as exc:
            practice[0]()
        assert exc.value.code == 2 and not practice[1] and stale.is_file()
    finally:
        day.parent.chmod(0o700)


def test_slice_boundaries(practice, tmp_path):
    run, calls = practice
    _, report, _ = run(tp=2)
    assert report["status"] == "unsupported" and report["measurement"] is None and not calls
    _, report, _ = run(status="failed", code=1, reason="SystemExit: gemm runs on cuda, rocm, cpu, not neuron")
    assert report["status"] == "unsupported" and report["measurement"] is None
    code, report, _ = run(status="failed", code=-9, reason="SystemExit: gemm runs on cuda, rocm, cpu, not neuron")
    assert code != 0 and report["status"] == "unavailable"
    for model, label in ((tmp_path / "missing.yaml", "H200"), ("llama31_8b", "../escape")):
        with pytest.raises(SystemExit) as exc:
            run(model=model, label=label)
        assert exc.value.code == 2 and len(calls) == 2


def test_invalid_model_fields(practice, tmp_path):
    run, _ = practice
    invalid_fields = ("compare: false", "provenance: []", "tp: [1, 2]", "verified: 3")
    invalid_yaml = ("quant: !!timestamp invalid", 'quant: !!int ""', "quettaserve: [crate]", "quettaserve: {crate: []}")
    invalid_strings = (r'name: "cell\uD800"', "dtype: null", "dtype: [fp16]", "quant: [fp8]", "kv_cache_dtype: [fp8]")
    path = tmp_path / "bad.yaml"
    for invalid in (*invalid_fields, *invalid_strings, *invalid_yaml):
        path.write_text(f"name: test\n{invalid}\n")
        with pytest.raises(SystemExit) as bad:
            run(model=path)
        assert bad.value.code == 2 and not practice[1] and not Path("quick-profile-results").exists()
