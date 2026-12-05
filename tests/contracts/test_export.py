"""export/quettasim.py: builders, kernel tables merge and manifests."""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import errno
import gzip
import io
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pytest

from quettabench.export import quettasim
from quettabench.export.quettasim import (
    OUT_FIELDS,
    build_decode_grid,
    export,
    main,
    run_serving_decode_grid,
)
from quettabench.metrics.summary import summarize_cell
from quettabench.probes import serving_decode_grid as _client
from quettabench.probes.base import ProbeRow, add_output_args, emit, out_root, run_id, run_recorded


def write_leg(path: Path, scale: float) -> None:
    """A stage-split leg whose prefill span costs scale * 0.02 ms per new token."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["new", "cached", "prefill_span_ms", "ttft_ms"])
        for new in (8, 128, 512, 1024, 2048):
            for cached in (0, 2000, 8000, 16000):
                span = scale * (5 + 0.02 * new + 0.004 * cached)
                w.writerow([new, cached, span, span + 2])


def stage_split_run(root: Path, run_id: str, finished: str, status: str, scale: float, **provenance) -> Path:
    run = root / "H100" / "serving_stage_split" / run_id
    write_leg(run / "serving_stage_split_H100.csv", scale)
    write_leg(run / "serving_stage_split_H100_tp2.csv", scale * 0.6)
    provenance |= {"started": run_id, "finished": finished}
    doc = {"run_status": {"status": status}, "provenance": provenance}
    (run / "run.json").write_text(json.dumps({"config": {"run_name": "probe-serving_stage_split"}, **doc}))
    return run


def test_tp_comm_writes_dest(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    for leg, scale in (("H100", 1.0), ("H100_tp2", 0.6), ("H100_tp4", 0.4), ("B200_tp2", 0.5)):
        write_leg(results / f"serving_stage_split_{leg}.csv", scale)
    written = export([results], dest, only=["tp_comm"])
    # B200 has no tp1 leg; QuettaSim reads the tp2 file without a tp suffix.
    assert written == [dest / "kernels" / "prefill_tp_comm_H100.json", dest / "kernels" / "prefill_tp_comm_H100x4.json"]
    tp2, tp4 = (json.loads(p.read_text()) for p in written)
    assert tp2["schema"] == tp4["schema"] == "prefill_tp_comm.v1"
    assert tp2["tp1_fit"]["new_ms_per_tok"] == pytest.approx(0.02)
    assert tp2["constants"]["PREFILL_TP_COMM_MS_PER_TOKEN"] == pytest.approx(0.6 * 0.02 - 0.02 / 2)
    assert tp4["constants"]["prefill_tp_comm_ms_per_token_total"] == pytest.approx(0.4 * 0.02 - 0.02 / 4)


def test_skipped_runs_left_out(tmp_path: Path, capsys):
    results, dest = tmp_path / "results", tmp_path / "out"
    good = stage_split_run(results, "20261001", "2026-10-01T02:00:00+00:00", "ok", 1.0)
    failed = stage_split_run(results, "20261002", "2099-01-01T00:00:00+00:00", "failed", 9.0)
    for name, run_json in (("crashed", None), ("garbled", "{not json")):
        write_leg(results / name / "serving_stage_split_H100.csv", 9.0)
        (results / name / "requests.jsonl").write_text("")
        if run_json:
            (results / name / "run.json").write_text(run_json)
    (written,) = export([results], dest, only=["tp_comm"])
    assert f"skip {failed}: run_status failed" in capsys.readouterr().out
    assert quettasim.skipped_runs(results) == {
        results / "crashed": "no run.json",
        results / "garbled": "run.json unreadable (JSONDecodeError)",
        failed: "run_status failed",
    }
    assert json.loads(written.read_text())["tp1_fit"]["new_ms_per_tok"] == pytest.approx(0.02)
    manifest = json.loads((dest / "manifest.json").read_text())
    assert set(manifest) == {"source_dirs", "runs", "bench_sha", "exported_at"}
    assert manifest["source_dirs"] == [str(results)] and manifest["exported_at"].endswith("+00:00")
    assert manifest["runs"] == [
        {"run": str(good), "run_name": "probe-serving_stage_split", "status": "ok", "started": "20261001"}
    ]


def test_a_killed_probe_run_leaves_its_tables_out(tmp_path: Path) -> None:
    leg = tmp_path / "results" / "H100" / "serving_stage_split" / "serving_stage_split_H100.csv"
    seen = []

    def main(argv):
        seen.append(sorted(p.name for p in leg.parent.iterdir()))
        write_leg(leg, 1.0)
        write_leg(leg.with_name("serving_stage_split_H100_tp2.csv"), 0.6)
        raise KeyboardInterrupt

    with mock.patch.object(sys, "argv", ["probe", "--out", str(leg)]), pytest.raises(KeyboardInterrupt):
        run_recorded(main, "serving_stage_split", file_flag="--out")
    # SIGKILL or OOM skips run_recorded's finally, so the marker it wrote before main is all that is left.
    (leg.parent / "run.json").unlink()
    assert seen == [["requests.jsonl"]]
    assert export([tmp_path / "results"], tmp_path / "out", only=["tp_comm"]) == []


def test_latest_finished_or_pulled_run_wins(tmp_path: Path) -> None:
    results = tmp_path / "results"
    # Instants, not strings: 03:00+02:00 is 01:00Z, before 02:00Z.
    stage_split_run(results, "r1", "2026-10-02T03:00:00+02:00", "ok", 1.0)
    new = stage_split_run(results, "r2", "2026-10-02T02:00:00+00:00", "ok", 2.0)
    stage_split_run(results, "r3", "2026-10-03T02:00:00+00:00", "failed", 3.0)
    pulled = stage_split_run(results, "r4", "2099-01-01T00:00:00+00:00", "ok", 4.0, pulled="2026-10-02T01:30:00+00:00")
    quettasim.run_dirs.cache_clear()
    legs = [(2, new / "serving_stage_split_H100.csv", new / "serving_stage_split_H100_tp2.csv")]
    assert quettasim.stage_split_legs([results], "H100") == legs
    new.rename(new.with_name(".clearing-abc123"))
    quettasim.run_dirs.cache_clear()
    assert quettasim.find([results], "serving_stage_split_H100.csv") == pulled / "serving_stage_split_H100.csv"


def requests(n: int, itl_ms: float, n_events=456, prompt=1820, nominal_t=2048, lag=0.1, stagger=0.1) -> list[dict]:
    """n requests of one decode-grid cell: request i's first token at 100 + i * stagger s, then one every itl_ms."""
    base = {"prompt_tokens": prompt, "osl": n_events, "nominal_T": nominal_t, "lag_p99_ms": lag}
    return [{**base, "t_first_wall": 100.0 + i * stagger, "deltas_ms": [itl_ms] * (n_events - 1)} for i in range(n)]


def write_pass(path: Path, cells: dict[tuple[int, int], list[dict]]) -> Path:
    with gzip.open(path, "wt") as f:
        f.write(json.dumps({"_meta": True, "tool": "t"}) + "\n")
        f.writelines(json.dumps({"cell": list(cell), **r}) + "\n" for cell, recs in cells.items() for r in recs)
    return path


@pytest.mark.parametrize(
    "case,records,status",
    [
        ("clean", requests(4, 7.0), "ok"),
        ("too few samples", requests(2, 7.0, n_events=40, stagger=0.0), "check"),
        ("loop lag over its limit", requests(2, 7.0, lag=3.5, stagger=0.0), "check"),
        ("no common window", requests(2, 1.0, n_events=100, stagger=200.0), "check"),
    ],
)
def test_summarize_cell_flags(case, records, status) -> None:
    assert summarize_cell(records)["validation_status"] == status


@pytest.mark.parametrize(
    "case,passes,upgrade,status",
    [
        ("upgrade off", [requests(4, 7.0, lag=2.1), requests(4, 7.0, lag=2.05)], False, "check"),
        ("reproduced", [requests(4, 7.0, lag=2.1), requests(4, 7.02, lag=2.05)], True, "ok"),
        ("passes drift", [requests(4, 7.0, lag=2.1), requests(4, 7.1, lag=2.05)], True, "check"),
        ("latest lag too high", [requests(4, 7.0, lag=2.1), requests(4, 7.0, lag=3.5)], True, "check"),
        ("one pass", [requests(4, 7.0, lag=2.1)], True, "check"),
        ("too few samples", [requests(4, 7.0, n_events=40), requests(4, 7.0, n_events=40)], True, "check"),
        ("far from nominal", [requests(4, 7.0, prompt=1500), requests(4, 7.0, prompt=1500)], True, "check"),
    ],
)
def test_lag_upgrade(tmp_path: Path, case, passes, upgrade, status) -> None:
    paths = [write_pass(tmp_path / f"{i}.jsonl.gz", {(4, 2048): recs}) for i, recs in enumerate(passes)]
    (row,) = build_decode_grid(paths, lag_upgrade=upgrade)
    assert row["validation_status"] == status
    assert (quettasim.LAG_UPGRADE_FIELD in row) == (status == "ok")


def test_decode_grid_csv(tmp_path: Path) -> None:
    for date, floor in (("2026-10-01", 5.0), ("2026-10-02", 3.0)):
        cells = {}
        for b, itl in ((1, floor), (8, 3.4)):
            prompt, osl = _client.solve_cell(b, 512)
            cells[(b, 512)] = requests(b, itl, n_events=osl, prompt=prompt, nominal_t=512, stagger=0.05)
        write_pass(tmp_path / f"serving_decode_grid_H100x4_{date}.jsonl.gz", cells)
    [out] = run_serving_decode_grid([tmp_path], tmp_path / "exported")
    assert out == tmp_path / "exported" / "results" / "serving_decode_grid_H100x4_2026-10-02.csv"
    with out.open() as f:
        reader = csv.DictReader(f)
        got = [(r["batch_size"], r["context_len"], r["decode_step_ms"], r["validation_status"]) for r in reader]
    assert reader.fieldnames == OUT_FIELDS
    assert got == [("1", "512", "3.0", "ok"), ("8", "512", "3.4", "ok")]
    load_grid = pytest.importorskip("simulator.kernel_step_cost").load_grid
    g = load_grid(out)
    assert len(g.cells) == 2 and g.fixed_floor_ms == 3.0


T0 = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)


def probe_run(
    results: Path, probe: str, tables: dict[str, str], at: int, fails=False, gpu="H100", finished=None, args=()
) -> None:
    """Records a run of probe whose main emits graph/ and eager/ tables as ProbeRows and writes any other as a file."""

    def main(argv):
        ap = argparse.ArgumentParser()
        add_output_args(ap)
        root = out_root(ap.parse_known_args(argv)[0], probe)
        for rel, text in tables.items():
            where, kind, name = (rel.split("/", 2) + ["", ""])[:3]
            if where not in ("graph", "eager"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text)
                continue
            graph = "ncu" if "--ncu" in args else "amortized_wallclock" if kind == "collectives" else "graph_replay"
            eager = "host_wallclock" if kind in ("reparallel", "kv_transfer") else "eager"
            timing = graph if where == "graph" else eager
            if name.endswith(".json"):
                cells = [({"entry": k}, {"value": v}) for k, v in json.loads(text).items()]
            else:
                head, *body = csv.reader(io.StringIO(text))
                cells = [(dict(zip(head[:1], r[:1])), dict(zip(head[1:], r[1:]))) for r in body]
            for key, value in cells:
                emit(ProbeRow(probe, f"{kind}/{name}", key, value, timing))
        if fails:
            raise RuntimeError("probe died")

    argv = ["probe", "--gpu-label", gpu, "--out", str(results / "probes" / gpu), *args]
    with mock.patch.object(sys, "argv", argv), pytest.raises(RuntimeError) if fails else contextlib.nullcontext():
        run_recorded(main, probe, now=T0 + timedelta(seconds=at))
    if finished is not None:
        record = results / "probes" / gpu / probe / run_id(T0 + timedelta(seconds=at)) / "run.json"
        doc = json.loads(record.read_text())
        doc["provenance"]["finished"] = (T0 + timedelta(seconds=finished)).isoformat()
        record.write_text(json.dumps(doc))


def tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_text()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "qbench_manifest.json" and not p.name.endswith(".meta.json")
    }


def csv_text(rows) -> str:
    return "".join(",".join(map(str, r)) + "\r\n" for r in rows)


def rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as f:
        return list(csv.reader(f))


def seed(dest: Path, rel: str, text: str, meta: dict | None = None) -> Path:
    path = dest / "kernel_data" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if meta is not None:
        path.with_name(path.name + ".meta.json").write_text(json.dumps(meta))
    return path


def kernel_manifest(dest: Path) -> dict:
    return json.loads((dest / "kernel_data" / "qbench_manifest.json").read_text())["kernel_tables"]


# QuettaSim main's kernel_data tables and mode vocabulary, captured once.
QUETTASIM = json.loads((Path(__file__).parent / "quettasim_kernel_data.json").read_text())
GEMM = "graph/gemm/H100.csv"
GEMM_HEAD = ("M", "N", "K", "dtype_bytes", "latency_us")
GEMM_ROW = "M,N,K,us\r\n1,1,1,5\r\n"
FA_HEAD = ("n_heads", "n_kv_heads", "head_dim", "q_len", "latency_us")
RESHARD = "gpu,world,tp_from,tp_to,total_weight_gb,ms\r\nH200,8,4,2,16,3\r\n"
KV = "gpu,kv_heads_per_rank,head_dim,block_size,layers,layout,tokens,total_ms\r\nH200,1,128,16,94,contig,16,0.499\r\n"
TP2 = "graph/collectives/H100_tp2.csv"
COLLECTIVE = (
    "op,world,bytes,latency_us,dtype_bytes\r\n"
    "all_gather,2,4096,15.2,2\r\nall_reduce,2,4096,20.3,2\r\nreduce_scatter,2,4096,14.1,2\r\n"
)
VLLM = "op,world,bytes,latency_us,dtype_bytes,path\r\nall_reduce,2,4096,9.1,2,vllm\r\nall_reduce,2,8192,9.4,2,vllm\r\n"
# COLLECTIVE and VLLM merged: vllm_allreduce's all_reduce rows replace the collective probe's.
MERGED_TP2 = (
    "op,world,bytes,latency_us,dtype_bytes,path\r\n"
    "all_gather,2,4096,15.2,2,nccl\r\nreduce_scatter,2,4096,14.1,2,nccl\r\n"
    "all_reduce,2,4096,9.1,2,vllm\r\nall_reduce,2,8192,9.4,2,vllm\r\n"
)


def test_timing_modes(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    runs = [  # probe, gpu, flags, table, its text, the mode its sidecar states
        ("gemm", "H200", "--graph", "graph/gemm/H200.csv", GEMM_ROW, "graph_replay"),
        ("gemm", "H200", "--graph", "graph/elementwise/H200.json", '{"fp8_act_quant": 2}', "graph_replay"),
        ("elementwise", "H200", "--graph", "graph/elementwise/H200.json", '{"rms_norm": 1}', "graph_replay"),
        ("gemm", "H100", "--ncu", GEMM, GEMM_ROW, "unknown"),
        ("gemm", "H100", "--graph --append", GEMM, "M,N,K,us\r\n2,2,2,5\r\n", "unknown"),
        ("gdn", "H100", "", "eager/gdn/H100_9b_decode.csv", "g\r\n1\r\n", "eager"),
        ("reparallel", "H200", "", "eager/reparallel/H200_reshard.csv", RESHARD, "host_wallclock"),
        ("collective", "H200", "", "graph/collectives/H200_tp2.csv", COLLECTIVE, "amortized_wallclock"),
        ("vllm_allreduce", "H200", "", "graph/collectives/H200_tp2.csv", VLLM, "amortized_wallclock"),
        ("vllm_allreduce", "H200", "", "graph/collectives/H200_tp2_nccl_vs_vllm.csv", "b\r\n1\r\n", "reference"),
        ("kv_transfer", "H200", "", "eager/kv_transfer/H200_nixl.csv", KV, "host_wallclock"),
        ("fused_block", "H200", "", "validation/fused_block_profile_m_tp1_H200.csv", "v\r\n1\r\n", None),
    ]
    want = {}
    for at, (probe, gpu, flags, rel, text, mode) in enumerate(runs):
        probe_run(results, probe, {rel: text}, at, gpu=gpu, args=flags.split(), finished=0)
        if mode:
            want[rel] = mode
    written = export([results], kernel_dest=dest, only=["kernel_tables"])
    got = tree(dest / "kernel_data")
    assert sorted(got) == sorted(want)
    assert sorted(written) == sorted(dest / "kernel_data" / f"{rel}{end}" for rel in want for end in ("", ".meta.json"))
    metas = {rel: json.loads((dest / "kernel_data" / f"{rel}.meta.json").read_text()) for rel in want}
    for rel, mode in want.items():
        where, meta = rel.split("/")[0], metas[rel]
        assert rel in QUETTASIM["tables"] and QUETTASIM["modes"][mode] in (None, where)
        assert (meta["schema"], meta["table"], meta["dir"], meta["mode"]) == (1, rel, where, mode)
        assert meta["measured"] == "2026-10-11" and rel.split("/")[-1].startswith(meta["gpu"])
    assert metas[GEMM]["notes"] == "rows timed as graph_replay, ncu"
    assert metas["eager/kv_transfer/H200_nixl.csv"]["tool"] == "quettabench.profiling.kv_transfer"
    assert metas["graph/elementwise/H200.json"]["tool"] == "quettabench.probes.elementwise + quettabench.probes.gemm"
    assert got["graph/gemm/H200.csv"] == "M,N,K,us\n1,1,1,5\n"
    assert json.loads(got["graph/elementwise/H200.json"]) == {"rms_norm": 1, "fp8_act_quant": 2}
    assert not (dest / "manifest.json").exists() and set(kernel_manifest(dest)) == set(want)


@pytest.mark.parametrize("vllm_first", [False, True])
def test_vllm_all_reduce_rows_replace_the_collective_ones(tmp_path: Path, vllm_first: bool) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, "collective", {TP2: COLLECTIVE}, 1 - vllm_first)
    probe_run(results, "vllm_allreduce", {TP2: VLLM}, vllm_first)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert (dest / "kernel_data" / TP2).read_bytes().decode() == MERGED_TP2


def test_newest_ok_run_wins(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    for at, us, fails in ((0, 1, False), (1, 2, False), (2, 3, True), (3, 4, False)):
        probe_run(results, "gemm", {GEMM: f"M,N,K,us\r\n1,1,1,{us}\r\n"}, at, fails=fails)
    (results / "probes" / "H100" / "gemm" / run_id(T0 + timedelta(seconds=3)) / "run.json").unlink()
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert tree(dest / "kernel_data") == {GEMM: "M,N,K,us\n1,1,1,2\n"}


def test_two_probes_one_table(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "g\r\n1\r\n"}, 0)
    probe_run(results, "gemm", {"graph/moe/H100.csv": "a\r\n1\r\n"}, 1)
    probe_run(results, "moe", {"graph/moe/H100.csv": "b\r\n1\r\n"}, 2)
    with pytest.raises(SystemExit, match="graph/moe/H100.csv.*gemm.*moe"):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    assert not dest.exists()


def test_gemm_append(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (1, 2, 3, 2, 9.0)])}, 0)
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (1, 4, 4, 2, 5.0), (8, 4, 4, 2, 6.0)])}, 1)
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (8, 4, 4, 2, 7.0)])}, 2, args=["--append"])
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert rows(dest / "kernel_data" / GEMM)[1:] == [["1", "4", "4", "2", "5.0"], ["8", "4", "4", "2", "7.0"]]


def test_reparallel_upsert(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    head = ("gpu", "world", "tp_from", "tp_to", "total_weight_gb", "comm_ms")
    table = "eager/reparallel/H100_reshard.csv"
    first = csv_text([head, ("H100", 8, 4, 2, 16.0, 3.0), ("H100", 2, 1, 2, 16, 5.0)])
    # 16 and 16.0 are one key, and a run's last row on a key wins.
    second = csv_text([head, ("H100", 2, 1, 2, 16.0, 9.0), ("H100", 2, 1, 2, 16.0, 8.0)])
    probe_run(results, "reparallel", {table: first}, 0)
    probe_run(results, "reparallel", {table: second}, 1)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert rows(dest / "kernel_data" / table)[1:] == [
        ["H100", "2", "1", "2", "16.0", "8.0"],
        ["H100", "8", "4", "2", "16.0", "3.0"],
    ]


def test_kv_transfer_key(tmp_path: Path) -> None:
    source = (Path(quettasim.__file__).parents[1] / "profiling" / "kv_transfer.py").read_text()
    (key,) = [
        ast.literal_eval(n.value)
        for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "KEY"
    ]
    assert quettasim.ROW_KEYS[("kv_transfer", "kv_transfer")] == key


@pytest.mark.parametrize(
    "bad", ["M,N,K,us\r\n2,2\r\n", "M,N,K,us\r\n,2,2,6\r\n", "M,N,K,us\r\nx,2,2,6\r\n", "M,N,K,us\r\n1.0,1,1,9\r\n"]
)
def test_a_malformed_row_stops_the_export_and_leaves_dest_as_it_was(tmp_path: Path, bad: str) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "g\r\n1\r\n"}, 0)
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 1)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    before = tree(dest)
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "g2\r\n1\r\n"}, 2)
    probe_run(results, "gemm", {GEMM: bad}, 3, args=["--append"])
    with pytest.raises(SystemExit, match=rf"{GEMM}: .*{run_id(T0 + timedelta(seconds=3))} row 1 malformed"):
        export([results], kernel_dest=dest, only=["kernel_tables"], replace_tables=True)
    assert tree(dest) == before


@pytest.mark.parametrize(
    "bad",
    [
        '{"probe":',
        "[1]",
        '{"probe": "gemm", "table": "x.csv", "key": {}, "value": {}}',
        '{"probe": "gemm", "table": "x.csv", "key": [], "value": {}, "timing": "eager"}',
        '{"probe": "gemm", "table": "x.csv", "key": {}, "value": {}, "timing": "nvtx"}',
    ],
)
def test_a_malformed_rows_line_stops_the_export_naming_its_run(tmp_path: Path, bad: str) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
    recorded = results / "probes" / "H100" / "gemm" / run_id(T0) / "rows.jsonl"
    recorded.write_text(recorded.read_text() + bad + "\n")
    with pytest.raises(SystemExit, match=rf"{run_id(T0)}/rows.jsonl line 2 malformed"):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    assert not dest.exists()


def test_dest_rows_kept(tmp_path: Path) -> None:
    first, second, dest = tmp_path / "a", tmp_path / "b", tmp_path / "data"
    table = seed(dest, GEMM, csv_text([("M", "N", "K", "latency_us", "note"), (1, 1, 1, 3.0, "x"), (2, 2, 2, 4.0, "")]))
    probe_run(first, "gemm", {GEMM: csv_text([GEMM_HEAD, (2, 2, 2, 2, 9.0)])}, 0, args=["--append"])
    probe_run(first, "gdn", {"eager/gdn/H100_9b_decode.csv": "g\r\n1\r\n"}, 1)
    export([first], kernel_dest=dest, only=["kernel_tables"])
    probe_run(second, "gemm", {GEMM: csv_text([GEMM_HEAD, (3, 3, 3, 2, 5.0)])}, 2, args=["--append"])
    export([second], kernel_dest=dest, only=["kernel_tables"])
    assert rows(table) == [
        ["M", "N", "K", "latency_us", "note", "dtype_bytes"],
        ["1", "1", "1", "3.0", "x", ""],
        ["2", "2", "2", "9.0", "", "2"],
        ["3", "3", "3", "5.0", "", "2"],
    ]
    # The manifest merges per table and chains a table's runs across exports.
    tables = kernel_manifest(dest)
    assert sorted(tables) == ["eager/gdn/H100_9b_decode.csv", GEMM]
    assert sorted(tables[GEMM]) == ["bench_sha", "exported_at", "runs"]
    runs = tables[GEMM]["runs"]
    assert runs[0] == "adopted from dest" and [Path(r).parents[3].name for r in runs[1:]] == ["a", "b"]


def test_dest_repeats_kept(tmp_path: Path) -> None:
    """QuettaSim's loader reduces repeated (M, N, K) samples by min."""
    results, dest = tmp_path / "results", tmp_path / "data"
    old = [GEMM_HEAD, (1, 1, 1, 2, 3.0), (1, 1, 1, 2, 2.5), (2, 2, 2, 2, 4.0)]
    table = seed(dest, GEMM, csv_text(old))
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (3, 3, 3, 2, 5.0)])}, 0, args=["--append"])
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert rows(table) == [[str(c) for c in r] for r in [*old, (3, 3, 3, 2, 5.0)]]
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (1, 1, 1, 2, 9.0)])}, 1, args=["--append"])
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert rows(table)[1:] == [["2", "2", "2", "2", "4.0"], ["3", "3", "3", "2", "5.0"], ["1", "1", "1", "2", "9.0"]]


@pytest.mark.parametrize(
    "old,new,stop",
    [
        ("M,N,K,us\n1,1,1,3\n2,2,2,4\n", "M,N,K,us\r\n2,2,2,9\r\n", "keep 1 of its 2 rows"),
        ("M,N,K,us,note\n1,1,1,3,x\n", "M,N,K,us\r\n1,1,1,4\r\n", "drop column note"),
    ],
)
def test_dest_drop_needs_replace(tmp_path: Path, old: str, new: str, stop: str):
    results, dest = tmp_path / "results", tmp_path / "data"
    table = seed(dest, GEMM, old)
    elementwise = seed(dest, "graph/elementwise/H100.json", '{"silu": 1, "rms_norm": 0}')
    manifest = seed(dest, "qbench_manifest.json", '{"kernel_tables": {}, "reviewed_by": "kw"}')
    probe_run(results, "gemm", {GEMM: new}, 0)
    probe_run(results, "elementwise", {"graph/elementwise/H100.json": '{"rms_norm": 2}'}, 1)
    argv = ["--results", str(results), "--kernel-dest", str(dest), "--only", "kernel_tables"]
    with pytest.raises(SystemExit, match=rf"{GEMM}: .*{stop}.*--replace-tables"):
        main(argv)
    assert (table.read_text(), elementwise.read_text()) == (old, '{"silu": 1, "rms_norm": 0}')
    assert manifest.read_text() == '{"kernel_tables": {}, "reviewed_by": "kw"}'
    main([*argv, "--replace-tables"])
    assert table.read_bytes() == new.encode()
    assert json.loads(elementwise.read_text()) == {"silu": 1, "rms_norm": 2}
    assert json.loads(manifest.read_text())["reviewed_by"] == "kw"


def test_dest_vllm_all_reduce(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    head, kept = "op,world,bytes,latency_us,dtype_bytes,path\r\n", "all_to_all,2,4096,1.0,2,nccl\r\n"
    # An empty op is all_reduce, as QuettaSim's collectives loader reads it.
    table = seed(dest, TP2, head + kept + "all_reduce,2,2048,1.0,2,vllm\r\n,2,1024,1.0,2,nccl\r\n")
    probe_run(results, "vllm_allreduce", {TP2: VLLM}, 0)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert table.read_bytes().decode() == head + kept + VLLM.removeprefix(head)


def test_an_export_of_unchanged_tables_leaves_dest_bytes_alone(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    tables = {
        "graph/elementwise/H100.json": '{\n    "rms_norm": {\n        "floor_us": 1.5\n    }\n}',
        "graph/moe/H100_routing.json": '{\n "a": {\n  "floor_us": 2.0\n }\n}\n',
        GEMM: "M,N,K,dtype_bytes,latency_us\n1,1,1,2,3.0\n",
        TP2: MERGED_TP2,
    }
    for rel, text in tables.items():
        seed(dest, rel, text)
    probe_run(results, "elementwise", {"graph/elementwise/H100.json": tables["graph/elementwise/H100.json"]}, 0)
    probe_run(results, "moe", {"graph/moe/H100_routing.json": tables["graph/moe/H100_routing.json"]}, 1)
    probe_run(results, "gemm", {GEMM: tables[GEMM]}, 2, args=["--append"])
    probe_run(results, "collective", {TP2: COLLECTIVE}, 3)
    probe_run(results, "vllm_allreduce", {TP2: VLLM}, 4)
    for _ in range(2):
        export([results], kernel_dest=dest, only=["kernel_tables"])
        assert {rel: (dest / "kernel_data" / rel).read_bytes().decode() for rel in tables} == tables


def test_the_dest_sidecar_keeps_its_notes(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    rel = "graph/gemm/H100.csv"
    table = seed(
        dest,
        rel,
        csv_text([GEMM_HEAD, (1, 1, 1, 2, 3.0)]),
        {
            "schema": 1,
            "table": rel,
            "dir": "graph",
            "gpu": "H100",
            "mode": "graph_replay",
            "tool": "gemm_probe.py --graph",
            "reduce": "min",
            "measured": "2026-08-20",
            "notes": "NCU counters locked",
            "reviewed_by": "kw",
            "provenance": "backfilled",
        },
    )
    probe_run(
        results, "gemm", {GEMM: csv_text([GEMM_HEAD, (2, 2, 2, 2, 4.0)])}, 0, args=["--graph", "--append"], finished=0
    )
    export([results], kernel_dest=dest, only=["kernel_tables"])
    meta = json.loads(table.with_name(table.name + ".meta.json").read_text())
    assert (meta["notes"], meta["reviewed_by"]) == ("NCU counters locked", "kw")
    assert (meta["tool"], meta["measured"], meta["mode"]) == (
        "gemm_probe.py --graph + quettabench.probes.gemm",
        "2026-08-20 .. 2026-10-11",
        "graph_replay",
    )


def test_a_stopped_merge_leaves_the_manifest_as_it_was(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    before = (dest / "kernel_data" / "qbench_manifest.json").read_text()
    seed(dest, "eager/gdn/H100_9b_decode.csv", "batch,us\n1,5\n")
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "batch,us\n2,6\n"}, 1)
    with pytest.raises(SystemExit, match="keep 0 of its 1 rows"):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    assert (dest / "kernel_data" / "qbench_manifest.json").read_text() == before


def every_file(root: Path) -> dict[str, bytes]:
    """Every file under root, hidden temp dirs, sidecars and manifest included."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_atomic_renames(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
    probe_run(results, "elementwise", {"graph/elementwise/H100.json": '{"rms_norm": 2}'}, 1)
    renames = []
    real_replace = os.replace

    def replace(src, dst, *args, **kwargs):
        renames.append((Path(src), Path(dst)))
        return real_replace(src, dst, *args, **kwargs)

    with mock.patch.object(os, "replace", replace):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    kernel_data = dest / "kernel_data"
    assert {p for p in kernel_data.rglob("*") if p.is_file()} == {dst for _, dst in renames}
    for src, dst in renames:
        if dst.name == "qbench_manifest.json":
            assert src == dst.with_name("qbench_manifest.json.tmp")
            continue
        # On dest's own filesystem, so each rename is atomic.
        temp = src.relative_to(dest).parts[0]
        assert temp.startswith(".kernel_tables-")
        assert src.relative_to(dest / temp) == dst.relative_to(kernel_data)
    assert [p.name for p in dest.iterdir()] == ["kernel_data"]


@pytest.mark.parametrize("dest_existed", [True, False])
def test_enospc_rollback(tmp_path: Path, dest_existed: bool) -> None:
    results, made, dest = tmp_path / "results", tmp_path / "new", tmp_path / "new" / "data"
    if dest_existed:
        probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
        export([results], kernel_dest=dest, only=["kernel_tables"])
    before = every_file(made)
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "g\r\n1\r\n"}, 1)
    probe_run(results, "gemm", {GEMM: "M,N,K,us\r\n2,2,2,6\r\n"}, 2, args=["--append"])
    real_write_csv = quettasim._write_csv
    whole = []

    def disk_fills_on_the_second_table(out, fields, rows, like):
        if whole:
            out.write_text(",".join(fields)[:2])
            raise OSError(errno.ENOSPC, "No space left on device")
        real_write_csv(out, fields, rows, like)
        whole.append(out.name)

    with (
        mock.patch.object(quettasim, "_write_csv", disk_fills_on_the_second_table),
        pytest.raises(OSError, match="No space left on device"),
    ):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    assert whole == ["H100_9b_decode.csv"]
    assert made.exists() == dest_existed
    assert every_file(made) == before


def test_manifest_enospc(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    manifest = dest / "kernel_data" / "qbench_manifest.json"
    before = manifest.read_text()
    probe_run(results, "gemm", {GEMM: "M,N,K,us\r\n2,2,2,6\r\n"}, 1, args=["--append"])
    real_write_text = Path.write_text

    def disk_fills_in_the_manifest(path, text, *args, **kwargs):
        if path.name.startswith(manifest.name):
            real_write_text(path, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write_text(path, text, *args, **kwargs)

    with (
        mock.patch.object(Path, "write_text", disk_fills_in_the_manifest),
        pytest.raises(OSError, match="No space left on device"),
    ):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    assert manifest.read_text() == before


def test_softmax_export_combines_head_configs(tmp_path: Path):
    results, dest = tmp_path / "r", tmp_path / "d"
    table = "eager/softmax/H100_attention_split.csv"
    header = "head_config,phase,batch,q_len,kv_len,n_heads,n_kv_heads,head_dim,causal,dtype,fa_version,us"
    for i, config in enumerate(("tp1", "tp2", "tp1")):
        probe_run(
            results, "softmax", {table: f"{header}\n{config},prefill,1,128,128,32,8,128,False,bfloat16,3,{i}\n"}, i
        )
    export([results], kernel_dest=dest, only=["kernel_tables"])
    with (dest / "kernel_data" / table).open() as f:
        assert {r["head_config"]: r["us"] for r in csv.DictReader(f)} == {"tp1": "2", "tp2": "1"}


def test_standalone_softmax_requires_an_operation(tmp_path):
    table = "eager/softmax/H100_standalone.csv"
    header = "op,impl,phase,rows,cols,top_k,in_dtype,out_dtype,latency_us"
    results = tmp_path / "runs"
    probe_run(results, "softmax", {table: f"{header}\n,torch.softmax,decode,8,256,,bfloat16,float32,4\n"}, 0)
    with pytest.raises(SystemExit, match="row 1 malformed"):
        export([results], kernel_dest=tmp_path / "dest", only=["kernel_tables"])


solve_cell = _client.solve_cell


lattice_cells = _client.lattice_cells


LATTICE_TP4 = _client.LATTICE_TP4


KV_POOL = _client.KV_POOL_TOKENS_TP4


def _mk_record(
    req: int,
    first_wall: float,
    n_events: int,
    itl_ms: float,
    prompt: int = 1820,
    osl: int = 456,
    nominal_t: int = 2048,
    lag: float = 0.1,
) -> dict:
    return {
        "req": req,
        "shard": 0,
        "prompt_tokens": prompt,
        "osl": osl,
        "nominal_T": nominal_t,
        "t_first_wall": first_wall,
        "deltas_ms": [itl_ms] * (n_events - 1),
        "n_events": n_events,
        "lag_p99_ms": lag,
    }


def _write_run(path: Path, cell: list[int], itl: float, lag: float, n: int = 4, n_events: int = 456) -> None:
    with gzip.open(path, "wt") as f:
        f.write(json.dumps({"_meta": True, "tool": "t"}) + "\n")
        for i in range(n):
            f.write(json.dumps({"cell": cell, **_mk_record(i, 100.0 + 0.1 * i, n_events, itl, lag=lag)}) + "\n")


FA = "n_heads,n_kv_heads,head_dim,q_len,us\r\n32,8,128,1,5\r\n"


MOE = "tokens,n_experts,top_k,intermediate,hidden,us\r\n8,128,8,768,2048,5\r\n"


KV_HEAD = (
    "gpu",
    "kv_heads_per_rank",
    "head_dim",
    "block_size",
    "layers",
    "layout",
    "tokens",
    "n_descs",
    "bytes",
    "prep_ms",
    "xfer_ms",
    "total_ms",
    "eff_gbps",
)


KV_TABLE = "eager/kv_transfer/H200_nixl.csv"


QS_FA_HEAD = (
    "q_len",
    "kv_len",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "batch",
    "causal",
    "phase",
    "layers",
    "latency_us",
)


TP4_HEAD = ("op", "world", "bytes", "latency_us", "dtype_bytes")


def test_export_refuses_a_named_builder_without_its_dest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="need dest"):
        export([tmp_path], None, only=["tp_comm"])
    with pytest.raises(ValueError, match="unknown builders"):
        export([tmp_path], tmp_path / "out", only=["nope"])


def test_a_second_run_into_one_dir_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "h100" / "raw.jsonl.gz"
    with mock.patch.object(sys, "argv", ["probe", "--out-raw", str(out)]):
        run_recorded(lambda argv: out.write_text("{}\n"), "serving_decode_grid", file_flag="--out-raw")
        first = (out.parent / "run.json").read_text()
        main = mock.Mock()
        with pytest.raises(SystemExit, match="already exists"):
            run_recorded(main, "serving_decode_grid", file_flag="--out-raw")
    main.assert_not_called()
    assert (out.parent / "run.json").read_text() == first


def test_a_file_belongs_to_its_nearest_run_dir(tmp_path: Path) -> None:
    for run, status in (("H100/gemm", "ok"), ("H100/flash_attn", "failed"), ("H100", "failed")):
        (tmp_path / run).mkdir(parents=True, exist_ok=True)
        (tmp_path / run / "run.json").write_text(json.dumps({"run_status": {"status": status}}))
    for table in ("H100/gemm/ncu/gemm/H100.csv", "H100/flash_attn/ncu/flash_attn/H100.csv"):
        (tmp_path / table).parent.mkdir(parents=True)
        (tmp_path / table).write_text("")
    quettasim.run_dirs.cache_clear()
    kept = [p.relative_to(tmp_path).as_posix() for p in quettasim.files(tmp_path, "*.csv")]
    assert kept == ["H100/gemm/ncu/gemm/H100.csv"]


def test_a_launched_servers_dir_belongs_to_its_run(tmp_path: Path, capsys) -> None:
    """A live-server probe launches into <run>/server/; that dir is part of the run."""
    run = tmp_path / "results" / "H100" / "pool_capacity" / "20261011T120000.000000Z"
    (run / "server").mkdir(parents=True)
    (run / "server" / "engine.json").write_text("{}")
    (run / "run.json").write_text(
        json.dumps(
            {
                "config": {"run_name": "probe-pool_capacity"},
                "run_status": {"status": "ok"},
                "provenance": {"started": "2026-10-11T12:00:00+00:00"},
            }
        )
    )
    export([tmp_path / "results"], tmp_path / "out", only=["tp_comm"])
    assert "skip" not in capsys.readouterr().out
    assert quettasim.skipped_runs(tmp_path / "results") == {}
    assert (
        quettasim.owner(run / "server" / "engine.json", tmp_path / "results", quettasim.run_dirs(tmp_path / "results"))
        == run
    )


def test_each_builder_reads_run_status_fresh(tmp_path: Path, capsys) -> None:
    results = tmp_path / "results"
    run = results / "r"
    run.mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps({"config": {"run_name": "r"}, "run_status": {"status": "ok"}, "provenance": {}})
    )
    seen = []

    def first(dirs, dest):
        seen.append(quettasim.skipped_runs(results))
        (run / "run.json").write_text(json.dumps({"run_status": {"status": "failed"}}))
        return []

    def second(dirs, dest):
        seen.append(quettasim.skipped_runs(results))
        return []

    with mock.patch.dict(quettasim.BUILDERS, {"first": first, "second": second}):
        export([results], tmp_path / "out", only=["first", "second"])
    assert seen == [{}, {run: "run_status failed"}]
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["runs"] == []


def test_files_and_find_skip_a_clearing_dir(tmp_path: Path) -> None:
    results = tmp_path / "results"
    run = stage_split_run(results, "20261001", "2026-10-01T02:00:00+00:00", "ok", 1.0)
    run.rename(run.with_name(".clearing-abc123"))
    quettasim.run_dirs.cache_clear()
    assert quettasim.files(results, "*.csv") == []
    assert quettasim.find([results], "serving_stage_split_H100.csv") is None


def test_tp_comm_builds_without_ttft_queue_sim(tmp_path):
    write_leg(tmp_path / "tp1.csv", 1.0)
    write_leg(tmp_path / "tp4.csv", 0.4)
    quettasim.build_tpn(4, tmp_path / "tp4.csv", tmp_path / "out.json", tmp_path / "tp1.csv", "X")
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["fallback_it_replaces_ms_per_token"] is None


def test_lattice_is_the_26_preregistered_cells() -> None:
    cells = lattice_cells()
    assert len(cells) == 26
    keys = {(c["batch_size"], c["nominal_T"]) for c in cells}
    assert {(b, t) for b in (1, 8, 32, 80) for t in (512, 2048, 8192, 16384)} <= keys
    assert {(160, t) for t in (512, 2048, 8192, 12288)} <= keys
    assert {(256, 512), (256, 2048), (256, 6144)} <= keys
    assert {(320, 512), (320, 2048), (320, 4096)} <= keys


def test_lattice_cap_rule() -> None:
    for c in lattice_cells():
        if (c["batch_size"], c["nominal_T"]) == (160, 12288):
            assert c["exceeds_cap"] and c["kv_frac_of_pool"] < 0.96
            assert c["kv_final_tokens"] < KV_POOL
        else:
            assert not c["exceeds_cap"], c


def test_solve_cell_fixed_point() -> None:
    for b in LATTICE_TP4:
        for t in LATTICE_TP4[b]:
            prompt, osl = solve_cell(b, t)
            assert prompt == t - osl // 2
            assert osl == 384 + math.ceil(b * prompt / 8192)
    prompt, osl = solve_cell(1, 512)
    assert osl == 385 and prompt == 512 - 385 // 2


def test_prompt_token_ids_deterministic_and_unique() -> None:
    a = _client.prompt_token_ids(320, 2048, 0, 1820)
    b = _client.prompt_token_ids(320, 2048, 0, 1820)
    c = _client.prompt_token_ids(320, 2048, 1, 1820)
    assert a == b and a != c and len(a) == 1820
    assert all(_client.TOKEN_ID_LO <= t < _client.TOKEN_ID_HI for t in a)


def test_summarize_cell_constant_itl() -> None:
    # 4 requests, 7 ms ITL, staggered ramp: request i emits its first token at i*0.1 s.
    recs = [_mk_record(i, first_wall=100.0 + 0.1 * i, n_events=456, itl_ms=7.0) for i in range(4)]
    row = summarize_cell(recs)
    assert row["batch_size"] == 4
    assert row["decode_step_ms"] == 7.0
    assert row["validation_status"] == "ok"
    assert row["n_samples"] >= 64
    # effective context = prompt + median in-window progress, near nominal by construction
    assert abs(row["context_len"] - (1820 + row["median_inwindow_progress"])) <= 1
    assert row["nominal_T"] == 2048 and row["osl"] == 456


def test_builder_merge_latest_wins(tmp_path: Path) -> None:
    run1 = tmp_path / "run1.jsonl.gz"
    run2 = tmp_path / "run2.jsonl.gz"
    cell = [4, 2048]
    with gzip.open(run1, "wt") as f:
        f.write(json.dumps({"_meta": True, "tool": "t"}) + "\n")
        for i in range(4):
            f.write(json.dumps({"cell": cell, **_mk_record(i, 100.0 + 0.1 * i, 456, 9.0)}) + "\n")
    with gzip.open(run2, "wt") as f:
        for i in range(4):
            f.write(json.dumps({"cell": cell, **_mk_record(i, 100.0 + 0.1 * i, 456, 7.0)}) + "\n")
    rows = build_decode_grid([run1, run2])
    assert len(rows) == 1
    assert rows[0]["decode_step_ms"] == 7.0
    assert rows[0]["source_file"] == "run2.jsonl.gz"
    # Within 2% of nominal snaps; the measured effective is kept in the diagnostic column.
    assert rows[0]["context_len"] == 2048
    assert abs(rows[0]["effective_context_len"] - 2048) / 2048 <= 0.02


def test_builder_snap_flags_large_deviation(tmp_path: Path) -> None:
    run = tmp_path / "serving_decode_grid_H100x4_2026-10-01.jsonl.gz"
    with gzip.open(run, "wt") as f:
        for i in range(2):
            f.write(json.dumps({"cell": [2, 2048], **_mk_record(i, 100.0, 456, 7.0, prompt=1500)}) + "\n")
    rows = build_decode_grid([run])
    assert rows[0]["validation_status"] == "check"
    assert rows[0]["context_len"] == rows[0]["effective_context_len"] != 2048


def test_lag_upgrade_reproducible_marginal_lag_to_ok(tmp_path: Path) -> None:
    # >=2 clean passes, spread <=0.5%, latest lag <=1.5x limit -> ok.
    r1, r2 = tmp_path / "r1.jsonl.gz", tmp_path / "r2.jsonl.gz"
    _write_run(r1, [4, 2048], itl=7.0, lag=2.1)
    _write_run(r2, [4, 2048], itl=7.02, lag=2.05)
    rows = build_decode_grid([r1, r2], lag_upgrade=True)
    assert rows[0]["validation_status"] == "ok"
    assert rows[0]["lag_reproducibility_upgrade"].startswith("passes=2")
    assert rows[0]["decode_step_ms"] == 7.02


def test_probe_runs_export_to_the_quettasim_layout(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(
        results,
        "gemm",
        {
            "graph/gemm/H100.csv": GEMM_ROW,
            "graph/gemm_wide/H100.csv": GEMM_ROW,
            "graph/elementwise/H100.json": '{"fp8_act_quant": {"floor_us": 2}}',
        },
        0,
    )
    probe_run(results, "elementwise", {"graph/elementwise/H100.json": '{"rms_norm": {"floor_us": 1}}'}, 1)
    probe_run(results, "flash_attn", {"graph/flash_attn/H100.csv": FA, "eager/fa3_prefill/H100.csv": FA}, 2)
    probe_run(results, "chunked_prefill_attn", {"eager/fa3_cross/H100.csv": FA}, 3)
    probe_run(results, "moe", {"graph/moe/H100.csv": MOE, "graph/moe/H100_routing.json": '{"a": 1}'}, 4)
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "g\r\n1\r\n"}, 5)
    probe_run(results, "reparallel", {"eager/reparallel/H100_reshard.csv": RESHARD}, 6)
    probe_run(results, "collective", {"graph/collectives/H100_tp2.csv": COLLECTIVE}, 7)
    probe_run(
        results,
        "vllm_allreduce",
        {"graph/collectives/H100_tp2.csv": VLLM, "graph/collectives/H100_tp2_nccl_vs_vllm.csv": "b\r\n1\r\n"},
        8,
    )
    probe_run(results, "fused_block", {"validation/fused_block_profile_m_tp1_H100.csv": "v\r\n1\r\n"}, 9)
    probe_run(results, "moe_routing", {"m_layer1.safetensors": "s"}, 10)
    written = export([results], kernel_dest=dest, only=["kernel_tables"])
    got = tree(dest / "kernel_data")
    assert sorted(got) == [
        "eager/fa3_cross/H100.csv",
        "eager/fa3_prefill/H100.csv",
        "eager/gdn/H100_9b_decode.csv",
        "eager/reparallel/H100_reshard.csv",
        "graph/collectives/H100_tp2.csv",
        "graph/collectives/H100_tp2_nccl_vs_vllm.csv",
        "graph/elementwise/H100.json",
        "graph/flash_attn/H100.csv",
        "graph/gemm/H100.csv",
        "graph/gemm_wide/H100.csv",
        "graph/moe/H100.csv",
        "graph/moe/H100_routing.json",
    ]
    sidecars = [dest / "kernel_data" / f"{rel}.meta.json" for rel in got]
    assert sorted(written) == sorted([dest / "kernel_data" / rel for rel in got] + sidecars)
    assert got["graph/gemm/H100.csv"] == "M,N,K,us\n1,1,1,5\n"
    assert json.loads(got["graph/elementwise/H100.json"]) == {
        "fp8_act_quant": {"floor_us": 2},
        "rms_norm": {"floor_us": 1},
    }
    assert not (dest / "manifest.json").exists()
    manifest = json.loads((dest / "kernel_data" / "qbench_manifest.json").read_text())
    runs = manifest["kernel_tables"]
    assert set(runs) == set(got)
    assert [Path(r).parent.name for r in runs["graph/collectives/H100_tp2.csv"]["runs"]] == [
        "collective",
        "vllm_allreduce",
    ]


def test_a_qbench_run_probe_exports_too(tmp_path: Path) -> None:
    run = tmp_path / "results" / "gemm-h100"
    run.mkdir(parents=True)
    (run / "rows.jsonl").write_text(
        json.dumps(
            {
                "probe": "gemm",
                "table": "gemm/H100.csv",
                "key": {"M": 1, "N": 1, "K": 1},
                "value": {"us": 2},
                "timing": "graph_replay",
            }
        )
        + "\n"
    )
    (run / "run.json").write_text(
        json.dumps(
            {
                "config": {"mode": {"mode": "probe", "probe": "gemm"}},
                "provenance": {"started": "2026-10-11T00:00:00+00:00"},
                "run_status": {"status": "ok", "reason": None},
            }
        )
    )
    export([tmp_path / "results"], kernel_dest=tmp_path / "out", only=["kernel_tables"])
    assert tree(tmp_path / "out" / "kernel_data") == {"graph/gemm/H100.csv": "M,N,K,us\n1,1,1,2\n"}


def test_overlapping_runs_union_their_rows(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    a = csv_text([FA_HEAD, (32, 8, 128, 1, 10.0), (32, 8, 128, 2, 11.0), (16, 2, 128, 1, 7.0)])
    b = csv_text([FA_HEAD, (64, 8, 128, 1, 20.0), (16, 2, 128, 1, 9.0), (16, 2, 128, 2, 9.5)])
    probe_run(results, "flash_attn", {"graph/flash_attn/H100.csv": a}, at=0, finished=100)
    probe_run(results, "flash_attn", {"graph/flash_attn/H100.csv": b}, at=1, finished=50)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert rows(dest / "kernel_data" / "graph" / "flash_attn" / "H100.csv") == [
        list(FA_HEAD),
        ["64", "8", "128", "1", "20.0"],
        ["32", "8", "128", "1", "10.0"],
        ["32", "8", "128", "2", "11.0"],
        ["16", "2", "128", "1", "7.0"],
    ]
    runs = json.loads((dest / "kernel_data" / "qbench_manifest.json").read_text())["kernel_tables"]
    assert [Path(r).name for r in runs["graph/flash_attn/H100.csv"]["runs"]] == [
        "20261011T120001.000000Z",
        "20261011T120000.000000Z",
    ]


def test_a_whole_table_comes_from_the_run_that_finished_last(tmp_path: Path) -> None:
    """gdn writes its whole table each run: the latest finished run's file wins."""
    results, dest = tmp_path / "results", tmp_path / "out"
    table = "eager/gdn/H100_9b_decode.csv"
    probe_run(results, "gdn", {table: "batch,us\n1,5\n"}, at=0, finished=100)
    probe_run(results, "gdn", {table: "batch,us\n2,6\n"}, at=1, finished=50)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert tree(dest / "kernel_data") == {"eager/gdn/H100_9b_decode.csv": "batch,us\n1,5\n"}


def test_elementwise_entries_union_with_gemm_fp8_quant(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    table = "graph/elementwise/H100.json"
    probe_run(results, "elementwise", {table: '{"rms_norm": 1, "silu": 1}'}, 0)
    probe_run(results, "gemm", {table: '{"fp8_act_quant": 1}'}, 1)
    probe_run(results, "elementwise", {table: '{"rms_norm": 2}'}, 2)
    probe_run(results, "gemm", {table: '{"fp8_act_quant": 3}'}, 3)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert json.loads((dest / "kernel_data" / "graph/elementwise/H100.json").read_text()) == {
        "rms_norm": 2,
        "fp8_act_quant": 3,
    }


def test_the_manifest_names_only_runs_whose_rows_were_copied(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    fa = "graph/flash_attn/H100.csv"
    probe_run(results, "flash_attn", {fa: csv_text([FA_HEAD, (32, 8, 128, 1, 9.0)])}, 0)
    probe_run(results, "flash_attn", {fa: csv_text([FA_HEAD, (32, 8, 128, 1, 8.0)])}, 1)
    only_ar = csv_text([("op", "world", "bytes", "latency_us", "dtype_bytes"), ("all_reduce", 2, 4096, 20.3, 2)])
    probe_run(results, "collective", {"graph/collectives/H100_tp2.csv": only_ar}, 2)
    probe_run(results, "vllm_allreduce", {"graph/collectives/H100_tp2.csv": VLLM}, 3)
    written, used = quettasim.run_kernel_tables([results], dest)
    assert sorted(used) == ["graph/collectives/H100_tp2.csv", "graph/flash_attn/H100.csv"]
    assert [Path(r).parent.name for r in used["graph/collectives/H100_tp2.csv"]] == ["vllm_allreduce"]
    assert [Path(r).name for r in used["graph/flash_attn/H100.csv"]] == ["20261011T120001.000000Z"]
    export([results], kernel_dest=dest, only=["kernel_tables"])
    manifest = json.loads((dest / "kernel_data" / "qbench_manifest.json").read_text())
    assert {rel: entry["runs"] for rel, entry in manifest["kernel_tables"].items()} == used


def test_kernel_tables_go_to_their_own_dest_and_only_when_given(tmp_path: Path, capsys) -> None:
    results, dest, data = tmp_path / "results", tmp_path / "out", tmp_path / "QuettaSim" / "data"
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "g\r\n1\r\n"}, 0)
    with mock.patch.dict(
        quettasim.BUILDERS, {"tp_comm": quettasim.run_tp_comm, "kernel_tables": quettasim.run_kernel_tables}, clear=True
    ):
        main(["--results", str(results), "--dest", str(dest)])
    assert not (dest / "kernel_data").exists() and not data.exists()
    assert "kernel_tables" not in json.loads((dest / "manifest.json").read_text())
    main(["--results", str(results), "--kernel-dest", str(data), "--only", "kernel_tables"])
    assert tree(data / "kernel_data") == {"eager/gdn/H100_9b_decode.csv": "g\n1\n"}
    assert "kernel_tables" in json.loads((data / "kernel_data" / "qbench_manifest.json").read_text())
    for argv, said in (
        (["--only", "kernel_tables", "--dest", str(dest)], "--kernel-dest"),
        (["--only", "tp_comm"], "write under --dest"),
        (["--kernel-dest", str(data), "--only", "tp_comm"], "--dest"),
        ([], "give --dest, --kernel-dest or both"),
    ):
        with pytest.raises(SystemExit) as stop:
            main(["--results", str(results), *argv])
        assert stop.value.code == 2 and said in capsys.readouterr().err


def test_a_gemm_csv_beside_the_elementwise_json_is_not_unioned(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, "gemm", {"graph/elementwise/H100.csv": "a\n1\n"}, 0)
    probe_run(results, "gemm", {"graph/elementwise/H100.csv": "a\n2\n3\n"}, 1)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert tree(dest / "kernel_data") == {"graph/elementwise/H100.csv": "a\n2\n3\n"}


def test_finish_times_compare_as_instants(tmp_path: Path) -> None:
    """01:00+01:00 is 00:00Z, before 00:30Z; a missing time sorts oldest."""
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "later\r\n1\r\n"}, 0)
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "earlier\r\n1\r\n"}, 1)
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "none\r\n1\r\n"}, 2)
    gdn = results / "probes" / "H100" / "gdn"
    for name, finished in (
        ("20261011T120000.000000Z", "2026-01-02T00:30:00+00:00"),
        ("20261011T120001.000000Z", "2026-01-02T01:00:00+01:00"),
        ("20261011T120002.000000Z", "not a time"),
    ):
        doc = json.loads((gdn / name / "run.json").read_text())
        doc["provenance"]["finished"] = finished
        (gdn / name / "run.json").write_text(json.dumps(doc))
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert tree(dest / "kernel_data")["eager/gdn/H100_9b_decode.csv"] == "later\n1\n"


@pytest.mark.parametrize(
    "probe,gpu,args,tables,want",
    [
        ("gemm", "H200", ["--graph"], {"graph/gemm/H200.csv": GEMM_ROW}, {"graph/gemm/H200.csv": "graph_replay"}),
        (
            "gemm",
            "H200",
            ["--graph", "--dtype", "fp8"],
            {"graph/gemm/H200_fp8.csv": GEMM_ROW},
            {"graph/gemm/H200_fp8.csv": "graph_replay"},
        ),
        (
            "gemm",
            "H200",
            ["--graph", "--wide"],
            {"graph/gemm_wide/H200.csv": GEMM_ROW},
            {"graph/gemm_wide/H200.csv": "graph_replay"},
        ),
        ("gemm", "H100", ["--ncu"], {"graph/gemm/H100.csv": GEMM_ROW}, {"graph/gemm/H100.csv": "ncu"}),
        ("gemm", "H200", [], {"eager/gemm/H200.csv": GEMM_ROW}, {"eager/gemm/H200.csv": "eager"}),
        (
            "elementwise",
            "H200",
            ["--graph", "--vllm"],
            {"graph/elementwise/H200.json": '{"a": 1}'},
            {"graph/elementwise/H200.json": "graph_replay"},
        ),
        (
            "elementwise",
            "H200",
            ["--vllm"],
            {"eager/elementwise/H200.json": '{"a": 1}'},
            {"eager/elementwise/H200.json": "eager"},
        ),
        (
            "flash_attn",
            "H200",
            ["--graph"],
            {"graph/flash_attn/H200.csv": FA, "eager/fa3_prefill/H200.csv": FA},
            {"graph/flash_attn/H200.csv": "graph_replay", "eager/fa3_prefill/H200.csv": "eager"},
        ),
        ("flash_attn", "H200", [], {"eager/flash_attn/H200.csv": FA}, {"eager/flash_attn/H200.csv": "eager"}),
        ("chunked_prefill_attn", "H200", [], {"eager/fa3_cross/H200.csv": FA}, {"eager/fa3_cross/H200.csv": "eager"}),
        (
            "moe",
            "H200",
            ["--graph"],
            {"graph/moe/H200.csv": MOE, "graph/moe/H200_routing.json": '{"a": 1}'},
            {"graph/moe/H200.csv": "graph_replay", "graph/moe/H200_routing.json": "graph_replay"},
        ),
        (
            "moe",
            "H200",
            [],
            {"eager/moe/H200.csv": MOE, "eager/moe/H200_routing.json": '{"a": 1}'},
            {"eager/moe/H200.csv": "eager", "eager/moe/H200_routing.json": "eager"},
        ),
        (
            "gdn",
            "A100",
            [],
            {"eager/gdn/A100_9b_decode.csv": "g\r\n1\r\n", "eager/gdn/A100_9b_prefill.csv": "g\r\n1\r\n"},
            {"eager/gdn/A100_9b_decode.csv": "eager", "eager/gdn/A100_9b_prefill.csv": "eager"},
        ),
        (
            "collective",
            "H200",
            [],
            {"graph/collectives/H200_tp2.csv": COLLECTIVE},
            {"graph/collectives/H200_tp2.csv": "amortized_wallclock"},
        ),
        (
            "vllm_allreduce",
            "H200",
            [],
            {"graph/collectives/H200_tp2_nccl_vs_vllm.csv": "b\r\n1\r\n"},
            {"graph/collectives/H200_tp2_nccl_vs_vllm.csv": "reference"},
        ),
        (
            "reparallel",
            "H200",
            [],
            {"eager/reparallel/H200_reshard.csv": RESHARD},
            {"eager/reparallel/H200_reshard.csv": "host_wallclock"},
        ),
    ],
)
def test_each_probe_exports_to_a_quettasim_table_path(tmp_path: Path, probe, gpu, args, tables, want) -> None:
    results, dest = tmp_path / "results", tmp_path / "out"
    probe_run(results, probe, tables, 0, gpu=gpu, args=args, finished=0)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert sorted(tree(dest / "kernel_data")) == sorted(want)
    for rel, mode in want.items():
        assert rel in QUETTASIM["tables"]
        meta = json.loads((dest / "kernel_data" / f"{rel}.meta.json").read_text())
        assert meta["mode"] == mode
        assert QUETTASIM["modes"][mode] in (None, rel.split("/")[0])
        assert (meta["schema"], meta["table"], meta["dir"], meta["gpu"]) == (1, rel, rel.split("/")[0], gpu)
        assert meta["tool"] == f"quettabench.probes.{probe}"
        assert meta["measured"] == "2026-10-11"


def test_kv_transfer_rows_union_on_the_row_key(tmp_path: Path) -> None:
    source = (Path(quettasim.__file__).parents[1] / "profiling" / "kv_transfer.py").read_text()
    (key,) = [
        ast.literal_eval(n.value)
        for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "KEY"
    ]
    assert quettasim.ROW_KEYS[("kv_transfer", "kv_transfer")] == key
    results, dest = tmp_path / "results", tmp_path / "out"
    row = ("H200", 1, 128, 16, 94)
    probe_run(
        results,
        "kv_transfer",
        {
            KV_TABLE: csv_text(
                [KV_HEAD, (*row, "runs8", 16, 0, 0, 0, 0, 2.0, 0), (*row, "contig", 1024, 0, 0, 0, 0, 1.0, 0)]
            )
        },
        0,
        gpu="H200",
    )
    probe_run(
        results,
        "kv_transfer",
        {
            KV_TABLE: csv_text(
                [KV_HEAD, (*row, "contig", 1024, 0, 0, 0, 0, 0.5, 0), (*row, "contig", 16, 0, 0, 0, 0, 0.4, 0)]
            )
        },
        1,
        gpu="H200",
    )
    export([results], kernel_dest=dest, only=["kernel_tables"])
    got = rows(dest / "kernel_data" / "eager/kv_transfer/H200_nixl.csv")
    assert [(r[5], r[6], r[11]) for r in got[1:]] == [
        ("contig", "16", "0.4"),
        ("contig", "1024", "0.5"),
        ("runs8", "16", "2.0"),
    ]


def test_no_tables_found_writes_no_manifest(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    probe_run(results, "fused_block", {"validation/v.csv": "v\r\n1\r\n"}, 0)
    assert export([results], kernel_dest=dest, only=["kernel_tables"]) == []
    assert not dest.exists()


def test_unparsable_probe_args_stop_the_export_naming_the_run(tmp_path: Path) -> None:
    results = tmp_path / "results"
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
    record = results / "probes" / "H100" / "gemm" / "20261011T120000.000000Z" / "run.json"
    doc = json.loads(record.read_text())
    doc["config"]["mode"]["probe_args"] = 'a "b'
    record.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match=r"20261011T120000.000000Z.*probe_args"):
        quettasim.run_kernel_tables([results], tmp_path / "out")


def test_an_export_over_its_own_tables_changes_nothing(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    probe_run(results, "gdn", {"eager/gdn/H100_9b_decode.csv": "batch,us\n1,5\n"}, 0)
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (1, 1, 1, 2, 3.0)])}, 1)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    before = tree(dest)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert tree(dest) == before


def test_kept_dest_rows_timed_another_way_make_mode_unknown(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    rel = "graph/gemm/H100.csv"
    table = seed(dest, rel, csv_text([GEMM_HEAD, (1, 1, 1, 2, 3.0)]), {"mode": "ncu", "notes": ""})
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (2, 2, 2, 2, 4.0)])}, 0, args=["--graph", "--append"])
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert json.loads(table.with_name(table.name + ".meta.json").read_text())["mode"] == "unknown"


def test_a_flash_attn_run_over_quettasim_keeps_the_other_head_configs(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    heads = [(32, 4, 128), (32, 8, 128), (64, 8, 128)]
    table = seed(
        dest,
        "graph/flash_attn/H200.csv",
        csv_text([QS_FA_HEAD, *[(1, kv, *h, 1, False, "decode", "", 9.0) for h in heads for kv in (128, 256)]]),
    )
    probe_run(
        results,
        "flash_attn",
        {"graph/flash_attn/H200.csv": csv_text([QS_FA_HEAD, (1, 512, 32, 8, 128, 1, False, "decode", "", 5.0)])},
        0,
        gpu="H200",
        args=["--graph"],
    )
    export([results], kernel_dest=dest, only=["kernel_tables"])
    got = rows(table)[1:]
    assert sorted({tuple(r[2:5]) for r in got}) == [("32", "4", "128"), ("32", "8", "128"), ("64", "8", "128")]
    assert [r[1] for r in got if r[2:5] == ["32", "8", "128"]] == ["512"]
    assert len(got) == 5


def test_an_unreadable_source_run_stops_before_a_table_moves(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
    (results / "other").mkdir()
    (results / "other" / "run.json").write_text(json.dumps({"run_status": {"status": "ok"}, "config": {}}))
    with pytest.raises(KeyError):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    assert not dest.exists()


def test_a_dict_upserted_dest_table_keeps_its_last_row_on_a_key(tmp_path: Path) -> None:
    head = ("gpu", "world", "tp_from", "tp_to", "total_weight_gb", "comm_ms")
    results, dest = tmp_path / "results", tmp_path / "data"
    table = seed(
        dest,
        "eager/reparallel/H100_reshard.csv",
        csv_text([head, ("H100", 2, 1, 2, 16, 5.0), ("H100", 2, 1, 2, 16, 6.0)]),
    )
    probe_run(
        results, "reparallel", {"eager/reparallel/H100_reshard.csv": csv_text([head, ("H100", 4, 1, 4, 16, 7.0)])}, 0
    )
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert rows(table) == [list(head), ["H100", "2", "1", "2", "16", "6.0"], ["H100", "4", "1", "4", "16", "7.0"]]


def test_a_collective_rerun_over_dest_updates_its_all_reduce_rows(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    old = [TP4_HEAD, ("all_reduce", 4, 2048, 26.0, 2), ("all_gather", 4, 2048, 13.0, 2)]
    table = seed(dest, "graph/collectives/H200_tp4.csv", csv_text(old))
    probe_run(
        results,
        "collective",
        {
            "graph/collectives/H200_tp4.csv": csv_text(
                [TP4_HEAD, ("all_reduce", 4, 2048, 99.0, 2), ("all_gather", 4, 2048, 98.0, 2)]
            )
        },
        0,
        gpu="H200",
    )
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert rows(table) == [
        list(TP4_HEAD),
        ["all_reduce", "4", "2048", "99.0", "2"],
        ["all_gather", "4", "2048", "98.0", "2"],
    ]


def test_two_fresh_exports_in_a_row_give_the_same_tree(tmp_path: Path) -> None:
    results, first, second = tmp_path / "results", tmp_path / "a", tmp_path / "b"
    probe_run(results, "gemm", {GEMM: GEMM_ROW, "graph/elementwise/H100.json": '{"fp8_act_quant": 1}'}, 0)
    probe_run(results, "elementwise", {"graph/elementwise/H100.json": '{"rms_norm": 1}'}, 1)
    probe_run(results, "moe", {"graph/moe/H100_routing.json": '{\n "a": 1\n}\n'}, 2)
    probe_run(results, "collective", {"graph/collectives/H100_tp2.csv": COLLECTIVE}, 3)
    probe_run(results, "vllm_allreduce", {"graph/collectives/H100_tp2.csv": VLLM}, 4)
    export([results], kernel_dest=first, only=["kernel_tables"])
    export([results], kernel_dest=second, only=["kernel_tables"])
    once = tree(first / "kernel_data")
    export([results], kernel_dest=second, only=["kernel_tables"])
    assert tree(second / "kernel_data") == once


@pytest.mark.parametrize("bad", ["{", "[]", '{"kernel_tables": []}', "{}"])
def test_a_malformed_kernel_manifest_stops_before_a_table_moves(tmp_path: Path, bad) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    manifest = seed(dest, "qbench_manifest.json", bad)
    probe_run(results, "gemm", {GEMM: GEMM_ROW}, 0)
    with pytest.raises(SystemExit, match="qbench_manifest.json: malformed manifest"):
        export([results], kernel_dest=dest, only=["kernel_tables"])
    assert manifest.read_text() == bad and not (dest / "kernel_data" / "graph").exists()


def test_a_kept_dest_sidecar_joins_notes_and_keeps_known_fields(tmp_path: Path) -> None:
    results, dest = tmp_path / "results", tmp_path / "data"
    rel = "graph/gemm/H100.csv"
    table = seed(
        dest, rel, csv_text([GEMM_HEAD, (1, 1, 1, 2, 3.0)]), {"notes": "locked clocks", "reduce": "min", "gpu": "H100"}
    )
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (2, 2, 2, 2, 4.0)])}, 0, args=["--ncu", "--append"])
    probe_run(results, "gemm", {GEMM: csv_text([GEMM_HEAD, (3, 3, 3, 2, 4.0)])}, 1, args=["--graph", "--append"])
    export([results], kernel_dest=dest, only=["kernel_tables"])
    meta = json.loads(table.with_name(table.name + ".meta.json").read_text())
    assert meta["notes"] == "locked clocks; rows timed as graph_replay, ncu"
    tp2 = seed(dest, "graph/collectives/H100_tp2.csv", COLLECTIVE, {"reduce": "median"})
    probe_run(results, "vllm_allreduce", {"graph/collectives/H100_tp2.csv": VLLM}, 2)
    export([results], kernel_dest=dest, only=["kernel_tables"])
    assert json.loads(tp2.with_name(tp2.name + ".meta.json").read_text())["reduce"] == "median"
