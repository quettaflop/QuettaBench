"""The offline probe never contacts a provider. The real scorer kits are optional."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from quettabench.probes import avatar
from quettabench.probes._avatar import stream_av, stream_eval, syncnet, theval, theval_report
from quettabench.probes._avatar.kit import Kit
from quettabench.probes.base import run_recorded


def render(root, case):
    path = root / f"{case} with space.mp4"
    path.write_bytes(case.encode())
    return dict(case=case, system="lab", video=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("problem", ["duplicate", "mismatch", "id", "field"])
def test_manifest_preflight(tmp_path, problem):
    row = render(tmp_path, "one")
    updates = {"duplicate": {}, "mismatch": {"sha256": "0" * 64}, "id": {"system": "../"}, "field": {"extra": 0}}
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(row | updates[problem]) + "\n" + json.dumps(row))
    with pytest.raises(ValueError):
        list(avatar.clips(path))


def messages(offset):
    lines = [f"AV offset: \t{offset}", "Min dist: \t7.100", "Confidence: \t9.552"]
    return "".join(f"2026-01-01 SyncNetInstance INFO: {s}\n" for s in lines)


def test_native_track_order_and_missing_evidence():
    files = [Path("00000.avi"), Path("00001.avi")]
    log = messages(-3) + messages(0)
    first, second = syncnet.tracks(log, files)
    assert first == dict(track="00000", offset_frames=-3, offset_ms=-120, min_dist=7.1, confidence=9.552)
    assert second["offset_ms"] == 0
    for bad in [messages(1), messages(-16) + messages(1), log.replace("9.552", "NaN"), log.replace("Min dist", "X")]:
        with pytest.raises(ValueError):
            syncnet.tracks(bad, files)


def test_avatar_records_partial_run_without_uploads(tmp_path, monkeypatch):
    manifest = tmp_path / "renders.jsonl"
    manifest.write_text("".join(json.dumps(render(tmp_path, c)) + "\n" for c in ("a", "b", "c")))
    out = tmp_path / "run/scores.jsonl"
    argv = ["avatar", "syncnet", "--kit", str(tmp_path), "--manifest", str(manifest), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(Kit, "prepare", lambda *args: "test")
    monkeypatch.setattr(syncnet.os, "sched_getaffinity", lambda pid: {4, 6, 8}, raising=False)
    monkeypatch.setattr(syncnet, "checked", lambda path, sha: path)

    def fake(self, cwd, script, *args):
        data = (cwd / "clip.mp4").read_bytes()
        if data == b"c":
            raise RuntimeError("stopped")
        if script.name == "run_syncnet.py":
            return messages(0)
        if data == b"b":
            crop = cwd / "run/pycrop/clip/00000.avi"
            crop.parent.mkdir(parents=True)
            crop.touch()

    monkeypatch.setattr(Kit, "run", fake)
    with pytest.raises(RuntimeError, match="stopped"):
        run_recorded(avatar.main, "avatar", file_flag="--out")
    a, b = map(json.loads, out.read_text().splitlines())
    assert a["visible_cpus"] == b["visible_cpus"] == 3
    assert a["status"] == "withheld" and "tracks" not in a
    assert b["status"] == "observed" and b["tracks"][0]["offset_frames"] == 0
    assert b["revision"] == syncnet.REVISION and "video" not in b
    assert json.loads((out.parent / "run.json").read_text())["run_status"]["status"] == "failed"


def test_theval_reads_the_clip_not_the_rounded_summary(tmp_path):
    path = tmp_path / "report.csv"
    header = "Video Path,Mean_Difference\n"
    path.write_text(header + "clip.mp4,0.12345678\n\nAverage Mean Difference: 0.1235\n")
    assert theval.read_clip(path, "Mean_Difference") == 0.12345678
    path.write_text(header + "clip.mp4,NaN\n")
    assert theval.read_clip(path, "Mean_Difference") is None
    for data in ["", "wrong.mp4,0", "clip.mp4,inf", "clip.mp4,1\nclip.mp4,2"]:
        path.write_text(header + data)
        with pytest.raises(ValueError):
            theval.read_clip(path, "Mean_Difference")
    with pytest.raises(ValueError, match="header"):
        theval.read_clip(path, "Silent MAD")


def test_theval_supplies_the_same_waveform_and_withholds_missing_metrics(tmp_path, monkeypatch):
    def fake(self, cwd, script, *args):
        if script.name == "extract_audio.py":
            audio = args[-1]
            audio.mkdir()
            (audio / "clip.wav").touch()
            return
        if script.parent.name == "Synchronization":
            assert args[-2:] == ("--audio_folder", str(cwd / "audio"))
        report = args[args.index("--output_txt") + 1]
        column = next(c for s, c in theval.SCRIPTS.values() if s.endswith(script.name))
        value = "NaN" if column == "Silent MAD" else "0"
        report.write_text(f"Video Path,{column}\nclip.mp4,{value}\n")

    monkeypatch.setattr(Kit, "run", fake)
    row = theval.measure(Kit(tmp_path, tmp_path), tmp_path)
    assert row["raw"] == {"Lip sync": 0, "Eyebrow dynamics": 0, "Lip dynamics": 0}
    assert set(row["missing"]) == set(theval.UNAVAILABLE) | {"Silent lip stability"}
    assert "Final score" not in row


@pytest.fixture
def reports(tmp_path):
    manifest = tmp_path / "sets.txt"
    manifest.write_text("GT\nNA\n")
    for folder in ("GT", "NA"):
        (tmp_path / folder).mkdir()
        for name, column in theval_report.COLUMNS.items():
            report = tmp_path / folder / (name.lower().replace(" ", "_") + ".csv")
            report.write_text(f"Video Path,{column}\n{folder}/one.mp4,1\n{folder}/two.mp4,2\n\n")
    return manifest


@pytest.mark.parametrize("value", ["nan", "inf", "wrong case", "duplicate", "missing", "no baseline"])
def test_theval_refuses_incomplete_eight_metric_reports(reports, value):
    path = reports.parent / "NA/lip_sync.csv"
    if value == "no baseline":
        reports.write_text("NA\n")
    elif value == "missing":
        path.unlink()
    elif value == "duplicate":
        path.write_text(path.read_text().replace("two", "one"))
    elif value == "wrong case":
        path.write_text(path.read_text().replace("two", "three"))
    else:
        path.write_text(path.read_text().replace(",1", "," + value))
    with pytest.raises((ValueError, FileNotFoundError)):
        theval_report.collect(reports)


@pytest.mark.parametrize("summary", [0.0, 1.5, 2.0])
def test_theval_validates_native_summaries_before_releasing_scores(reports, monkeypatch, summary):
    names = list(theval_report.COLUMNS)
    kit = Kit(reports.parent, reports.parent)

    def fake(self, cwd, *args):
        target = args[args.index("--output") + 1]
        if args[0] == "-m":
            assert args[1] == "theval.cli.collect_metrics"
            with target.open("a") as out:
                if not out.tell():
                    print("Model", *names, sep=",", file=out)
                print(args[args.index("--model") + 1], *([summary] * 8), sep=",", file=out)
        else:
            assert args[0] == "final_score.py"
            with target.open("w") as out:
                print(
                    "Model",
                    *names,
                    "Video quality",
                    "Naturalness",
                    "Synchronization",
                    "Final score",
                    "Rank",
                    sep=",",
                    file=out,
                )
                for k in ("GT", "system1"):
                    print(k, *([1] * 13), sep=",", file=out)

    monkeypatch.setattr(Kit, "run", fake)
    if summary != 1.5:
        with pytest.raises(ValueError, match="summary"):
            list(theval_report.evaluate(kit, reports))
    else:
        (row,) = theval_report.evaluate(kit, reports)
        assert row["system"] == "NA" and row["cases"] == 2
        assert row["normalized"]["Final score"] == 1 and "Rank" not in row["normalized"]


def test_stream_observations_stay_inside_evidence_root(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    manifest = root / "index.json"
    entry = root / "job.json"
    entry.write_text("{}")
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (root / "link.json").symlink_to(outside)
    for paths in [[entry.name, entry.name], ["../outside.json"], ["link.json"], [str(entry)]]:
        manifest.write_text(json.dumps({"observations": paths}))
        with pytest.raises(ValueError):
            stream_eval.inputs(manifest)
    manifest.write_text(json.dumps({"observations": [entry.name]}))
    assert stream_eval.inputs(manifest) == (root, [entry], None)


def test_stream_repeats_must_be_unique_and_use_the_same_system():
    a = dict(system_id="a", system_config_sha256="b" * 64, job_id="one.r01")
    b = a | {"job_id": "one.r02"}
    assert stream_eval.frozen_system([a, b]) == ("a", "b" * 64)
    for other in (a, b | {"system_id": "b"}, b | {"system_config_sha256": "c" * 64}):
        with pytest.raises(ValueError):
            stream_eval.frozen_system([a, other])


@pytest.mark.parametrize("complete", [True, False])
def test_stream_missing_jobs_withhold_scores(complete):
    metrics = stream_eval.METRICS
    case = dict(case_id="one", duration_ms=15000, input_profile="p", group="avatar_performance", source_family_id="f")
    plans = [dict(**case, metrics={k: {"denominator": 1} for k in metrics})]
    reports = [dict(case_id="one", repeat=1, metrics={k: {"score": 50} for k in metrics})]

    def aggregate(cases, rows, **kwargs):
        assert cases == [dict(**case, split="public_dev", applicable=True)]
        assert rows == [dict(case_id="one", repeat=1, score=50)]
        assert kwargs == dict(duration_strata_ms=(15000, 30000, 60000, 120000, 300000), repetitions=3)
        return dict(
            status="complete" if complete else "incomplete",
            score=50,
            expected_ranking_runs=3,
            observed_ranking_runs=3 if complete else 1,
        )

    data = stream_eval.aggregate(plans, reports, aggregate)
    assert set(data) == {"av_sync", "visual_quality", "stability", "following", "identity"}
    for result in data.values():
        assert ("score" in result) == complete
        assert result["expected_ranking_runs"] == 3


def test_opening_uses_pixel_aspect_and_one_visible_mouth():
    landmarks = [SimpleNamespace(x=0.0, y=0.0) for _ in range(468)]
    face = SimpleNamespace(landmark=landmarks)
    assert stream_av.opening([], 720, 1280) == "n"
    assert stream_av.opening([face, face], 720, 1280) == "n"
    assert stream_av.opening([face], 720, 1280) == "n"
    landmarks[291].x = 0.1
    for gap, expected in [(0, 0), (0.004, 1), (0.01, 2), (0.02, 3), (float("nan"), "n")]:
        landmarks[14].y = gap
        assert stream_av.opening([face], 720, 1280) == expected


def test_av_bootstrap_never_uses_frames_as_sessions():
    offset = dict(sessions=9, min_sessions=10, tolerance_ms=200, condition="undetermined", reason="few", tau_ms=60)
    assert "tau_ms" not in stream_av.summarize(offset)
    offset.update(sessions=10, ci95_ms=[-50, 210], correlation=0.6, at_zero=0.51, bootstrap={"unit": "session"})
    assert stream_av.summarize(offset) == offset


def test_av_batches_by_system_and_rejects_repeated_media(tmp_path, monkeypatch):
    manifest = tmp_path / "input.jsonl"
    a, b = render(tmp_path, "one"), render(tmp_path, "two")
    kit = Kit(tmp_path, tmp_path)
    batches = []

    def fake(self, cwd, script, source, target):
        cases = json.loads(source.read_text())
        batches.append(list(cases))
        target.write_text(json.dumps([{"case": key, "adapted": True} for key in cases]))

    monkeypatch.setattr(Kit, "run", fake)
    manifest.write_text("\n".join(map(json.dumps, [a, a | {"case": "new"}])))
    with pytest.raises(ValueError, match="reuse"):
        list(stream_av.evaluate(avatar.clips, kit, manifest))
    assert not batches
    manifest.write_text("\n".join(map(json.dumps, [a, b | {"system": "other"}, b])))
    rows = list(stream_av.evaluate(avatar.clips, kit, manifest))
    assert batches == [["one", "two"], ["two"]]
    assert [r["system"] for r in rows] == ["lab", "lab", "other"]
    assert all(r["adapted"] and "video" not in r for r in rows)
