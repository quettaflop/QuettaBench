"""The offline probe never contacts a provider. The real scorer kits are optional."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from quettabench.probes import avatar
from quettabench.probes._avatar import syncnet, theval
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
