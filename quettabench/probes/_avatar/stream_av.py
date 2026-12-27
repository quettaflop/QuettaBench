"""Adapt StreamEval's session-level AV diagnostic to saved, single-speaker MP4s."""

import hashlib
import json
import math
import subprocess
import sys
from bisect import bisect_right
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

# A fixed, audio-independent approximation of the four opening labels.
CUTS = (0.03, 0.10, 0.25)
STEP_NS = 250_000_000


def opening(faces, width, height):
    if not faces or len(faces) != 1:
        return "n"
    points = faces[0].landmark

    def distance(i, j):
        a, b = points[i], points[j]
        return math.hypot((a.x - b.x) * width, (a.y - b.y) * height)

    gap, span = distance(13, 14), distance(61, 291)
    if not math.isfinite(gap + span) or span <= 0:
        return "n"
    return bisect_right(CUTS, gap / span)


def unpack(video: Path, folder: Path, rate: int):
    # Keep both streams on the same timeline, including any leading audio delay.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-copyts",
            "-start_at_zero",
            "-filter_threads",
            "1",
            "-threads",
            "3",
            "-protocol_whitelist",
            "file",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-vf",
            "fps=4:round=up",
            "-fps_mode",
            "passthrough",
            "-frame_pts",
            "1",
            "-threads",
            "1",
            "-compression_level",
            "1",
            "%06d.png",
            "-map",
            "0:a:0",
            "-af",
            f"aresample={rate}:async=1:first_pts=0",
            "-ac",
            "1",
            "-f",
            "s16le",
            "audio.pcm",
        ],
        cwd=folder,
        check=True,
    )
    frames = sorted(folder.glob("*.png"), key=lambda p: int(p.stem))
    if not frames:
        raise ValueError("no presented frames")
    return frames


def read_clip(av, mesh, video: Path):
    np = import_module("numpy")
    cv = import_module("cv2")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        frames = unpack(video, folder, av.RATE)
        pcm = np.fromfile(folder / "audio.pcm", dtype="<i2")
        if len(pcm) < av.RATE:
            raise ValueError("expected at least one second of audio")
        audio = av.AudioView.of(av.OutputAudio(pcm, [0], [0]))
        times = np.array([int(p.stem) * STEP_NS for p in frames], dtype=np.int64)
        end = max(int(times[-1]) + STEP_NS, len(pcm) * 1_000_000_000 // av.RATE)
        speech = audio.speech(0, end)
        voiced = round(sum(b - a for a, b in speech) / av.MS)
        judged = []
        if voiced >= av.RULE["unit"]["min_required_speech_ms"]:
            for index in av.select_frames(times, (0, end))["indices"]:
                rgb = cv.cvtColor(cv.imread(str(frames[index])), cv.COLOR_BGR2RGB)
                faces = mesh.process(rgb).multi_face_landmarks
                label = opening(faces, rgb.shape[1], rgb.shape[0])
                judged.append(dict(host_ns=int(times[index]), opening=label))
        unit = dict(unit_id="clip", voiced_ms=voiced, frames=judged)
        return {"units": [unit], "soundtrack": hashlib.sha256(pcm).digest()}, audio


def summarize(offset):
    out = {k: offset[k] for k in ("sessions", "min_sessions", "tolerance_ms", "condition", "reason")}
    if offset["sessions"] >= offset["min_sessions"]:
        out.update({k: offset[k] for k in ("tau_ms", "ci95_ms", "correlation", "at_zero", "bootstrap")})
    return out


def measure(av, sessions):
    grid = av.lag_grid()
    moments = {case: av.session_moments(record, audio, grid) for case, (record, audio) in sessions.items()}
    offset = av.system_offset(moments)
    for case, (record, audio) in sessions.items():
        (unit,) = record["units"]
        (decision,) = av.decide_units(record, audio, offset)
        yield dict(
            case=case,
            voiced_ms=unit["voiced_ms"],
            offset=summarize(offset),
            decision=decision,
            adapted=True,
            official_evaluation=False,
            rule_sha256=av.RULE_SHA256,
        )


def analyze(paths):
    sys.path.insert(0, str(Path.cwd()))
    av = import_module("streameval.judge.av_sync")
    mp = import_module("mediapipe")
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2) as mesh:
        sessions = {case: read_clip(av, mesh, Path(path)) for case, path in paths.items()}
    if len({record["soundtrack"] for record, _ in sessions.values()}) != len(sessions):
        raise ValueError("use independent recordings for the session bootstrap")
    return list(measure(av, sessions))


def evaluate(clips, kit, manifest):
    groups = defaultdict(list)
    for row, path in clips(manifest):
        groups[row["system"]].append((row, path))
    for batch in groups.values():
        if len({r["sha256"] for r, _ in batch}) != len(batch):
            raise ValueError("a system cannot reuse a clip across sessions")
    for batch in groups.values():
        with TemporaryDirectory(dir=kit.work) as tmp:
            inputs = Path(tmp) / "paths.json"
            target = Path(tmp) / "measurements.json"
            inputs.write_text(json.dumps({row["case"]: str(path) for row, path in batch}))
            kit.run(kit.work / "src", Path(__file__).resolve(), inputs, target)
            for (row, _), result in zip(batch, json.loads(target.read_text()), strict=True):
                if row["case"] != result["case"]:
                    raise ValueError("session order changed")
                yield {**row, **result}


if __name__ == "__main__":
    results = analyze(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(results, allow_nan=False))
