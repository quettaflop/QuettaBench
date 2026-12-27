"""Per-clip THEval measurements. A partial set of metrics has no final score."""

import csv
import math
from pathlib import Path

from .kit import Kit

REVISION = "cfe23fe1804c29bbc1b84fe6eeb2cd94c24098f5"
SCRIPTS = {
    "Lip dynamics": ("Naturalness/lip_dynamics.py", "Std_Over_Time"),
    "Eyebrow dynamics": ("Naturalness/eyebrow_dynamics.py", "Micro-Expression Intensity"),
    "Silent lip stability": ("Synchronization/silent_lip_stability.py", "Silent MAD"),
    "Lip sync": ("Synchronization/lip_sync.py", "Mean_Difference"),
}
UNAVAILABLE = {
    "Global aesthetic": "requires TOPIQ IAA weights",
    "Mouth quality": "requires MUSIQ weights",
    "Face quality": "requires TOPIQ NR face weights",
    "Head motion dynamics": "requires FaceXFormer and RetinaFace",
}


def read_clip(path: Path, column: str) -> float | None:
    # Each script also appends a rounded, human-readable summary after a blank line.
    with path.open(newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["Video Path", column]:
            raise ValueError(f"{column}: unexpected THEval header")
        row = next(reader, [])
        if len(row) != 2 or row[0] != "clip.mp4" or next(reader, []):
            raise ValueError(f"{column}: expected one THEval clip")
    value = float(row[1])
    if math.isnan(value):
        return None
    if not math.isfinite(value):
        raise ValueError(f"{column}: invalid THEval value")
    return value


def measure(kit: Kit, cwd: Path) -> dict:
    src = kit.work / "src"
    videos = cwd / "clips.txt"
    videos.write_text("clip.mp4\n")
    inputs = ["--video_txt", str(videos)]
    audio = cwd / "audio"
    kit.run(cwd, src / "tools/extract_audio.py", *inputs, "--output_dir", audio)
    if not (audio / "clip.wav").is_file():
        raise ValueError("THEval audio extraction failed")
    raw, missing = {}, dict(UNAVAILABLE)
    for name, (script, column) in SCRIPTS.items():
        report = cwd / Path(script).with_suffix(".csv").name
        flags = ["--audio_folder", str(audio)] if script.startswith("Synchronization/") else []
        kit.run(cwd, src / script, *inputs, "--output_txt", report, *flags)
        value = read_clip(report, column)
        if value is None:
            missing[name] = "upstream returned NaN"
        else:
            raw[name] = value
    row = {"raw": raw, "missing": missing}
    if not raw:
        row["withheld"] = "no finite THEval measurements"
    return row
