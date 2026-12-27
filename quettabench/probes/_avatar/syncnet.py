"""Original SyncNet tracking and lip-sync inference, one measurement per detected track."""

import math
import os
import re
from pathlib import Path

from .kit import Kit, checked

REVISION = "907c0b579c2e2d83f0eae1b2ac9e720cde4e5623"
MODEL = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"
DETECTOR = "d54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491"


def tracks(log: str, files: list[Path]) -> list[dict]:
    # The upstream CLI sorts the crops by filename and prints three values per track.
    values = re.findall(r"SyncNetInstance INFO: (AV offset|Min dist|Confidence):\s*([^\s]+)", log)
    if [field for field, _ in values] != ["AV offset", "Min dist", "Confidence"] * len(files):
        raise ValueError("incomplete SyncNet output")
    rows = []
    for i, crop in enumerate(files):
        offset, distance, confidence = (v for _, v in values[i * 3 : i * 3 + 3])
        frames = int(offset)
        dist, conf = float(distance), float(confidence)
        if abs(frames) > 15 or not all(math.isfinite(x) and x >= 0 for x in (dist, conf)):
            raise ValueError("invalid SyncNet output")
        rows.append(dict(track=crop.stem, offset_frames=frames, offset_ms=frames * 40, min_dist=dist, confidence=conf))
    return rows


def measure(kit: Kit, cwd: Path) -> dict:
    # The upstream FFmpeg conversion chooses its thread count from the process affinity.
    cpus = len(os.sched_getaffinity(0))
    src = kit.work / "src"
    weights = kit.root / "weights"
    detector = cwd / "detectors/s3fd/weights/sfd_face.pth"
    detector.parent.mkdir(parents=True)
    detector.symlink_to(checked(weights / detector.name, DETECTOR))
    model = checked(weights / "syncnet_v2.model", MODEL)
    flags = ["--videofile", "clip.mp4", "--reference", "clip", "--data_dir", "run"]
    kit.run(cwd, src / "run_pipeline.py", *flags)
    crops = sorted((cwd / "run/pycrop/clip").glob("0*.avi"))
    if not crops:
        return {"visible_cpus": cpus, "withheld": "no qualifying face track"}
    log = kit.run(cwd, src / "run_syncnet.py", *flags, "--initial_model", model)
    return {"visible_cpus": cpus, "tracks": tracks(log, crops)}
