"""Score a local manifest of saved avatar renders. See docs/avatar.md."""

import argparse
import json
import re
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from quettabench.probes._avatar import stream_av, stream_eval, syncnet, theval, theval_report
from quettabench.probes._avatar.kit import Kit, checked
from quettabench.probes.base import run_recorded


def clips(path: Path):
    seen = set()
    for i, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"system", "case", "video", "sha256"}:
            raise ValueError(f"line {i}: expected system, case, video and sha256")
        key = row["system"], row["case"]
        if not all(isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", s) for s in key):
            raise ValueError(f"line {i}: invalid system or case")
        if key in seen:
            raise ValueError(f"line {i}: duplicate system and case")
        seen.add(key)
        video = (path.parent / row.pop("video")).resolve(strict=True)
        if not video.is_file() or video.suffix.lower() != ".mp4":
            raise ValueError(f"line {i}: expected a local MP4")
        yield row, checked(video, row["sha256"])


def per_clip(measure, kit, manifest):
    # Validate the entire manifest before invoking any slow scorers.
    for row, path in list(clips(manifest)):
        with TemporaryDirectory(dir=kit.work) as tmp:
            (Path(tmp) / "clip.mp4").symlink_to(path)
            yield {**row, **measure(kit, Path(tmp))}


SUITES: dict[str, tuple[str, str, Callable[[Kit, Path], Iterable[dict]]]] = {
    "syncnet": ("syncnet", syncnet.REVISION, partial(per_clip, syncnet.measure)),
    "theval": ("theval", theval.REVISION, partial(per_clip, theval.measure)),
    "theval-score": ("theval", theval.REVISION, theval_report.evaluate),
    "streameval": ("streameval", stream_eval.REVISION, stream_eval.evaluate),
    "streameval-av": ("streameval", stream_eval.REVISION, partial(stream_av.evaluate, clips)),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("suite", choices=SUITES)
    ap.add_argument("--kit", required=True, type=Path, help="directory with the pinned sources, env and weights")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="scores.jsonl under a new run directory")
    args = ap.parse_args(argv)
    if args.out.name != "scores.jsonl":
        ap.error("--out must end in scores.jsonl")
    profile, revision, evaluate = SUITES[args.suite]
    with TemporaryDirectory() as work, args.out.open("x", encoding="utf-8") as stream:
        kit = Kit(args.kit.resolve(), Path(work))
        lock = kit.prepare(profile, revision)
        observed = 0
        for row in evaluate(kit, args.manifest):
            status = "withheld" if "withheld" in row else "observed"
            observed += int(status == "observed")
            record = dict(row, suite=args.suite, revision=revision, lock_sha256=lock, status=status)
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
        if not observed:
            raise SystemExit("all measurements withheld")


if __name__ == "__main__":
    run_recorded(main, "avatar", file_flag="--out")
