"""Score a local manifest of saved avatar renders. See docs/avatar.md."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from quettabench.probes._avatar import syncnet, theval
from quettabench.probes._avatar.kit import Kit, checked
from quettabench.probes.base import run_recorded

SUITES = {"syncnet": syncnet, "theval": theval}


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("suite", choices=SUITES)
    ap.add_argument("--kit", required=True, type=Path, help="directory with the pinned sources, env and weights")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="scores.jsonl under a new run directory")
    args = ap.parse_args(argv)
    if args.out.name != "scores.jsonl":
        ap.error("--out must end in scores.jsonl")
    items = list(clips(args.manifest))
    if not items:
        ap.error("empty manifest")

    suite = SUITES[args.suite]
    with TemporaryDirectory() as work, args.out.open("x", encoding="utf-8") as stream:
        kit = Kit(args.kit.resolve(), Path(work))
        lock = kit.prepare(args.suite, suite.REVISION)
        observed = 0
        for row, path in items:
            with TemporaryDirectory(dir=work) as tmp:
                (Path(tmp) / "clip.mp4").symlink_to(path)
                result = suite.measure(kit, Path(tmp))
            status = "withheld" if "withheld" in result else "observed"
            observed += int(status == "observed")
            record = dict(row, suite=args.suite, revision=suite.REVISION, lock_sha256=lock, status=status, **result)
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
        if not observed:
            raise SystemExit("all measurements withheld")


if __name__ == "__main__":
    run_recorded(main, "avatar", file_flag="--out")
