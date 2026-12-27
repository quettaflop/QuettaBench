"""Score matched, complete native reports with THEval's collector and final scorer."""

import csv
import hashlib
import math
import re
from pathlib import Path
from statistics import fmean

from .kit import Kit
from .theval import SCRIPTS

COLUMNS = {
    "Global aesthetic": "Aesthetic_Score",
    "Mouth quality": "Quality_Score",
    "Face quality": "Quality_Score",
    "Head motion dynamics": "Head Motion Dynamics",
    **{metric: column for metric, (_, column) in SCRIPTS.items()},
}


def observations(path: Path, column: str) -> dict[str, float]:
    with path.open(newline="") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        if len(header) < 2 or header[0] != "Video Path" or header[-1] != column:
            raise ValueError(f"{path.name}: unexpected header")
        values = {}
        for row in reader:
            if not row:
                break  # native summary follows
            case = Path(row[0]).stem
            if len(row) != len(header) or not case or case in values:
                raise ValueError(f"{path.name}: bad row or ambiguous case")
            value = float(row[-1])
            if not math.isfinite(value):
                raise ValueError(f"{path.name}: non-finite value")
            values[case] = value
        if not values:
            raise ValueError(f"{path.name}: no observations")
        return values


def collect(manifest: Path):
    # The same basename must denote the same case in every report, including GT.
    folders = {}
    for line in manifest.read_text().splitlines():
        path = (manifest.parent / line).resolve(strict=True)
        if not line or not path.is_dir() or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", path.name):
            raise ValueError("expected one report directory per line")
        if path.name in folders:
            raise ValueError("duplicate THEval system")
        folders[path.name] = path
    if "GT" not in folders or len(folders) < 2:
        raise ValueError("expected GT and at least one system")

    expected = None
    digest = hashlib.sha256()
    results = {}
    for i, (system, folder) in enumerate(sorted(folders.items())):
        # Keep names such as 'NA' out of pandas' missing-value parser.
        code = "GT" if system == "GT" else f"system{i}"
        args = []
        means = {}
        for metric, column in sorted(COLUMNS.items()):
            stem = metric.lower().replace(" ", "_")
            file = folder / f"{stem}.csv"
            data = observations(file, column)
            if expected is None:
                expected = set(data)
            if set(data) != expected:
                raise ValueError(f"{system}/{stem}: mismatched THEval cases")
            means[metric] = fmean(data.values())
            digest.update(f"{system}/{stem}\n".encode() + hashlib.sha256(file.read_bytes()).digest())
            args.extend(["--" + stem.replace("_", "-"), str(file)])
        results[code] = (system, args, means)
    return results, digest.hexdigest(), len(expected or ())


def evaluate(kit: Kit, manifest: Path):
    systems, digest, count = collect(manifest)
    raw, output = kit.work / "raw.csv", kit.work / "scores.csv"
    src = kit.work / "src"
    for code, (_, args, _) in systems.items():
        kit.run(src, "-m", "theval.cli.collect_metrics", "--model", code, "--output", raw, "--append", *args)

    with raw.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if [row["Model"] for row in rows] != list(systems):
        raise ValueError("THEval collection lost or duplicated a system")
    for row in rows:
        for metric, mean in systems[row["Model"]][2].items():
            # Native per-case values and summaries are rounded separately, to at least four decimals.
            if not math.isclose(float(row[metric]), mean, abs_tol=0.000101, rel_tol=0):
                raise ValueError(f"{metric}: THEval summary disagrees with cases")
            if row["Model"] == "GT" and abs(float(row[metric])) <= 1e-9:
                raise ValueError(f"{metric}: zero THEval baseline")

    kit.run(src, "final_score.py", "--metrics", raw, "--output", output, "--precision", "12")
    with output.open(newline="") as file:
        scores = list(csv.DictReader(file))
    if sorted(r["Model"] for r in scores) != sorted(systems):
        raise ValueError("THEval scores lost or duplicated a system")
    for score in scores:
        code = score.pop("Model")
        if code != "GT":
            score.pop("Rank")  # The upstream ranking includes GT.
            values = {k: float(v) for k, v in score.items()}
            if set(values) != set(COLUMNS) | {"Video quality", "Naturalness", "Synchronization", "Final score"}:
                raise ValueError("unexpected THEval columns")
            if not all(map(math.isfinite, values.values())):
                raise ValueError("non-finite THEval score")
            yield {"system": systems[code][0], "reports_sha256": digest, "cases": count, "normalized": values}
