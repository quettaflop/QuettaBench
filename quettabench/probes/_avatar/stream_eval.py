"""Re-score reviewed StreamEval avatar observations without invoking a judge or video provider."""

import json
import math
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

REVISION = "e3babc20b83457dfc02914e2b64172401cdc833c"
GROUP = "avatar_performance"
METRICS = ("visual_quality", "av_sync", "stability", "following", "identity")
STRATA = (15000, 30000, 60000, 120000, 300000)
REPEATS = 3


def inputs(path: Path):
    spec = json.loads(path.read_text())
    if (
        not isinstance(spec, dict)
        or set(spec) - {"media", "observations"}
        or not isinstance(spec.get("observations"), list)
    ):
        raise ValueError("expected an observations list and optional media directory")
    root = path.parent.resolve()
    files = []
    for value in spec["observations"]:
        if not isinstance(value, str) or Path(value).is_absolute():
            raise ValueError("use relative observation paths")
        file = (root / value).resolve(strict=True)
        if not file.is_relative_to(root) or file.suffix != ".json" or not file.is_file():
            raise ValueError("expected observation JSON inside the evidence root")
        if file in files:
            raise ValueError("duplicate observation path")
        files.append(file)
    media = (root / spec["media"]).resolve(strict=True) if "media" in spec else None
    if media is not None and not media.is_dir():
        raise ValueError("expected a local StreamEval media directory")
    return root, files, media


def aggregate(plans, reports, aggregate_roster):
    metrics = {}
    for name in METRICS:
        # The upstream leaderboard uses public_dev as the non-calibration flag for all full-roster cases.
        cases = [
            dict(
                case_id=p["case_id"],
                group=p["group"],
                input_profile=p["input_profile"],
                split="public_dev",
                source_family_id=p["source_family_id"],
                duration_ms=p["duration_ms"],
                applicable=bool(p["metrics"][name]["denominator"]),
            )
            for p in plans
        ]
        rows = [dict(case_id=r["case_id"], repeat=r["repeat"], **r["metrics"][name]) for r in reports]
        summary = aggregate_roster(cases, rows, duration_strata_ms=STRATA, repetitions=REPEATS)
        metrics[name] = {k: summary[k] for k in ("status", "expected_ranking_runs", "observed_ranking_runs")}
        if summary["status"] == "complete":
            value = summary["score"]
            if not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"{name} outside the StreamEval scale")
            metrics[name]["score"] = value
    return metrics


def frozen_system(reports):
    systems = {(r["system_id"], r["system_config_sha256"]) for r in reports}
    if len(systems) != 1 or len({r["job_id"] for r in reports}) != len(reports):
        raise ValueError("expected unique repeats for a single frozen system")
    return systems.pop()


def review(path: Path, work: Path):
    # This subprocess runs from an archive of the pinned checkout, in its own CPU environment.
    sys.path.insert(0, str(Path.cwd()))
    source = import_module("streameval.benchmark.dataset").Benchmark
    plan = import_module("streameval.scoring.plan")
    score = import_module("streameval.scoring.report").score_prepared_run
    calculation = import_module("streameval.scoring.calculation")
    root, files, media = inputs(path)
    bench = source(data=media or work)
    ids = sorted(k for k, v in bench.cases.items() if v["group"] == GROUP)
    counts = Counter(bench.cases[k]["duration_ms"] for k in ids)
    if counts != {k: 12 for k in STRATA}:
        raise ValueError("unexpected StreamEval avatar roster")
    manifest, plans, jobs = plan.prepare_files(
        bench.root / "cases.jsonl", bench.root / "oracles.jsonl", population="full", repetitions=REPEATS, case_ids=ids
    )
    prep = work / "preparation"
    plan.write_preparation(prep, manifest, plans, jobs)
    result = {
        "group": GROUP,
        "cases_by_duration_ms": dict(counts),
        "expected_jobs": len(jobs),
        "jobs_sha256": manifest["jobs_sha256"],
        "plans_sha256": manifest["plans_sha256"],
        "assets": len({a for k in ids for a in bench.cases[k]["asset_ids"]}),
        "media_check": "not_requested",
        "official_evaluation": False,
        "provisional": True,
        "latency": "requires independent presentation receipts",
    }
    if media is not None:
        issues = bench.check(ids)
        if issues:
            raise ValueError(f"{len(issues)} missing or mismatched StreamEval assets")
        result["media_check"] = "verified"
    if not files:
        return dict(result, kind="roster_only", job_ids=[job["job_id"] for job in jobs])

    reports = [score(prep, observation, evidence_root=root) for observation in files]
    system, config = frozen_system(reports)
    return dict(
        result,
        kind="prepared_observations",
        system=system,
        system_config_sha256=config,
        observations={r["job_id"]: r["observations_sha256"] for r in reports},
        metrics=aggregate(plans, reports, calculation.aggregate_roster),
    )


def evaluate(kit, manifest: Path):
    inputs(manifest)
    target = kit.work / "review.json"
    kit.run(kit.work / "src", Path(__file__).resolve(), manifest.resolve(), target)
    yield json.loads(target.read_text())


if __name__ == "__main__":
    output = Path(sys.argv[2])
    output.write_text(json.dumps(review(Path(sys.argv[1]), output.parent), allow_nan=False))
