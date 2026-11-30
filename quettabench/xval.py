"""qbench xval: one run yaml on several engines, the same plan on each, then every engine against the first."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from quettabench import cli, compare, runner
from quettabench.config import env_map, loader
from quettabench.config.schema import ConfigError
from quettabench.engines import base as adapters, launcher
from quettabench.engines.base import UnsupportedField


@dataclass(frozen=True)
class EngineSets:
    """The --set values every engine gets, and the ones an `<engine>:` prefix gives one engine only."""

    shared: tuple
    scoped: dict

    @classmethod
    def parse(cls, items, engines):
        """A scoped path must be one the engine owns (compare.ENGINE_OWNED): a shared setting set differently per
        engine would decide the comparison instead of the engines."""
        shared: list[str] = []
        scoped: dict[str, list[str]] = {e: [] for e in engines}
        for item in items:
            head, colon, rest = item.partition(":")
            prefixed = bool(colon) and "=" not in head and "." not in head
            path = (rest if prefixed else item).partition("=")[0].strip()
            if path in ("engine.name", "allow_unverified"):
                raise ConfigError(f"--set {item!r}: xval sets {path} itself (--engines, --allow-unverified)")
            if not prefixed:
                shared.append(item)
            elif head not in scoped:
                raise ConfigError(f"--set {item!r}: {head} is not in --engines ({', '.join(engines)})")
            elif compare.owned_by_engine(path):
                scoped[head].append(rest)
            else:
                raise ConfigError(
                    f"--set {item!r}: {path} is part of the setup every engine shares; set it without the "
                    f"{head}: prefix, or per engine only under {', '.join(compare.ENGINE_OWNED)}"
                )
        return cls(tuple(shared), scoped)

    def base_name(self, run_yaml):
        named = [s.partition("=")[2].strip() for s in self.shared if s.partition("=")[0].strip() == "run_name"]
        return named[-1] if named else Path(run_yaml).stem

    def for_engine(self, engine, run_yaml, allow_unverified):
        rest = [s for s in self.shared if s.partition("=")[0].strip() != "run_name"]
        own = [f"engine.name={engine}", f"run_name={self.base_name(run_yaml)}-{engine}"]
        return [*rest, *self.scoped[engine], *own, *(["allow_unverified=true"] if allow_unverified else [])]


@dataclass(frozen=True)
class Point:
    """One matrix point: a Config per engine, in --engines order, the first being the reference."""

    name: str
    configs: tuple

    def dirs(self, results_dir):
        return [Path(results_dir) / cfg.run_name for cfg in self.configs]

    def check_setup(self):
        """Refuse the point unless every engine's Config shares the reference's setup. A grid point pairs cells
        against a vLLM slope baseline (compare's grid contract), so vLLM is its reference."""
        ref = self.configs[0]
        if ref.mode.grid and ref.engine.name != "vllm":
            raise ConfigError(f"xval {self.name}: a grid point pairs cells against vLLM's; put vllm first in --engines")
        if not ref.mode.grid and not ref.mode.pin_sampling:
            # Each engine applies the model's generation_config to what a request leaves out, by its own rules.
            raise ConfigError(f"xval {self.name}: a serve point needs mode.pin_sampling=true")
        if ref.workload.kind == "sessions" and ref.mode.duration_s > 0 and ref.workload.salt_run is None:
            # Each run would draw its own salt, so the engines' prompts would differ by the salt text.
            raise ConfigError(f"xval {self.name}: a recycled session point needs workload.salt_run set")
        for cfg in self.configs[1:]:
            diff = compare.setup_diff(ref.to_dict(), cfg.to_dict())
            if diff:
                raise ConfigError(
                    f"xval {self.name}: {cfg.engine.name} and {ref.engine.name} differ in their shared setup: "
                    + "; ".join(diff)
                )

    def preflight(self, results_dir):
        """Build every engine's launch, docker argv included, before the first one starts, so a setting one engine
        refuses costs no GPU time on the others."""
        for cfg, out in zip(self.configs, self.dirs(results_dir)):
            adapter = adapters.get(cfg.engine.name)
            spec = adapter.translate(cfg, out)
            if runner.in_docker(cfg, adapter):
                launcher.docker_argv(spec, cfg, cfg.hardware.visible_devices or "0", out)

    def report(self, results_dir, values) -> tuple[str, dict, bool]:
        """A grid point pairs each engine's cells with the reference's; a serve point is one serving table. The flag
        says whether every engine's numbers are in the report."""
        dirs = self.dirs(results_dir)
        allow = values.get("compare.allow_method_mismatch", False)
        missing = [d.name for d in dirs if not (d / "run.json").is_file()]
        doc: dict = {"engines": [cfg.engine.name for cfg in self.configs], "runs": [str(d) for d in dirs]}
        if missing:
            doc["missing"] = missing
            return f"XVAL {self.name}: no run.json in {', '.join(missing)}; nothing to compare\n", doc, False
        if self.configs[0].mode.grid:
            text, doc["pairs"], complete = "", [], True
            for cfg, d in zip(self.configs[1:], dirs[1:]):
                pairing = compare.pair_paths(d, dirs[0], values, allow)
                text += f"XVAL {self.name}: {cfg.engine.name} cells against {self.configs[0].engine.name}\n"
                text += compare.render(pairing)
                doc["pairs"].append(compare.report_json(pairing))
                complete = complete and bool(pairing.rows) and pairing.comparable
            return text, doc, complete
        serving = compare.serving_of(dirs, allow)
        if serving is None:
            return f"XVAL {self.name}: not every run is a serve run\n", doc, False
        doc["serving"] = serving.to_json()
        return f"XVAL {self.name}\n" + serving.render(), doc, serving.complete


def plan_points(run_yaml, engines, sets, allow_unverified) -> list[Point]:
    """Load the yaml once per engine; the matrix is the same for each, so the n-th Config of every engine is the
    same point."""
    per_engine = [loader.load(run_yaml, sets.for_engine(e, run_yaml, allow_unverified)) for e in engines]
    if len({len(cfgs) for cfgs in per_engine}) != 1:
        raise ConfigError(f"xval: the engines expand {run_yaml} into different matrices; set matrix axes for all")
    first = f"{sets.base_name(run_yaml)}-{engines[0]}"
    points = [Point(sets.base_name(run_yaml) + cfgs[0].run_name[len(first) :], cfgs) for cfgs in zip(*per_engine)]
    for point in points:
        point.check_setup()
    return points


def run_each(points, results_dir, allow_unverified) -> list[str]:
    """Run every Config in turn. One engine failing a plan is itself a result, so a run that stops (sys.exit, a
    server that never came up, any error) is recorded and the next run goes ahead."""
    failed = []
    for cfg in (cfg for point in points for cfg in point.configs):
        try:
            runner.run_configs([cfg], results_dir=results_dir, allow_unverified=allow_unverified)
        except SystemExit as stop:
            if stop.code not in (None, 0):
                failed.append(f"{cfg.run_name}: {stop.code}")
        except Exception as e:  # noqa: BLE001 -- the next engine still runs; the error is reported below
            failed.append(f"{cfg.run_name}: {type(e).__name__}: {e}")
    return failed


def engine_list(text, ap):
    engines = [e.strip() for e in text.split(",") if e.strip()]
    if len(engines) < 2 or len(set(engines)) != len(engines):
        ap.error("--engines takes two or more different engines, the reference first: vllm,sglang")
    for name in engines:
        try:
            adapter = adapters.get(name)
        except ValueError as e:
            ap.error(f"--engines: {e}")
        if not adapter.benchmarked:
            ap.error(f"--engines: {name} scores outputs and is not an engine to benchmark")
    return engines


def parser():
    ap = argparse.ArgumentParser(prog="qbench xval", description=__doc__)
    ap.add_argument("run_yaml", help="configs/runs/<name>.yaml")
    ap.add_argument("--engines", required=True, help="comma-separated, the reference first: vllm,sglang")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="[ENGINE:]K=V",
        help="override one Config path for every engine, or with an engine prefix one engine-owned path for that "
        "engine only (sglang:engine.image=...)",
    )
    ap.add_argument("--results-dir", default="results", help="parent of each engine's <run>/ (default results)")
    ap.add_argument("--allow-unverified", action="store_true", help="as qbench run; the runs are marked")
    ap.add_argument("--overwrite", action="store_true", help="empty each results/<run>/ that already holds a run")
    ap.add_argument("--dry-run", action="store_true", help="print every engine's Config and LaunchSpec; start nothing")
    ap.add_argument("--report-only", action="store_true", help="compare the runs already in results/; start nothing")
    return ap


def main(argv=None):
    """Exit 1 when a run failed or a point's report is not complete (a run missing, a ratio withheld)."""
    ap = parser()
    args = ap.parse_args(argv)
    if args.dry_run and args.report_only:
        ap.error("--dry-run and --report-only both start nothing; pick one")
    if args.overwrite and (args.dry_run or args.report_only):
        ap.error("--overwrite empties run dirs before running; drop it with --dry-run or --report-only")
    engines = engine_list(args.engines, ap)
    try:
        sets = EngineSets.parse(args.overrides, engines)
        points = plan_points(args.run_yaml, engines, sets, args.allow_unverified)
        for point in points:
            point.preflight(args.results_dir)
        configs = [cfg for point in points for cfg in point.configs]
        if args.dry_run:
            return runner.run_configs(configs, dry=True, results_dir=args.results_dir)
        if not args.report_only:
            runner.prepare_runs(configs, args.results_dir, args.overwrite)
    except (ConfigError, UnsupportedField) as e:
        sys.exit(str(e))
    failed = [] if args.report_only else run_each(points, args.results_dir, args.allow_unverified)

    values = env_map.read_env(only=compare.ENV)
    out_dir = Path(args.results_dir) / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    complete = True
    for point in points:
        text, doc, point_complete = point.report(args.results_dir, values)
        complete = complete and point_complete
        print(text, end="")
        (out_dir / f"xval-{point.name}.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("".join(f"XVAL RUN FAILED {f}\n" for f in failed), end="")
    return 0 if complete and not failed else 1


if __name__ == "__main__":
    cli.unwind_on_signals()
    sys.exit(main())
