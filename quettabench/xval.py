"""qbench xval: one run yaml on several engines, the same plan on each, then every engine against the first."""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from quettabench import cli, compare, runner
from quettabench.config import env_map, loader
from quettabench.config.schema import ConfigError, default_values, flatten
from quettabench.engines import base as adapters, launcher
from quettabench.engines.base import UnsupportedField
from quettabench.workloads import traces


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
        named = [str(loader.parse_set(s)[1]) for s in self.shared if s.partition("=")[0].strip() == "run_name"]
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
    withheld: str = ""  # why --report-only cannot rank the runs on disk

    def dirs(self, results_dir):
        return [Path(results_dir) / cfg.run_name for cfg in self.configs]

    def check_setup(self, configs=None, held=""):
        """Refuse the point unless every engine's config shares the reference's setup and meets what xval asks of a
        point: the yaml's Configs, or with configs those its runs on disk recorded. A grid point pairs cells against a
        vLLM slope baseline (compare's grid contract), so vLLM is its reference."""
        configs = configs or [cfg.to_dict() for cfg in self.configs]
        # A path an older run.json lacks reads as its default, as compare reads it.
        flat = [{**default_values(), **dict(flatten(c))} for c in configs]
        ref, where = flat[0], f"xval {self.name}{held}"
        if ref["mode.grid"] and ref["engine.name"] != "vllm":
            raise ConfigError(f"{where}: a grid point pairs cells against vLLM's; put vllm first in --engines")
        if any(c["mode.goodput_sweep"] for c in flat):
            raise ConfigError(f"{where}: mode.goodput_sweep measures a sweep, not a paired serving point")
        if not ref["mode.grid"] and not ref["mode.pin_sampling"]:
            # Each engine applies the model's generation_config to what a request leaves out, by its own rules.
            raise ConfigError(f"{where}: a serve point needs mode.pin_sampling=true")
        if not ref["mode.grid"] and ref["engine.settings"] != "matched":
            # Each engine sizes its own KV pool and scheduler limits otherwise, which compare would then withhold.
            raise ConfigError(f"{where}: a serve point needs engine.settings=matched")
        if not ref["mode.grid"] and ref["engine.cudagraph"] and ref["engine.graph_max_batch"] is None:
            # With graphs on, both engines must capture the same largest decode batch; unset, each picks its own.
            raise ConfigError(f"{where}: a serve point needs engine.graph_max_batch")
        if ref["workload.kind"] == "sessions" and ref["mode.duration_s"] > 0 and ref["workload.salt_run"] is None:
            # Each run would draw its own salt, so the engines' prompts would differ by the salt text.
            raise ConfigError(f"{where}: a recycled session point needs workload.salt_run set")
        self.refuse_unshared(configs, held)

    def refuse_unshared(self, configs, held=""):
        """Refuse the point when an engine's config, the yaml's or the one its run.json holds, sets the shared setup
        apart from the reference's."""
        ref = configs[0]
        for cfg, config in zip(self.configs[1:], configs[1:]):
            diff = compare.setup_diff(ref, config)
            if compare.runtime_env(ref) != compare.runtime_env(config):
                diff.append("engine.env: runtime settings differ")
            if diff:
                raise ConfigError(
                    f"xval {self.name}: {cfg.engine.name} and {self.configs[0].engine.name}{held} differ in their "
                    "shared setup: " + "; ".join(diff)
                )

    def recorded_configs(self, results_dir):
        configs = []
        for out in self.dirs(results_dir):
            try:
                doc = json.loads((out / "run.json").read_text())
                config = (doc.get("config") or {}) if isinstance(doc, dict) else None
                if not isinstance(config, dict):
                    raise ValueError("its config is not a mapping")
                configs.append(config)
            except (OSError, ValueError) as e:
                raise ConfigError(f"{out}/run.json: cannot read the config it recorded: {e}") from None
        return configs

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
        if self.withheld:
            raise ConfigError(self.withheld)
        dirs = self.dirs(results_dir)
        allow = values.get("compare.allow_method_mismatch", False)
        missing = [d.name for d in dirs if not (d / "run.json").is_file()]
        doc: dict = {"engines": [cfg.engine.name for cfg in self.configs], "runs": [str(d) for d in dirs]}
        if missing:
            doc["missing"] = missing
            return f"XVAL {self.name}: no run.json in {', '.join(missing)}; nothing to compare\n", doc, False
        runs = [compare.ServeRun.read(d) for d in dirs]
        for cfg, run in zip(self.configs, runs):
            requested = cfg.engine.name
            saved = run.recorded_engines()
            if saved != {requested}:
                found = ", ".join(sorted(saved)) or "unknown"
                reason = f"{run.path.name}: requested engine {requested}, recorded {found}"
                doc["withheld"] = reason
                return f"XVAL {self.name}: {reason}\n", doc, False
        if self.configs[0].mode.grid:
            text, doc["pairs"], complete = "", [], True
            for cfg, d in zip(self.configs[1:], dirs[1:]):
                pairing = compare.pair_paths(d, dirs[0], values, allow)
                text += f"XVAL {self.name}: {cfg.engine.name} cells against {self.configs[0].engine.name}\n"
                text += compare.render(pairing)
                doc["pairs"].append(compare.report_json(pairing))
                complete = complete and bool(pairing.rows) and all(r["ratio"] is not None for r in pairing.rows)
            return text, doc, complete
        if not all(run.is_serve for run in runs):
            return f"XVAL {self.name}: not every run is a serve run\n", doc, False
        serving = compare.ServingComparison.of(runs, allow)
        doc["serving"] = serving.to_json()
        return f"XVAL {self.name}\n" + serving.render(), doc, serving.complete


def stored_traces(results_dir, unverified=None):
    """--report-only's trace resolver: the sidecar a run's run.json in results_dir records, checked as a trace root's
    is, so a report reads no trace root and stands on the version each run replayed. A missing run is reported by
    the point, and so is one whose run.json cannot be read; an existing run must identify the requested trace."""

    unverified = {} if unverified is None else unverified

    def resolve(root, spec, run_name):
        try:
            doc = json.loads((Path(results_dir) / run_name / "run.json").read_text())
        except (OSError, ValueError):
            return None
        config = doc.get("config") if isinstance(doc, dict) else None
        if not isinstance(config, dict) or config.get("trace") is None:
            unverified[run_name] = f"{run_name}: run.json has no trace sidecar to verify {spec}"
            return None
        sidecar = config["trace"]
        file = sidecar.get("file") if isinstance(sidecar, dict) else ""
        sidecar = traces.check_sidecar(sidecar, traces.sidecar_key(file))
        name, sha = traces.parse_spec(spec)
        if sidecar["name"] != name or not sidecar["sha256"].startswith(sha or ""):
            raise ConfigError(f"{run_name} replayed {sidecar['name']}@{sidecar['sha256']}, not {spec}")
        pin = f"{sidecar['name']}@{sidecar['sha256']}"
        workload = config.get("workload", {})
        if not isinstance(workload, dict):
            raise ConfigError(f"{run_name}: config.workload must be an object")
        provenance = doc.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ConfigError(f"{run_name}: provenance must be an object")
        recorded = workload.get("trace")
        measured = provenance.get("trace_sha256")
        if recorded is not None and recorded != pin:
            raise ConfigError(f"{run_name}: workload.trace {recorded!r} disagrees with its recorded sidecar {pin}")
        if measured is not None and measured != sidecar["sha256"]:
            raise ConfigError(
                f"{run_name}: provenance.trace_sha256 {measured!r} disagrees with its recorded sidecar {pin}"
            )
        return sidecar

    return resolve


def plan_points(run_yaml, engines, sets, allow_unverified, recorded_in=None) -> list[Point]:
    """Load the yaml once per engine, each named trace resolved once for all of them; the matrix is the same for each,
    so the n-th Config of every engine is the same point. With recorded_in (--report-only) each run's trace is the one
    its run.json there records, and only the points whose runs are all there are held to one setup: the report names
    the runs that are missing."""
    unverified: dict[str, str] = {}
    resolve = loader.catalog() if recorded_in is None else stored_traces(recorded_in, unverified)
    per_engine = [
        loader.load(
            run_yaml,
            sets.for_engine(e, run_yaml, allow_unverified),
            resolve=resolve,
            report_missing=recorded_in is not None,
        )
        for e in engines
    ]
    if len({len(cfgs) for cfgs in per_engine}) != 1:
        raise ConfigError(f"xval: the engines expand {run_yaml} into different matrices; set matrix axes for all")
    first = f"{sets.base_name(run_yaml)}-{engines[0]}"
    points = [Point(sets.base_name(run_yaml) + cfgs[0].run_name[len(first) :], cfgs) for cfgs in zip(*per_engine)]
    for i, point in enumerate(points):
        if recorded_in is None:
            point.check_setup()
        elif why := next((unverified[d.name] for d in point.dirs(recorded_in) if d.name in unverified), None):
            points[i] = replace(point, withheld=why)
        elif all((d / "run.json").is_file() for d in point.dirs(recorded_in)):
            try:
                recorded = point.recorded_configs(recorded_in)
                point.check_setup()
                point.check_setup(recorded, " runs on disk")
            except ConfigError as e:
                points[i] = replace(point, withheld=str(e))
    return points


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
    ap.add_argument("--allow-unverified", action="store_true", help="as qbench run: a model whose yaml says unverified")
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
        recorded_in = args.results_dir if args.report_only else None
        points = plan_points(args.run_yaml, engines, sets, args.allow_unverified, recorded_in)
        if not args.report_only:
            for point in points:
                point.preflight(args.results_dir)
        configs = [cfg for point in points for cfg in point.configs]
        if args.dry_run:
            runner.run_configs(configs, dry=True, results_dir=args.results_dir)
            return 0
        # The runner goes on past a run that fails, printing it as it fails: one engine failing a plan is a result.
        failed = (
            []
            if args.report_only
            else runner.run_configs(configs, results_dir=args.results_dir, overwrite=args.overwrite)
        )
    except (ConfigError, UnsupportedField) as e:
        sys.exit(str(e))

    values = env_map.read_env(only=compare.ENV)
    out_dir = Path(args.results_dir) / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    complete = True
    for point in points:
        try:
            text, doc, point_complete = point.report(args.results_dir, values)
        except ConfigError as e:
            # A record compare cannot read withholds its own point; the other points still report.
            doc = {"engines": [cfg.engine.name for cfg in point.configs], "withheld": str(e)}
            text, point_complete = f"XVAL {point.name}: withheld: {e}\n", False
        complete = complete and point_complete
        print(text, end="")
        (out_dir / f"xval-{point.name}.json").write_text(json.dumps(doc, indent=2) + "\n")
    return 0 if complete and not failed else 1


if __name__ == "__main__":
    cli.unwind_on_signals()
    sys.exit(main())
