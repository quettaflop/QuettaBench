"""Idempotent GPU-box provisioning; unresolved items print `MISSING: <what>`, exit 1."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from quettabench.config import loader
from quettabench.config.schema import OTHER_ACCELERATORS, ConfigError

REPO = Path(__file__).resolve().parents[1]
CACHE_DIRS = ("vllm", "torch", "hf", "tmp", "models")
NCCL_FLOOR = (2, 28)
NCCL_VERSION = "import torch; print(*torch.cuda.nccl.version(), sep='.')"
SGLANG_VERSION = "import sglang; print(sglang.__version__)"


class Plan:
    def __init__(self, dry):
        self.dry, self.missing, self.env = dry, 0, {}

    def log(self, text):
        print(f"[provision] {text}", file=sys.stderr, flush=True)

    def need(self, what):
        self.log(f"MISSING: {what}")
        self.missing += 1

    def act(self, argv, what, cwd=None):
        """A failure is MISSING `what`."""
        if self.dry:
            return self.log(f"would: {shlex.join(argv)}")
        self.log(f"+ {shlex.join(argv)}")
        if subprocess.run(argv, cwd=cwd, check=False).returncode != 0:
            self.need(what)


def succeeds(argv):
    try:
        return subprocess.run(argv, capture_output=True, check=False).returncode == 0
    except OSError:
        return False


def compute_capability():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        return None
    try:
        return int(float(out.split()[0])) if out.strip() else None
    except ValueError:  # [N/A]: not known
        return None


def nccl_version(py):
    try:
        out = subprocess.run([py, "-c", NCCL_VERSION], capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return None
    return tuple(int(p) for p in out.split(".")[:2]) if out else None


def sglang_version(py):
    """None when py cannot import sglang."""
    try:
        done = subprocess.run([py, "-c", SGLANG_VERSION], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return (done.stdout.strip() or None) if done.returncode == 0 else None


def docker_images(plan, configs):
    """Nothing is pulled."""
    if not shutil.which("docker"):
        return plan.need("docker is not on PATH; hardware.launcher=docker runs the server with it")
    for name, cfg in configs.items():
        image = cfg.engine.image
        if not image:
            plan.need(f"{name}: hardware.launcher=docker needs engine.image")
        elif plan.dry:
            plan.log(f"would: docker image inspect {image}")
        elif succeeds(["docker", "image", "inspect", image]):
            plan.log(f"{name}: docker image ok: {image}")
        else:
            plan.need(f"docker image {image}; pull it with: docker pull {image}")


def machine(plan, prov, docker=False, backend="cuda", engines=("vllm",)):
    """Steps 2 and 3 skipped for docker, 3 for non-cuda. SGLang is checked in the python, never installed."""
    cache = Path(prov["cache_root"])
    if plan.dry:
        plan.log("would: mkdir -p " + " ".join(str(cache / d) for d in CACHE_DIRS))
    else:
        for d in CACHE_DIRS:
            (cache / d).mkdir(parents=True, exist_ok=True)
    plan.env.update(
        {
            "VLLM_CACHE_ROOT": cache / "vllm",
            "XDG_CACHE_HOME": cache / "vllm",
            "TORCHINDUCTOR_CACHE_DIR": cache / "torch",
            "HF_HOME": cache / "hf",
            "TMPDIR": cache / "tmp",
        }
    )

    py = prov.get("py") or "python3"
    plan.env["PYTHON_BIN"] = py
    needs_vllm = any(engine != "sglang" for engine in engines)
    if docker:
        plan.log("vllm: in the docker image" if needs_vllm else "sglang: in the docker image")
    elif needs_vllm:
        if succeeds([py, "-m", "pip", "show", "vllm"]):
            plan.log(f"vllm python ok: {py}")
        elif prov.get("vllm_spec"):
            plan.act(
                [py, "-m", "pip", "install", *shlex.split(prov["vllm_spec"])],
                f"pip install {prov['vllm_spec']!r} failed",
            )
        else:
            plan.need(
                f"no vllm in {py!r}; set hardware.provision.py to a vllm python or "
                "hardware.provision.vllm_spec to install one"
            )
    if "sglang" in engines and not docker:
        version = sglang_version(py)
        if version:
            plan.log(f"sglang python ok: {py} (sglang {version})")
        else:
            plan.need(f"{py!r} cannot import sglang; set hardware.provision.py to a python with sglang installed")

    lib = prov.get("nccl_lib")
    if backend in OTHER_ACCELERATORS:
        if lib:
            raise ConfigError(f"hardware.provision.nccl_lib is CUDA's NCCL; hardware.backend={backend} has none")
        plan.log(f"nccl: not checked on {backend}")
    elif docker:
        plan.log("nccl: in the docker image")
    elif lib:
        if not Path(lib).is_dir():
            plan.need(f"hardware.provision.nccl_lib {lib!r} does not exist")
        plan.env["LD_LIBRARY_PATH"] = lib
    elif (compute_capability() or 0) >= 10 and (nccl_version(py) or (0,)) < NCCL_FLOOR:
        plan.need(
            f"compute capability 10 and up needs NCCL >= 2.28 and {py} has {nccl_version(py)}; set "
            "hardware.provision.nccl_lib to a newer NCCL's lib dir"
        )

    qs = Path(prov.get("quettaserve_dir") or cache / "QuettaServe")
    # A worktree's .git is a file.
    if not (qs / ".git").exists() and prov.get("quettaserve_repo"):
        args = (prov["quettaserve_repo"], str(qs), prov.get("quettaserve_commit") or "")
        options = [a for a in args if a.startswith("-")]
        if options:
            plan.need(f"git would read {options[0]!r} as an option; QuettaServe is not cloned")
            return py, qs
        plan.act(["git", "clone", prov["quettaserve_repo"], str(qs)], f"git clone {prov['quettaserve_repo']} failed")
        if prov.get("quettaserve_commit"):
            plan.act(
                ["git", "-C", str(qs), "checkout", prov["quettaserve_commit"]],
                f"git checkout {prov['quettaserve_commit']} failed",
            )
    return py, qs


def cargo_messages(stdout):
    """cargo's JSON messages; a line that does not parse is not one."""
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except ValueError:
                continue


def bench_binary(plan, name, bench, prov, qs):
    if prov.get("bench_bin") and Path(prov["bench_bin"]).is_file() and os.access(prov["bench_bin"], os.X_OK):
        plan.log(f"{name}: bench bin {prov['bench_bin']}")
        return prov["bench_bin"]
    crate, test = bench["crate"], bench["test"]
    if plan.dry:
        return plan.log(f"would: build {crate}/{test} in {qs}")
    if not (qs / crate / "Cargo.toml").exists():
        return plan.need(
            f"{name} engine: set {name}:hardware.provision.bench_bin, or "
            "hardware.provision.quettaserve_repo, or hardware.provision.quettaserve_dir to a "
            "QuettaServe checkout"
        )
    argv = [
        "cargo",
        "test",
        "-p",
        crate,
        "--test",
        test,
        "--release",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    plan.log(f"+ {shlex.join(argv)}")
    try:
        done = subprocess.run(argv, cwd=qs, text=True, stdout=subprocess.PIPE, check=False)
    except FileNotFoundError:
        return plan.need(f"{name}: cargo executable missing")
    built = None
    for message in cargo_messages(done.stdout):
        if message.get("reason") == "compiler-message":
            print(message["message"].get("rendered") or "", file=sys.stderr, end="")
        # The binary cargo says it built, never an older one left in target/.
        elif (
            message.get("reason") == "compiler-artifact"
            and message["target"]["name"] == test
            and "test" in message["target"].get("kind", ())
        ):
            built = message.get("executable") or built
    if done.returncode:
        return plan.need(f"{name}: cargo build failed")
    if not built:
        return plan.need(f"{name}: cargo built no {test} test binary")
    plan.log(f"{name}: built {built}")
    return built


def git_commit(checkout, ref) -> str | None:
    """The commit ref names in checkout; None for none, and for a ref git could read as an option."""
    # Refused here, not with --end-of-options, which git before 2.30 (Ubuntu 20.04 ships 2.25) reads as a revision.
    if ref.startswith("-"):
        return None
    done = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        text=True,
        capture_output=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else None


def pin_problem(prov, qs) -> str | None:
    """Why the QuettaServe checkout at qs cannot be the commit provision pins."""
    pin = prov["quettaserve_commit"]
    if prov.get("bench_bin"):
        return f"a prebuilt bench_bin cannot show it was built at {pin}; build it from {qs}"
    head = git_commit(qs, "HEAD")
    if not head or head != git_commit(qs, pin):
        return f"{qs} is at {head or 'no commit'}, not the pinned {pin}"
    status = subprocess.run(
        ["git", "-C", str(qs), "status", "--porcelain"], text=True, capture_output=True, check=False
    )
    if status.returncode or status.stdout:
        return f"{qs} has uncommitted changes, so its bench would not be {pin}"
    return None


def run(plan, name, cfg, py, qs):
    """The vLLM line only when the model yaml has no quettaserve: block."""
    missing_before = plan.missing
    prov, bench = cfg.hardware.provision, cfg.engine.extra.get("quettaserve")
    sglang = cfg.engine.name == "sglang"
    binary = revision = None
    if sglang:
        bench = None
        plan.log(f"{name}: sglang run; no QuettaServe bench")
    elif bench:
        qs = Path(prov.get("quettaserve_dir") or qs)
        pin = prov.get("quettaserve_commit")
        clone_skipped = (
            plan.dry and not prov.get("bench_bin") and prov.get("quettaserve_repo") and not (qs / ".git").exists()
        )
        why = pin_problem(prov, qs) if pin and not clone_skipped else None
        if why:
            plan.need(f"{name}: {why}")
        else:
            if pin and not plan.dry:
                revision = git_commit(qs, "HEAD")
            binary = bench_binary(plan, name, bench, prov, qs)
        if not prov.get("quettaserve_checkpoint"):
            plan.need(f"{name} engine checkpoint: set {name}:hardware.provision.quettaserve_checkpoint")
        if bench["family"] == "moe" and not prov.get("quettaserve_config"):
            plan.need(f"{name} moe config: set {name}:hardware.provision.quettaserve_config")
    else:
        plan.log(f"{name}: no quettaserve: block in its model yaml; vLLM side only")
    weights = prov.get("weights")
    if not weights and prov.get("hf_id"):
        weights = Path(prov["cache_root"]) / "models" / name
        if weights.is_dir() and any(weights.iterdir()):
            plan.log(f"{name}: weights {weights}")
        else:
            plan.act(
                [
                    py,
                    "-m",
                    "huggingface_hub.commands.huggingface_cli",
                    "download",
                    prov["hf_id"],
                    "--local-dir",
                    str(weights),
                ],
                f"{name}: hf download {prov['hf_id']} failed (HF_TOKEN set?)",
            )
    elif not weights:
        plan.need(
            f"{name} weights: set {name}:hardware.provision.weights=<dir> or "
            f"{name}:hardware.provision.hf_id=<hf-repo-id>"
        )
    if plan.missing != missing_before:
        return []
    yaml_path = f"configs/runs/{name}.yaml"
    engine_set = ["--set", "engine.name=sglang"] if sglang else []
    lines = [shlex.join(["qbench", "run", yaml_path, *engine_set, "--set", f"engine.model={weights}"])]
    if bench:
        qs_sets = [
            ("engine.name", "quettaserve"),
            ("engine.model", prov.get("quettaserve_checkpoint")),
            ("engine.extra.bench_bin", binary),
            ("provenance.engine_sha", revision),
            ("engine.extra.quettaserve_config", prov.get("quettaserve_config")),
        ]
        lines.append(
            shlex.join(["qbench", "run", yaml_path, *[a for k, v in qs_sets if v for a in ("--set", f"{k}={v}")]])
        )
    return lines


def split_sets(items, stems):
    """A RUN: prefix must name the stem of a run yaml given."""
    common: list[str] = []
    scoped: dict[str, list[str]] = {}
    for item in items:
        key, sep, value = item.partition("=")
        stem, colon, path = key.partition(":")
        if colon and stem not in stems:
            raise ConfigError(f"--set {item!r}: {stem} is not the stem of a run yaml given ({', '.join(stems)})")
        if colon:
            scoped.setdefault(stem, []).append(f"{path}{sep}{value}")
        else:
            common.append(item)
    return common, scoped


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="just provision", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_yaml", nargs="+", help="configs/runs/<name>.yaml to provision for")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="[RUN:]K=V",
        help="override a Config path; a RUN: prefix scopes it to the run yaml of that stem",
    )
    ap.add_argument(
        "--backend",
        choices=("local", "docker"),
        help="sets hardware.launcher for every run; docker skips the vLLM and NCCL steps "
        "and only checks that each engine.image exists locally",
    )
    ap.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    ap.add_argument("--env-file", default=str(REPO / ".env"), help="where a complete pass writes the environment")
    a = ap.parse_args(argv)
    try:
        common, scoped = split_sets(a.overrides, [Path(p).stem for p in a.run_yaml])
    except ConfigError as e:
        ap.error(str(e))
    if a.backend:
        common.append(f"hardware.launcher={a.backend}")
    plan = Plan(a.dry_run)
    configs = {}
    for path in a.run_yaml:
        name = Path(path).stem
        try:
            points = loader.load(path, ["allow_unverified=true", *common, *scoped.get(name, [])])
        except (ConfigError, ValueError) as e:
            plan.need(str(e))
            continue
        if len(points) > 1:
            plan.need(
                f"{path}: a matrix of {len(points)} points; provision a run yaml without matrix: for the same model"
            )
            continue
        configs[name] = points[0]
    if not configs:
        return 1
    docker = {n: c for n, c in configs.items() if c.hardware.launcher == "docker"}
    if docker:
        docker_images(plan, docker)
    first = next(iter(configs.values())).hardware
    local = [cfg for name, cfg in configs.items() if name not in docker] or configs.values()
    engines = {cfg.engine.name for cfg in local}
    py, qs = machine(plan, first.provision, len(docker) == len(configs), first.backend, engines)
    lines = [line for name, cfg in configs.items() for line in run(plan, name, cfg, py, qs) or ()]
    if plan.missing:
        plan.log("provisioning incomplete; resolve the MISSING items above")
        return 1
    if plan.dry:
        plan.log("dry run: plan only, nothing written")
        return 0
    Path(a.env_file).write_text("".join(f"{k}={v}\n" for k, v in plan.env.items()))
    plan.log(f"wrote {a.env_file}; next:")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
