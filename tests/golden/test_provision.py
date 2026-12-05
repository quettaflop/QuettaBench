"""Golden: the provision plan text for the run yamls."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from quettabench import provision
from tests.golden._harness import RUNS, check_json


def run_dry_provision(names, scoped):
    with tempfile.TemporaryDirectory() as tmp:
        fake_py = Path(tmp, "vllm-python")
        fake_py.write_text("#!/bin/sh\nexit 0\n")
        fake_py.chmod(0o755)
        argv = [
            *(str(RUNS / f"{n}.yaml") for n in names),
            "--dry-run",
            "--env-file",
            f"{tmp}/qbench.env",
            "--set",
            f"hardware.provision.cache_root={tmp}/cache",
            "--set",
            f"hardware.provision.py={fake_py}",
        ]
        argv += [a for item in scoped for a in ("--set", item.replace("<TMP>", tmp))]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(provision, "compute_capability", return_value=None),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = provision.main(argv)
        leftovers = sorted(p.name for p in Path(tmp).iterdir() if p != fake_py)
    return {
        "rc": rc,
        "stdout": out.getvalue(),
        "stderr": err.getvalue().replace(tmp, "<TMP>").splitlines(),
        "files_left_behind": leftovers,
    }


class ProvisionPlanGolden(unittest.TestCase):
    def test_dry_run_plans(self):
        record = {
            "gaps": run_dry_provision(
                ["llama", "qwen3", "deepseek"],
                [
                    "deepseek:hardware.provision.quettaserve_checkpoint=/ckpt/ds-0731-tp8-fp4",
                    "qwen3:hardware.provision.weights=/weights/qwen3",
                    "deepseek:hardware.provision.hf_id=deepseek-ai/DeepSeek-V4-Flash",
                ],
            ),
            "complete": run_dry_provision(
                ["qwen3"],
                [
                    "qwen3:hardware.provision.bench_bin=<TMP>/vllm-python",
                    "qwen3:hardware.provision.quettaserve_checkpoint=/ckpt/qwen3",
                    "qwen3:hardware.provision.weights=/weights/qwen3",
                ],
            ),
        }
        self.assertEqual(record["gaps"]["rc"], 1)
        self.assertEqual(record["complete"]["rc"], 0)
        check_json(self, "bootstrap_plan", record)

    def test_a_model_without_quettaserve_provisions_the_vllm_side_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp, "vllm-python")
            fake_py.write_text("#!/bin/sh\nexit 0\n")
            fake_py.chmod(0o755)
            out, err = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(provision, "compute_capability", return_value=None),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                rc = provision.main(
                    [
                        str(RUNS / "llama.yaml"),
                        "--env-file",
                        f"{tmp}/qbench.env",
                        "--set",
                        f"hardware.provision.cache_root={tmp}/cache",
                        "--set",
                        f"hardware.provision.py={fake_py}",
                        "--set",
                        "llama:hardware.provision.weights=/weights/llama",
                    ]
                )
        self.assertEqual(rc, 0, err.getvalue())
        self.assertNotIn("MISSING", err.getvalue())
        self.assertEqual(
            out.getvalue().splitlines(), ["qbench run configs/runs/llama.yaml --set engine.model=/weights/llama"]
        )

    def test_sglang_python(self):
        # The python imports sglang only when it can; it has no vllm, and pip would fail if anything were installed.
        script = '#!/bin/sh\n[ "$1" = "-c" ] && [ -n "$SGLANG_OK" ] && echo 0.5.22 && exit 0\nexit 1\n'
        for importable in (True, False):
            with self.subTest(importable=importable), tempfile.TemporaryDirectory() as tmp:
                py = Path(tmp, "sglang-python")
                py.write_text(script.replace("$SGLANG_OK", "x" if importable else ""))
                py.chmod(0o755)
                argv = [str(RUNS / "llama.yaml"), "--env-file", f"{tmp}/qbench.env", "--set", "engine.name=sglang"]
                for key, value in (("cache_root", f"{tmp}/cache"), ("py", py), ("vllm_spec", "vllm==0.31.0")):
                    argv += ["--set", f"hardware.provision.{key}={value}"]
                argv += ["--set", "llama:hardware.provision.weights=/w"]
                out, err = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(provision, "compute_capability", return_value=None),
                    contextlib.redirect_stdout(out),
                    contextlib.redirect_stderr(err),
                ):
                    rc = provision.main(argv)
                log = err.getvalue().replace(tmp, "<TMP>")
            self.assertNotIn("pip install", log)
            if importable:
                self.assertEqual(rc, 0, log)
                self.assertIn("sglang python ok: <TMP>/sglang-python (sglang 0.5.22)", log)
                self.assertNotIn("vllm", log.replace("<TMP>/cache/vllm", ""))
                self.assertIn(
                    "run configs/runs/llama.yaml --set engine.name=sglang --set engine.model=/w", out.getvalue()
                )
            else:
                self.assertEqual(rc, 1)
                self.assertIn("'<TMP>/sglang-python' cannot import sglang", log)

    def test_a_refused_run_yaml_is_missing(self):
        record = run_dry_provision(["qwen"], [])
        self.assertEqual(record["rc"], 1)
        self.assertIn("attention=hybrid needs kv_bytes_per_token", record["stderr"][0])
        self.assertTrue(record["stderr"][0].startswith("[provision] MISSING: "))

    def test_unmatched_scoped_set(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            provision.main([str(RUNS / "llama.yaml"), "--dry-run", "--set", "lama:hardware.provision.weights=/w"])
        self.assertIn("lama is not the stem of a run yaml given (llama)", err.getvalue())

    def test_a_matrix_run_yaml_is_missing(self):
        with mock.patch.object(provision.loader, "load", return_value=[mock.Mock()] * 2):
            record = run_dry_provision(["llama"], [])
        self.assertEqual(record["rc"], 1)
        self.assertIn("a matrix of 2 points", record["stderr"][0])


class DockerCheck(unittest.TestCase):
    def provision(self, run, *extra, docker="/usr/bin/docker", inspect_ok=False):
        calls = []

        def succeeds(argv):
            calls.append(argv)
            return inspect_ok if argv[:3] == ["docker", "image", "inspect"] else True

        err = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(provision.shutil, "which", return_value=docker),
            mock.patch.object(provision, "succeeds", side_effect=succeeds),
            mock.patch.object(provision.subprocess, "run") as run_cmd,
            mock.patch.object(provision, "compute_capability", return_value=None),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(err),
        ):
            provision.main(
                [
                    *(str(RUNS / f"{r}.yaml") for r in run.split(",")),
                    "--env-file",
                    f"{tmp}/qbench.env",
                    "--set",
                    f"hardware.provision.cache_root={tmp}/cache",
                    "--set",
                    "hardware.backend=cuda",
                    "--set",
                    "hardware.link_profile=nvlink",
                    *extra,
                ]
            )
        self.assertFalse(any("pull" in c.args[0] for c in run_cmd.call_args_list))
        return err.getvalue().splitlines(), calls

    def test_missing_image_prints_the_pull_command(self):
        lines, calls = self.provision("llama-tp1-docker")
        self.assertIn(
            "[provision] MISSING: docker image vllm/vllm-openai:v0.26.0; "
            "pull it with: docker pull vllm/vllm-openai:v0.26.0",
            lines,
        )
        self.assertIn(["docker", "image", "inspect", "vllm/vllm-openai:v0.26.0"], calls)
        self.assertEqual([c for c in calls if "pip" in c], [])
        self.assertIn("[provision] vllm: in the docker image", lines)

    def test_present_image_and_no_docker(self):
        lines, _ = self.provision("llama-tp1-docker", inspect_ok=True)
        self.assertIn("[provision] llama-tp1-docker: docker image ok: vllm/vllm-openai:v0.26.0", lines)
        lines, calls = self.provision("llama-tp1-docker", docker=None)
        self.assertIn(
            "[provision] MISSING: docker is not on PATH; hardware.launcher=docker runs the server with it", lines
        )
        self.assertEqual([c for c in calls if c[0] == "docker"], [])

    def test_dry_run_plans_only_and_backend_flag_sets_the_launcher(self):
        lines, calls = self.provision("llama-tp1-docker", "--dry-run")
        self.assertIn("[provision] would: docker image inspect vllm/vllm-openai:v0.26.0", lines)
        self.assertEqual([c for c in calls if c[0] == "docker"], [])
        lines, _ = self.provision("llama-tp1", "--backend", "docker", "--dry-run")
        self.assertTrue(
            any(line.endswith("[llama-tp1]: hardware.launcher=docker needs engine.image") for line in lines)
        )


class QuettaServePin(unittest.TestCase):
    def cfg(self, **prov):
        return SimpleNamespace(
            hardware=SimpleNamespace(
                provision={"quettaserve_commit": "requested", "weights": "/w", "quettaserve_checkpoint": "/c", **prov}
            ),
            engine=SimpleNamespace(name="quettaserve", extra={"quettaserve": {"family": "dense"}}),
        )

    def test_missing_inputs_collected(self):
        for dry in (True, False):
            with self.subTest(dry=dry), contextlib.redirect_stderr(io.StringIO()) as err:
                cfg = self.cfg(bench_bin="/unused", weights=None, quettaserve_checkpoint=None)
                cfg.engine.extra["quettaserve"]["family"] = "moe"
                plan = provision.Plan(dry)
                self.assertEqual(provision.run(plan, "model", cfg, "python", Path("checkout")), [])
                self.assertEqual(plan.missing, 4)
                for reason in ("prebuilt bench_bin", "checkpoint", "moe config", "weights"):
                    self.assertIn(reason, err.getvalue())

    def test_cargo_test_target(self):
        bench = {"crate": "crate", "test": "bench"}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err:
            checkout = Path(tmp)
            (checkout / "crate").mkdir()
            (checkout / "crate/Cargo.toml").touch()
            messages = [
                {"reason": "compiler-artifact", "target": {"name": "bench", "kind": [kind]}, "executable": path}
                for kind, path in (("test", "/test"), ("bin", "/bin"))
            ]
            # A build script or proc macro can print a line of its own that starts with "{".
            stdout = "\n".join(["{ not a cargo message", *map(json.dumps, messages)])
            built = SimpleNamespace(returncode=0, stdout=stdout)
            with mock.patch.object(provision.subprocess, "run", return_value=built):
                self.assertEqual(provision.bench_binary(provision.Plan(False), "m", bench, {}, checkout), "/test")
            with mock.patch.object(provision.subprocess, "run", side_effect=FileNotFoundError):
                plan = provision.Plan(False)
                self.assertIsNone(provision.bench_binary(plan, "m", bench, {}, checkout))
                self.assertEqual(plan.missing, 1)
                self.assertIn("cargo executable missing", err.getvalue())

    def test_wrong_commit_stops_build(self):
        with (
            mock.patch.object(provision, "git_commit", side_effect=["other", "requested"]),
            mock.patch.object(provision, "bench_binary") as build,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            plan = provision.Plan(dry=False)
            self.assertEqual(provision.run(plan, "test", self.cfg(), "python", Path("checkout")), [])
        self.assertEqual(plan.missing, 1)
        build.assert_not_called()

    def test_pin_on_old_git(self):
        def git_2_25(argv, **kwargs):
            # Ubuntu 20.04's git reads --end-of-options as a revision and finds none.
            if "--end-of-options" in argv:
                return SimpleNamespace(returncode=128, stdout="", stderr="fatal: Needed a single revision\n")
            return SimpleNamespace(returncode=0, stdout="a" * 40 + "\n", stderr="")

        with mock.patch.object(provision.subprocess, "run", side_effect=git_2_25) as run:
            self.assertEqual(provision.git_commit(Path("qs"), "v1.2"), "a" * 40)
            self.assertEqual(run.call_args.args[0], ["git", "-C", "qs", "rev-parse", "--verify", "v1.2^{commit}"])
            run.reset_mock()
            self.assertIsNone(provision.git_commit(Path("qs"), "--output=/tmp/owned"))
            run.assert_not_called()

    def test_git_option_injection(self):
        repo = "https://example.invalid/qs.git"
        cases = {
            "repo": {"quettaserve_repo": "--upload-pack=touch /tmp/owned"},
            "pin": {"quettaserve_repo": repo, "quettaserve_commit": "--orphan=x"},
            "dir": {"quettaserve_repo": repo, "quettaserve_dir": "-qs"},
            "pinned": {"quettaserve_repo": repo, "quettaserve_commit": "v1"},
        }
        for case, prov in cases.items():
            with (
                self.subTest(case),
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(provision.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as git,
                contextlib.redirect_stderr(io.StringIO()) as err,
            ):
                plan = provision.Plan(False)
                provision.machine(plan, {"cache_root": tmp, **prov}, docker=True)
                if case == "pinned":
                    qs = f"{tmp}/QuettaServe"
                    clone, checkout = ["git", "clone", repo, qs], ["git", "-C", qs, "checkout", "v1"]
                    self.assertEqual([c.args[0] for c in git.call_args_list], [clone, checkout])
                    continue
                git.assert_not_called()
                self.assertEqual(plan.missing, 1)
                self.assertIn("as an option", err.getvalue())

    def test_bench_bin_executable(self):
        bench = {"crate": "crate", "test": "bench"}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            exe = Path(tmp, "bench")
            exe.write_text("#!/bin/sh\n")
            exe.chmod(0o755)
            for path, found in ((tmp, None), (str(exe), str(exe))):
                with self.subTest(path):
                    built = provision.bench_binary(provision.Plan(True), "m", bench, {"bench_bin": path}, Path(tmp))
                    self.assertEqual(built, found)


if __name__ == "__main__":
    unittest.main()
