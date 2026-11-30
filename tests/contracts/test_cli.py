"""qbench subcommands hand argv to their module's main; `qbench run` refuses bad values."""

import argparse
import ast
import functools
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from quettabench import cli
from quettabench.config.schema import Config, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from tests.golden._harness import REPO


class Subcommands(unittest.TestCase):
    def test_each_door_gets_the_rest_of_argv(self):
        for subcommand, module in cli.SUBCOMMANDS.items():
            with self.subTest(subcommand=subcommand), mock.patch("importlib.import_module") as imp:
                imp.return_value.main.return_value = 0
                self.assertEqual(cli.main([subcommand, "--x", "y"]), 0)
                imp.assert_called_once_with(module)
                imp.return_value.main.assert_called_once_with(["--x", "y"])

    def test_runs_without_installing(self):
        proc = subprocess.run(
            [sys.executable, "-m", "quettabench.cli", "export", "--help"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith("usage: qbench export"))

    def test_no_subcommand_prints_the_subcommands(self):
        proc = subprocess.run(
            [sys.executable, "-m", "quettabench.cli"], cwd=REPO, capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("{run,profile,compare,xval,export,fetch,upload}", proc.stdout)


ROOT = Path(__file__).resolve().parents[2]

BASE = [
    sys.executable,
    "-m",
    "quettabench.cli",
    "run",
    "configs/runs/llama.yaml",
    "--dry-run",
    "--set",
    "engine.model=m",
    "--set",
    "mode.grid=null",
]


def run_cli(*sets: str) -> subprocess.CompletedProcess:
    argv = [a for s in sets for a in ("--set", s)]
    return subprocess.run(BASE + argv, cwd=ROOT, capture_output=True, text=True, timeout=30)


class TestFlagValidation(unittest.TestCase):
    def assert_rejected(self, value, needle):
        proc = run_cli(value)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn(needle, proc.stderr)

    def test_accepted(self):
        self.assertEqual(run_cli().returncode, 0)

    def test_concurrency_zero_rejected(self):
        self.assert_rejected("mode.concurrency=0", "mode.concurrency must be in [1, inf], got 0")

    def test_concurrency_negative_rejected(self):
        self.assert_rejected("mode.concurrency=-2", "mode.concurrency must be in [1, inf]")

    def test_num_requests_zero_rejected(self):
        self.assert_rejected("workload.num_requests=0", "workload.num_requests must be in [1, inf]")

    def test_warmup_negative_rejected(self):
        self.assert_rejected("mode.warmup=-1", "mode.warmup must be in [0, inf]")

    def test_turn_waits_negative_rejected(self):
        self.assert_rejected("workload.tool_wait_ms=-1", "workload.tool_wait_ms must be in [0.0, inf]")

    def test_min_success_rate_out_of_range_rejected(self):
        self.assert_rejected("mode.min_success_rate=1.5", "mode.min_success_rate must be in [0.0, 1.0]")

    def test_bad_serving_style_is_one_line_not_a_traceback(self):
        self.assert_rejected("engine.serving_style=disagg:2p", "unknown serving_style 'disagg:2p'")
        self.assertNotIn("Traceback", run_cli("engine.serving_style=disagg:2p").stderr)

    def test_afd_on_vllm_is_one_line_exit_1(self):
        self.assert_rejected(
            "engine.serving_style=afd:1a1f", "vllm: serving_style=afd:1a1f has no launch flag in use today"
        )


# The modules whose messages tell an operator what to change for the next run.
ADVICE = ("metrics/summary.py", "modes/serve.py", "engines/drivers.py", "workloads/arrival.py")


def test_advice_names_only_flags_qbench_run_takes_and_real_settings():
    sub = next(a for a in cli.parser()._actions if isinstance(a, argparse._SubParsersAction))
    run_flags = {flag for action in sub.choices["run"]._actions for flag in action.option_strings}
    defaults = Config(EngineCfg(), WorkloadCfg(), ModeCfg(), HardwareCfg())
    wrong = []
    for rel in ADVICE:
        for node in ast.walk(ast.parse((REPO / "quettabench" / rel).read_text())):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            wrong += [f"{rel}: {f}" for f in re.findall(r"(?<![\w-])--[a-z][\w-]*", node.value) if f not in run_flags]
            for path in re.findall(r"--set ([a-z_.]+)=", node.value):
                try:
                    functools.reduce(getattr, path.split("."), defaults)
                except AttributeError:
                    wrong.append(f"{rel}: --set {path}")
    assert wrong == []


if __name__ == "__main__":
    unittest.main()
