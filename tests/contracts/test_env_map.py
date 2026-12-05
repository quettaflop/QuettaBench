"""env_map.read_env maps each env var to its Config path; no other module reads os.environ."""

import ast
import os
import unittest
from unittest import mock

from quettabench.config import env_map, loader
from quettabench.config.env_map import ENV_MAP, read_env
from quettabench.config.schema import ConfigError, default_values, dict_field
from tests.golden._harness import REPO, RUNS


class ReadEnv(unittest.TestCase):
    def test_every_target_is_a_config_path(self):
        paths = default_values()
        for var, (path, _, _) in ENV_MAP.items():
            with self.subTest(var):
                self.assertTrue(path in paths or dict_field(path) or path.startswith("detect."))

    def test_values_are_typed_per_var(self):
        got = read_env(
            {
                "QBENCH_PP": "2",
                "GPU_UTIL": "0.85",
                "ENABLE_EP": "Yes",
                "QS_SHA": "1234567",
                "CUDA_VISIBLE_DEVICES": "0",
                "QBENCH_ALLOW_METHOD_MISMATCH": "0",
                "TPU_NAME": "v5",
            }
        )
        self.assertEqual(
            got,
            {
                "engine.pp": 2,
                "engine.gpu_util": 0.85,
                "engine.ep": True,
                "provenance.engine_sha": "1234567",
                "hardware.visible_devices": "0",
                "compare.allow_method_mismatch": False,
                "detect.tpu_name": "v5",
            },
        )

    def test_unset_and_empty_vars_are_skipped(self):
        self.assertEqual(read_env({"QBENCH_PP": "", "UNRELATED": "1"}), {})

    def test_enable_ep_falsy_values_turn_ep_off(self):
        self.assertEqual(read_env({"ENABLE_EP": "0"}), {"engine.ep": False})

    def test_switch_values(self):
        for var, path in (
            ("QBENCH_ALLOW_METHOD_MISMATCH", "compare.allow_method_mismatch"),
            ("ENABLE_EP", "engine.ep"),
        ):
            for raw, on in (("0", False), ("false", False), (" No ", False), ("OFF", False), ("1", True), ("on", True)):
                with self.subTest(var=var, raw=raw):
                    self.assertEqual(read_env({var: raw}), {path: on})
            self.assertEqual(read_env({var: ""}), {})
            with self.assertRaisesRegex(ConfigError, f"env {var}='enabled': not a valid flag"):
                read_env({var: "enabled"})

    def test_qs_sha_wins_over_ds_engine_sha(self):
        got = read_env({"QS_SHA": "aaa", "DS_ENGINE_SHA": "bbb"})
        self.assertEqual(got, {"provenance.engine_sha": "aaa"})
        self.assertEqual(read_env({"DS_ENGINE_SHA": "bbb"}), {"provenance.engine_sha": "bbb"})

    def test_qbench_sha_is_a_detect_input_the_loader_accepts(self):
        self.assertEqual(read_env({"QBENCH_SHA": "7eea8ff"}), {"detect.bench_sha": "7eea8ff"})
        (cfg,) = loader.load(RUNS / "llama.yaml", ["engine.model=/w"], env={"QBENCH_SHA": "7eea8ff"})
        self.assertNotIn("bench_sha", cfg.provenance)

    def test_bad_number_names_the_var(self):
        with self.assertRaisesRegex(ConfigError, "QBENCH_PP='two'"):
            read_env({"QBENCH_PP": "two"})

    def test_corpus_and_trace_both_set_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "QBENCH_CORPUS and QBENCH_TRACE"):
            read_env({"QBENCH_CORPUS": "a.txt", "QBENCH_TRACE": "b.jsonl"})
        self.assertEqual(read_env({"QBENCH_TRACE": "b.jsonl"}), {"workload.source": "b.jsonl"})

    def test_afd_pools_become_a_serving_style(self):
        self.assertEqual(read_env({"QBENCH_AFD": "attn=2,ffn=6"}), {"engine.serving_style": "afd:2a6f"})
        for bad in ("attn=2", "attn=2,ffn=6,moe=1", "attn=x,ffn=1", "2,6"):
            with self.subTest(bad), self.assertRaisesRegex(ConfigError, "QBENCH_AFD"):
                read_env({"QBENCH_AFD": bad})

    def test_afd_beside_another_serving_style_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "QBENCH_SERVING_STYLE and QBENCH_AFD"):
            read_env({"QBENCH_SERVING_STYLE": "aggregated", "QBENCH_AFD": "attn=1,ffn=1"})


ROOTS = ("quettabench",)
ENV_NAMES = ("environ", "getenv")
OWNER = "quettabench/config/env_map.py"

ALLOWLIST = {
    # Probes: torchrun's RANK/WORLD_SIZE/LOCAL_RANK are the launcher protocol, NCU_BIN names the profiler binary.
    "quettabench/probes/flash_attn.py",
    "quettabench/probes/gdn.py",
    "quettabench/probes/gemm.py",
    "quettabench/probes/reparallel.py",
    "quettabench/probes/softmax.py",
    "quettabench/probes/vllm_allreduce.py",
    "quettabench/profiling/kv_transfer.py",
}


def reads_env(source):
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in ENV_NAMES
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
        ):
            return True
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "environ":
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "os" and any(a.name in ENV_NAMES for a in node.names):
            return True
    return False


def env_names(path):
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "environ"
        ):
            names.add(node.slice.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and (
                node.func.attr == "getenv"
                or (isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "environ")
            )
        ):
            names.add(node.args[0].value)
    return names


def env_readers():
    found = set()
    for root in ROOTS:
        for path in sorted((REPO / root).rglob("*.py")):
            if reads_env(path.read_text()):
                found.add(path.relative_to(REPO).as_posix())
    return found


class NoEnviron(unittest.TestCase):
    def test_only_env_map_and_allowlisted_files_read_env(self):
        readers = env_readers()
        self.assertIn(OWNER, readers)
        self.assertEqual(sorted(readers - ALLOWLIST - {OWNER}), [], "read env through config/env_map.read_env instead")

    def test_server_env_keeps_what_changes_a_server_and_nothing_else(self):
        with mock.patch.dict(
            os.environ, {"VLLM_USE_V1": "1", "NCCL_IB_DISABLE": "1", "HF_TOKEN": "x", "HOME": "/h"}, clear=True
        ):
            self.assertEqual(env_map.server_env(), {"HF_TOKEN": "x", "NCCL_IB_DISABLE": "1", "VLLM_USE_V1": "1"})

    def test_sglang_server_env(self):
        settings = {"SGLANG_ENABLE_TORCH_COMPILE": "1", "SGL_KERNEL_ENABLE_FP8": "1"}
        with mock.patch.dict(os.environ, {**settings, "SGLTEST": "outside the prefix"}, clear=True):
            self.assertEqual(env_map.server_env(), settings)
            self.assertEqual(env_map.controlled_server_env(), settings)

    def test_allowlist_has_no_stale_entries(self):
        stale = sorted(ALLOWLIST - env_readers())
        self.assertEqual(stale, [], "no longer reads env: drop it from ALLOWLIST")

    def test_agents_law_6_names_every_variable_the_allowlist_reads(self):
        law = (REPO / "AGENTS.md").read_text().split("6. No module outside", 1)[1].split("\n7. ", 1)[0]
        for path in sorted(ALLOWLIST):
            for name in env_names(REPO / path):
                self.assertIn(f"`{name}`", law, path)

    def test_scanner_catches_each_form(self):
        for src in (
            "import os\nos.environ.get('X')",
            "import os\nos.getenv('X')",
            "from os import environ\nenviron['X']",
            "from os import getenv",
        ):
            with self.subTest(src):
                self.assertTrue(reads_env(src))
        self.assertFalse(reads_env("import os\nos.path.exists('x')"))


if __name__ == "__main__":
    unittest.main()
