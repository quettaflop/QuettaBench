"""metrics/results.py: run.json and requests.jsonl through one writer."""

import asyncio
import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

from quettabench.config import loader
from quettabench.config.schema import Config, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.engines import vllm
from quettabench.metrics import results
from quettabench.metrics.summary import NO_COUNT, RequestResult

ROOT = Path(__file__).resolve().parents[2]


def config():
    return Config(
        engine=EngineCfg(model="m", kv_cache_dtype="fp8"),
        workload=WorkloadCfg(),
        mode=ModeCfg(),
        hardware=HardwareCfg(collective={"NCCL_ALGO": "Ring"}),
        provenance={"engine_sha": "abc"},
        origins={"engine.model": "cli"},
    )


def result(i, **kw):
    return RequestResult(
        success=True, ttft=0.01, e2el=0.05, input_tokens=10 + i, output_tokens=4, request_index=i, **kw
    )


class AtomicWrite(unittest.TestCase):
    def test_run_json_goes_through_a_replace(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run1"
            writer = results.RunWriter(out, config())
            with mock.patch.object(results.os, "replace", wraps=results.os.replace) as replace:
                writer.finish({"n": 0})
            self.assertEqual(replace.call_args.args, (out / "run.json.tmp", out / "run.json"))
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["requests.jsonl", "run.json"])

    def test_a_failed_write_leaves_the_old_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.json"
            path.write_text("old\n")
            with mock.patch.object(results.os, "replace", side_effect=OSError("disk")), self.assertRaises(OSError):
                results.write_atomic(path, "new\n")
            self.assertEqual(path.read_text(), "old\n")


class RoundTrip(unittest.TestCase):
    def test_rows_and_run_json(self):
        with tempfile.TemporaryDirectory() as td:
            writer = results.RunWriter(Path(td) / "run1", config(), launch_env={"A": "1"})
            for i in range(2):
                writer.append(result(i, ttft_basis="slot"))
            writer.append(RequestResult(success=False, error="read timed out", error_kind="timeout", request_index=2))
            run = writer.finish({"n": 3}, status="partial", reason="1 of 3 failed")
            on_disk = json.loads((Path(td) / "run1" / "run.json").read_text())
            rows = [json.loads(line) for line in (Path(td) / "run1" / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(on_disk, json.loads(json.dumps(run)))
        self.assertEqual(on_disk["schema_version"], 2)
        self.assertEqual(on_disk["run_status"], {"status": "partial", "reason": "1 of 3 failed"})
        self.assertEqual(on_disk["summary"], {"n": 3})
        self.assertIsNone(on_disk["steps"])
        self.assertEqual(on_disk["origins"], {"engine.model": "cli"})
        self.assertNotIn("origins", on_disk["config"])
        self.assertEqual(on_disk["config"]["engine"]["model"], "m")
        prov = on_disk["provenance"]
        self.assertEqual(
            (prov["engine"], prov["engine_sha"], prov["nccl_algo"], prov["kv_cache_dtype"]),
            ("vllm", "abc", "Ring", "fp8"),
        )
        self.assertTrue(prov["started"] <= prov["finished"])
        self.assertEqual([r["request_index"] for r in rows], [0, 1, 2])
        self.assertEqual(
            [(r["success"], r.get("error_kind")) for r in rows], [(True, None), (True, None), (False, "timeout")]
        )
        self.assertEqual(rows[0]["ttft_basis"], "slot")
        self.assertEqual(rows[0], results.jsonl_row(result(0, ttft_basis="slot")))

    def test_zero_tpot_written(self):
        # A tool call the server's parser held and released whole: one output chunk, so e2el ends at the first token.
        held = RequestResult(success=True, ttft=2.0, e2el=2.0, output_tokens=40, usage_reported=True)
        row = results.jsonl_row(held)
        self.assertEqual((row["ttft_ms"], row["tpot_ms"], row["e2el_ms"]), (2000.0, 0.0, 2000.0))

    def test_set_fields_and_extra_are_written(self):
        r = result(0, ttft_basis="arrival", accepted_tokens=3)
        self.assertNotIn("cell", results.jsonl_row(r))
        self.assertEqual(results.jsonl_row(r, probe=2)["accepted_tokens"], 3)
        self.assertEqual(results.jsonl_row(r, probe=2)["probe"], 2)

    def test_rows_serialize_per_chunk_arrays_as_json_lists_byte_for_byte(self):
        """Rows serialize per-chunk arrays as JSON lists, byte for byte."""
        chunks = dict(
            ttft=0.25,
            itl=array("d", [0.01, 0.0125, 0.02]),
            e2el=0.2925,
            input_tokens=3,
            output_tokens=4,
            usage_reported=True,
            chunk_chars=array("q", [0, 2, 1, 3]),
        )
        counted = RequestResult(success=True, chunk_tokens=array("q", [0, NO_COUNT, 3, 4]), **chunks)
        silent = RequestResult(success=True, **chunks)
        with tempfile.TemporaryDirectory() as td:
            writer = results.RunWriter(Path(td) / "run1", config())
            writer.append(counted)
            writer.append(silent)
            writer.finish({})
            lines = (Path(td) / "run1" / "requests.jsonl").read_text().splitlines()
        head = (
            '{"success": true, "ttft_ms": 250.0, "tpot_ms": 14.17, "itl_ms": [10.0, 12.5, 20.0], "e2el_ms": 292.5, '
            '"input_tokens": 3, "output_tokens": 4, "error": null, "usage_reported": true, "chunk_chars": [0, 2, 1, 3]'
        )
        self.assertEqual(lines, [head + ', "chunk_tokens": [0, null, 3, 4]}', head + "}"])

    def test_no_dir_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            writer = results.RunWriter(None, config())
            writer.append(result(0))
            run = writer.finish({})
            self.assertEqual(list(Path(td).iterdir()), [])
        self.assertEqual(run["run_status"]["status"], "ok")
        self.assertEqual(writer.rows, 1)

    def test_probe_rows_append_to_rows_jsonl_and_survive_a_discard(self):
        @dataclasses.dataclass
        class Row:
            probe: str
            key: dict

        with tempfile.TemporaryDirectory() as td:
            writer = results.RunWriter(Path(td, "run"), config())
            writer.probe_row(Row("gemm", {"M": 1}))
            writer.probe_row(Row("gemm", {"M": 2}))
            self.assertEqual(
                (Path(td, "run", "rows.jsonl")).read_text(),
                '{"probe": "gemm", "key": {"M": 1}}\n{"probe": "gemm", "key": {"M": 2}}\n',
            )
            writer.discard()
            self.assertEqual(sorted(p.name for p in Path(td, "run").iterdir()), ["rows.jsonl"])
            results.RunWriter(None, config()).probe_row(Row("gemm", {}))

    def test_unknown_status_is_refused(self):
        with self.assertRaises(ValueError):
            results.RunWriter(None, config()).finish({}, status="done")


class LongRows(unittest.TestCase):
    def test_long_row_json(self):
        n = 3 * results.ROW_SLICE + 7
        long = result(0, itl=array("d", [0.0012345 + i * 1e-6 for i in range(n)]), chunk_chars=array("q", [3] * n))
        long.request_metadata = {"source_model": "m", "nested": {"a": [1, 2]}}
        self.assertEqual(results.row_line(long, probe="p"), json.dumps(results.jsonl_row(long, probe="p")))
        self.assertEqual(results.row_line({"x": [1] * n}), json.dumps(results.measured_row({"x": [1] * n})))

    def test_rows_encoded_off_loop_in_order(self):
        n = 2 * results.ROW_SLICE
        with tempfile.TemporaryDirectory() as td:
            writer = results.RunWriter(Path(td) / "run1", config())

            async def go():
                ticks = 0

                async def tick():
                    nonlocal ticks
                    while True:
                        ticks += 1
                        await asyncio.sleep(0)

                ticker = asyncio.create_task(tick())
                for i in range(3):
                    writer.append(result(i, itl=array("d", [0.001] * n)))
                r = result(3)
                writer.append(r)
                r.input_tokens = 999
                while writer._pending:
                    await asyncio.sleep(0)
                ticker.cancel()
                return ticks

            ticks = asyncio.run(go())

            # A loop that closes with rows unencoded leaves them to the close.
            async def leave():
                writer.append(result(4, itl=array("d", [0.001] * n)))

            asyncio.run(leave())
            writer.finish({"n": 5})
            rows = [json.loads(line) for line in (Path(td) / "run1" / "requests.jsonl").read_text().splitlines()]
        self.assertGreater(ticks, 3)
        self.assertEqual([r["request_index"] for r in rows], [0, 1, 2, 3, 4])
        self.assertEqual(rows[3]["input_tokens"], 13)
        self.assertEqual(len(rows[4]["itl_ms"]), n)


# Each case: what redact gets and what it returns.
REDACT = {
    "secret names in a mapping": (
        {"HF_TOKEN": "t", "HF_HOME": "/h", "Password": "p", "NCCL_ALGO": "Ring", "keyless": 1},
        {"HF_TOKEN": "REDACTED", "HF_HOME": "/h", "Password": "REDACTED", "NCCL_ALGO": "Ring", "keyless": 1},
    ),
    "authorization headers in an argv": (
        ["-H", "Authorization: Bearer sk-1", "--header", "authorization:Bearer sk-2", "-H", "Accept: */*"],
        ["-H", "Authorization: REDACTED", "--header", "authorization: REDACTED", "-H", "Accept: */*"],
    ),
    "a secret-named list or mapping is hidden whole": (
        {"api_key": ["k1", 2, {"token": "t", "n": 1}], "auth": {"user": "u", "n": 1}, "token": [], "secret": {}},
        {"api_key": "REDACTED", "auth": "REDACTED", "token": [], "secret": {}},
    ),
    "an assignment after a comma": ({"env": "A=1,HF_TOKEN=sk"}, {"env": "A=1,HF_TOKEN=REDACTED"}),
    "an assignment after a comma in an argv": (["-e", "A=1,HF_TOKEN=sk,B=2"], ["-e", "A=1,HF_TOKEN=REDACTED,B=2"]),
    "a quoted secret assignment": ({"cmd": "export HF_TOKEN='sk x'"}, {"cmd": "export HF_TOKEN=REDACTED"}),
    "a quoted secret assignment in an argv": (
        ["sh", "-c", "export HF_TOKEN='sk x' ; vllm serve m"],
        ["sh", "-c", "export HF_TOKEN=REDACTED ; vllm serve m"],
    ),
    "non-string argv items": (["--port", 8000, "--api-key", 123], ["--port", 8000, "--api-key", "REDACTED"]),
    "name=value items": (
        ["-e", "HF_TOKEN=hf_x", "-e", "HF_TOKEN", "-e", "HF_HOME=/h", "engine.extra.vllm.api_key=sk"],
        ["-e", "HF_TOKEN=REDACTED", "-e", "HF_TOKEN", "-e", "HF_HOME=/h", "engine.extra.vllm.api_key=REDACTED"],
    ),
    "flag values in both forms": (
        ["--api-key", "k1", "--hf-token", "t1", "--x-token=t2", "--max-num-batched-tokens", "4096"],
        ["--api-key", "REDACTED", "--hf-token", "REDACTED", "--x-token=REDACTED", "--max-num-batched-tokens", "4096"],
    ),
    "the value after a bare name": (["login", "password", "hunter2"], ["login", "password", "REDACTED"]),
    "a bare secret name before a flag": (["-e", "HF_TOKEN", "-e", "X=1"], ["-e", "HF_TOKEN", "-e", "X=1"]),
    "a header after equals": (
        ["curl", "--header=Authorization: Bearer sk-live", "-H=Cookie: sid=abc", "--header=Accept: */*"],
        ["curl", "--header=Authorization: REDACTED", "-H=Cookie: REDACTED", "--header=Accept: */*"],
    ),
    "header pairs as lists and tuples": (
        {"headers": [["Authorization", "Bearer sk-live"], ("Accept", "*/*"), ("Cookie", "sid=abc")]},
        {"headers": [["Authorization", "REDACTED"], ["Accept", "*/*"], ["Cookie", "REDACTED"]]},
    ),
    "a command line in any mapping value": (
        {"cmd": "x --api-key sk --port 1", "note": "it's  plain -- text", "x": {"a": "--hf-token=t1"}},
        {"cmd": "x --api-key REDACTED --port 1", "note": "it's  plain -- text", "x": {"a": "--hf-token=REDACTED"}},
    ),
    "an unbalanced quote": ({"cmd": "x --api-key 'unbalanced"}, {"cmd": "x --api-key REDACTED"}),
    "a flag without a leading space": (
        {"a": "--api-key sk-A", "b": "--api-key=sk-B"},
        {"a": "--api-key REDACTED", "b": "--api-key=REDACTED"},
    ),
    "a header or a newline before a flag": (
        {"c": "-H 'Authorization: Bearer x'", "d": "x\n--api-key y"},
        {"c": "-H 'Authorization: REDACTED'", "d": "x --api-key REDACTED"},
    ),
    "an argv item holding a command": (
        ["sh", "-c", "vllm serve --api-key sk-1 --port 1", "-H", "Content-Type: application/json"],
        ["sh", "-c", "vllm serve --api-key REDACTED --port 1", "-H", "Content-Type: application/json"],
    ),
    # In free text only a flag hides the next word: "pass the salt" is no secret.
    "a bare word in free text": (
        {"note": "Please - pass the salt", "argv": ["--system-prompt", "You are a pass-through bot"]},
        {"note": "Please - pass the salt", "argv": ["--system-prompt", "You are a pass-through bot"]},
    ),
    "a secret assignment without a flag": (
        {"a": "HF_TOKEN=sk vllm", "b": "export HF_TOKEN=sk; vllm", "c": "HF_HOME=/h vllm"},
        {"a": "HF_TOKEN=REDACTED vllm", "b": "export HF_TOKEN=REDACTED ; vllm", "c": "HF_HOME=/h vllm"},
    ),
    "a json value in an argv keeps unicode and numbers": (
        ["--hf-overrides", '{"name": "café", "api_key": "sk", "f": 4.0}', "--x", '{"n":  1}'],
        ["--hf-overrides", '{"name": "café", "api_key": "REDACTED", "f": 4.0}', "--x", '{"n":  1}'],
    ),
    "a json value in a command": (
        {"cmd": """vllm serve --hf-overrides '{"api_key": "sk"}'"""},
        {"cmd": """vllm serve --hf-overrides '{"api_key": "REDACTED"}'"""},
    ),
    "bearer hides the next word": (["Bearer sk"], ["Bearer REDACTED"]),
    "authorization hides the next word": (
        {"cmd": "curl -H authorization sk"},
        {"cmd": "curl -H authorization REDACTED"},
    ),
    "an assignment in a command item keeps the rest": (
        ["-c", "export HF_TOKEN=sk; vllm", "-c", "OPENAI_API_KEY=sk x", "--api-key=a b"],
        ["-c", "export HF_TOKEN=REDACTED ; vllm", "-c", "OPENAI_API_KEY=REDACTED x", "--api-key=REDACTED"],
    ),
    "an assignment in a quoted command": (
        {"cmd": "sh -c 'OPENAI_API_KEY=sk python -m x'"},
        {"cmd": "sh -c 'OPENAI_API_KEY=REDACTED python -m x'"},
    ),
    "shell punctuation stays its own token": (
        {"a": "--api-key sk;echo hi", "b": "--token sk && ls | wc -l & x"},
        {"a": "--api-key REDACTED ; echo hi", "b": "--token REDACTED && ls | wc -l & x"},
    ),
    "a header or json mapping value": (
        {"header": "Authorization: Bearer sk", "obj": '{"api_key": "sk"}', "list": '["--api-key", "sk"]'},
        {"header": "Authorization: REDACTED", "obj": '{"api_key": "REDACTED"}', "list": '["--api-key", "REDACTED"]'},
    ),
    "json-looking text that is not json": (
        {"plain": '{"n": 1}', "text": "[draft] notes"},
        {"plain": '{"n": 1}', "text": "[draft] notes"},
    ),
    "url credentials": (
        {"db": "postgres://user:hunter2@db/x", "cmd": "psql postgres://u:pw@h/x --port 1"},
        {"db": "postgres://user:REDACTED@db/x", "cmd": "psql postgres://u:REDACTED@h/x --port 1"},
    ),
}
SECRET_NAMES = (
    "AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY OPENAI_API_KEY GITHUB_PAT GOOGLE_CREDENTIALS_FILE SSH_KEY OAUTH api_key "
    "apiKey api-keys hf_token hfToken HFToken authToken auth_header auth-key authorization Authorization bearer "
    "bearer_token x-credential my_pat private_key access_key secret_keys encryption_key signing-key passphrase cookie "
    "Set-Cookie --pass db_pass dbPass --hf-tok api_ke admin_api_ke ssl_keyfile_pass"
).split()
PLAIN_NAMES = (
    "key key_id --num-keys cache_key cache_keys primary_keys routing_key num_key_value_heads prompt_token_ids "
    "max_num_batched_tokens maxTokens eos_token eosToken pad_token --pad-token bos_token unk_token sep_token cls_token "
    "mask_token HF_HOME hf_home PATH path patch_size author passes bypass compass_dir ssl_keyfile hf api"
).split()


class Redaction(unittest.TestCase):
    def test_secret_names(self):
        expected = {**dict.fromkeys(SECRET_NAMES, True), **dict.fromkeys(PLAIN_NAMES, False)}
        self.assertEqual({n: results.secret(n) for n in expected}, expected)

    def test_redact(self):
        for case, (given, redacted) in REDACT.items():
            with self.subTest(case):
                self.assertEqual(results.redact(given), redacted)

    def test_url_credentials_are_redacted(self):
        self.assertEqual(
            results.redact({"db": "postgres://user:hunter2@db/x"}), {"db": "postgres://user:REDACTED@db/x"}
        )
        self.assertEqual(
            results.redact(["--db", "redis://:pw@h:6379/0", "http://h:8000/v1"]),
            ["--db", "redis://:REDACTED@h:6379/0", "http://h:8000/v1"],
        )
        self.assertEqual(
            results.redact({"cmd": "psql postgres://u:pw@h/x --port 1"}),
            {"cmd": "psql postgres://u:REDACTED@h/x --port 1"},
        )

    def test_secrets_in_probe_args_extra_cmd_and_launch_env_reach_no_run_json(self):
        for args in (
            "--api-key sk-AAA",
            "--api-key=sk-BBB",
            "-H 'Authorization: Bearer sk-CCC'",
            "x\n--api-key sk-DDD",
        ):
            cfg = Config(
                EngineCfg(extra={"vllm": {"cmd": "-H 'Authorization: Bearer sk-FFF'"}}),
                WorkloadCfg(),
                ModeCfg(mode="probe", probe="gemm", probe_args=args),
                HardwareCfg(),
                run_name="x",
            )
            with tempfile.TemporaryDirectory() as td:
                results.RunWriter(td, cfg, launch_env={"HF_TOKEN": "sk-live"}).finish({})
                self.assertNotIn("sk-", (Path(td) / "run.json").read_text(), args)

    def test_extra_vllm_api_key_reaches_no_results_file(self):
        (cfg,) = loader.load(ROOT / "configs" / "runs" / "llama.yaml", ["engine.model=/w", "mode.grid=null"], env={})
        cfg = dataclasses.replace(cfg, engine=dataclasses.replace(cfg.engine, extra={"vllm": {"api_key": "sk-live"}}))
        spec = vllm.ADAPTER.translate(cfg)
        self.assertEqual(spec.env["VLLM_API_KEY"], "sk-live")
        self.assertNotIn("sk-live", spec.server_argv)
        self.assertNotIn("sk-live", json.dumps(results.redact(dataclasses.asdict(spec))))
        with tempfile.TemporaryDirectory() as td:
            results.RunWriter(td, cfg, launch_env=spec.env).finish({})
            self.assertNotIn("sk-live", (Path(td) / "run.json").read_text())


CRASH = """
import os, sys, time
from pathlib import Path
from quettabench.metrics.results import RunWriter
from quettabench.metrics.summary import RequestResult
from tests.contracts.test_results import config
w = RunWriter(sys.argv[1], config())
n = int(sys.argv[2])
for i in range(n):
    w.append(RequestResult(success=True, request_index=i))
deadline = time.monotonic() + 5
while len(Path(sys.argv[1], "requests.jsonl").read_text().splitlines()) < n and time.monotonic() < deadline:
    time.sleep(0.01)
os._exit(9)
"""


class Crash(unittest.TestCase):
    def test_rows_written_before_a_crash_survive(self):
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [sys.executable, "-c", CRASH, td, "5"], cwd=ROOT, capture_output=True, text=True, check=False
            )
            self.assertEqual(proc.returncode, 9, proc.stderr)
            lines = (Path(td) / "requests.jsonl").read_text().splitlines()
            self.assertFalse((Path(td) / "run.json").exists())
        self.assertEqual([json.loads(line)["request_index"] for line in lines], list(range(5)))


class BenchSha(unittest.TestCase):
    def test_a_checkout_has_its_sha_and_without_a_repo_the_images_qbench_sha_stands_in(self):
        self.assertRegex(results.bench_sha(), r"^[0-9a-f]{40}$")
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(results.env_map, "read_env", return_value={"detect.bench_sha": "abc123"}) as read,
        ):
            self.assertEqual(results.bench_sha(td), "abc123")
        read.assert_called_once_with(only=("QBENCH_SHA",))

    def test_without_a_repo_or_git_and_no_image_sha_it_is_empty(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(results.env_map, "read_env", return_value={}):
            self.assertEqual(results.bench_sha(td), "")
            with mock.patch.object(results.subprocess, "run", side_effect=OSError("no git")):
                self.assertEqual(results.bench_sha(), "")

    def test_without_git_run_json_records_the_images_qbench_sha(self):
        results.code_version.cache_clear()
        self.addCleanup(results.code_version.cache_clear)
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(results.subprocess, "run", side_effect=OSError("no git")),
            mock.patch.dict(results.os.environ, {"QBENCH_SHA": "7eea8ff"}),
        ):
            results.RunWriter(Path(td) / "run1", config()).finish({"n": 0})
            doc = json.loads((Path(td) / "run1" / "run.json").read_text())
        self.assertEqual(doc["provenance"]["bench_sha"], "7eea8ff")


class BenchDirty(unittest.TestCase):
    def test_untracked_file_is_dirty(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q", td], check=True)
            self.assertIs(results.bench_dirty(td), False)
            Path(td, "new.py").write_text("")
            self.assertIs(results.bench_dirty(td), True)

    def test_dirty_unknown_without_git(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(results.bench_dirty(td))
        with mock.patch.object(results.subprocess, "run", side_effect=OSError("no git")):
            self.assertIsNone(results.bench_dirty())

    def test_run_json_records_bench_dirty(self):
        results.code_version.cache_clear()
        self.addCleanup(results.code_version.cache_clear)
        with tempfile.TemporaryDirectory() as td, mock.patch.object(results, "bench_dirty", return_value=True):
            results.RunWriter(Path(td) / "run1", config()).finish({})
            doc = json.loads((Path(td) / "run1" / "run.json").read_text())
        self.assertIs(doc["provenance"]["bench_dirty"], True)


class CodeVersion(unittest.TestCase):
    def test_source_hash_covers_python_only(self):
        with tempfile.TemporaryDirectory() as td:
            package = Path(td)
            (package / "sub").mkdir()
            (package / "a.py").write_text("x = 1\n")
            (package / "sub" / "b.py").write_text("")
            before = results.source_sha256(package)
            (package / "notes.txt").write_text("not code")
            # Editor locks, as a link to nothing or as a file, and a link to nothing are not code either.
            (package / ".#a.py").symlink_to("kw@host.1234:1700000000")
            (package / "sub" / ".#b.py").write_text("kw@host.1234:1700000000")
            (package / "gone.py").symlink_to("moved.py")
            beside = results.source_sha256(package)
            (package / "sub" / "b.py").write_text("y = 2\n")
            edited = results.source_sha256(package)
        self.assertEqual(before, beside)
        self.assertNotEqual(before, edited)


class RowFill(unittest.TestCase):
    """fill_rows lands a value known only after the run on every row before run.json is written."""

    def writer(self, td):
        writer = results.RunWriter(Path(td) / "run1", config())
        for i in range(3):
            writer.append(result(i))
        writer.fill_rows("planned_digest", {0: "a", 2: "c"})
        return writer

    def test_bad_row_fails_append(self):
        with tempfile.TemporaryDirectory() as td:
            writer = results.RunWriter(td, config())
            with self.assertRaisesRegex(TypeError, "not JSON serializable"):
                writer.append(result(0), metadata=object())
            self.assertEqual(writer.finish(None)["run_status"]["status"], "failed")

    def test_stop_reports_storage_failure(self):
        with tempfile.TemporaryDirectory() as td:
            writer = self.writer(td)
            with (
                mock.patch.object(writer, "_apply_fill", side_effect=OSError("disk full")),
                self.assertRaises(results.RunStopped) as stopped,
            ):
                writer.stop({}, "partial", "one failure", 1)
            status = json.loads((writer.dir / "run.json").read_text())["run_status"]
            self.assertEqual((stopped.exception.status, str(stopped.exception)), (status["status"], status["reason"]))
            self.assertEqual(status["status"], "failed")
            self.assertIn("one failure", status["reason"])
            self.assertIn("disk full", status["reason"])

    def test_bad_queued_row_skipped(self):
        async def append(writer):
            writer.append(result(0), metadata=object())
            writer.append(result(1))
            await writer._encoder
            await asyncio.to_thread(writer._row_pool.submit(lambda: None).result)
            rows = (writer.dir / "requests.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(r)["request_index"] for r in rows], [1])

        with tempfile.TemporaryDirectory() as td:
            writer = results.RunWriter(td, config())
            asyncio.run(append(writer))
            run = writer.finish({}, status="partial", reason="incomplete sample")
            self.assertEqual(run["run_status"]["status"], "failed")
            self.assertIn("not JSON serializable", run["run_status"]["reason"])

    def test_fill_rewrites_line_by_line(self):
        read_text = Path.read_text

        def never_whole(path, *args, **kw):
            if path.name == "requests.jsonl":
                raise AssertionError("requests.jsonl read whole: a long run's file runs to gigabytes")
            return read_text(path, *args, **kw)

        with tempfile.TemporaryDirectory() as td:
            writer = self.writer(td)
            with mock.patch.object(Path, "read_text", never_whole):
                writer.finish({})
            rows = [json.loads(x) for x in (Path(td) / "run1" / "requests.jsonl").read_text().splitlines()]
            status = json.loads((Path(td) / "run1" / "run.json").read_text())["run_status"]
        self.assertEqual([r.get("planned_digest") for r in rows], ["a", None, "c"])
        self.assertEqual(status["status"], "ok")

    def test_failed_fill_recorded(self):
        with tempfile.TemporaryDirectory() as td:
            writer = self.writer(td)
            (Path(td) / "run1" / "requests.jsonl.tmp").mkdir()  # the rewrite cannot open its file
            writer.finish({})
            status = json.loads((Path(td) / "run1" / "run.json").read_text())["run_status"]
            rows = (Path(td) / "run1" / "requests.jsonl").read_text().splitlines()
        self.assertEqual(status["status"], "failed")
        self.assertIn("requests.jsonl write failed", status["reason"])
        self.assertEqual(len(rows), 3)  # the rows as streamed, untouched


if __name__ == "__main__":
    unittest.main()
