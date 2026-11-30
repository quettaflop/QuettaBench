"""qbench upload and an s3:// trace root, against a bucket in memory: create-only objects, the SHA256SUMS append."""

import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest import mock

import pytest

from quettabench import runner, upload
from quettabench.workloads import traces
from quettabench.workloads.traces import sidecar_key
from tests.contracts import helpers
from tests.contracts.helpers import P4Case

# qbench upload and s3:// roots are the s3 extra; the rest of the suite runs without it.
pytest.importorskip("boto3")

from botocore.exceptions import EndpointConnectionError, NoCredentialsError  # noqa: E402

from tests.contracts.fake_s3 import MemoryS3  # noqa: E402


class UploadChallenge(P4Case):
    root = "s3://challenge-bucket/independent/p4"
    prefix = "independent/p4/"
    sums = prefix + "traces/SHA256SUMS"

    def setUp(self):
        super().setUp()
        self.s3 = MemoryS3("challenge-bucket")
        # Covers boto3.client and explicitly constructed Sessions, using only memory.
        client = mock.patch("boto3.session.Session.client", return_value=self.s3)
        client.start()
        self.addCleanup(client.stop)
        self.trace = self.tmp / "sample.jsonl"
        self.trace.write_bytes(b'{"prompt_token_ids":[301,42],"output_length":2}\n')
        self.sha = hashlib.sha256(self.trace.read_bytes()).hexdigest()
        self.trace_args = (
            "upload",
            "--trace",
            str(self.trace),
            "--name",
            "sample",
            "--status",
            "live",
            "--root",
            self.root,
        )

    def manifest_writes(self):
        return [(match, none) for key, match, none in self.s3.puts if key == self.sums]

    def check_manifest(self, prefix=b""):
        current = self.s3.objects[self.sums]
        self.assertTrue(
            current.startswith(prefix),
            "existing checksum lines must survive byte-for-byte",
        )
        fields = [line.split() for line in current[len(prefix) :].decode().splitlines()]
        self.assertEqual(len(fields), 1, fields)
        self.assertEqual(fields[0][0], self.sha)
        self.assertEqual(fields[0][1].lstrip("*"), self.trace.name)

    def failed_run(self):
        run = self.tmp / "llama__bf16-tp1-vllm0.34.0__sample__c1"
        run.mkdir()
        doc = {
            "schema_version": 1,
            "run_status": {"status": "failed", "reason": "server stopped"},
            "config": {
                "run_name": run.name,
                "engine": {
                    "name": "vllm",
                    "model": "org/llama",
                    "model_name": "llama",
                    "dtype": "bfloat16",
                    "tp": 1,
                    "pp": 1,
                    "ep": False,
                },
                "hardware": {"backend": "cuda"},
                "workload": {"kind": "live", "source": "sample", "trace": "sample"},
                "mode": {"mode": "serve", "concurrency": 1},
            },
            "provenance": {
                "engine": "vllm",
                "engine_version": "0.34.0",
                "gpu": "NVIDIA H200",
                "started": "2026-11-20T01:00:00Z",
                "finished": "2026-11-20T01:00:01Z",
            },
            "summary": {"status": "failed"},
        }
        (run / "run.json").write_text(json.dumps(doc))
        (run / "engine.json").write_text(json.dumps({"engine": "vllm"}))
        (run / "requests.jsonl").write_text('{"success":false}\n')
        return run

    def test_failed_run_is_uploaded_with_create_only_for_every_file(self):
        run = self.failed_run()
        self.assertSuccess("upload", str(run), "--root", self.root)
        (marker,) = [k for k in self.s3.objects if k.endswith("/run.json")]
        parts = PurePosixPath(marker.removeprefix(self.prefix)).parts
        self.assertTrue(marker.startswith(self.prefix))
        self.assertEqual((len(parts), parts[0], parts[-1]), (5, "archive", "run.json"))
        self.assertEqual(parts[1:3], ("failed", "h200"))
        self.assertEqual(parts[3], run.name + "__20261120T010000.000000Z")
        dest = marker.rsplit("/", 1)[0]
        for f in run.iterdir():
            self.assertEqual(self.s3.objects[dest + "/" + f.name], f.read_bytes())
        self.assertTrue(self.s3.puts)
        self.assertTrue(all(match is None and none == "*" for _, match, none in self.s3.puts))

    def test_preexisting_run_object_is_refused_by_name(self):
        run = self.failed_run()
        args = ("upload", str(run), "--root", self.root)
        self.assertSuccess(*args)
        previous = dict(self.s3.objects)
        code, output = self.cli(*args)
        self.assertNotEqual(code, 0, output)
        self.assertTrue(any(key.rsplit("/", 1)[1] in output for key in previous), output)
        self.assertEqual(self.s3.objects, previous)

    def test_concurrent_existing_run_key_is_refused_by_name_and_preserved(self):
        run = self.failed_run()
        winner = b"competing upload"

        def competing_writer(key):
            if key.endswith("/run.json"):
                self.s3.objects[key] = winner

        self.s3.before_put = competing_writer
        self.assertRefusal(("upload", str(run), "--root", self.root), "run.json")
        (marker,) = [k for k in self.s3.objects if k.endswith("/run.json")]
        self.assertEqual(self.s3.objects[marker], winner)
        self.assertIn((marker, None, "*"), self.s3.puts)

    def test_trace_upload_writes_immutable_payload_hidden_sidecar_and_first_manifest(
        self,
    ):
        self.assertSuccess(*self.trace_args)
        traces = self.prefix + "traces/"
        payload = traces + self.trace.name
        sidecar = traces + ".qbench/" + self.trace.name + ".json"
        self.assertEqual(self.s3.objects[payload], self.trace.read_bytes())
        meta = json.loads(self.s3.objects[sidecar])
        self.assertEqual(
            (meta["file"], meta["name"], meta["sha256"], meta["bytes"], meta["status"]),
            (self.trace.name, "sample", self.sha, self.trace.stat().st_size, "live"),
        )
        for k in (
            "format",
            "endpoint",
            "prefix_caching_required",
            "collected",
            "retired_reason",
        ):
            self.assertIn(k, meta)
        # qbd/sync.py::_sync_workload_files accepts every immediate child of traces/, regardless of suffix.
        visible = {k[len(traces) :] for k in self.s3.objects if k.startswith(traces) and "/" not in k[len(traces) :]}
        self.assertEqual(visible, {self.trace.name, "SHA256SUMS"})
        self.check_manifest()
        self.assertEqual(self.manifest_writes(), [(None, "*")])
        self.assertTrue(all(m is None and n == "*" for _, m, n in self.s3.puts))

    def test_append_checks_observed_etag_and_preserves_existing_lines(self):
        before = b"a" * 64 + b"  old.jsonl\n"
        self.s3.objects[self.sums] = before
        self.assertSuccess(*self.trace_args)
        self.check_manifest(before)
        self.assertEqual(self.manifest_writes(), [(self.s3.etag(before), None)])
        self.assertTrue(all(key == self.sums or (match is None and none == "*") for key, match, none in self.s3.puts))

    def test_same_manifest_filename_and_digest_is_noop(self):
        before = (self.sha + "  " + self.trace.name + "\n").encode()
        self.s3.objects[self.sums] = before
        self.assertSuccess(*self.trace_args)
        self.assertEqual(self.s3.objects[self.sums], before)
        self.assertEqual(self.manifest_writes(), [])

    def test_manifest_already_claims_filename_for_another_digest(self):
        before = ("e" * 64 + "  " + self.trace.name + "\n").encode()
        self.s3.objects[self.sums] = before
        self.assertRefusal(self.trace_args, self.trace.name)
        self.assertEqual(self.s3.objects[self.sums], before)
        self.assertEqual(self.manifest_writes(), [])

    def test_manifest_create_race_rereads_and_merges_winning_line(self):
        rival = b"a" * 64 + b"  won.jsonl\n"

        def win_create(key):
            if key == self.sums and key not in self.s3.objects:
                self.s3.objects[key] = rival

        self.s3.before_put = win_create
        self.assertSuccess(*self.trace_args)
        self.check_manifest(rival)
        self.assertEqual(self.manifest_writes(), [(None, "*"), (self.s3.etag(rival), None)])
        self.assertGreaterEqual(self.s3.reads.count(self.sums), 1)

    def test_manifest_contention_stops_after_three_writes_and_names_manifest(self):
        initial = b"a" * 64 + b"  existing.jsonl\n"
        self.s3.objects[self.sums] = initial
        versions = []

        def beat_each_put(key):
            if key == self.sums:
                versions.append(self.s3.objects[key])
                self.s3.objects[key] += ("b" * 64 + f"  rival-{len(versions)}.jsonl\n").encode()
                if len(versions) > 3:
                    self.fail("more than three SHA256SUMS attempts")

        self.s3.before_put = beat_each_put
        code, output = self.cli(*self.trace_args)
        self.assertNotEqual(code, 0, output)
        self.assertIn("SHA256SUMS", output)
        self.assertRegex(
            output.lower(),
            r"contention|conflict|concurr|rac(e|ing)|chang|attempt|412|precondition|retr(y|ies)",
        )
        self.assertEqual(len(versions), 3)
        self.assertEqual(self.manifest_writes(), [(self.s3.etag(v), None) for v in versions])
        self.assertNotIn(self.trace.name.encode(), self.s3.objects[self.sums])

    def test_a_file_listed_with_two_digests_is_refused_before_any_write(self):
        # The later line matches this upload, but the earlier one says the name held other bytes.
        self.s3.objects[self.sums] = f"{'e' * 64}  {self.trace.name}\n{self.sha}  {self.trace.name}\n".encode()
        self.assertRefusal(self.trace_args, f"lists {self.trace.name} as {'e' * 64}")
        self.assertEqual(self.s3.puts, [])

    def test_a_trace_upload_cut_short_is_finished_by_an_explicit_resume(self):
        def cut(key):
            if key == self.prefix + "traces/.qbench/sample.jsonl.json":
                raise EndpointConnectionError(endpoint_url="cut before the sidecar")

        self.s3.before_put = cut
        self.assertRefusal(self.trace_args, "cut before the sidecar")
        self.s3.before_put = lambda key: None
        self.assertRefusal(self.trace_args, "claim")
        self.assertRefusal((*self.trace_args, "--resume", "--prefix-caching-required"), "claim")
        output = self.assertSuccess(*self.trace_args, "--resume")
        self.assertIn(f"keep {self.root}/traces/{self.trace.name}", output)
        self.assertEqual(self.s3.puts.count((self.prefix + "traces/" + self.trace.name, None, "*")), 1)
        self.assertIn(self.sha, self.assertSuccess("fetch", "sample", "--root", self.root))
        # A finished upload is refused by name, as is a trace file there with other bytes.
        self.assertRefusal(self.trace_args, ".qbench/sample.jsonl.json already there")
        del self.s3.objects[self.prefix + "traces/.qbench/sample.jsonl.json"]
        self.s3.objects[self.prefix + "traces/sample.jsonl"] = b'{"prompt_len": 3}\n'
        self.assertRefusal(self.trace_args, "sample.jsonl already there with other bytes")

    def test_two_uploads_cannot_both_make_one_name_live(self):
        rival = self.tmp / "another.jsonl"
        rival.write_bytes(b'{"prompt_len":22}\n')
        rival_args = ("upload", "--trace", rival, "--name", "sample", "--root", self.root)
        rival_code = []

        def rival_uploads_meanwhile(key):
            if key == self.prefix + "traces/.qbench/claims/sample/1" and not rival_code:
                rival_code.append(None)
                rival_code.append(self.cli(*rival_args)[0])

        self.s3.before_put = rival_uploads_meanwhile
        code, output = self.cli(*self.trace_args)
        self.assertEqual(sorted([code, rival_code[-1]]), [0, 1], output)
        self.assertIn("claim", output)
        self.assertNotIn(self.trace.name.encode(), self.s3.objects[self.sums])
        self.assertIn(
            hashlib.sha256(rival.read_bytes()).hexdigest(), self.assertSuccess("fetch", "sample", "--root", self.root)
        )
        # Once the version holding the name is retired, the next live upload takes the name over.
        previous = self.prefix + "traces/.qbench/another.jsonl.json"
        live = json.loads(self.s3.objects[previous])
        self.s3.objects[previous] = json.dumps(dict(live, status="retired", retired_reason="new collection")).encode()
        self.s3.before_put = lambda key: None
        self.assertSuccess(*self.trace_args, "--resume")
        self.assertIn(self.sha, self.assertSuccess("fetch", "sample", "--root", self.root))
        self.assertIn(self.prefix + "traces/.qbench/claims/sample/2", self.s3.objects)

    def test_racing_names_cannot_claim_the_same_trace_file(self):
        rival = ("upload", "--trace", self.trace, "--name", "rival", "--root", self.root)
        result = []

        def compete(key):
            if key == self.sums:
                self.s3.before_put = lambda key: None
                result.append(self.cli(*rival))

        self.s3.before_put = compete
        self.assertSuccess(*self.trace_args)
        self.assertEqual(result[0][0], 1)
        self.assertIn(".qbench-uploads/traces/sample.jsonl.json", result[0][1])
        self.assertNotIn(self.prefix + "traces/.qbench/claims/rival/1", self.s3.objects)
        other = self.trace.with_name("other.jsonl")
        other.write_bytes(self.trace.read_bytes())
        self.assertSuccess("upload", "--trace", other, "--name", "rival", "--root", self.root)

    def test_resume_requires_the_file_claim_and_recovers_a_missing_generation(self):
        file_key = self.prefix + ".qbench-uploads/traces/sample.jsonl.json"
        generation = self.prefix + "traces/.qbench/claims/sample/1"

        def interrupt(key):
            if key == generation:
                raise EndpointConnectionError(endpoint_url="cut before name claim")

        self.s3.before_put = interrupt
        self.assertRefusal(self.trace_args, "cut before name claim")
        self.assertEqual(set(self.s3.objects), {file_key})
        self.assertEqual(self.s3.puts, [(file_key, None, "*"), (generation, None, "*")])
        self.s3.before_put = lambda key: None
        self.s3.puts.clear()
        self.assertRefusal(self.trace_args, "claim")
        self.assertRefusal((*self.trace_args, "--resume", "--prefix-caching-required"), "claim")
        self.s3.puts.clear()
        self.assertSuccess(*self.trace_args, "--resume", "--dry-run")
        self.assertEqual(self.s3.puts, [])
        self.assertSuccess(*self.trace_args, "--resume")
        self.assertEqual(self.s3.objects[generation], self.s3.objects[file_key])
        self.assertIn(self.sha, self.assertSuccess("fetch", "sample", "--root", self.root))

        # An older name claim alone cannot authorize a resume.
        self.s3.objects = {generation: self.s3.objects[generation]}
        self.s3.puts.clear()
        self.assertRefusal((*self.trace_args, "--resume"), file_key)
        self.assertEqual(self.s3.puts, [])


class S3Root(P4Case):
    """An s3:// trace root resolves and caches a trace as a local one does, through the bucket's listing and reads."""

    def setUp(self):
        super().setUp()
        self.s3 = MemoryS3("bucket")
        client = mock.patch("boto3.session.Session.client", return_value=self.s3)
        client.start()
        self.addCleanup(client.stop)

    def put_trace(self, name, rows):
        data = helpers.trace_bytes(rows)
        sidecar = helpers.trace_sidecar(name, data, "jsonl")
        self.s3.objects[f"p/traces/{sidecar['file']}"] = data
        self.s3.objects[f"p/{traces.sidecar_key(sidecar['file'])}"] = json.dumps(sidecar).encode()
        return sidecar

    def test_a_bucket_root_resolves_a_name_and_caches_only_bytes_that_hash_to_it(self):
        sidecar = self.put_trace("t", [{"prompt_len": 8, "output_length": 2}])
        output = self.assertSuccess("fetch", "t", "--root", "s3://bucket/p")
        cached = Path(os.environ["XDG_CACHE_HOME"], "qbench", "traces", sidecar["sha256"])
        self.assertEqual((output.strip(), cached.read_bytes()), (str(cached), self.s3.objects["p/traces/t.jsonl"]))
        other = self.put_trace("u", [{"prompt_len": 9, "output_length": 2}])
        self.s3.objects["p/traces/u.jsonl"] = b'{"prompt_len": 9, "output_length": 3}\n'
        self.assertRefusal(("fetch", "u", "--root", "s3://bucket/p"), f"is not {other['sha256']}, its sidecar's")
        self.assertFalse(cached.with_name(other["sha256"]).exists())

    def test_a_bucket_qbench_cannot_read_stops_it_with_the_bucket_named(self):
        def no_credentials(**kw):
            raise NoCredentialsError()

        self.s3.get_paginator = lambda op: SimpleNamespace(paginate=no_credentials)
        self.assertRefusal(("fetch", "t", "--root", "s3://bucket/p"), "s3://bucket/p/traces/.qbench/: unable to locate")


class UploadRefusals(P4Case):
    """What qbench upload refuses before it writes anything, and where a retired trace goes."""

    root = "s3://bucket"
    # run_dir's run in the catalog, whatever dir it sits in.
    name = "llama-3.1-8b-instruct__bf16-tp1-vllm0.34.0__t__c8"

    def setUp(self):
        super().setUp()
        self.s3 = MemoryS3("bucket")
        client = mock.patch("boto3.session.Session.client", return_value=self.s3)
        client.start()
        self.addCleanup(client.stop)

    def run_dir(self, gpu="NVIDIA H200", name="r", status="ok", **files):
        run = self.tmp / name
        run.mkdir()
        engine = {"name": "vllm", "model_name": "Llama-3.1-8B-Instruct", "dtype": "bfloat16", "tp": 1, "ep": False}
        doc = {
            "config": {"engine": engine, "workload": {"trace": "t@" + "a" * 64}, "mode": {"concurrency": 8}},
            "provenance": {"gpu": gpu, "engine": "vllm", "engine_version": "0.34.0"},
            "run_status": {"status": status, "reason": None if status == "ok" else "launch failed"},
        }
        (run / "run.json").write_text(json.dumps(doc))
        for file, text in files.items():
            (run / file).write_text(text)
        return run

    def trace_file(self, name, *rows):
        path = self.tmp / name
        path.write_text("".join(row if isinstance(row, str) else json.dumps(row) + "\n" for row in rows))
        return path

    def upload_trace(self, path, *flags):
        return ("upload", "--trace", path, "--name", "t", *flags, "--root", self.root)

    def test_a_run_dir_the_layout_cannot_place_or_that_holds_a_key_is_refused_before_any_write(self):
        self.assertRefusal(("upload", self.run_dir("NVIDIA A100"), "--root", self.root), "none of the catalog's GPU")
        shutil.rmtree(self.tmp / "r")
        key = "hf_" + "a" * 34
        self.assertRefusal(("upload", self.run_dir(**{"server.log": key}), "--root", self.root), "access key")
        (self.tmp / "r" / "server.log").unlink()
        (self.tmp / "r" / "nsys").mkdir()
        self.assertRefusal(("upload", self.tmp / "r", "--root", self.root), "holds nsys, not files")
        (self.tmp / "r" / "nsys").rmdir()
        output = self.assertSuccess("upload", self.tmp / "r", "--root", self.root, "--dry-run")
        self.assertIn(f"would write s3://bucket/runs/h200/{self.name}/run.json", output)
        self.assertEqual(self.s3.puts, [])
        self.assertRefusal(("upload", self.tmp / "r", "--root", str(self.tmp)), "writes to a bucket")

    def test_a_name_keeps_one_live_version_and_a_retired_upload_goes_under_retired(self):
        first = self.trace_file("a.jsonl", {"prompt_len": 8, "output_length": 2})
        self.assertSuccess(*self.upload_trace(first))
        second = self.trace_file("b.jsonl", {"prompt_len": 9, "output_length": 2})
        self.assertRefusal(self.upload_trace(second), "t already has a live version, a.jsonl")
        self.assertSuccess(*self.upload_trace(second, "--status", "retired", "--retired-reason", "a later collection"))
        sidecar = json.loads(self.s3.objects["traces/.qbench/retired/b.jsonl.json"])
        self.assertEqual((sidecar["status"], sidecar["retired_reason"]), ("retired", "a later collection"))
        self.assertEqual(self.s3.objects["traces/retired/b.jsonl"], second.read_bytes())
        self.assertIn(b"  retired/b.jsonl\n", self.s3.objects["traces/SHA256SUMS"])

    def test_a_traces_format_comes_from_its_first_row_and_every_line_must_be_json(self):
        turn = {"messages": [], "prompt_tokens": 1, "osl_tokens": 1}
        agent = self.trace_file("agent.jsonl", {"session_id": "s", "turns": [turn]})
        output = self.assertSuccess(*self.upload_trace(agent, "--dry-run"))
        sidecar = json.loads(output.split("traces/.qbench/agent.jsonl.json: ", 1)[1].splitlines()[0])
        self.assertEqual(
            (sidecar["format"], sidecar["endpoint"], sidecar["prefix_caching_required"]),
            ("trajectory", "/v1/chat/completions", True),
        )
        self.assertEqual(self.s3.puts, [])
        self.assertRefusal(self.upload_trace(self.trace_file("x.jsonl", {"text": "hi"})), "not a trajectory")
        broken = self.trace_file("y.jsonl", {"prompt_len": 8, "output_length": 2}, "{cut\n")
        self.assertRefusal(self.upload_trace(broken), "y.jsonl:2 is not JSON")

    def test_every_record_is_read_by_its_formats_reader_before_anything_is_written(self):
        turn = {"messages": [{"role": "user", "content": "hi"}], "prompt_tokens": 5, "osl_tokens": 2}
        request = {"session_id": "t", "prompt_token_ids": [11], "output_length": 2}
        mixed = self.trace_file("mix.jsonl", {"session_id": "s", "turns": [turn]}, request)
        self.assertRefusal(self.upload_trace(mixed), "mix.jsonl:2: not an agent session")
        empty = self.trace_file("e.jsonl", {"prompt_len": 2}, {})
        self.assertRefusal(self.upload_trace(empty), "e.jsonl:2: need prompt_token_ids, prompt_len, or input_length")
        self.assertEqual(self.s3.puts, [])

    def test_a_run_is_named_by_its_run_json_so_a_copy_cannot_make_a_second_record(self):
        self.assertSuccess("upload", self.run_dir(name="copy-one"), "--root", self.root)
        self.assertRefusal(("upload", self.run_dir(name="copy-two"), "--root", self.root), "run.json already there")
        runs = sorted(k for k in self.s3.objects if k.endswith("/run.json"))
        self.assertEqual(runs, [f"runs/h200/{self.name}/run.json"])

    def test_a_run_that_failed_before_its_gpu_was_seen_goes_to_its_own_folder_still_failed(self):
        # A launch that failed before its server bound: no GPU, no engine version, a workload never resolved.
        run = self.run_dir(gpu="", status="failed")
        doc = json.loads((run / "run.json").read_text())
        doc["config"].update(run_name="llama", workload={})
        doc["provenance"].update(started="2026-11-30T02:29:07.123456+00:00", engine_version=None)
        (run / "run.json").write_text(json.dumps(doc))
        self.assertSuccess("upload", run, "--root", self.root)
        archived = json.loads(self.s3.objects[f"{upload.NO_GPU}/llama__20261130T022907.123456Z/run.json"])
        self.assertEqual((archived["run_status"]["status"], archived["provenance"]["gpu"]), ("failed", ""))
        # A run that finished needs its GPU folder.
        self.assertRefusal(
            ("upload", self.run_dir(gpu="", name="ok"), "--root", self.root), "none of the catalog's GPU"
        )

    def test_a_partial_run_that_names_no_gpu_goes_to_its_own_folder_still_partial(self):
        # An attached server's run records no GPU; some of its requests timed out.
        run = self.run_dir(gpu="", status="partial")
        doc = json.loads((run / "run.json").read_text())
        doc["config"]["run_name"] = "llama"
        doc["provenance"]["started"] = "2026-11-30T01:00:00.123456+00:00"
        doc["run_status"]["reason"] = "3 failed (timeout=3)"
        (run / "run.json").write_text(json.dumps(doc))
        self.assertSuccess("upload", run, "--root", self.root)
        archived = json.loads(self.s3.objects[f"{upload.PARTIAL_NO_GPU}/llama__20261130T010000.123456Z/run.json"])
        self.assertEqual(archived["run_status"], {"status": "partial", "reason": "3 failed (timeout=3)"})
        self.assertEqual(archived["provenance"]["gpu"], "")

    def test_a_run_upload_cut_short_needs_resume_and_a_finished_one_is_refused(self):
        run = self.run_dir(**{"server.log": "started\n"})
        prefix = f"runs/h200/{self.name}"

        def cut(key):
            if key.endswith("/run.json"):
                raise EndpointConnectionError(endpoint_url="cut before run.json")

        self.s3.before_put = cut
        self.assertRefusal(("upload", run, "--root", self.root), "cut before run.json")
        self.s3.before_put = lambda key: None
        self.s3.objects[f"{prefix}/server.log"] = b"another run\n"
        self.assertRefusal(("upload", run, "--root", self.root, "--resume"), "server.log")
        self.s3.objects[f"{prefix}/server.log"] = b"started\n"
        self.assertRefusal(("upload", run, "--root", self.root), "claim")
        output = self.assertSuccess("upload", run, "--root", self.root, "--resume")
        self.assertIn(f"keep {self.root}/{prefix}/server.log", output)
        self.assertEqual(self.s3.objects[f"{prefix}/run.json"], (run / "run.json").read_bytes())
        self.assertRefusal(("upload", run, "--root", self.root), "run.json already there")

    def test_a_run_json_that_is_not_a_run_record_is_refused_by_name_and_the_batch_goes_on(self):
        bad = self.tmp / "bad"
        bad.mkdir()
        (bad / "run.json").write_text("[]")
        code, output = self.cli("upload", bad, self.run_dir(), "--root", self.root)
        self.assertEqual(code, 1, output)
        self.assertIn(f"REFUSED {bad}: {bad}: run.json is not a run record", output)
        self.assertIn(f"runs/h200/{self.name}/run.json", self.s3.objects)

    def test_competing_run_upload_cannot_write_a_file_to_the_winners_directory(self):
        first = self.run_dir(name="one", **{"first.log": "first"})
        second = self.run_dir(name="two", **{"second.log": "second"})
        nested = []

        def other_upload_takes_claim(key):
            if not nested:
                nested.append(key)
                nested.append(self.cli("upload", second, "--root", self.root)[0])

        self.s3.before_put = other_upload_takes_claim
        self.assertRefusal(("upload", first, "--root", self.root), "claim")
        self.assertEqual(nested[1], 0)
        self.assertEqual(self.s3.puts[0], (nested[0], None, "*"))
        self.assertFalse(any(key.endswith("/first.log") for key, _, _ in self.s3.puts))
        self.assertTrue(any(key.endswith("/second.log") for key in self.s3.objects))

    def test_resume_requires_the_claimed_run_document_and_file_inventory(self):
        run = self.run_dir(**{"one.log": "first"})
        args = ("upload", run, "--root", self.root)
        self.assertRefusal((*args, "--resume"), "claim")

        def interrupt_first_file(key):
            if key.endswith("/one.log"):
                raise EndpointConnectionError(endpoint_url="cut after claim")

        self.s3.before_put = interrupt_first_file
        self.assertRefusal(args, "cut after claim")
        self.s3.before_put = lambda key: None
        self.s3.puts.clear()
        changed = run / "new.log"
        changed.write_text("new")
        self.assertRefusal((*args, "--resume"), "claim")
        changed.unlink()
        record = run / "run.json"
        original = record.read_bytes()
        record.write_bytes(original + b"\n")
        self.assertRefusal((*args, "--resume"), "claim")
        record.write_bytes(original)
        other = f"runs/h200/{self.name}/foreign.log"
        self.s3.objects[other] = b"foreign"
        self.assertRefusal((*args, "--resume"), "foreign.log")
        self.assertEqual(self.s3.puts, [])
        del self.s3.objects[other]
        self.assertSuccess(*args, "--resume")
        self.assertTrue(all(none == "*" for _, _, none in self.s3.puts))

    def test_retired_matching_bytes_do_not_release_an_in_progress_live_claim(self):
        old = self.trace_file("old.jsonl", {"prompt_len": 8})
        current = self.trace_file("current.jsonl", {"prompt_len": 8})
        rival = self.trace_file("rival.jsonl", {"prompt_len": 9})
        self.assertSuccess(*self.upload_trace(old, "--status", "retired", "--retired-reason", "old"))
        nested = []

        def compete(key):
            if key.endswith("/current.jsonl") and not nested:
                nested.append(True)
                nested.append(self.cli(*self.upload_trace(rival))[0])

        self.s3.before_put = compete
        self.assertSuccess(*self.upload_trace(current))
        self.assertEqual(nested, [True, 1])
        self.assertNotIn(b"rival.jsonl", self.s3.objects["traces/SHA256SUMS"])
        self.assertSuccess("fetch", "t", "--root", self.root)

    def test_sglang_observed_and_configured_data_parallelism_are_in_the_run_name(self):
        for dp, log in [(1, {}), (2, {}), (4, {"data_parallel_size": 4})]:
            run = self.run_dir(name=str(dp))
            r = run / "run.json"
            doc = json.loads(r.read_text())
            doc["config"]["engine"].update(name="sglang", extra={"sglang": {"dp_size": min(dp, 2)}})
            doc["provenance"].update(engine="sglang", engine_version="0.5.23", server_observed={"log": log})
            r.write_text(json.dumps(doc))
            self.assertSuccess("upload", run, "--root", self.root)
            layout = "tp1" if dp == 1 else f"tp1x{dp}"
            self.assertTrue(
                any(f"bf16-{layout}-sglang0.5.23" in key for key in self.s3.objects if key.startswith("runs/"))
            )

    def test_quettaserve_upload_accepts_paths_alongside_engine_flags(self):
        run = self.run_dir()
        path = run / "run.json"
        doc = json.loads(path.read_text())
        doc["config"]["engine"].update(
            name="quettaserve",
            extra={"bench_bin": "/bin/bench", "quettaserve_config": "/model/config.json", "quettaserve": {}},
        )
        doc["provenance"].update(engine="quettaserve", engine_version="abc123")
        path.write_text(json.dumps(doc))
        self.assertSuccess("upload", run, "--root", self.root)
        key = f"runs/h200/{self.name.replace('vllm0.34.0', 'quettaserveabc123')}/run.json"
        self.assertEqual(self.s3.objects[key], path.read_bytes())

    def test_failed_attempts_keep_their_full_start_time_and_the_successful_retry_its_plain_key(self):
        for frac in ["123456", "123457"]:
            run = self.run_dir(name=frac, status="failed")
            record = run / "run.json"
            doc = json.loads(record.read_text())
            doc["config"].update(run_name="test", workload={})
            doc["provenance"].update(started=f"2026-11-30T02:29:07.{frac}+00:00")
            record.write_text(json.dumps(doc))
            self.assertSuccess("upload", run, "--root", self.root)
        self.assertSuccess("upload", self.run_dir(), "--root", self.root)
        self.assertEqual(len([key for key in self.s3.objects if key.endswith("/run.json")]), 3)

    def test_a_partial_run_is_archived_so_its_ok_rerun_takes_the_catalog_name(self):
        # Some requests timed out; the point ran again once the dir was cleared and came back ok.
        partial = self.run_dir(name="first", status="partial")
        doc = json.loads((partial / "run.json").read_text())
        doc["config"]["run_name"] = "llama"
        doc["provenance"]["started"] = "2026-11-30T01:00:00+00:00"
        doc["run_status"]["reason"] = "3 failed (timeout=3)"
        (partial / "run.json").write_text(json.dumps(doc))
        self.assertSuccess("upload", partial, "--root", self.root)
        self.assertSuccess("upload", self.run_dir(name="rerun"), "--root", self.root)
        archived = json.loads(self.s3.objects["archive/partial/h200/llama__20261130T010000.000000Z/run.json"])
        self.assertEqual(archived["run_status"]["status"], "partial")
        self.assertIn(f"runs/h200/{self.name}/run.json", self.s3.objects)

    def test_malformed_nested_record_does_not_stop_a_batch(self):
        for i, (path, value) in enumerate(
            [
                (("provenance", "gpu"), 7),
                (("provenance", "engine"), ["vllm"]),
                (("config", "engine", "extra"), ["bad"]),
                (("config", "engine", "extra"), {"vllm": "bad"}),
                (("run_status",), 0),
            ]
        ):
            self.s3.objects.clear()
            bad = self.run_dir(name=f"bad{i}")
            record = bad / "run.json"
            doc = json.loads(record.read_text())
            node = doc
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            record.write_text(json.dumps(doc))
            good = self.run_dir(name=f"good{i}")
            code, output = self.cli("upload", bad, good, "--root", self.root)
            self.assertEqual(code, 1)
            self.assertIn(f"REFUSED {bad}", output)
            self.assertEqual(self.s3.objects[f"runs/h200/{self.name}/run.json"], (good / "run.json").read_bytes())

    def test_competing_successors_write_only_the_claim_winner_at_generation_two(self):
        old = self.trace_file("old.jsonl", {"prompt_len": 1})
        ours = self.trace_file("ours.jsonl", {"prompt_len": 2})
        rival = self.trace_file("rival.jsonl", {"prompt_len": 3})
        self.assertSuccess(*self.upload_trace(old))
        old_key = sidecar_key(old.name)
        old_live = self.s3.objects[old_key]
        self.s3.objects[old_key] = json.dumps(
            {**json.loads(old_live), "status": "retired", "retired_reason": "old"}
        ).encode()
        nested = []
        claim = "traces/.qbench/claims/t/2"

        def compete(key):
            if key == claim and not nested:
                nested.append(True)
                nested.append(self.cli(*self.upload_trace(rival))[0])

        self.s3.before_put = compete
        self.assertRefusal(self.upload_trace(ours), "claim")
        self.assertEqual(nested, [True, 0])
        self.assertEqual(self.s3.puts.count((claim, None, "*")), 2)
        self.assertNotIn(b"ours.jsonl", self.s3.objects["traces/SHA256SUMS"])
        self.assertNotIn("traces/ours.jsonl", self.s3.objects)
        self.assertIn(
            hashlib.sha256(rival.read_bytes()).hexdigest(), self.assertSuccess("fetch", "t", "--root", self.root)
        )

        # If statuses change independently, the highest still-live generation wins.
        self.s3.objects[old_key] = old_live
        self.assertIn(
            hashlib.sha256(rival.read_bytes()).hexdigest(), self.assertSuccess("fetch", "t", "--root", self.root)
        )
        key = sidecar_key(rival.name)
        self.s3.objects[key] = json.dumps({**json.loads(self.s3.objects[key]), "status": "retired"}).encode()
        self.assertIn(
            hashlib.sha256(old.read_bytes()).hexdigest(), self.assertSuccess("fetch", "t", "--root", self.root)
        )

    def test_a_pending_legacy_claim_cannot_be_skipped_or_resumed_without_its_complete_identity(self):
        old = self.trace_file("old.jsonl", {"prompt_len": 1})
        new = self.trace_file("new.jsonl", {"prompt_len": 2})
        legacy = "traces/.qbench-live/t.json"
        digest = hashlib.sha256(old.read_bytes()).hexdigest()
        self.s3.objects[legacy] = json.dumps({"file": old.name, "sha256": digest}).encode()
        self.assertRefusal(self.upload_trace(new), "legacy")
        self.assertRefusal(self.upload_trace(old, "--resume"), "legacy")
        self.assertEqual(self.s3.puts, [])
        self.s3.objects[sidecar_key(old.name)] = json.dumps(
            {
                "name": "t",
                "file": old.name,
                "sha256": digest,
                "bytes": old.stat().st_size,
                "format": "jsonl",
                "endpoint": "/v1/completions",
                "prefix_caching_required": False,
                "collected": None,
                "status": "retired",
                "retired_reason": "new collection",
            }
        ).encode()
        self.s3.objects["traces/" + old.name] = old.read_bytes()
        self.assertSuccess(*self.upload_trace(new))
        self.assertIn("traces/.qbench/claims/t/1", self.s3.objects)
        self.assertIn(legacy, self.s3.objects)

    def test_a_prebind_failure_keeps_observed_hardware_and_is_archivable(self):
        out = self.tmp / "attempt"
        cfg = helpers.bench_config("early")
        with (
            mock.patch.object(runner.launcher, "accelerator", return_value=("NVIDIA H200", 0)),
            mock.patch.object(runner, "serve_one", side_effect=RuntimeError("launch failed before bind")),
            self.assertRaisesRegex(RuntimeError, "before bind"),
        ):
            runner.run_one(cfg, out)
        self.assertSuccess("upload", out, "--root", self.root)
        keys = [k for k in self.s3.objects if k.endswith("/run.json")]
        self.assertEqual(len(keys), 1)
        self.assertTrue(keys[0].startswith("archive/failed/h200/early__"))
        saved = json.loads(self.s3.objects[keys[0]])
        self.assertEqual(saved["provenance"]["gpu"], "NVIDIA H200")
        self.assertEqual(saved["run_status"]["status"], "failed")

    def test_a_sidecar_cannot_occupy_a_claim_key(self):
        doc = helpers.trace_sidecar("t", b"a", fmt="jsonl", file="claims/t/1")
        with self.assertRaisesRegex(ValueError, "reserved trace claim key"):
            traces.check_sidecar(doc, sidecar_key(doc["file"]))
        doc["file"] = "claims"
        self.assertEqual(traces.check_sidecar(doc, sidecar_key("claims")), doc)
