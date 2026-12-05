"""qbench upload and an s3:// trace root, against a bucket in memory: create-only objects, claims, the SHA256SUMS append."""

import contextlib
import functools
import hashlib
import importlib
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest

from quettabench import compare, profiler, runner, upload
from quettabench.config import loader
from quettabench.metrics.results import config_record
from quettabench.workloads import traces
from quettabench.workloads.traces import sidecar_key
from tests.contracts import helpers
from tests.contracts.helpers import P4Case

# qbench upload and s3:// roots are the s3 extra; the rest of the suite runs without it.
pytest.importorskip("boto3")

from botocore.exceptions import EndpointConnectionError, ReadTimeoutError  # noqa: E402

from tests.contracts.fake_s3 import MemoryS3  # noqa: E402
from tests.contracts.test_runner import SWEEP, handle_at, measured, scratch_configs  # noqa: E402

ENGINE = {"name": "vllm", "model_name": "Llama-3.1-8B-Instruct", "dtype": "bfloat16", "tp": 1, "ep": False}


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BucketCase(P4Case):
    bucket = "bucket"
    root = "s3://bucket"

    def setUp(self):
        super().setUp()
        self.s3 = MemoryS3(self.bucket)
        # Covers boto3.client and explicitly constructed Sessions, using only memory.
        client = mock.patch("boto3.session.Session.client", return_value=self.s3)
        client.start()
        self.addCleanup(client.stop)

    def run_dir(self, gpu="NVIDIA H200", name="r", status="ok", engine=None, config=None, provenance=None, **files):
        """A run dir whose run.json takes the engine, config and provenance fields given, with files beside it."""
        run = self.tmp / name
        run.mkdir()
        cfg = {"engine": {**ENGINE, **(engine or {})}, "workload": {"trace": "w@" + "a" * 64}}
        # The trace it replays, live in the bucket, as a run needs it to take a live key.
        live = {**helpers.trace_sidecar("w", b""), "sha256": "a" * 64}
        self.s3.objects.setdefault(sidecar_key("w.jsonl"), json.dumps(live).encode())
        cfg.update({"mode": {"concurrency": 8}, **(config or {})})
        prov = {"gpu": gpu, "engine": "vllm", "engine_version": "0.34.0", **(provenance or {})}
        run_status = {"status": status, "reason": None if status == "ok" else "launch failed"}
        (run / "run.json").write_text(json.dumps({"config": cfg, "provenance": prov, "run_status": run_status}))
        for file, text in files.items():
            (run / file).write_text(text)
        return run

    def upload_argv(self, *args):
        return ("upload", *args, "--root", self.root)

    def fetched(self, name):
        """What qbench fetch prints for name: the path of its cached file, named by its sha256."""
        return self.assertSuccess("fetch", name, "--root", self.root)

    def cut_before(self, suffix):
        """Drop the connection on each PUT of a key ending in suffix, as a network cut would."""

        def cut(key):
            if key.endswith(suffix):
                raise EndpointConnectionError(endpoint_url=f"cut before {suffix}")

        self.s3.before_put = cut

    def once_before_put(self, matches, *argv):
        """Run qbench argv once, just before the first PUT whose key matches; the list gets its exit code and output."""
        ran = []

        def before_put(key):
            if not ran and matches(key):
                ran.append(None)
                ran[0] = self.cli(*argv)

        self.s3.before_put = before_put
        return ran


class RunnerPublication(BucketCase):
    def test_only_finalized_points_can_publish(self):
        for reuse, held in ((True, False), (True, True), (False, True)):
            concurrencies = [1, 4] if reuse else [1]
            sweep = {**SWEEP, "matrix": {"mode.concurrency": concurrencies}}
            releasing, finish = threading.Event(), threading.Event()

            def launch(spec, out, **kw):
                handle = handle_at(spec, out)
                handle.gpu = "NVIDIA H200"
                handle.stop = lambda: stop(handle)
                return handle

            def stop(handle):
                releasing.set()
                if not finish.wait(10):
                    raise AssertionError("upload did not inspect points while release was pending")
                handle.held_gpus = ["0"] if held else []

            def measure(trace, driver, mode, writer, workload):
                writer.finish({"requests": 4})

            self.s3.objects.clear()
            with (
                self.subTest(reuse=reuse, held=held),
                scratch_configs("publish", sweep) as (path, out),
                measured(measure) as (started, _),
                mock.patch.object(
                    runner.launcher, "urlopen", side_effect=lambda *a, **k: io.BytesIO(b'{"version":"0.34.0"}')
                ),
                ThreadPoolExecutor(max_workers=1) as pool,
            ):
                started.side_effect = launch
                task = pool.submit(
                    runner.main, path, ["engine.model=/w"], results_dir=out, allow_unverified=True, reuse_server=reuse
                )
                dirs = [out / f"publish-concurrency{c}" for c in concurrencies]
                try:
                    self.assertTrue(releasing.wait(10), "runner did not reach device release")
                    for folder in dirs:
                        self.assertRefusal(self.upload_argv(folder), "finalizing")
                        measured_doc = json.loads((folder / "run.json").read_text())
                        self.assertEqual(measured_doc["summary"], {"requests": 4})
                        self.assertEqual(measured_doc["run_status"]["status"], "finalizing")
                        self.assertIn("finalizing", compare.not_comparable(measured_doc))
                        with self.assertRaisesRegex(ValueError, "run.json already exists"):
                            profiler.measure_energy(folder, None, None)
                    self.assertFalse(self.s3.objects)
                    # A second producer must stop before prepare_runs can clear any of these points.
                    with mock.patch.object(runner, "prepare_runs", return_value=[]) as prepare:
                        with self.assertRaisesRegex(runner.ConfigError, "active"):
                            runner.main(
                                path, ["engine.model=/w"], results_dir=out, allow_unverified=True, overwrite=True
                            )
                        runner.main(path, ["engine.model=/w", "run_name=other"], results_dir=out, allow_unverified=True)
                        prepare.assert_called_once()
                finally:
                    finish.set()
                self.assertEqual(task.result(timeout=10), int(held))
                for folder in dirs:
                    self.assertSuccess(*self.upload_argv(folder))
                records = {k: json.loads(v) for k, v in self.s3.objects.items() if k.endswith("/run.json")}
                self.assertEqual(len(records), len(dirs))
                for key, doc in records.items():
                    self.assertTrue(key.startswith(f"archive/{'failed' if held else 'non-comparable'}/h200/"), key)
                    self.assertEqual(doc["run_status"]["status"], "failed" if held else "ok")
                    self.assertEqual(doc["summary"], {"requests": 4})
                    self.assertEqual(set(doc["run_status"]), {"status", "reason"})


class UploadChallenge(BucketCase):
    bucket = "challenge-bucket"
    root = "s3://challenge-bucket/independent/p4"
    prefix = "independent/p4/"
    sums = prefix + "traces/SHA256SUMS"

    def setUp(self):
        super().setUp()
        self.trace = self.tmp / "sample.jsonl"
        self.trace.write_bytes(b'{"prompt_token_ids":[301,42],"output_length":2}\n')
        self.sha = sha256_of(self.trace)
        self.trace_args = self.upload_argv("--trace", str(self.trace), "--name", "sample", "--status", "live")

    def manifest_writes(self):
        return [(match, none) for key, match, none in self.s3.puts if key == self.sums]

    def check_manifest(self, prefix=b""):
        current = self.s3.objects[self.sums]
        self.assertTrue(current.startswith(prefix), "existing checksum lines must survive byte-for-byte")
        lines = current[len(prefix) :].decode().splitlines()
        self.assertEqual([line.split() for line in lines], [[self.sha, self.trace.name]])

    def failed_run(self):
        name = "llama__bf16-tp1-vllm0.34.0__sample__c1"
        files = {"engine.json": '{"engine": "vllm"}', "requests.jsonl": '{"success":false}\n'}
        config, started = {"run_name": name, "workload": {"trace": "sample"}}, {"started": "2026-11-20T01:00:00Z"}
        return self.run_dir(name=name, status="failed", config=config, provenance=started, **files)

    def test_retried_put_meets_its_own_bytes(self):
        real_put = self.s3.put_object

        def committed_then_timed_out(**request):
            # The first attempt landed, its reply was lost, and the retry meets it.
            body = request["Body"]
            self.s3.objects[request["Key"]] = body.read() if hasattr(body, "read") else bytes(body)
            if hasattr(body, "seek"):
                body.seek(0)
            return real_put(**request)

        self.s3.put_object = committed_then_timed_out
        run = self.failed_run()
        self.assertSuccess(*self.upload_argv(str(run)))
        self.assertSuccess(*self.trace_args)
        dest = f"{self.prefix}archive/failed/h200/{run.name}__20261120T010000.000000Z"
        self.assertTrue(all(self.s3.objects[f"{dest}/{f.name}"] == f.read_bytes() for f in run.iterdir()))
        self.assertEqual(self.s3.objects[self.prefix + "traces/" + self.trace.name], self.trace.read_bytes())

    def test_racing_run_json_is_kept(self):
        run, winner = self.failed_run(), b"competing upload"

        def competing_writer(key):
            if key.endswith("/run.json"):
                self.s3.objects[key] = winner

        self.s3.before_put = competing_writer
        self.assertRefusal(self.upload_argv(str(run)), "run.json")
        (marker,) = [k for k in self.s3.objects if k.endswith("/run.json")]
        self.assertEqual(self.s3.objects[marker], winner)
        self.assertIn((marker, None, "*"), self.s3.puts)

    def test_trace_upload_layout(self):
        self.assertSuccess(*self.trace_args)
        folder = self.prefix + "traces/"
        self.assertEqual(self.s3.objects[folder + self.trace.name], self.trace.read_bytes())
        meta = json.loads(self.s3.objects[folder + ".qbench/" + self.trace.name + ".json"])
        self.assertEqual(
            (meta["file"], meta["name"], meta["sha256"], meta["bytes"], meta["status"]),
            (self.trace.name, "sample", self.sha, self.trace.stat().st_size, "live"),
        )
        # qbd/sync.py::_sync_workload_files accepts every immediate child of traces/, regardless of suffix.
        children = [k[len(folder) :] for k in self.s3.objects if k.startswith(folder)]
        self.assertEqual({k for k in children if "/" not in k}, {self.trace.name, "SHA256SUMS"})
        self.check_manifest()
        self.assertEqual(self.manifest_writes(), [(None, "*")])
        self.assertTrue(all(m is None and n == "*" for _, m, n in self.s3.puts))

    def test_manifest_append_is_conditional(self):
        before = b"a" * 64 + b"  old.jsonl\n"
        self.s3.objects[self.sums] = before
        self.assertSuccess(*self.trace_args)
        self.check_manifest(before)
        self.assertEqual(self.manifest_writes(), [(self.s3.etag(before), None)])
        self.assertTrue(all(key == self.sums or (match is None and none == "*") for key, match, none in self.s3.puts))

    def test_manifest_listing_the_file(self):
        mine, other = f"{self.sha}  {self.trace.name}\n", f"{'e' * 64}  {self.trace.name}\n"
        # Two digests are refused even when the later line matches this upload.
        for listing, refusal in ((mine, None), (other, f"as {'e' * 64}"), (other + mine, f"as {'e' * 64}")):
            with self.subTest(listing=listing):
                self.s3.objects, self.s3.puts = {self.sums: listing.encode()}, []
                if refusal:
                    self.assertRefusal(self.trace_args, refusal)
                    self.assertEqual(self.s3.puts, [])
                else:
                    self.assertSuccess(*self.trace_args)
                    self.assertEqual(self.manifest_writes(), [])
                self.assertEqual(self.s3.objects[self.sums], listing.encode())

    def test_manifest_not_utf8(self):
        self.s3.objects[self.sums] = b"\xff\xfe" + b"a" * 64 + b"  old.jsonl\n"
        self.assertRefusal(self.trace_args, f"{self.root}/traces/SHA256SUMS is not UTF-8")

    def test_manifest_create_race(self):
        rival = b"a" * 64 + b"  won.jsonl\n"

        def win_create(key):
            if key == self.sums and key not in self.s3.objects:
                self.s3.objects[key] = rival

        self.s3.before_put = win_create
        self.assertSuccess(*self.trace_args)
        self.check_manifest(rival)
        self.assertEqual(self.manifest_writes(), [(None, "*"), (self.s3.etag(rival), None)])

    def test_manifest_contention_gives_up(self):
        self.s3.objects[self.sums] = b"a" * 64 + b"  existing.jsonl\n"
        versions = []

        def beat_each_put(key):
            if key == self.sums:
                versions.append(self.s3.objects[key])
                self.s3.objects[key] += ("b" * 64 + f"  rival-{len(versions)}.jsonl\n").encode()

        self.s3.before_put = beat_each_put
        self.assertRefusal(self.trace_args, "--resume")
        self.assertEqual(len(versions), 3)
        self.assertEqual(self.manifest_writes(), [(self.s3.etag(v), None) for v in versions])
        self.assertNotIn(self.trace.name.encode(), self.s3.objects[self.sums])

    def test_trace_resume(self):
        self.cut_before(".qbench/sample.jsonl.json")
        self.assertRefusal(self.trace_args, "cut before .qbench/sample.jsonl.json")
        self.s3.before_put = lambda key: None
        self.assertRefusal(self.trace_args, "claim")
        self.assertRefusal((*self.trace_args, "--resume", "--prefix-caching-required"), "claim")
        output = self.assertSuccess(*self.trace_args, "--resume")
        self.assertIn(f"keep {self.root}/traces/{self.trace.name}", output)
        self.assertEqual(self.s3.puts.count((self.prefix + "traces/" + self.trace.name, None, "*")), 1)
        self.assertIn(self.sha, self.fetched("sample"))
        # A finished upload is refused by name, as is a trace file there with other bytes.
        self.assertRefusal(self.trace_args, ".qbench/sample.jsonl.json already there")
        del self.s3.objects[self.prefix + "traces/.qbench/sample.jsonl.json"]
        self.s3.objects[self.prefix + "traces/sample.jsonl"] = b'{"prompt_len": 3}\n'
        self.assertRefusal((*self.trace_args, "--resume"), "sample.jsonl already there with other bytes")

    def test_checksum_after_payload(self):
        self.cut_before("traces/" + self.trace.name)
        self.assertRefusal(self.trace_args, "cut before")
        self.assertNotIn(self.sums, self.s3.objects)

    def test_racing_names_one_file(self):
        argv = self.upload_argv("--trace", self.trace, "--name", "rival")
        rival = self.once_before_put(lambda key: key == self.prefix + "traces/" + self.trace.name, *argv)
        self.assertSuccess(*self.trace_args)
        self.assertEqual(rival[0][0], 1)
        self.assertIn(".qbench-uploads/traces/sample.jsonl.json", rival[0][1])
        self.assertNotIn(self.prefix + "traces/.qbench/claims/rival/1", self.s3.objects)
        other = self.trace.with_name("other.jsonl")
        other.write_bytes(self.trace.read_bytes())
        self.assertSuccess(*self.upload_argv("--trace", other, "--name", "rival"))

    def test_trace_resume_needs_file_claim(self):
        file_key = self.prefix + ".qbench-uploads/traces/sample.jsonl.json"
        generation = self.prefix + "traces/.qbench/claims/sample/1"

        self.cut_before(generation)
        self.assertRefusal(self.trace_args, f"cut before {generation}")
        self.assertEqual(set(self.s3.objects), {file_key})
        self.assertEqual(self.s3.puts, [(file_key, None, "*"), (generation, None, "*")])
        self.s3.before_put = lambda key: None
        self.s3.puts.clear()
        self.assertSuccess(*self.trace_args, "--resume", "--dry-run")
        self.assertEqual(self.s3.puts, [])
        self.assertSuccess(*self.trace_args, "--resume")
        self.assertEqual(json.loads(self.s3.objects[generation]), json.loads(self.s3.objects[file_key])["sidecar"])
        self.assertIn(self.sha, self.fetched("sample"))
        # An older name claim alone cannot authorize a resume.
        self.s3.objects = {generation: self.s3.objects[generation]}
        self.s3.puts.clear()
        self.assertRefusal((*self.trace_args, "--resume"), file_key)
        self.assertEqual(self.s3.puts, [])

    def test_corrupt_claims_refused(self):
        file_key = self.prefix + ".qbench-uploads/traces/sample.jsonl.json"
        rival = {"name": "rival", "file": self.trace.name, "sha256": "e" * 64}
        rival_claim = {"generation": "traces/.qbench/claims/rival/1", "sidecar": rival}
        generation = self.prefix + rival_claim["generation"]
        for objects, flags, key in (
            ({file_key: b"{cut sho"}, (), file_key),
            ({file_key: b"\xff\xfe"}, ("--resume",), file_key),
            ({file_key: json.dumps(rival_claim).encode(), generation: b'{"name": "riv'}, (), generation),
        ):
            with self.subTest(flags=flags, key=key):
                self.s3.objects, self.s3.puts = dict(objects), []
                self.assertRefusal((*self.trace_args, *flags), f"{self.root}/{key.removeprefix(self.prefix)}")
                self.assertEqual(self.s3.puts, [])


class S3Root(BucketCase):
    """An s3:// trace root resolves and caches a trace as a local one does, through the bucket's listing and reads."""

    root = "s3://bucket/p"

    def put_trace(self, name, rows):
        data = helpers.trace_bytes(rows)
        sidecar = helpers.trace_sidecar(name, data, "jsonl")
        self.s3.objects[f"p/traces/{sidecar['file']}"] = data
        self.s3.objects[f"p/{traces.sidecar_key(sidecar['file'])}"] = json.dumps(sidecar).encode()
        return sidecar

    def test_bucket_fetch_checks_sha256(self):
        sidecar = self.put_trace("t", [{"prompt_len": 8, "output_length": 2}])
        output = self.fetched("t")
        cached = Path(os.environ["XDG_CACHE_HOME"], "qbench", "traces", sidecar["sha256"])
        self.assertEqual((output.strip(), cached.read_bytes()), (str(cached), self.s3.objects["p/traces/t.jsonl"]))
        other = self.put_trace("u", [{"prompt_len": 9, "output_length": 2}])
        self.s3.objects["p/traces/u.jsonl"] = b'{"prompt_len": 9, "output_length": 3}\n'
        self.assertRefusal(("fetch", "u", "--root", self.root), f"is not {other['sha256']}, its sidecar's")
        self.assertFalse(cached.with_name(other["sha256"]).exists())

    def test_stream_errors_close_the_object(self):
        class Broken(io.BytesIO):
            def read(self, *args):
                raise ReadTimeoutError(endpoint_url="interrupted stream")

        bucket = traces.S3Bucket(self.root)
        for method, args in (
            (bucket.read, ()),
            (bucket.download, (self.tmp / "dest",)),
            (bucket.sha256, ()),
            (bucket.versioned, ()),
        ):
            with self.subTest(operation=method.__name__):
                stream = Broken(b"some bytes")
                with mock.patch.object(self.s3, "get_object", return_value={"Body": stream, "ETag": "etag"}):
                    with self.assertRaisesRegex(traces.ConfigError, "s3://bucket/p/artifact:.*interrupted stream"):
                        method("artifact", *args)
                self.assertTrue(stream.closed)
        self.assertIsNone(bucket.sha256("missing"))
        self.assertIsNone(bucket.versioned("missing"))
        with self.assertRaisesRegex(traces.ConfigError, "s3://bucket/p/missing"):
            bucket.read("missing")


class UploadRefusals(BucketCase):
    """What qbench upload refuses before it writes anything, and where a retired trace goes."""

    # run_dir's run in the catalog, whatever dir it sits in.
    name = "llama-3.1-8b-instruct__bf16-tp1-vllm0.34.0__w-" + "a" * 64 + "__c8"

    def trace_file(self, name, *rows):
        path = self.tmp / name
        path.write_text("".join(row if isinstance(row, str) else json.dumps(row) + "\n" for row in rows))
        return path

    def upload_trace(self, path, *flags):
        return self.upload_argv("--trace", path, "--name", "t", *flags)

    def test_claim_refusal_before_copies(self):
        # The module qbench upload imports when it runs: a test that re-imports quettabench may have replaced it.
        module = importlib.import_module("quettabench.upload")
        run = self.run_dir(**{"server.log": "started\n", "requests.jsonl": "{}\n"})
        with mock.patch.object(module, "staged_file", wraps=module.staged_file) as staged:
            self.assertSuccess(*self.upload_argv(run))
            copied = sorted(call.args[0].name for call in staged.call_args_list)
            self.assertEqual(copied, ["requests.jsonl", "run.json", "server.log"])
            for tp, claimed, flags, refusal in (
                (2, True, (), "upload claim already exists; normal upload stops here"),
                (4, False, ("--resume",), "no matching upload claim to resume"),
                (8, True, ("--resume",), "no matching upload claim to resume"),
            ):
                staged.reset_mock()
                other = self.run_dir(name=f"tp{tp}", engine={"tp": tp}, **{"server.log": "started\n"})
                key = f"{upload.UPLOAD_CLAIMS}/{upload.run_prefix(upload.run_record(other), other, traces.S3Bucket(self.root))}.json"
                if claimed:
                    self.s3.objects[key] = b"{}"
                self.assertRefusal(self.upload_argv(other, *flags), refusal)
                self.assertEqual([call.args[0].name for call in staged.call_args_list], ["run.json"])

    def test_one_staged_copy_and_sha256_recheck(self):
        module, live, peak = importlib.import_module("quettabench.upload"), set(), [0]
        real = module.staged_file

        @contextlib.contextmanager
        def tracked(source, version):
            with real(source, version) as staged:
                live.add(source.name)
                peak[0] = max(peak[0], len(live))
                try:
                    yield staged
                finally:
                    live.discard(source.name)

        run = self.run_dir(**{"a.log": "a\n", "b.log": "b\n"})
        with mock.patch.object(module, "staged_file", side_effect=tracked):
            self.assertSuccess(*self.upload_argv(run, "--dry-run"))
            self.cut_before("/b.log")
            self.assertRefusal(self.upload_argv(run), "cut before")
            self.s3.before_put = lambda key: None
            self.assertSuccess(*self.upload_argv(run, "--resume"))
        self.assertEqual(peak[0], 2)
        # A rewrite that keeps the size and timestamps, as a coarse clock allows, is caught by its sha256.
        late = self.run_dir(name="late", engine={"tp": 2}, **{"a.log": "a\n"})
        self.s3.before_put = lambda key: key.startswith(".qbench-uploads/") and (late / "a.log").write_text("z\n")
        with mock.patch.object(module, "source_version", functools.cache(module.source_version)):
            self.assertRefusal(self.upload_argv(late), "a.log changed during upload")

    def test_upload_and_run_never_interleave(self):
        run = self.run_dir(**{"server.log": "started\n"})
        with contextlib.ExitStack() as running:
            runner.lock_directory(run, running)
            self.assertRefusal(self.upload_argv(run), f"{run}: another qbench run is active here")
        self.assertEqual(self.s3.puts, [])

        def overwrite_meanwhile(key):
            with contextlib.ExitStack() as locks, self.assertRaisesRegex(runner.ConfigError, "active here"):
                runner.reserve_point(run, locks)

        self.s3.before_put = overwrite_meanwhile
        self.assertSuccess(*self.upload_argv(run))

    def test_symlinks_and_late_files_refused(self):
        module, run, outside = importlib.import_module("quettabench.upload"), self.run_dir(), self.tmp / "outside.txt"
        outside.write_text("not this run's\n")
        (self.tmp / "link").symlink_to(run)
        self.assertRefusal(self.upload_argv(self.tmp / "link"), "symlink")
        (run / "server.log").symlink_to(outside)
        self.assertRefusal(self.upload_argv(run), "symlink")
        (run / "server.log").unlink()
        lock = module.lock_directory

        def write_then_lock(directory, locks, **kw):
            (run / "late.log").write_text("written after run.json was read\n")
            return lock(directory, locks, **kw)

        with mock.patch.object(module, "lock_directory", side_effect=write_then_lock):
            self.assertRefusal(self.upload_argv(run), "inventory changed")
        self.assertEqual(self.s3.puts, [])
        self.assertFalse([key for key in self.s3.reads if key.startswith(upload.UPLOAD_CLAIMS)])

    def test_unplaceable_or_secret_run_refused(self):
        self.assertRefusal(self.upload_argv(self.run_dir("NVIDIA A100", name="a100")), "none of the catalog's GPU")
        self.assertRefusal(self.upload_argv(self.run_dir(name="key", **{"server.log": "hf_" + "a" * 34})), "access key")
        self.assertRefusal(
            self.upload_argv(self.run_dir(name="sts", **{"server.log": "ASIA" + "A" * 16})), "access key"
        )
        collected = self.tmp / "collected.json"
        collected.write_text(json.dumps({"env": {"HF_TOKEN": "hf_" + "a" * 34}}))
        trace = self.trace_file("c.jsonl", {"prompt_len": 8})
        self.assertRefusal(self.upload_trace(trace, "--collected", collected), "access key")
        run = self.run_dir()
        (run / "nsys").mkdir()
        self.assertRefusal(self.upload_argv(run), "holds nsys, not files")
        (run / "nsys").rmdir()
        output = self.assertSuccess(*self.upload_argv(run, "--dry-run"))
        self.assertIn(f"would write s3://bucket/runs/h200/{self.name}/run.json", output)
        self.assertEqual(self.s3.puts, [])
        self.assertRefusal(("upload", run, "--root", str(self.tmp)), "writes to a bucket")

    def test_live_trace_cannot_be_sha256sums(self):
        path = self.trace_file("SHA256SUMS", {"prompt_len": 2, "output_len": 1})
        self.assertRefusal(self.upload_trace(path), "reserved for trace checksums")
        self.assertEqual(self.s3.puts, [])
        self.assertSuccess(*self.upload_trace(path, "--status", "retired", "--retired-reason", "archive"))

    def test_one_live_version_per_name(self):
        first = self.trace_file("a.jsonl", {"prompt_len": 8, "output_length": 2})
        self.assertRefusal(self.upload_trace(first, "--retired-reason", "stale"), "a --status retired trace")
        self.assertSuccess(*self.upload_trace(first))
        second = self.trace_file("b.jsonl", {"prompt_len": 9, "output_length": 2})
        self.assertRefusal(self.upload_trace(second), "t already has a live version, a.jsonl")
        self.assertSuccess(*self.upload_trace(second, "--status", "retired", "--retired-reason", "a later collection"))
        sidecar = json.loads(self.s3.objects["traces/.qbench/retired/b.jsonl.json"])
        self.assertEqual((sidecar["status"], sidecar["retired_reason"]), ("retired", "a later collection"))
        self.assertEqual(self.s3.objects["traces/retired/b.jsonl"], second.read_bytes())
        self.assertIn(b"  retired/b.jsonl\n", self.s3.objects["traces/SHA256SUMS"])

    def test_trace_rows_checked_before_write(self):
        turn = {"messages": [{"role": "user", "content": "hi"}], "prompt_tokens": 5, "osl_tokens": 2}
        session, request = (
            {"session_id": "s", "turns": [turn]},
            {"session_id": "t", "prompt_token_ids": [11], "output_length": 2},
        )
        agent = self.trace_file("agent.jsonl", session)
        output = self.assertSuccess(*self.upload_trace(agent, "--dry-run"))
        sidecar = json.loads(output.split("traces/.qbench/agent.jsonl.json: ", 1)[1].splitlines()[0])
        self.assertEqual(
            (sidecar["format"], sidecar["endpoint"], sidecar["prefix_caching_required"]),
            ("trajectory", "/v1/chat/completions", True),
        )
        # The first row names the format; every other line must be JSON its reader takes.
        for rows, refusal in (
            ([{"text": "hi"}], "not a trajectory"),
            ([{"prompt_len": 8, "output_length": 2}, "{cut\n"], "y.jsonl:2 is not JSON"),
            ([session, request], "y.jsonl:2: not an agent session"),
            ([{"prompt_len": 2}, {}], "y.jsonl:2: need prompt_token_ids, prompt_len, or input_length"),
        ):
            with self.subTest(refusal):
                self.assertRefusal(self.upload_trace(self.trace_file("y.jsonl", *rows)), refusal)
        self.assertEqual(self.s3.puts, [])

    def test_copied_run_refused(self):
        self.assertSuccess(*self.upload_argv(self.run_dir(name="copy-one")))
        previous = dict(self.s3.objects)
        self.assertRefusal(self.upload_argv(self.run_dir(name="copy-two")), f"{self.name}/run.json already there")
        self.assertEqual(self.s3.objects, previous)
        self.assertEqual([k for k in previous if k.endswith("/run.json")], [f"runs/h200/{self.name}/run.json"])

    def test_failed_attempts_archived_by_start(self):
        # A launch that failed before its server bound, or an attached server's run, records no GPU.
        attempts = (
            ("f1", "failed", "NVIDIA H200", "2026-11-30T02:29:07.123456+00:00"),
            ("f2", "failed", "NVIDIA H200", "2026-11-30T02:29:07.123457+00:00"),
            ("p1", "partial", "NVIDIA H200", "2026-11-30T01:00:00+00:00"),
            ("f3", "failed", "", "2026-11-30T02:29:07.123456+00:00"),
            ("p2", "partial", "", "2026-11-30T02:29:07.123456+00:00"),
        )
        for name, status, gpu, started in attempts:
            config, provenance = {"run_name": "llama", "workload": {}}, {"started": started, "engine_version": None}
            self.assertSuccess(*self.upload_argv(self.run_dir(gpu, name, status, config=config, provenance=provenance)))
        self.assertSuccess(*self.upload_argv(self.run_dir(name="rerun")))
        first = "llama__20261130T022907.123456Z/run.json"
        archived = {f"archive/failed/h200/{first}", "archive/failed/h200/llama__20261130T022907.123457Z/run.json"}
        archived |= {"archive/partial/h200/llama__20261130T010000.000000Z/run.json"}
        archived |= {f"{upload.NO_GPU}/{first}", f"{upload.PARTIAL_NO_GPU}/{first}", f"runs/h200/{self.name}/run.json"}
        self.assertEqual({k for k in self.s3.objects if k.endswith("/run.json")}, archived)
        # A run that finished needs its GPU folder.
        self.assertRefusal(self.upload_argv(self.run_dir(gpu="", name="ok")), "none of the catalog's GPU")

    def test_live_key_needs_ok_comparable(self):
        for i, status in enumerate((None, "pending", "ok-ish")):
            run = self.run_dir(name=f"unknown{i}", status=status)
            if status is None:
                doc = upload.run_record(run)
                del doc["run_status"]
                (run / "run.json").write_text(json.dumps(doc))
            self.assertRefusal(self.upload_argv(run), "run_status.status")
        probe = self.run_dir(name="probe", config={"mode": {"mode": "probe", "concurrency": 8}})
        self.assertRefusal(self.upload_argv(probe), "a probe run has no upload")
        self.assertFalse(self.s3.puts)
        for i, (workload, summary) in enumerate(
            (
                ({"trace": "t@" + "a" * 64}, {"trace": {"comparable": False, "not_comparable": "retired"}}),
                ({"source": "local.jsonl"}, {}),
                ({"source": "test"}, {}),
                ({"trace": "t"}, {}),
                ({"trace": "t@" + "a" * 64}, {"validity": {"latency_valid": False, "reasons": ["loop lag"]}}),
            )
        ):
            cfg = {"workload": workload, "run_name": f"replay{i}"}
            run = self.run_dir(name=f"archive{i}", config=cfg, provenance={"started": "2026-12-01T04:05:06Z"})
            (run / "run.json").write_text(json.dumps({**upload.run_record(run), "summary": summary}))
            self.assertSuccess(*self.upload_argv(run))
            self.assertIn(f"archive/non-comparable/h200/replay{i}__20261201T040506.000000Z/run.json", self.s3.objects)
        self.assertFalse(any(key.startswith("runs/") for key in self.s3.objects))

    def test_retired_trace_never_live(self):
        for i, (status, summary) in enumerate(
            (("retired", {}), ("retired", {"trace": {"comparable": True}}), ("draft", {}))
        ):
            run = self.run_dir(
                name=f"retired{i}",
                config={"trace": {"status": status}, "run_name": f"point{i}"},
                provenance={"started": "2026-12-01T04:05:06Z"},
            )
            (run / "run.json").write_text(json.dumps({**upload.run_record(run), "summary": summary}))
            self.assertSuccess(*self.upload_argv(run))
        keys = [k for k in self.s3.objects if k.endswith("/run.json")]
        self.assertEqual(len(keys), 3)
        self.assertTrue(all(k.startswith("archive/non-comparable/") for k in keys))
        live = self.run_dir(name="live", config={"trace": {"status": "live"}})
        self.assertSuccess(*self.upload_argv(live))
        self.assertIn(f"runs/h200/{self.name}/run.json", self.s3.objects)
        # A trace the bucket has retired since the run, or never held, counts as the bucket has it now.
        key, started = sidecar_key("w.jsonl"), {"started": "2026-12-01T04:05:06Z"}
        self.s3.objects[key] = json.dumps({**json.loads(self.s3.objects[key]), "status": "retired"}).encode()
        late = self.run_dir(name="late", config={"trace": {"status": "live"}, "run_name": "late"}, provenance=started)
        local = {"workload": {"trace": "local@" + "b" * 64}, "run_name": "local"}
        self.assertSuccess(*self.upload_argv(late, self.run_dir(name="local", config=local, provenance=started)))
        for name in ("late", "local"):
            self.assertIn(f"archive/non-comparable/h200/{name}__20261201T040506.000000Z/run.json", self.s3.objects)

    def test_run_names_tell_settings_apart(self):
        run = self.run_dir()
        defaults = {"mode": {"goodput_sweep": False, "duration_s": 0.0, "return_outputs": "none", "sla_ttft_ms": None}}
        defaults["workload"] = {"num_sessions": None, "use_recorded_waits": False, "prompt_mode": "distinct"}
        # Names as uploads before these settings were named gave them: a variant digest is over non-default settings.
        for variant, name in (
            ({}, self.name),
            ({"workload": {"arrival": "poisson:2"}}, self.name + "__aba4c34af40606b2"),
            # The name duration_s: 3600 had; 3600.0 now takes it.
            ({"mode": {"duration_s": 3600.0}}, self.name + "__a8dbf7c1eb9ab99c"),
            ({"hardware": {"timing_steps": 50}}, self.name),
        ):
            for explicit in ({}, defaults):
                doc = upload.run_record(run)
                for section, fields in (*explicit.items(), *variant.items()):
                    doc["config"].setdefault(section, {}).update(fields)
                self.assertEqual(upload.run_name(doc), name, (variant, explicit))
        names = {self.name}
        for section, key, value in (
            ("engine", "settings", "matched"),
            ("engine", "kv_cache_dtype", "fp8"),
            ("engine", "max_model_len", 65536),
            ("engine", "kv_cache_tokens", 409600),
            ("engine", "max_running", 48),
            ("engine", "prefill_chunk_tokens", 2048),
            ("engine", "prefix_caching", False),
            ("engine", "cudagraph", False),
            ("engine", "graph_max_batch", 32),
            ("engine", "extra", {"vllm": {"speculative-config": {"k": 3}}}),
            ("mode", "load", "open"),
            ("workload", "arrival", "poisson:0.2"),
            ("workload", "arrival", "poisson:2"),
            ("workload", "min_turns", 2),
            ("workload", "max_turns", 10),
            ("workload", "isl_tokens", 256),
            ("workload", "osl_tokens", 128),
            ("workload", "trace", "t@" + "b" * 64),
            ("mode", "goodput_sweep", True),
            ("mode", "duration_s", 3600.0),
            ("workload", "num_sessions", 64),
            ("workload", "use_recorded_waits", True),
            ("mode", "return_outputs", "logits"),
            ("workload", "prompt_mode", "clone"),
            ("mode", "sla_ttft_ms", 500),
            ("mode", "sla_tpot_ms", 50),
            ("engine", "instrumentation", "nsys"),
            ("mode", "temperature", 0.6),
            ("workload", "use_recorded_arrivals", True),
            ("workload", "pacing", "interleaved"),
            ("workload", "tool_wait_ms", 500.0),
            ("workload", "human_wait_ms", 2000.0),
            ("workload", "max_turn_index", 5),
            ("workload", "seed", 7),
            ("workload", "salt", "none"),
            ("engine", "revision", "abc123"),
            ("mode", "ignore_eos", True),
            ("mode", "pin_sampling", True),
            ("hardware", "link_profile", "pcie"),
            ("hardware", "collective", {"NCCL_PROTO": "Simple"}),
        ):
            changed = upload.run_record(run)
            changed["config"].setdefault(section, {})[key] = value
            name = upload.run_name(changed)
            self.assertNotIn(name, names, (section, key, value))
            names.add(name)
        # A grid is named by its grid, not a concurrency; a cut, a step count or a decode position is another grid.
        grid = upload.run_record(run)
        grid["config"]["mode"]["grid"] = "small"
        grids = {upload.run_name(grid)}
        del grid["config"]["mode"]["concurrency"]
        self.assertEqual({upload.run_name(grid)}, grids)
        self.assertTrue(min(grids).endswith("__grid-small"))
        for section, key, value in (
            ("engine", "layers", 1),
            ("hardware", "timing_steps", 50),
            ("mode", "eval_decode_pos", 10),
        ):
            changed = json.loads(json.dumps(grid))
            changed["config"].setdefault(section, {})[key] = value
            grids.add(upload.run_name(changed))
        self.assertEqual(len(grids), 4)

    def test_stock_names_pinned(self):
        def sidecar(root, spec, point):
            return helpers.trace_sidecar(spec.partition("@")[0], b"{}\n")

        names = {}
        sets = ["engine.model=/w", "allow_unverified=true", "engine.kv_bytes_per_token=65536"]
        with mock.patch("shutil.which", return_value=None):
            for path in sorted(Path(__file__).resolve().parents[2].glob("configs/runs/*.yaml")):
                # Its workload.source comes from the command line.
                source = ["workload.source=prompts.jsonl"] if path.stem == "xc-llama-singleturn" else []
                for cfg in loader.load(path, sets + source, env={}, resolve=sidecar):
                    prov = {"engine": cfg.engine.name, "engine_version": "0.34.0"}
                    names[cfg.run_name] = upload.run_name({"config": config_record(cfg), "provenance": prov})
        self.assertEqual(
            names["xc-llama-singleturn"], "llama-3.1-8b-instruct__bf16-tp1-vllm0.34.0__prompts__c8__f56a65b68de5f21d"
        )
        # Every name as 7de9973 gave it.
        digest = hashlib.sha256(json.dumps(names, sort_keys=True).encode()).hexdigest()
        self.assertEqual((len(names), digest), (15, "be09dcfa4ecce21c5accb9329951fe4753dcb393b0e862ab96324636730d3195"))

    def test_run_name_engine_and_dp_layout(self):
        quettaserve = {"bench_bin": "/bin/bench", "quettaserve_config": "/model/config.json", "quettaserve": {}}
        for engine, extra, log, layout in (
            ("sglang", {"sglang": {"dp_size": 1}}, {}, "tp1"),
            ("sglang", {"sglang": {"dp_size": 2}}, {}, "tp1x2"),
            ("sglang", {"sglang": {"dp_size": 2}}, {"data_parallel_size": 4}, "tp1x4"),
            ("quettaserve", quettaserve, {}, "tp1"),
        ):
            with self.subTest(engine=engine, layout=layout):
                observed = {"engine": engine, "engine_version": "0.5.23", "server_observed": {"log": log}}
                spec = {"name": engine, "extra": extra}
                run = self.run_dir(name=f"{engine}-{layout}", engine=spec, provenance=observed)
                self.assertSuccess(*self.upload_argv(run))
                key = f"runs/h200/llama-3.1-8b-instruct__bf16-{layout}-{engine}0.5.23__w-" + "a" * 64 + "__c8/run.json"
                self.assertEqual(self.s3.objects[key], (run / "run.json").read_bytes())

    def test_run_resume_needs_exact_claim(self):
        run, prefix = self.run_dir(**{"server.log": "started\n"}), f"runs/h200/{self.name}"
        self.assertRefusal(self.upload_argv(run, "--resume"), "claim")
        self.cut_before("/run.json")
        self.assertRefusal(self.upload_argv(run), "cut before /run.json")
        self.s3.before_put = lambda key: None
        self.s3.puts.clear()
        self.assertRefusal(self.upload_argv(run), "claim")
        # A file the claim did not list, or a changed run.json, has no claim to resume.
        (run / "new.log").write_text("new")
        self.assertRefusal(self.upload_argv(run, "--resume"), "claim")
        (run / "new.log").unlink()
        record = (run / "run.json").read_bytes()
        (run / "run.json").write_bytes(record + b"\n")
        self.assertRefusal(self.upload_argv(run, "--resume"), "claim")
        (run / "run.json").write_bytes(record)
        # Nor does a resume take over other bytes under the run's key.
        self.s3.objects[f"{prefix}/server.log"] = b"another run\n"
        self.assertRefusal(self.upload_argv(run, "--resume"), "server.log")
        self.s3.objects[f"{prefix}/server.log"] = b"started\n"
        self.s3.objects[f"{prefix}/foreign.log"] = b"foreign"
        self.assertRefusal(self.upload_argv(run, "--resume"), "foreign.log")
        del self.s3.objects[f"{prefix}/foreign.log"]
        self.assertEqual(self.s3.puts, [])
        output = self.assertSuccess(*self.upload_argv(run, "--resume"))
        self.assertIn(f"keep {self.root}/{prefix}/server.log", output)
        self.assertTrue(all(none == "*" for _, _, none in self.s3.puts))
        self.assertEqual(self.s3.objects[f"{prefix}/run.json"], (run / "run.json").read_bytes())
        self.assertRefusal(self.upload_argv(run), "run.json already there")

    def test_changed_run_keeps_its_claim(self):
        run = self.run_dir(**{"requests.jsonl": "first row"})
        prefix = f"runs/h200/{self.name}"
        original = (run / "run.json").read_bytes()

        def rewrite(key):
            if key.startswith(".qbench-uploads/"):
                (run / "requests.jsonl").write_text("other row")
                doc = upload.run_record(run)
                doc["run_status"]["status"] = "failed"
                (run / "run.json").write_text(json.dumps(doc))

        self.s3.before_put = rewrite
        self.assertRefusal(self.upload_argv(run), "changed")
        self.assertNotIn(f"{prefix}/run.json", self.s3.objects)
        (run / "requests.jsonl").write_text("first row")
        (run / "run.json").write_bytes(original)
        self.s3.before_put = lambda key: None
        self.assertSuccess(*self.upload_argv(run, "--resume"))
        manifest = json.loads(self.s3.objects[f".qbench-uploads/{prefix}.json"])
        self.assertEqual(manifest, {f: hashlib.sha256(self.s3.objects[f"{prefix}/{f}"]).hexdigest() for f in manifest})

    def test_put_body_is_the_scanned_bytes(self):
        for kind in ("run", "trace"):
            with self.subTest(kind=kind):
                if kind == "run":
                    run = self.run_dir(**{"server.log": "clean output"})
                    source = run / "server.log"
                    args = self.upload_argv(run)
                    completion = f"runs/h200/{self.name}/run.json"
                    key = f"runs/h200/{self.name}/server.log"
                else:
                    source = self.trace_file("sample.jsonl", {"prompt_len": 8})
                    args = self.upload_trace(source)
                    completion, key = sidecar_key(source.name), f"traces/{source.name}"
                clean = source.read_bytes()
                secret = b"hf_" + b"A" * 34
                transmitted = []
                real_put = self.s3.put_object

                def competing_write(**kwargs):
                    if kwargs["Key"] == key:
                        source.write_bytes(secret)
                        # S3 reads the supplied body only now, after the source changed.
                        transmitted.append(kwargs["Body"].read())
                        kwargs["Body"].seek(0)
                    return real_put(**kwargs)

                with mock.patch.object(self.s3, "put_object", side_effect=competing_write):
                    self.assertRefusal(args, "changed")
                self.assertEqual(transmitted, [clean])
                self.assertNotIn(completion, self.s3.objects)
                self.assertFalse(any(secret in value for value in self.s3.objects.values()))
                source.write_bytes(clean)
                # The final conditional PUT publishes a complete, verified snapshot.
                self.s3.before_put = lambda name: source.write_bytes(secret) if name == completion else None
                self.assertSuccess(*args, "--resume")
                self.assertIn(completion, self.s3.objects)
                self.assertEqual(self.s3.objects[key], clean)

    def test_status_rewrite_before_claim(self):
        run = self.run_dir()
        original = self.s3.get_paginator

        def rewrite(operation):
            doc = upload.run_record(run)
            doc["run_status"] = {"status": "failed"}
            (run / "run.json").write_text(json.dumps(doc))
            return original(operation)

        with mock.patch.object(self.s3, "get_paginator", side_effect=rewrite):
            self.assertRefusal(self.upload_argv(run), "changed")
        self.assertEqual(self.s3.puts, [])

    def test_key_split_across_chunks(self):
        run = self.run_dir()
        (run / "server.log").write_bytes(b" " * ((1 << 20) - 2) + b"hf_" + b"A" * 34)
        self.assertRefusal(self.upload_argv(run), "access key")
        self.assertEqual(self.s3.puts, [])

    def test_new_file_after_manifest(self):
        run = self.run_dir(**{"first.log": "initial"})
        self.s3.before_put = lambda key: (run / "new.log").write_text("added") if key.endswith("/first.log") else None
        self.assertRefusal(self.upload_argv(run), "changed")
        self.assertFalse(any(k.startswith("runs/") and k.endswith("/run.json") for k in self.s3.objects))

    def test_failed_stream_batch_goes_on(self):
        bad = self.run_dir(name="bad", **{"engine.json": "large"})
        good = self.run_dir(name="good", engine={"settings": "matched"}, **{"engine.json": "small"})
        for run in (bad, good):
            self.cut_before("/run.json")
            self.assertRefusal(self.upload_argv(run), "cut before")
        self.s3.before_put = lambda key: None
        original = self.s3.get_object

        def get(**kwargs):
            found = original(**kwargs)
            if kwargs["Key"] == f"runs/h200/{self.name}/engine.json":
                found["Body"].read = mock.Mock(side_effect=ReadTimeoutError(endpoint_url="read interrupted"))
            return found

        with mock.patch.object(self.s3, "get_object", side_effect=get):
            code, out = self.cli(*self.upload_argv(bad, good, "--resume"))
        self.assertEqual(code, 1)
        self.assertIn(f"REFUSED {bad}", out)
        self.assertIn("read interrupted", out)
        self.assertIn("runs/h200/" + upload.run_name(upload.run_record(good)) + "/run.json", self.s3.objects)

    def test_bad_run_json_batch_goes_on(self):
        spoils = [((), []), (("provenance", "gpu"), 7), (("provenance", "engine"), ["vllm"]), (("run_status",), 0)]
        spoils += [(("config", "engine", "extra"), ["bad"]), (("config", "engine", "extra"), {"vllm": "bad"})]
        for i, (path, value) in enumerate(spoils):
            with self.subTest(path=path, value=value):
                self.s3.objects.clear()
                bad, good = self.run_dir(name=f"bad{i}"), self.run_dir(name=f"good{i}")
                doc = node = json.loads((bad / "run.json").read_text())
                for key in path[:-1]:
                    node = node[key]
                if path:
                    node[path[-1]] = value
                (bad / "run.json").write_text(json.dumps(doc if path else value))
                code, output = self.cli(*self.upload_argv(bad, good))
                self.assertEqual(code, 1, output)
                self.assertIn(f"REFUSED {bad}: {bad}:", output)
                self.assertEqual(self.s3.objects[f"runs/h200/{self.name}/run.json"], (good / "run.json").read_bytes())

    def test_claim_loser_writes_nothing(self):
        first = self.run_dir(name="one", **{"first.log": "first"})
        second = self.run_dir(name="two", **{"second.log": "second"})
        rival = self.once_before_put(lambda key: True, *self.upload_argv(second))
        self.assertRefusal(self.upload_argv(first), "claim")
        self.assertEqual(rival[0][0], 0)
        self.assertEqual(self.s3.puts[0], (f".qbench-uploads/runs/h200/{self.name}.json", None, "*"))
        self.assertFalse(any(key.endswith("/first.log") for key, _, _ in self.s3.puts))
        self.assertTrue(any(key.endswith("/second.log") for key in self.s3.objects))

    def test_retired_bytes_keep_live_claim(self):
        old = self.trace_file("old.jsonl", {"prompt_len": 8})
        current = self.trace_file("current.jsonl", {"prompt_len": 8})
        self.assertSuccess(*self.upload_trace(old, "--status", "retired", "--retired-reason", "old"))
        rival = self.trace_file("rival.jsonl", {"prompt_len": 9})
        rival_run = self.once_before_put(lambda key: key.endswith("/current.jsonl"), *self.upload_trace(rival))
        self.assertSuccess(*self.upload_trace(current))
        self.assertEqual(rival_run[0][0], 1)
        self.assertNotIn(b"rival.jsonl", self.s3.objects["traces/SHA256SUMS"])
        self.fetched("t")

    def test_successor_claim_race(self):
        old = self.trace_file("old.jsonl", {"prompt_len": 1})
        ours = self.trace_file("ours.jsonl", {"prompt_len": 2})
        rival = self.trace_file("rival.jsonl", {"prompt_len": 3})
        self.assertSuccess(*self.upload_trace(old))
        old_key = sidecar_key(old.name)
        old_live = self.s3.objects[old_key]
        retired = {**json.loads(old_live), "status": "retired", "retired_reason": "old"}
        self.s3.objects[old_key] = json.dumps(retired).encode()
        claim = "traces/.qbench/claims/t/2"
        rival_run = self.once_before_put(lambda key: key == claim, *self.upload_trace(rival))
        self.assertRefusal(self.upload_trace(ours), "claim")
        self.assertEqual(rival_run[0][0], 0)
        self.assertEqual(self.s3.puts.count((claim, None, "*")), 2)
        self.assertNotIn(b"ours.jsonl", self.s3.objects["traces/SHA256SUMS"])
        self.assertNotIn("traces/ours.jsonl", self.s3.objects)
        self.assertIn(sha256_of(rival), self.fetched("t"))
        # The losing filename remains usable under a different trace name; only its abandoned claim changes.
        self.assertSuccess(*self.upload_argv("--trace", ours, "--name", "replacement"))
        self.assertIn(sha256_of(ours), self.fetched("replacement"))
        self.assertIn(sha256_of(rival), self.fetched("t"))
        # If statuses change independently, the highest still-live generation wins.
        self.s3.objects[old_key] = old_live
        self.assertIn(sha256_of(rival), self.fetched("t"))
        key = sidecar_key(rival.name)
        self.s3.objects[key] = json.dumps({**json.loads(self.s3.objects[key]), "status": "retired"}).encode()
        self.assertIn(sha256_of(old), self.fetched("t"))

    def test_name_index_and_numeric_generations(self):
        old = self.trace_file("old.jsonl", {"prompt_len": 1})
        other = self.trace_file("unrelated.jsonl", {"prompt_len": 2})
        self.assertSuccess(*self.upload_trace(old))
        self.assertSuccess(*self.upload_argv("--trace", other, "--name", "unrelated"))
        key = sidecar_key(other.name)
        self.s3.objects[key] = b"bad"
        # Another name's index entry for t's own file hides nothing from t.
        self.s3.objects[f"{traces.NAME_INDEX}/stale/{old.name}"] = b""
        self.s3.reads.clear()
        self.assertIn(sha256_of(old), self.fetched("t"))
        self.assertNotIn(key, self.s3.reads)
        self.assertRefusal(("fetch", "unrelated", "--root", self.root), "is not JSON")
        self.s3.reads.clear()
        self.assertSuccess(
            *self.upload_argv("--trace", self.trace_file("next.jsonl", {"prompt_len": 3}), "--name", "next")
        )
        self.assertNotIn(key, self.s3.reads)
        # One file/digest was claimed twice. Numerically newest 10 must beat the other file at 9.
        rival = {**json.loads(self.s3.objects[sidecar_key(old.name)]), "file": "rival.jsonl", "sha256": "a" * 64}
        claim = "traces/.qbench/claims/t/"
        self.s3.objects[sidecar_key("rival.jsonl")] = json.dumps(rival).encode()
        self.s3.objects[claim + "9"] = json.dumps(rival).encode()
        self.s3.objects[claim + "2"] = self.s3.objects[claim + "10"] = self.s3.objects[claim + "1"]
        self.assertIn(sha256_of(old), self.fetched("t"))

    def test_legacy_claim_blocks(self):
        old, new = self.trace_file("old.jsonl", {"prompt_len": 1}), self.trace_file("new.jsonl", {"prompt_len": 2})
        legacy = "traces/.qbench-live/t.json"
        self.s3.objects[legacy] = json.dumps({"file": old.name, "sha256": sha256_of(old)}).encode()
        self.assertRefusal(self.upload_trace(new), "legacy")
        self.assertRefusal(self.upload_trace(old, "--resume"), "legacy")
        self.assertEqual(self.s3.puts, [])
        retired = helpers.trace_sidecar("t", old.read_bytes(), "jsonl", file=old.name, status="retired")
        self.s3.objects[sidecar_key(old.name)] = json.dumps(retired).encode()
        self.s3.objects["traces/" + old.name] = old.read_bytes()
        self.assertSuccess(*self.upload_trace(new))
        self.assertIn("traces/.qbench/claims/t/1", self.s3.objects)
        self.assertIn(legacy, self.s3.objects)

    def test_prebind_failure_archived(self):
        out = self.tmp / "attempt"
        with (
            mock.patch.object(runner.launcher, "accelerator", return_value=("NVIDIA H200", 0)),
            mock.patch.object(runner, "serve_one", side_effect=RuntimeError("launch failed before bind")),
            self.assertRaisesRegex(RuntimeError, "before bind"),
        ):
            runner.run_one(helpers.bench_config("early"), out)
        self.assertSuccess(*self.upload_argv(out))
        (key,) = [k for k in self.s3.objects if k.endswith("/run.json")]
        self.assertTrue(key.startswith("archive/failed/h200/early__"))
        saved = json.loads(self.s3.objects[key])
        self.assertEqual((saved["provenance"]["gpu"], saved["run_status"]["status"]), ("NVIDIA H200", "failed"))

    def test_sidecar_not_a_claim_key(self):
        doc = helpers.trace_sidecar("t", b"a", fmt="jsonl", file="claims/t/1")
        with self.assertRaisesRegex(ValueError, "reserved trace claim key"):
            traces.check_sidecar(doc, sidecar_key(doc["file"]))
        doc["file"] = "claims"
        self.assertEqual(traces.check_sidecar(doc, sidecar_key("claims")), doc)
