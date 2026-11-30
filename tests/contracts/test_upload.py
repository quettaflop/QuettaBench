"""qbench upload and an s3:// trace root, against a bucket in memory: create-only objects, the SHA256SUMS append."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from quettabench.workloads import traces
from tests.contracts import helpers
from tests.contracts.helpers import P4Case

# qbench upload and s3:// roots are the s3 extra; the rest of the suite runs without it.
pytest.importorskip("boto3")

from botocore.exceptions import NoCredentialsError  # noqa: E402

from tests.contracts.fake_s3 import MemoryS3  # noqa: E402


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
