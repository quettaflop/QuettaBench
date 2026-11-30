"""Shared test plumbing: a fake OpenAI endpoint, stub run dirs for compare and named traces in a local root."""

import contextlib
import hashlib
import http.server
import io
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from quettabench import cli
from quettabench.config.schema import Config, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.engines.drivers import BenchDriver
from quettabench.metrics.results import RunWriter
from quettabench.metrics.step_fit import fit_run
from quettabench.workloads import traces
from tests.golden._harness import grid_argv, run_grid_cli

METRICS = """\
# HELP vllm:gpu_prefix_cache_queries_total GPU prefix cache queries, in terms of number of queried tokens.
# TYPE vllm:gpu_prefix_cache_queries_total counter
vllm:gpu_prefix_cache_queries_total{engine="0",model_name="m"} 1000.0
vllm:gpu_prefix_cache_queries_total{engine="1",model_name="m"} 600.0
vllm:gpu_prefix_cache_queries_created{engine="0",model_name="m"} 1.7e9
# TYPE vllm:gpu_prefix_cache_hits_total counter
vllm:gpu_prefix_cache_hits_total{engine="0",model_name="m"} 800.0
vllm:gpu_prefix_cache_hits_total{engine="1",model_name="m"} 400.0
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
process_open_fds 42.0
odd line without a value
vllm:label_escape{path="a\\"b"} 1.0 1712345678000
"""


def write_safetensors(path, *names, value=1):
    """Write a shard with one byte per tensor and a real safetensors header."""
    header = {"__metadata__": {"format": "pt"}}
    for offset, name in enumerate(names):
        header[name] = {"dtype": "U8", "shape": [1], "data_offsets": [offset, offset + 1]}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes([value]) * len(names))


def stub_handler(version=None, models=None, key=None, metrics=METRICS, posts=None, server_info=None):
    """One OpenAI-shaped stub for every test server: /health, /version, /v1/models, /metrics and SGLang's
    /server_info, each 404 when its answer is None; key guards all but /health as vLLM's --api-key does; with posts
    it records and answers POSTs."""

    class Stub(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if key is not None and self.path != "/health" and self.headers.get("Authorization") != f"Bearer {key}":
                return self._status(401)
            if self.path == "/health":
                return self._reply(b"", "text/plain")
            if self.path == "/version" and version is not None:
                return self._reply(json.dumps({"version": version}).encode(), "application/json")
            if self.path == "/server_info" and server_info is not None:
                return self._reply(json.dumps(server_info).encode(), "application/json")
            if self.path == "/v1/models" and models is not None:
                return self._reply(json.dumps({"data": [{"id": m} for m in models]}).encode(), "application/json")
            if self.path == "/metrics" and metrics is not None:
                return self._reply((metrics() if callable(metrics) else metrics).encode(), "text/plain")
            self._status(404)

        def do_POST(self):
            if posts is None:
                return self._status(404)
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size)) if size else None
            posts.append((self.path, body))
            if self.path == "/reset_prefix_cache":
                return self._reply(b"", "text/plain")
            if body.get("stream"):
                return self._stream(body)
            text = f"#### {len(body['prompt'])}"
            self._reply(json.dumps({"choices": [{"text": text}]}).encode(), "application/json")

        def _stream(self, body):
            n = body["max_tokens"]
            if self.path.endswith("/chat/completions"):
                chunks = [{"choices": [{"delta": {"content": "t"}}]} for _ in range(n)]
                prompt_len = sum(len(m.get("content") or "") for m in body["messages"])
            else:
                chunks = [{"choices": [{"text": "t"}]} for _ in range(n)]
                prompt_len = len(body["prompt"])
            chunks.append({"choices": [], "usage": {"prompt_tokens": prompt_len, "completion_tokens": n}})
            lines = [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
            self._reply("".join(lines).encode(), "text/event-stream")

        def _reply(self, data, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(data)

        def _status(self, code):
            self.send_response(code)
            self.end_headers()

        def log_message(self, *args):
            pass

    return Stub


def _start(port, handler):
    server = http.server.HTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stub_server(case, port=0, **answers):
    """A stub on port for one test, stopped when the test ends; answers go to stub_handler."""
    server = _start(port, stub_handler(**answers))
    case.addCleanup(server.server_close)
    case.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


# A server some other run started: healthy, with a version, and its models are not ours.
FOREIGN = {"version": "0.0-test", "models": ["other"], "metrics": None}


@contextmanager
def serve(metrics=METRICS):
    """A completions stub that records every POST, for the tests that read what was sent."""
    posts: list = []
    server = _start(0, stub_handler(metrics=metrics, posts=posts))
    try:
        yield f"http://127.0.0.1:{server.server_port}", posts
    finally:
        server.shutdown()
        server.server_close()


RECORDED = "2026-09-21T14:13:20+00:00"
FAKE_BENCH_SHA = "0123abc"
RAW_STEP = {
    "ctx": 4096,
    "bs": 64,
    "tp": 1,
    "ms_per_step": 19.874,
    "ms_at_eval": None,
    "eval_pos": 0,
    "r2": 0.9995,
    "prefill_s": 1.1,
    "raw": [2.29, 5.67, 9.05],
}


def _edit_run_json(path, edit):
    run = json.loads(path.read_text())
    edit(run)
    path.write_text(json.dumps(run, indent=2, default=str) + "\n")


def grid_run_dir(out):
    out = Path(out)

    def fake_git(argv, **kw):
        """A clean checkout at FAKE_BENCH_SHA: rev-parse names it, status lists nothing."""
        return types.SimpleNamespace(stdout=FAKE_BENCH_SHA + "\n" if "rev-parse" in argv else "", returncode=0)

    with mock.patch("subprocess.run", side_effect=fake_git):
        run = run_grid_cli(grid_argv("llama", "--set", f"run_name={out.name}", "--results-dir", str(out.parent)), {})
    if run["exit"] is not None:
        raise RuntimeError(f"grid run exited: {run['exit']}")

    def edit(run_json):
        run_json["steps"].append(dict(RAW_STEP))
        run_json["provenance"]["finished"] = RECORDED

    _edit_run_json(out / "run.json", edit)
    return out


def bench_run_dir(out, bench_log):
    out = Path(out)
    out.mkdir(parents=True)
    shutil.copy(bench_log, out / "bench.log")
    rows = list(BenchDriver(out / "bench.log").rows())
    writer = RunWriter(out, bench_config(out.name))
    for r in rows:
        writer.append(r)
    writer.finish(None, steps=fit_run(rows, 0, 1, 1.0))
    return out


def bench_config(run_name):
    return Config(
        engine=EngineCfg(name="quettaserve"),
        workload=WorkloadCfg(),
        mode=ModeCfg(),
        hardware=HardwareCfg(),
        run_name=run_name,
    )


def trace_bytes(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def trace_sidecar(name, data, fmt=traces.TRAJECTORY, file=None, status="live"):
    """The sidecar qbench upload writes for a trace file holding data, the file's bytes."""
    return {
        "name": name,
        "file": file or f"{name}.jsonl",
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "format": fmt,
        "endpoint": traces.FORMATS[fmt],
        "prefix_caching_required": fmt == traces.TRAJECTORY,
        "collected": {"source": "test fixture"},
        "status": status,
        "retired_reason": None if status == "live" else "a later collection replaced it",
    }


def publish_trace(root, name, rows, fmt=traces.TRAJECTORY, file=None, status="live"):
    """Write rows as a trace file under root/traces/ and its sidecar beside it; returns the sidecar."""
    data = trace_bytes(rows)
    sidecar = trace_sidecar(name, data, fmt, file, status)
    written = {sidecar["file"]: data, f".qbench/{sidecar['file']}.json": json.dumps(sidecar).encode()}
    for rel, body in written.items():
        path = Path(root, traces.TRACES, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return sidecar


@contextmanager
def trace_cache():
    """The trace cache in a temp dir for the test's length, so no test fills the user's."""
    with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"XDG_CACHE_HOME": td}):
        yield Path(td)


def agent_sessions(sessions=3, turns=2):
    """Trajectory rows of short agent sessions, each turn with the counts a server reported."""
    turn = {"messages": [{"role": "user", "content": "x"}], "prompt_tokens": 10, "osl_tokens": 4}
    return [{"session_id": f"s{i}", "turns": [turn] * turns} for i in range(sessions)]


# (clock seconds, chunk): the role chunk vLLM opens a chat reply with, then the first output.
CHAT_ROLE_THEN_OUTPUT = [
    (0.03, {"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
    (0.30, {"choices": [{"delta": {"content": "hello"}}]}),
]
# A usage-only completions chunk, then a token that decodes to no text, then text.
COMPLETIONS_USAGE_THEN_TEXT = [
    (0.03, {"choices": [], "usage": {"prompt_tokens": 3}}),
    (0.30, {"choices": [{"text": ""}], "usage": {"prompt_tokens": 3}}),
    (0.49, {"choices": [{"text": "more"}]}),
]


class TimedStream:
    """A streamed reply whose chunks arrive at set times: clock[0] moves to each chunk's time as it is read. It reads
    as an aiohttp response (status, content.iter_any(), async lines) and as a urllib one (lines)."""

    def __init__(self, clock, frames):
        self.clock, self.frames, self.status = clock, frames, 200
        self.content = self

    def __iter__(self):
        for at, chunk in self.frames:
            self.clock[0] = at
            yield b"data: " + json.dumps(chunk).encode() + b"\n"
        yield b"data: [DONE]\n"

    async def __aiter__(self):
        for line in self:
            yield line

    def iter_any(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class Reply:
    """TimedStream with [DONE] only where frames put None, at that frame's time, and each event's blank line."""

    def __init__(self, clock, frames):
        self.clock, self.frames, self.content, self.status = clock, frames, self, 200

    def __iter__(self):
        for at, payload in self.frames:
            self.clock[0] = at
            data = "[DONE]" if payload is None else json.dumps(payload)
            yield f"data: {data}\n\n".encode()

    async def __aiter__(self):
        for line in self:
            yield line

    def iter_any(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class P4Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cache = self.tmp / "cache"
        env = {
            "HOME": str(self.tmp),
            "XDG_CACHE_HOME": str(self.cache),
            "AWS_EC2_METADATA_DISABLED": "true",
            "PATH": os.environ.get("PATH", ""),
        }
        real_popen = subprocess.Popen

        def offline_process(args, *a, **kw):
            if not isinstance(args, (list, tuple)) or Path(args[0]).name != "git":
                raise AssertionError(f"unexpected external process: {args!r}")
            return real_popen(args, *a, **kw)

        patches = (
            mock.patch.object(subprocess, "Popen", side_effect=offline_process),
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(socket.socket, "connect", side_effect=AssertionError("unexpected network")),
            mock.patch.object(socket.socket, "connect_ex", side_effect=AssertionError("unexpected network")),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                code = cli.main([str(arg) for arg in args])
            except SystemExit as exc:
                code = exc.code
            if isinstance(code, str):
                print(code)
                code = 1
        return code or 0, output.getvalue()

    def assertSuccess(self, *args):
        code, output = self.cli(*args)
        self.assertEqual(code, 0, output)
        return output

    def assertRefusal(self, args, text):
        code, output = self.cli(*args)
        self.assertNotEqual(code, 0, output)
        self.assertIn(text.lower(), output.lower(), output)
        self.assertNotIn("invalid choice: 'fetch'", output)
        self.assertNotIn("invalid choice: 'upload'", output)
        return output
