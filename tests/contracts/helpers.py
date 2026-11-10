"""Shared test plumbing: a fake OpenAI endpoint and stub run dirs for compare."""

import http.server
import json
import shutil
import threading
import types
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from quettabench.config.schema import Config, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.engines.drivers import BenchDriver
from quettabench.metrics.results import RunWriter
from quettabench.metrics.step_fit import fit_run
from tests.golden._harness import grid_argv, run_grid_cli


class Foreign(http.server.BaseHTTPRequestHandler):
    """A server some other run started: healthy, with a version, and its models are not ours."""

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"version": "0.0-test"}' if self.path == "/version" else b'{"data": [{"id": "other"}]}')

    def log_message(self, *args):
        pass


class Keyed(Foreign):
    """A server started with --api-key: /health is public, /v1/models and /version want the bearer key."""

    def do_GET(self):
        if self.path != "/health" and self.headers.get("Authorization") != "Bearer k":
            self.send_response(401)
            self.end_headers()
            return
        super().do_GET()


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


@contextmanager
def serve(metrics=METRICS):
    posts = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/metrics":
                self.send_response(404)
                self.end_headers()
                return
            self._reply((metrics() if callable(metrics) else metrics).encode(), "text/plain")

        def do_POST(self):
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

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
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
    fake_git = types.SimpleNamespace(stdout=FAKE_BENCH_SHA + "\n")
    with mock.patch("subprocess.run", return_value=fake_git):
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


# The recorded Kimi swarm client (QuettaServe helper/kimi_replay_swarm.py) as swarm_ab.sh runs it.
SWARM_MODEL = "deepseek-v4.1-flash"
SWARM_KWARGS = '{"thinking": false}'


def kimi_swarm_fixture():
    """A recorded swarm in kimi_trace.py's shape: the main agent (never replayed), agents with and without a system
    prompt, tools named by hash (one an empty list), multipart user and tool content, reasoning_content, tool calls,
    an errored request and one with no output."""
    shell = {"type": "function", "function": {"name": "Shell", "description": "run", "parameters": {"type": "object"}}}
    tools = {"h1": [shell], "h2": []}
    call = {"id": "c1", "type": "function", "function": {"name": "Shell", "arguments": '{"cmd": "cat a.py"}'}}
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "fix the bug"}, {"type": "text", "text": "in a.py"}]},
        {"role": "assistant", "content": "", "reasoning_content": "look first", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "print(1)"}]},
        {"role": "assistant", "content": "done", "reasoning_content": "it prints"},
        {"role": "user", "content": "thanks"},
    ]

    def req(n, out, tools="h1", finish="tool_use"):
        return {"n": n, "t": 0, "tools": tools, "effort": "high", "in": 100 * n, "out": out, "finish": finish}

    def agent(name, system, requests, messages=msgs):
        return {"agent": name, "t0": 0, "system": system, "tools": tools, "messages": messages, "requests": requests}

    return {
        "session": "fixture",
        "agents": [
            agent(
                "agent-0", "you are kimi", [req(1, 7), req(3, 5), req(3, 4, finish="error"), req(5, 0), req(5, 9, "h2")]
            ),
            agent("main", "orchestrator", [req(1, 2)]),
            agent("agent-1", "", [req(1, 3, tools=""), req(3, 6)], msgs[:3]),
            agent("agent-2", "you are kimi", [req(1, 2), req(2, 3), req(4, 4)]),
        ],
    }


def kimi_body(a, r, model, tag, template_kwargs):
    """The body QuettaServe helper/kimi_replay_swarm.py send() posts, as swarm_ab.sh runs it (--template-kwargs,
    --tag, no --omit-tools); copied line for line."""
    system = f"[{tag}] {a['system']}" if tag and a.get("system") else a.get("system")
    msgs = ([{"role": "system", "content": system}] if system else []) + a["messages"][: r["n"]]
    body = {
        "model": model,
        "messages": msgs,
        "max_tokens": r["out"],
        "min_tokens": r["out"],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body["chat_template_kwargs"] = json.loads(template_kwargs)
    tools = a["tools"].get(r.get("tools") or "", None)
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "none"
    return body


def kimi_jobs(swarm, per_agent):
    """The client's jobs: every agent but main, its first per_agent requests that did not error and had output."""
    return [
        (a, [r for r in a["requests"][:per_agent] if r.get("finish") != "error" and r["out"] > 0])
        for a in swarm["agents"]
        if a["agent"] != "main"
    ]
