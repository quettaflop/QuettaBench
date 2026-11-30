"""HttpDriver, BenchDriver, InProcessDriver, reference scorer and driver choice."""

import asyncio
import contextlib
import dataclasses
import gc
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import aiohttp
import numpy as np

from quettabench import cli, compare
from quettabench.config import loader
from quettabench.config.schema import ModeCfg
from quettabench.engines import checkpoint, drivers, launcher, quettaserve, vllm as vllm_adapter
from quettabench.engines.base import LaunchSpec
from quettabench.engines.drivers import (
    BenchDriver,
    BenchFailed,
    GridBatchFailed,
    HttpDriver,
    InProcessDriver,
    PrefixCacheResetError,
    ReferenceDriver,
)
from quettabench.metrics.results import RunWriter, jsonl_row
from quettabench.metrics.step_fit import fit_run
from quettabench.metrics.summary import RequestResult, aggregate, annotate_request_observability
from quettabench.modes import serve
from quettabench.workloads.base import Request
from quettabench.workloads.live import RealTrace
from tests.contracts import helpers
from tests.golden._harness import DENSE_CONFIG, FIXTURES, REPO, compare_path, fresh_import, grid_argv, run_grid_cli


class _Resp:
    def __init__(self, lines, status=200):
        self.status = status
        self.content = _ChatResp._Lines(lines)

    async def text(self, errors="strict"):
        return "stub"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session:
    def __init__(self, chunks, status=200, error=None):
        self.lines = [b"data: " + json.dumps(c).encode() + b"\n" for c in chunks]
        self.lines.append(b"data: [DONE]\n")
        self.status, self.posts, self.error = status, [], error

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append((url, json))
        if self.error:
            raise self.error
        return _Resp(self.lines, self.status)


def send(endpoint, chunks, **kw):
    session = _Session(chunks)
    result = asyncio.run(
        HttpDriver(endpoint).send_request(
            session=session,
            url="http://stub/v1/x",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=4,
            **kw,
        )
    )
    return result, session.posts[0][1]


class PinnedSampling(unittest.TestCase):
    def test_pinned_bodies_carry_neutral_sampling_on_both_endpoints_and_plain_ones_none(self):
        for endpoint in ("chat", "completions"):
            with self.subTest(endpoint):
                _, pinned = send(endpoint, [], pin_sampling=True)
                self.assertEqual({k: pinned[k] for k in drivers.PINNED_SAMPLING}, drivers.PINNED_SAMPLING)
                self.assertEqual(pinned["temperature"], 0.0)
                _, plain = send(endpoint, [])
                self.assertFalse(set(drivers.PINNED_SAMPLING) & set(plain))

    def test_serve_asks_for_it_only_when_the_mode_pins_sampling(self):
        request = SimpleNamespace(max_tokens=5)
        self.assertNotIn("pin_sampling", serve.sampling(ModeCfg(), request))
        self.assertTrue(serve.sampling(ModeCfg(pin_sampling=True), request)["pin_sampling"])


class TtftRules(unittest.TestCase):
    def test_chat_fires_on_a_reasoning_chunk(self):
        r, payload = send(
            "chat", [{"choices": [{"delta": {"reasoning": "r"}}]}, {"choices": [{"delta": {"content": "a"}}]}]
        )
        self.assertEqual((r.ttft_rule, len(r.itl)), ("first_output_chunk", 1))
        self.assertEqual(payload["messages"][0]["content"], "hi")

    def test_a_chat_delta_is_output_exactly_as_vllm_0_34_reads_it(self):
        # vLLM v0.34.0 benchmarks/lib/endpoint_request_func.py:398-413, case by case.
        cases = [
            ({"content": "a"}, True),
            ({"content": ""}, True),  # a token that decodes to no text
            ({"role": "assistant", "content": ""}, False),  # the opening role chunk
            ({"role": "assistant", "content": "a"}, True),
            ({}, False),  # an empty finish delta
            ({"content": None}, False),
            ({"reasoning": "r"}, True),
            ({"reasoning_content": "r"}, True),
            ({"tool_calls": [{"index": 0}]}, True),
            ({"tool_calls": []}, False),
            ({"function_call": {"name": "f"}}, True),
        ]
        for delta, output in cases:
            with self.subTest(delta=delta):
                self.assertIs(drivers.has_streamed_output({"delta": delta}), output)
        self.assertFalse(drivers.has_streamed_output({"text": "a"}))
        self.assertFalse(drivers.has_streamed_output({"delta": "a"}))

    def test_a_chat_reply_of_a_role_chunk_and_an_empty_finish_has_no_first_token(self):
        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        finish = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 0}}
        r = _run(_ChatSession(_chat_sse([role, finish, usage])))
        # serve fails it as an empty reply, as vllm bench serve does ("Never received a valid chunk").
        self.assertEqual((r.ttft, list(r.itl), list(r.chunk_chars)), (None, [], []))

    def test_the_chat_role_chunk_is_neither_the_first_token_nor_a_gap(self):
        # The role chunk leaves 60 ms before the first token, as it does when a parser holds the first output.
        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
        lines = _chat_sse([role, _delta("a"), _delta("b"), usage])
        r = _run(_ChatSession(lines, pause_before=b'data: {"choices": [{"delta": {"content": "a"', pause_s=0.06))
        self.assertTrue(r.success, r.error)
        self.assertGreaterEqual(r.ttft, 0.055)
        self.assertEqual(len(r.itl), 1)
        self.assertLess(r.itl[0], 0.03)
        self.assertEqual(list(r.chunk_chars), [1, 1])

    def test_completions_counts_a_chunk_whose_token_has_no_text(self):
        r, payload = send(
            "completions",
            [{"choices": [{"text": ""}]}, {"choices": [{"text": "a"}]}, {"choices": [{"text": "b"}]}],
            prompt_token_ids=[1, 2],
        )
        self.assertEqual((r.ttft_rule, len(r.itl)), ("first_choices_chunk", 2))
        self.assertEqual(payload["prompt"], [1, 2])

    def test_a_reply_of_textless_tokens_is_a_success(self):
        r, _ = send("completions", [{"choices": [{"text": ""}]}, {"choices": [{"text": ""}]}], prompt_token_ids=[1])
        self.assertTrue(r.success, r.error)
        self.assertIsNotNone(r.ttft)

    def test_completions_rejects_capture_text_as_before(self):
        with self.assertRaises(TypeError):
            send("completions", [], capture_text=True)

    def test_completions_without_a_prompt_is_a_client_error(self):
        r = asyncio.run(
            HttpDriver("completions").send_request(session=None, url="u", model="m", messages=[], max_tokens=1)
        )
        self.assertEqual((r.success, r.error_kind, r.ttft_rule), (False, "client_error", "first_choices_chunk"))


class Reset(unittest.TestCase):
    def test_reset_posts_to_the_dev_mode_endpoint(self):
        session = _Session([])
        status = asyncio.run(HttpDriver("chat", "vllm").reset(session, "http://h:8000/v1/completions"))
        self.assertEqual(status, "prefix cache reset via http://h:8000/reset_prefix_cache")

    def test_sglang_resets_through_its_flush_cache(self):
        session = _Session([])
        status = asyncio.run(HttpDriver("chat", "sglang").reset(session, "http://h:30000/v1/completions"))
        self.assertEqual(status, "prefix cache reset via http://h:30000/flush_cache")
        self.assertEqual(session.posts[0][0], "http://h:30000/flush_cache")

    def test_an_engine_without_a_reset_endpoint_is_refused(self):
        with self.assertRaises(PrefixCacheResetError) as refused:
            asyncio.run(HttpDriver("chat", "trtllm").reset(_Session([]), "http://h:1/v1/x"))
        message = str(refused.exception)
        self.assertTrue(message.startswith("mode.reset_prefix_cache=true is not supported for backend 'trtllm'"))
        self.assertIn("re-run with --set mode.reset_prefix_cache=false", message)

    def test_reset_404_names_dev_mode_on_vllm_only(self):
        with self.assertRaisesRegex(PrefixCacheResetError, "VLLM_SERVER_DEV_MODE=1"):
            asyncio.run(HttpDriver("chat", "vllm").reset(_Session([], status=404), "http://h:1/v1/x"))
        with self.assertRaises(PrefixCacheResetError) as refused:
            asyncio.run(HttpDriver("chat", "sglang").reset(_Session([], status=404), "http://h:1/v1/x"))
        self.assertNotIn("DEV_MODE", str(refused.exception))

    def test_a_bad_url_is_not_a_reset_error(self):
        with self.assertRaisesRegex(ValueError, "'nowhere'"):
            asyncio.run(HttpDriver("chat", "vllm").reset(_Session([]), "nowhere"))

    def test_a_refused_connection_raises_with_the_url(self):
        with self.assertRaisesRegex(ConnectionError, "POST http://127.0.0.1:9/reset_prefix_cache"):
            asyncio.run(
                HttpDriver("chat", "vllm", url="http://127.0.0.1:9/v1/x").reset(
                    _Session([], error=aiohttp.ClientConnectionError("refused"))
                )
            )


class BoundDriver(unittest.TestCase):
    def driver(self, endpoint="completions", chunks=({"choices": [{"text": "a"}]},)):
        drv = HttpDriver(
            endpoint, "vllm-completions", url="http://h:8000/v1/completions", model="m", api_key="k", timeout=9
        )
        self.stub = _Session(list(chunks))

        @asynccontextmanager
        async def session(concurrency, open_loop=False):
            drv._http = self.stub
            yield self.stub

        return drv, session

    def test_version_asks_the_server_once(self):
        drv, _ = self.driver()
        reply = mock.MagicMock()
        reply.__enter__.return_value = io.BytesIO(b'{"version": "0.30.1"}')
        with mock.patch.object(drivers.launcher, "urlopen", return_value=reply) as urlopen:
            self.assertEqual((drv.version, drv.version), ("0.30.1", "0.30.1"))
        urlopen.assert_called_once_with("http://h:8000/version", timeout=10)

    def test_sglang_reports_its_version_on_server_info(self):
        drv = HttpDriver("completions", "sglang", url="http://h:30000/v1/completions", model="m")
        reply = mock.MagicMock()
        reply.__enter__.return_value = io.BytesIO(b'{"version": "0.5.22", "tp_size": 1}')
        with mock.patch.object(drivers.launcher, "urlopen", return_value=reply) as urlopen:
            self.assertEqual(drv.version, "0.5.22")
        urlopen.assert_called_once_with("http://h:30000/server_info", timeout=10)

    def test_send_routes_token_ids_and_sampling(self):
        drv, session = self.driver()

        async def go():
            async with session(1):
                return await drv.send(
                    Request([5, 6], 2, output_length=3), ignore_eos=True, seed=7, min_tokens=3, request_id="r1"
                )

        result = asyncio.run(go())
        url, body = self.stub.posts[0]
        self.assertEqual(url, "http://h:8000/v1/completions")
        self.assertEqual(
            (
                body["prompt"],
                body["max_tokens"],
                body["seed"],
                body["min_tokens"],
                body["ignore_eos"],
                body["request_id"],
            ),
            ([5, 6], 3, 7, 3, True, "r1"),
        )
        self.assertEqual(result.ttft_rule, "first_choices_chunk")

    def test_chat_send_uses_messages_and_captures_text_when_asked(self):
        drv, session = self.driver("chat", [{"choices": [{"delta": {"content": "hey"}}]}])
        msgs = [{"role": "user", "content": "hi"}]

        async def go():
            async with session(1):
                return await drv.send(Request([], 0, output_length=2, messages=msgs), capture_text=True)

        result = asyncio.run(go())
        self.assertEqual(self.stub.posts[0][1]["messages"], msgs)
        self.assertEqual(result.generated_text, "hey")

    def test_a_request_with_a_tool_schema_sends_it_and_one_without_sends_none(self):
        drv, session = self.driver("chat", [{"choices": [{"delta": {"content": "x"}}]}])
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        msgs = [{"role": "user", "content": "hi"}]

        async def go():
            async with session(1):
                await drv.send(Request([], 0, output_length=2, messages=msgs, tools=tools))
                await drv.send(Request([], 0, output_length=2, messages=msgs))

        asyncio.run(go())
        self.assertEqual(self.stub.posts[0][1]["tools"], tools)
        self.assertNotIn("tools", self.stub.posts[1][1])

    def test_a_request_with_a_cache_salt_sends_it_and_one_without_sends_none(self):
        drv, session = self.driver("chat", [{"choices": [{"delta": {"content": "x"}}]}])
        msgs = [{"role": "user", "content": "hi"}]

        async def go():
            async with session(1):
                await drv.send(Request([], 0, output_length=2, messages=msgs, cache_salt="0123abcd4567"))
                await drv.send(Request([], 0, output_length=2, messages=msgs))

        asyncio.run(go())
        self.assertEqual(self.stub.posts[0][1]["cache_salt"], "0123abcd4567")
        self.assertEqual(self.stub.posts[0][1]["messages"], msgs)
        self.assertNotIn("cache_salt", self.stub.posts[1][1])

    def test_completions_refuses_a_tool_schema(self):
        drv, session = self.driver("completions", [{"choices": [{"text": "x"}]}])
        request = Request([], 0, output_length=2, messages=[{"role": "user", "content": "hi"}], tools=[{}])

        async def go():
            async with session(1):
                return await drv.send(request)

        result = asyncio.run(go())
        self.assertEqual((result.success, result.error_kind), (False, "client_error"))
        self.assertIn("cannot send a tool schema", result.error)

    def test_run_yields_in_request_order(self):
        drv, session = self.driver()
        with mock.patch.object(drv, "session", session):
            out = list(drv.run([Request([i], 1, output_length=1) for i in range(5)], concurrency=2))
        self.assertEqual(len(out), 5)
        self.assertEqual(sorted(b["prompt"] for _, b in self.stub.posts), [[i] for i in range(5)])
        self.assertTrue(all(r.success for r in out))

    def test_reset_defaults_to_the_bound_server(self):
        drv, session = self.driver()

        async def go():
            async with session(1):
                return await drv.reset()

        self.assertEqual(asyncio.run(go()), "prefix cache reset via http://h:8000/reset_prefix_cache")


class GridOverHttp(unittest.TestCase):
    def driver(self, endpoint):
        return HttpDriver("completions", url=endpoint + "/v1/completions", model="m", timeout=9)

    def cell(self, ctx, bs, step, attempt=0):
        return {"ctx": ctx, "bs": bs, "tp": 1, "step_point": step, "phase": "fit", "attempt": attempt}

    def batch(self, drv, ctx, bs, step):
        requests = [Request([i] * ctx, ctx, output_length=step) for i in range(bs)]
        return list(drv.run(requests, cell=self.cell(ctx, bs, step)))

    def test_rows_have_the_in_process_shape(self):
        with helpers.serve() as (endpoint, posts):
            rows = self.batch(self.driver(endpoint), 4, 3, 5)
        sent = [b for path, b in posts if path == "/v1/completions"]
        self.assertEqual(len(sent), 3)
        for body in sent:
            self.assertEqual(
                (body["max_tokens"], body["ignore_eos"], body["temperature"], len(body["prompt"])), (5, True, 0.0, 4)
            )
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertEqual(
                (r.success, r.e2el, r.ttft, r.output_tokens, r.input_tokens, r.ttft_basis),
                (True, r.batch_wall_s, None, 5, 4, "batch"),
            )
            self.assertEqual(r.cell, self.cell(4, 3, 5))
        self.assertEqual(len({r.batch_wall_s for r in rows}), 1)

    def test_cache_resets_once_per_cell(self):
        with helpers.serve() as (endpoint, posts):
            drv = self.driver(endpoint)
            drv.warmup()
            for ctx, bs, step in ((4, 2, 3), (4, 2, 6), (8, 1, 3)):
                self.batch(drv, ctx, bs, step)
        paths = [path for path, _ in posts]
        self.assertEqual(
            paths,
            [
                "/v1/completions",
                "/reset_prefix_cache",
                *["/v1/completions"] * 4,
                "/reset_prefix_cache",
                "/v1/completions",
            ],
        )

    def test_step_fit_reads_the_rows_unchanged(self):
        with helpers.serve() as (endpoint, _):
            drv = self.driver(endpoint)
            rows = [r for step in (3, 6, 9) for r in self.batch(drv, 4, 2, step)]
        (step,) = fit_run(rows, 4, 131072, 15.0)
        self.assertEqual((step["ctx"], step["bs"], step["step_points"]), (4, 2, [3, 6, 9]))
        self.assertEqual(step["raw"], [rows[0].batch_wall_s, rows[2].batch_wall_s, rows[4].batch_wall_s])

    def test_a_short_decode_fails_the_batch(self):
        with helpers.serve() as (endpoint, _):
            drv = self.driver(endpoint)
            ok = drv._stream

            async def short(*args, **kw):
                result = await ok(*args, **kw)
                result.output_tokens -= 1
                return result

            drv._stream = short
            with self.assertRaisesRegex(GridBatchFailed, "ctx=4 bs=2 step=5: 4 tokens decoded"):
                self.batch(drv, 4, 2, 5)

    def test_a_batch_without_usage_fails(self):
        with helpers.serve() as (endpoint, _):
            drv = self.driver(endpoint)
            ok = drv._stream

            async def no_usage(*args, **kw):
                result = await ok(*args, **kw)
                result.usage_reported = False
                return result

            drv._stream = no_usage
            with self.assertRaisesRegex(GridBatchFailed, "step=5: no usage reported"):
                self.batch(drv, 4, 2, 5)


send_request = HttpDriver("chat", "openai").send_request


def _chat_sse(chunks: list[dict]) -> list[bytes]:
    lines = [b"data: " + json.dumps(c).encode() + b"\n" for c in chunks]
    return lines + [b"data: [DONE]\n"]


def _delta(content=None, **extra) -> dict:
    d = dict(extra)
    d["content"] = content
    return {"choices": [{"delta": d}]}


class _ChatResp:
    def __init__(self, lines, status=200, pause_before=None, pause_s=0.0):
        self.status = status
        self.content = self._Lines(lines, pause_before, pause_s)

    class _Lines:
        """A stream that stalls before a given line, like a slow tail."""

        def __init__(self, lines, pause_before=None, pause_s=0.0):
            self._lines, self._pause_before, self._pause_s = iter(lines), pause_before, pause_s

        async def iter_any(self):
            for line in self._lines:
                if self._pause_before and line.startswith(self._pause_before):
                    await asyncio.sleep(self._pause_s)
                yield line

    async def text(self, errors="strict"):
        return "stub"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _ChatSession:
    def __init__(self, lines, status=200, pause_before=None, pause_s=0.0):
        self._lines, self._status = lines, status
        self._pause = (pause_before, pause_s)
        self.payload = None

    def post(self, url, headers=None, json=None):
        self.payload = json
        return _ChatResp(self._lines, self._status, *self._pause)


def _run(session):
    return asyncio.run(
        send_request(
            session=session,
            url="http://stub/v1/chat/completions",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=8,
            capture_text=True,
        )
    )


@contextlib.contextmanager
def _client_read_done():
    """Let the server send HTTP EOF only after the real client has read the SSE marker."""
    seen = asyncio.Event()
    lines = drivers.sse_lines

    async def observe(content):
        async for line in lines(content):
            if line.strip() == b"data: [DONE]":
                seen.set()
            yield line

    with mock.patch.object(drivers, "sse_lines", observe):
        yield seen


class IdleConnectionTests(unittest.TestCase):
    def test_serve_counts_an_unfinished_body_without_aborting_the_other_requests(self):
        async def run(endpoint, stall):
            # One quick EOF, one between the two drain budgets, and one missing EOF.
            tails = iter((0.03, 0.24, None))
            release = asyncio.Event()
            token = _sse(_chunk({"content": "x"}) if endpoint == "chat" else {"choices": [{"text": "x"}]})

            async def stream(request):
                tail = next(tails)
                reply = web.StreamResponse()
                await reply.prepare(request)
                await reply.write(token)
                if tail is None:
                    # Leave little time on the generation watchdog when [DONE] itself arrives.
                    await asyncio.sleep(0.8 * stall)
                await reply.write(
                    _sse({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}) + b"data: [DONE]\n\n"
                )
                if tail is None:
                    await release.wait()
                else:
                    await asyncio.sleep(tail)
                with contextlib.suppress(ConnectionResetError):
                    await reply.write_eof()
                return reply

            path = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
            prompt = [{"role": "user", "content": "x"}]
            trace = RealTrace(
                [Request([], 0, order=i, output_length=1, messages=prompt) for i in range(3)], "t", "jsonl"
            )
            emitted = []
            mode = ModeCfg(concurrency=1, warmup=0, stall_abort_s=stall)
            async with _web_server(stream, path) as base:
                driver = HttpDriver(endpoint, url=base + path, model="m")
                outstanding = []
                drain_body = drivers.drain_response

                async def observe_drain(response, timeout_s):
                    outstanding.append((driver.in_flight, driver.quiet_s(), timeout_s))
                    await drain_body(response, timeout_s)

                try:
                    with (
                        mock.patch.object(driver, "spec_decode_counters", return_value=None),
                        mock.patch.object(drivers, "drain_response", side_effect=observe_drain),
                    ):
                        measured = await serve.measure(
                            trace, driver, mode, lambda _, r: emitted.append(r), serve.DEFAULT_WORKLOAD, lambda *_: None
                        )
                finally:
                    release.set()
            self.assertEqual(outstanding, [(0, 0.0, stall / 2)] * 3)
            self.assertEqual(measured.results, emitted)
            self.assertEqual([r.success for r in emitted], [True, stall > 0.48, False])
            for row in emitted:
                self.assertIsNotNone(row.ttft)
                self.assertEqual(row.e2el, row.ttft)
                self.assertEqual(list(row.itl), [])
                if not row.success:
                    self.assertEqual(row.error_kind, "timeout")
                    self.assertIn("HTTP EOF", row.error)

        for endpoint in ("chat", "completions"):
            for stall in (0.32, 0.8):
                with self.subTest(endpoint=endpoint, stall=stall):
                    asyncio.run(asyncio.wait_for(run(endpoint, stall), timeout=7))

    def test_reset_drains_its_success_body_before_the_next_reset(self):
        async def run():
            peers = []
            release = asyncio.Event()
            headers_sent = asyncio.Event()

            async def reset(req):
                peers.append(req.transport)
                reply = web.StreamResponse()
                await reply.prepare(req)
                if len(peers) == 1:
                    headers_sent.set()
                    await release.wait()
                with contextlib.suppress(ConnectionResetError):
                    await reply.write_eof(b"cache flushed")
                return reply

            async with _web_server(reset, "/flush_cache") as base:
                driver = HttpDriver("completions", "sglang", url=base + "/v1/completions", model="m")
                async with driver.session(1):
                    first = asyncio.create_task(driver.reset())
                    try:
                        await headers_sent.wait()
                        done, _ = await asyncio.wait({first}, timeout=0.05)
                        self.assertFalse(done)
                    finally:
                        release.set()
                        await first
                    await driver.reset()
            self.assertIs(peers[0], peers[1])

        asyncio.run(asyncio.wait_for(run(), timeout=4))

    def test_a_split_http_end_reuses_one_connection_without_counting_data_after_done(self):
        async def run(endpoint):
            connections = []
            finish_http = asyncio.Event()
            token = _sse(_chunk({"content": "x"}) if endpoint == "chat" else {"choices": [{"text": "x"}]})

            async def stream(request):
                connections.append(request.transport)
                reply = web.StreamResponse()
                await reply.prepare(request)
                await reply.write(token + b"data: [DONE]\n\n")
                await finish_http.wait()
                with contextlib.suppress(ConnectionResetError):
                    await reply.write_eof(token + b"data: {invalid}\n\n")
                return reply

            path = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
            async with _web_server(stream, path) as base:
                driver = HttpDriver(endpoint, url=base + path, model="m")
                prompt = Request([], 0, output_length=1, messages=[{"role": "user", "content": "x"}])
                async with driver.session(1):
                    with _client_read_done() as done_read:
                        first = asyncio.create_task(driver.send(prompt))
                        try:
                            await done_read.wait()
                        finally:
                            finish_http.set()
                        rows = [await first, await driver.send(prompt)]
            for row in rows:
                self.assertTrue(row.success, row.error)
                self.assertIsNotNone(row.ttft)
                self.assertEqual(row.e2el, row.ttft)
                self.assertEqual(len(row.itl), 0)
            self.assertEqual(len(connections), 2)
            self.assertIs(connections[0], connections[1], "split HTTP terminator forced a new TCP connection")

        for endpoint in ("chat", "completions"):
            with self.subTest(endpoint=endpoint):
                asyncio.run(asyncio.wait_for(run(endpoint), timeout=5))

    def test_an_unfinished_http_body_after_done_fails_with_its_token_timings(self):
        async def run(endpoint, tail):
            release = asyncio.Event()
            token = _sse(_chunk({"content": "x"}) if endpoint == "chat" else {"choices": [{"text": "x"}]})
            usage = _sse({"choices": [], "usage": {"completion_tokens": 2, "prompt_tokens": 1}})

            async def stream(request):
                reply = web.StreamResponse()
                await reply.prepare(request)
                await reply.write(token * 2 + usage + b"data: [DONE]\n\n")
                if tail == "disconnect":
                    await done_read.wait()
                    request.transport.abort()
                elif tail == "comments":
                    with contextlib.suppress(ConnectionResetError):
                        while not release.is_set():
                            await reply.write(b": ping\n\n")
                            await asyncio.sleep(0.01)
                else:
                    await release.wait()
                return reply

            path = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
            async with _web_server(stream, path) as base:
                driver = HttpDriver(endpoint, url=base + path, model="m", timeout=30)
                prompt = Request([], 0, output_length=2, messages=[{"role": "user", "content": "x"}])
                try:
                    async with driver.session(1, read_timeout_s=0.1):
                        with _client_read_done() as done_read:
                            started = asyncio.get_running_loop().time()
                            row = await asyncio.wait_for(driver.send(prompt), timeout=2)
                            wall_s = asyncio.get_running_loop().time() - started
                finally:
                    release.set()
            if tail == "comments":
                # The configured 100 ms total drain budget also bounds a peer that keeps its socket active.
                self.assertLess(wall_s, 0.5)
            expected = "connection_error" if tail == "disconnect" else "timeout"
            self.assertEqual((row.success, row.error_kind), (False, expected))
            self.assertIn("after SSE [DONE]", row.error)
            self.assertEqual((row.output_tokens, len(row.itl)), (2, 1))
            self.assertEqual(row.tpot, row.itl[0])
            self.assertGreaterEqual(row.stream_closed_s, row.e2el)
            summary = aggregate([row], 1.0)
            self.assertEqual((summary.successful_requests, summary.failed_requests), (0, 1))

        for endpoint in ("chat", "completions"):
            for tail in ("silent", "comments", "disconnect"):
                with self.subTest(endpoint=endpoint, tail=tail):
                    asyncio.run(run(endpoint, tail))

    def test_idle_connections_close_before_the_server_closes_them(self):
        # vLLM's keep-alive is 5 s; a client keeping connections longer reuses ones the server already closed.
        drv = HttpDriver("chat", url="http://h:8000/v1/chat/completions", model="m", timeout=9)

        async def go():
            async with drv.session(8) as http:
                return http.connector._keepalive_timeout

        self.assertEqual(asyncio.run(go()), drivers.IDLE_CONNECTION_S)
        self.assertLess(drivers.IDLE_CONNECTION_S, 5.0)

    def test_connection_lost_after_done_fails_even_if_the_body_reader_does_not_wake(self):
        async def run(endpoint, notified):
            reading_tail = asyncio.Event()
            closed = asyncio.get_running_loop().create_future()
            connection = mock.Mock(closed=False)
            if notified:
                connection.protocol.closed = closed
            else:
                connection.protocol = object()  # Older aiohttp has no protocol.closed future.

            class Body:
                first = True

                def is_eof(self):
                    return False

                def exception(self):
                    return None

                async def iter_any(self):
                    if self.first:
                        self.first = False
                        yield b'data: {"choices":[{"text":"x","delta":{"content":"x"}}]}\n\n'
                        yield b"data: [DONE]\n\n"
                    else:
                        reading_tail.set()
                        await asyncio.Event().wait()

            response = _ChatResp([])
            response.connection, response.content = connection, Body()
            session = mock.Mock()
            session.post.return_value = response
            driver = drivers._stream_chat if endpoint == "chat" else drivers._stream_completions
            request = asyncio.create_task(
                driver(session, "local", "m", [{"role": "user", "content": "x"}], 1, read_timeout_s=5)
            )
            try:
                await asyncio.wait_for(reading_tail.wait(), 1)
                connection.closed = True
                closed.set_result(None)
                result = await asyncio.wait_for(request, 1)
            finally:
                if not request.done():
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)
            self.assertEqual((result.success, result.error_kind), (False, "connection_error"))
            self.assertIn("after SSE [DONE]", result.error)

        for endpoint in ("chat", "completions"):
            for notified in (False, True):
                with self.subTest(endpoint=endpoint, notified=notified):
                    asyncio.run(run(endpoint, notified))

    def test_reset_body_reader_after_done_is_a_connection_failure(self):
        class ResetTail:
            first = True

            async def iter_any(self):
                if self.first:
                    self.first = False
                    yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
                    yield b"data: [DONE]\n\n"
                else:
                    raise aiohttp.ServerDisconnectedError("connection reset")

        response = _ChatResp([])
        response.content = ResetTail()
        session = mock.Mock()
        session.post.return_value = response
        result = _run(session)
        self.assertEqual((result.success, result.error_kind), (False, "connection_error"))
        self.assertIn("after SSE [DONE]", result.error)
        self.assertIsNotNone(result.ttft)

    def test_cancelling_a_drain_joins_its_reader_and_preserves_the_connection_close_signal(self):
        async def run():
            reading, stopped = asyncio.Event(), asyncio.Event()

            class Body:
                def is_eof(self):
                    return False

                async def iter_any(self):
                    reading.set()
                    try:
                        await asyncio.Event().wait()
                        yield b""
                    finally:
                        stopped.set()

            closed = asyncio.get_running_loop().create_future()
            connection = mock.Mock(closed=False)
            connection.protocol.closed = closed
            future = asyncio.create_task(drivers.drain_response(mock.Mock(connection=connection, content=Body()), 30))
            await asyncio.wait_for(reading.wait(), 1)
            future.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await future
            self.assertTrue(stopped.is_set())
            self.assertFalse(closed.done())
            closed.set_result(None)

        asyncio.run(run())

    def test_a_slow_first_token_does_not_spend_the_http_tail_timeout(self):
        async def request(pause_before):
            token, done = _chat_sse([_delta("x")])
            session = _ChatSession([token, done, b": tail\n"], pause_before=pause_before, pause_s=0.1)
            driver = HttpDriver("chat")
            async with driver.session(1, drain_timeout_s=0.02):
                return await driver.send_request(session, "local", "m", [{"role": "user", "content": "hi"}], 1)

        slow_token = asyncio.run(request(b"data: {"))
        self.assertTrue(slow_token.success, slow_token.error)
        slow_tail = asyncio.run(request(b": tail"))
        self.assertEqual((slow_tail.success, slow_tail.error_kind), (False, "timeout"))
        self.assertIsNotNone(slow_tail.ttft)

    def test_response_doubles_resume_at_the_next_unread_byte(self):
        async def read(response):
            async for line in response.content.iter_any():
                if line == b"data: [DONE]\n":
                    break
            return [part async for part in response.content.iter_any()]

        for response_type in (_Resp, _ChatResp):
            with self.subTest(response_type=response_type.__name__):
                response = response_type([b"data: [DONE]\n", b"tail"])
                self.assertEqual(asyncio.run(read(response)), [b"tail"])

    def test_done_fixes_stream_close_and_the_zero_token_fallback_before_http_drain(self):
        for endpoint in ("chat", "completions"):
            token = _delta("x") if endpoint == "chat" else {"choices": [{"text": "x"}]}
            send = drivers._stream_chat if endpoint == "chat" else drivers._stream_completions
            for case, chunks in (
                ("empty", []),
                ("usage only", [{"choices": [], "usage": {"completion_tokens": 0}}]),
                ("token", [token]),
            ):
                for drain in (0, 0.05):
                    with self.subTest(endpoint=endpoint, case=case, drain=drain):
                        clock = [1.0]
                        frames = [(1.01, chunk) for chunk in chunks] + [(1.03, None), (1.03 + drain, {})]
                        session = mock.Mock()
                        session.post.return_value = helpers.Reply(clock, iter(frames))
                        with mock.patch.object(drivers.time, "perf_counter", side_effect=lambda: clock[0]):
                            row = asyncio.run(send(session, "http://stub", "m", [{"role": "user", "content": "hi"}], 1))
                        self.assertTrue(row.success, row.error)
                        self.assertAlmostEqual(clock[0], 1.03 + drain)
                        self.assertAlmostEqual(row.stream_closed_s, 0.03)
                        if case == "token":
                            self.assertAlmostEqual(row.ttft, 0.01)
                            self.assertAlmostEqual(row.e2el, 0.01)
                        else:
                            self.assertIsNone(row.ttft)
                            self.assertEqual(row.e2el, row.stream_closed_s)


class FailureKindTests(unittest.TestCase):
    def test_a_dropped_connection_is_a_connection_error_not_a_client_error(self):
        class Dropping(_ChatSession):
            def post(self, url, headers=None, json=None):
                raise aiohttp.ServerDisconnectedError()

        r = _run(Dropping([]))
        self.assertEqual((r.success, r.error_kind), (False, "connection_error"))
        self.assertEqual(drivers.failure_kind(ConnectionResetError()), "connection_error")
        self.assertEqual(drivers.failure_kind(ValueError("bad payload")), "client_error")

    def test_an_error_body_that_is_not_utf8_is_an_http_error(self):
        async def go():
            async def broken(request):
                return web.Response(status=500, body=b"\xff engine died", content_type="text/plain", charset="utf-8")

            async with _web_server(broken) as base, aiohttp.ClientSession() as session:
                return await send_request(
                    session=session,
                    url=base + "/v1/chat/completions",
                    model="m",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=1,
                )

        r = asyncio.run(go())
        self.assertEqual((r.success, r.error_kind), (False, "http_error"))
        self.assertIn("engine died", r.error)


class PinnedOutputTests(unittest.TestCase):
    def test_min_tokens_is_sent_when_given(self):
        session = _ChatSession(_chat_sse([_delta("a")]))
        asyncio.run(
            send_request(
                session=session,
                url="http://stub/v1/chat/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=120,
                min_tokens=120,
            )
        )
        self.assertEqual(session.payload["min_tokens"], 120)
        self.assertEqual(session.payload["max_tokens"], 120)

    def test_the_request_ends_at_its_last_token_chunk_not_at_the_stream_close(self):
        # The usage chunk and [DONE] come 60 ms after the last token: e2el stops at the token, stream_closed_s does not.
        lines = _chat_sse(
            [_delta("a"), _delta("b"), {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}]
        )
        session = _ChatSession(lines, pause_before=b'data: {"choices": [], "usage"', pause_s=0.06)
        r = asyncio.run(
            send_request(
                session=session,
                url="http://stub/v1/chat/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2,
            )
        )
        self.assertTrue(r.success)
        self.assertLess(r.e2el, 0.03)
        self.assertGreaterEqual(r.stream_closed_s - r.e2el, 0.055)
        self.assertEqual(jsonl_row(r)["stream_closed_s"], r.stream_closed_s)

    def test_a_data_line_that_does_not_parse_fails_the_request(self):
        lines = _chat_sse([_delta("a"), {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}])
        lines.insert(1, b'data: {"choices": [{"delta": {"content": "b"\n')  # cut short: a token lost
        r = _run(_ChatSession(lines))
        self.assertEqual((r.success, r.error_kind), (False, "malformed_stream"))
        self.assertIn("did not parse", r.error)
        self.assertIsNotNone(r.ttft)  # the timings it did see are kept

    def test_a_line_of_another_shape_fails_the_request_as_the_servers_not_the_clients(self):
        lines = _chat_sse([_delta("a")])
        for name, bad in {
            "null": b"data: null\n",
            "a number": b"data: 42\n",
            "a null choice": b'data: {"choices": [null]}\n',
            "usage not an object": b'data: {"choices": [], "usage": 5}\n',
            "content not text": b'data: {"choices": [{"delta": {"content": 7}}]}\n',
            "bytes not UTF-8": b'data: {"choices": [{"delta": {"content": "\xff"}}]}\n',
            "choices an object": b'data: {"choices": {"0": {"delta": {"content": "b"}}}}\n',
            "reasoning not text": b'data: {"choices": [{"delta": {"reasoning_content": ["b"]}}]}\n',
            "tool calls an object": b'data: {"choices": [{"delta": {"tool_calls": {"function": {}}}}]}\n',
            "arguments not text": b'data: {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": 1}}]}}]}\n',
            "a count over int64": b'data: {"choices": [], "usage": {"completion_tokens": 9223372036854775808}}\n',
            "a count not a number": b'data: {"choices": [], "usage": {"prompt_tokens": "12"}}\n',
            "cached count not a number": (
                b'data: {"choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": "4"}}}\n'
            ),
        }.items():
            with self.subTest(name):
                r = _run(_ChatSession([*lines[:-1], bad, lines[-1]]))
                self.assertEqual((r.success, r.error_kind), (False, "malformed_stream"))
                self.assertIsNotNone(r.ttft)
        completions = HttpDriver("completions", "openai").send_request
        r = asyncio.run(
            completions(
                session=_ChatSession([b'data: {"choices": [{"text": 5}]}\n', b"data: [DONE]\n"]),
                url="http://stub/v1/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
            )
        )
        self.assertEqual((r.success, r.error_kind), (False, "malformed_stream"))

    def test_an_error_in_qbench_past_reading_the_line_is_the_clients_not_the_servers(self):
        # A well-formed chunk that qbench's own code then fails on is a client_error, which aborts the run; it is not
        # filed against the server as malformed_stream.
        with mock.patch.object(drivers, "_delta_chars", side_effect=TypeError("qbench bug")):
            r = _run(_ChatSession(_chat_sse([_delta("a")])))
        self.assertEqual((r.success, r.error_kind, r.error), (False, "client_error", "qbench bug"))

    def test_each_chunk_records_its_delta_characters_and_the_servers_count(self):
        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        finish = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 6}}
        r = _run(_ChatSession(_chat_sse([role, _delta("ab"), _delta("c"), _delta("def"), finish, usage])))
        # One entry per token event: the role chunk and the empty finish delta are none.
        self.assertEqual((list(r.chunk_chars), r.chunk_tokens), ([2, 1, 3], None))
        self.assertEqual(jsonl_row(r)["chunk_chars"], [2, 1, 3])
        # Reasoning and tool-call arguments count; the tool call's name does not.
        call = {"index": 0, "function": {"name": "bash", "arguments": '{"a": 1}'}}
        r = _run(_ChatSession(_chat_sse([_delta(None, reasoning_content="xyz"), _delta(None, tool_calls=[call])])))
        self.assertEqual(list(r.chunk_chars), [3, 8])
        # Under continuous usage the server's cumulative count rides on every chunk; a speculative chunk adds 3. A
        # count on a chunk without output (here a finish after 2 held tokens) goes to the last token event.
        counted = [
            {**c, "usage": {"prompt_tokens": 3, "completion_tokens": k}}
            for c, k in zip([role, _delta("ab"), _delta("cdefg"), finish], [0, 1, 4, 6])
        ]
        session = _ChatSession(_chat_sse(counted))
        r = asyncio.run(
            send_request(
                session=session,
                url="http://stub",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=6,
                chunk_usage=True,
            )
        )
        self.assertEqual((list(r.chunk_tokens), r.output_tokens), ([1, 6], 6))
        self.assertEqual(session.payload["stream_options"], {"include_usage": True, "continuous_usage_stats": True})
        plain = _ChatSession(_chat_sse([_delta("a")]))
        _run(plain)
        self.assertEqual(plain.payload["stream_options"], {"include_usage": True})  # vllm bench serve's body

    def test_a_streamed_result_keeps_its_chunk_series_in_arrays_gc_does_not_walk(self):
        # An array is a tracked object, but gc visits only its type, not an item; a list is walked item by item.
        self.assertEqual(len(gc.get_referents([0.1, 0.2])), 2)
        chat = [
            {"choices": [{"delta": {"content": c}}], "usage": {"completion_tokens": n}}
            for c, n in (("ab", 1), ("c", 3), ("d", 4))
        ]
        text = [{"choices": [{"text": c}], "usage": {"completion_tokens": n}} for c, n in (("ab", 1), ("c", 2))]
        for endpoint, chunks in (("chat", chat), ("completions", text)):
            r, _ = send(endpoint, chunks, chunk_usage=True)
            self.assertEqual(len(r.itl), len(chunks) - 1)
            for series in (r.itl, r.chunk_chars, r.chunk_tokens):
                self.assertLessEqual(len(gc.get_referents(series)), 1, (endpoint, series))
        self.assertEqual((list(r.chunk_chars), list(r.chunk_tokens)), ([2, 1], [1, 2]))
        self.assertLessEqual(len(gc.get_referents(RequestResult(success=False).itl)), 1)

    def test_the_row_carries_the_send_and_the_close_on_the_run_clock(self):
        before = time.perf_counter()
        r = _run(_ChatSession(_chat_sse([_delta("a")])))
        self.assertTrue(
            before <= r.sent_perf_s <= time.perf_counter()
        )  # the driver's clock start, just before the POST
        # By hand: a run clock with its zero at perf_counter 100.0, a request sent at 101.5 that closed 0.75 s later.
        hand = RequestResult(success=True, ttft=0.2, e2el=0.5, stream_closed_s=0.75, sent_perf_s=101.5)
        annotate_request_observability(
            hand,
            request_index=0,
            request=None,
            scheduled_at_s=None,
            dispatch_started_at_s=1.4,
            semaphore_acquired_at_s=1.45,
            completed_at_s=2.3,
            run_start=100.0,
        )
        row = jsonl_row(hand)
        self.assertEqual((row["sent_at_ms"], row["stream_closed_ms"], row["completed_at_ms"]), (1500.0, 2250.0, 2300.0))
        self.assertNotIn("sent_perf_s", row)

    def test_the_request_ends_at_its_last_output_chunk_not_at_an_empty_finish_delta(self):
        # Only output chunks advance the request's end (endpoint_request_func.py:494-496): a bare finish chunk a
        # tool-call parser sends 60 ms later is neither a gap nor the end.
        finish = {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
        lines = _chat_sse(
            [_delta("a"), _delta("b"), finish, {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 40}}]
        )
        session = _ChatSession(lines, pause_before=b'data: {"choices": [{"delta": {}', pause_s=0.06)
        r = asyncio.run(
            send_request(
                session=session,
                url="http://stub/v1/chat/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=40,
            )
        )
        self.assertTrue(r.success)
        self.assertLess(r.e2el - r.ttft, 0.03)
        self.assertEqual(len(r.itl), 1)
        self.assertGreaterEqual(r.stream_closed_s - r.e2el, 0.055)

    def test_a_stream_that_ends_without_done_is_an_incomplete_failure_with_its_timings(self):
        session = _ChatSession(_chat_sse([_delta("a"), _delta("b")])[:-1])
        r = asyncio.run(
            send_request(
                session=session,
                url="http://stub/v1/chat/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2,
            )
        )
        self.assertEqual((r.success, r.error_kind), (False, "incomplete_stream"))
        self.assertIn("without [DONE]", r.error)
        self.assertIsNotNone(r.ttft)
        self.assertEqual(len(r.itl), 1)

    def test_an_error_payload_in_the_stream_is_a_server_error(self):
        lines = _chat_sse([_delta("a"), {"error": {"message": "context length exceeded", "type": "invalid_request"}}])
        r = asyncio.run(
            send_request(
                session=_ChatSession(lines),
                url="http://stub/v1/chat/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2,
            )
        )
        self.assertEqual((r.success, r.error_kind), (False, "server_error"))
        self.assertIn("context length exceeded", r.error)

    def test_absent_unless_asked(self):
        session = _ChatSession(_chat_sse([_delta("a")]))
        asyncio.run(
            send_request(
                session=session,
                url="http://stub/v1/chat/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=120,
            )
        )
        self.assertNotIn("min_tokens", session.payload)

    def test_each_turn_keeps_its_own_length(self):
        for planned in (37, 204, 91):
            session = _ChatSession(_chat_sse([_delta("a")]))
            asyncio.run(
                send_request(
                    session=session,
                    url="http://stub/v1/chat/completions",
                    model="m",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=planned,
                    min_tokens=planned,
                )
            )
            self.assertEqual(session.payload["min_tokens"], planned)


class CaptureTextTests(unittest.TestCase):
    def test_content_deltas_are_joined(self):
        r = _run(
            _ChatSession(
                _chat_sse(
                    [
                        _delta("Hel"),
                        _delta("lo"),
                        _delta(" there"),
                        {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 4, "completion_tokens": 3}},
                    ]
                )
            )
        )
        self.assertTrue(r.success, msg=r.error)
        self.assertEqual(r.generated_text, "Hello there")

    def test_billed_cached_tokens_come_from_usage_and_reach_the_row(self):
        usage = {"prompt_tokens": 4, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 3}}
        r = _run(_ChatSession(_chat_sse([_delta("a"), {"choices": [{"delta": {}}], "usage": usage}])))
        self.assertEqual(r.server_cached_tokens, 3)
        self.assertEqual(jsonl_row(r)["server_cached_tokens"], 3)
        plain = _run(_ChatSession(_chat_sse([_delta("a")])))
        self.assertIsNone(plain.server_cached_tokens)
        self.assertNotIn("server_cached_tokens", jsonl_row(plain))

    def test_a_usage_block_counts_as_reported_only_with_both_token_counts(self):
        def usage_of(usage):
            r = _run(_ChatSession(_chat_sse([_delta("a"), {"choices": [{"delta": {}}], "usage": usage}])))
            return r.usage_reported, r.input_tokens, r.output_tokens

        self.assertEqual(usage_of({"prompt_tokens": 4, "completion_tokens": 1}), (True, 4, 1))
        # A block missing a count would otherwise pass the usage gate as zero tokens.
        self.assertEqual(usage_of({"prompt_tokens": 4}), (False, 4, 0))
        self.assertEqual(usage_of({"completion_tokens": 1}), (False, 0, 1))
        self.assertEqual(usage_of({"prompt_tokens": 4, "completion_tokens": None}), (False, 4, 0))

    def test_reasoning_and_tool_calls_are_not_transcript_content(self):
        r = _run(
            _ChatSession(
                _chat_sse(
                    [
                        _delta(None, reasoning_content="thinking"),
                        _delta("answer"),
                        _delta(None, tool_calls=[{"index": 0}]),
                    ]
                )
            )
        )
        self.assertTrue(r.success, msg=r.error)
        self.assertEqual(r.generated_text, "answer")
        # three payload-bearing chunks: one ttft plus two inter-token gaps
        self.assertEqual(len(r.itl), 2)

    def test_capture_off_returns_none_and_still_measures(self):
        session = _ChatSession(_chat_sse([_delta("a"), _delta("b")]))
        r = asyncio.run(
            send_request(
                session=session,
                url="http://stub/v1/chat/completions",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=8,
            )
        )
        self.assertTrue(r.success, msg=r.error)
        self.assertIsNone(r.generated_text)
        self.assertIsNotNone(r.ttft)

    def test_empty_reply_is_not_an_error(self):
        r = _run(_ChatSession(_chat_sse([_delta(None, tool_calls=[{"index": 0}])])))
        self.assertTrue(r.success, msg=r.error)
        self.assertEqual(r.generated_text, "")

    def test_non_200_is_a_failure_with_the_status_in_it(self):
        r = _run(_ChatSession([], status=503))
        self.assertFalse(r.success)
        self.assertIn("503", str(r.error))


# aiohttp is imported lazily so metric-only tests run without it.
try:
    import aiohttp
    from aiohttp import web

    HAVE_AIOHTTP = True
except ModuleNotFoundError:
    HAVE_AIOHTTP = False


class TestTpot(unittest.TestCase):
    """One formula, (e2el - ttft) / (output_tokens - 1), whatever the server's chunking."""

    def test_decode_time_per_generated_token(self):
        r = RequestResult(success=True, ttft=0.05, e2el=1.05, itl=[0.01] * 99, output_tokens=100)
        self.assertAlmostEqual(r.tpot, 1.0 / 99)

    def test_chunking_does_not_change_it(self):
        # gpt-oss-on-vllm signature: 54 chunks for 269 tokens, one giant gap; mean(itl) would say 57 ms/token.
        r = RequestResult(success=True, ttft=0.25, e2el=3.32, itl=[2.505] + [0.0104] * 53, output_tokens=269)
        self.assertAlmostEqual(r.tpot, (3.32 - 0.25) / 268)

    def test_short_outputs_use_the_same_formula(self):
        r = RequestResult(success=True, ttft=0.05, e2el=0.10, itl=[0.011, 0.012], output_tokens=3)
        self.assertAlmostEqual(r.tpot, 0.05 / 2)

    def test_without_chunk_gaps(self):
        r = RequestResult(success=True, ttft=0.4, e2el=2.4, itl=[], output_tokens=201)
        self.assertAlmostEqual(r.tpot, 2.0 / 200)

    def test_none_without_a_first_or_second_token(self):
        self.assertIsNone(RequestResult(success=True, e2el=2.4, output_tokens=201).tpot)
        self.assertIsNone(RequestResult(success=True, ttft=0.1, e2el=0.3, output_tokens=1).tpot)
        self.assertIsNone(RequestResult(success=True, itl=[0.5, 0.01], output_tokens=100).tpot)


def _sse(payload) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def _chunk(delta, finish_reason=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


@asynccontextmanager
async def _web_server(handler, path="/v1/chat/completions"):
    """Serve the handler on this loop and yield its base URL."""
    app = web.Application()
    app.router.add_post(path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    finally:
        await runner.cleanup()


async def _serve_and_request(chunks):
    async def handler(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for c in chunks:
            await resp.write(_sse(c))
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async with _web_server(handler) as base, aiohttp.ClientSession() as session:
        return await send_request(
            session,
            base + "/v1/chat/completions",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
        )


class SseLines(unittest.TestCase):
    """sse_lines gives exactly the lines aiohttp's line iterator gave, wherever the chunks break."""

    class _Chunks:
        def __init__(self, chunks):
            self._chunks = chunks

        async def iter_any(self):
            for c in self._chunks:
                yield c

    def lines_of(self, chunks):
        async def collect():
            return [line async for line in drivers.sse_lines(self._Chunks(chunks))]

        return asyncio.run(collect())

    def test_any_chunking_gives_the_same_lines(self):
        stream = b"".join(_sse(_chunk({"content": "t" * n})) for n in range(1, 40)) + b"data: [DONE]\n\n"
        want = stream.splitlines(keepends=True)
        rng = np.random.default_rng(0)
        for _ in range(200):
            cuts = sorted(rng.choice(np.arange(1, len(stream)), size=int(rng.integers(0, 60)), replace=False))
            chunks = [stream[a:b] for a, b in zip([0, *cuts], [*cuts, len(stream)])]
            self.assertEqual(self.lines_of(chunks), want)

    def test_a_last_line_without_a_newline_is_kept(self):
        self.assertEqual(self.lines_of([b"data: a\nda", b"ta: b"]), [b"data: a\n", b"data: b"])


@unittest.skipUnless(HAVE_AIOHTTP, "aiohttp not installed")
class TestReasoningChunksCounted(unittest.TestCase):
    def test_reasoning_content_chunks_are_token_events(self):
        # gpt-oss harmony shape: role chunk, reasoning deltas, then content deltas.
        chunks = (
            [_chunk({"role": "assistant", "content": ""})]
            + [_chunk({"reasoning_content": "r"}) for _ in range(3)]
            + [_chunk({"content": "t"}) for _ in range(4)]
            + [_chunk({}, finish_reason="stop")]
            + [{"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 8}}]
        )
        r = asyncio.run(_serve_and_request(chunks))
        self.assertTrue(r.success)
        # 7 output chunks (3 reasoning, 4 content; not the role chunk or the empty finish): ttft + 6 gaps.
        self.assertIsNotNone(r.ttft)
        self.assertEqual(len(r.itl), 6)
        self.assertEqual(r.output_tokens, 8)

    def test_newer_reasoning_field_and_tool_calls_count(self):
        chunks = (
            [_chunk({"role": "assistant", "content": ""})]
            + [_chunk({"reasoning": "r"}) for _ in range(2)]
            + [_chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}) for _ in range(2)]
            + [_chunk({"content": "t"})]
        )
        r = asyncio.run(_serve_and_request(chunks))
        self.assertTrue(r.success)
        self.assertEqual(len(r.itl), 4)  # 2 reasoning, 2 tool-call, 1 content; the role chunk is no token

    def test_plain_content_stream_unchanged(self):
        chunks = (
            [_chunk({"role": "assistant", "content": ""})]
            + [_chunk({"content": "t"}) for _ in range(5)]
            + [_chunk({}, finish_reason="stop")]
        )
        r = asyncio.run(_serve_and_request(chunks))
        self.assertTrue(r.success)
        # 5 content chunks: ttft + 4 gaps, vllm bench serve 0.34's count.
        self.assertEqual(len(r.itl), 4)

    def test_an_event_over_aiohttps_line_limit_is_read(self):
        # vLLM 0.33 sent single events over 512 KB for prompts over 100k tokens; aiohttp's line reader refused them.
        big = _chunk({"role": "assistant", "content": ""})
        big["prompt_token_ids"] = list(range(200_000))
        chunks = [big] + [_chunk({"content": "t"}) for _ in range(3)]
        r = asyncio.run(_serve_and_request(chunks))
        self.assertTrue(r.success, r.error)
        self.assertEqual(len(r.itl), 2)


class ServerSilence(unittest.TestCase):
    """What the stall watchdog reads, and the read timeout that ends one request the server went quiet on."""

    def test_done_restarts_the_silence_interval_for_a_still_generating_peer(self):
        async def run():
            peer_open, release_peer = asyncio.Event(), asyncio.Event()
            draining, release_eof = asyncio.Event(), asyncio.Event()
            clock = mock.Mock()
            clock.perf_counter.return_value = 100.0
            real_drain = drivers.drain_response

            async def observe_drain(response, timeout_s):
                draining.set()
                await real_drain(response, timeout_s)

            async def stream(request):
                if request.headers["X-Request-Id"] == "peer":
                    peer_open.set()
                    await release_peer.wait()
                    return web.Response(body=b"data: [DONE]\n\n")
                response = web.StreamResponse()
                await response.prepare(request)
                clock.perf_counter.return_value = 109.0
                self.assertEqual((driver.in_flight, driver.quiet_s()), (2, 9.0))
                await response.write(b"data: [DONE]\n\n")
                await release_eof.wait()
                await response.write_eof()
                return response

            async with _web_server(stream) as base:
                driver = HttpDriver("chat", url=base + "/v1/chat/completions", model="m")
                prompt = Request([], 0, output_length=1, messages=[{"role": "user", "content": "hi"}])
                with (
                    mock.patch.object(drivers, "time", clock),
                    mock.patch.object(drivers, "drain_response", observe_drain),
                ):
                    async with driver.session(2):
                        peer = asyncio.create_task(driver.send(prompt, request_id="peer"))
                        await peer_open.wait()
                        finishing = asyncio.create_task(driver.send(prompt, request_id="finishing"))
                        try:
                            await draining.wait()
                            self.assertFalse(finishing.done())
                            clock.perf_counter.return_value = 112.0
                            self.assertEqual((driver.in_flight, driver.quiet_s()), (1, 3.0))
                            release_peer.set()
                            row = await serve.unless_server_stalls(peer, driver, 10.0)
                            self.assertTrue(row.success, row.error)
                        finally:
                            release_eof.set()
                            release_peer.set()
                            await asyncio.gather(peer, finishing, return_exceptions=True)
                        self.assertTrue(finishing.result().success)

        asyncio.run(asyncio.wait_for(run(), timeout=5))

    def test_quiet_counts_while_a_request_is_out_and_not_across_a_spell_with_none_out(self):
        drv = HttpDriver("chat")
        lines = _chat_sse([_delta("a"), _delta("b")])

        async def request(session):
            await drv.send_request(
                session=session, url="u", model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=2
            )

        async def go():
            seen = [(drv.in_flight, drv.quiet_s())]
            await request(_ChatSession(lines))
            await asyncio.sleep(0.15)  # nothing in flight: not a silence
            # The next request's server takes 0.15 s to send its first line.
            first = b'data: {"choices": [{"delta": {"content": "a"'
            out = asyncio.ensure_future(request(_ChatSession(lines, pause_before=first, pause_s=0.15)))
            await asyncio.sleep(0.06)
            seen.append((drv.in_flight, drv.quiet_s()))
            await out
            seen.append((drv.in_flight, drv.quiet_s()))
            return seen

        before, during, after = asyncio.run(go())
        self.assertEqual(before, (0, 0.0))
        self.assertEqual(during[0], 1)
        self.assertTrue(0.04 < during[1] < 0.14, during)  # from the send, not from the first request's last line
        self.assertEqual(after, (0, 0.0))

    @unittest.skipUnless(HAVE_AIOHTTP, "aiohttp not installed")
    def test_a_request_that_receives_nothing_for_the_read_timeout_fails_as_a_timeout(self):
        async def go():
            release = asyncio.Event()

            async def hung(request):
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                await resp.write(_sse(_chunk({"content": "t"})))
                await release.wait()  # the engine stopped; its HTTP front end keeps the stream open
                return resp

            async with _web_server(hung) as base:
                drv = HttpDriver("chat", url=base + "/v1/chat/completions", model="m", timeout=30)
                started = time.perf_counter()
                async with drv.session(1, read_timeout_s=0.2):
                    result = await drv.send(
                        Request([], 0, output_length=4, messages=[{"role": "user", "content": "x"}])
                    )
                took = time.perf_counter() - started
                release.set()
            return result, took

        result, took = asyncio.run(go())
        self.assertEqual((result.success, result.error_kind), (False, "timeout"))
        self.assertIsNotNone(result.ttft)
        self.assertLess(took, 5)  # the read timeout, not the 30 s total

    @unittest.skipUnless(HAVE_AIOHTTP, "aiohttp not installed")
    def test_keep_alive_comments_do_not_hold_off_the_read_timeout(self):
        async def go():
            release = asyncio.Event()

            async def pinging(request):
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                await resp.write(_sse(_chunk({"content": "t"})))
                while not release.is_set():  # the engine stopped; its front end still pings
                    await resp.write(b": ping\n\n")
                    await asyncio.sleep(0.05)
                return resp

            async with _web_server(pinging) as base:
                drv = HttpDriver("chat", url=base + "/v1/chat/completions", model="m", timeout=30)
                started = time.perf_counter()
                async with drv.session(1, read_timeout_s=0.3):
                    result = await drv.send(
                        Request([], 0, output_length=4, messages=[{"role": "user", "content": "x"}])
                    )
                took = time.perf_counter() - started
                release.set()
            return result, took

        result, took = asyncio.run(go())
        self.assertEqual((result.success, result.error_kind), (False, "timeout"))
        self.assertIsNotNone(result.ttft)
        self.assertLess(took, 5)  # the read timeout, not the 30 s total


FAKE = Path(__file__).with_name("fake_bench.py")


def cell_spec(ctx, bs, **env):
    return LaunchSpec(
        adapter="quettaserve",
        bench_argv=(sys.executable, str(FAKE)),
        cwd=".",
        env={"QW_BENCH_PROMPT": str(ctx), "QW_BATCH": str(bs), "QW_WORLD": "1", **env},
        ok_pattern=r"^LOOP ",
        log_header=f">>> ctx={ctx} bs={bs} world=1",
    )


def alive(pid):
    """A zombie waiting for its reaper counts as gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except (OSError, IndexError):
        return False


def as_points(rows):
    return {
        (r["cell"]["ctx"], r["cell"]["bs"], r["cell"]["tp"]): (r["measured_ms_per_step"], r["group"], r["kv"])
        for r in rows
    }


class GoldenLogs(unittest.TestCase):
    def test_rows_equal_the_reader_parse(self):
        for name in ("bench_loop.log", "bench_criterion.log"):
            with self.subTest(log=name):
                path = FIXTURES / name
                rows = list(BenchDriver(path).rows())
                points, method, _ = compare.bench_log_points(path)
                self.assertTrue(points)
                self.assertEqual(as_points(rows), points)
                self.assertEqual({r["method"] for r in rows}, {method})


class CellLoop(unittest.TestCase):
    def setUp(self):
        self.log = Path(tempfile.mkdtemp()) / "bench.log"

    def test_two_cells_log_and_rows(self):
        rows = list(BenchDriver(self.log).run([(1024, 1, cell_spec(1024, 1)), (1024, 16, cell_spec(1024, 16))]))
        self.assertEqual(
            as_points(rows), {(1024, 1, 1): (3.5, "decode_loop", "fp16"), (1024, 16, 1): (3.5, "decode_loop", "fp16")}
        )
        lines = self.log.read_text().splitlines()
        self.assertEqual(lines[0], ">>> ctx=1024 bs=1 world=1")
        self.assertIn("bench chatter", lines)

    def test_a_cell_takes_only_its_own_result_line(self):
        for override in ({"QW_BENCH_PROMPT": "512"}, {"QW_BATCH": "1"}, {"QW_WORLD": "2"}):
            cells = [(1024, 1, cell_spec(1024, 1)), (1024, 16, cell_spec(1024, 16, **override))]
            with self.subTest(override=override), self.assertRaisesRegex(BenchFailed, r"expected cell \(1024, 16, 1\)"):
                list(BenchDriver(self.log).run(cells))
        rows = list(BenchDriver(self.log).run([(1024, 16, cell_spec(1024, 16, QW_WORLD="2"))], tp=2))
        self.assertEqual(set(as_points(rows)), {(1024, 16, 2)})

    def test_missing_result_line_fails_after_all_cells(self):
        with self.assertRaisesRegex(BenchFailed, r"1 cell\(s\) failed"):
            list(BenchDriver(self.log).run([(1, 1, cell_spec(1, 1, FAKE_BENCH_SILENT="1")), (2, 1, cell_spec(2, 1))]))
        text = self.log.read_text()
        self.assertIn("FAIL ctx=1 bs=1 (no bench result line", text)
        self.assertIn("LOOP ctx=2 bs=1", text)

    def test_nonzero_exit_stops_the_sweep(self):
        with self.assertRaisesRegex(BenchFailed, "exited 3"):
            list(BenchDriver(self.log).run([(1, 1, cell_spec(1, 1, FAKE_BENCH_EXIT="3")), (2, 1, cell_spec(2, 1))]))
        self.assertNotIn("ctx=2", self.log.read_text())

    def test_a_bench_that_goes_silent_fails_its_cell_and_is_killed(self):
        started, real = [], drivers.subprocess.Popen

        def popen(*args, **kwargs):
            started.append(real(*args, **kwargs))
            return started[-1]

        # The silence limit is hardware.ready_timeout_s, as long as a server may take to come up.
        spec = dataclasses.replace(cell_spec(1, 1, FAKE_BENCH_SILENT="1", FAKE_BENCH_SLEEP="60"), ready_timeout_s=0.5)
        began = time.monotonic()
        with (
            mock.patch.object(drivers.subprocess, "Popen", side_effect=popen),
            self.assertRaisesRegex(BenchFailed, "printed nothing for 0.5 s"),
        ):
            list(BenchDriver(self.log).run([(1, 1, spec)]))
        self.assertLess(time.monotonic() - began, 10)  # the silence limit, not the 60 s hang
        (proc,) = started
        self.assertIsNotNone(proc.poll())

    def test_every_bench_cell_takes_the_ready_timeout_as_its_silence_limit(self):
        (cfg,) = loader.load(
            REPO / "configs" / "runs" / "deepseek.yaml",
            [
                "allow_unverified=true",
                "engine.name=quettaserve",
                "engine.model=/ckpt/ds",
                "engine.extra.quettaserve_config=/ckpt/ds/config.json",
                "hardware.backend=cuda",
                "hardware.link_profile=nvlink",
                "hardware.ready_timeout_s=7200",
            ],
            env={},
        )
        spec = quettaserve.ADAPTER.translate(cfg)
        self.assertEqual({cell.ready_timeout_s for _, _, cell in spec.cells}, {7200})

    def test_an_interrupted_cell_kills_its_bench(self):
        started, real = [], drivers.subprocess.Popen

        def popen(*args, **kwargs):
            started.append(real(*args, **kwargs))
            return started[-1]

        with (
            mock.patch.object(drivers.subprocess, "Popen", side_effect=popen),
            mock.patch.object(drivers.sys, "stdout") as out,
            self.assertRaises(KeyboardInterrupt),
        ):
            out.write.side_effect = KeyboardInterrupt
            list(BenchDriver(self.log).run([(1, 1, cell_spec(1, 1, FAKE_BENCH_SLEEP="60"))]))
        (proc,) = started
        self.assertIsNotNone(proc.poll())

    def test_an_interrupted_cell_kills_the_bench_children(self):
        pid_file = self.log.with_name("child.pid")
        spec = cell_spec(1, 1, FAKE_BENCH_SLEEP="60", FAKE_BENCH_CHILD=str(pid_file))
        with mock.patch.object(drivers.sys, "stdout") as out, self.assertRaises(KeyboardInterrupt):
            out.write.side_effect = KeyboardInterrupt
            list(BenchDriver(self.log).run([(1, 1, spec)]))
        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 5
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(alive(pid))

    def test_a_finished_cell_leaves_no_bench_child(self):
        """A bench that exits on its own can leave a child (cargo's) holding the GPUs."""
        pid_file = self.log.with_name("child.pid")
        rows = list(BenchDriver(self.log).run([(1, 1, cell_spec(1, 1, FAKE_BENCH_CHILD=str(pid_file)))]))
        self.assertEqual(len(rows), 1)
        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 5
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(alive(pid))


class LocalCheckpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name)
        (self.model / "config.json").write_text("{}")

    def score(self, layers=None):
        return checkpoint.scored_checkpoint(self.model, layers)

    def test_config_must_describe_a_builtin_checkpoint(self):
        (self.model / "model.safetensors").write_bytes(b"w")
        for key, value in (
            ("transformers_weights", "other.safetensors"),
            ("configuration_files", ["config.5.json"]),
            ("configuration_files", []),
            ("auto_map", {"AutoConfig": "custom.Config"}),
        ):
            with self.subTest(key=key, value=value):
                (self.model / "config.json").write_text(json.dumps({key: value}))
                identity, why = self.score()
                self.assertIsNone(identity)
                self.assertIn(key, why)
        (self.model / "config.json").write_text(json.dumps({"text_config": {"auto_map": {"AutoConfig": "custom.C"}}}))
        self.assertIn("auto_map", self.score()[1])
        (self.model / "config.json").write_text('{"transformers_weights": null}')
        self.assertIsNotNone(self.score()[0])

    def test_flat_or_indexed_weights_exclude_every_alternative(self):
        flat = self.model / "model.safetensors"
        flat.write_bytes(b"canonical")
        for name in (
            "other.safetensors",
            "adapter_config.json",
            "model.pt",
            "training_args.bin",
            "consolidated.00.pth",
            "extra.gguf",
            "params.json",
        ):
            with self.subTest(name=name):
                extra = self.model / name
                extra.touch()
                identity, why = self.score()
                self.assertIsNone(identity)
                self.assertIn(name, why)
                extra.unlink()
        flat.unlink()
        (self.model / "pytorch_model.bin").touch()
        self.assertIsNone(self.score()[0])

    def test_index_is_exact_and_distributed_names_are_always_withheld(self):
        index = self.model / "model.safetensors.index.json"
        one = self.model / "one.safetensors"
        helpers.write_safetensors(one, "w")
        for shard in ("shard-00000-model-00001-of-00001.safetensors", "consolidated.safetensors"):
            with self.subTest(shard=shard):
                extra = self.model / shard
                extra.write_bytes(b"different")
                for names in ((one.name,), (one.name, shard)):
                    index.write_text(json.dumps({"weight_map": dict(enumerate(names))}))
                    identity, why = self.score()
                    self.assertIsNone(identity)
                    self.assertIn(shard, why)
                extra.unlink()
        index.write_text(json.dumps({"weight_map": {"w": "one.safetensors"}}))
        self.assertIsNotNone(self.score()[0])
        other = self.model / "unlisted.safetensors"
        other.touch()
        self.assertIsNone(self.score()[0])
        other.unlink()
        (self.model / "model.safetensors").touch()
        self.assertIsNone(self.score()[0])
        index.write_text(json.dumps({"weight_map": {"a": "one.safetensors", "b": "model.safetensors"}}))
        self.assertIsNone(self.score()[0])

    def test_index_names_every_tensor_in_its_actual_shard(self):
        first, second = (self.model / name for name in ("w-10.safetensors", "w-2.safetensors"))
        mapping = {"model.layers.0.w": first.name, "model.layers.1.v": second.name}
        (self.model / checkpoint.INDEX).write_text(json.dumps({"weight_map": mapping}))
        helpers.write_safetensors(first, "model.layers.0.w")
        helpers.write_safetensors(second, "model.layers.1.v")
        self.assertIsNotNone(self.score()[0])
        for names in (("model.layers.1.v", "model.layers.0.w"), (), ("unlisted",)):
            with self.subTest(names=names):
                helpers.write_safetensors(second, *names)
                identity, why = self.score(layers=1)
                self.assertIsNone(identity)
                self.assertIn(second.name, why)
                self.assertIn("tensor", why)
        for raw in (
            b"bad",
            (2**63).to_bytes(8, "little"),
            (12).to_bytes(8, "little") + b"{}",
            (2).to_bytes(8, "little") + b"[]",
        ):
            with self.subTest(raw=raw):
                second.write_bytes(raw)
                self.assertIsNone(self.score()[0])

    def test_local_download_metadata_preserves_the_canonical_identity(self):
        helpers.write_safetensors(self.model / checkpoint.FLAT, "w")
        identity, why = self.score()
        self.assertIsNotNone(identity)
        self.assertIsNone(why)
        for name in (
            ".cache/huggingface/.gitignore",
            ".cache/huggingface/CACHEDIR.TAG",
            ".cache/huggingface/download/model.safetensors.metadata",
            ".cache/huggingface/download/model.safetensors.lock",
            ".git/refs/heads/main",
            "model.card/figures/performance.png",
        ):
            path = self.model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertEqual(self.score(), (identity, None))
        for suffix in ("safetensors", "bin", "pt", "pth", "gguf"):
            with self.subTest(suffix=suffix):
                weight = self.model / ".cache" / "huggingface" / f"other.{suffix}"
                weight.touch()
                found, reason = self.score()
                self.assertIsNone(found)
                self.assertIn(str(weight.relative_to(self.model)), reason)
                weight.unlink()

    def test_linked_subdirectory_is_checked_once_for_nested_weights(self):
        helpers.write_safetensors(self.model / checkpoint.FLAT, "w")
        with tempfile.TemporaryDirectory() as target:
            target = Path(target)
            (self.model / "assets").symlink_to(target, target_is_directory=True)
            (target / "again").symlink_to(target, target_is_directory=True)
            (target / "figure.png").touch()
            self.assertIsNotNone(self.score()[0])
            (target / "other.pt").touch()
            identity, why = self.score()
            self.assertIsNone(identity)
            self.assertIn("assets/other.pt", why)

    def test_weights_below_top_level_withhold_except_in_original(self):
        helpers.write_safetensors(self.model / checkpoint.FLAT, "w")
        original = self.model / "original"
        original.mkdir()
        helpers.write_safetensors(original / checkpoint.FLAT, "w")
        self.assertIsNotNone(self.score()[0])
        nested = self.model / "vision" / "transformer"
        nested.mkdir(parents=True)
        (nested / "README.md").touch()
        self.assertIsNotNone(self.score()[0])
        helpers.write_safetensors(nested / checkpoint.FLAT, "w")
        identity, why = self.score()
        self.assertIsNone(identity)
        self.assertIn("vision/transformer/model.safetensors", why)

    def test_flat_and_indexed_layer_cut_keep_the_existing_hashes(self):
        config = self.model / "config.json"
        code = self.model / "modeling_example.py"
        code.write_text("example = 1")
        flat = self.model / "model.safetensors"
        helpers.write_safetensors(flat, "w")

        def digest(*files):
            h = hashlib.sha256()
            for path in sorted(files):
                h.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
            return "sha256:" + h.hexdigest()

        self.assertEqual(self.score(), (digest(config, code, flat), None))
        index = self.model / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"w": flat.name}}))
        self.assertEqual(self.score(), (digest(config, code, flat), None))
        flat.unlink()
        first, second = (self.model / f"{n}.safetensors" for n in ("one", "two"))
        helpers.write_safetensors(first, "model.layers.0.w")
        index.write_text(json.dumps({"weight_map": {"model.layers.0.w": first.name, "model.layers.1.w": second.name}}))
        cut = digest(config, code, index, first)
        self.assertIsNone(self.score(layers=1)[0])
        self.assertEqual(checkpoint.local_checkpoint(self.model, 1), cut)
        helpers.write_safetensors(second, "model.layers.1.w")
        self.assertEqual(self.score(layers=1), (cut, None))
        self.assertEqual(self.score(), (digest(config, code, index, first, second), None))
        helpers.write_safetensors(first, "model.layers.0.w", value=2)
        self.assertNotEqual(self.score(layers=1)[0], cut)

    def test_a_lineage_counts_only_for_the_bytes_it_was_written_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            lineage = {"parent": "sha256:" + "a" * 64, "child": "sha256:" + "b" * 64, "layers": 13}
            (Path(tmp) / checkpoint.LINEAGE).write_text(json.dumps(lineage))
            self.assertEqual(checkpoint.read_lineage(tmp, lineage["child"]), lineage)
            self.assertIsNone(checkpoint.read_lineage(tmp, lineage["parent"]))


KWARGS = {"model": "m", "tensor_parallel_size": 2}
CELL = {"ctx": 8, "bs": 3, "tp": 1, "step_point": 5, "phase": "fit", "attempt": 0}


class Builders(unittest.TestCase):
    def test_llm_gets_the_kwargs_on_first_use(self):
        with compare_path(stubs=True):
            vllm = fresh_import("vllm")
            vllm.reset()
            driver = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs=KWARGS))
            self.assertEqual(vllm.CALLS, [])
            driver.llm()
            self.assertEqual(vllm.CALLS, [("LLM", KWARGS)])

    def test_llm_is_built_once(self):
        with compare_path(stubs=True):
            vllm = fresh_import("vllm")
            vllm.reset()
            driver = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs=KWARGS))
            self.assertIs(driver.llm(), driver.llm())
            self.assertEqual(vllm.CALLS, [("LLM", KWARGS)])

    def test_spec_env_is_in_the_process_before_llm(self):
        env = {"VLLM_SERVER_DEV_MODE": "1", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"}
        seen = {}
        with compare_path(stubs=True), mock.patch.dict(os.environ, {"VLLM_SERVER_DEV_MODE": "0"}, clear=True):
            vllm = fresh_import("vllm")
            vllm.reset()
            real = vllm.LLM

            def llm(**kw):
                seen.update({k: os.environ.get(k) for k in env})
                return real(**kw)

            with mock.patch.object(vllm, "LLM", llm):
                InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs=KWARGS, env=env)).llm()
        self.assertEqual(seen, env)


class GridBatch(unittest.TestCase):
    def run_batch(self, seconds):
        with compare_path(stubs=True):
            vllm = fresh_import("vllm")
            vllm.reset()
            vllm.generate_seconds = lambda prompt_len, batch, max_tokens, call_no: seconds
            driver = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs=KWARGS))
            requests = [Request([7] * 8, 8, output_length=5) for _ in range(3)]
            clock = types.SimpleNamespace(perf_counter=vllm.CLOCK.perf_counter)
            with mock.patch.object(drivers, "time", clock):
                driver.warmup()
                rows = list(driver.run(requests, cell=CELL))
            return rows, vllm.CLOCK.generate_calls

    def test_one_generate_shared_wall(self):
        rows, calls = self.run_batch(0.25)
        self.assertEqual(calls, 2)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertEqual((r.e2el, r.batch_wall_s, r.ttft), (0.25, 0.25, None))
            self.assertEqual((r.output_tokens, r.input_tokens, r.ttft_basis), (5, 8, "batch"))
            self.assertEqual(r.cell, CELL)
            self.assertEqual(r.generated_token_ids, [0, 1, 2, 3, 4])
        self.assertIsNot(rows[0].cell, CELL)


LOGITS_CELL = {"ctx": 5, "bs": 2, "tp": 1, "step_point": None, "phase": "logits", "attempt": None}
PROMPTS = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3]]


def requests():
    return [Request(ids, len(ids)) for ids in PROMPTS]


class Halves(unittest.TestCase):
    def test_reference_records_effective_matmul_policy_at_each_forward(self):
        with compare_path(stubs=True):
            torch = fresh_import("torch")
            fresh_import("transformers")
            driver = ReferenceDriver(LaunchSpec(adapter="reference", engine_kwargs={"model": "/w", "dtype": "float32"}))
            for backend, expected in (
                (SimpleNamespace(fp32_precision="ieee"), "ieee"),
                (SimpleNamespace(fp32_precision="tf32"), "tf32"),
                (SimpleNamespace(fp32_precision="none", allow_tf32=False), "ieee"),
                (SimpleNamespace(allow_tf32=False), "ieee"),
                (SimpleNamespace(allow_tf32=True), "tf32"),
            ):
                with self.subTest(backend=backend), mock.patch.object(torch.backends.cuda, "matmul", backend):
                    rows = list(driver.run(requests(), cell=LOGITS_CELL))
                    self.assertTrue(all(row.logits["cuda_matmul_precision"] == expected for row in rows))

    def vllm_rows(self):
        vllm = fresh_import("vllm")
        vllm.reset()
        driver = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs={"model": "m"}))
        with mock.patch.object(vllm.LLM, "generate", autospec=True, side_effect=vllm.LLM.generate) as generate:
            rows = list(driver.run(requests(), cell=LOGITS_CELL, return_outputs="logits"))
        (_, prompts, params), kwargs = generate.call_args
        self.assertEqual(params.kwargs, {"temperature": 0, "max_tokens": 1, "prompt_logprobs": 2})
        self.assertEqual(prompts, [{"prompt_token_ids": ids} for ids in PROMPTS])
        self.assertEqual(kwargs, {"use_tqdm": False})
        return rows

    def reference_rows(self):
        transformers = fresh_import("transformers")
        torch = fresh_import("torch")
        transformers.CALLS.clear()
        driver = ReferenceDriver(LaunchSpec(adapter="reference", engine_kwargs={"model": "/w", "dtype": "bfloat16"}))
        rows = list(driver.run(requests(), cell=LOGITS_CELL))
        self.assertEqual(
            transformers.CALLS,
            [
                (
                    "AutoModelForCausalLM.from_pretrained",
                    "/w",
                    {"torch_dtype": torch.bfloat16, "trust_remote_code": True},
                ),
                ("to", "cuda:0"),
                ("eval",),
            ],
        )
        return rows

    def test_layers_cut_the_config_as_slice_truncate_did(self):
        with compare_path(stubs=True):
            transformers = fresh_import("transformers")
            torch = fresh_import("torch")
            transformers.CALLS.clear()
            driver = ReferenceDriver(
                LaunchSpec(adapter="reference", engine_kwargs={"model": "/w", "dtype": "float32", "layers": 2})
            )
            list(driver.run(requests(), cell=LOGITS_CELL))
            (_, path, kwargs) = transformers.CALLS[1]
            self.assertEqual(transformers.CALLS[0], ("AutoConfig.from_pretrained", "/w", {"trust_remote_code": True}))
            self.assertEqual((path, kwargs["torch_dtype"]), ("/w", torch.float32))
            self.assertEqual((kwargs["config"].num_hidden_layers, kwargs["config"].layer_types), (2, ["a", "b"]))
            self.assertEqual(len(driver.model().model.layers), 2)
            deep = ReferenceDriver(
                LaunchSpec(adapter="reference", engine_kwargs={"model": "/w", "dtype": "float32", "layers": 5})
            )
            with self.assertRaisesRegex(ValueError, "exceeds the checkpoint's 4 layers"):
                deep.model()

    def test_reference_records_every_token_within_the_near_tie_gap(self):
        with compare_path(stubs=True):
            torch = fresh_import("torch")
            fresh_import("transformers")
            driver = ReferenceDriver(LaunchSpec(adapter="reference", engine_kwargs={"model": "/w", "dtype": "float32"}))
            with mock.patch.object(torch, "toy_logits", return_value=[[10.0, 9.95, -20.0, 9.91]] * 2):
                self.assertEqual(driver.score([0, 1])["near_tie_tokens"], {"0": [0, 1, 3]})

    def test_the_score_plan_is_frozen_before_the_driver_sees_a_request(self):
        def repeat(requests, **kwargs):
            requests[1].prompt_token_ids = requests[0].prompt_token_ids
            return [RequestResult(success=True), RequestResult(success=True)]

        writer, record = mock.Mock(), {}
        serve.score(mock.Mock(run=repeat), writer, PROMPTS, LOGITS_CELL, record)
        first, second = record["score_plan"]["5x2"]
        self.assertNotEqual(first, second)
        self.assertEqual([c.args[0].sent_digest for c in writer.append.call_args_list], [first, first])

    def test_vllm_must_score_the_prompt_it_was_sent(self):
        with compare_path(stubs=True):
            fresh_import("vllm")
            driver = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs={"model": "m"}))
            first, _ = driver.score(PROMPTS)
            with (
                mock.patch.object(driver, "score", return_value=[first, first]),
                self.assertRaisesRegex(ValueError, "other prompt token ids"),
            ):
                list(driver.run(requests(), cell=LOGITS_CELL, return_outputs="logits"))

    def test_summaries_line_up(self):
        with compare_path(stubs=True):
            ours, ref = self.vllm_rows(), self.reference_rows()
        for o, r, ids in zip(ours, ref, PROMPTS):
            self.assertEqual(o.cell, LOGITS_CELL)
            self.assertEqual(o.logits["argmax"], [t + 1 for t in ids[:-1]])
            self.assertEqual(r.logits["argmax"], o.logits["argmax"])
            self.assertEqual(len(r.logits["logprob"]), len(ids) - 1)
            for a, b in zip(o.logits["logprob"] + o.logits["top2_gap"], r.logits["logprob"] + r.logits["top2_gap"]):
                self.assertAlmostEqual(a, b, places=12)
        summary = compare.logit(
            [{"cell": LOGITS_CELL, "logits": o.logits} for o in ours],
            [{"cell": LOGITS_CELL, "logits": r.logits} for r in ref],
        )[-1]
        self.assertEqual((summary["positions"], summary["argmax_agree"], summary["verdict"]), (8, 8, "PASS"))


class Recipe(unittest.TestCase):
    def test_config_named_weights_withhold_fidelity_with_the_recorded_reason(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td, "weights")
            model.mkdir()
            (model / "config.json").write_text(json.dumps({**DENSE_CONFIG, "transformers_weights": "alt.safetensors"}))
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "one.safetensors"}}))
            (model / "one.safetensors").write_bytes(b"vllm")
            (model / "alt.safetensors").write_bytes(b"transformers")
            for engine in ("vllm", "reference"):
                sets = [
                    "mode.grid=smoke",
                    "mode.return_outputs=logits",
                    f"engine.model={model}",
                    f"engine.name={engine}",
                    "engine.dtype=bfloat16",
                    f"run_name={engine}",
                ]
                run = run_grid_cli(
                    grid_argv("llama", *(arg for s in sets for arg in ("--set", s)), "--results-dir", td), {}
                )
                self.assertIsNone(run["exit"])
                provenance = json.loads(Path(td, engine, "run.json").read_text())["provenance"]
                self.assertIsNone(provenance["scored_checkpoint"])
                self.assertIn("transformers_weights", provenance["scored_checkpoint_why"])
            report = Path(td, "report.json")
            with mock.patch("builtins.print"), self.assertRaises(SystemExit) as stop:
                compare.main([str(Path(td, "vllm")), str(Path(td, "reference")), "--json", str(report)])
            self.assertEqual(stop.exception.code, 1)
            agreement = json.loads(report.read_text())["agreement"]
            self.assertEqual(compare.verdicts(agreement, "FIDELITY"), ["WITHHELD"])
            self.assertIn("transformers_weights", next(r["reason"] for r in agreement if r.get("check") == "FIDELITY"))

    def test_run_run_compare_is_fidelity_and_band_pass(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td, "weights")
            model.mkdir()
            (model / "config.json").write_text(json.dumps(DENSE_CONFIG))
            (model / "model.safetensors").write_bytes(b"CPU stand-in")
            sets = ["--set", "mode.grid=smoke", "--set", f"engine.model={model}", "--set", "engine.dtype=bfloat16"]
            for name, extra in (
                ("ours", ["--set", "mode.return_outputs=logits"]),
                ("ref", ["--set", "engine.name=reference", "--set", "engine.dtype=float32"]),
                ("floor", ["--set", "engine.name=reference"]),
            ):
                run = run_grid_cli(
                    grid_argv("llama", *sets, *extra, "--set", f"run_name={name}", "--results-dir", td), {}
                )
                self.assertIsNone(run["exit"])
            from quettabench import compare

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                compare.main(
                    [
                        str(Path(td, "ours")),
                        str(Path(td, "ref")),
                        "--floor",
                        str(Path(td, "floor")),
                        "--json",
                        str(Path(td, "x.json")),
                    ]
                )
        self.assertIn("SUMMARY positions=99 argmax_agree=99 (100.00%)", out.getvalue())
        self.assertIn("FIDELITY verdict=PASS hard_disagreements=0", out.getvalue())
        self.assertIn("BAND verdict=PASS flips=0 floor=0 floor_flips=0 positions=99", out.getvalue())


RUNS = REPO / "configs" / "runs"
PINNED = ["allow_unverified=true", "hardware.backend=cpu", "hardware.link_profile=nvlink"]


def config(name, *sets):
    (cfg,) = loader.load(RUNS / f"{name}.yaml", [*PINNED, *sets], env={})
    return cfg


class VllmDriver(unittest.TestCase):
    def test_grid_run_with_returns_is_in_process(self):
        cfg = config("llama", "engine.model=/w", "mode.return_outputs=text")
        self.assertFalse(vllm_adapter.ADAPTER.needs_server(cfg))
        spec = vllm_adapter.ADAPTER.translate(cfg)
        driver = vllm_adapter.ADAPTER.driver(spec, launcher.NoServer(Path("/r")))
        self.assertIsInstance(driver, InProcessDriver)

    def test_serve_run_talks_to_the_launched_server(self):
        cfg = config("llama", "engine.model=/w", "mode.grid=null", "mode.timeout=7")
        self.assertTrue(vllm_adapter.ADAPTER.needs_server(cfg))
        spec = vllm_adapter.ADAPTER.translate(cfg)
        handle = launcher.NoServer(Path("/r"), endpoint="http://127.0.0.1:8000")
        driver = vllm_adapter.ADAPTER.driver(spec, handle)
        self.assertIsInstance(driver, HttpDriver)
        self.assertEqual((driver.url, driver.model, driver.timeout), ("http://127.0.0.1:8000/v1/completions", "/w", 7))


class QuettaServeBenchRun(unittest.TestCase):
    def test_grid_spec_lists_every_cell(self):
        cfg = config("qwen3", "engine.name=quettaserve", "engine.model=/ckpt/qw")
        self.assertFalse(quettaserve.ADAPTER.needs_server(cfg))
        spec = quettaserve.ADAPTER.translate(cfg)
        self.assertEqual([(c, b) for c, b, _ in spec.cells], list(cfg.grid.cells))
        for ctx, bs, cell in spec.cells:
            self.assertEqual(cell, quettaserve.ADAPTER.translate(cfg, cell=(ctx, bs)))

    def test_serve_run_writes_measured_rows(self):
        cfg = config("llama", "engine.model=/w", "mode.grid=smoke")
        cells = tuple(
            (
                ctx,
                bs,
                LaunchSpec(
                    adapter="quettaserve",
                    bench_argv=(sys.executable, str(FAKE)),
                    cwd=".",
                    env={"QW_BENCH_PROMPT": str(ctx), "QW_BATCH": str(bs), "QW_WORLD": "1"},
                    ok_pattern=r"^LOOP ",
                    log_header=f">>> ctx={ctx} bs={bs} world=1",
                ),
            )
            for ctx, bs in ((1024, 1), (1024, 16))
        )
        with tempfile.TemporaryDirectory() as td:
            driver = BenchDriver(Path(td) / "bench.log", cells)
            serve.run(None, driver, cfg.mode, RunWriter(td, cfg))
            doc = json.loads((Path(td) / "run.json").read_text())
            rows = [json.loads(line) for line in (Path(td) / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(
            doc["steps"],
            [
                {"ctx": 1024, "bs": 1, "tp": 1, "ms_per_step": 3.5, "measured": True},
                {"ctx": 1024, "bs": 16, "tp": 1, "ms_per_step": 3.5, "measured": True},
            ],
        )
        self.assertEqual([(r["cell"]["bs"], r["measured_ms_per_step"]) for r in rows], [(1, 3.5), (16, 3.5)])
        self.assertNotIn("meta", doc["summary"]["grid"])


class QuettaServeThroughCli(unittest.TestCase):
    SETS = [
        *PINNED,
        "engine.name=quettaserve",
        "engine.model=/ckpt/qw",
        "engine.tp=1",
        f"engine.extra.bench_bin={FAKE}",
        "engine.max_model_len=10000",
        "mode.max_kv_fraction=0.3",
    ]

    def qbench(self, *argv):
        args = ["run", str(RUNS / "qwen3.yaml"), *(a for s in self.SETS for a in ("--set", s)), *argv]
        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(BenchDriver, "device", return_value=("H200", 141 * 2**30)),
        ):
            self.assertEqual(cli.main(args), 0)
        return out.getvalue()

    def test_dry_run_prints_each_cells_shell_line(self):
        lines = [line for line in self.qbench("--dry-run").splitlines() if line.startswith("cell ")]
        self.assertEqual(len(lines), 16)
        self.assertEqual(
            lines[0],
            (
                "cell ctx=1024 bs=1 = env XVAL_LINK_PROFILE=nvlink NCCL_IB_DISABLE=1 QS_KERNELS=rust QW_MODE=graph "
                "QW_CKPT=/ckpt/qw QW_WORLD=1 QW_TIMING_STEPS=100 QW_BATCH=1 QW_BENCH_PROMPT=1024 "
                f"QW_MAX_SEQ=1152 {FAKE} --nocapture"
            ),
        )

    def test_run_skips_then_measures_the_rest(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.qbench("--results-dir", td)
            run = Path(td) / "qwen3"
            doc = json.loads((run / "run.json").read_text())
            rows = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
        skips = [line for line in out.splitlines() if line.startswith("SKIP")]
        self.assertEqual(
            skips,
            [
                "SKIP ctx=8192 bs=64 need_kv=532480 cap=1112473",
                *(f"SKIP ctx=16384 bs={bs} reason=maxlen" for bs in (1, 4, 16, 64)),
            ],
        )
        self.assertEqual(len(rows), 11)
        self.assertEqual({r["measured_ms_per_step"] for r in rows}, {3.5})
        self.assertNotIn((8192, 64), {(r["cell"]["ctx"], r["cell"]["bs"]) for r in rows})
        self.assertEqual(len(doc["steps"]), 11)
        self.assertTrue(all(s["measured"] for s in doc["steps"]))
        self.assertEqual(len(doc["summary"]["grid"]["events"]), 5)


if __name__ == "__main__":
    unittest.main()
