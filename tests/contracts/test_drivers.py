"""HttpDriver, BenchDriver, InProcessDriver, reference scorer and driver choice."""

import asyncio
import contextlib
import dataclasses
import functools
import gc
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import aiohttp
import numpy as np
from aiohttp import web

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
from tests.contracts import helpers
from tests.golden._harness import REPO, compare_path, fresh_import

PROMPT = [{"role": "user", "content": "hi"}]


class _Resp:
    """A reply whose lines can stall before a given one, like a slow tail; a second read resumes where one stopped."""

    def __init__(self, lines, status=200, pause_before=None, pause_s=0.0, body=b"stub"):
        self.status, self.content, self.body = status, self, body
        self._lines, self._pause_before, self._pause_s = iter(lines), pause_before, pause_s

    async def iter_any(self):
        for line in self._lines:
            if isinstance(line, Exception):
                raise line
            if self._pause_before and line.startswith(self._pause_before):
                await asyncio.sleep(self._pause_s)
            yield line

    async def text(self, errors="strict"):
        return self.body.decode("utf-8", errors)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session:
    """Answers every POST with the same reply and records each URL and body."""

    def __init__(self, lines, status=200, pause_before=None, pause_s=0.0, body=b"stub", error=None):
        self.reply, self.error, self.posts = (lines, status, pause_before, pause_s, body), error, []

    def post(self, url, headers=None, json=None, timeout=None, params=None):
        self.posts.append((url, json))
        if self.error:
            raise self.error
        return _Resp(*self.reply)

    @property
    def payload(self):
        return self.posts[-1][1]


def _lines(*chunks):
    return [b"data: " + json.dumps(c).encode() + b"\n" for c in chunks] + [b"data: [DONE]\n"]


def _delta(content=None, **extra):
    return {"choices": [{"delta": {**extra, "content": content}}]}


def _text(text):
    return {"choices": [{"text": text}]}


def _sse(payload) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def _chunk(delta, finish_reason=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def send(endpoint, session, **kw):
    kw = {"messages": PROMPT, "max_tokens": 4, **kw}
    return asyncio.run(HttpDriver(endpoint).send_request(session=session, url="http://stub/v1/x", model="m", **kw))


def timed(endpoint, frames):
    """One request whose events arrive the given ms after its send ([DONE] where the event is None), and the clock
    when it returned, which reaches the last event only if the body was read to HTTP EOF."""
    clock = [1.0]
    session = mock.Mock()
    session.post.return_value = helpers.Reply(clock, iter([(1 + ms / 1000, event) for ms, event in frames]))
    with mock.patch.object(drivers.time, "perf_counter", side_effect=lambda: clock[0]):
        return send(endpoint, session), clock[0]


def _ms(seconds):
    return None if seconds is None else round(seconds * 1000, 6)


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


@contextlib.contextmanager
def _client_read_done():
    """Let the server send HTTP EOF only after the real client has read the SSE marker."""
    seen = asyncio.Event()
    lines = drivers.sse_lines

    async def observe(content, deadline=None):
        async for line in lines(content, deadline):
            if line.strip() == b"data: [DONE]":
                seen.set()
            yield line

    with mock.patch.object(drivers, "sse_lines", observe):
        yield seen


class RequestBody(unittest.TestCase):
    def test_a_request_and_its_sampling_reach_the_body_and_nothing_unasked_does(self):
        session = _Session(_lines(_text("a")))
        drv = HttpDriver("completions", url="http://h/v1/completions", model="m")
        drv._http = session
        sampling = {"ignore_eos": True, "seed": 7, "min_tokens": 3, "request_id": "r1", "pin_sampling": True}
        asyncio.run(drv.send(Request([5, 6], 2, output_length=3, cache_salt="0123abcd"), **sampling))
        asyncio.run(drv.send(Request([5], 1, output_length=3)))
        (_, body), (_, plain) = session.posts
        sent = {"prompt": [5, 6], "max_tokens": 3, "seed": 7, "min_tokens": 3, "ignore_eos": True, "request_id": "r1"}
        self.assertEqual({k: body[k] for k in sent}, sent)
        self.assertEqual({k: body[k] for k in drivers.PINNED_SAMPLING}, drivers.PINNED_SAMPLING)
        self.assertEqual((body["cache_salt"], body["temperature"]), ("0123abcd", 0.0))
        self.assertFalse({*sent, "cache_salt", "tools", *drivers.PINNED_SAMPLING} - {"prompt", "max_tokens"} & {*plain})
        self.assertEqual(plain["stream_options"], {"include_usage": True})  # vllm bench serve's body
        self.assertNotIn("pin_sampling", serve.sampling(ModeCfg(), SimpleNamespace(max_tokens=5)))
        self.assertTrue(serve.sampling(ModeCfg(pin_sampling=True), SimpleNamespace(max_tokens=5))["pin_sampling"])

    def test_chat_sends_messages_and_tools_and_captures_only_content(self):
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        thinking, call = _delta(None, reasoning_content="thinking"), _delta(None, tool_calls=[{"index": 0}])
        session = _Session(_lines(thinking, _delta("Hel"), _delta("lo"), call))
        drv = HttpDriver("chat", url="http://h/v1/chat/completions", model="m")
        drv._http = session
        result = asyncio.run(drv.send(Request([], 0, output_length=2, messages=PROMPT, tools=tools), capture_text=True))
        self.assertEqual((session.payload["messages"], session.payload["tools"]), (PROMPT, tools))
        self.assertEqual((result.generated_text, len(result.itl)), ("Hello", 3))
        self.assertIsNone(send("chat", _Session(_lines(_delta("a")))).generated_text)


class StreamTiming(unittest.TestCase):
    """vLLM 0.34's rules: the first output chunk (chat) or the first chunk with choices (completions) is the first
    token and the last one ends the request; the stream closes at [DONE], and the body is then read to HTTP EOF."""

    def test_chat_delta_output_matches_vllm(self):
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

    def test_first_token_end_and_stream_close_on_a_clock_the_server_moves(self):
        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        finish = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 3}}
        chat = [(10, role), (20, _delta("a")), (50, _delta("b")), (70, finish), (80, usage), (90, None)]
        completions = [(10, usage), (20, _text("")), (60, _text("a")), (70, usage), (80, None)]
        rules = {"chat": "first_output_chunk", "completions": "first_choices_chunk"}
        # The role chunk, a finish and a usage chunk are no token, a completions token without text is one, and a
        # reply without a token ends at the stream close.
        for endpoint, frames, want in (
            ("chat", chat, (20, [30], 50, 90)),
            ("chat", [(10, role), (20, finish), (40, None)], (None, [], 40, 40)),
            ("completions", completions, (20, [40], 60, 80)),
            ("completions", [(10, usage), (40, None)], (None, [], 40, 40)),
        ):
            with self.subTest(endpoint=endpoint, want=want):
                late = _delta("late") if endpoint == "chat" else _text("late")
                r, clock = timed(endpoint, [*frames, (200, late)])  # drained after [DONE], never counted
                self.assertTrue(r.success, r.error)
                self.assertEqual((_ms(r.ttft), [_ms(t) for t in r.itl], _ms(r.e2el), _ms(r.stream_closed_s)), want)
                self.assertEqual((clock, r.ttft_rule), (1.2, rules[endpoint]))

    def test_the_row_carries_the_send_and_the_close_on_the_run_clock(self):
        before = time.perf_counter()
        r = send("chat", _Session(_lines(_delta("a"))))
        # The driver's clock starts just before the POST.
        self.assertTrue(before <= r.sent_perf_s <= time.perf_counter())
        # By hand: a run clock with its zero at perf_counter 100.0, a request sent at 101.5 that closed 0.75 s later.
        hand = RequestResult(success=True, ttft=0.2, e2el=0.5, stream_closed_s=0.75, sent_perf_s=101.5)
        times = dict(scheduled_at_s=None, dispatch_started_at_s=1.4, semaphore_acquired_at_s=1.45, completed_at_s=2.3)
        annotate_request_observability(hand, request_index=0, request=None, run_start=100.0, **times)
        row = jsonl_row(hand)
        self.assertEqual((row["sent_at_ms"], row["stream_closed_ms"], row["completed_at_ms"]), (1500.0, 2250.0, 2300.0))
        self.assertNotIn("sent_perf_s", row)

    def test_each_chunk_records_its_delta_characters_and_the_servers_count(self):
        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        finish = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 6}}
        r = send("chat", _Session(_lines(role, _delta("ab"), _delta("c"), _delta("def"), finish, usage)))
        self.assertEqual((list(r.chunk_chars), r.chunk_tokens), ([2, 1, 3], None))
        self.assertEqual(jsonl_row(r)["chunk_chars"], [2, 1, 3])
        # Nor does a count a server puts on its finish chunk.
        r = send("chat", _Session(_lines(_delta("ab"), {**finish, "usage": usage["usage"]})))
        self.assertIsNone(r.chunk_tokens)
        # Reasoning and tool-call arguments count; the tool call's name does not.
        call = {"index": 0, "function": {"name": "bash", "arguments": '{"a": 1}'}}
        r = send("chat", _Session(_lines(_delta(None, reasoning_content="xyz"), _delta(None, tool_calls=[call]))))
        self.assertEqual(list(r.chunk_chars), [3, 8])
        # Under continuous usage the server's cumulative count rides on every chunk; a speculative chunk adds 3. A
        # count on a chunk without output (here a finish after 2 held tokens) goes to the last token event.
        counted = [
            {**c, "usage": {"prompt_tokens": 3, "completion_tokens": k}}
            for c, k in zip([role, _delta("ab"), _delta("cdefg"), finish], [0, 1, 4, 6])
        ]
        session = _Session(_lines(*counted))
        r = send("chat", session, chunk_usage=True)
        self.assertEqual((list(r.chunk_tokens), r.output_tokens), ([1, 6], 6))
        self.assertEqual(session.payload["stream_options"], {"include_usage": True, "continuous_usage_stats": True})

    def test_usage_is_reported_only_with_both_token_counts_and_billed_cached_tokens_reach_the_row(self):
        def usage_of(usage):
            r = send("chat", _Session(_lines(_delta("a"), {"choices": [], "usage": usage})))
            return (r.usage_reported, r.input_tokens, r.output_tokens, jsonl_row(r).get("server_cached_tokens"))

        self.assertEqual(usage_of({"prompt_tokens": 4, "completion_tokens": 1}), (True, 4, 1, None))
        # A block missing a count would otherwise pass the usage gate as zero tokens.
        self.assertEqual(usage_of({"prompt_tokens": 4}), (False, 4, 0, None))
        self.assertEqual(usage_of({"completion_tokens": 1}), (False, 0, 1, None))
        cached = {"prompt_tokens": 4, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 3}}
        self.assertEqual(usage_of(cached), (True, 4, 1, 3))


class TestTpot(unittest.TestCase):
    """One formula, (e2el - ttft) / (output_tokens - 1), whatever the server's chunking."""

    def test_decode_time_per_generated_token(self):
        r = RequestResult(success=True, ttft=0.05, e2el=1.05, itl=[0.01] * 99, output_tokens=100)
        self.assertAlmostEqual(r.tpot, 1.0 / 99)
        # gpt-oss-on-vllm signature: 54 chunks for 269 tokens, one giant gap; mean(itl) would say 57 ms/token.
        r = RequestResult(success=True, ttft=0.25, e2el=3.32, itl=[2.505] + [0.0104] * 53, output_tokens=269)
        self.assertAlmostEqual(r.tpot, (3.32 - 0.25) / 268)
        self.assertIsNone(RequestResult(success=True, ttft=0.1, e2el=0.3, output_tokens=1).tpot)

    def test_none_without_a_first_or_second_token(self):
        self.assertIsNone(RequestResult(success=True, e2el=2.4, output_tokens=201).tpot)
        self.assertIsNone(RequestResult(success=True, ttft=0.1, e2el=0.3, output_tokens=1).tpot)
        self.assertIsNone(RequestResult(success=True, itl=[0.5, 0.01], output_tokens=100).tpot)


class Failures(unittest.TestCase):
    def test_each_failure_is_counted_failed_by_kind_and_keeps_the_timings_it_saw(self):
        for endpoint, token in (("chat", _delta("a")), ("completions", _text("a"))):
            line, done = _lines(token)
            cases = [
                ("http_error", _Session([], status=500, body=b"\xff engine died"), "engine died", False),
                ("server_error", _Session(_lines(token, {"error": {"message": "too long"}})), "too long", True),
                ("incomplete_stream", _Session([line]), "without [DONE]", True),
                ("malformed_stream", _Session([line, b'data: {"choices": [{"text"\n', done]), "did not parse", True),
                ("connection_error", _Session([], error=aiohttp.ServerDisconnectedError()), "disconnected", False),
                ("connection_error", _Session([line, done, aiohttp.ServerDisconnectedError()]), "after SSE", True),
            ]
            for kind, session, message, saw_token in cases:
                with self.subTest(endpoint=endpoint, kind=kind, message=message):
                    r = send(endpoint, session)
                    self.assertEqual((r.success, r.error_kind, r.ttft is not None), (False, kind, saw_token))
                    self.assertIn(message, r.error)
                    summary = aggregate([r], 1.0)
                    self.assertEqual((summary.successful_requests, summary.failed_requests), (0, 1))

    def test_http_errors_and_falsy_fields_fail_the_request(self):
        for endpoint in ("chat", "completions"):
            response = aiohttp.ClientResponseError(mock.Mock(), (), status=502, message="bad proxy response")
            r = send(endpoint, _Session([], error=response))
            self.assertEqual((r.success, r.error_kind), (False, "http_error"))
            for bad in (
                {"usage": False},
                {"usage": {"completion_tokens": False, "prompt_tokens": 1}},
                {"usage": {"completion_tokens": 1, "prompt_tokens": 0.0}},
                {"usage": {"prompt_tokens_details": {"cached_tokens": True}}},
                {"choices": ""},
                {"choices": [{"text": 0}]},
                {"choices": [{"delta": {"content": 0.0}}]},
                {"choices": [{"delta": {"tool_calls": {}}}]},
                {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": False}}]}}]},
            ):
                with self.subTest(endpoint=endpoint, chunk=bad):
                    r = send(endpoint, _Session(_lines(bad)))
                    self.assertEqual((r.success, r.error_kind), (False, "malformed_stream"))

    def test_malformed_stream_stops_reading(self):
        for endpoint in ("chat", "completions"):

            def lines():
                yield b"data: broken\n"
                raise AssertionError("read another block after malformed data")

            r = send(endpoint, _Session(lines()))
            self.assertEqual((r.success, r.error_kind), (False, "malformed_stream"))

    def test_unterminated_data_is_bounded(self):
        for endpoint in ("chat", "completions"):
            clock = [0.0]

            def slow():
                yield b"data: "
                clock[0] = 2.0
                yield b"more"

            async def read():
                driver = HttpDriver(endpoint)
                async with driver.session(1, read_timeout_s=1):
                    return await driver.send_request(_Session(slow()), "u", "m", PROMPT, 4)

            with mock.patch.object(drivers.time, "perf_counter", side_effect=lambda: clock[0]):
                result = asyncio.run(read())
            self.assertEqual(result.error_kind, "timeout")
            with mock.patch.object(drivers, "MAX_SSE_LINE_BYTES", 8):
                oversized = send(endpoint, _Session([b"1234", b"5678", b"9"]))
            self.assertEqual(oversized.error_kind, "malformed_stream")

    def test_usage_trailer_updates_the_last_chunk(self):
        for endpoint, chunk in (("chat", _delta("x")), ("completions", _text("x"))):
            chunk["usage"] = {"prompt_tokens": 2, "completion_tokens": 1}
            trailer = {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3}}
            r = send(endpoint, _Session(_lines(chunk, trailer)), chunk_usage=True)
            self.assertTrue(r.success, r.error)
            self.assertEqual((list(r.chunk_tokens), r.output_tokens, len(r.itl)), ([3], 3, 0))

    def test_a_line_of_another_shape_is_the_servers_fault_and_an_error_past_reading_it_qbenchs(self):
        line, done = _lines(_delta("a"))
        for name, bad in {
            "null": b"data: null\n",
            "usage not an object": b'data: {"choices": [], "usage": 5}\n',
            "content not text": b'data: {"choices": [{"delta": {"content": 7}}]}\n',
            "bytes not UTF-8": b'data: {"choices": [{"delta": {"content": "\xff"}}]}\n',
            "a count over int64": b'data: {"choices": [], "usage": {"completion_tokens": 9223372036854775808}}\n',
            "a count below zero": b'data: {"choices": [], "usage": {"completion_tokens": -1}}\n',
            "prompt tokens below zero": b'data: {"usage": {"prompt_tokens": -3}}\n',
            "cached tokens below zero": b'data: {"usage": {"prompt_tokens_details": {"cached_tokens": -2}}}\n',
        }.items():
            with self.subTest(name):
                r = send("chat", _Session([line, bad, done]))
                self.assertEqual((r.success, r.error_kind, r.ttft is not None), (False, "malformed_stream", True))
        # A well-formed chunk that qbench's own code then fails on aborts the run as a client_error.
        with mock.patch.object(drivers, "_delta_chars", side_effect=TypeError("qbench bug")):
            r = send("chat", _Session(_lines(_delta("a"))))
        self.assertEqual((r.success, r.error_kind, r.error), (False, "client_error", "qbench bug"))
        for name, kw in (("a tool schema", {"tools": [{}]}), ("no prompt", {"messages": []})):
            with self.subTest(name):
                r = send("completions", _Session([]), **kw)
                self.assertEqual((r.success, r.error_kind, r.ttft_rule), (False, "client_error", "first_choices_chunk"))


class StreamEnd(unittest.TestCase):
    """After [DONE] the body is read to HTTP EOF, so the connection can be reused; a tail that never ends fails."""

    def test_an_unfinished_body_after_done_fails(self):
        async def run(endpoint, tail):
            release = asyncio.Event()
            token = _sse(_chunk({"content": "x"}) if endpoint == "chat" else _text("x"))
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

    def test_a_slow_first_token_keeps_the_tail_budget(self):
        async def request(pause_before):
            token, done = _lines(_delta("x"))
            session = _Session([token, done, b": tail\n"], pause_before=pause_before, pause_s=0.1)
            driver = HttpDriver("chat")
            async with driver.session(1, drain_timeout_s=0.02):
                return await driver.send_request(session, "local", "m", PROMPT, 1)

        slow_token = asyncio.run(request(b"data: {"))
        self.assertTrue(slow_token.success, slow_token.error)
        tail = asyncio.run(request(b": tail"))
        self.assertEqual((tail.success, tail.error_kind, tail.ttft is not None), (False, "timeout", True))

    def test_idle_connections_close_before_the_server_closes_them(self):
        # vLLM's keep-alive is 5 s; a client keeping connections longer reuses ones the server already closed.
        async def go():
            async with HttpDriver("chat", url="http://h:8000/v1/chat/completions", model="m").session(8) as http:
                return http.connector._keepalive_timeout

        self.assertEqual(asyncio.run(go()), drivers.IDLE_CONNECTION_S)
        self.assertLess(drivers.IDLE_CONNECTION_S, 5.0)


class SseLines(unittest.TestCase):
    """sse_lines gives exactly the lines aiohttp's line iterator gave, wherever the chunks break, within the supported SSE line size."""

    def lines_of(self, chunks):
        async def collect():
            return [line async for line in drivers.sse_lines(_Resp(chunks))]

        return asyncio.run(collect())

    def test_any_chunking_gives_the_same_lines(self):
        stream = b"".join(_sse(_chunk({"content": "t" * n})) for n in range(1, 40)) + b"data: [DONE]\n\n"
        want = stream.splitlines(keepends=True)
        rng = np.random.default_rng(0)
        for _ in range(200):
            cuts = sorted(rng.choice(np.arange(1, len(stream)), size=int(rng.integers(0, 60)), replace=False))
            self.assertEqual(self.lines_of([stream[a:b] for a, b in zip([0, *cuts], [*cuts, len(stream)])]), want)
        self.assertEqual(self.lines_of([b"data: a\nda", b"ta: b"]), [b"data: a\n", b"data: b"])

    def test_an_event_over_aiohttps_line_limit_and_reasoning_and_tool_call_tokens_are_read(self):
        # vLLM 0.33 sent single events over 512 KB for prompts over 100k tokens; aiohttp's line reader refused them.
        big = {**_chunk({"role": "assistant", "content": ""}), "prompt_token_ids": list(range(200_000))}
        # gpt-oss harmony: reasoning deltas come before the content, and a tool call's arguments stream as tokens.
        call = {"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}
        deltas = [{"reasoning_content": "r"}, {"reasoning": "r"}, call, {"content": "t"}, {}]
        usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4}}
        body = b"".join(_sse(c) for c in [big, *map(_chunk, deltas), usage]) + b"data: [DONE]\n\n"

        async def handler(request):
            return web.Response(body=body, content_type="text/event-stream")

        async def go():
            async with _web_server(handler) as base, aiohttp.ClientSession() as session:
                return await drivers._stream_chat(session, base + "/v1/chat/completions", "m", PROMPT, 16)

        r = asyncio.run(go())
        self.assertTrue(r.success, r.error)
        self.assertEqual((len(r.itl), r.output_tokens), (3, 4))


class ServerSilence(unittest.TestCase):
    """What the stall watchdog reads, and the read timeout that ends one request the server went quiet on."""

    def test_done_restarts_the_silence_interval(self):
        drv, clock, seen = HttpDriver("chat"), [1.0], []

        def finishing():
            yield 1.02, _delta("a")
            clock[0] = 1.04
            seen.append((drv.in_flight, _ms(drv.quiet_s())))  # both generating, nothing heard for 20 ms
            yield 1.05, None
            seen.append((drv.in_flight, _ms(drv.quiet_s())))  # draining: the peer alone, heard at [DONE]
            yield 1.09, {}

        async def go():
            peer = _Session(_lines(_delta("b")), pause_before=b"data: {", pause_s=0.01)
            waiting = asyncio.create_task(drv.send_request(peer, "u", "m", PROMPT, 1))
            await asyncio.sleep(0)  # the peer is sent and waits for its first line
            session = mock.Mock()
            session.post.return_value = helpers.Reply(clock, finishing())
            await drv.send_request(session, "u", "m", PROMPT, 1)
            await waiting

        with mock.patch.object(drivers.time, "perf_counter", side_effect=lambda: clock[0]):
            asyncio.run(go())
        self.assertEqual(seen, [(2, 20.0), (1, 0.0)])

    def test_a_silent_request_times_out_through_pings(self):
        async def go(ping):
            release = asyncio.Event()

            async def stalled(request):
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                await resp.write(_sse(_chunk({"content": "t"})))
                while ping and not release.is_set():  # the engine stopped; its front end still pings
                    await resp.write(b": ping\n\n")
                    await asyncio.sleep(0.05)
                await release.wait()
                return resp

            async with _web_server(stalled) as base:
                drv = HttpDriver("chat", url=base + "/v1/chat/completions", model="m", timeout=30)
                started = time.perf_counter()
                async with drv.session(1, read_timeout_s=0.3):
                    result = await drv.send(Request([], 0, output_length=4, messages=PROMPT))
                took = time.perf_counter() - started
                release.set()
            return result, took

        for ping in (False, True):
            with self.subTest(ping=ping):
                result, took = asyncio.run(go(ping))
                self.assertEqual((result.success, result.error_kind, result.ttft is not None), (False, "timeout", True))
                self.assertLess(took, 5)  # the read timeout, not the 30 s total


class ServerEndpoints(unittest.TestCase):
    def test_version_is_asked_once_on_each_backends_endpoint(self):
        for backend, path in (("vllm", "/version"), ("sglang", "/server_info")):
            with self.subTest(backend):
                drv = HttpDriver("completions", backend, url="http://h:8000/v1/completions", model="m")
                reply = mock.MagicMock()
                reply.__enter__.return_value = io.BytesIO(b'{"version": "0.30.1", "tp_size": 1}')
                with mock.patch.object(drivers.launcher, "urlopen", return_value=reply) as urlopen:
                    self.assertEqual((drv.version, drv.version), ("0.30.1", "0.30.1"))
                urlopen.assert_called_once_with(f"http://h:8000{path}", timeout=10)

    def test_each_backend_resets_through_its_own_endpoint_and_one_without_is_refused(self):
        for backend, path in (("vllm", "/reset_prefix_cache"), ("sglang", "/flush_cache")):
            with self.subTest(backend):
                session = _Session([])
                drv = HttpDriver("chat", backend, url="http://h:1/v1/x")
                drv._http = session
                self.assertEqual(asyncio.run(drv.reset()), f"prefix cache reset via http://h:1{path}")
                self.assertEqual(session.posts[0][0], f"http://h:1{path}")
        with self.assertRaises(PrefixCacheResetError) as refused:
            asyncio.run(HttpDriver("chat", "trtllm").reset(_Session([]), "http://h:1/v1/x"))
        self.assertIn("re-run with --set mode.reset_prefix_cache=false", str(refused.exception))
        with self.assertRaisesRegex(PrefixCacheResetError, "VLLM_SERVER_DEV_MODE=1"):
            asyncio.run(HttpDriver("chat", "vllm").reset(_Session([], status=404), "http://h:1/v1/x"))
        with self.assertRaisesRegex(ConnectionError, "POST http://h:1/reset_prefix_cache"):
            refused_connection = _Session([], error=aiohttp.ClientConnectionError("refused"))
            asyncio.run(HttpDriver("chat", "vllm").reset(refused_connection, "http://h:1/v1/x"))


REFUSED, EMPTIED = (200, b'{"success": false}'), (200, b'{"success": true}')


def reset_on_server(backend, path, *replies, pauses=None):
    """The reset's message or the PrefixCacheResetError it raised, and the query of each POST; the n-th POST on path
    gets replies[n] (status, body), the last one from then on. With pauses, each pause between tries is recorded there
    instead of slept."""
    queries: list = []

    async def answer(request):
        queries.append(dict(request.query))
        status, body = replies[min(len(queries), len(replies)) - 1]
        return web.Response(status=status, body=body)

    async def pause(seconds):
        pauses.append(seconds)

    async def go():
        async with _web_server(answer, path) as base:
            driver = HttpDriver("chat", backend, url=base + "/v1/chat/completions", model="m", timeout=5)
            async with driver.session(1):
                try:
                    return await (driver.reset() if pauses is None else driver.reset(sleep=pause))
                except PrefixCacheResetError as e:
                    return e

    return asyncio.run(go()), queries


class VllmReset(unittest.TestCase):
    def test_the_reset_asks_for_the_connector_tier_and_takes_only_success_true_or_an_empty_body(self):
        # vLLM 0.26 on answers {"success": bool}; before 0.26 an empty 200, which it sends whatever happened.
        for reply, emptied in ((EMPTIED, True), ((200, b""), True), ((200, b"{}"), False), ((200, b"done"), False)):
            with self.subTest(body=reply[1]):
                outcome, queries = reset_on_server("vllm", "/reset_prefix_cache", reply)
                if emptied:
                    self.assertRegex(outcome, r"^prefix cache reset via http://127\.0\.0\.1:\d+/reset_prefix_cache$")
                else:
                    self.assertIsInstance(outcome, PrefixCacheResetError)
                    self.assertIn(f"answered {reply[1]!r}", str(outcome))
                self.assertEqual(queries, [{"reset_external": "true"}])

    def test_a_reset_refused_while_blocks_are_held_is_asked_again_until_it_succeeds_or_the_tries_run_out(self):
        pauses: list = []
        outcome, queries = reset_on_server("vllm", "/reset_prefix_cache", REFUSED, REFUSED, EMPTIED, pauses=pauses)
        self.assertRegex(outcome, r"/reset_prefix_cache on try 3$")
        self.assertEqual((len(queries), pauses), (3, [drivers.RESET_RETRY_S] * 2))
        pauses.clear()
        outcome, queries = reset_on_server("vllm", "/reset_prefix_cache", REFUSED, pauses=pauses)
        self.assertIsInstance(outcome, PrefixCacheResetError)
        self.assertIn(
            f'refused {drivers.RESET_TRIES} times, 1 s apart; last answer: {{"success": false}}', str(outcome)
        )
        self.assertEqual((len(queries), len(pauses)), (drivers.RESET_TRIES, drivers.RESET_TRIES - 1))


class SglangFlush(unittest.TestCase):
    def test_a_flush_refused_while_a_request_runs_is_asked_again_and_a_200_is_the_flush(self):
        # SGLang 0.4.6 on answers 200 only once flushed, 400 while a request runs or waits.
        pauses: list = []
        busy = (400, b"Flush cache failed.\n")
        outcome, queries = reset_on_server("sglang", "/flush_cache", busy, (200, b"Cache flushed.\n"), pauses=pauses)
        self.assertRegex(outcome, r"/flush_cache on try 2$")
        self.assertEqual((queries, pauses), ([{}, {}], [drivers.RESET_RETRY_S]))
        pauses.clear()
        outcome, _ = reset_on_server("sglang", "/flush_cache", busy, pauses=pauses)
        self.assertIn("last answer: HTTP 400: Flush cache failed.", str(outcome))
        self.assertEqual(len(pauses), drivers.RESET_TRIES - 1)


class GridOverHttp(unittest.TestCase):
    def batch(self, drv, ctx, bs, step):
        cell = {"ctx": ctx, "bs": bs, "tp": 1, "step_point": step, "phase": "fit", "attempt": 0}
        return list(drv.run([Request([i] * ctx, ctx, output_length=step) for i in range(bs)], cell=cell)), cell

    def test_rows_share_the_batch_wall_and_the_cache_resets_once_per_cell(self):
        with helpers.serve() as (endpoint, posts):
            drv = HttpDriver("completions", url=endpoint + "/v1/completions", model="m", timeout=9)
            drv.warmup()
            rows, cell = self.batch(drv, 4, 3, 5)
            for ctx, bs, step in ((4, 3, 6), (8, 1, 3)):
                self.batch(drv, ctx, bs, step)
        reset, generate = "/reset_prefix_cache", "/v1/completions"
        self.assertEqual([path for path, _ in posts], [generate, reset, *[generate] * 6, reset, generate])
        for _, b in posts[2:5]:
            self.assertEqual((b["max_tokens"], b["ignore_eos"], b["temperature"], len(b["prompt"])), (5, True, 0.0, 4))
        for r in rows:
            got = (r.success, r.e2el, r.ttft, r.output_tokens, r.input_tokens, r.ttft_basis, r.cell)
            self.assertEqual(got, (True, rows[0].batch_wall_s, None, 5, 4, "batch", cell))

    @staticmethod
    async def spoiled(stream, spoil, *args, **kw):
        return dataclasses.replace(await stream(*args, **kw), **spoil)

    def test_a_short_decode_or_a_reply_without_usage_fails_the_batch(self):
        for spoil, why in (({"output_tokens": 4}, "4 tokens"), ({"usage_reported": False}, "no usage")):
            with self.subTest(why), helpers.serve() as (endpoint, _):
                drv = HttpDriver("completions", url=endpoint + "/v1/completions", model="m", timeout=9)
                drv._stream = functools.partial(self.spoiled, drv._stream, spoil)
                with self.assertRaisesRegex(GridBatchFailed, f"ctx=4 bs=2 step=5: {why}"):
                    self.batch(drv, 4, 2, 5)

    def cell(self, ctx, bs, step, attempt=0):
        return {"ctx": ctx, "bs": bs, "tp": 1, "step_point": step, "phase": "fit", "attempt": attempt}

    def driver(self, endpoint):
        return HttpDriver("completions", url=endpoint + "/v1/completions", model="m", timeout=9)

    def test_rows_have_the_in_process_shape(self):
        with helpers.serve() as (endpoint, _):
            rows, cell = self.batch(self.driver(endpoint), 4, 3, 5)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r.batch_wall_s for r in rows}), 1)
        for r in rows:
            self.assertEqual(
                (r.success, r.e2el, r.ttft, r.ttft_basis, r.cell), (True, r.batch_wall_s, None, "batch", cell)
            )

    def test_step_fit_reads_the_rows_unchanged(self):
        with helpers.serve() as (endpoint, _):
            drv = self.driver(endpoint)
            rows = [r for step in (3, 6, 9) for r in self.batch(drv, 4, 2, step)[0]]
        (step,) = fit_run(rows, 4, 131072, 15.0)
        self.assertEqual((step["ctx"], step["bs"], step["step_points"]), (4, 2, [3, 6, 9]))
        self.assertEqual(step["raw"], [rows[0].batch_wall_s, rows[2].batch_wall_s, rows[4].batch_wall_s])


FAKE = Path(__file__).with_name("fake_bench.py")


def cell_spec(ctx, bs, **env):
    env = {"QW_BENCH_PROMPT": str(ctx), "QW_BATCH": str(bs), "QW_WORLD": "1", **env}
    argv, header = (sys.executable, str(FAKE)), f">>> ctx={ctx} bs={bs} world=1"
    return LaunchSpec(adapter="quettaserve", bench_argv=argv, cwd=".", env=env, ok_pattern=r"^LOOP ", log_header=header)


def as_points(rows):
    cells = [(r["cell"]["ctx"], r["cell"]["bs"], r["cell"]["tp"]) for r in rows]
    return {cell: (r["measured_ms_per_step"], r["group"], r["kv"]) for cell, r in zip(cells, rows)}


class CellLoop(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "bench.log"

    def test_two_cells_log_and_rows(self):
        rows = list(BenchDriver(self.log).run([(1024, 1, cell_spec(1024, 1)), (1024, 16, cell_spec(1024, 16))]))
        point = (3.5, "decode_loop", "fp16")
        self.assertEqual(as_points(rows), {(1024, 1, 1): point, (1024, 16, 1): point})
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

    def test_a_missing_result_line_fails_after_every_cell_and_a_nonzero_exit_at_once(self):
        for env, message, rest_ran in (
            ({"FAKE_BENCH_SILENT": "1"}, r"1 cell\(s\) failed", True),
            ({"FAKE_BENCH_EXIT": "3"}, "exited 3", False),
        ):
            with self.subTest(env):
                with self.assertRaisesRegex(BenchFailed, message):
                    list(BenchDriver(self.log).run([(1, 1, cell_spec(1, 1, **env)), (2, 1, cell_spec(2, 1))]))
                self.assertEqual("LOOP ctx=2 bs=1" in self.log.read_text(), rest_ran)

    def test_a_bench_that_goes_silent_fails_its_cell(self):
        # The silence limit is hardware.ready_timeout_s, as long as a server may take to come up.
        spec = dataclasses.replace(cell_spec(1, 1, FAKE_BENCH_SILENT="1", FAKE_BENCH_SLEEP="60"), ready_timeout_s=0.5)
        began = time.monotonic()
        with self.assertRaisesRegex(BenchFailed, "printed nothing for 0.5 s"):
            list(BenchDriver(self.log).run([(1, 1, spec)]))
        self.assertLess(time.monotonic() - began, 10)  # the silence limit, not the 60 s hang

    def test_a_finished_cell_leaves_no_bench_child(self):
        """A bench that exits on its own can leave a child (cargo's) holding the GPUs."""
        pid_file = self.log.with_name("child.pid")
        rows = list(BenchDriver(self.log).run([(1, 1, cell_spec(1, 1, FAKE_BENCH_CHILD=str(pid_file)))]))
        self.assertEqual(len(rows), 1)
        stat = Path(f"/proc/{int(pid_file.read_text())}/stat")
        deadline = time.monotonic() + 5
        # A zombie waiting for its reaper counts as gone.
        while stat.exists() and stat.read_text().split(") ")[1][0] != "Z" and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(stat.exists() and stat.read_text().split(") ")[1][0] != "Z")

    def test_missing_result_line_fails_after_all_cells(self):
        with self.assertRaisesRegex(BenchFailed, r"1 cell\(s\) failed"):
            list(BenchDriver(self.log).run([(1, 1, cell_spec(1, 1, FAKE_BENCH_SILENT="1")), (2, 1, cell_spec(2, 1))]))
        text = self.log.read_text()
        self.assertIn("FAIL ctx=1 bs=1 (no bench result line", text)
        self.assertIn("LOOP ctx=2 bs=1", text)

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
        self.assertEqual(proc.args, cell_spec(1, 1).bench_argv)  # its env goes in its environment, not on argv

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


def files_digest(*paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return "sha256:" + h.hexdigest()


class LocalCheckpoint(unittest.TestCase):
    """The scored checkpoint's identity, withheld whenever its files could load other weights than the ones hashed."""

    def checkpoint(self, tmp):
        model = Path(tmp)
        (model / "config.json").write_text("{}")
        helpers.write_safetensors(model / checkpoint.FLAT, "w")
        return model

    def test_foreign_weight_files_withhold_the_identity(self):
        for named, path, text in (
            ("auto_map", "config.json", '{"text_config": {"auto_map": {"AutoConfig": "custom.C"}}}'),
            ("transformers_weights", "config.json", '{"transformers_weights": "other.safetensors"}'),
            ("other.safetensors", "other.safetensors", ""),
            ("consolidated.safetensors", "consolidated.safetensors", ""),
            ("vision/transformer/model.safetensors", "vision/transformer/model.safetensors", ""),
            (".cache/huggingface/other.pt", ".cache/huggingface/other.pt", ""),
            ("model.safetensors", checkpoint.INDEX, '{"weight_map": {"w": "one.safetensors"}}'),
        ):
            with self.subTest(named), tempfile.TemporaryDirectory() as tmp:
                model = self.checkpoint(tmp)
                (model / path).parent.mkdir(parents=True, exist_ok=True)
                (model / path).write_text(text)
                identity, why = checkpoint.scored_checkpoint(model, None)
                self.assertIsNone(identity)
                self.assertIn(named, why)

    def test_the_identity_hashes_only_loaded_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self.checkpoint(tmp)
            (model / "modeling_example.py").write_text("example = 1")
            for ignored in (".cache/huggingface/download/model.safetensors.metadata", "original/model.safetensors"):
                (model / ignored).parent.mkdir(parents=True)
                (model / ignored).touch()
            loaded = (model / name for name in ("config.json", "modeling_example.py", checkpoint.FLAT))
            self.assertEqual(checkpoint.scored_checkpoint(model, None), (files_digest(*loaded), None))

    def test_kimi_identity_needs_the_reviewed_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.checkpoint(tmp)
            config = {"model_type": "kimi_k3", "auto_map": checkpoint.KIMI_LOADERS["kimi_k3"]}
            config["text_config"] = {"model_type": "kimi_linear", "auto_map": checkpoint.KIMI_LOADERS["kimi_linear"]}
            (root / "config.json").write_text(json.dumps(config))
            (root / "tiktoken.model").touch()
            quant = root / "hf_quant_config.json"
            quant.write_text('{"quant_algo":"FP8"}')
            hashes = {}
            for name in checkpoint.KIMI_CODE:
                (root / name).write_bytes(name.encode())
                hashes[name] = hashlib.sha256(name.encode()).hexdigest()
            with mock.patch.object(checkpoint, "KIMI_CODE", hashes):
                identity, why = checkpoint.scored_checkpoint(root, None)
                self.assertIsNone(why)
                self.assertEqual(identity, checkpoint.local_checkpoint(root))
                quant.write_text('{"quant_algo":"FP4"}')
                self.assertNotEqual(checkpoint.scored_checkpoint(root, None)[0], identity)
                for name in hashes:
                    with self.subTest(name):
                        (root / name).write_bytes(b"altered")
                        identity, why = checkpoint.scored_checkpoint(root, None)
                        self.assertIsNone(identity)
                        self.assertIn(name, why)
                        (root / name).write_bytes(name.encode())

    def test_a_cached_digest_expires_on_rewrite(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, XDG_CACHE_HOME=tmp),
            mock.patch.object(checkpoint, "RACY_NS", 50_000_000),
            mock.patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened,
        ):
            weights = Path(tmp, "shard")
            weights.write_bytes(b"a" * checkpoint.CACHE_MIN_BYTES)
            stat = weights.stat()
            opened.reset_mock()
            digest = checkpoint.file_digests(weights)
            checkpoint.file_digests(weights)
            self.assertEqual(sum(args[0] == weights for args, kwargs in opened.call_args_list), 2)
            time.sleep(0.06)
            checkpoint.file_digests(weights)
            opened.reset_mock()
            self.assertEqual(checkpoint.file_digests(weights), digest)
            self.assertFalse(any(args[0] == weights for args, kwargs in opened.call_args_list))
            weights.write_bytes(b"b" * stat.st_size)
            os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertNotEqual(checkpoint.file_digests(weights), digest)

    def test_a_layer_cut_hashes_only_its_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            config, index, first, second = (
                model / n for n in ("config.json", checkpoint.INDEX, "w-1.safetensors", "w-2.safetensors")
            )
            config.write_text("{}")
            index.write_text(
                json.dumps({"weight_map": {"model.layers.0.w": first.name, "model.layers.1.v": second.name}})
            )
            helpers.write_safetensors(first, "model.layers.0.w")
            cut = files_digest(config, index, first)
            self.assertEqual(checkpoint.scored_checkpoint(model, 1), (cut, None))
            self.assertIsNone(checkpoint.scored_checkpoint(model, None)[0])
            self.assertEqual(checkpoint.local_checkpoint(model, 1), cut)
            helpers.write_safetensors(second, "model.layers.1.v")
            self.assertEqual(checkpoint.scored_checkpoint(model, 1), (cut, None))
            for named, tensors in (
                ("moved", ("model.layers.1.v", "model.layers.0.w")),
                ("empty", ()),
                ("unlisted", ("x",)),
            ):
                with self.subTest(named):
                    helpers.write_safetensors(second, *tensors)
                    identity, why = checkpoint.scored_checkpoint(model, 1)
                    self.assertIsNone(identity)
                    self.assertIn(second.name, why)
            second.write_bytes(b"bad")
            self.assertIsNone(checkpoint.scored_checkpoint(model, None)[0])


KWARGS = {"model": "m", "tensor_parallel_size": 2}
CELL = {"ctx": 8, "bs": 3, "tp": 1, "step_point": 5, "phase": "fit", "attempt": 0}
LOGITS_CELL = {"ctx": 5, "bs": 2, "tp": 1, "step_point": None, "phase": "logits", "attempt": None}
PROMPTS = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3]]


def requests():
    return [Request(ids, len(ids)) for ids in PROMPTS]


class InProcess(unittest.TestCase):
    def test_llm_is_built_once_with_the_kwargs_under_the_spec_env(self):
        seen = []
        env = {"VLLM_SERVER_DEV_MODE": "1"}
        with compare_path(stubs=True), mock.patch.dict(os.environ, {"VLLM_SERVER_DEV_MODE": "0"}, clear=True):
            vllm = fresh_import("vllm")
            vllm.reset()
            real = vllm.LLM

            def llm(**kw):
                seen.append(os.environ["VLLM_SERVER_DEV_MODE"])
                return real(**kw)

            with mock.patch.object(vllm, "LLM", llm):
                driver = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs=KWARGS, env=env))
                self.assertEqual(vllm.CALLS, [])
                self.assertIs(driver.llm(), driver.llm())
            self.assertEqual((vllm.CALLS, seen), ([("LLM", KWARGS)], ["1"]))

    def test_a_grid_batch_is_one_generate_whose_wall_every_row_shares(self):
        with compare_path(stubs=True):
            vllm = fresh_import("vllm")
            vllm.reset()
            vllm.generate_seconds = lambda prompt_len, batch, max_tokens, call_no: 0.25
            driver = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs=KWARGS))
            with mock.patch.object(drivers, "time", SimpleNamespace(perf_counter=vllm.CLOCK.perf_counter)):
                driver.warmup()
                rows = list(driver.run([Request([7] * 8, 8, output_length=5) for _ in range(3)], cell=CELL))
            self.assertEqual(vllm.CLOCK.generate_calls, 2)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertEqual((r.e2el, r.batch_wall_s, r.ttft, r.ttft_basis, r.cell), (0.25, 0.25, None, "batch", CELL))
            self.assertEqual((r.input_tokens, r.output_tokens, r.generated_token_ids), (8, 5, [0, 1, 2, 3, 4]))
        self.assertIsNot(rows[0].cell, CELL)

    def test_the_score_plan_is_frozen_first(self):
        def repeat(requests, **kwargs):
            requests[1].prompt_token_ids = requests[0].prompt_token_ids
            return [RequestResult(success=True), RequestResult(success=True)]

        writer, record = mock.Mock(), {}
        serve.score(mock.Mock(run=repeat), writer, PROMPTS, LOGITS_CELL, record)
        first, second = record["score_plan"]["5x2"]
        self.assertNotEqual(first, second)
        self.assertEqual([c.args[0].sent_digest for c in writer.append.call_args_list], [first, first])


class Halves(unittest.TestCase):
    def test_reference_records_matmul_policy_and_near_ties(self):
        with compare_path(stubs=True):
            torch = fresh_import("torch")
            fresh_import("transformers")
            driver = ReferenceDriver(LaunchSpec(adapter="reference", engine_kwargs={"model": "/w", "dtype": "float32"}))
            for backend, expected in (
                (SimpleNamespace(fp32_precision="tf32"), "tf32"),
                (SimpleNamespace(fp32_precision="none", allow_tf32=False), "ieee"),
            ):
                with self.subTest(backend=backend), mock.patch.object(torch.backends.cuda, "matmul", backend):
                    rows = list(driver.run(requests(), cell=LOGITS_CELL))
                    self.assertTrue(all(row.logits["cuda_matmul_precision"] == expected for row in rows))
            with mock.patch.object(torch, "toy_logits", return_value=[[10.0, 9.95, -20.0, 9.91]] * 2):
                self.assertEqual(driver.score([0, 1])["near_tie_tokens"], {"0": [0, 1, 3]})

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

    def test_vllm_and_reference_summaries_line_up(self):
        with compare_path(stubs=True):
            vllm, transformers, torch = (fresh_import(name) for name in ("vllm", "transformers", "torch"))
            vllm.reset()
            transformers.CALLS.clear()
            in_process = InProcessDriver(LaunchSpec(adapter="vllm", engine_kwargs={"model": "m"}))
            with mock.patch.object(vllm.LLM, "generate", autospec=True, side_effect=vllm.LLM.generate) as generate:
                ours = list(in_process.run(requests(), cell=LOGITS_CELL, return_outputs="logits"))
            (_, prompts, params), kwargs = generate.call_args
            self.assertEqual(params.kwargs, {"temperature": 0, "max_tokens": 1, "prompt_logprobs": 2})
            self.assertEqual((prompts, kwargs), ([{"prompt_token_ids": ids} for ids in PROMPTS], {"use_tqdm": False}))
            spec = LaunchSpec(adapter="reference", engine_kwargs={"model": "/w", "dtype": "bfloat16"})
            ref = list(ReferenceDriver(spec).run(requests(), cell=LOGITS_CELL))
            kw = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
            load = ("AutoModelForCausalLM.from_pretrained", "/w", kw)
            self.assertEqual(transformers.CALLS, [load, ("to", "cuda:0"), ("eval",)])
        for o, r, ids in zip(ours, ref, PROMPTS):
            self.assertEqual((o.cell, o.logits["argmax"]), (LOGITS_CELL, [t + 1 for t in ids[:-1]]))
            self.assertEqual(r.logits["argmax"], o.logits["argmax"])
            for key in ("logprob", "top2_gap"):
                np.testing.assert_allclose(o.logits[key], r.logits[key], rtol=0, atol=1e-12)
        ours_rows, ref_rows = ([{"cell": LOGITS_CELL, "logits": x.logits} for x in rows] for rows in (ours, ref))
        summary = compare.logit(ours_rows, ref_rows)[-1]
        self.assertEqual((summary["positions"], summary["argmax_agree"], summary["verdict"]), (8, 8, "PASS"))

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


class DriverChoice(unittest.TestCase):
    def test_a_grid_run_with_returns_is_in_process_and_a_serve_run_talks_to_the_launched_server(self):
        pinned = ["allow_unverified=true", "hardware.backend=cpu", "hardware.link_profile=nvlink", "engine.model=/w"]
        llama = REPO / "configs" / "runs" / "llama.yaml"
        (cfg,) = loader.load(llama, [*pinned, "mode.return_outputs=text"], env={})
        self.assertFalse(vllm_adapter.ADAPTER.needs_server(cfg))
        spec = vllm_adapter.ADAPTER.translate(cfg)
        self.assertIsInstance(vllm_adapter.ADAPTER.driver(spec, launcher.NoServer(Path("/r"))), InProcessDriver)
        (cfg,) = loader.load(llama, [*pinned, "mode.grid=null", "mode.timeout=7"], env={})
        self.assertTrue(vllm_adapter.ADAPTER.needs_server(cfg))
        handle = launcher.NoServer(Path("/r"), endpoint="http://127.0.0.1:8000")
        driver = vllm_adapter.ADAPTER.driver(vllm_adapter.ADAPTER.translate(cfg), handle)
        self.assertIsInstance(driver, HttpDriver)
        self.assertEqual((driver.url, driver.model, driver.timeout), ("http://127.0.0.1:8000/v1/completions", "/w", 7))

    def test_the_reference_takes_a_pinned_revision(self):
        sets = ("engine.name=reference", "engine.model=m", "engine.dtype=bfloat16", f"engine.revision={'a1' * 20}")
        drivers.REFERENCE.translate(config("llama", *sets, "mode.grid=smoke"))


send_request = HttpDriver("chat", "openai").send_request


def _chat_sse(chunks: list[dict]) -> list[bytes]:
    lines = [b"data: " + json.dumps(c).encode() + b"\n" for c in chunks]
    return lines + [b"data: [DONE]\n"]


class _ChatResp:
    def __init__(self, lines, status=200, pause_before=None, pause_s=0.0):
        self.status = status
        self.content = self._Lines(lines, pause_before, pause_s)

    class _Lines:
        """A stream that stalls before a given line, like a slow tail."""

        def __init__(self, lines, pause_before=None, pause_s=0.0):
            self._lines, self._pause_before, self._pause_s = lines, pause_before, pause_s

        def __aiter__(self):
            async def gen():
                for line in self._lines:
                    if self._pause_before and line.startswith(self._pause_before):
                        await asyncio.sleep(self._pause_s)
                    yield line

            return gen()

    async def text(self):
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


def alive(pid):
    """A zombie waiting for its reaper counts as gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except (OSError, IndexError):
        return False


RUNS = REPO / "configs" / "runs"


PINNED = ["allow_unverified=true", "hardware.backend=cpu", "hardware.link_profile=nvlink"]


def config(name, *sets):
    (cfg,) = loader.load(RUNS / f"{name}.yaml", [*PINNED, *sets], env={})
    return cfg


class TtftRules(unittest.TestCase):
    def test_completions_rejects_capture_text_as_before(self):
        with self.assertRaises(TypeError):
            send("completions", [], capture_text=True)


class Reset(unittest.TestCase):
    def test_a_bad_url_is_not_a_reset_error(self):
        with self.assertRaisesRegex(ValueError, "'nowhere'"):
            asyncio.run(HttpDriver("chat", "vllm").reset(_Session([]), "nowhere"))


class BoundDriver(unittest.TestCase):
    def driver(self, endpoint="completions", chunks=({"choices": [{"text": "a"}]},)):
        drv = HttpDriver(
            endpoint, "vllm-completions", url="http://h:8000/v1/completions", model="m", api_key="k", timeout=9
        )
        self.stub = _Session(_lines(*chunks))

        @asynccontextmanager
        async def session(concurrency, open_loop=False):
            drv._http = self.stub
            yield self.stub

        return drv, session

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


class FailureKindTests(unittest.TestCase):
    def test_a_dropped_connection_is_a_connection_error_not_a_client_error(self):
        class Dropping(_ChatSession):
            def post(self, url, headers=None, json=None):
                raise aiohttp.ServerDisconnectedError()

        r = _run(Dropping([]))
        self.assertEqual((r.success, r.error_kind), (False, "connection_error"))
        self.assertEqual(drivers.failure_kind(ConnectionResetError()), "connection_error")
        self.assertEqual(drivers.failure_kind(ValueError("bad payload")), "client_error")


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
        usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
        r = send("chat", _Session(_lines(_delta("a"), _delta("b"), usage)), max_tokens=2)
        self.assertTrue(r.success)
        self.assertIsNotNone(r.stream_closed_s)
        self.assertEqual(jsonl_row(r)["stream_closed_s"], r.stream_closed_s)

    def test_a_streamed_result_keeps_its_chunk_series_in_arrays_gc_does_not_walk(self):
        # An array is a tracked object, but gc visits only its type, not an item; a list is walked item by item.
        self.assertEqual(len(gc.get_referents([0.1, 0.2])), 2)
        chat = [
            {"choices": [{"delta": {"content": c}}], "usage": {"completion_tokens": n}}
            for c, n in (("ab", 1), ("c", 3), ("d", 4))
        ]
        text = [{"choices": [{"text": c}], "usage": {"completion_tokens": n}} for c, n in (("ab", 1), ("c", 2))]
        for endpoint, chunks in (("chat", chat), ("completions", text)):
            kw = {"prompt_token_ids": [1, 2]} if endpoint == "completions" else {}
            r = send(endpoint, _Session(_lines(*chunks)), chunk_usage=True, **kw)
            self.assertEqual(len(r.itl), len(chunks) - 1)
            for series in (r.itl, r.chunk_chars, r.chunk_tokens):
                self.assertLessEqual(len(gc.get_referents(series)), 1, (endpoint, series))
        self.assertEqual((list(r.chunk_chars), list(r.chunk_tokens)), ([2, 1], [1, 2]))
        self.assertLessEqual(len(gc.get_referents(RequestResult(success=False).itl)), 1)

    def test_a_stream_that_ends_without_done_is_an_incomplete_failure_with_its_timings(self):
        r = send("chat", _Session(_lines(_delta("a"), _delta("b"))[:-1]), max_tokens=2)
        self.assertEqual((r.success, r.error_kind), (False, "incomplete_stream"))
        self.assertIn("without [DONE]", r.error)
        self.assertIsNotNone(r.ttft)
        self.assertEqual(len(r.itl), 1)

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
    def test_billed_cached_tokens_come_from_usage_and_reach_the_row(self):
        usage = {"prompt_tokens": 4, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 3}}
        r = send("chat", _Session(_lines(_delta("a"), {"choices": [{"delta": {}}], "usage": usage})))
        self.assertEqual(r.server_cached_tokens, 3)
        self.assertEqual(jsonl_row(r)["server_cached_tokens"], 3)
        plain = send("chat", _Session(_lines(_delta("a"))))
        self.assertIsNone(plain.server_cached_tokens)
        self.assertNotIn("server_cached_tokens", jsonl_row(plain))

    def test_a_usage_block_counts_as_reported_only_with_both_token_counts(self):
        def usage_of(usage):
            r = send("chat", _Session(_lines(_delta("a"), {"choices": [{"delta": {}}], "usage": usage})))
            return r.usage_reported, r.input_tokens, r.output_tokens

        self.assertEqual(usage_of({"prompt_tokens": 4, "completion_tokens": 1}), (True, 4, 1))
        # A block missing a count would otherwise pass the usage gate as zero tokens.
        self.assertEqual(usage_of({"prompt_tokens": 4}), (False, 4, 0))
        self.assertEqual(usage_of({"completion_tokens": 1}), (False, 0, 1))
        self.assertEqual(usage_of({"prompt_tokens": 4, "completion_tokens": None}), (False, 4, 0))

    def test_empty_reply_is_not_an_error(self):
        r = send("chat", _Session(_lines(_delta(None, tool_calls=[{"index": 0}]))), capture_text=True)
        self.assertTrue(r.success, msg=r.error)
        self.assertEqual(r.generated_text, "")

    def test_non_200_is_a_failure_with_the_status_in_it(self):
        r = send("chat", _Session([], status=503))
        self.assertFalse(r.success)
        self.assertIn("503", str(r.error))


class Builders(unittest.TestCase):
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


def test_observed_prompt_count():
    known = 986
    for endpoint, chunk in (("chat", _delta("x")), ("completions", _text("x"))):
        for value in (None, -1, False, "x", ...):
            later = {} if value is ... else {"prompt_tokens": value}
            valid = value is ... or value is None
            response = _Session(
                _lines(chunk, {"usage": {"prompt_tokens": 949}}, {"usage": {"prompt_tokens": known}}, {"usage": later})
            )
            row = send(endpoint, response)
            assert row.success == valid
            assert row.observed_prompt_tokens == (known if valid else None)
        for response, count in (
            (_Session(_lines(chunk, {"usage": {"prompt_tokens": 0}})), 0),
            (_Session(_lines(chunk)), None),
            (_Session([], status=413), None),
            (_Session([], error=ConnectionRefusedError()), None),
        ):
            assert send(endpoint, response).observed_prompt_tokens == count
        redirect = _Resp(_lines(chunk, {"usage": {"prompt_tokens": known}}))
        redirect.history = ("earlier",)
        assert send(endpoint, mock.Mock(post=lambda *a, **k: redirect)).observed_prompt_tokens is None
