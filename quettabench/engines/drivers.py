"""Drivers that deliver a Trace's requests to an engine."""

import asyncio
import contextlib
import functools
import http.client
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from array import array
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from quettabench import compare
from quettabench.config import env_map
from quettabench.config.schema import OTHER_ACCELERATORS, ConfigError
from quettabench.engines import launcher
from quettabench.engines.base import EngineAdapter, LaunchSpec, register
from quettabench.metrics.summary import NO_COUNT, RequestResult, spec_decode_counts
from quettabench.profiling import engine_side
from quettabench.workloads.base import Request
from quettabench.workloads.grid import distinct_ids


class Driver(ABC):
    @abstractmethod
    def run(self, *args, **kwargs):
        """Yield one RequestResult per request."""


def _headers(api_key, extra_headers, request_id):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update(extra_headers)
    if request_id:
        headers["X-Request-Id"] = request_id
    return headers


# Neutral values of the sampling fields a model's generation_config may set, which both vLLM and SGLang apply as the
# request defaults; temperature, seed and lengths are the run's own.
PINNED_SAMPLING = {"top_p": 1.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}


def _payload(
    model,
    prompt,
    max_tokens,
    temperature,
    ignore_eos,
    request_id,
    seed,
    min_tokens,
    tools=None,
    cache_salt=None,
    chunk_usage=False,
    pin_sampling=False,
):
    """The request body: model, prompt, max_tokens, temperature and a stream that ends with usage, plus each option
    set (chunk_usage adds stream_options.continuous_usage_stats, pin_sampling PINNED_SAMPLING)."""
    payload = {
        "model": model,
        **prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True, **({"continuous_usage_stats": True} if chunk_usage else {})},
    }
    if tools:
        payload["tools"] = tools
    if cache_salt:
        payload["cache_salt"] = cache_salt
    if ignore_eos:
        payload["ignore_eos"] = True
    if request_id:
        payload["request_id"] = request_id
    if seed is not None:
        payload["seed"] = seed
    if min_tokens > 0:
        payload["min_tokens"] = min_tokens
    if pin_sampling:
        payload.update(PINNED_SAMPLING)
    return payload


def _read_usage(usage: dict) -> tuple[int, int, int | None, bool]:
    """Read token counts from a usage block; a block missing either count is unreported, not zero."""
    reported = all(type(usage.get(k)) is int for k in ("prompt_tokens", "completion_tokens"))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0, cached, reported


def _prompt_count(usage, previous):
    count = usage.get("prompt_tokens")
    return count if type(count) is int and count >= 0 else previous


def _observe_close(future):
    # A pooled connection may fail after this response returned. Observe the shared future exactly once.
    if not future.cancelled():
        future.exception()


async def drain_response(response, timeout_s):
    """Consume the HTTP body. Losing the connection before HTTP EOF fails even if its body reader never wakes."""
    content = response.content

    async def consume():
        async for _ in content.iter_any():
            pass

    connection = getattr(response, "connection", None)
    if connection is None or content.is_eof():  # Already released or fully buffered; no transport to watch.
        return await asyncio.wait_for(consume(), timeout_s)
    closed = getattr(connection.protocol, "closed", None)
    if closed is not None:
        closed.remove_done_callback(_observe_close)
        closed.add_done_callback(_observe_close)
    reader = asyncio.create_task(consume())
    loop = asyncio.get_running_loop()
    deadline = None if timeout_s is None else loop.time() + timeout_s
    try:
        while not reader.done():
            if connection.closed:
                if content.is_eof():
                    break
                if (error := content.exception()) is not None:
                    raise error
                raise aiohttp.ClientPayloadError("connection closed before HTTP EOF")
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                raise asyncio.TimeoutError
            if closed is None:
                # Older aiohttp has no close notification. Recheck only while an unfinished tail is waiting.
                remaining = 0.1 if remaining is None else min(0.1, remaining)
            await asyncio.wait(
                (reader, closed) if closed is not None else (reader,),
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
        await reader
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


async def _finish_response(response, done, bad_line, read_timeout_s, drain) -> tuple[str, str] | None:
    """Check the SSE end marker, then consume the HTTP body so the connection can be reused."""
    if bad_line is not None:
        return f"a stream line did not parse as a chunk: {bad_line[:80]!r}", "malformed_stream"
    if not done:
        return "stream ended without [DONE]; the reply is incomplete", "incomplete_stream"
    try:
        await drain(response, read_timeout_s)
    except asyncio.TimeoutError:
        return "timed out waiting for HTTP EOF after SSE [DONE]", "timeout"
    except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, ConnectionError) as exc:
        return f"incomplete HTTP body after SSE [DONE]: {exc}", "connection_error"
    return None


def _chunk_fields(chars: array, tokens: array) -> dict:
    """Per-chunk record used to count tokens by arrival."""
    return {"chunk_chars": chars, "chunk_tokens": tokens if any(t != NO_COUNT for t in tokens) else None}


def _chunk_count(chunk: dict) -> int:
    """The server's token count on one chunk, for counting tokens by arrival; NO_COUNT when it sent none."""
    count = (chunk.get("usage") or {}).get("completion_tokens")
    return count if type(count) is int else NO_COUNT


def _delta_chars(delta: dict) -> int:
    """Characters a chat delta carries: content, reasoning and tool-call arguments."""
    n = len(delta.get("content") or "") + len(delta.get("reasoning_content") or delta.get("reasoning") or "")
    for call in delta.get("tool_calls") or ():
        n += len(((call or {}).get("function") or {}).get("arguments") or "")
    return n


def has_streamed_output(choice: dict) -> bool:
    """vLLM v0.34.0's chat token rule (benchmarks/lib/endpoint_request_func.py:398-413): a delta with content,
    reasoning, reasoning_content, tool_calls or function_call is output, and so is content "" without a role (a token
    that decodes to no text); the opening role chunk and an empty finish delta are not."""
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return False
    if (
        delta.get("content")
        or delta.get("reasoning")
        or delta.get("reasoning_content")
        or delta.get("tool_calls")
        or delta.get("function_call")
    ):
        return True
    return delta.get("content") == "" and "role" not in delta


# vLLM emits events above aiohttp's 512 KiB line limit for long prompts. Cap a single event so an
# unterminated stream cannot accumulate an unbounded line while other requests remain healthy.
MAX_SSE_LINE_BYTES = 64 * 1024 * 1024


class OversizedSSELine(ValueError):
    """One event exceeded the supported SSE line size."""


async def sse_lines(content, deadline=None):
    """Yield complete SSE lines. An optional deadline reads the current last valid event's read deadline."""
    pending = bytearray()
    async for chunk in content.iter_any():
        if deadline is not None and time.perf_counter() > deadline():
            raise asyncio.TimeoutError
        start = 0
        while start < len(chunk):
            end = chunk.find(b"\n", start)
            stop = len(chunk) if end < 0 else end + 1
            if len(pending) + stop - start > MAX_SSE_LINE_BYTES:
                raise OversizedSSELine(f"SSE line exceeds {MAX_SSE_LINE_BYTES} bytes")
            if end < 0 or pending:
                pending.extend(chunk[start:stop])
                if end >= 0:
                    yield bytes(pending)
                    pending.clear()
            else:
                yield chunk[start:stop]
            start = stop
    if pending:
        yield bytes(pending)


# vLLM closes a connection idle for VLLM_HTTP_TIMEOUT_KEEP_ALIVE, 5 s by default; aiohttp keeps one 15 s. Reusing a
# connection the server closed fails the request about 1 ms after it is sent ("Server disconnected").
IDLE_CONNECTION_S = 4.0


# A chunk's token count lands in an int64 series (array "q").
INT64 = range(-(2**63), 2**63)


def _field(obj: dict, key: str, kind: type):
    """obj[key], or kind() when it is absent or null, as the stream loops read it unset; ValueError when it is
    set to another type."""
    value = obj.get(key)
    if value is not None and type(value) is not kind:
        raise ValueError(f"{key} is {type(value).__name__}, not {kind.__name__}")
    return value or kind()


def stream_chunk(data: str) -> dict:
    """A data line's chunk, ValueError unless every field the stream loops read from it has the type they read it
    as: the line is the server's, so it fails its request malformed_stream, and an error past this check is qbench's
    own (client_error). It runs on every chunk, so the common fields are checked inline: measured at 0.4 to 0.6 us a
    chunk beyond json.loads on a Xeon E3-1270 v6."""
    chunk = json.loads(data)
    if not isinstance(chunk, dict):
        raise ValueError("not a JSON object")
    if (usage := chunk.get("usage")) is not None:
        if not isinstance(usage, dict):
            raise ValueError("usage is not an object")
        if _field(usage, "prompt_tokens", int) < 0:
            raise ValueError("prompt_tokens is negative")
        if (completion := _field(usage, "completion_tokens", int)) < 0 or completion not in INT64:
            raise ValueError("completion_tokens is negative or does not fit an int64")
        if _field(_field(usage, "prompt_tokens_details", dict), "cached_tokens", int) < 0:
            raise ValueError("cached_tokens is negative")
    choices = chunk.get("choices")
    if choices is None or choices == []:
        return chunk
    if not isinstance(choices, list) or not isinstance(choices[0], dict):
        raise ValueError("choices is not a list of objects")
    choice = choices[0]
    if (text := choice.get("text")) is not None and not isinstance(text, str):
        raise ValueError("text is not a string")
    if (delta := choice.get("delta")) is not None:
        if not isinstance(delta, dict):
            raise ValueError("delta is not an object")
        for key in ("content", "reasoning", "reasoning_content"):
            if (value := delta.get(key)) is not None and not isinstance(value, str):
                raise ValueError(f"{key} is not a string")
        if (calls := delta.get("tool_calls")) is not None:
            if not isinstance(calls, list):
                raise ValueError("tool_calls is not a list")
            for call in calls:
                if not isinstance(call, dict):
                    raise ValueError("a tool call is not an object")
                _field(_field(call, "function", dict), "arguments", str)
    return chunk


def failure_kind(e: BaseException) -> str:
    """Classify framing, HTTP and connection failures separately from client bugs."""
    if isinstance(e, OversizedSSELine):
        return "malformed_stream"
    if isinstance(e, aiohttp.ClientResponseError):
        return "http_error"
    if isinstance(e, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, ConnectionError)):
        return "connection_error"
    return "client_error"


async def _stream_chat(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: list,
    max_tokens: int,
    temperature: float = 0.0,
    api_key: str = "test",
    extra_headers: dict | None = None,
    ignore_eos: bool = False,
    request_id: str | None = None,
    seed: int | None = None,
    min_tokens: int = 0,
    capture_text: bool = False,
    tools: list | None = None,
    cache_salt: str | None = None,
    chunk_usage: bool = False,
    pin_sampling: bool = False,
    heard: Callable[[float], None] | None = None,
    read_timeout_s: float | None = None,
    drain=drain_response,
) -> RequestResult:
    """A chunk whose delta carries output (has_streamed_output) is a token event; each records its delta characters
    and, under chunk_usage, the server's cumulative completion_tokens. heard gets the arrival time of every parsed
    line, and a request with no parsed line for read_timeout_s fails as a timeout."""
    headers = _headers(api_key, extra_headers, request_id)
    payload = _payload(
        model,
        {"messages": messages},
        max_tokens,
        temperature,
        ignore_eos,
        request_id,
        seed,
        min_tokens,
        tools,
        cache_salt,
        chunk_usage,
        pin_sampling,
    )

    start_time = time.perf_counter()
    ttft = None
    itl = array("d")
    last_token_time = start_time
    observed_prompt_tokens = None
    input_tokens = 0
    output_tokens = 0
    usage_reported = False
    done = False
    bad_line: str | None = None  # the first line the client could not read
    last_data = start_time
    server_cached_tokens = None
    text_parts: list[str] = []
    chunk_chars = array("q")
    chunk_tokens = array("q")

    try:
        async with session.post(url, headers=headers, json=payload) as resp:
            if resp.status != 200:
                body = await resp.text(errors="replace")
                return RequestResult(
                    sent_perf_s=start_time,
                    success=False,
                    e2el=time.perf_counter() - start_time,
                    error=f"HTTP {resp.status}: {body[:200]}",
                    error_kind="http_error",
                )

            deadline = (lambda: last_data + read_timeout_s) if read_timeout_s is not None else None
            async for raw_line in sse_lines(resp.content, deadline):
                # Only reading the server's line is caught: past it, an error is qbench's own.
                try:
                    line = raw_line.decode("utf-8").strip()
                    data = line[len("data:") :].strip() if line.startswith("data:") else None
                    chunk = stream_chunk(data) if data not in (None, "[DONE]") else None
                except ValueError:
                    bad_line = raw_line[:320].decode("utf-8", "replace").strip()
                    break

                if data is None:
                    continue

                if chunk is None:
                    done = True
                    break

                if chunk.get("error"):
                    return RequestResult(
                        sent_perf_s=start_time,
                        success=False,
                        ttft=ttft,
                        itl=itl,
                        e2el=time.perf_counter() - start_time,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        usage_reported=usage_reported,
                        error=f"server error in stream: {json.dumps(chunk['error'])[:200]}",
                        error_kind="server_error",
                    )

                now = last_data = time.perf_counter()
                if heard is not None:
                    heard(now)

                if chunk.get("usage"):
                    observed_prompt_tokens = _prompt_count(chunk["usage"], observed_prompt_tokens)
                    input_tokens, output_tokens, server_cached_tokens, usage_reported = _read_usage(chunk["usage"])

                choices = chunk.get("choices", [])
                if not choices:
                    if chunk_usage and chunk_tokens and (count := _chunk_count(chunk)) != NO_COUNT:
                        chunk_tokens[-1] = count
                    continue
                if not has_streamed_output(choices[0]):
                    # A count on a chunk without output (the finish after a held tool call) belongs to the last token.
                    if chunk_usage and chunk_tokens and (count := _chunk_count(chunk)) != NO_COUNT:
                        chunk_tokens[-1] = count
                    continue

                delta = choices[0]["delta"]
                if capture_text and delta.get("content"):
                    text_parts.append(delta["content"])
                chunk_chars.append(_delta_chars(delta))
                chunk_tokens.append(_chunk_count(chunk))

                if ttft is None:
                    ttft = now - start_time
                    last_token_time = now
                else:
                    itl.append(now - last_token_time)
                    last_token_time = now

            stream_closed = time.perf_counter() - start_time
            e2el = last_token_time - start_time if ttft is not None else stream_closed
            failure = await _finish_response(resp, done, bad_line, read_timeout_s, drain)

        if failure:
            return RequestResult(
                sent_perf_s=start_time,
                success=False,
                ttft=ttft,
                itl=itl,
                e2el=e2el,
                stream_closed_s=stream_closed,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_reported=usage_reported,
                error=failure[0],
                error_kind=failure[1],
                **_chunk_fields(chunk_chars, chunk_tokens),
            )
        return RequestResult(
            sent_perf_s=start_time,
            success=True,
            observed_prompt_tokens=None if getattr(resp, "history", ()) else observed_prompt_tokens,
            ttft=ttft,
            itl=itl,
            e2el=e2el,
            stream_closed_s=stream_closed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_reported=usage_reported,
            server_cached_tokens=server_cached_tokens,
            generated_text="".join(text_parts) if capture_text else None,
            **_chunk_fields(chunk_chars, chunk_tokens),
        )

    except asyncio.CancelledError:
        raise
    except Exception as e:
        # A timeout truncates the slowest requests; partial timings are the only evidence.
        is_timeout = isinstance(e, asyncio.TimeoutError)
        return RequestResult(
            sent_perf_s=start_time,
            success=False,
            ttft=ttft,
            itl=itl,
            e2el=time.perf_counter() - start_time,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_reported=usage_reported,
            server_cached_tokens=server_cached_tokens,
            error=f"timeout after {time.perf_counter() - start_time:.1f}s" if is_timeout else str(e),
            error_kind="timeout" if is_timeout else failure_kind(e),
        )


def resolve_prompt(prompt_token_ids, messages):
    """Token ids when present, else the last user message text."""
    if prompt_token_ids:
        return prompt_token_ids
    for m in reversed(messages or []):
        if m.get("role") == "user" and m.get("content"):
            return m["content"]
    return None


async def _stream_completions(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: list,
    max_tokens: int,
    temperature: float = 0.0,
    api_key: str = "test",
    extra_headers: dict | None = None,
    ignore_eos: bool = False,
    request_id: str | None = None,
    seed: int | None = None,
    min_tokens: int = 0,
    prompt_token_ids: list[int] | None = None,
    tools: list | None = None,
    cache_salt: str | None = None,
    chunk_usage: bool = False,
    pin_sampling: bool = False,
    heard: Callable[[float], None] | None = None,
    read_timeout_s: float | None = None,
    drain=drain_response,
) -> RequestResult:
    if tools:
        return RequestResult(
            success=False, e2el=0.0, error="completions backend cannot send a tool schema", error_kind="client_error"
        )
    prompt = resolve_prompt(prompt_token_ids, messages)
    if prompt is None:
        return RequestResult(
            success=False,
            e2el=0.0,
            error="completions backend needs prompt_token_ids or a user message",
            error_kind="client_error",
        )

    headers = _headers(api_key, extra_headers, request_id)
    payload = _payload(
        model,
        {"prompt": prompt},
        max_tokens,
        temperature,
        ignore_eos,
        request_id,
        seed,
        min_tokens,
        None,
        cache_salt,
        chunk_usage,
        pin_sampling,
    )
    start_time = time.perf_counter()
    ttft = None
    itl = array("d")
    last_token_time = start_time
    observed_prompt_tokens = None
    input_tokens = 0
    output_tokens = 0
    usage_reported = False
    done = False
    bad_line: str | None = None  # the first line the client could not read
    last_data = last_choices_time = start_time
    server_cached_tokens = None
    chunk_chars = array("q")
    chunk_tokens = array("q")

    try:
        async with session.post(url, headers=headers, json=payload) as resp:
            if resp.status != 200:
                body = await resp.text(errors="replace")
                return RequestResult(
                    sent_perf_s=start_time,
                    success=False,
                    e2el=time.perf_counter() - start_time,
                    error=f"HTTP {resp.status}: {body[:200]}",
                    error_kind="http_error",
                )

            deadline = (lambda: last_data + read_timeout_s) if read_timeout_s is not None else None
            async for raw_line in sse_lines(resp.content, deadline):
                # Only reading the server's line is caught: past it, an error is qbench's own.
                try:
                    line = raw_line.decode("utf-8").strip()
                    data = line[len("data:") :].strip() if line.startswith("data:") else None
                    chunk = stream_chunk(data) if data not in (None, "[DONE]") else None
                except ValueError:
                    bad_line = raw_line[:320].decode("utf-8", "replace").strip()
                    break

                if data is None:
                    continue

                if chunk is None:
                    done = True
                    break

                if chunk.get("error"):
                    return RequestResult(
                        sent_perf_s=start_time,
                        success=False,
                        ttft=ttft,
                        itl=itl,
                        e2el=time.perf_counter() - start_time,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        usage_reported=usage_reported,
                        error=f"server error in stream: {json.dumps(chunk['error'])[:200]}",
                        error_kind="server_error",
                    )

                now = last_data = time.perf_counter()
                if heard is not None:
                    heard(now)

                if chunk.get("usage"):
                    observed_prompt_tokens = _prompt_count(chunk["usage"], observed_prompt_tokens)
                    input_tokens, output_tokens, server_cached_tokens, usage_reported = _read_usage(chunk["usage"])

                choices = chunk.get("choices", [])
                if not choices:
                    if chunk_usage and chunk_tokens and (count := _chunk_count(chunk)) != NO_COUNT:
                        chunk_tokens[-1] = count
                    continue

                # Every chunk with choices is a token event, as vllm bench serve counts it: a token can decode to no
                # text (a special token, half a UTF-8 character).
                chunk_chars.append(len(choices[0].get("text") or ""))
                chunk_tokens.append(_chunk_count(chunk))

                last_choices_time = now
                if ttft is None:
                    ttft = now - start_time
                else:
                    itl.append(now - last_token_time)
                last_token_time = now

            stream_closed = time.perf_counter() - start_time
            e2el = last_choices_time - start_time if ttft is not None else stream_closed
            failure = await _finish_response(resp, done, bad_line, read_timeout_s, drain)

        if failure:
            return RequestResult(
                sent_perf_s=start_time,
                success=False,
                ttft=ttft,
                itl=itl,
                e2el=e2el,
                stream_closed_s=stream_closed,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_reported=usage_reported,
                error=failure[0],
                error_kind=failure[1],
                **_chunk_fields(chunk_chars, chunk_tokens),
            )
        return RequestResult(
            sent_perf_s=start_time,
            success=True,
            observed_prompt_tokens=None if getattr(resp, "history", ()) else observed_prompt_tokens,
            ttft=ttft,
            itl=itl,
            e2el=e2el,
            stream_closed_s=stream_closed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_reported=usage_reported,
            server_cached_tokens=server_cached_tokens,
            **_chunk_fields(chunk_chars, chunk_tokens),
        )

    except asyncio.CancelledError:
        raise
    except Exception as e:
        is_timeout = isinstance(e, asyncio.TimeoutError)
        return RequestResult(
            sent_perf_s=start_time,
            success=False,
            ttft=ttft,
            itl=itl,
            e2el=time.perf_counter() - start_time,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_reported=usage_reported,
            server_cached_tokens=server_cached_tokens,
            error=f"timeout after {time.perf_counter() - start_time:.1f}s" if is_timeout else str(e),
            error_kind="timeout" if is_timeout else failure_kind(e),
        )


# endpoint -> (stream body, first-token rule)
ENDPOINTS: dict[str, tuple[Callable[..., Awaitable[RequestResult]], str]] = {
    "chat": (_stream_chat, "first_output_chunk"),
    "completions": (_stream_completions, "first_choices_chunk"),
}

# vLLM mounts the reset router only with VLLM_SERVER_DEV_MODE=1; otherwise 404. SGLang's flush is always mounted
# and refuses (400) while a request runs or waits.
_RESET_ENDPOINTS = {
    "vllm": "/reset_prefix_cache",
    "vllm-completions": "/reset_prefix_cache",
    "openai": "/reset_prefix_cache",
    "sglang": "/flush_cache",
}
# vLLM empties a connector's KV tier (CPU offload, LMCache) only when asked; with no connector the ask is a no-op.
_RESET_PARAMS = {"/reset_prefix_cache": {"reset_external": "true"}}
# A reset refused while requests or KV transfers still hold blocks is asked again. Chosen, not measured: warmup has
# ended, so what holds them is finishing.
RESET_TRIES = 30
RESET_RETRY_S = 1.0

_DEV_MODE_HINT = (
    "The endpoint is gated behind dev mode in every vLLM build checked "
    "(0.19.1 and 0.26.0): serve/**/cache/api_router.py returns early from "
    "attach_router() unless VLLM_SERVER_DEV_MODE=1. Relaunch the server with "
    "VLLM_SERVER_DEV_MODE=1 in its environment."
)


class PrefixCacheResetError(RuntimeError):
    """Raised when a requested cache reset could not be performed."""


def server_base_url(url: str) -> str:
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"cannot derive a server base URL from {url!r}")
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


class GridBatchFailed(RuntimeError):
    """A grid batch over HTTP lost a request or decoded the wrong length."""


class HttpDriver(Driver):
    def __init__(
        self, endpoint, backend_name="vllm", *, url=None, model=None, api_key="test", timeout=60, accelerator="cuda"
    ):
        self.endpoint, self.backend_name, self.accelerator = endpoint, backend_name, accelerator
        self._stream, self.ttft_rule = ENDPOINTS[endpoint]  # which chunk counts as the first token, recorded per result
        self.url, self.model, self.api_key, self.timeout = url, model, api_key, timeout
        self._http = None
        self._cell = None  # Last grid batch; a new one resets the cache.
        # The silence watchdog tracks requests awaiting generation. Draining a completed reply has its own deadline.
        self.in_flight = 0
        self.heard_at = 0.0
        self._read_timeout_s: float | None = None
        self._drain_timeout_s: float | None = None

    def device(self):
        return launcher.accelerator(self.accelerator)

    @functools.cached_property
    def version(self):
        """Asked once; None without a bound url or an answer."""
        if not self.url:
            return None
        try:
            with launcher.urlopen(
                launcher.version_url(server_base_url(self.url), self.backend_name), timeout=10
            ) as resp:
                return json.loads(resp.read())["version"]
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            return None

    async def send_request(self, *args, **kwargs) -> RequestResult:
        if not self.in_flight:
            self.heard_at = time.perf_counter()  # a spell with nothing in flight is not a silence
        self.in_flight += 1
        generating = True

        async def drain(response, read_timeout_s):
            nonlocal generating
            generating = False
            self.in_flight -= 1
            self._heard(time.perf_counter())  # [DONE] is server activity for any other requests still generating.
            timeout_s = self._drain_timeout_s if self._drain_timeout_s is not None else read_timeout_s
            await drain_response(response, timeout_s)

        try:
            result = await self._stream(
                *args, heard=self._heard, read_timeout_s=self._read_timeout_s, drain=drain, **kwargs
            )
        finally:
            if generating:
                self.in_flight -= 1
        result.ttft_rule = self.ttft_rule
        return result

    def _heard(self, now: float) -> None:
        self.heard_at = now

    def quiet_s(self) -> float:
        """Seconds the server has sent nothing on any request in flight; 0 when none is in flight."""
        return time.perf_counter() - self.heard_at if self.in_flight else 0.0

    @asynccontextmanager
    async def session(self, concurrency, open_loop=False, read_timeout_s=None, *, drain_timeout_s=None):
        """Open loop gets no connection limit, which would silently cap its concurrency. An idle connection is
        dropped after IDLE_CONNECTION_S, before the server's own keep-alive closes it, so a request after an
        agent's tool wait never goes out on a connection the server has just closed. read_timeout_s fails a
        request that receives no data line for that long, well before mode.timeout cuts it: aiohttp times a
        silent socket, the stream readers a socket that sends only keep-alive comments."""
        connector = aiohttp.TCPConnector(
            limit=0 if open_loop else concurrency + 10, keepalive_timeout=IDLE_CONNECTION_S
        )
        timeout = aiohttp.ClientTimeout(total=self.timeout, sock_read=read_timeout_s)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as http:
            self._http, self._read_timeout_s, self._drain_timeout_s = http, read_timeout_s, drain_timeout_s
            try:
                yield http
            finally:
                self._http, self._read_timeout_s, self._drain_timeout_s = None, None, None

    async def send(
        self,
        request,
        *,
        ignore_eos=False,
        temperature=0.0,
        seed=None,
        min_tokens=0,
        request_id=None,
        capture_text=False,
        chunk_usage=False,
        pin_sampling=False,
    ) -> RequestResult:
        extra = {}
        if chunk_usage:
            extra["chunk_usage"] = True
        if pin_sampling:
            extra["pin_sampling"] = True
        if request.prompt_token_ids:
            extra["prompt_token_ids"] = request.prompt_token_ids
        if capture_text:
            extra["capture_text"] = True
        if request.tools:
            extra["tools"] = request.tools
        if request.cache_salt:
            extra["cache_salt"] = request.cache_salt
        return await self.send_request(
            session=self._http,
            url=self.url,
            model=self.model,
            messages=request.messages,
            max_tokens=request.max_tokens,
            api_key=self.api_key,
            ignore_eos=ignore_eos,
            temperature=temperature,
            seed=seed,
            min_tokens=min_tokens,
            request_id=request_id,
            **extra,
        )

    def run(self, requests, *, concurrency=None, cell=None, **sampling):
        """With a cell, one grid batch."""
        if cell is not None:
            yield from self.grid_batch(requests, cell, sampling.get("on_usage"))
            return

        async def all_of_them():
            slots = asyncio.Semaphore(concurrency)

            async def one(request):
                async with slots:
                    return await self.send(request, **sampling)

            async with self.session(concurrency):
                return await asyncio.gather(*(one(r) for r in requests))

        yield from asyncio.run(all_of_them())

    def timed_batch(self, requests, cell_key=None, on_usage=None):
        """Greedy, ignoring EOS; a new cell_key resets the prefix cache first."""

        async def go():
            async with self.session(len(requests)):
                if cell_key is not None and cell_key != self._cell:
                    await self.reset()
                    self._cell = cell_key
                t0 = time.perf_counter()
                tasks = [asyncio.create_task(self.send(r, ignore_eos=True)) for r in requests]
                try:
                    results = await asyncio.gather(*tasks)
                    return time.perf_counter() - t0, results
                finally:
                    if on_usage is not None:
                        on_usage(
                            (task.result().observed_prompt_tokens, req.recorded_prompt_tokens)
                            for req, task in zip(requests, tasks)
                            if task.done() and not task.cancelled() and task.exception() is None
                        )

        return asyncio.run(go())

    def spec_decode_counters(self):
        if not self.url:
            return None
        try:
            return spec_decode_counts(engine_side.scrape_metrics(server_base_url(self.url)), self.backend_name)
        except (OSError, http.client.HTTPException, ValueError):
            return None

    def warmup(self):
        """The time is discarded."""
        self.timed_batch([Request(distinct_ids(256), 256, output_length=20)])

    def grid_batch(self, requests, cell, on_usage=None):
        """Every row carries the batch wall as e2el."""
        n = cell["step_point"]
        wall, results = self.timed_batch(requests, (cell["ctx"], cell["bs"]), on_usage)
        for res in results:
            if not res.success or not res.usage_reported or res.output_tokens != n:
                why = (
                    res.error
                    if not res.success
                    else "no usage reported"
                    if not res.usage_reported
                    else f"{res.output_tokens} tokens decoded"
                )
                raise GridBatchFailed(f"ctx={cell['ctx']} bs={cell['bs']} step={n}: {why}")
        for r in requests:
            yield RequestResult(
                success=True,
                e2el=wall,
                batch_wall_s=wall,
                input_tokens=r.prompt_len,
                output_tokens=n,
                ttft_basis="batch",
                ttft_rule=self.ttft_rule,
                cell=dict(cell),
            )

    async def reset(self, session=None, url=None, api_key=None, timeout=None, sleep=asyncio.sleep) -> str:
        """Raises PrefixCacheResetError unless the engine says the cache is empty; a refusal is asked again,
        RESET_TRIES times RESET_RETRY_S apart."""
        session = self._http if session is None else session
        url = self.url if url is None else url
        api_key = self.api_key if api_key is None else api_key
        timeout = self.timeout if timeout is None else timeout
        backend_name = self.backend_name
        endpoint = _RESET_ENDPOINTS.get(backend_name.lower())
        if endpoint is None:
            raise PrefixCacheResetError(
                f"mode.reset_prefix_cache=true is not supported for backend '{backend_name}': "
                f"no verified reset endpoint. Known: {sorted(_RESET_ENDPOINTS)}. "
                f"Where a reset is optional, re-run with --set mode.reset_prefix_cache=false (and expect warm-cache "
                f"bias across cells); a --reuse-server matrix and workload.salt_run need one, so add the backend's "
                f"endpoint once it has been confirmed."
            )

        reset_url = f"{server_base_url(url)}{endpoint}"
        for attempt in range(1, RESET_TRIES + 1):
            refused = await self._reset_once(session, reset_url, endpoint, api_key, timeout)
            if refused is None:
                return f"prefix cache reset via {reset_url}" + (f" on try {attempt}" if attempt > 1 else "")
            if attempt < RESET_TRIES:
                await sleep(RESET_RETRY_S)
        raise PrefixCacheResetError(
            f"POST {reset_url}: refused {RESET_TRIES} times, {RESET_RETRY_S:g} s apart; last answer: {refused}"
        )

    @staticmethod
    async def _reset_once(session, reset_url, endpoint, api_key, timeout) -> str | None:
        """None once the engine reports the cache empty, else its refusal; any other answer raises."""
        try:
            async with session.post(
                reset_url,
                params=_RESET_PARAMS.get(endpoint),
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                if resp.status == 400 and endpoint == "/flush_cache":
                    return f"HTTP 400: {(await resp.text())[:200].strip()}"
                if resp.status != 200:
                    body = (await resp.text())[:200]
                    hint = f" {_DEV_MODE_HINT}" if resp.status == 404 and endpoint == "/reset_prefix_cache" else ""
                    raise PrefixCacheResetError(f"POST {reset_url} returned HTTP {resp.status}: {body}.{hint}")
                answer = b"".join([chunk async for chunk in resp.content.iter_any()])
        except PrefixCacheResetError:
            raise
        except aiohttp.ClientConnectionError as e:
            raise ConnectionError(f"POST {reset_url}: {e}") from e
        except Exception as e:
            raise PrefixCacheResetError(f"POST {reset_url} failed: {e}") from e
        if endpoint != "/reset_prefix_cache" or not answer:
            # SGLang 0.4.6 on answers 200 only once flushed; vLLM before 0.26 sends an empty 200 whatever happened.
            return None
        try:
            success = json.loads(answer).get("success")
        except (ValueError, AttributeError):
            success = None
        if success is True:
            return None
        if success is False:
            return '{"success": false}'
        raise PrefixCacheResetError(f'POST {reset_url} answered {answer[:200]!r}, not {{"success": true}}')


class BenchFailed(RuntimeError):
    """A bench cell exited non-zero, printed no result line, or went silent."""


def lines_until_silent(stream, silence_s):
    """The lines a child prints, as they come; BenchFailed once it has printed nothing for silence_s (None waits). A
    thread reads, so the wait for the next line can time out."""
    lines: queue.Queue = queue.Queue()

    def read():
        try:
            for line in stream:
                lines.put(line)
        finally:
            lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    while True:
        try:
            line = lines.get(timeout=silence_s)
        except queue.Empty:
            raise BenchFailed(f"the bench printed nothing for {silence_s:g} s, so it was taken as hung") from None
        if line is None:
            return
        yield line


def is_cell_result(line, expected, ok) -> bool:
    """Whether line is the result for expected (ctx, bs, tp); a result for any other cell fails the cell."""
    if not line.startswith(("LOOP ", "[batch_bench] ")):
        return False
    try:
        points = compare.bench_result_points(line, [], include_truncated=True)
    except (KeyError, ValueError) as err:
        raise BenchFailed(f"malformed result for {expected}: {line.rstrip()}") from err
    if points and (points.keys() != {expected} or not ok.search(line)):
        raise BenchFailed(f"expected cell {expected}, got {line.rstrip()}")
    return bool(points)


class BenchDriver(Driver):
    measures_steps = True  # rows are ms per step already

    def __init__(self, log_path, cells=()):
        self.log_path = Path(log_path)
        self.cells = cells

    def device(self):
        return launcher.accelerator("cuda")

    def run(self, cell_specs, *, concurrency=1, step_points=(), tp=1, **kwargs):
        """step_points go unused: the bench sets its own timing_steps."""
        self.log_path.write_text("")
        verified = []
        missing = []
        for ctx, bs, spec in cell_specs:
            line = self._run_cell(ctx, bs, tp, spec)
            if line:
                verified.append(line)
            else:
                self._log(f"FAIL ctx={ctx} bs={bs} (no bench result line; see {self.log_path})")
                missing.append((ctx, bs))
        if missing:
            raise BenchFailed(f"{len(missing)} cell(s) failed: {missing}")
        yield from self.rows(verified)

    def rows(self, verified=None):
        """Live cells verified their requested depth. An archived log without that evidence is full-depth only."""
        if verified is None:
            points, method, notes = compare.bench_log_points(self.log_path)
        else:
            notes = []
            points = compare.bench_result_points("".join(verified), notes, include_truncated=True)
            method = "loop"
        for note in notes:
            print(note)
        for (ctx, bs, tp), (ms, group, kv) in points.items():
            yield {
                "cell": {"ctx": ctx, "bs": bs, "tp": tp, "step_point": None},
                "measured_ms_per_step": ms,
                "group": group,
                "kv": kv,
                "method": method,
            }

    def _log(self, line):
        print(line, file=sys.stderr, flush=True)
        with self.log_path.open("a") as fh:
            fh.write(line + "\n")

    def _run_cell(self, ctx, bs, tp, spec):
        if spec.bench_argv[0] == "cargo" and not (Path(spec.cwd) / spec.bench_argv[3] / "Cargo.toml").exists():
            raise BenchFailed(
                f"no {spec.bench_argv[3]} crate under {spec.cwd!r}; set engine.extra.quettaserve_dir or engine.extra.bench_bin"
            )
        self._log(spec.log_header)
        ok = re.compile(spec.ok_pattern)
        result = None
        proc = subprocess.Popen(
            spec.bench_argv,
            env=spec.child_env(),
            cwd=spec.cwd,
            text=True,
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert proc.stdout is not None
        try:
            with self.log_path.open("a") as fh:
                # A bench child compiling or loading prints as it goes; one silent as long as a server may take to
                # come up is hung.
                for line in lines_until_silent(proc.stdout, spec.ready_timeout_s):
                    sys.stdout.write(line)
                    fh.write(line)
                    if is_cell_result(line, (ctx, bs, tp), ok):
                        result = line
            rc = proc.wait()
        finally:
            # Kill the whole group so no child (cargo's) keeps the GPUs.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if rc != 0:
            self._log(f"FAIL ctx={ctx} bs={bs} (bench exited {rc}; see {self.log_path})")
            raise BenchFailed(f"bench exited {rc}")
        return result


class InProcessDriver(Driver):
    """Only for mode.return_outputs: only this path returns token ids, text or logits."""

    def __init__(self, spec):
        self.spec = spec
        self._llm = None
        self.exported: list[str] = []  # the names llm() set in this process's environment

    @property
    def version(self):
        import vllm

        return vllm.__version__

    def device(self):
        import torch

        return torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory

    def llm(self):
        """Built after spec.env is applied, so KV is sized under the env a server gets."""
        if self._llm is None:
            self.exported = env_map.export(self.spec.env)
            from vllm import LLM

            self._llm = LLM(**self.spec.engine_kwargs)
        return self._llm

    def tokenizer(self):
        return self.llm().get_tokenizer()

    @property
    def score_dtype(self):
        return getattr(getattr(getattr(self._llm, "llm_engine", None), "model_config", None), "dtype", None)

    def generate(self, prompts, max_tokens):
        """Greedy, ignoring EOS, so every prompt decodes exactly max_tokens."""
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
        t0 = time.perf_counter()
        outs = self.llm().generate(prompts, sp, use_tqdm=False)
        return time.perf_counter() - t0, outs

    def warmup(self):
        """The time is discarded."""
        self.generate([{"prompt_token_ids": distinct_ids(256)}], 20)

    def score(self, prompts):
        from vllm import SamplingParams

        params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=2)
        return self.llm().generate([{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False)

    def run(self, requests, *, cell, return_outputs="none", concurrency=None, **kwargs):
        """return_outputs="logits" scores instead and times nothing."""
        if return_outputs == "logits":
            outs = self.score([r.prompt_token_ids for r in requests])
            for r, out in zip(requests, outs, strict=True):
                if out.prompt_token_ids != r.prompt_token_ids:
                    raise ValueError("vLLM scored other prompt token ids than were sent")
                yield RequestResult(
                    success=True,
                    input_tokens=r.prompt_len,
                    cell=dict(cell),
                    logits=prompt_logprob_summary(r.prompt_token_ids, out.prompt_logprobs),
                )
            return
        n = cell["step_point"]
        wall, outs = self.generate([{"prompt_token_ids": r.prompt_token_ids} for r in requests], n)
        for r, out in zip(requests, outs):
            completion = out.outputs[0]
            yield RequestResult(
                success=True,
                e2el=wall,
                batch_wall_s=wall,
                input_tokens=r.prompt_len,
                output_tokens=n,
                ttft_basis="batch",
                cell=dict(cell),
                generated_token_ids=list(completion.token_ids),
                generated_text=getattr(completion, "text", None),
            )


def truncated_config(model, layers, **pin):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model, trust_remote_code=True, **pin)
    if layers > config.num_hidden_layers:
        raise ValueError(
            f"reference: engine.layers={layers} exceeds the checkpoint's {config.num_hidden_layers} layers"
        )
    config.num_hidden_layers = layers
    if isinstance(getattr(config, "layer_types", None), list):
        config.layer_types = config.layer_types[:layers]
    return config


def prompt_logprob_summary(ids, prompt_logprobs):
    """Entry i scores ids[i + 1]."""
    out: dict[str, list] = {"argmax": [], "top2_gap": [], "logprob": []}
    for pos in range(1, len(ids)):
        entry = prompt_logprobs[pos]
        by_rank = {lp.rank: (token, lp.logprob) for token, lp in entry.items()}
        out["argmax"].append(by_rank[1][0])
        out["top2_gap"].append(by_rank[1][1] - by_rank[2][1])
        out["logprob"].append(entry[ids[pos]].logprob)
    return out


def cuda_matmul_precision(torch):
    """The effective PyTorch policy for float32 CUDA matmuls at the reference forward pass."""
    matmul = torch.backends.cuda.matmul
    precision = getattr(matmul, "fp32_precision", None)
    if precision not in (None, "none"):
        return precision
    return "tf32" if matmul.allow_tf32 else "ieee"


class ReferenceDriver(Driver):
    """One teacher-forced pass per prompt on cuda:0 in engine_kwargs["dtype"]."""

    scores_only = True

    def __init__(self, spec):
        self.spec = spec
        self._model = None

    @property
    def score_dtype(self):
        return getattr(self._model, "dtype", None)

    @property
    def version(self):
        import transformers

        return transformers.__version__

    def tokenizer(self):
        from transformers import AutoTokenizer

        kw = self.spec.engine_kwargs
        pin = {key: kw[key] for key in ("revision", "local_files_only") if key in kw}
        return AutoTokenizer.from_pretrained(kw["model"], trust_remote_code=True, **pin)

    def model(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM

            kw = self.spec.engine_kwargs
            pin = {key: kw[key] for key in ("revision", "local_files_only") if key in kw}
            load = {"torch_dtype": getattr(torch, kw["dtype"]), "trust_remote_code": True, **pin}
            if kw.get("layers"):
                load["config"] = truncated_config(kw["model"], kw["layers"], **pin)
            self._model = AutoModelForCausalLM.from_pretrained(kw["model"], **load).to("cuda:0")
            self._model.eval()
            if kw.get("layers") and len(self._model.model.layers) != kw["layers"]:
                raise RuntimeError(
                    f"reference: built {len(self._model.model.layers)} decoder "
                    f"layers, engine.layers asked for {kw['layers']}"
                )
        return self._model

    def score(self, ids):
        import torch

        with torch.no_grad():
            t = torch.tensor([ids], device="cuda:0")
            model = self.model()
            precision = cuda_matmul_precision(torch)
            logits = model(t).logits[0].float()
            logprobs = torch.log_softmax(logits, dim=-1)
            top2 = logits.topk(2, dim=-1)
            preds = top2.indices[:, 0].tolist()
            gaps = (top2.values[:, 0] - top2.values[:, 1]).tolist()
            # Every token within the near-tie gap of the winner, so compare can tell a near tie from a hard flip.
            tied = {
                str(i): (top2.values[i, 0] - logits[i] <= compare.NEAR_TIE_GAP).nonzero(as_tuple=True)[0].tolist()
                for i, gap in enumerate(gaps[:-1])
                if gap <= compare.NEAR_TIE_GAP
            }
            true_lp = [float(logprobs[i, ids[i + 1]]) for i in range(len(ids) - 1)]
        return {
            "argmax": preds[:-1],
            "top2_gap": gaps[:-1],
            "near_tie_tokens": tied,
            "logprob": true_lp,
            "cuda_matmul_precision": precision,
        }

    def run(self, requests, *, cell, **kwargs):
        for r in requests:
            yield RequestResult(
                success=True, input_tokens=r.prompt_len, cell=dict(cell), logits=self.score(r.prompt_token_ids)
            )


class ReferenceAdapter(EngineAdapter):
    """No server; the driver loads engine_kwargs {model, dtype, layers}, and the revision the runner pins."""

    name = "reference"
    supports = frozenset({"model", "dtype", "layers", "revision"})
    benchmarked = False

    def check_scoring_loader(self, spec) -> None:
        """The reference always uses the Transformers loader."""

    def translate(self, cfg, run_dir=None):
        self.refuse_unsupported(cfg)
        engine = cfg.engine
        if engine.model is None:
            raise ConfigError("reference: engine.model is required")
        if engine.dtype == "auto":
            raise ConfigError("reference: engine.dtype must name a torch dtype, e.g. bfloat16")
        if cfg.mode.grid is None:
            raise ConfigError("reference: scores grid prompts only; set mode.grid")
        if cfg.hardware.backend in OTHER_ACCELERATORS:
            raise ConfigError(
                f"reference: runs transformers on cuda:0; hardware.backend={cfg.hardware.backend} has none"
            )
        if engine.layers is not None and engine.layers < 1:
            raise ConfigError(f"reference: engine.layers must be >= 1, got {engine.layers}")
        kwargs = {"model": engine.model, "dtype": engine.dtype}
        if engine.layers is not None:
            kwargs["layers"] = engine.layers
        return LaunchSpec(adapter=self.name, engine_kwargs=kwargs)

    def needs_server(self, cfg):
        return False

    def driver(self, spec, handle, trace=None):
        return ReferenceDriver(spec)


REFERENCE = register(ReferenceAdapter())
