"""Traces, arrivals, grid prompts, pacing, sidecars and pinned workload hashes."""

import contextlib
import dataclasses
import gc
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from quettabench import runner
from quettabench.config.schema import Config, ConfigError, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.modes.serve import make_trace_request_id
from quettabench.workloads import live, traces
from quettabench.workloads.arrival import parse_arrival, poisson_arrivals, ramp_arrivals, rebase_arrivals
from quettabench.workloads.base import Request, request_digest, workload_hash
from quettabench.workloads.grid import GridTrace, clone_ids, take
from quettabench.workloads.live import (
    PROFILES,
    MooncakeTrace,
    PromptJsonlTrace,
    RealTrace,
    WorkloadProfile,
    active_profiles,
    get_profile,
    load_profiles,
)
from quettabench.workloads.plan import freeze, sent_digest
from quettabench.workloads.sessions import (
    SessionTrace,
    TrajectorySessionTrace,
    TurnPacing,
    inter_turn_wait_s,
    play,
    quartile,
    resolve_multi_turn_num_sessions,
    session_arrival_ms,
    turn_wait_metadata,
)
from quettabench.workloads.tokenize import r2_to_requests
from quettabench.workloads.traces import TRAJECTORY
from tests.contracts import helpers
from tests.contracts.helpers import P4Case

TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
BUILD_TRAJECTORIES = Path(__file__).resolve().parents[2] / "data" / "build_trajectories.py"


def write_jsonl(td, rows):
    path = Path(td) / "t.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def config(source, kind="live", **workload):
    workload_cfg = WorkloadCfg(kind=kind, source=source, **workload)
    return Config(engine=EngineCfg(), workload=workload_cfg, mode=ModeCfg(), hardware=HardwareCfg())


def turn(prompt_tokens, osl_tokens, content="a", **extra):
    messages = [{"role": "user", "content": content}]
    return {"messages": messages, "prompt_tokens": prompt_tokens, "osl_tokens": osl_tokens, **extra}


def session(sid, *turns, **extra):
    return {"session_id": sid, "source": "unit-trace", "turns": list(turns), **extra}


def load_trajectory(td, rows, **window):
    with contextlib.redirect_stdout(io.StringIO()):
        return TrajectorySessionTrace(str(write_jsonl(td, rows)), **{"min_turns": 1, "num_sessions": None, **window})


class TempDirCase(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = td.name


class WorkloadHash(unittest.TestCase):
    def test_the_hash_moves_with_every_field_the_server_receives_and_with_nothing_else(self):
        hi, go = {"role": "user", "content": "hi"}, {"role": "user", "content": "go"}
        one, two = {"role": "assistant", "content": "one"}, {"role": "assistant", "content": "two"}
        ids = Request([1, 2, 3], 3, order=0, output_length=4, arrival_ts=0.5, session_id=1, turn=0, seed=7)
        chat = dataclasses.replace(ids, prompt_token_ids=[], messages=[hi, one, go], tools=TOOLS)
        for name, base, change, live_replies, moves in (
            ("prompt_token_ids", ids, {"prompt_token_ids": [1, 2, 4]}, False, True),
            ("prompt_len", ids, {"prompt_len": 4}, False, True),
            ("order", ids, {"order": 1}, False, True),
            ("output_length", ids, {"output_length": 5}, False, True),
            ("arrival_ts", ids, {"arrival_ts": 0.75}, False, True),
            ("session_id", ids, {"session_id": 2}, False, True),
            ("turn", ids, {"turn": 1}, False, True),
            ("seed", ids, {"seed": 8}, False, True),
            ("user content", chat, {"messages": [hi, one, {"role": "user", "content": "stop"}]}, True, True),
            ("message role", chat, {"messages": [hi, one, {"role": "tool", "content": "go"}]}, False, True),
            ("recorded reply", chat, {"messages": [hi, two, go]}, False, True),
            ("tools", chat, {"tools": None}, False, True),
            ("live reply", chat, {"messages": [hi, two, go]}, True, False),
            ("metadata", ids, {"metadata": {"k": 1}}, False, False),
            ("messages beside token ids", ids, {"messages": [hi]}, False, False),
            ("generated tokens", ids, {"output_token_ids": [9]}, False, False),
        ):
            changed = dataclasses.replace(base, **change)
            with self.subTest(name):
                moved = workload_hash([base], live_replies) != workload_hash([changed], live_replies)
                self.assertEqual(moved, moves)
        self.assertFalse({"messages", "tools", "metadata", "cache_salt"} & set(chat.to_dict()))


class RealTraces(TempDirCase):
    def test_a_line_is_read_as_written_or_refused_by_file_and_line(self):
        for shape in ({"prompt_token_ids": [0, 1]}, {"prompt_len": 2}, {"input_length": 2}):
            path = write_jsonl(self.dir, [{**shape, "output_length": 0}])
            self.assertEqual(RealTrace.from_jsonl(path).requests()[0].output_length, 0)
        good = {"prompt_token_ids": [0, 1], "output_token_ids": [3]}
        for field, value in (
            ("prompt_token_ids", "xy"),
            ("prompt_token_ids", [True]),
            ("output_token_ids", [-1]),
            ("prompt_len", 1.5),
            ("output_length", -2),
        ):
            with self.subTest(field=field, value=value):
                path = write_jsonl(self.dir, [good, {**good, field: value}])
                with self.assertRaisesRegex(ValueError, rf"{path}:2: .*{field}"):
                    RealTrace.from_jsonl(path)
        with self.assertRaises(ValueError):
            RealTrace.from_jsonl(write_jsonl(self.dir, []))
        path = write_jsonl(self.dir, [{"prompt_len": 3}])
        self.assertEqual(RealTrace.from_jsonl(path).requests()[0].prompt_len, 3)
        with self.assertRaisesRegex(ValueError, "recorded prompt_token_ids"):
            RealTrace.from_jsonl(path, require_token_ids=True)


class Arrivals(unittest.TestCase):
    def test_a_spec_gives_its_generator_schedule_and_rebase_shifts_recorded_times_by_the_earliest(self):
        self.assertEqual(parse_arrival("poisson:2.0", 50, 7), poisson_arrivals(50, 2.0, 7))
        self.assertEqual(parse_arrival("ramp:0.3:3.0", 50, 7), ramp_arrivals(50, 0.3, 3.0, 7))
        self.assertEqual(parse_arrival("steady", 3), [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            parse_arrival("gamma:2", 4)
        self.assertEqual(rebase_arrivals([5.0, 6.0, 9.0], speed=2.0), [0.0, 0.5, 2.0])
        self.assertEqual(rebase_arrivals([5.0, None, 7.0], speed=1.0), [5.0, 0.0, 7.0])
        self.assertEqual(rebase_arrivals([None, 3.0], speed=1.0), [0.0, 3.0])


class GridTraces(TempDirCase):
    CELLS, STEPS = [(64, 2), (128, 3), (1000, 1)], [10, 20, 40]

    def test_cells_over_maxlen_carry_no_requests_and_every_request_reaches_the_hash(self):
        grid = GridTrace(self.CELLS, self.STEPS, "distinct", 1040)
        self.assertEqual(grid.cells_over_maxlen, [(1000, 1)])
        reqs = grid.requests()
        self.assertEqual(len(reqs), (2 + 3) * len(self.STEPS))
        self.assertEqual(
            (sorted({r.output_length for r in reqs}), {r.prompt_len for r in reqs}), (self.STEPS, {64, 128})
        )
        self.assertNotEqual(grid.workload_hash(), GridTrace(self.CELLS, [10, 20, 41], "distinct", 1040).workload_hash())

    def test_a_cell_takes_distinct_cloned_or_recorded_prompt_ids(self):
        trace = RealTrace.from_jsonl(write_jsonl(self.dir, [{"prompt_token_ids": [7] * 128}]))
        modes = ("distinct", "clone", "trace")
        distinct, clone, recorded = (
            GridTrace(self.CELLS, [10], m, 1000, trace=trace).cell_prompts(64, 2) for m in modes
        )
        # A cell no recorded prompt reaches, and not over maxlen, is refused when the grid is built.
        for maxlen in (4096, None):  # an unset engine.max_model_len caps no cell
            with self.assertRaisesRegex(ValueError, r"cells \[\(1000, 1\)\] are longer than every recorded prompt"):
                GridTrace(self.CELLS, [10], "trace", maxlen, trace=trace)
        self.assertEqual((distinct[0][1][:3], clone[0]), ([11, 12, 13], [clone_ids(64)] * 2))
        self.assertEqual(recorded, ([[7] * 64] * 2, True))
        rows = [{"prompt_len": 8, "prompt_token_ids": [1, 2]}]
        with self.assertRaisesRegex(ValueError, "at least 3 tokens"):
            take(rows, 1, 3)
        rows.append({"prompt_len": 4, "prompt_token_ids": [3, 4, 5, 6]})
        self.assertEqual(take(rows, 2, 3), ([[3, 4, 5], [3, 4, 5]], True))

    def test_a_corpus_cell_wraps_its_window_and_needs_a_file(self):
        with self.assertRaises(ValueError):
            GridTrace(self.CELLS, self.STEPS, "corpus", 4096).cell_prompts(64, 1)
        corpus = Path(self.dir, "c.txt")
        corpus.write_text("abcdef")

        def char_tokenizer():
            return lambda text: {"input_ids": [ord(c) for c in text]}

        grid = GridTrace(self.CELLS, self.STEPS, "corpus", 4096, corpus_path=corpus, tokenizer=char_tokenizer)
        self.assertEqual(grid.cell_prompts(8, 1)[0], [[97, 98, 99, 100, 101, 102, 97, 98]])


class SingleTurn(TempDirCase):
    def test_sharegpt_keeps_a_conversation_only_if_its_prompt_reply_and_margin_fit(self):
        def words(n):
            return " ".join(f"w{i}" for i in range(n))

        class CountingTokenizer:
            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return [0] * (180 if "w99" in " ".join(m["content"] for m in messages) else 100)

        dataset = [
            {"conversations": [{"from": "human", "value": words(100)}, {"from": "gpt", "value": words(40)}]},
            {"conversations": [{"from": "human", "value": words(70)}, {"from": "gpt", "value": words(30)}]},
        ]
        modules = {
            "datasets": SimpleNamespace(load_dataset=lambda *a, **k: dataset),
            "transformers": SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: CountingTokenizer())
            ),
        }
        limits = dict(num_prompts=10, system_prompt="", max_isl_tokens=4096, max_osl_tokens=4096, min_osl_tokens=1)
        # Words count 1.35 tokens each unless a tokenizer is named; the reply is reserved as max_tokens.
        for name, budget in (
            ("word estimate", {"max_total_tokens": 180}),
            ("tokenizer", {"max_total_tokens": 210, "tokenizer_name": "t"}),
        ):
            with self.subTest(name), mock.patch.dict(sys.modules, modules):
                trace = live.ShareGPTTrace(**limits, **budget, context_safety_margin_tokens=10)
                self.assertEqual(len(trace.samples), 1)
                self.assertEqual(trace.get_next_request().max_tokens, int(30 * 1.35))

    def test_warmup_and_measured_draws_never_repeat_a_row_and_more_draws_than_rows_are_refused(self):
        path = str(write_jsonl(self.dir, [{"system": "s", "user": f"u{i}", "osl_tokens": 2 + i} for i in range(9)]))
        trace = PromptJsonlTrace(path, seed=5).draw(7, warmup=2)
        self.assertEqual(len({str(r.messages) for r in trace.warmup_requests(2) + trace.requests()}), 9)
        with self.assertRaisesRegex(ValueError, "7 requests and 3 warmup from 9 rows would repeat prompts"):
            PromptJsonlTrace(path).draw(7, warmup=3)

    def test_a_rewindable_trace_restarts_after_warmup_and_a_wrapped_lap_keeps_the_trace_pace(self):
        stamps = (1000, 3000, 5000)
        rows = [
            {"timestamp": t, "input_length": 30 + i, "output_length": 3, "hash_ids": [i]} for i, t in enumerate(stamps)
        ]
        trace = MooncakeTrace(str(write_jsonl(self.dir, rows))).draw(7, warmup=2)
        first = trace.requests()[0]
        self.assertEqual(first.prompt_token_ids, trace.warmup_requests(1)[0].prompt_token_ids)
        self.assertEqual((first.prompt_len, first.metadata["request_index"]), (30, 0))
        self.assertEqual([r.arrival_ts for r in trace.requests()], [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0])

    def test_a_wrap_over_a_zero_span_trace_is_refused_under_arrival_trace(self):
        rows = [{"timestamp": 1000, "input_length": 30, "output_length": 3, "hash_ids": [i]} for i in range(3)]
        path = str(write_jsonl(self.dir, rows))
        profile = WorkloadProfile("mooncake", 131072, 4096, "mooncake-trace", path, "", prefix_caching_required=True)
        with mock.patch.dict(PROFILES, {"mooncake": profile}):
            with self.assertRaisesRegex(ConfigError, "span 0 ms"):
                runner.build_trace(config("mooncake", arrival="trace", num_requests=4))
            for arrival, n in (("trace", 3), ("steady", 4)):
                trace = runner.build_trace(config("mooncake", arrival=arrival, num_requests=n))
                self.assertEqual(len(trace.requests()), n)

    def test_a_profile_that_cannot_run_as_asked_is_refused(self):
        for cfg, refusal in (
            (fixture_config(kind="live", source="chat-singleturn"), "chat-singleturn cannot run: .*not recorded"),
            (config("chat-multiturn-short"), "is multi-turn; run it with workload.kind=sessions"),
            (config("test", kind="sessions"), "does not use a multi-turn dataset"),
        ):
            with self.subTest(refusal), self.assertRaisesRegex(ValueError, refusal):
                runner.build_trace(cfg)

    def test_local_session_file(self):
        path = str(write_jsonl(self.dir, [session("play", turn(4, 2), turn(5, 2))]))
        cfg = config(path, kind="sessions", max_turns=1)
        cfg = dataclasses.replace(cfg, mode=dataclasses.replace(cfg.mode, concurrency=1, warmup=0))
        trace = runner.build_trace(cfg)
        self.assertEqual([[r.turn for r in play] for play in trace.sessions()], [[0]])
        self.assertEqual(trace.file_sha256, hashlib.sha256(Path(path).read_bytes()).hexdigest())
        self.assertIn("no sidecar pins", trace.not_comparable)

    def test_missing_profile_file_refused_first(self):
        self.assertIn("mooncake-trace", live.active_profiles())
        cfg = dataclasses.replace(config("mooncake-trace"), run_name="prior", engine=EngineCfg(model="/weights"))
        out = Path(self.dir, "prior")
        out.mkdir()
        (out / "run.json").write_text("previous")
        with self.assertRaisesRegex(ConfigError, "mooncake-trace.*workload.trace="):
            runner.prepare_runs([cfg], self.dir, overwrite=True)
        cfg = dataclasses.replace(cfg, workload=dataclasses.replace(cfg.workload, source="coding-singleturn"))
        with self.assertRaisesRegex(ConfigError, "coding-singleturn.*estimated"):
            runner.prepare_runs([cfg], self.dir, overwrite=True)
        self.assertEqual((out / "run.json").read_text(), "previous")

    def test_file_sha256_and_comparability(self):
        path = str(write_jsonl(self.dir, [{"prompt_len": 4, "output_length": 2} for _ in range(3)]))
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.assertEqual(RealTrace.from_jsonl(path).source_meta()["file_sha256"], actual)
        loose = runner.build_trace(config(path))
        self.assertEqual(loose.file_sha256, actual)
        self.assertIn("is a file, not a named trace", loose.not_comparable)
        named = build_named("mooncake")
        self.assertEqual((named.file_sha256, named.not_comparable), (trace_config("mooncake").trace["sha256"], None))

    def test_warmup_draws_come_first_without_a_rewind(self):
        path = write_rows(
            Path(self.dir) / "c.jsonl", [{"system": "s", "user": f"u{i}", "osl_tokens": 2 + i} for i in range(9)]
        )
        source = PromptJsonlTrace(path, seed=5)
        drawn = [source.get_next_request() for _ in range(9)]
        trace = PromptJsonlTrace(path, seed=5).draw(7, warmup=2)
        self.assertEqual([r.messages for r in trace.warmup_requests(2)], [d.messages for d in drawn[:2]])
        self.assertEqual([r.messages for r in trace.requests()], [d.messages for d in drawn[2:]])
        self.assertEqual([r.max_tokens for r in trace.requests()], [d.max_tokens for d in drawn[2:]])
        self.assertEqual([r.order for r in trace.requests()], list(range(7)))

    def test_a_profile_with_estimated_output_lengths_is_refused(self):
        for name in ("chat-singleturn", "coding-singleturn"):
            cfg = profile_config(name, "live")
            with self.subTest(name), self.assertRaisesRegex(ConfigError, f"profile {name} cannot run: .*not recorded"):
                runner.build_trace(cfg)

    def test_multi_turn_profile_is_refused_single_turn(self):
        with self.assertRaisesRegex(ValueError, "is multi-turn; run it with workload.kind=sessions"):
            runner.build_trace(config("swebench-qwen-multiturn-medium"))


class Sessions(TempDirCase):
    def test_sessions_carry_their_turns_arrivals_waits_and_tools(self):
        turns = [[turn(20 + t, 2, f"s{s} t{t}", tool_ms=5) for t in range(13 + s)] for s in range(3)]
        rows = [session(f"S{s}", *turns[s], arrival_time_ms=100 * s, tools=TOOLS) for s in range(3)]
        trace = load_trajectory(self.dir, rows, min_turns=13, num_sessions=3)
        for turns in trace.sessions():
            source = int(turns[0].metadata["source_session_id"][1:])
            self.assertEqual([r.messages[0]["content"] for r in turns], [f"s{source} t{t}" for t in range(13 + source)])
            self.assertEqual([r.turn for r in turns], list(range(len(turns))))
            self.assertEqual((turns[0].arrival_ts, turns[1].arrival_ts), (source / 10.0, None))
            self.assertEqual((turns[2].metadata["tool_wait_after_ms"], turns[-1].tools), (5.0, TOOLS))

    def test_a_window_cuts_a_session_at_its_first_turn_past_the_recorded_counts_never_clipping(self):
        # A prompt budget of 120 - 20 - 10 = 90: the recorded 100 is cut though its three words would fit.
        rows = [session("trace-1", turn(60, 20), turn(100, 20, "a b c"))]
        trace = load_trajectory(self.dir, rows, max_isl_tokens=120, max_osl_tokens=50, context_safety_margin_tokens=10)
        ((first,),) = trace.sessions()
        meta = first.metadata
        self.assertEqual((meta["planned_total_context_tokens"], meta["prompt_token_budget"]), (60, 90))
        self.assertEqual((meta["source_session_id"], meta["truncated_by_context_limit"]), ("trace-1", True))
        self.assertEqual((trace.source_meta()["sessions_cut"], trace.source_meta()["sessions_dropped"]), (1, 0))
        rows = [session("trace-5", turn(10, 1500), turn(20, 6000), turn(30, 100))]
        trace = load_trajectory(self.dir, rows, max_osl_tokens=2000)
        (turns,) = trace.sessions()
        self.assertEqual([r.output_length for r in turns], [1500])
        self.assertEqual((turns[-1].metadata["truncated_by_context_limit"], trace.sessions_cut), (True, 1))

    def test_non_session_record_refused(self):
        short, long = helpers.agent_sessions(sessions=2, turns=1), helpers.agent_sessions(sessions=1, turns=3)
        trace = load_trajectory(self.dir, [*long, *short], min_turns=2)
        self.assertEqual((len(trace.sessions()), trace.sessions_dropped), (1, 2))
        path = write_jsonl(self.dir, [*long, {"session_id": "t", "prompt_token_ids": [11], "output_length": 2}])
        with self.assertRaisesRegex(ValueError, rf"{path}:2: not an agent session"):
            TrajectorySessionTrace(str(path), min_turns=1, num_sessions=None)

    def test_recorded_fields_checked_before_window(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "detail"}]}]
        messages += [{"role": "assistant", "content": None, "tool_calls": []}, {"role": "tool", "content": "done"}]
        good = {"messages": messages, "prompt_tokens": 5, "osl_tokens": 0}
        first = {"turns": [good, good]}
        for field, value in (
            ("messages", [7]),
            ("messages", [{}]),
            ("messages", [{"role": "user", "content": [7]}]),
            ("tools", "bad"),
            ("prompt_tokens", None),
            ("osl_tokens", -2),
        ):
            bad = {**good, field: value}
            for turns, window in (([bad], {"min_turns": 2}), ([good, bad], {"min_turns": 1, "max_turns": 1})):
                with self.subTest(field=field, value=value, length=len(turns)):
                    path = write_jsonl(self.dir, [first, {"turns": turns}])
                    with self.assertRaisesRegex(ValueError, rf"{path}:2: .*{field}"):
                        TrajectorySessionTrace(str(path), num_sessions=None, **window)
        trace = load_trajectory(self.dir, [first])
        self.assertEqual([(r.messages, r.output_length) for r in trace.requests()], [(messages, 0)] * 2)

    def test_recorded_waits_leave_out_the_sessions_whose_waits_were_not_recorded(self):
        # "c" carries no flag: a builder that recovers every wait need not write one.
        flags = (("a", {"recorded_waits": True}), ("b", {"recorded_waits": False}), ("c", {}))
        rows = [session(sid, turn(5, 3, sid, tool_ms=9), **flag) for sid, flag in flags]
        waits = load_trajectory(self.dir, rows, pacing=TurnPacing(use_recorded_waits=True))
        self.assertEqual((sorted(waits.sample), waits.source_meta()["sessions_dropped_no_waits"]), (["a", "c"], 1))
        plain = load_trajectory(self.dir, rows)
        self.assertEqual((sorted(plain.sample), plain.source_meta()["sessions_dropped_no_waits"]), (["a", "b", "c"], 0))

    def test_a_wait_adds_the_cli_waits_and_the_recorded_ones_only_when_asked(self):
        recorded = SimpleNamespace(metadata={"tool_wait_after_ms": 1000, "human_wait_after_ms": 500})
        for req, kw, wait in (
            (recorded, {}, 0.0),
            (None, {"tool_wait_ms": 200, "human_wait_ms": 50}, 0.25),
            (recorded, {"use_recorded_waits": True}, 1.5),
            (recorded, {"tool_wait_ms": 250, "human_wait_ms": 250, "use_recorded_waits": True}, 2.0),
        ):
            with self.subTest(kw=kw):
                self.assertAlmostEqual(inter_turn_wait_s(req, **kw), wait)


class Plays(unittest.TestCase):
    def test_text_salt_preserves_recorded_multipart_content_and_its_frozen_digest(self):
        parts = [{"type": "text", "text": "ask"}, {"type": "image_url", "image_url": {"url": "local"}}]
        turn = Request([], 0, 0, 3, session_id=7, turn=0, messages=[{"role": "user", "content": parts}])
        trace = SessionTrace([turn], "local", "recorded")
        salted = play([turn], 42, 1)[0]
        self.assertEqual(salted.messages[0]["content"], [{"type": "text", "text": "[rid:415eee030432]\n\n"}, *parts])
        self.assertEqual(turn.messages[0]["content"], parts)
        self.assertEqual(play([turn], 42, 1, "cache_salt")[0].messages, turn.messages)
        self.assertEqual(freeze(trace, recycled=True, seed=42).digest(("7#1", 0)), sent_digest(salted))

    def test_a_play_digests_match_ones_hashed_by_hand(self):
        """The expected digests are hashed by hand from the JSON a server receives."""
        system, ask = '{"content":"sys","role":"system"}', '{"content":"ask","role":"user"}'
        rest = ['{"content":"said","role":"assistant"}', '{"content":"more","role":"user"}']
        history = [json.loads(m) for m in (system, ask, *rest)]
        turns = [Request([], 0, i, 3, session_id=7, turn=i, messages=history[: 2 * i + 2]) for i in range(2)]
        tag = "415eee030432"  # sha256("42:7:1")[:12]
        tagged = '{"content":"[rid:' + tag + ']\\n\\nask","role":"user"}'

        def sha(text):
            return hashlib.sha256(text.encode()).hexdigest()

        for salt, first, cache_salt in (("text", tagged, "null"), ("cache_salt", ask, f'"{tag}"')):
            for i, r in enumerate(play(turns, 42, 1, salt)):
                messages = "[" + ",".join([system, first] + rest[: 2 * i]) + "]"
                body = '{"cache_salt":' + cache_salt + ',"max_tokens":3,"messages":' + messages
                body += ',"prompt_token_ids":null,"tools":null}'
                self.assertEqual(sent_digest(r), sha(body), (salt, i))
                self.assertEqual(request_digest(r), sha(f"|{i}|0.000000|0||3|7#1|{i}|{sha(messages)}"), (salt, i))
        self.assertEqual(turns[1].messages, history)
        self.assertNotEqual(workload_hash(play(turns, 42, 0)), workload_hash(play(turns, 42, 1)))

    @staticmethod
    def recorded_session():
        """Two turns that are prefixes of one history: system, user, assistant, user."""
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "ask"},
            {"role": "assistant", "content": "said"},
            {"role": "user", "content": "more"},
        ]
        return [
            Request([], 0, order=i, output_length=3, session_id=7, turn=i, messages=history[: 2 * i + 2])
            for i in range(2)
        ]

    def test_a_play_salts_the_first_user_turn_and_names_itself(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "ask"},
            {"role": "assistant", "content": "said"},
            {"role": "user", "content": "more"},
        ]
        turns = [
            Request([], 0, order=i, output_length=3, session_id=7, turn=i, messages=msgs[: 2 * i + 2]) for i in range(2)
        ]
        first, second = play(turns, 42, 0), play(turns, 42, 1)
        self.assertEqual([r.session_id for r in second], ["7#1", "7#1"])
        self.assertEqual(second[1].messages[0], {"role": "system", "content": "sys"})
        self.assertRegex(second[1].messages[1]["content"], r"^\[rid:[0-9a-f]{12}\]\n\nask$")
        self.assertEqual(second[1].messages[2:], msgs[2:])
        self.assertNotEqual(first[0].messages[1], second[0].messages[1])
        self.assertEqual(second[1].messages[1]["content"][:18], second[0].messages[1]["content"][:18])
        self.assertEqual(turns[1].messages[1], {"role": "user", "content": "ask"})  # the trace is untouched
        self.assertEqual(second[0].metadata["play"], 1)
        self.assertNotEqual(workload_hash(first), workload_hash(second))
        self.assertEqual({r.cache_salt for r in first + second}, {None})
        # The tag sits on the first user message only; "more", the second, is as recorded.
        self.assertEqual(second[1].messages[3], {"role": "user", "content": "more"})

    def test_a_play_shares_the_recorded_message_dicts_except_the_salted_one(self):
        turns = self.recorded_session()
        for source, played in zip(turns, play(turns, 42, 1)):
            self.assertIsNot(played.messages, source.messages)
            self.assertIsNot(played.messages[1], source.messages[1])
            self.assertEqual(played.messages[1], {"role": "user", "content": "[rid:415eee030432]\n\nask"})
            for i, (recorded, sent) in enumerate(zip(source.messages, played.messages)):
                if i != 1:
                    self.assertIs(sent, recorded)
        for source, played in zip(turns, play(turns, 42, 1, "cache_salt")):
            self.assertIsNot(played.messages, source.messages)
            self.assertTrue(all(sent is recorded for recorded, sent in zip(source.messages, played.messages)))

    def test_making_plays_leaves_the_source_turns_byte_identical(self):
        turns = self.recorded_session()
        lists = [r.messages for r in turns]
        before = json.dumps([dataclasses.asdict(r) for r in turns], sort_keys=True)
        for salt in ("text", "cache_salt"):
            for number in range(3):
                for r in play(turns, 42, number, salt):
                    r.messages.append({"role": "user", "content": "scribble"})
        self.assertEqual(json.dumps([dataclasses.asdict(r) for r in turns], sort_keys=True), before)
        self.assertTrue(all(r.messages is recorded for r, recorded in zip(turns, lists)))

    def test_plays_add_a_few_tracked_objects_per_turn_not_one_per_message(self):
        turns_n, messages_n, plays_n = 40, 80, 50

        def message(i):
            if i < 2:
                return {"role": ("system", "user")[i], "content": f"m{i}"}
            return {"role": ("assistant", "user")[i % 2], "content": [{"type": "text", "text": f"m{i}"}]}

        turns = [
            Request([], 0, output_length=3, session_id=7, turn=t, messages=[message(i) for i in range(messages_n)])
            for t in range(turns_n)
        ]
        kept = []
        gc.collect()
        gc.disable()
        try:
            before = len(gc.get_objects())
            for number in range(plays_n):
                kept.append(play(turns, 42, number))
            added = len(gc.get_objects()) - before
        finally:
            gc.enable()
        self.assertEqual(len(kept), plays_n)
        self.assertLessEqual(
            added,
            5 * plays_n * turns_n,
            f"{added} tracked objects for {plays_n} plays of {turns_n} turns; "
            f"one per message would be {plays_n * turns_n * messages_n}",
        )


class TraceBuilders(TempDirCase):
    def test_deepresearch_rows_become_sessions_the_trajectory_loader_reads(self):
        spec = importlib.util.spec_from_file_location("build_trajectories", BUILD_TRAJECTORIES)
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        keys = ("turn_index", "prompt_text", "prompt_tokens", "completion_tokens", "retrieval_s")
        steps = [dict(zip(keys, values)) for values in ((0, "q0 q1", 61, 40, 0.5), (1, "q0 q1 q2", 133, 0, None))]
        session = build.deepresearch_session({"session_id": "dr9k-1", "turns": steps})
        recorded = [(t["prompt_tokens"], t["osl_tokens"], t["tool_ms"]) for t in session["turns"]]
        self.assertEqual(recorded, [(61, 40, 500.0), (133, 1, 0.0)])
        (turns,) = load_trajectory(self.dir, [session]).sessions()
        self.assertEqual([r.output_length for r in turns], [40, 1])
        self.assertEqual(turns[0].messages, [{"role": "user", "content": "q0 q1"}])
        self.assertEqual(turns[0].metadata["tool_wait_after_ms"], 500.0)

    def test_an_agent_bench_record_tokenizes_into_requests_whose_output_ids_survive_a_reload(self):
        turn = {"turn_index": 0, "prompt_text": "ab", "reasoning_text": "c", "content_text": "d"}
        records = [{"model": "DS", "session_id": "s0", "turns": [turn]}]
        (req,) = r2_to_requests(records, encode=lambda text: [ord(c) for c in text])
        got = (req["prompt_token_ids"], req["output_token_ids"], req["output_length"], req["source"])
        self.assertEqual(got, ([97, 98], [99, 100], 2, "DS"))
        (loaded,) = RealTrace.from_jsonl(write_jsonl(self.dir, [req])).requests()
        self.assertEqual(loaded.output_token_ids, [99, 100])


SEED, NUM_REQUESTS, WARMUP = 7, 12, 3

# Pins (workload hash, trace digest); the trace digest may move without the requests sent changing.
PINS = {
    "deepresearch-multiturn": ("3f95464ab226ff8f", "b42b5f4449e073e1"),
    "mooncake-trace": ("a03be7b0ed268d81", "1b333bc510a3d736"),
    "deepsearch-multiturn": ("e4224f2a4551c063", "839c68468820ad30"),
    "swebench-qwen-multiturn-long": ("36475a9de1586a56", "8597a8a0a958c864"),
    "swebench-qwen-multiturn-medium": ("152d31a287902055", "0dc0f204ba2642ce"),
    "terminalbench-qwen-multiturn-long": ("304c01f98afc8c32", "5a59fe5d925983ae"),
    "terminalbench-qwen-multiturn-medium": ("36d005dbd2cb0786", "2c01ecf05eb064e1"),
    "chat-multiturn-short": ("c51f134d3946f53d", "40b315fc6465cb47"),
    "test": ("7ae706bdf8eeae1d", "846db887da5636ca"),
    "deepresearch": ("f23ee97b7952cf81", "883efdca410c109a"),
    "deepsearch": ("a592165bd9dd77a3", "1ee500ead4f186fd"),
    "mooncake": ("1a90e88e3132e215", "7abc9a2cfa0b1a6d"),
    "swebench-native": ("57e851f59acf3278", "747e3ca2cb778f8e"),
    "terminalbench74": ("58302beee6a6ba5d", "02568da51d1b7d5a"),
    "cut": ("474ea2018b5ec34e", "37daa3f864d7bef0"),
}
# Trace profiles that named traces replace: the named trace each read, its window (isl, osl, min and max turns), its
# kind, and the workload hash it was pinned to.
REMOVED_PROFILES = {
    "deepresearch-multiturn": ("deepresearch", 131072, 65536, 1, 30, "sessions", "3f95464ab226ff8f"),
    "deepsearch-multiturn": ("deepsearch", 131072, 65536, 1, 30, "sessions", "e4224f2a4551c063"),
    "mooncake-trace": ("mooncake", 131072, 4096, 1, 1, "live", "a03be7b0ed268d81"),
    "swebench-qwen-multiturn-long": ("swebench-native", 65536, 8192, 50, 80, "sessions", "36475a9de1586a56"),
    "swebench-qwen-multiturn-medium": ("swebench-native", 65536, 8192, 30, 49, "sessions", "152d31a287902055"),
    "terminalbench-qwen-multiturn-long": ("terminalbench74", 131072, 49152, 40, 100, "sessions", "304c01f98afc8c32"),
    "terminalbench-qwen-multiturn-medium": ("terminalbench74", 131072, 49152, 20, 39, "sessions", "36d005dbd2cb0786"),
    "cut": ("swebench-native", 65536, 8192, 30, 49, "sessions", "a7ffbc60a718ff0d"),
}
# The fixture trace root, beside the fixture's configs and data.
STORE = "store"
MULTI_TURN = ("sharegpt-multi-turn", *runner.TRAJECTORY_DATASETS)


def tagged_words(n, tag):
    return " ".join(f"{tag}{i}" for i in range(n))


def sharegpt_rows():
    gpt, human = {"from": "gpt", "value": tagged_words(80, "g")}, {"from": "human", "value": tagged_words(30, "h")}
    rows = [{"conversations": [{"from": "human", "value": "lonely"}]}, {"conversations": [gpt, human]}]
    for k in range(40):
        convs = []
        for t in range(1 + k % 12):
            convs.append({"from": "human", "value": tagged_words(20 + (k * 37 + t * 11) % 600, f"h{k}.{t}.")})
            convs.append({"from": "gpt", "value": tagged_words(30 + (k * 53 + t * 7) % 900, f"g{k}.{t}.")})
        rows.append({"conversations": convs})
    return rows


def trajectory_rows(tag):
    rows = []
    for k, n in enumerate((2, 5, 12, 15, 25, 35, 70, 90, 160, 9, 22)):
        turns, history = [], []
        for t in range(n):
            history = history + [{"role": "user", "content": tagged_words(5 + (k + t) % 40, f"{tag}{k}.{t}.")}]
            # Recorded counts on purpose unlike a word count, so a loader that estimated would show.
            entry = {"messages": list(history), "prompt_tokens": 7 * (5 + (k + t) % 40) + 3}
            entry["osl_tokens"] = 50 + (k * 13 + t) % 3000
            if t % 3 == 0:
                entry["turn_idx"] = t
            if t % 4 == 1:
                entry["tool_ms"] = 10 * t
            if t % 5 == 2:
                entry["human_wait_after_ms"] = 3 * t
            turns.append(entry)
        row = {"session_id": f"{tag}-{k}", "source": tag, "turns": turns}
        if k % 2:
            row["arrival_time_ms"] = 250 * k
        rows.append(row)
    return rows


def fixture_traces():
    """The named traces write_fixtures publishes under STORE: name to (file, rows, format)."""
    mooncake = []
    for i in range(4):
        hash_ids = list(range(i % 3, i % 3 + 1 + i))
        mooncake.append(
            {"timestamp": 10 * i, "input_length": 700 + 300 * i, "output_length": 5 + i, "hash_ids": hash_ids}
        )
    return {
        "swebench-native": ("swebench_native_trajectories.jsonl", trajectory_rows("swe"), TRAJECTORY),
        "terminalbench74": ("terminalbench_qwen_trajectories.jsonl", trajectory_rows("tb"), TRAJECTORY),
        "deepresearch": ("deepresearch_trajectories.jsonl", trajectory_rows("dr"), TRAJECTORY),
        "deepsearch": ("deepsearch_trajectories.jsonl", trajectory_rows("ds"), TRAJECTORY),
        "mooncake": ("conversation_trace.jsonl", mooncake, "jsonl"),
    }


def write_fixtures(root):
    for name, (file, rows, fmt) in fixture_traces().items():
        helpers.publish_trace(Path(root, STORE), name, rows, fmt, file)
        local = Path(root, "data", "mooncake" if name == "mooncake" else "", file)
        local.parent.mkdir(exist_ok=True, parents=True)
        local.write_bytes(helpers.trace_bytes(rows))


class FakeTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"
        return [0] * len(text.split()) if tokenize else text


FAKE_MODULES = {
    "datasets": SimpleNamespace(load_dataset=lambda *a, **k: sharegpt_rows()),
    "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer())),
}


def fixture_config(sidecar=None, **workload):
    # Two agents: the long agent profiles had three eligible fixture sessions. The timeout covers every turn.
    engine, mode = EngineCfg(model="fake-model"), ModeCfg(concurrency=2, warmup=WARMUP, timeout=3600)
    workload_cfg = WorkloadCfg(seed=SEED, **workload)
    return Config(engine=engine, workload=workload_cfg, mode=mode, hardware=HardwareCfg(), trace=sidecar)


def trace_config(name, max_turn_index=None):
    """A Config replaying the fixture's named trace as the loader resolves it: pinned, with its sidecar."""
    file, rows, fmt = fixture_traces()[name]
    sidecar = helpers.trace_sidecar(name, helpers.trace_bytes(rows), fmt, file)
    kind, pinned = "sessions" if fmt == TRAJECTORY else "live", f"{name}@{sidecar['sha256']}"
    return fixture_config(sidecar, kind=kind, trace=pinned, trace_root=STORE, max_turn_index=max_turn_index)


def row(r):
    """A request's fields in the order the pinned digests hashed them."""
    sent = [r.prompt_token_ids, r.prompt_len, r.order, r.output_length, r.max_tokens, r.session_id, r.turn]
    return sent + [r.arrival_ts, r.seed, r.source, r.messages, r.metadata]


def digest(trace):
    meta = trace.source_meta()
    if trace.named:
        meta.pop("path")  # the trace cache's, a temp dir here
    record = {
        "requests": [row(r) for r in trace.requests()],
        "warmup": [row(r) for r in trace.warmup_requests(WARMUP)],
        "source_meta": meta,
        "max_turns": getattr(trace, "max_turns", None),
        "replies": {str(k): v for k, v in getattr(trace, "replies", {}).items()},
        "sessions": [[r.order for r in s] for s in trace.sessions()] if hasattr(trace, "sessions") else None,
    }
    return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()[:16]


@contextlib.contextmanager
def fixture_cwd():
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, FAKE_MODULES), helpers.trace_cache():
        write_fixtures(td)
        os.chdir(td)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                yield
        finally:
            os.chdir(old)


def build_named(name, concurrency=2, **workload):
    cfg = trace_config(name)
    mode = dataclasses.replace(cfg.mode, concurrency=concurrency)
    cfg = dataclasses.replace(cfg, workload=dataclasses.replace(cfg.workload, **workload), mode=mode)
    with fixture_cwd():
        return runner.build_trace(cfg)


def pinned_build(name, max_turn_index=None):
    if name in PROFILES:
        kind = "sessions" if PROFILES[name].dataset in MULTI_TURN else "live"
        cfg = fixture_config(kind=kind, source=name, num_requests=NUM_REQUESTS, max_turn_index=max_turn_index)
        trace = runner.build_trace(cfg)
    else:
        trace = runner.build_trace(trace_config(name, max_turn_index))
    return trace.workload_hash(), digest(trace)


def runnable():
    return sorted(name for name, p in PROFILES.items() if not p.refused) + sorted(fixture_traces())


class SessionSamples(unittest.TestCase):
    def test_num_sessions_sizes_a_sample_the_same_at_every_concurrency_or_is_refused_past_the_file(self):
        builds = [build_named("swebench-native", concurrency) for concurrency in (1, 2, 4)]
        self.assertEqual(len({(tuple(t.sample), t.source_meta()["sample_digest"]) for t in builds}), 1)
        self.assertEqual(len(build_named("swebench-native", num_sessions=3).sessions()), 3)
        for kw, refusal in (
            ({"num_sessions": 50}, "eligible sessions, fewer than the 50 asked for"),
            ({"concurrency": 64}, "sessions cannot keep 64 agents busy at once"),
        ):
            with self.subTest(refusal), self.assertRaisesRegex(ValueError, refusal):
                build_named("swebench-native", **kw)


class ProfileHashPins(unittest.TestCase):
    def test_every_runnable_profile_and_named_trace_builds_its_pinned_trace(self):
        self.assertEqual(sorted(PINS), sorted(runnable() + ["cut"]))
        with fixture_cwd():
            got = {name: pinned_build(name) for name in runnable()}
            got["cut"] = pinned_build("swebench-native", max_turn_index=3)
        for name, pin in PINS.items():
            with self.subTest(profile=name):
                self.assertEqual(got[name], pin)

    def test_removed_profiles_still_cut_pinned(self):
        # The readers replay a named trace whole; the windows the removed profiles set still give the same requests.
        with fixture_cwd():
            for name, (trace, isl, osl, lo, hi, kind, pinned) in REMOVED_PROFILES.items():
                cfg = trace_config(trace, 3 if name == "cut" else None)
                path = str(Path(STORE, "traces", cfg.trace["file"]))
                dataset = runner.TRAJECTORY_DATASETS[0] if kind == "sessions" else "mooncake-trace"
                mode = "multi-turn" if kind == "sessions" else "single-turn"
                profile = WorkloadProfile(name, isl, osl, dataset, path, "", mode, True, lo, hi)
                cfg = dataclasses.replace(cfg, workload=dataclasses.replace(cfg.workload, num_requests=NUM_REQUESTS))
                with self.subTest(profile=name):
                    self.assertEqual(runner.profile_trace(cfg, profile).workload_hash(), pinned)

    def test_an_unknown_profile_key_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.yaml"
            path.write_text("x:\n  isl_tokens: 1\n  osl_tokens: 1\n  dataset: test\n  isl: 3\n")
            with self.assertRaisesRegex(ValueError, r"w.yaml: x: unknown profile key\(s\) \['isl'\]"):
                live.load_profiles(path)


class Sidecars(unittest.TestCase):
    def test_sidecar_schema(self):
        sidecar = helpers.trace_sidecar("t", b"{}\n", "jsonl")
        key = traces.sidecar_key("t.jsonl")
        self.assertEqual(traces.check_sidecar(dict(sidecar), key), sidecar)
        trajectory = {"format": TRAJECTORY, "endpoint": traces.FORMATS[TRAJECTORY], "prefix_caching_required": False}
        for change, why in (
            ({"extra": 1}, "its keys must be name, file"),
            ({"file": "other.jsonl"}, "is not the trace file beside it"),
            ({"name": "T"}, "name is not a-z"),
            ({"sha256": "ABC"}, "sha256 is not 64 lowercase hex digits"),
            ({"bytes": True}, "bytes is not a size"),
            ({"format": "csv"}, "format is not trajectory or jsonl"),
            ({"endpoint": "/v1/chat/completions"}, "endpoint is not /v1/completions"),
            ({"prefix_caching_required": "yes"}, "prefix_caching_required is not true or false"),
            (trajectory, "prefix_caching_required is false, but a trajectory's sessions"),
            ({"collected": "x"}, "collected is not an object or null"),
            ({"status": "draft"}, "status is not live or retired"),
            ({"retired_reason": 1}, "retired_reason is not text or null"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ConfigError, why):
                traces.check_sidecar({**sidecar, **change}, key)
        retired = {**sidecar, "file": "retired/t.jsonl"}
        with self.assertRaisesRegex(ConfigError, "status is live, but its file is under traces/retired/"):
            traces.check_sidecar(retired, traces.sidecar_key(retired["file"]))
        for file in (
            "./retired/t.jsonl",
            "retired/c/extra/t.jsonl",
            "*t.jsonl",
            "t.jsonl\n" + "e" * 64 + "  forged.jsonl",
        ):
            with self.subTest(file=file), self.assertRaisesRegex(ConfigError, "must be <file> or retired/<file>"):
                traces.check_sidecar({**sidecar, "file": file}, traces.sidecar_key(file))

    def test_trace_spec_and_root(self):
        self.assertEqual(traces.parse_spec("tb.89-v2"), ("tb.89-v2", None))
        self.assertEqual(traces.parse_spec("t@0123abcd"), ("t", "0123abcd"))
        for bad in ("T", "t@0123abc", "t@0123ABCD", "-t", "t@"):
            with self.subTest(bad), self.assertRaisesRegex(ConfigError, "is not <name> or <name>@<sha256>"):
                traces.parse_spec(bad)
        with self.assertRaisesRegex(ConfigError, "use s3://<bucket>"):
            traces.TraceSource.from_root("gs://b/traces")
        self.assertIsInstance(traces.TraceSource.from_root("data"), traces.LocalFolder)


class TraceFetch(P4Case):
    def setUp(self):
        super().setUp()
        self.root = self.tmp / "store"

    def publish(self, name, file, token, status="live"):
        rows = [{"prompt_token_ids": [token, 42], "output_length": 3}]
        return helpers.publish_trace(self.root, name, rows, "jsonl", file, status), helpers.trace_bytes(rows)

    def fetch(self, ref):
        return ("fetch", ref, "--root", self.root)

    def assertFetches(self, ref, meta, raw):
        cached = self.cache / "qbench" / "traces" / meta["sha256"]
        self.assertIn(str(cached), self.assertSuccess(*self.fetch(ref)))
        self.assertEqual(cached.read_bytes(), raw)

    def test_names_and_pins_resolve(self):
        a, raw_a = self.publish("duo", "one.jsonl", 101)
        self.assertFetches("duo", a, raw_a)
        b, raw_b = self.publish("duo", "two.jsonl", 202)
        self.assertRefusal(self.fetch("duo"), "duo has 2 live versions")
        self.assertFetches("duo@" + b["sha256"][:8], b, raw_b)
        self.assertFetches("duo@" + a["sha256"], a, raw_a)
        for pin in (b["sha256"][:7], "ffffffff"):
            self.assertRefusal(self.fetch("duo@" + pin), "duo")
        old, raw = self.publish("history", "retired/october/old.jsonl", 77, status="retired")
        self.assertRefusal(self.fetch("history"), "has no live version, only retired ones")
        self.assertFetches("history@" + old["sha256"][:8], old, raw)
        live_meta, live_raw = self.publish("history", "new.jsonl", 88)
        self.assertFetches("history", live_meta, live_raw)
        bad = dict(live_meta, name="bad", file="bad.jsonl", format=["jsonl"])
        (self.root / "traces" / ".qbench" / "bad.jsonl.json").write_text(json.dumps(bad))
        (self.root / "traces/.qbench/README").write_text("stray")
        (self.root / "traces/.qbench/junk.json").write_text("malformed")
        self.assertFetches("history", live_meta, live_raw)
        self.assertRefusal(self.fetch("bad"), "sidecar traces/.qbench/bad.jsonl.json: format is not")

    def test_bad_bytes_never_cached(self):
        meta, raw = self.publish("check", "c.jsonl", 101)
        file, cached = self.root / "traces" / "c.jsonl", self.cache / "qbench" / "traces" / meta["sha256"]
        for corrupt, why in (
            (raw.replace(b"101", b"102"), f"is not {meta['sha256']}, its sidecar's"),
            (raw + b"\n", f"{len(raw) + 1} bytes, not the {len(raw)} its sidecar declares"),
        ):
            file.write_bytes(corrupt)
            self.assertRefusal(self.fetch("check"), why)
            self.assertFalse(cached.exists())
        file.write_bytes(raw)
        self.assertFetches("check", meta, raw)
        cached.write_bytes(raw.replace(b"101", b"102"))
        self.assertFetches("check", meta, raw)

    def test_concurrent_fetch_part_files(self):
        meta, _ = self.publish("pair", "p.jsonl", 101)
        source = traces.TraceSource.from_root(str(self.root))
        sidecar, real, both = source.resolve("pair"), source.download, threading.Barrier(2, timeout=10)
        with mock.patch.object(source, "download", side_effect=lambda key, dest: (real(key, dest), both.wait())):
            with ThreadPoolExecutor(2) as pool:
                got = list(pool.map(lambda _: source.fetch(sidecar), range(2)))
        self.assertEqual(got, [self.cache / "qbench" / "traces" / meta["sha256"]] * 2)


ROOT = Path(__file__).resolve().parents[2]


def build_module():
    spec = importlib.util.spec_from_file_location("build_trajectories", ROOT / "data" / "build_trajectories.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return build


class NativeTrajectoryBuilders(unittest.TestCase):
    def test_swebench_native_takes_each_steps_counts_from_the_request_sidecar(self):
        call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
        messages = [
            {"role": "system", "content": "you are an agent"},
            {"role": "user", "content": "fix the bug"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call],
                "reasoning_content": "list first",
                "function_call": None,
                "extra": {"response": {"id": "x"}},
            },
            {"role": "tool", "tool_call_id": "c1", "content": "a.py", "extra": {"returncode": 0}},
            {"role": "assistant", "content": "done"},
        ]
        sidecar = [
            {
                "turn_idx": 1,
                "prompt_tokens": 900,
                "completion_tokens": 300,
                "run_id": "run-1",
                "t_request_sent": 12.5,
                "t_response_done": 14.0,
            },
            {
                "turn_idx": 0,
                "prompt_tokens": 500,
                "completion_tokens": 40,
                "run_id": "run-1",
                "t_request_sent": 8.0,
                "t_response_done": 10.0,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "astropy__astropy-1"
            run.mkdir()
            (run / "x.traj.json").write_text(json.dumps({"messages": messages}))
            (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sidecar))
            session = build_module().swebench_native_session(run)
            (run / "requests.jsonl").write_text(json.dumps(sidecar[0]) + "\n")
            self.assertIsNone(build_module().swebench_native_session(run), "one sidecar row for two model calls")
        self.assertEqual(
            (session["session_id"], session["run"], session["num_turns"]), ("astropy__astropy-1", "run-1", 2)
        )
        self.assertEqual(
            [(t["prompt_tokens"], t["osl_tokens"], t["tool_ms"]) for t in session["turns"]],
            [(500, 40, 2500.0), (900, 300, 0.0)],  # 10.0 s reply end to 12.5 s next send; nothing after the last
        )
        # The request as mini-swe-agent sent it: native tool call, tool result and reasoning, no "extra", no nulls.
        self.assertEqual(
            session["turns"][1]["messages"][2:],
            [
                {"role": "assistant", "content": "", "tool_calls": [call], "reasoning_content": "list first"},
                {"role": "tool", "tool_call_id": "c1", "content": "a.py"},
            ],
        )
        self.assertEqual(session["tools"], [build_module().MINI_SWE_AGENT_BASH_TOOL])

    def test_terminalbench_atif_takes_each_steps_counts_from_its_metrics(self):
        steps = [
            {"source": "user", "message": "the task"},
            {
                "source": "agent",
                "message": "Analysis: fresh shell, é\nPlan: list files",
                "metrics": {"prompt_tokens": 700, "completion_tokens": 120},
                "tool_calls": [
                    {"function_name": "bash_command", "arguments": {"keystrokes": "ls\n", "duration": 0.1}},
                    {"function_name": "mark_task_complete", "arguments": {}},
                ],
                "observation": {"results": [{"content": "a b"}]},
            },
            {"source": "agent", "message": "ok", "metrics": {"prompt_tokens": 850, "completion_tokens": 9}},
        ]
        telemetry = [
            {"kind": "model", "turn_id": 1, "model_start": 100.0, "model_end": 102.0},
            {"kind": "tool", "turn_id": 1, "tool_start": 102.1, "tool_end": 103.0},
            {"kind": "model", "turn_id": 2, "model_start": 103.5, "model_end": 104.0},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "job-1" / "task__trial" / "agent" / "trajectory.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"session_id": "s-1", "steps": steps}))
            bare = build_module().atif_session(path, "terminalbench")
            path.with_name("telemetry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in telemetry))
            session = build_module().atif_session(path, "terminalbench")
            steps[2]["metrics"] = {}
            path.write_text(json.dumps({"session_id": "s-1", "steps": steps}))
            self.assertIsNone(build_module().atif_session(path, "terminalbench"), "a step without metrics")
        self.assertEqual((session["session_id"], session["run"], session["num_turns"]), ("s-1", "job-1", 2))
        self.assertEqual([(t["prompt_tokens"], t["osl_tokens"]) for t in session["turns"]], [(700, 120), (850, 9)])
        # 102.0 s model end to 103.5 s next model start; nothing after the last call. Without telemetry, no waits.
        self.assertEqual([t["tool_ms"] for t in session["turns"]], [1500.0, 0.0])
        self.assertTrue(session["recorded_waits"])
        self.assertFalse(bare["recorded_waits"])
        self.assertNotIn("tool_ms", bare["turns"][0])
        # terminus-2's JSON reply, indented, raw unicode; task_complete only when the step marked it.
        body = {
            "analysis": "fresh shell, é",
            "plan": "list files",
            "commands": [{"keystrokes": "ls\n", "duration": 0.1}],
        }
        reply = json.dumps({**body, "task_complete": True}, indent=2, ensure_ascii=False)
        self.assertEqual(
            session["turns"][1]["messages"],
            [
                {"role": "user", "content": "the task"},
                {"role": "assistant", "content": reply},
                {"role": "user", "content": "a b"},
            ],
        )


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def profile_config(name, kind, max_turn_index=None):
    return Config(
        engine=EngineCfg(model="fake-model"),
        hardware=HardwareCfg(),
        workload=WorkloadCfg(
            kind=kind, source=name, seed=SEED, num_requests=NUM_REQUESTS, max_turn_index=max_turn_index
        ),
        # Two agents: the long agent profiles have three eligible fixture sessions.
        mode=ModeCfg(concurrency=2, warmup=WARMUP),
    )


class RealTraceTest(unittest.TestCase):
    def test_supports_spec_only_with_real_assistant_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            plain = RealTrace.from_jsonl(write_jsonl(td, [{"prompt_token_ids": [1, 2]}]))
            self.assertFalse(plain.supports_spec)
            self.assertEqual(plain.source_meta()["text_mode"], "synthetic")
            real = RealTrace.from_jsonl(
                write_jsonl(td, [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3], "output_token_ids": [4, 5]}])
            )
            self.assertTrue(real.supports_spec)
            self.assertEqual(real.source_meta()["text_mode"], "real")


class ArrivalTest(unittest.TestCase):
    def test_spec_strings_give_the_generator_schedules(self):
        for seed in (0, 7, 42):
            self.assertEqual(parse_arrival("poisson:2.0", 50, seed), poisson_arrivals(50, 2.0, seed))
            self.assertEqual(parse_arrival("ramp:0.3:3.0", 50, seed), ramp_arrivals(50, 0.3, 3.0, seed))
        self.assertEqual(parse_arrival("steady", 3), [0.0, 0.0, 0.0])


class GridTraceTest(unittest.TestCase):
    CELLS = [(64, 2), (128, 3), (1000, 1)]

    STEPS = [10, 20, 40]

    def test_grid_hash_covers_every_request(self):
        grid = GridTrace(self.CELLS, self.STEPS, "distinct", 4096)
        self.assertEqual(grid.workload_hash(), GridTrace(self.CELLS, self.STEPS, "distinct", 4096).workload_hash())
        self.assertNotEqual(grid.workload_hash(), GridTrace(self.CELLS, [10, 20, 41], "distinct", 4096).workload_hash())


class SessionTraceTest(unittest.TestCase):
    def test_sessions_group_by_id_and_order_by_turn(self):
        with tempfile.TemporaryDirectory() as td:
            trace = SessionTrace.from_jsonl(
                write_jsonl(
                    td,
                    [
                        {"prompt_token_ids": [1], "session_id": "b", "turn": 1},
                        {"prompt_token_ids": [2], "session_id": "a", "turn": 0},
                        {"prompt_token_ids": [3], "session_id": "b", "turn": 0},
                    ],
                )
            )
        self.assertIsInstance(trace, SessionTrace)
        self.assertEqual([[r.prompt_token_ids[0] for r in s] for s in trace.sessions()], [[3, 1], [2]])
        self.assertEqual(trace.pacing, TurnPacing())
        trace.pacing = TurnPacing(pacing="interleaved", tool_wait_ms=50.0)
        self.assertEqual(trace.source_meta()["pacing"], "interleaved")
        self.assertEqual(trace.source_meta()["sessions"], 2)


class MultiTurn(unittest.TestCase):
    def build(self, **kw):
        sessions = []
        for s in range(3):
            turns = [
                {
                    "turn_idx": t,
                    "messages": [{"role": "user", "content": f"s{s} t{t}"}],
                    "prompt_tokens": 20 + t,
                    "osl_tokens": 2,
                    "tool_ms": 5,
                }
                for t in range(13 + s)
            ]
            sessions.append({"session_id": f"S{s}", "arrival_time_ms": 100 * s, "turns": turns})
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = write_rows(Path(td.name) / "t.jsonl", sessions)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            trace = TrajectorySessionTrace(path, min_turns=13, num_sessions=3, **kw)
        return trace, out.getvalue()

    def test_sessions_carry_turns_arrivals_and_waits(self):
        trace, out = self.build(warmup=4, pacing=TurnPacing("interleaved"))
        self.assertIn("Loaded 3 sessions, max 15 turns per session", out)
        for turns in trace.sessions():
            sid = turns[0].session_id
            source = int(turns[0].metadata["source_session_id"][1:])
            self.assertEqual([r.messages[0]["content"] for r in turns], [f"s{source} t{t}" for t in range(13 + source)])
            self.assertEqual([r.turn for r in turns], list(range(len(turns))))
            self.assertEqual(turns[0].arrival_ts, source / 10.0)
            self.assertIsNone(turns[1].arrival_ts)
            self.assertEqual(turns[2].metadata["tool_wait_after_ms"], 5.0)
            self.assertEqual(trace.replies[sid], [])
        self.assertEqual(trace.pacing.pacing, "interleaved")
        self.assertEqual(trace.max_turns, 15)
        firsts = [s[0].messages for s in trace.sessions()]
        self.assertEqual([r.messages for r in trace.warmup_requests(4)], firsts + [trace.sessions()[0][1].messages])
        self.assertEqual([r.order for r in trace.warmup_requests(4)], [0, 1, 2, 3])


class RealTraceWorkloadTests(unittest.TestCase):
    def test_trace_request_id_encodes_benchmark_dimensions(self):
        request_id = make_trace_request_id(
            profile_name="swebench-multiturn-synth",
            concurrency=320,
            session_id=7,
            turn_index=2,
            request_index=647,
        )

        self.assertEqual(
            request_id,
            "agenticbench__p=swebench-multiturn-synth__c=320__t=2__s=7__i=647",
        )

    def test_trajectory_turn_without_recorded_counts_is_refused(self):
        session = {
            "session_id": "trace-4",
            "turns": [{"turn_idx": 0, "messages": [{"role": "user", "content": words(50)}], "osl_tokens": 20}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(session) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError) as e:
                TrajectorySessionTrace(str(path), min_turns=1, num_sessions=1)
        self.assertIn("session trace-4 turn 0 has no recorded prompt_tokens", str(e.exception))


class ProfileRegistryTests(unittest.TestCase):
    def test_profiles_are_the_yaml_entries(self):
        self.assertEqual(
            sorted(PROFILES),
            [
                "chat-multiturn-short",
                "chat-singleturn",
                "coding-singleturn",
                "deepresearch-multiturn",
                "deepsearch-multiturn",
                "mooncake-trace",
                "swebench-qwen-multiturn-long",
                "swebench-qwen-multiturn-medium",
                "terminalbench-qwen-multiturn-long",
                "terminalbench-qwen-multiturn-medium",
                "test",
            ],
        )

    def test_dropped_profile_fields_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.yaml"
            path.write_text("x:\n  isl_tokens: 1\n  osl_tokens: 1\n  dataset: test\n  description: d\n")
            with self.assertRaisesRegex(ValueError, r"unknown profile key\(s\) \['description'\]"):
                load_profiles(path)

    def test_site_packages_install_names_the_editable_fix(self):
        with tempfile.TemporaryDirectory() as td:
            shutil.copytree(
                Path(runner.__file__).parent,
                Path(td) / "site-packages" / "quettabench",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            proc = subprocess.run(
                [sys.executable, "-c", "import quettabench.workloads.live"],
                cwd=td,
                env={**os.environ, "PYTHONPATH": f"{td}/site-packages"},
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("configs/workloads.yaml not found", proc.stderr)
        self.assertIn("pip install -e .", proc.stderr)

    def test_listings_hide_inactive_profiles(self):
        self.assertEqual(active_profiles(), ["mooncake-trace"])
        with self.assertRaises(ValueError) as e:
            get_profile("nope")
        self.assertIn(str(active_profiles()), str(e.exception))

    def test_num_sessions_is_the_profile_or_the_override_never_the_concurrency(self):
        profile = get_profile("swebench-qwen-multiturn-medium")
        self.assertEqual(resolve_multi_turn_num_sessions(profile), (None, "all"))
        self.assertEqual(resolve_multi_turn_num_sessions(profile, 5), (5, "cli"))
        sized = dataclasses.replace(profile, num_sessions=8)
        self.assertEqual(resolve_multi_turn_num_sessions(sized), (8, "profile"))
        self.assertEqual(resolve_multi_turn_num_sessions(sized, 5), (5, "cli"))

    def test_run_metadata_names_the_file_by_its_digest(self):
        cfg = profile_config("swebench-qwen-multiturn-medium", "sessions")
        with fixture_cwd():
            trace = runner.build_trace(cfg)
            digest = hashlib.sha256(Path("data/swebench_native_trajectories.jsonl").read_bytes()).hexdigest()
        self.assertEqual(trace.source_meta()["file_sha256"], digest)
        self.assertFalse(trace.live_replies)


class StratifiedOrder(unittest.TestCase):
    def build(self, stratified, num_sessions=None):
        cfg = profile_config("deepsearch-multiturn", "sessions")
        cfg = dataclasses.replace(
            cfg, workload=dataclasses.replace(cfg.workload, stratified=stratified, num_sessions=num_sessions)
        )
        with fixture_cwd():
            return runner.build_trace(cfg)

    def test_the_order_round_robins_the_strata_and_the_sample_is_the_same_set(self):
        plain, ordered = self.build(False), self.build(True)
        self.assertEqual(sorted(plain.sample), sorted(ordered.sample))
        self.assertNotEqual(plain.sample, ordered.sample)
        strata = ordered.source_meta()["strata"]
        self.assertEqual(sum(strata.values()), len(ordered.sample))
        self.assertIsNone(plain.source_meta()["strata"])
        # The first sessions come one from each stratum before any stratum repeats.
        sessions = ordered.sessions()
        keys = [
            f"turns_q{quartile([len(s) for s in sessions], len(s))}."
            f"prompt_q{quartile([s[-1].metadata['planned_total_context_tokens'] for s in sessions], s[-1].metadata['planned_total_context_tokens'])}"
            for s in sessions
        ]
        first = keys[: len(strata)]
        self.assertEqual(len(set(first)), len(first))

    def test_with_num_sessions_each_stratum_contributes_its_share(self):
        ordered = self.build(True, num_sessions=6)
        whole = self.build(True).source_meta()["strata"]
        taken = ordered.source_meta()["strata"]
        self.assertEqual(sum(taken.values()), 6)
        for key, n in taken.items():
            self.assertLessEqual(abs(n - 6 * whole[key] / sum(whole.values())), 1.0)


class ToolSchemas(unittest.TestCase):
    TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]

    def test_a_session_tool_schema_reaches_every_turn(self):
        session = {
            "session_id": "s",
            "tools": self.TOOLS,
            "turns": [
                {"messages": [{"role": "user", "content": "a"}], "prompt_tokens": 5, "osl_tokens": 3},
                {"messages": [{"role": "user", "content": "b"}], "prompt_tokens": 9, "osl_tokens": 3},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(session) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                trace = TrajectorySessionTrace(str(path), min_turns=1, num_sessions=1)
        self.assertEqual([r.tools for r in trace.sessions()[0]], [self.TOOLS, self.TOOLS])


class TestTrajectoryWaitFields(unittest.TestCase):
    def test_human_alias(self):
        md = turn_wait_metadata({"human_wait_ms": 80})
        self.assertEqual(md["human_wait_after_ms"], 80.0)

    def test_arrival_aliases(self):
        self.assertEqual(session_arrival_ms({}), 0.0)
        self.assertEqual(session_arrival_ms({"arrival_time": 1500}), 1500.0)
        self.assertEqual(session_arrival_ms({"arrival_time_ms": 200}), 200.0)


class TestTrajectoryLoadWaits(unittest.TestCase):
    def test_loads_tool_ms_and_arrival(self):
        payload = {
            "session_id": "s1",
            "source": "test",
            "arrival_time_ms": 2500,
            "turns": [
                {
                    "turn_idx": 0,
                    "messages": [{"role": "user", "content": "hello world " * 20}],
                    "prompt_tokens": 40,
                    "osl_tokens": 8,
                    "tool_ms": 40,
                },
                {
                    "turn_idx": 1,
                    "messages": [
                        {"role": "user", "content": "hello world " * 20},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "next " * 20},
                    ],
                    "prompt_tokens": 70,
                    "osl_tokens": 8,
                    "human_ms": 90,
                },
                {
                    "turn_idx": 2,
                    "messages": [{"role": "user", "content": "third " * 20}],
                    "prompt_tokens": 25,
                    "osl_tokens": 8,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "traj.jsonl"
            path.write_text(json.dumps(payload) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                trace = TrajectorySessionTrace(str(path), min_turns=3, max_turns=10, num_sessions=1)
            session = trace.sessions()[0]
            self.assertEqual(session[0].arrival_ts, 2.5)
            self.assertEqual(session[0].metadata["tool_wait_after_ms"], 40.0)
            self.assertEqual(session[1].metadata["human_wait_after_ms"], 90.0)


class TestConfigDefaults(unittest.TestCase):
    def test_turn_pacing_defaults_to_per_session(self):
        w = WorkloadCfg()
        self.assertEqual(w.pacing, "per-session")
        self.assertEqual(w.tool_wait_ms, 0.0)
        self.assertEqual(w.human_wait_ms, 0.0)
        self.assertFalse(w.use_recorded_waits)
        self.assertFalse(w.use_recorded_arrivals)
        self.assertEqual(ModeCfg().load, "closed")


if __name__ == "__main__":
    unittest.main()
