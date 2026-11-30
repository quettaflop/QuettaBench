"""Traces, arrivals, grid prompts, pacing, profiles and pinned content hashes."""

import asyncio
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
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import numpy as np

from quettabench import runner
from quettabench.config.schema import Config, ConfigError, EngineCfg, HardwareCfg, ModeCfg, WorkloadCfg
from quettabench.modes.serve import make_trace_request_id
from quettabench.workloads.agentx import (
    BLOCK_TOKENS,
    COLD_BLOCKS_PER_SLICE,
    AgentxSessionTrace,
    BlockBodies,
    IdleGapWarp,
    block_tokens,
)
from quettabench.workloads.arrival import (
    parse_arrival,
    poisson_arrivals,
    ramp_arrivals,
    rebase_arrivals,
)
from quettabench.workloads.base import Request, request_digest, workload_hash
from quettabench.workloads.grid import GridTrace, clone_ids, take
from quettabench.workloads.live import (
    PROFILES,
    TOKEN_ID_HIGH,
    TOKEN_ID_LOW,
    MooncakeTrace,
    PromptJsonlTrace,
    RealTrace,
    ShareGPTTrace,
    WorkloadProfile,
    active_profiles,
    fill_tail,
    get_profile,
    load_profiles,
)
from quettabench.workloads.plan import freeze, sent_digest
from quettabench.workloads.sessions import (
    LoadedSessionTrace,
    MultiTurnSession,
    SessionTrace,
    Subagent,
    TrajectorySessionTrace,
    TurnPacing,
    cut_subagents,
    inter_turn_wait_s,
    play,
    quartile,
    resolve_multi_turn_num_sessions,
    session_arrival_ms,
    turn_wait_metadata,
)
from tests.contracts import helpers

ROOT = Path(__file__).resolve().parents[2]


def write_jsonl(td, rows):
    p = Path(td) / "t.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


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

    def test_jsonl_preserves_explicit_zero_output_length_in_each_request_format(self):
        with tempfile.TemporaryDirectory() as td:
            for shape in ({"prompt_token_ids": [0, 1]}, {"prompt_len": 2}, {"input_length": 2}):
                path = write_jsonl(td, [{**shape, "output_length": 0}])
                self.assertEqual(RealTrace.from_jsonl(path).requests()[0].output_length, 0)

    def test_jsonl_refuses_malformed_token_fields_by_file_and_line(self):
        good = {"prompt_token_ids": [0, 1], "output_token_ids": [3]}
        for field, value in (
            ("prompt_token_ids", "xy"),
            ("prompt_token_ids", 1),
            ("prompt_token_ids", [True]),
            ("output_token_ids", [-1]),
            ("prompt_len", 1.5),
            ("output_length", -2),
        ):
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as td:
                path = write_jsonl(td, [good, {**good, field: value}])
                with self.assertRaisesRegex(ValueError, rf"{path}:2: .*{field}"):
                    RealTrace.from_jsonl(path)

    def test_empty_file_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                RealTrace.from_jsonl(write_jsonl(td, []))


class ArrivalTest(unittest.TestCase):
    def test_spec_strings_give_the_generator_schedules(self):
        for seed in (0, 7, 42):
            self.assertEqual(parse_arrival("poisson:2.0", 50, seed), poisson_arrivals(50, 2.0, seed))
            self.assertEqual(parse_arrival("ramp:0.3:3.0", 50, seed), ramp_arrivals(50, 0.3, 3.0, seed))
        self.assertEqual(parse_arrival("steady", 3), [0.0, 0.0, 0.0])

    def test_unknown_spec_is_refused(self):
        with self.assertRaises(ValueError):
            parse_arrival("gamma:2", 4)

    def test_rebase_shifts_by_the_earliest_and_a_missing_time_is_zero(self):
        self.assertEqual(rebase_arrivals([5.0, 6.0, 9.0], speed=2.0), [0.0, 0.5, 2.0])
        self.assertEqual(rebase_arrivals([5.0, None, 7.0], speed=1.0), [5.0, 0.0, 7.0])
        self.assertEqual(rebase_arrivals([None, 3.0], speed=1.0), [0.0, 3.0])


class GridTraceTest(unittest.TestCase):
    CELLS = [(64, 2), (128, 3), (1000, 1)]
    STEPS = [10, 20, 40]

    def test_cells_over_maxlen_carry_no_requests(self):
        grid = GridTrace(self.CELLS, self.STEPS, "distinct", maxlen=1040)
        self.assertEqual(grid.cells_over_maxlen, [(1000, 1)])
        reqs = grid.requests()
        self.assertEqual(len(reqs), (2 + 3) * len(self.STEPS))
        self.assertEqual(sorted({r.output_length for r in reqs}), self.STEPS)
        self.assertEqual({r.prompt_len for r in reqs}, {64, 128})

    def test_prompt_modes(self):
        distinct, _ = GridTrace(self.CELLS, self.STEPS, "distinct", 4096).cell_prompts(64, 2)
        self.assertEqual(distinct[1][:3], [11, 12, 13])
        clone, _ = GridTrace(self.CELLS, self.STEPS, "clone", 4096).cell_prompts(64, 2)
        self.assertEqual(clone, [clone_ids(64)] * 2)
        with tempfile.TemporaryDirectory() as td:
            trace = RealTrace.from_jsonl(write_jsonl(td, [{"prompt_token_ids": [7] * 80}]))
        ids, cycled = GridTrace(self.CELLS, self.STEPS, "trace", 4096, trace=trace).cell_prompts(64, 2)
        self.assertTrue(cycled)
        self.assertEqual(ids, [[7] * 64] * 2)

    def test_corpus_windows_need_a_file(self):
        with self.assertRaises(ValueError):
            GridTrace(self.CELLS, self.STEPS, "corpus", 4096).cell_prompts(64, 1)
        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / "c.txt"
            corpus.write_text("abcdef")
            grid = GridTrace(
                self.CELLS,
                self.STEPS,
                "corpus",
                4096,
                corpus_path=corpus,
                tokenizer=lambda: lambda text: {"input_ids": [ord(c) for c in text]},
            )
            ids, _ = grid.cell_prompts(8, 1)
        self.assertEqual(ids, [[97, 98, 99, 100, 101, 102, 97, 98]])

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


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def config(source, kind="live"):
    return Config(
        engine=EngineCfg(), workload=WorkloadCfg(kind=kind, source=source), mode=ModeCfg(), hardware=HardwareCfg()
    )


class SingleTurn(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_warmup_draws_come_first_without_a_rewind(self):
        path = write_rows(
            self.dir / "c.jsonl", [{"system": "s", "user": f"u{i}", "osl_tokens": 2 + i} for i in range(9)]
        )
        source = PromptJsonlTrace(path, seed=5)
        drawn = [source.get_next_request() for _ in range(9)]
        trace = PromptJsonlTrace(path, seed=5).draw(7, warmup=2)
        self.assertEqual([r.messages for r in trace.warmup_requests(2)], [d.messages for d in drawn[:2]])
        self.assertEqual([r.messages for r in trace.requests()], [d.messages for d in drawn[2:]])
        self.assertEqual([r.max_tokens for r in trace.requests()], [d.max_tokens for d in drawn[2:]])
        self.assertEqual([r.order for r in trace.requests()], list(range(7)))

    def test_more_draws_than_rows_are_refused_rather_than_repeated(self):
        path = write_rows(self.dir / "r.jsonl", [{"system": "s", "user": f"u{i}", "osl_tokens": 3} for i in range(4)])
        self.assertEqual(len(PromptJsonlTrace(path).draw(3, warmup=1).requests()), 3)
        with self.assertRaisesRegex(ValueError, "3 requests and 2 warmup from 4 rows would repeat prompts"):
            PromptJsonlTrace(path).draw(3, warmup=2)

    def test_a_replayed_file_that_is_not_the_manifests_is_refused_unless_unverified(self):
        cfg = profile_config("swebench-qwen-multiturn-medium", "sessions")
        with fixture_cwd():
            data = Path("data")
            actual = hashlib.sha256((data / "swebench_native_trajectories.jsonl").read_bytes()).hexdigest()
            files = {"swebench_native_trajectories.jsonl": {"sha256": "0" * 64}}
            (data / "MANIFEST.json").write_text(json.dumps({"files": files}))
            with self.assertRaisesRegex(ConfigError, f"sha256 {actual[:12]} is not .*'s 000000000000"):
                runner.build_trace(cfg)
            loose = runner.build_trace(cfg, allow_unverified=True).manifest
            files["swebench_native_trajectories.jsonl"]["sha256"] = actual
            (data / "MANIFEST.json").write_text(json.dumps({"files": files}))
            listed = runner.build_trace(cfg).manifest
            unlisted = runner.build_trace(profile_config("deepsearch-multiturn", "sessions")).manifest
        self.assertEqual((loose["comparable"], loose["sha256"], loose["expected"]), (False, actual, "0" * 64))
        self.assertEqual((listed["listed"], listed["comparable"]), (True, True))
        # Unlisted runs, but nothing pins what the file held, so it compares with nothing.
        self.assertEqual(
            unlisted,
            {
                "file": "data/deepsearch_trajectories.jsonl",
                "manifest": "data/MANIFEST.json",
                "listed": False,
                "comparable": False,
            },
        )

    def test_a_profile_with_estimated_output_lengths_is_refused(self):
        for name in ("chat-singleturn", "coding-singleturn"):
            cfg = profile_config(name, "live")
            with self.subTest(name), self.assertRaisesRegex(ConfigError, f"profile {name} cannot run: .*not recorded"):
                runner.build_trace(cfg)

    def test_a_rewindable_trace_restarts_after_warmup(self):
        path = write_rows(
            self.dir / "m.jsonl",
            [{"timestamp": i, "input_length": 30 + i, "output_length": 3, "hash_ids": [i]} for i in range(5)],
        )
        trace = MooncakeTrace(path).draw(5, warmup=3)
        first = trace.requests()[0]
        self.assertEqual(first.prompt_token_ids, trace.warmup_requests(1)[0].prompt_token_ids)
        self.assertEqual(first.prompt_len, 30)
        self.assertEqual(first.metadata["request_index"], 0)

    def test_a_wrapped_lap_follows_the_last_at_the_trace_pace(self):
        path = write_rows(
            self.dir / "m.jsonl",
            [
                {"timestamp": t, "input_length": 30, "output_length": 3, "hash_ids": [i]}
                for i, t in enumerate((1000, 3000, 5000))
            ],
        )
        trace = MooncakeTrace(path).draw(7, warmup=0)
        self.assertEqual([r.arrival_ts for r in trace.requests()], [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0])

    def test_a_wrap_over_a_zero_span_trace_is_refused_under_arrival_trace(self):
        path = write_rows(
            self.dir / "m.jsonl",
            [{"timestamp": 1000, "input_length": 30, "output_length": 3, "hash_ids": [i]} for i in range(3)],
        )
        for arrival, n, refused in (("trace", 4, True), ("trace", 3, False), ("steady", 4, False)):
            cfg = config("mooncake-trace")
            cfg = dataclasses.replace(cfg, workload=dataclasses.replace(cfg.workload, arrival=arrival, num_requests=n))
            with (
                self.subTest(arrival=arrival, n=n),
                mock.patch.object(runner, "single_turn_trace", return_value=MooncakeTrace(path)),
            ):
                if refused:
                    with self.assertRaisesRegex(ConfigError, "span 0 ms"):
                        runner.build_trace(cfg)
                else:
                    self.assertEqual(len(runner.build_trace(cfg).requests()), n)

    def test_messages_and_metadata_never_reach_the_hash(self):
        plain = Request([1, 2], 2, order=0, output_length=4)
        chat = dataclasses.replace(plain, messages=[{"content": "x"}], metadata={"k": 1})
        self.assertEqual(chat.to_dict(), plain.to_dict())
        self.assertEqual(workload_hash([chat]), workload_hash([plain]))

    def test_a_single_turn_file_records_its_sha256_and_meets_its_manifest(self):
        path = write_rows(self.dir / "t.jsonl", [{"prompt_len": 4, "output_length": 2} for _ in range(3)])
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.assertEqual(RealTrace.from_jsonl(path).source_meta()["file_sha256"], actual)
        (self.dir / "MANIFEST.json").write_text(json.dumps({"files": {"t.jsonl": {"sha256": "f" * 64}}}))
        with self.assertRaisesRegex(ConfigError, "is not .*'s ffffffffffff"):
            runner.build_trace(config(path))
        loose = runner.build_trace(config(path), allow_unverified=True)
        self.assertEqual((loose.manifest["comparable"], loose.file_sha256), (False, actual))
        with fixture_cwd():
            drawn = runner.build_trace(config("mooncake-trace"))
            mooncake = hashlib.sha256(Path(drawn.profile.file_path).read_bytes()).hexdigest()
        self.assertEqual(drawn.source_meta()["file_sha256"], mooncake)

    def test_build_names_the_profile(self):
        trace = runner.build_trace(config("test"))
        meta = {"profile": "test", "dataset": "test", "path": "", "file_sha256": None, "reqs": 100}
        self.assertEqual(trace.source_meta(), meta)  # no file, so no digest
        self.assertEqual(trace.requests()[0].max_tokens, 20)

    def test_multi_turn_profile_is_refused_single_turn(self):
        with self.assertRaisesRegex(ValueError, "is multi-turn; run it with workload.kind=sessions"):
            runner.build_trace(config("swebench-qwen-multiturn-medium"))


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

    def test_turns_past_max_turn_index_are_not_in_the_trace(self):
        trace, _ = self.build(max_turn_index=4)
        self.assertEqual({len(t) for t in trace.sessions()}, {5})
        self.assertEqual(trace.max_turns, 15)

    def test_single_turn_profile_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not use a multi-turn dataset"):
            runner.build_trace(config("test", kind="sessions"))


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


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

    def test_sharegpt_dataset_reserves_output_and_safety_margin(self):
        fake_dataset = [
            {
                "conversations": [
                    {"from": "human", "value": words(100)},
                    {"from": "gpt", "value": words(40)},
                ],
            },
            {
                "conversations": [
                    {"from": "human", "value": words(70)},
                    {"from": "gpt", "value": words(30)},
                ],
            },
        ]
        fake_datasets_module = types.SimpleNamespace(load_dataset=lambda *args, **kwargs: fake_dataset)

        with patch.dict(sys.modules, {"datasets": fake_datasets_module}):
            trace = ShareGPTTrace(
                num_prompts=10,
                system_prompt="",
                max_isl_tokens=4096,
                max_osl_tokens=4096,
                min_osl_tokens=1,
                max_total_tokens=180,
                context_safety_margin_tokens=10,
            )

            request = trace.get_next_request()

        self.assertEqual(request.max_tokens, int(30 * 1.35))
        self.assertLessEqual(
            int(70 * 1.35) + request.max_tokens,
            180 - 10,
        )

    def test_sharegpt_dataset_uses_tokenizer_prompt_count_when_available(self):
        fake_dataset = [
            {
                "conversations": [
                    {"from": "human", "value": words(100)},
                    {"from": "gpt", "value": words(40)},
                ],
            },
            {
                "conversations": [
                    {"from": "human", "value": words(70)},
                    {"from": "gpt", "value": words(30)},
                ],
            },
        ]
        fake_datasets_module = types.SimpleNamespace(load_dataset=lambda *args, **kwargs: fake_dataset)

        class FakeTokenizer:
            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                content = " ".join(message["content"] for message in messages)
                return [0] * (180 if "w99" in content else 100)

        fake_transformers_module = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: FakeTokenizer())
        )

        with patch.dict(
            sys.modules,
            {
                "datasets": fake_datasets_module,
                "transformers": fake_transformers_module,
            },
        ):
            trace = ShareGPTTrace(
                num_prompts=10,
                system_prompt="",
                max_isl_tokens=4096,
                max_osl_tokens=4096,
                min_osl_tokens=1,
                max_total_tokens=210,
                context_safety_margin_tokens=10,
                tokenizer_name="fake-tokenizer",
            )

            self.assertEqual(len(trace.samples), 1)
            request = trace.get_next_request()

        self.assertEqual(request.max_tokens, int(30 * 1.35))

    def test_trajectory_dataset_reserves_output_and_safety_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            session = {
                "session_id": "trace-1",
                "source": "unit-trace",
                "turns": [
                    {
                        "turn_idx": 0,
                        "messages": [{"role": "user", "content": words(50)}],
                        "prompt_tokens": 60,
                        "osl_tokens": 20,
                    },
                    {
                        "turn_idx": 1,
                        "messages": [
                            {"role": "user", "content": words(50)},
                            {"role": "assistant", "content": words(20)},
                            {"role": "user", "content": words(20)},
                        ],
                        "prompt_tokens": 100,
                        "osl_tokens": 20,
                    },
                ],
            }
            path.write_text(json.dumps(session) + "\n", encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                trace = TrajectorySessionTrace(
                    str(path),
                    min_turns=1,
                    max_turns=2,
                    num_sessions=1,
                    max_isl_tokens=120,
                    max_osl_tokens=50,
                    context_safety_margin_tokens=10,
                )

            # Budget is 120 - 20 - 10 = 90 prompt tokens: the recorded 60 fits, the recorded 100 does not.
            self.assertEqual(len(trace.sessions()), 1)
            turns = trace.sessions()[0]
            self.assertEqual(len(turns), 1)
            meta = turns[0].metadata
            self.assertEqual(meta["source_session_id"], "trace-1")
            self.assertEqual(meta["source_turn_index"], 0)
            self.assertEqual(meta["trace_content_source"], "unit-trace")
            self.assertEqual(meta["planned_total_context_tokens"], 60)
            self.assertEqual(meta["prompt_token_budget"], 90)
            self.assertTrue(meta["truncated_by_context_limit"])
            self.assertEqual((trace.sessions_cut, trace.sessions_dropped), (1, 0))
            source = trace.source_meta()
            self.assertEqual((source["sessions_cut"], source["sessions_dropped"]), (1, 0))

    def test_trajectory_cut_uses_recorded_counts_not_words(self):
        # Three words that the engine counted as 5000 tokens: the words would fit, the recorded count does not.
        session = {
            "session_id": "trace-3",
            "source": "unit-trace",
            "turns": [
                {
                    "turn_idx": 0,
                    "messages": [{"role": "user", "content": "a b c"}],
                    "prompt_tokens": 10,
                    "osl_tokens": 5,
                },
                {
                    "turn_idx": 1,
                    "messages": [{"role": "user", "content": "a b c"}],
                    "prompt_tokens": 5000,
                    "osl_tokens": 5,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(session) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                trace = TrajectorySessionTrace(str(path), min_turns=1, num_sessions=1, max_isl_tokens=1000)
        self.assertEqual(len(trace.sessions()[0]), 1)
        self.assertTrue(trace.sessions()[0][0].metadata["truncated_by_context_limit"])

    def test_a_recorded_output_past_the_cap_cuts_the_session_instead_of_clipping(self):
        session = {
            "session_id": "trace-5",
            "source": "unit-trace",
            "turns": [
                {
                    "turn_idx": 0,
                    "messages": [{"role": "user", "content": "a"}],
                    "prompt_tokens": 10,
                    "osl_tokens": 1500,
                },
                {
                    "turn_idx": 1,
                    "messages": [{"role": "user", "content": "a"}],
                    "prompt_tokens": 20,
                    "osl_tokens": 6000,
                },
                {"turn_idx": 2, "messages": [{"role": "user", "content": "a"}], "prompt_tokens": 30, "osl_tokens": 100},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(session) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                trace = TrajectorySessionTrace(str(path), min_turns=1, num_sessions=1, max_osl_tokens=2000)
        turns = trace.sessions()[0]
        self.assertEqual([r.output_length for r in turns], [1500])
        self.assertTrue(turns[-1].metadata["truncated_by_context_limit"])
        self.assertEqual(trace.sessions_cut, 1)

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

    def test_a_record_that_is_not_a_session_is_refused_by_line_while_a_short_session_is_left_out(self):
        short, long = helpers.agent_sessions(sessions=2, turns=1), helpers.agent_sessions(sessions=1, turns=3)
        request = {"session_id": "t", "prompt_token_ids": [11], "output_length": 2}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_bytes(helpers.trace_bytes([*long, *short]))
            with contextlib.redirect_stdout(io.StringIO()):
                trace = TrajectorySessionTrace(str(path), min_turns=2, num_sessions=None)
            self.assertEqual((len(trace.sessions()), trace.sessions_dropped), (1, 2))
            path.write_bytes(helpers.trace_bytes([*long, request]))
            with self.assertRaisesRegex(ValueError, rf"{path}:2: not an agent session"):
                TrajectorySessionTrace(str(path), min_turns=1, num_sessions=None)

    def test_trajectory_checks_recorded_fields_before_applying_session_or_turn_windows(self):
        turn = {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "detail"}]},
                {"role": "assistant", "content": None, "tool_calls": []},
                {"role": "tool", "content": "done", "tool_call_id": "id"},
            ],
            "prompt_tokens": 5,
            "osl_tokens": 0,
        }
        first = {"turns": [turn, turn]}
        with tempfile.TemporaryDirectory() as td:
            for field, value in (
                ("messages", [7]),
                ("messages", [{}]),
                ("messages", [{"role": "user", "content": [7]}]),
                ("tools", "bad"),
                ("prompt_tokens", None),
                ("osl_tokens", -2),
            ):
                bad = {**turn, field: value}
                for turns, window in (([bad], {"min_turns": 2}), ([turn, bad], {"min_turns": 1, "max_turns": 1})):
                    with self.subTest(field=field, value=value, length=len(turns)):
                        path = write_jsonl(td, [first, {"turns": turns}])
                        with self.assertRaisesRegex(ValueError, rf"{path}:2: .*{field}"):
                            TrajectorySessionTrace(str(path), num_sessions=None, **window)
            path = write_jsonl(td, [first])
            trace = TrajectorySessionTrace(str(path), min_turns=1, num_sessions=None)
            self.assertEqual([(r.messages, r.output_length) for r in trace.requests()], [(turn["messages"], 0)] * 2)

    def test_build_gives_trajectories_the_profile_window_and_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "session_id": "trace-2",
                        "source": "unit-trace",
                        "turns": [
                            {
                                "turn_idx": 0,
                                "messages": [{"role": "user", "content": words(50)}],
                                "prompt_tokens": 60,
                                "osl_tokens": 20,
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            profile = WorkloadProfile(
                name="fixture-real-trace",
                isl_tokens=4096,
                osl_tokens=50,
                dataset="swebench-multi-turn",
                file_path=str(path),
                mode="multi-turn",
                min_turns=1,
                max_turns=2,
                num_sessions=1,
            )
            cfg = Config(
                engine=EngineCfg(),
                workload=WorkloadCfg(kind="sessions", source=profile.name),
                mode=ModeCfg(concurrency=1),
                hardware=HardwareCfg(),
            )

            with patch.dict(PROFILES, {profile.name: profile}), contextlib.redirect_stdout(io.StringIO()):
                trace = runner.build_trace(cfg)

            meta = trace.requests()[0].metadata
            self.assertEqual(meta["context_window_tokens"], 4096)
            self.assertEqual(meta["context_safety_margin_tokens"], 256)


class ProfileRegistryTests(unittest.TestCase):
    def test_profiles_are_the_yaml_entries(self):
        self.assertEqual(
            sorted(PROFILES),
            [
                "agentx-1m",
                "agentx-256k",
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

    def test_unknown_key_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.yaml"
            path.write_text("x:\n  isl_tokens: 1\n  osl_tokens: 1\n  dataset: test\n  isl: 3\n")
            with self.assertRaisesRegex(ValueError, r"w.yaml: x: unknown profile key\(s\) \['isl'\]"):
                load_profiles(path)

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
        self.assertEqual(active_profiles(), ["agentx-1m", "agentx-256k", "mooncake-trace"])
        with self.assertRaises(ValueError) as e:
            get_profile("nope")
        self.assertIn(str(active_profiles()), str(e.exception))

    def test_multiturn_profiles_remain_explicitly_runnable(self):
        self.assertEqual(get_profile("swebench-qwen-multiturn-medium").dataset, "swebench-multi-turn")

    def test_num_sessions_is_the_profile_or_the_override_never_the_concurrency(self):
        profile = get_profile("swebench-qwen-multiturn-medium")
        self.assertEqual(resolve_multi_turn_num_sessions(profile), (None, "all"))
        self.assertEqual(resolve_multi_turn_num_sessions(profile, 5), (5, "cli"))
        sized = dataclasses.replace(profile, num_sessions=8)
        self.assertEqual(resolve_multi_turn_num_sessions(sized), (8, "profile"))

    def test_run_metadata_names_the_file_by_its_digest(self):
        cfg = profile_config("swebench-qwen-multiturn-medium", "sessions")
        with fixture_cwd():
            trace = runner.build_trace(cfg)
            digest = hashlib.sha256(Path("data/swebench_native_trajectories.jsonl").read_bytes()).hexdigest()
        self.assertEqual(trace.source_meta()["file_sha256"], digest)
        self.assertFalse(trace.live_replies)

    def test_a_sample_is_the_same_at_every_concurrency(self):
        samples = {}
        for concurrency in (1, 2, 4):
            cfg = profile_config("swebench-qwen-multiturn-medium", "sessions")
            cfg = dataclasses.replace(cfg, mode=dataclasses.replace(cfg.mode, concurrency=concurrency))
            with fixture_cwd():
                trace = runner.build_trace(cfg)
            samples[concurrency] = (tuple(trace.sample), trace.source_meta()["sample_digest"])
        self.assertEqual(len(set(samples.values())), 1)
        self.assertEqual(len(samples[1][0]), len(trace.sessions()))

    def test_a_short_file_is_refused_when_num_sessions_asks_for_more(self):
        cfg = profile_config("swebench-qwen-multiturn-medium", "sessions")
        cfg = dataclasses.replace(cfg, workload=dataclasses.replace(cfg.workload, num_sessions=50))
        with fixture_cwd(), self.assertRaises(ValueError) as e:
            runner.build_trace(cfg)
        self.assertIn("eligible sessions, fewer than the 50 asked for", str(e.exception))

    def test_more_agents_than_sessions_is_refused(self):
        cfg = profile_config("swebench-qwen-multiturn-medium", "sessions")
        cfg = dataclasses.replace(cfg, mode=dataclasses.replace(cfg.mode, concurrency=64))
        with fixture_cwd(), self.assertRaises(ValueError) as e:
            runner.build_trace(cfg)
        self.assertIn("sessions cannot keep 64 agents busy at once", str(e.exception))

    def test_workload_num_sessions_sets_the_session_count(self):
        cfg = profile_config("swebench-qwen-multiturn-medium", "sessions")
        cfg = dataclasses.replace(cfg, workload=dataclasses.replace(cfg.workload, num_sessions=3))
        with fixture_cwd():
            trace = runner.build_trace(cfg)
        self.assertEqual(len(trace.sessions()), 3)


SEED = 7
NUM_REQUESTS = 12
WARMUP = 3

# Pins (workload hash, trace digest); the trace digest may move without the requests sent changing.
PINS = {
    "agentx-1m": ("d979f64247b70f17", "c4b8b37eddde7f92"),
    "agentx-256k": ("46786c8ac66826bb", "a97e31d0bb3237a9"),
    "chat-multiturn-short": ("c51f134d3946f53d", "40b315fc6465cb47"),
    "deepresearch-multiturn": ("3f95464ab226ff8f", "b42b5f4449e073e1"),
    "mooncake-trace": ("a03be7b0ed268d81", "1b333bc510a3d736"),
    "deepsearch-multiturn": ("e4224f2a4551c063", "839c68468820ad30"),
    "swebench-qwen-multiturn-long": ("36475a9de1586a56", "8597a8a0a958c864"),
    "swebench-qwen-multiturn-medium": ("152d31a287902055", "0dc0f204ba2642ce"),
    "terminalbench-qwen-multiturn-long": ("304c01f98afc8c32", "5a59fe5d925983ae"),
    "terminalbench-qwen-multiturn-medium": ("36d005dbd2cb0786", "2c01ecf05eb064e1"),
    "test": ("7ae706bdf8eeae1d", "846db887da5636ca"),
    "cut": ("a7ffbc60a718ff0d", "b33a0f970b6da9ce"),
}


def tagged_words(n, tag):
    return " ".join(f"{tag}{i}" for i in range(n))


def sharegpt_rows():
    rows = [
        {"conversations": [{"from": "human", "value": "lonely"}]},
        {
            "conversations": [
                {"from": "gpt", "value": tagged_words(80, "g")},
                {"from": "human", "value": tagged_words(30, "h")},
            ]
        },
    ]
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
            turn = {
                "messages": list(history),
                "prompt_tokens": 7 * (5 + (k + t) % 40) + 3,
                "osl_tokens": 50 + (k * 13 + t) % 3000,
            }
            if t % 3 == 0:
                turn["turn_idx"] = t
            if t % 4 == 1:
                turn["tool_ms"] = 10 * t
            if t % 5 == 2:
                turn["human_wait_after_ms"] = 3 * t
            turns.append(turn)
        row = {"session_id": f"{tag}-{k}", "source": tag, "turns": turns}
        if k % 2:
            row["arrival_time_ms"] = 250 * k
        rows.append(row)
    return rows


def write_fixtures(root):
    files = {
        "data/coding_agent_prompts.jsonl": [
            {"system": f"sys{i}", "user": tagged_words(10 + i, f"u{i}."), "osl_tokens": 100 + i} for i in range(5)
        ],
        "data/mooncake/conversation_trace.jsonl": [
            {
                "timestamp": 10 * i,
                "input_length": 700 + 300 * i,
                "output_length": 5 + i,
                "hash_ids": list(range(i % 3, i % 3 + 1 + i)),
            }
            for i in range(4)
        ],
        "data/swebench_native_trajectories.jsonl": trajectory_rows("swe"),
        "data/terminalbench_qwen_trajectories.jsonl": trajectory_rows("tb"),
        "data/deepresearch_trajectories.jsonl": trajectory_rows("dr"),
        "data/deepsearch_trajectories.jsonl": trajectory_rows("ds"),
        "data/agentx_062126.jsonl": agentx_rows(),
        "data/agentx_062126_256k.jsonl": agentx_rows()[1:],
    }
    for rel, rows in files.items():
        path = Path(root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class FakeTokenizer:
    """encode drops ids divisible by 7, so random-token profiles pad with their rng."""

    vocab_size = 1000

    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [int(t) for t in text.split() if t.isdigit() and int(t) % 7]

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"
        return [0] * len(text.split()) if tokenize else text


FAKE_MODULES = {
    "datasets": types.SimpleNamespace(load_dataset=lambda *a, **k: sharegpt_rows()),
    "transformers": types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer())
    ),
}

MULTI_TURN = ("sharegpt-multi-turn", *runner.TRAJECTORY_DATASETS)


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


def row(r):
    return [
        r.prompt_token_ids,
        r.prompt_len,
        r.order,
        r.output_length,
        r.max_tokens,
        r.session_id,
        r.turn,
        r.arrival_ts,
        r.seed,
        r.source,
        r.messages,
        r.metadata,
    ]


def digest(trace):
    record = {
        "requests": [row(r) for r in trace.requests()],
        "warmup": [row(r) for r in trace.warmup_requests(WARMUP)],
        "source_meta": trace.source_meta(),
        "max_turns": getattr(trace, "max_turns", None),
        "replies": {str(k): v for k, v in getattr(trace, "replies", {}).items()},
        "sessions": [[r.order for r in s] for s in trace.sessions()] if hasattr(trace, "sessions") else None,
    }
    return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()[:16]


@contextlib.contextmanager
def fixture_cwd():
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, FAKE_MODULES):
        write_fixtures(td)
        os.chdir(td)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                yield
        finally:
            os.chdir(old)


def pinned_build(name, max_turn_index=None):
    kind = "sessions" if get_profile(name).dataset in MULTI_TURN else "live"
    trace = runner.build_trace(profile_config(name, kind, max_turn_index))
    return trace.workload_hash(), digest(trace)


def runnable():
    return sorted(name for name, p in PROFILES.items() if not p.refused)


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


class Plays(unittest.TestCase):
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

    def test_a_cache_salt_play_leaves_the_prompt_as_recorded_and_salts_the_request(self):
        msgs = [{"role": "user", "content": "ask"}, {"role": "assistant", "content": "said"}]
        turns = [Request([], 0, output_length=3, session_id=7, turn=i, messages=msgs[: i + 1]) for i in range(2)]
        first, second = play(turns, 42, 0, "cache_salt"), play(turns, 42, 1, "cache_salt")
        for p in (first, second):
            self.assertEqual([json.dumps(r.messages) for r in p], [json.dumps(t.messages) for t in turns])
        # One salt per play, on every turn of it, and the text tag's value: the same play rule either way.
        self.assertEqual(len({r.cache_salt for r in first}), 1)
        self.assertNotEqual(first[0].cache_salt, second[0].cache_salt)
        tagged = play(turns, 42, 1)[0].messages[0]["content"]
        self.assertEqual(tagged, f"[rid:{second[0].cache_salt}]\n\nask")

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

    def test_a_play_digests_match_ones_hashed_by_hand(self):
        """The expected digests are hashed by hand from the JSON a server receives."""
        tag = "415eee030432"  # sha256("42:7:1")[:12]
        system = '{"content":"sys","role":"system"}'
        ask = '{"content":"ask","role":"user"}'
        tagged = '{"content":"[rid:' + tag + ']\\n\\nask","role":"user"}'
        rest = ['{"content":"said","role":"assistant"}', '{"content":"more","role":"user"}']

        def sha(text):
            return hashlib.sha256(text.encode()).hexdigest()

        turns = self.recorded_session()
        for salt, first, cache_salt in (("text", tagged, "null"), ("cache_salt", ask, f'"{tag}"')):
            for i, r in enumerate(play(turns, 42, 1, salt)):
                messages = "[" + ",".join([system, first] + rest[: 2 * i]) + "]"
                body = '{"cache_salt":' + cache_salt + ',"max_tokens":3,"messages":' + messages
                body += ',"prompt_token_ids":null,"tools":null}'
                self.assertEqual(sent_digest(r), sha(body), (salt, i))
                self.assertEqual(request_digest(r), sha(f"|{i}|0.000000|0||3|7#1|{i}|{sha(messages)}"), (salt, i))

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


class ToolSchemas(unittest.TestCase):
    TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]

    def test_recorded_assistant_content_joins_the_hash_and_live_replies_do_not(self):
        a = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "one"},
            {"role": "user", "content": "go"},
        ]
        b = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "go"},
        ]
        ra, rb = (Request([], 0, output_length=4, session_id=1, turn=1, messages=m) for m in (a, b))
        self.assertNotEqual(workload_hash([ra]), workload_hash([rb]))
        self.assertEqual(workload_hash([ra], live_replies=True), workload_hash([rb], live_replies=True))

    def test_a_tool_schema_joins_the_hash_but_not_the_replay_row(self):
        # A request without tools hashes the same: the PINS above cover that.
        msgs = [{"role": "user", "content": "hi"}]
        plain = Request([], 0, output_length=4, session_id=1, turn=0, messages=msgs)
        with_tools = Request([], 0, output_length=4, session_id=1, turn=0, messages=msgs, tools=self.TOOLS)
        self.assertNotEqual(workload_hash([plain]), workload_hash([with_tools]))
        self.assertNotIn("tools", with_tools.to_dict())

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

    def test_recorded_waits_drop_the_sessions_whose_waits_were_not_recorded(self):
        def session(sid, recorded):
            turn = {"messages": [{"role": "user", "content": sid}], "prompt_tokens": 5, "osl_tokens": 3, "tool_ms": 9}
            return {"session_id": sid, "turns": [turn], **({} if recorded is None else {"recorded_waits": recorded})}

        rows = [session("a", True), session("b", False), session("c", None)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with contextlib.redirect_stdout(io.StringIO()):
                waits = TrajectorySessionTrace(
                    str(path), min_turns=1, num_sessions=None, pacing=TurnPacing(use_recorded_waits=True)
                )
                plain = TrajectorySessionTrace(str(path), min_turns=1, num_sessions=None)
        # "c" carries no flag: a builder that recovers every wait need not write one.
        self.assertEqual(sorted(waits.sample), ["a", "c"])
        self.assertEqual(waits.source_meta()["sessions_dropped_no_waits"], 1)
        self.assertEqual(sorted(plain.sample), ["a", "b", "c"])
        self.assertEqual(plain.source_meta()["sessions_dropped_no_waits"], 0)


class DeepResearchTrajectories(unittest.TestCase):
    def test_trace_rows_become_sessions_the_trajectory_loader_reads(self):
        spec = importlib.util.spec_from_file_location("build_trajectories", ROOT / "data" / "build_trajectories.py")
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        row = {
            "session_id": "dr9k-1",
            "turns": [
                {
                    "turn_index": 0,
                    "prompt_text": tagged_words(30, "q"),
                    "prompt_tokens": 61,
                    "completion_tokens": 40,
                    "retrieval_s": 0.5,
                },
                {
                    "turn_index": 1,
                    "prompt_text": tagged_words(60, "q"),
                    "prompt_tokens": 133,
                    "completion_tokens": 0,
                    "retrieval_s": None,
                },
            ],
        }
        session = build.deepresearch_session(row)
        self.assertEqual([t["prompt_tokens"] for t in session["turns"]], [61, 133])
        self.assertEqual([t["osl_tokens"] for t in session["turns"]], [40, 1])
        self.assertEqual([t["tool_ms"] for t in session["turns"]], [500.0, 0.0])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "dr.jsonl"
            path.write_text(json.dumps(session) + "\n")
            trace = TrajectorySessionTrace(str(path), min_turns=1, num_sessions=1)
        turns = trace.sessions()[0]
        self.assertEqual([r.output_length for r in turns], [40, 1])
        self.assertEqual(turns[0].messages, [{"role": "user", "content": tagged_words(30, "q")}])
        self.assertEqual(turns[0].metadata["tool_wait_after_ms"], 500.0)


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


class DataManifest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("fetch", ROOT / "data" / "fetch.py")
        self.fetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.fetch)
        self.files = self.fetch.manifest()

    def test_every_fetched_file_and_every_agent_profile_file_has_a_sha256(self):
        for name in self.fetch.DATASETS + self.fetch.TRACES:
            with self.subTest(file=name):
                self.assertRegex(self.files[name]["sha256"], r"^[0-9a-f]{64}$")
        for name, profile in PROFILES.items():
            if profile.dataset in runner.TRAJECTORY_DATASETS:
                with self.subTest(profile=name):
                    self.assertIn(Path(profile.file_path).name, self.files)

    def test_check_covers_built_files_and_refuses_a_missing_one(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            (dest / "built.jsonl").write_text("{}\n")
            files = {"built.jsonl": {"sha256": self.fetch.sha256_of(dest / "built.jsonl")}}
            (dest / "MANIFEST.json").write_text(json.dumps({"files": files}))
            with (
                mock.patch.object(self.fetch, "DEST", dest),
                mock.patch.object(self.fetch, "MANIFEST", dest / "MANIFEST.json"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.fetch.check()
                (dest / "built.jsonl").unlink()
                with self.assertRaises(SystemExit) as e:
                    self.fetch.check()
        self.assertIn("built.jsonl: not in", str(e.exception))

    def test_a_file_whose_digest_differs_is_removed_and_refused(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.jsonl"
            path.write_text("{}\n")
            self.fetch.verify(path, self.fetch.sha256_of(path))
            self.assertTrue(path.exists())
            with self.assertRaises(SystemExit) as e:
                self.fetch.verify(path, "0" * 64)
            self.assertIn("is not the manifest's", str(e.exception))
            self.assertFalse(path.exists())


class ProfileHashPins(unittest.TestCase):
    def test_every_runnable_profile_is_pinned(self):
        self.assertEqual(sorted(PINS), sorted(runnable() + ["cut"]))

    def test_profiles_build_the_pinned_traces(self):
        with fixture_cwd():
            got = {name: pinned_build(name) for name in runnable()}
            got["cut"] = pinned_build("swebench-qwen-multiturn-medium", max_turn_index=3)
        for name, pin in PINS.items():
            with self.subTest(profile=name):
                self.assertEqual(got[name], pin)


class TestInterTurnWait(unittest.TestCase):
    def test_default_is_zero(self):
        req = SimpleNamespace(metadata={"tool_wait_after_ms": 1500, "human_wait_after_ms": 800})
        self.assertEqual(inter_turn_wait_s(req), 0.0)
        self.assertEqual(inter_turn_wait_s(None), 0.0)

    def test_cli_waits_sum(self):
        self.assertAlmostEqual(
            inter_turn_wait_s(None, tool_wait_ms=200, human_wait_ms=50),
            0.25,
        )

    def test_recorded_waits_opt_in(self):
        req = SimpleNamespace(metadata={"tool_wait_after_ms": 1000, "human_wait_after_ms": 500})
        self.assertEqual(inter_turn_wait_s(req, use_recorded_waits=False), 0.0)
        self.assertAlmostEqual(inter_turn_wait_s(req, use_recorded_waits=True), 1.5)

    def test_recorded_plus_cli(self):
        req = SimpleNamespace(metadata={"tool_wait_after_ms": 1000})
        self.assertAlmostEqual(
            inter_turn_wait_s(req, tool_wait_ms=250, human_wait_ms=250, use_recorded_waits=True),
            1.5,
        )


class TestTrajectoryWaitFields(unittest.TestCase):
    def test_tool_ms_alias(self):
        self.assertEqual(
            turn_wait_metadata({"tool_ms": 12.5}),
            {"tool_wait_after_ms": 12.5, "human_wait_after_ms": 0.0},
        )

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


def block_ids(*ids):
    return np.asarray(ids, np.int32).tobytes()


def block_request(ids, scope="row", prompt_len=None, **kw):
    n = len(np.frombuffer(ids, np.int32)) * BLOCK_TOKENS
    return Request([], n if prompt_len is None else prompt_len, block_ids=ids, block_scope=scope, **kw)


class HashBlockPrompts(unittest.TestCase):
    def test_one_scope_and_ids_give_one_prompt_and_another_scope_another(self):
        ids = block_ids(0, 1, 2)
        same = block_tokens("row", ids, 192)
        self.assertEqual(same.tolist(), block_tokens("row", ids, 192).tolist())
        self.assertEqual(len(same), 192)
        self.assertNotEqual(same.tolist(), block_tokens("row:abc", ids, 192).tolist())
        self.assertTrue(((same >= TOKEN_ID_LOW) & (same < TOKEN_ID_HIGH)).all())

    def test_a_shared_block_expands_to_the_same_tokens_wherever_it_sits(self):
        a, b = block_tokens("row", block_ids(0, 1, 2), 192), block_tokens("row", block_ids(0, 1, 7, 8), 256)
        self.assertEqual(a[:128].tolist(), b[:128].tolist())
        self.assertNotEqual(a[128:].tolist(), b[128:192].tolist())
        lone = block_tokens("row", block_ids(7), 64)
        self.assertEqual(lone.tolist(), b[128:192].tolist())

    def test_a_length_past_the_blocks_is_filled_and_one_short_of_them_is_cut(self):
        ids = block_ids(0, 1)
        whole = block_tokens("row", ids, 128)
        self.assertEqual(block_tokens("row", ids, 100).tolist(), whole[:100].tolist())
        long = block_tokens("row", ids, 140)
        self.assertEqual(long[:128].tolist(), whole.tolist())
        self.assertEqual(long[128:].tolist(), fill_tail(2, 12, "row"))

    def test_digests_cover_the_ids_the_scope_and_the_length(self):
        base = block_request(block_ids(0, 1), output_length=3)
        changed = [
            block_request(block_ids(0, 2), output_length=3),
            block_request(block_ids(0, 1), scope="row:abc", output_length=3),
            block_request(block_ids(0, 1), prompt_len=100, output_length=3),
        ]
        for other in changed:
            self.assertNotEqual(sent_digest(other), sent_digest(base))
            self.assertNotEqual(request_digest(other), request_digest(base))
        self.assertEqual(sent_digest(base), sent_digest(block_request(block_ids(0, 1), output_length=3)))

    def test_a_plays_bodies_parse_to_the_blocks_tokens_and_format_each_block_once(self):
        bodies = BlockBodies()
        first, second = block_request(block_ids(0, 1)), block_request(block_ids(0, 1, 2, 3))
        for request in (first, second):
            body = b"".join(asyncio.run(bodies.prompt_parts(request)))
            expected = block_tokens("row", request.block_ids, request.prompt_len).tolist()
            self.assertEqual(json.loads(body), expected)
        self.assertEqual(sorted(bodies.blocks), [0, 1, 2, 3])
        expand = mock.Mock(wraps=block_tokens)
        with mock.patch.dict(BlockBodies.prompt_parts.__globals__, block_tokens=expand):
            asyncio.run(bodies.prompt_parts(block_request(block_ids(0, 1, 2, 3, 4))))
        self.assertEqual(np.frombuffer(expand.call_args.args[1], np.int32).tolist(), [4])
        # Another scope is another prompt; a length off the blocks is expanded whole.
        salted = block_request(block_ids(0, 1), scope="row:abc")
        self.assertEqual(
            json.loads(b"".join(asyncio.run(bodies.prompt_parts(salted)))),
            block_tokens("row:abc", salted.block_ids, 128).tolist(),
        )
        odd = block_request(block_ids(0, 1), prompt_len=100)
        self.assertEqual(
            json.loads(b"".join(asyncio.run(bodies.prompt_parts(odd)))),
            block_tokens("row", odd.block_ids, 100).tolist(),
        )

    def test_a_cold_turn_gives_the_loop_back_after_each_slice_and_a_warm_one_never(self):
        def drive(coroutine):
            yields = 0
            while True:
                try:
                    coroutine.send(None)
                except StopIteration as done:
                    return done.value, yields
                yields += 1

        bodies = BlockBodies()
        request = block_request(np.arange(2 * COLD_BLOCKS_PER_SLICE + 1, dtype=np.int32).tobytes())
        cold, yields = drive(bodies.prompt_parts(request))
        self.assertEqual(yields, 3)
        self.assertEqual(
            json.loads(b"".join(cold)), block_tokens("row", request.block_ids, request.prompt_len).tolist()
        )
        self.assertEqual(drive(bodies.prompt_parts(request)), (cold, 0))

    def test_a_chains_prompt_that_extends_its_last_is_that_one_plus_the_new_blocks_and_any_other_is_whole(self):
        bodies = BlockBodies()
        chains = {
            "root": [block_ids(0, 1), block_ids(0, 1, 2), block_ids(0, 1, 2), block_ids(5, 6), block_ids(5, 6, 7)],
            "child": [block_ids(0, 9), block_ids(0, 9, 8)],
        }
        for turn in range(5):
            for chain, prompts in chains.items():
                if turn < len(prompts):
                    request = block_request(prompts[turn], session_id=chain)
                    body = b"".join(asyncio.run(bodies.prompt_parts(request)))
                    expected = block_tokens("row", request.block_ids, request.prompt_len).tolist()
                    self.assertEqual(json.loads(body), expected, (chain, turn))
        self.assertEqual(sorted(bodies.last), ["child", "root"])

    def test_the_replay_row_leaves_the_ids_out(self):
        row = block_request(block_ids(0, 1), output_length=3).to_dict()
        self.assertNotIn("block_ids", row)
        self.assertEqual(row["block_scope"], "row")


def tree_session(session_id, root_turns=3, scope="row"):
    """A root of root_turns block turns with two subagents: one spawned after turn 0 joining turn 2, one spawned
    after turn 1 in the background."""

    def turns(n, first):
        return [block_request(block_ids(*range(first, first + t + 1)), scope, output_length=2) for t in range(n)]

    subagents = [
        Subagent(tuple(turns(2, 100)), 0, 2, 0.0, "a"),
        Subagent(tuple(turns(4, 200)), 1, None, 5.0, "b"),
    ]
    return MultiTurnSession(session_id, turns(root_turns, 0), subagents=subagents)


def tree_trace(sessions=2, **kw):
    return LoadedSessionTrace([tree_session(i) for i in range(sessions)], "tree", "test", **kw)


class SubagentTrees(unittest.TestCase):
    def test_sessions_are_roots_and_each_subagent_chain_has_its_own_id(self):
        with contextlib.redirect_stdout(io.StringIO()):
            trace = tree_trace()
        self.assertEqual(len(trace.sessions()), 2)
        self.assertEqual(len(trace.requests()), 2 * (3 + 2 + 4))
        root = trace.sessions()[0][0].session_id
        subs = trace.subagents_of(root)
        self.assertEqual([s.turns[0].session_id for s in subs], [f"{root}:sa0", f"{root}:sa1"])
        self.assertEqual([r.turn for r in subs[1].turns], [0, 1, 2, 3])
        self.assertEqual([(s.spawn_after_turn, s.join_before_turn) for s in subs], [(0, 2), (1, None)])
        self.assertEqual(trace.max_turns, 4)
        self.assertEqual(trace.subagents_of("nobody"), [])

    def test_a_cut_drops_later_spawns_and_sends_later_joins_to_the_background(self):
        with contextlib.redirect_stdout(io.StringIO()):
            trace = tree_trace(max_turn_index=0)
        root = trace.sessions()[0][0].session_id
        (only,) = trace.subagents_of(root)
        self.assertEqual((only.source_agent_id, only.join_before_turn, len(only.turns)), ("a", None, 1))
        self.assertEqual(len(trace.requests()), 2 * 2)
        self.assertEqual(cut_subagents(tree_session(0).subagents, 2), tree_session(0).subagents)

    def test_a_text_play_reseeds_the_whole_tree_with_the_roots_tag(self):
        with contextlib.redirect_stdout(io.StringIO()):
            trace = tree_trace()
        turns = trace.sessions()[0]
        sub = trace.subagents_of(turns[0].session_id)[0]
        root = play(turns, 42, 1)
        child = play(list(sub.turns), 42, 1, root=turns[0].session_id)
        scopes = {r.block_scope for r in root + child}
        self.assertEqual(len(scopes), 1)
        (scope,) = scopes
        self.assertRegex(scope, r"^row:[0-9a-f]{12}$")
        self.assertNotEqual(scope, play(turns, 42, 2)[0].block_scope)
        self.assertNotEqual(scope, play(list(sub.turns), 42, 1)[0].block_scope)
        self.assertEqual(child[0].session_id, f"{sub.turns[0].session_id}#1")
        salted = play(turns, 42, 1, "cache_salt")
        self.assertEqual({r.block_scope for r in salted}, {"row"})
        self.assertEqual(salted[0].cache_salt, scope.rpartition(":")[2])

    def test_a_recycled_plan_lists_a_started_plays_subagent_turns_salted_with_the_roots_tag(self):
        with contextlib.redirect_stdout(io.StringIO()):
            trace = tree_trace()
        plan = freeze(trace, recycled=True, seed=42, run="r")
        root = trace.sessions()[0][0].session_id
        # Only the root's first turn went out; its subagents never started, and are still planned.
        keys = plan.planned_keys({(f"{root}#3", 0): "x"})
        self.assertEqual(len(keys), 3 + 2 + 4)
        self.assertIn((f"{root}:sa1#3", 3), keys)
        child = trace.subagents_of(root)[0].turns[1]
        want = sent_digest(play([child], 42, 3, "text", "r", root=root)[0])
        self.assertEqual(plan.digest((f"{root}:sa0#3", 1)), want)
        self.assertNotEqual(plan.digest((f"{root}:sa0#3", 1)), sent_digest(play([child], 42, 3, "text", "r")[0]))

    def test_a_plan_digests_every_subagent_turn(self):
        with contextlib.redirect_stdout(io.StringIO()):
            trace = tree_trace()
        digests = freeze(trace).digests
        self.assertEqual(set(digests), {(r.session_id, r.turn) for r in trace.requests()})


def agentx_request(t, n_blocks, out=5, api=1.0, first_id=0, model="claude-opus-4-8"):
    ids = list(range(first_id, first_id + n_blocks))
    return {"t": t, "model": model, "in": 64 * n_blocks, "out": out, "hash_ids": ids, "api_time": api, "type": "s"}


def agentx_subagent(agent_id, t, duration_ms, requests):
    entry = {"type": "subagent", "t": t, "agent_id": agent_id, "subagent_type": "Explore", "duration_ms": duration_ms}
    return {**entry, "status": "completed", "requests": requests}


def agentx_rows():
    """Row a: a subagent listed before any root turn, a root turn with out 0, a subagent the third root turn joins,
    a 37 s gap between request starts, and a background subagent started with its turn's send. Row b fits but for a
    subagent request over 1000 tokens of prompt and output. Row c is two plain turns."""
    joined = agentx_subagent("join", 1.5, 2000, [agentx_request(1.5, 1, api=0.5, first_id=50), agentx_request(2.5, 2)])
    background = agentx_subagent("bg", 40.5, 100_000, [agentx_request(41.0, 1, first_id=70, model="claude-haiku-4-5")])
    early = agentx_subagent("early", 0.0, 10, [agentx_request(0.0, 1, first_id=90)])
    a = [
        early,
        agentx_request(0.0, 2, out=0),
        joined,
        agentx_request(3.0, 3),
        agentx_request(40.0, 4),
        background,
        agentx_request(45.0, 5),
    ]
    big = agentx_subagent("big", 0.5, 10, [agentx_request(0.5, 15, out=100)])
    b = [agentx_request(0.0, 1), big, agentx_request(5.0, 2)]
    c = [agentx_request(0.0, 1), agentx_request(2.0, 2)]
    return [
        {"id": row_id, "models": ["claude-opus-4-8"], "block_size": 64, "hash_id_scope": "local", "requests": reqs}
        for row_id, reqs in (("a", a), ("b", b), ("c", c))
    ]


def agentx_trace(**kw):
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        return AgentxSessionTrace(write_rows(Path(td) / "agentx.jsonl", agentx_rows()), 1000, 10.0, **kw)


class AgentxLoader(unittest.TestCase):
    def setUp(self):
        self.trace = agentx_trace()
        by_row = {s[0].metadata["source_session_id"]: s for s in self.trace.sessions()}
        self.root = by_row["a"]
        self.subagents = self.trace.subagents_of(self.root[0].session_id)

    def test_a_row_over_the_context_limit_anywhere_in_its_tree_is_dropped_before_sampling(self):
        meta = self.trace.source_meta()
        self.assertEqual(len(self.trace.sessions()), 2)
        self.assertEqual((meta["sessions_dropped_context"], meta["subagents_dropped"], meta["subagents"]), (1, 1, 2))

    def test_turns_send_the_recorded_blocks_and_output_with_a_zero_sent_as_one(self):
        first = self.root[0]
        self.assertEqual(np.frombuffer(first.block_ids, np.int32).tolist(), [0, 1])
        self.assertEqual((first.prompt_len, first.block_scope, first.max_tokens), (128, "a", 1))
        self.assertEqual(first.metadata["planned_output_tokens"], 0)
        self.assertEqual(first.metadata["source_model"], "claude-opus-4-8")
        self.assertEqual(self.subagents[1].turns[0].metadata["source_model"], "claude-haiku-4-5")

    def test_a_gap_over_the_cap_is_cut_and_each_wait_is_the_idle_time_from_one_end_to_the_next_start(self):
        # Starts 0, 3, 40 and 45 s, each request 1 s long; 3 s to 40 s is cut to 10 s, so 40 s becomes 13 s.
        self.assertEqual([r.metadata["tool_wait_after_ms"] for r in self.root], [2000.0, 9000.0, 4000.0, 0.0])
        # The joined subagent's first request ends at 2 s and its second starts at 2.5 s.
        self.assertEqual([r.metadata["tool_wait_after_ms"] for r in self.subagents[0].turns], [500.0, 0.0])
        warp = IdleGapWarp([0.0, 30.0, 35.0], 10.0)
        self.assertEqual([warp(t) for t in (5.0, 15.0, 30.0, 35.0)], [5.0, 10.0, 10.0, 15.0])

    def test_a_subagent_spawns_off_the_turn_before_it_and_joins_the_first_turn_starting_after_its_end(self):
        joined, background = self.subagents
        self.assertEqual(
            (joined.source_agent_id, joined.spawn_after_turn, joined.join_before_turn, joined.spawn_on_send),
            ("join", 0, 2, False),
        )
        self.assertEqual(joined.start_delay_ms, 0.0)
        # Spawned at 13.5 s on the warped clock, before turn 2 (13 s to 14 s) ends: it starts with that turn's send,
        # and its first request, at 14 s, goes out 1 s after it.
        self.assertEqual(
            (background.source_agent_id, background.spawn_after_turn, background.join_before_turn), ("bg", 2, None)
        )
        self.assertTrue(background.spawn_on_send)
        self.assertEqual(background.start_delay_ms, 1000.0)

    def test_the_profiles_replay_recorded_lengths_with_idle_gaps_cut_at_ten_seconds(self):
        for name, context in (("agentx-1m", 1048576), ("agentx-256k", 262144)):
            profile = get_profile(name)
            self.assertEqual((profile.dataset, profile.isl_tokens, profile.idle_gap_cap_s), ("agentx", context, 10.0))
            self.assertTrue(profile.recorded_lengths)
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            path = write_rows(Path(td) / "agentx.jsonl", agentx_rows())
            profile = dataclasses.replace(get_profile("agentx-256k"), file_path=path, isl_tokens=1000)
            trace = runner.session_trace(profile, None, 42)
        self.assertIsInstance(trace, AgentxSessionTrace)
        self.assertEqual(trace.source_meta()["sessions_dropped_context"], 1)

    def test_a_cut_session_keeps_the_subagents_of_its_kept_turns(self):
        trace = agentx_trace(max_turns=2)
        root = next(s for s in trace.sessions() if s[0].metadata["source_session_id"] == "a")
        self.assertEqual(len(root), 2)
        kept = trace.subagents_of(root[0].session_id)
        self.assertEqual([(s.source_agent_id, s.join_before_turn) for s in kept], [("join", None)])


class TraceGridPrompts(unittest.TestCase):
    def test_only_recorded_ids_fill_a_cell(self):
        rows = [{"prompt_len": 8, "prompt_token_ids": [1, 2]}]
        with self.assertRaisesRegex(ValueError, "at least 3 tokens"):
            take(rows, 1, 3)
        rows.append({"prompt_len": 4, "prompt_token_ids": [3, 4, 5, 6]})
        self.assertEqual(take(rows, 2, 3), ([[3, 4, 5], [3, 4, 5]], True))

    def test_a_trace_grid_refuses_rows_without_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            path.write_text('{"prompt_len": 3}\n')
            self.assertEqual(RealTrace.from_jsonl(path).requests()[0].prompt_len, 3)
            with self.assertRaisesRegex(ValueError, "recorded prompt_token_ids"):
                RealTrace.from_jsonl(path, require_token_ids=True)


if __name__ == "__main__":
    unittest.main()
