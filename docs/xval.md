# Engines head to head: `qbench xval`

`qbench xval` runs one run yaml on several serving engines, the same plan on each, and ranks every engine against the
first. The README's "Engines head to head" section is the reference for each rule; this page is the walkthrough: how
to run one, what makes the ranking fair, how to run the current H200 point, and how to look at the kernels.

## Run one

```
qbench xval configs/runs/<run>.yaml --engines vllm,sglang \
  --set vllm:hardware.provision.py=<vLLM venv python> \
  --set sglang:hardware.provision.py=<SGLang venv python>
```

- The first engine is the reference. Each engine's run lands in `results/<run>-<engine>[-<matrix point>]/` as any run
  does; each matrix point's table lands in `results/compare/xval-<point>.json`.
- `--set k=v` sets a path for every engine. `--set <engine>:k=v` sets one engine-owned path for one engine:
  `engine.image`, `engine.env`, `engine.port`, `engine.extra`, `hardware.provision`. Any other prefixed path is
  refused.
- `--dry-run` prints every engine's Config and launch; `--report-only` rereads runs already on disk, each held to the
  trace its run.json records, and reads no trace root and builds no launch. A point whose run.json cannot be read, or
  whose recorded configs set the shared setup apart or miss what xval asks of a point (below), is withheld, and the
  other points still report.
- A named trace resolves once for every engine, so the engines replay one version.
- Every engine's launch is built and every run dir checked before the first server starts, so a setting one engine
  refuses costs no GPU time.

## What makes the ranking fair

A ratio is printed only when both runs did the same work under the same setup. Otherwise it is withheld, and the
table names why (law 4: a number that is not comparable is withheld, not footnoted).

| The two runs must share | Why | Where it is checked |
|---|---|---|
| The plan (`plan_hash`) and every planned request | Same requests, same order rule, same salts | serve's identity gate, then compare |
| The prompt length of every request both completed | A chat template or tokenizer an engine applies differently changes the prompt | `requests.jsonl` joined by session and turn under the one `plan_hash` |
| Every config path an engine does not own | One setting, one place (law 5) | xval refuses the point; compare withholds |
| Sampling, sent explicitly (`mode.pin_sampling`) | Each engine fills what a request leaves out from the model's `generation_config` by its own rules | xval refuses a serve point without it |
| Parallel sizes, prefix caching, chunked prefill, speculative decoding on or off | Each changes what a token costs | the startup log of each server |
| No KV tier in host memory (vLLM's KV offloading or a KV connector, SGLang's hierarchical cache, LMCache or FlexKV) | A prefix the GPU pool evicted is served from host memory on one engine and prefilled again on the other; two engines' tiers cannot be shown to match | the startup log of each server |
| KV pool, max running requests, prefill token budget, prefix caching | Engine defaults differ; the larger pool preempts less | xval refuses a serve point without `engine.settings: matched`, which sets `engine.kv_cache_tokens`, `max_running`, `prefill_chunk_tokens` and `prefix_caching` and stops a run whose startup log reports another value, or a pool over what the server measured its memory holds, before it measures; compare still holds the pools within 5% |
| Largest decode CUDA graph, in requests | A batch past the graph sizes decodes without graphs | xval refuses a serve point without `engine.graph_max_batch` (graphs on); each adapter refuses a size its engine would capture otherwise; the startup log, which must show no graph captured for `engine.cudagraph: false`. Each engine keeps its own prefill graphs |
| Runtime env (`NCCL_*`, `TORCH*`, `PYTORCH_*`, `CUDA_DEVICE_MAX_CONNECTIONS` ...) | They change kernels and collectives | `engine.env`; install paths and where caches and debug files go (`env_map.location_env`) may differ |
| GPU and weights revision | Different hardware or weights rank nothing | run.json provenance: the Hub snapshot, or for a local dir a sha256 over its config.json, shard index and the path and size of each weight file, at its top level or named by the index (nested ones too), as one JSON list, not the weights' bytes, so two checkpoints of one shape and layout read as one revision |
| Latency rules (percentile method, TTFT and TPOT rule, schema) | A metric must mean the same on both sides | each section states its rules |
| The window's workload mix within 5% | A different realized mix is different work | the steady section's `workload_mix`; across engines without uncached prefill, which is each engine's cache's answer |
| A single-turn run's output lengths within 5% | xval does not require pinned output lengths, and an engine that stops a request early did less work | the output tokens of the requests both runs completed, joined by request index, at p50 and mean; where neither run recorded them, both must set `mode.exact_output_length` or `mode.ignore_eos` |

The matched pool is allocated two ways. SGLang's `--max-total-tokens` caps a pool it sizes from memory as it does
stock, rounded down to the page size its log states (64 or 128 tokens under some SM100 attention backends). vLLM 0.34
has no flag that sets its pool and keeps stock allocation: `--num-gpu-blocks-override` (and `--kv-cache-memory-bytes`)
turn its extensible KV cache off (config/vllm.py:3203-3212) and allocate that pool whatever its memory measures
(v1/core/kv_cache_planning.py:1612-1633), where a stock vLLM run sizes the pool from the memory left after CUDA graph
capture. So qbench refuses before launch a matched pool the GPUs cannot hold beside the weights within `gpu_util` of
their memory, at the bytes per element of `engine.kv_cache_dtype` (1 for fp8, 2 for 16-bit; another dtype only with
`engine.kv_bytes_per_token` set), when it can tell the weights' size, the GPU memory and that dtype (under `auto` on a
ModelOpt checkpoint that names its own KV dtype it cannot), and fails the run before it measures when the pool is over
the blocks vLLM measured its memory holds; run.json keeps both counts as `server_observed.log.kv_pool_fit`, which
server parity leaves out, as the measured count moves between launches. A matched vLLM run is held to the pool size
vLLM logs, its blocks over the blocks one request of its `max_model_len` takes, times that length, rounded down
(v1/core/kv_cache_utils.py:1141-1175), the length the same log line states; it refuses a hybrid model, whose log
counts several KV cache groups.

Chunk gap ratios rank runs of one engine only: a chunk is as many tokens as the engine puts in one stream event.

The rules were checked against vLLM's `bench serve`, SGLang's benchmark, InferenceX, NVIDIA's and AIPerf's metric
definitions and MLPerf's server rules; the conformance table is kept with the campaign notes
(`qb-campaign/xval-methodology-audit.md`).

## Run the current H200 point

`configs/runs/xval-llama-terminalbench.yaml` is the current point: Llama 3.1 8B in bf16 on one H200, 8 agents
replaying Terminal-Bench 2.1 sessions back to back for an hour, the KV pool and every scheduler limit pinned
(`engine.settings: matched`, 819,200 KV tokens), greedy sampling with top_p and the penalties pinned, the prefix cache
reset before the run and every play salted alike on both engines.

The archived point, run on 27 Nov 2026, used:

| | Used |
|---|---|
| GPU | NVIDIA H200, driver 595.91.07, CUDA 13.2 |
| vLLM | 0.34.0 (torch 2.14.0) in its own venv, resolved by `uv pip compile` for `vllm==0.34.0`: 199 packages |
| SGLang | 0.5.23 (torch 2.14.1) in its own venv: 236 packages |
| Weights | `meta-llama/Llama-3.1-8B-Instruct` from a local dir, run.json `weights_revision` `sha256:ac4bfc64042abb01` on both, over config.json and the index alone (before 30 Nov) |
| Trace | the 74-session Terminal-Bench file, sha256 `e53c3655cf2cb4c7...`, then 20-39 steps of each session of 20 or more |

The 27 Nov run replayed the 74-session version of the trace, retired on 13 Nov, which a run now takes only pinned
(`terminalbench74@e53c3655`) and marks not comparable. The yaml names its live successor, `terminalbench89`, and keeps
the run's window in its own workload (`min_turns: 20`, `max_turns: 39`, `isl_tokens: 131072`, `osl_tokens: 49152`): on
the 74-session bytes that window replays 34 sessions, 980 turns and 2,373,453 output tokens, against 74, 1,563 and
4,146,255 whole. A run of the yaml now, on the 89-session trace with the pool pinned, is a new point, not a rerun of
the archived one.

1. `just fetch terminalbench89` (with `QBENCH_TRACE_ROOT` naming the bucket) copies the trace into the trace cache and
   checks its sha256; the run does the same before it starts.
2. Set up one venv per engine. SGLang 0.5.23 compiles prefill CUDA graphs at start with `ninja` from its venv, and
   finds its CUDA toolkit at `nvidia/cu13` inside the venv. A server starts from an empty environment (law 6), so
   both go in through `engine.env`, as below.
3. Run both engines on one GPU, one after the other:

```
C=<a cache dir on an exec-mounted disk>; V=<vLLM venv>; S=<SGLang venv>
qbench xval configs/runs/xval-llama-terminalbench.yaml --engines vllm,sglang \
  --set engine.model=<local Llama-3.1-8B-Instruct dir> --set engine.port=18601 \
  --set vllm:hardware.provision.py=$V/bin/python --set sglang:hardware.provision.py=$S/bin/python \
  --set "vllm:engine.env={TMPDIR: $C/tmp, TRITON_CACHE_DIR: $C/triton-vllm, TORCHINDUCTOR_CACHE_DIR: $C/inductor-vllm, VLLM_CACHE_ROOT: $C/vllm, PATH: $V/bin:/usr/local/bin:/usr/bin:/bin}" \
  --set "sglang:engine.env={TMPDIR: $C/tmp, TRITON_CACHE_DIR: $C/triton-sgl, TORCHINDUCTOR_CACHE_DIR: $C/inductor-sgl, CUDA_HOME: $S/lib/python3.12/site-packages/nvidia/cu13, PATH: $S/bin:/usr/local/bin:/usr/bin:/bin}"
```

The env differs only in install paths and cache dirs, which compare does not count as runtime env.

### The archived 27 Nov point

What the archived point measured on 27 Nov 2026, one run per engine, vLLM first, before the yaml pinned the KV pool.
Both runs sent all their planned requests (vLLM 1,168, SGLang 1,191), with KV of 838,144 and 845,646 tokens (the
yaml's 819,200, 12,800 blocks of 64 tokens, is under both), and the client's event loop was late by 0.3 and 0.2 ms at
p99. The steady window ran from 1,399 s and 1,371 s to the end, with 588 and 604 requests fully inside. The largest
mix gap was 2.4% in output tokens at p50, and no ratio was withheld.

| Steady window | vLLM 0.34.0 | SGLang 0.5.23 | SGLang x |
|---|---|---|---|
| TTFT p50 / p90 / p99 ms | 88.22 / 140.01 / 293.46 | 59.37 / 100.52 / 254.22 | 1.49 / 1.39 / 1.15 |
| TPOT p50 / p90 / p99 ms | 11.31 / 13.19 / 14.46 | 11.27 / 13.12 / 14.36 | 1.00 / 1.01 / 1.01 |
| output tok/s | 701.59 | 706.74 | 1.01 |
| sessions/h | 32.72 | 33.92 | 1.04 |

Decode speed is the same within 1%, and SGLang reaches the first token sooner. These are single runs, with no
repeat band yet, so a gap of a few percent is not yet a difference. Plays took up to about 23 minutes, so the steady
window opened late: a first run of 30 minutes left a 400 s window whose input tokens differed 7% between the engines,
and compare withheld every ratio; that is why the point runs for an hour.

## Look at the kernels

Arm a capture with `--set engine.instrumentation=nsys`; nsys must be on the server's `PATH`. qbench passes nsys `--cuda-graph-trace=node`: by default nsys traces a CUDA graph as one unit, and both engines run every decode step from one, so a default capture holds almost none of the model's kernels and both sources refuse it.

Node tracing a whole session replay writes tens of GB (a vLLM server at 4 agents wrote 7.7 GB of nsys temp data in
7 minutes, and plays run on past `mode.duration_s`). Record a window instead: `--set engine.nsys_start_s=1800` (and
`engine.nsys_length_s`, 60 by default) starts the server under `nsys launch`, which records nothing, and qbench sends
the session `nsys start` 1800 s after the serve run begins and `nsys stop` 60 s after recording began (`nsys start`
took 4 s to return on the H200). Pick a start inside the steady
window of an earlier run. run.json's `provenance.nsys_window` says when it started and stopped and whether a report
was written; a run that ends before the start has no capture. The window needs `hardware.launcher=local` and a serve
run. Then:

```
qbench profile --run results/<run> --source kernels --kernel-steps <decode steps in the window>
qbench profile --run results/<run> --source timeline [--kernel-window <NVTX range>]
```

- `kernels` is the table: GPU time per decode step by kernel family (GEMM, attention, collective, norm, MoE
  routing ...) and the top kernels, with per-call percentiles over the launches the window holds whole (a launch it
  cuts adds only its clipped time). A kernel is shown by its short name and kept apart by
  its full one; the short name sets its family unless it says nothing (every CUTLASS kernel, FlashAttention 3's
  included, is `device_kernel`, and nsys cuts long Triton names), and then the full name does.
- `timeline` writes `kernels.trace.json`, which https://ui.perfetto.dev opens: one row per GPU, one track per CUDA
  stream, one bar per kernel, colored by family, with its grid, block, registers and shared memory. It shows what
  the table cannot: the gaps between kernels (launch overhead, host stalls) and the order of work within a step.
  Run it on each engine's run of an xval to see where their step times part.
- A per-SM view inside one kernel, like HazyResearch's megakernel profiler, needs timestamps written by the kernel
  itself; stock vLLM and SGLang kernels do not write them.
