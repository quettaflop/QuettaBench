# QuettaBench

Measures LLM serving engines on production-shaped workloads, and compares the QuettaServe engine against vLLM per decode step. One command, `qbench`, with seven subcommands: `run | profile | compare | xval | export | fetch | upload`, and `just provision` for box setup.

## Quickstart

```bash
pip install -e .                       # gives the qbench command; add .[probe] on a GPU host, .[s3] for a bucket
export QBENCH_TRACE_ROOT=s3://<bucket>   # or a local folder with the bucket's traces/
just fetch terminalbench89             # a named trace into the trace cache; prints its path there

just provision configs/runs/llama.yaml --dry-run \
    --set hardware.provision.py=/venv/bin/python --set llama:hardware.provision.weights=/w/llama
just run configs/runs/llama.yaml --dry-run --set engine.model=/w/llama   # Config + LaunchSpec, starts nothing
just confirm configs/runs/xval-llama-terminalbench.yaml --set engine.settings=stock \
    --agents 8 --selftest-s 15 --selftest-turns 1 --results-dir "$(mktemp -d)"
just run configs/runs/llama.yaml --set engine.model=/w/llama   # -> results/llama/
qbench profile --run results/llama --source metrics --source energy
qbench compare results/<ours> results/<theirs>     # compares two results dirs
just xval configs/runs/xval-llama-terminalbench.yaml --engines vllm,sglang \
    --set vllm:hardware.provision.py=<vLLM venv python> --set sglang:hardware.provision.py=<SGLang venv python>   # one yaml per engine, then one table
qbench export --results results/llama --dest <export dir>   # the builders but kernel_tables
qbench export --only kernel_tables --results results/probes --kernel-dest ../QuettaSim/data   # -> kernel_data/{graph,eager}/
just upload results/llama              # on the box with the bucket keys: -> runs/<gpu>/<name from run.json>/
```

`just confirm` is a vLLM practice run. Use a fresh, empty results folder on every invocation. Add `--server PORT` to smoke-test a running vLLM server. SGLang confirm is unsupported. Campaign sign-off requires separate validation.

Without `just`, every recipe is one line: `python3 -m quettabench.cli run ...`, `python3 -m quettabench.provision ...` for `just provision`. `just test` runs pytest; `just lint` runs the pre-commit hooks (ruff, mypy, typos and the rest) when pre-commit is installed, else ruff alone.

## Config

A run is one yaml in `configs/runs/` naming a model (`configs/models/`), a workload, a mode and optionally a `matrix:` sweep. Grids and step points live in `configs/grids.yaml`, link-profile facts in `configs/hardware/<profile>.yaml`. Matrix axes and `--set` overrides are in [docs/config.md](docs/config.md).

Precedence, highest first: `--set` > a `matrix:` point > env > run yaml > model yaml > hardware yaml > schema defaults. Unknown keys are refused. `just run <yaml> --dry-run` prints every value with its origin.

`workload.trace` names a recorded trace, `<name>` or `<name>@<sha256>` (8 or more hex digits of it), found under `workload.trace_root` (env `QBENCH_TRACE_ROOT`): `s3://<bucket>[/<prefix>]`, read through boto3 (the `s3` extra) with its standard credential chain and region, or a local folder with the same layout. A trace is `traces/<file>` with its sidecar `traces/.qbench/<file>.json` (name, file, sha256, bytes, format, endpoint, prefix_caching_required, collected, status `live` or `retired`, retired_reason). A sidecar's file is `<name>`, `retired/<name>` or `retired/<campaign>/<name>`, with no `.` segment, backslash, whitespace or control character, and no segment starting with `*`. A sidecar is refused wherever it is read when a live file is under `traces/retired/` or a trajectory disables required prefix caching. For uploaded generations a bare name resolves to the newest generation with a live sidecar. A catalog without claims requires exactly one live sidecar for that name; a pin resolves to the version whose sha256 starts with it, whatever its status, and a run on a retired one finishes marked `comparable: false`, which compare withholds. The loader resolves each trace once per matrix, pins `workload.trace` to the full sha256 and keeps the sidecar in the Config (`config.trace` in run.json), so every point replays one version. Before the first point each trace is copied once into `${XDG_CACHE_HOME:-~/.cache}/qbench/traces/<sha256>`, kept only when it has its sidecar's size and sha256, and every run reads that copy; a cached copy that no longer does is fetched again. A `trajectory` trace replays as sessions with its recorded output lengths and prefix caching on, every recorded session and turn unless the run yaml sets a session window, chosen before the sample: `workload.min_turns` (sessions of at least that many recorded turns), `max_turns` (each to that turn), and `osl_tokens` and `isl_tokens` (each cut before a turn whose output, or prompt and output, pass them); a record that is not a session is refused by file and line, never skipped; a `jsonl` trace sends each line as one request. `workload.source` takes a profile of `configs/workloads.yaml` or a local file. The legacy Mooncake and agent profiles read their original files and preserve their sampling windows. A local trajectory takes `workload.kind=sessions`. Use `workload.trace` for a pinned, comparable replay. A run on a `workload.source` no sidecar pins (a file, or a profile such as the `test` smoke or `chat-multiturn-short`) is marked `comparable: false`.

`engine.settings: stock`, the default, passes no memory or prefix-caching flag the yaml does not set, so each engine runs its own default (vLLM 0.34 sizes its KV cache from measured memory with prefix caching on; SGLang picks its own static memory fraction with its radix cache on). A grid fills `gpu_util: 0.9` and prefix caching off when unset, the settings its slope gate was measured on. Until 29 Nov every run defaulted to those two; a serve yaml that relied on them sets them to continue its curves. `engine.settings: matched` pins `kv_cache_tokens` (the KV pool of each engine instance: vLLM `--block-size 64 --num-gpu-blocks-override`, SGLang `--max-total-tokens`), `max_running`, `prefill_chunk_tokens` and `prefix_caching` through each engine's own flags, refuses one left unset, needs a server qbench launches, and ends the run failed before it measures when the server's startup log reports another value. vLLM 0.34 has no flag that sets its pool and keeps stock allocation: the block count turns its extensible KV cache off and allocates the pool whatever its memory measures, where stock sizes it from the memory left after CUDA graph capture. A matched pool the GPUs cannot hold beside the weights within `gpu_util`, at its `kv_cache_dtype`'s bytes (fp8 1, 16-bit 2; another dtype only with `engine.kv_bytes_per_token` set), is refused before launch (with `auto`, vLLM takes the KV dtype a ModelOpt checkpoint's quantization config names, fp8 or nvfp4, and no other checkpoint's, the rule a grid sizes its KV by, so for such a checkpoint that check is left to the startup log; the checkpoint read is the snapshot `engine.revision` pins in `hardware.hf_home`'s cache); one over what vLLM measured its memory holds (run.json's `server_observed.log.kv_pool_fit`) fails the run before it measures. vLLM states its pool in requests of the `max_model_len` its log reports beside it, and SGLang rounds its cap down to its page size; each is read back that way. A matched vLLM run refuses a hybrid model. vLLM logs its resolved `max_num_seqs` only at debug level, so `max_running` is checked as passed, and a speculative-decoding cut to it fails the run.

A grid run (`mode.grid` set) times decode ms per step per (ctx, bs) cell: vLLM over HTTP against a launched server (bs concurrent completions per batch, prefix cache reset per cell), QuettaServe through its cargo bench (`--set engine.name=quettaserve`). The KV tokens a grid plans its SKIPs within are sized at the KV dtype the server allocates, which is also the `kv` it reports: `kv_cache_dtype`, or under `auto` the fp8 or nvfp4 a ModelOpt checkpoint names (vLLM 0.34 `utils/torch_utils.py:463-536`), else the model's dtype. Since 30 Nov an fp8 cache holds twice a 16-bit one's tokens (Llama 3.1 8B on an H200 at `gpu_util` 0.9: 1,742,622 against 871,311), so an fp8 grid keeps cells it used to skip. A vLLM grid run with `mode.return_outputs` text or logits builds vLLM in-process instead, the only path that returns token ids, text or logits; only such a run takes `prompt_mode=corpus`, which a timing grid refuses. A grid whose prompts come from a file (`prompt_mode` trace or corpus) has its timings withheld by compare, as a run on any file no sidecar pins; FIDELITY and BAND hold scored prompts to their digests. `engine.pp` and `engine.cudagraph=false` reach the server as `--pipeline-parallel-size` and `--enforce-eager`. Every vLLM launch carries `--enable-chunked-prefill`, `--trust-remote-code` and `--enable-prompt-tokens-details` (each response's cached prompt tokens, as SGLang's `--enable-cache-report` gives them); `engine.extra.vllm` may not set them. `tests/parity/slope_gate.json` holds the HTTP-vs-in-process gate both paths passed (8x H200, vLLM 0.30.1: 15 cells, worst |delta| 0.228 ms). A serve run (`mode.grid` unset) launches the server and replays the workload against it. `mode: probe` runs a kernel probe (`mode.probe`, `mode.probe_args`) with `--out results/<run>/`. It refuses the torchrun probes (`collective`, `reparallel`, `vllm_allreduce`) and the probes that name output files (`serving_decode_grid`, `serving_stage_split`); run the torchrun probes with `python3 -m torch.distributed.run` as shown in `docs/runbooks/probes.md`, and the serving probes with `just probe`.

SGLang (`--set engine.name=sglang`, flags as of 0.5.23) runs as `python -m sglang.launch_server` under `hardware.provision.py`; provision checks that python imports sglang and reports its version, never installs it and does not ask for vLLM, so point `provision.py` at a venv that has it. Every SGLang run, a grid included, goes over HTTP, and its prefix cache reset is `/flush_cache`. The adapter adds `--enable-metrics` and `--enable-cache-report` (the per-request cached tokens in usage), maps `engine.cudagraph=false` to `--cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled` and `engine.ep` to `--ep-size` equal to tp, and refuses `engine.extra.sglang.api_key` because SGLang takes its key only on argv. SGLang counts no accepted or draft tokens over a run, so a run with speculative decoding withholds the spec section; the prefix cache hit rate comes from its cumulative cached and prompt token counters, not its windowed `sglang:cache_hit_rate`. It runs on cuda and rocm.

SGLang runs its startup warmup in the background, so it can overlap the first measured requests. A positive `mode.warmup` sends unmeasured requests first and can reduce this overlap. It cannot guarantee the server has finished warming up. A follow-up will address startup readiness.

## Session replay

Agent workloads (`mode: multi-turn` in `configs/workloads.yaml`) replay recorded agent sessions turn by turn, `mode.concurrency` agents at a time.
`hardware.launcher: attach` measures a server you started, so another harness can measure the same server.
A serve run ends failed when its requests in flight get nothing from the server for `mode.stall_abort_s` (900 s), and aborted at the first `client_error` or, in a recycled replay, at the deadline when an agent has not finished its first play.
It ends failed when the launched server's log shows a failure line, before the measured pass or in it.
A closed session run is judged inside its steady window: its status and `summary.validity` follow the window's client checks, so a client stall in the ramp or the drain withholds only whole-run figures. A window p99 loop lag over 5 ms withholds the window's TTFT alone. A run with no valid window ends `partial` with both validity flags false, as a closed `workload.pacing: interleaved` run on multi-turn sessions does: every session is admitted at once and none turns over, so use open load or per-session pacing for an `ok` run.
Before launch, qbench warns when recorded chat length plus requested output exceeds `engine.max_model_len`, since the serving tokenizer can differ. It refuses when supplied prompt IDs plus requested output exceed that limit, when output alone exceeds it, when output is unbounded under `mode.ignore_eos` or `mode.exact_output_length`, or when `mode.timeout` cannot cover a session turn at 200 ms a token.
The contract (every field, every withhold rule, the timing definitions) is in [docs/session-replay.md](docs/session-replay.md).

## Provisioning

`quettabench/provision.py <run.yaml>...` checks, and sets up when missing: cache dirs under `hardware.provision.cache_root`, a python with vLLM (`provision.py`, else pip install `provision.vllm_spec`), `provision.nccl_lib` (Blackwell needs NCCL >= 2.28), a QuettaServe checkout (`quettaserve_dir`, else cloned from `quettaserve_repo` at `quettaserve_commit`), and per run the bench binary (`bench_bin`, else built), the engine checkpoint (`quettaserve_checkpoint`), the moe config (`quettaserve_config`) and the vLLM weights (`weights`, else `hf_id` downloaded). Per-run values take a `<run>:` prefix: `--set qwen3:hardware.provision.weights=/w/qwen3`.

It is idempotent. Anything it cannot resolve prints `MISSING: <what>`, and it exits 1 after listing them all; nothing is guessed. `--dry-run` prints the plan and writes nothing. A complete pass writes `.env` (caches, PYTHON_BIN, LD_LIBRARY_PATH; `just` loads it) and prints the `qbench run` lines for both engines, or the vLLM line alone for a model yaml without a `quettaserve:` block.

## One image on a fresh box

`just image [<base>]` builds `docker/Dockerfile`, qbench installed editable on the platform's vLLM image (default `vllm/vllm-openai:v0.26.0`), tagged `qbench:<short sha>` with the sha in `QBENCH_SHA`. On a non-cuda base add `--build-arg NIXL=` (the NIXL wheel is cuda only). Bases whose tags were checked on Docker Hub or in the vendor docs:

| `hardware.backend` | base image | source |
|---|---|---|
| cuda | `vllm/vllm-openai:v0.26.0` (tested on H200 and RTX 6000 Pro) | Docker Hub |
| rocm | `vllm/vllm-openai-rocm:v0.30.0` | Docker Hub; vLLM `docs/getting_started/installation/gpu.rocm.inc.md` |
| tpu | `vllm/vllm-tpu:v0.30.0` | Docker Hub; tpu-inference docs |
| neuron | `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.24.0.1.1.0-neuronx-py313-sdk2.32.0-ubuntu24.04` (vLLM 0.24 with vllm-neuron) | AWS Neuron DLC quickstart (SDK 2.32.0) |

`hardware.backend` picks the devices a launched server sees (`CUDA_VISIBLE_DEVICES`; `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` on rocm; `TPU_VISIBLE_CHIPS` with its process bounds on tpu; `NEURON_VISIBLE_DEVICES` on neuron, with `NEURON_RT_VISIBLE_CORES` unset) and, with `hardware.launcher: docker`, the device flags. On tpu `engine.dtype=float16` is refused; nsys, `hardware.provision.nccl_lib`, the transformers reference and `mode.return_outputs` grids (in-process vLLM) are cuda only. The kernel probes run on cuda and rocm through `probes/_timing.py` (rocm is mock-tested only, and `--ncu` is cuda only), `gemm` and `elementwise` also on cpu; tpu and neuron refuse, and `qbench run` `mode: probe` refuses rocm too, so a rocm probe runs as `just probe`. Only cuda checks which GPUs are busy, the pinned `hardware.visible_devices` too (a GPU holding 1000 MiB or more is refused), and after a server under nsys stops, that its GPUs came free; rocm, tpu and neuron runs must set `hardware.visible_devices`, else they take devices 0..n-1. amd-smi, neuron-ls and tpu report no memory size, so grids there run without the KV SKIP.

A managed CPU HTTP server gets CPU-specific device selectors before it starts. vLLM starts in the configured Python interpreter (`hardware.provision.py`, default `python3`) with `VLLM_TARGET_DEVICE=cpu` and checks its resolved platform before loading weights. SGLang starts with `--device cpu` and its native CPU engine. It preserves installed general plugins, including tokenizer hooks. An explicitly requested general hook must be importable and its name must select only a general plugin. SGLang CPU serving refuses Ray GPU placement and the Metal MLX worker. CPU Docker launches use ordinary `runc` without accelerator devices. The server interpreter clears vendor device selectors inherited from the image before importing the engine. On a CPU attachment the client skips accelerator inventory; the existing server's hardware remains unverified.

Mount the HF cache, so `engine.model` can be a repo id, the vLLM compile cache and `results/`:

```bash
docker run --rm --gpus all --network host --ipc host -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v ~/.cache/vllm:/root/.cache/vllm -v $PWD/results:/opt/qbench/results \
    qbench:<sha> run configs/runs/llama.yaml --set engine.model=meta-llama/Llama-3.1-8B-Instruct
```

On 2026-10-12 this command (Qwen3-4B, GPU 0, HTTP grid) agreed with the same qbench source run outside docker on vLLM 0.26.0 (GPU 1) within 1.51% on 15/15 cells, mean +0.52%:

```bash
docker run --rm --gpus '"device=0"' --network host --ipc host \
    -v ~/hf:/root/.cache/huggingface -v ~/qbt-run2/docker:/opt/qbench/results \
    -e HF_HUB_OFFLINE=1 -e HF_HOME=/root/.cache/huggingface \
    qbench:81ac0e4 run configs/runs/llama.yaml --results-dir results \
    --set hardware.link_profile=pcie --allow-unverified \
    --set engine.model=/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
    --set engine.port=8040 --set run_name=docker_qwen4b
```

## Running inside docker

`hardware.launcher: docker` runs the server in `engine.image` (`docker run -d`, the GPUs, the port, and the repo, `hardware.hf_home` and an absolute `engine.model` dir mounted read-only at their host paths, and `results/<run>/` read-write so nsys output lands there); `configs/runs/llama-tp1-docker.yaml` is the example. `engine.image` under another launcher is refused, since that server would not use it. Provision never pulls; pull the image yourself. The docker backend is validated on one cuda host (the 2026-10-12 check above); its rocm, tpu and neuron device flags are tested against mocks only.

```bash
docker pull vllm/vllm-openai:v0.26.0
just run configs/runs/llama-tp1-docker.yaml --dry-run --set engine.model=/w/llama   # prints the docker command
just run configs/runs/llama-tp1-docker.yaml --set engine.model=/w/llama
```

## results/<run>/

| file | written by | holds |
|---|---|---|
| `run.json` | run | schema_version, provenance (the code as `bench_sha`, `bench_dirty` and `bench_source_sha256`; secrets redacted), config (a named trace's sidecar as `config.trace`), origins, summary, steps, run_status |
| `rows.jsonl` | probe run | one `ProbeRow` per measurement or recorded skip (probe, table, key, value, timing). Export uses measured rows |
| `requests.jsonl` | run | one row per request (grid: per request of every batch, `cell` tells them apart), appended as each finishes |
| `engine.json`, `server.log` | launcher | endpoint, pid, launch spec of a launched server |
| `bench.log` | QuettaServe runs | the bench's stdout per cell |
| `profile.json` | `qbench profile` | metrics, energy, cost, accuracy; never changes run.json |
| `nsys.*`, `nsys-<ctx>x<bs>.*` | `engine.instrumentation=nsys` | the capture armed at launch (QuettaServe: one per bench cell) |
| `nsys-window.log` | `engine.nsys_start_s` | the `nsys start` and `nsys stop` qbench sent, with their output |
| `kernels.trace.json` | `qbench profile --source timeline` | the nsys window as a Chrome trace: every kernel, memcpy and memset per GPU and CUDA stream |

A matrix goes on past a point that fails, printing its `FAILED <run> (<status>): <reason>` line as it fails, and exits with the first failed point's code; run again, it keeps the points already done and refuses any other leftover in a `results/<run>/` ([docs/config.md](docs/config.md)). `--overwrite` empties every point's dir first: every file and subdirectory there belongs to the old run, so `profile.json` and the nsys export go with it. Only a real dir directly under the results dir that holds `run.json`, `requests.jsonl` or `engine.json` is ever emptied; a symlink or a dir qbench did not make is refused. `run_name` (the yaml stem or `--set run_name=`) matches `[A-Za-z0-9][A-Za-z0-9._-]*` and is none of `probes`, `compare`, `baselines`; matrix suffixes are cut to that charset. `--reuse-server` runs consecutive matrix points that share an engine and hardware config against one server, started by the first point and stopped after the last; each point keeps its own run dir with a copy of `engine.json`, and every point must set `mode.reset_prefix_cache` so it measures from an empty prefix cache.

Grid runs write no `results/baselines/*.json`; `qbench compare` reads the run dir, and also reads baselines json files. Each probe run writes its own `results/probes/<gpu>/<probe>/<run-id>/` (the run id is its UTC start, e.g. `20261011T120000.000000Z`): `run.json` (argv, provenance, run_status) and `rows.jsonl`, one `ProbeRow` (probe, table, key, value, timing) per measured row, written as each is measured so a crash keeps them; a row containing only a `skipped` reason is excluded from counts and tables. A run with no measured rows or output file of its own ends failed. `qbench export` builds every kernel table from those rows, unioning every ok run's rows per table on the probe's row key, the run that finished last winning a key, and takes a table with no row key from the run that finished last (`docs/runbooks/probes.md`). It merges into the tables QuettaSim already holds, keeping their rows unless a run supersedes them, and stops where it would drop one unless given `--replace-tables`, which replaces just the tables that would stop. It is the only route to QuettaSim.

Softmax is timed only where it is its own kernel. `just probe softmax --gpu-label <gpu>` (`probes/softmax.py`) times the sampler's and MoE routing's softmax (torch and vLLM's `topk_softmax`), and an unfused attention stand-in: QK^T, softmax and PV as three ops beside the fused kernel at flash_attn's shapes, which shows what softmax costs as a separate pass, not inside the fused kernel. Softmax inside fused attention has no kernel boundary and no tool times it; `--ncu` adds the fused kernel's instruction share per pipe, whose XU share bounds its exp work as a share of instructions, not a time. `qbench profile --source kernels` reports the `softmax (MoE routing)` and `softmax (standalone)` families with per-call p50 and p99 (`docs/runbooks/probes.md` "Softmax").

## Compare

### Measurement contract

Both columns time the same quantity: steady-state decode ms per token at a resident batch, pipelined, synchronized only at the ends, at matched (context, batch, tp). The vLLM side is the slope of batch wall time over the step points (`configs/grids.yaml`), refit up to `mode.fit_attempts` times until r2 >= 0.999; the engine side is the bench's pipelined loop (K steps, one sync). `max_seq = ctx + timing_steps + max_seq_headroom` changes only the engine number; the vLLM side uses the model's `max_model_len`. A cell needing more than 80% of the KV tokens left after weights and a 5 GiB per-GPU reserve is skipped, as is one with ctx + max(step_points) + 2 > max_model_len.

### Engines head to head (xval)

`qbench xval <run.yaml> --engines vllm,sglang[,...]` runs the yaml once per engine, the first as the reference, then prints each matrix point's comparison and writes it to `<results-dir>/compare/xval-<point>.json`. Each engine's runs are `results/<run>-<engine>[-<matrix point>]/`. Every engine gets the same Config except what the engine owns (and an adapter refuses an `engine.extra` flag its field table owns, so `kv_cache_dtype` or a quantization cannot differ through it): `engine.image`, `engine.env`, `engine.port`, its own `engine.extra.<engine>` block and `hardware.provision`; an `<engine>:` prefix sets one of those for one engine (`--set sglang:engine.port=30000`), and any other prefixed path is refused. Every engine's launch is translated before the first one starts, so a setting one engine refuses stops the comparison before any GPU time. A recycled session point needs `workload.salt_run` set, so both engines' plays carry the same salts and every engine gets the same prompts (`docs/session-replay.md`). A serve point needs `mode.pin_sampling=true`: each request then carries `top_p` 1 and neutral repetition, presence and frequency penalties, since vLLM and SGLang each fill what a request leaves out from the model's `generation_config` by their own rules (off, a request carries none of those four fields). An engine run that fails is reported and the rest still run, and a rerun keeps the engine runs that are already done, as `qbench run` does. The yaml's named traces resolve once for every engine. `--dry-run` prints every Config and LaunchSpec; `--report-only` compares runs already on disk, each held to the trace its run.json records, and reads no trace root and builds no launch; it withholds a point whose runs on disk xval would not have made, or cannot read. What makes a ranking fair, how to run the current H200 point (`configs/runs/xval-llama-terminalbench.yaml`) and how to look at the kernels is in [docs/xval.md](docs/xval.md).

An xval serve point needs `engine.settings: matched` and, with CUDA graphs on, `engine.graph_max_batch`: each is a shared field set once for every engine. `engine.kv_cache_tokens`, `engine.max_running` (vLLM `--max-num-seqs`, SGLang `--max-running-requests`), `engine.prefill_chunk_tokens` (`--max-num-batched-tokens`, `--chunked-prefill-size`), `engine.graph_max_batch` (the largest decode CUDA graph in requests: vLLM `--compilation-config.max_decode_cudagraph_capture_requests`, SGLang `--cuda-graph-max-bs-decode`; each engine keeps its own prefill graphs; refused with `engine.cudagraph=false`, and refused where an engine would capture another largest batch: vLLM caps it at `max_running` and `prefill_chunk_tokens`, SGLang at `max_running`) and `engine.revision` (`--revision` on both; run.json's `weights_revision` resolves it). Unset in a stock run, each engine keeps its own default, which its startup log records; QuettaServe's bench refuses them. An `engine.extra` key that reaches a flag the table sets is refused whole, as a dotted field inside it, as a prefix both engines' argument parsers would expand to it, or under another name its parser takes for it (vLLM's `--no-` and `--disable-` forms of a switch and `--device-memory-utilization`, SGLang's `--tensor-parallel-size` and the like), and so is a `config` file of flags.

A serve point is one serving table: the steady window of a session run, or serve's whole run for a single-turn run, each metric as how many times better than the reference (above 1 is better, whether the metric is a latency or a rate). A run's ratios are withheld, with the reason named, when it is not comparable on its own, its `plan_hash` differs, its shared setup differs, its GPU or weights revision differs, its server's startup log shows a different tensor, pipeline or data parallel size, prefix caching, chunked prefill or speculative decoding on or off, or another max running requests, prefill token budget or largest CUDA graph batch (a server whose log qbench did not read, as an attached one, withholds: nothing about it is known), two engines' KV pools are more than 5% apart (pin both with `engine.kv_cache_tokens`), a runtime variable in `engine.env` (`NCCL_*`, `TORCH*`, `PYTORCH_*`, `CUDA_DEVICE_MAX_CONNECTIONS` and the like; not install paths or where caches and debug files go, `env_map.location_env`) is set differently, a request both engines completed was served at another prompt length (rows joined by session and turn, or a single-turn request's index, under the one `plan_hash`: a chat template or tokenizer one engine applies differently) or no request joins at all, both engines run speculative decoding (each names its method its own way and SGLang counts no accepted tokens, so the setups cannot be shown to match), either engine keeps a KV tier in host memory (vLLM's KV offloading or a KV connector, SGLang's hierarchical cache, LMCache or FlexKV: it serves prefixes the other prefills again, and two tiers cannot be shown to match), two runs of one engine differ in any way `qbench compare --servers` names, its latency rules differ (percentile method, the TTFT or TPOT rule, the run.json schema), or its window workload mix differs past 5% (across engines without uncached prefill tokens: each engine caches the same prompts at its own block size, so that is a result, not the mix); serve's whole-run window has no mix, so there the output lengths of the requests both runs completed must agree within 5% at p50 and mean, and where neither run recorded them both must pin them (`mode.exact_output_length` or `mode.ignore_eos`). A run with no steady window has no numbers. Chunk gap ratios rank runs of one engine only: a chunk is as many tokens as the engine puts in one stream event, so across engines the row shows both values, no ratio, and a NOTE. The table's `SETTINGS` line says `matched` with the values, or each run's settings and each pinned setting its server reported differently. A grid point pairs each engine's cells with the reference's, as `qbench compare` does. `qbench compare` on two serve run dirs prints the same serving table, the second dir as the reference.

### Withhold rules

The table prints a ratio only for like with like. It is withheld when the method differs (criterion groups synchronize every iteration; force with `--allow-method-mismatch`), when quantization differs (`QUANT MISMATCH`), and when serving topology differs (`SERVING MISMATCH`); two grid run dirs are also withheld when their run.json record another shared setup, GPU or weights revision, one not recorded counting as another (`SETUP DIFF`). KV dtype mismatches are flagged `KV`, rows at `bs >= comm_bound_bs` `COMM` (the TP allreduce dominates and is node-specific), fits with r2 < 0.999 `LOW R2`, eager engine loops `EAGER`. Baselines older than 14 days warn, and NCCL settings that differ between the sides print `NCCL MISMATCH`.

### Prompt modes (grid runs)

`workload.prompt_mode` (env `PROMPT_MODE`); it matters for MoE routing:

- `distinct` (default): per-slot synthetic seeds, spread routing
- `clone`: the engine benches' exact ids on every slot, identical routing
- `corpus`: sliding windows over the text at `workload.source` (`QBENCH_CORPUS`); in-process, so `mode.return_outputs` runs only
- `trace`: prompts from the replay JSONL at `workload.source` (`QBENCH_TRACE`)

The baseline records the mode and the table prints it.

### QuettaServe families

The model yaml's `quettaserve:` block names the cargo `crate` and `test`, the env prefix (`DS_`, `QW_`) and the family:

- `moe` (deepseek): needs `engine.extra.quettaserve_config`; an inherited `<P>_LAYERS` is removed, since layer truncation would invalidate the run. `engine.layers=N` sets it on purpose for a layer-truncated run; compare ignores the `layers=N` lines.
- `gdn` (qwen3 and other linear-attention hybrids): exact kernels only when `engine.extra.gdn_dir` holds the vLLM GDN cubins (the loader panics without them), else the tiled rust suite; custom all-reduce at tp >= 2; the exact suite has no CUDA-graph wiring, so it runs eager, rust runs graph.
- `dense`: nothing extra.

A host without cargo sets `engine.extra.bench_bin` to a prebuilt test binary.

### NCCL link profiles

`hardware.link_profile` is detected once (an NV* link in `nvidia-smi topo -m` is nvlink, else pcie; non-cuda backends take nvlink) and feeds both engines. pcie pins `NCCL_ALGO=allreduce:tree;allgather:ring`, `NCCL_PROTO=Simple`, `NCCL_P2P_LEVEL=SYS` (without it cross-socket links fall back to TCP), `LLMSRV_NO_NVLS=1`, `LLMSRV_TWOSHOT_MIN_BYTES=0`, `NCCL_IB_DISABLE=1`. nvlink exports only `NCCL_IB_DISABLE=1`: NCCL picks NVLS/LL128 and the engine keeps its peer all-reduce. Empty values are never exported. The caller's `NCCL_ALGO`/`NCCL_PROTO` win.

### Correctness

Agreement is two runs compared by `qbench compare`. Runs with `mode.return_outputs=text` give greedy-agreement rows (engine vs vLLM text); runs with `mode.return_outputs=logits` give the FIDELITY gate, vLLM against the transformers reference on the same grid prompts:

```bash
qbench run configs/runs/llama.yaml --set mode.grid=smoke --set mode.return_outputs=logits \
    --set engine.cudagraph=false --set engine.model=/w/llama --set run_name=llama-logits
qbench run configs/runs/llama.yaml --set mode.grid=smoke --set engine.name=reference \
    --set engine.model=/w/llama --set run_name=llama-reference
qbench compare results/llama-logits results/llama-reference
```

FIDELITY passes only with zero hard disagreements. A flip is a near tie only when the reference scored the engine's token within 0.125 of its winner. The first three checks establish eligibility. If any fails, FIDELITY is WITHHELD (exit 1 without a floor).

- Both runs finished ok, recorded an engine version or commit, and scored the same prompts in their own planned order at every position. Every true-token log probability must be nonpositive.
- Each run has its own resolved path and a distinct pair of start and finish timestamps, both with time zones. A renamed copy still counts as the same run.
- Both runs scored the same verified checkpoint, identified by a local directory's SHA-256 or a pinned Hugging Face commit. Explicit vLLM `load_format=pt` withholds FIDELITY even for an older record claiming a verified checkpoint.
- For eligible runs, an argmax flip with a reference top-two gap of 0.125 or less requires a usable set of near-tie tokens from the reference. A missing or unusable set leaves the flip unresolved. FIDELITY is WITHHELD if there are unresolved flips and no hard disagreements. A hard disagreement makes FIDELITY FAIL.

Both scorers need a canonical safetensors checkpoint. Use one local directory or the same pinned Hub commit. The directory must contain a supported `config.json` and either a single `model.safetensors` or an index that names exactly the top-level safetensors shards and assigns every tensor to its actual shard. Nested `.safetensors`, `.bin`, `.pt`, `.pth`, and `.gguf` weights withhold scoring except in the top-level `original/` directory. Hugging Face local-download metadata can coexist with the checkpoint. Alternate weights, adapter configs, config redirects, unrecognized remote-code mappings, and vLLM loader or config overrides withhold the identity. A nonempty `VLLM_MODEL_REDIRECT_PATH` in the shell or `engine.env` also withholds vLLM scoring. Enabling `VLLM_USE_MODELSCOPE` (`1` or `true`) withholds vLLM scoring for Hub IDs. vLLM supports `auto` and `safetensors`. Of the extra in-process options, only `load_format` and `served_model_name` can be used for a verified score.

For a Hub ID, download the full snapshot first. The Hub client must have its file inventory for that commit in the cache under `$HF_HOME/hub` (or its default Hub cache). Both scorers load that local snapshot. Every listed file must match its recorded size and Git or LFS blob identity, including files outside the weight index. Digests for large local files are cached under `$XDG_CACHE_HOME/qbench/checkpoint-digests` (default `~/.cache/qbench/checkpoint-digests`) and recomputed after a file changes. A partial cache or a client without cached-tree support withholds the gate. The run records the reason in `provenance.scored_checkpoint_why`.

deepseek has no transformers reference. Its correctness comes from the engine's own batch gates.

### Truncated-model verification

A model cut to its first N layers cannot be checked on a free-running greedy chain: bf16 rounding flips its router within a few steps. The check is teacher-forced logits against a float32 reference anchor, passing when the engine's argmax flips are no more than the reference's own at the engine's dtype (the noise floor). `engine.layers=N` cuts the reference (and sets the QuettaServe batch_bench's `<P>_LAYERS`); vLLM loads a checkpoint dir cut the same way as `engine.model`, built by `data/truncate_checkpoint.py`, whose `qbench-lineage.json` records the parent and the cut. A partial parent can attest a cut if it contains every shard needed by the selected layers and shared weights. Quantization metadata (`hf_quant_config.json`) contributes to the identity. Kimi-K3 cuts can retain their two original `auto_map` mappings when the three model and configuration modules match the [reviewed source commit](https://huggingface.co/moonshotai/Kimi-K3/tree/f831ab66814297da540d832a5235f8e904f29d06). A changed module or unrecognized mapping withholds the score. `qbench compare <ours> <anchor> --floor <run>` prints the BAND line, and BAND alone sets the exit code. It passes when the engine flips no more argmaxes than the worst floor run over the whole grid and in every cell. BAND is WITHHELD if any of these checks fails.

- The candidate, anchor and every floor satisfy the three FIDELITY eligibility checks above, including independent runs, nonpositive true-token log probabilities, and the vLLM `load_format=pt` rule.
- The anchor is a float32 reference. Each floor runs the same reference version, checkpoint and layer cut at the candidate's dtype.
- Every anchor and floor prompt records IEEE mode for float32 cuBLAS matmuls, with no recorded override forcing TF32. Rerun older references missing this evidence. cuDNN convolution and fused attention can use other arithmetic.

```
qbench run <run>.yaml --set mode.return_outputs=logits --set engine.model=<cut dir> --set run_name=truncated-vllm
qbench run <run>.yaml --set engine.name=reference --set engine.model=<parent dir> --set engine.layers=N --set engine.dtype=float32 --set run_name=truncated-f32
qbench run <run>.yaml --set engine.name=reference --set engine.model=<parent dir> --set engine.layers=N --set engine.dtype=bfloat16 --set run_name=truncated-bf16
qbench compare results/truncated-vllm results/truncated-f32 --floor results/truncated-bf16
```

To check floor determinism, score twice in separate runs and verify argmax agreement at every position and a maximum log-probability delta of zero. `qbench profile --source kernels` gives per-kernel GPU time per decode step from an nsys-armed run, and `just probe moe --routing --gpu-label <gpu> --model <model>` (`probes/moe.py --routing`) dumps one MoE block for an engine-side diff.

`qbench profile --source timeline [--kernel-window <nvtx range or START:END seconds>]` draws the same capture as a timeline: it writes `kernels.trace.json`, which https://ui.perfetto.dev opens (Open trace file). Each GPU is a process and each CUDA stream a track; each kernel is a bar named by its kernel, with its family (the `kernels` table's) as the category and its grid, block, registers and shared memory in its args, so gaps between kernels (launch overhead, host stalls) and the order of GEMM, attention and collective kernels within a step are visible. A capture over 1,000,000 events is refused rather than cut, since a timeline missing events reads as idle GPU time; name an NVTX range, or a span of seconds from the capture's first kernel (`--kernel-window 60:61`, also read by the kernels source), since a server's own capture has no NVTX range around the part worth drawing. The kernels source counts only complete launches in `us_per_call` and reports null when the window cuts every launch. qbench arms nsys with `--cuda-graph-trace=node`, so each kernel inside a CUDA graph (a vLLM or SGLang decode step) is listed; both sources refuse a capture with graphs traced whole, nsys's default, whose kernels it does not hold. A torch-armed run's `torch_trace.json` opens in the same viewer as it is.

### Model notes

llama is verified. deepseek, qwen, qwen3, glm53 and glm53flash are bring-up (`verified: false`, run with `--allow-unverified`) until a clean golden run. MLA and hybrid stacks must set `kv_bytes_per_token`; the dense per-head formula overestimates their KV (the loader refuses them without it). So `configs/runs/qwen.yaml` does not load until `kv_bytes_per_token` is set in `configs/models/qwen35_9b.yaml`: qwen is hybrid attention, and the loader refuses rather than fall back to the dense formula. deepseek needs the DeepSeek vLLM fork, the tp-sliced fp4 checkpoint (ds-0731-tp8-fp4), and its KV differs by design (engine bf16 latent vs `fp8_ds_mla`), so its ratios are withheld. glm53 and glm53flash have no engine bench yet: vLLM side only. deepseek_v41_flash, qwen38_flash_next and qwen38_max_nvfp4 are bring-up for vLLM serving runs, sized from their safetensors index. `comm_bound_bs` is set only after a measured grid, never copied across models.

## Layout

```
quettabench/cli.py        qbench: run | profile | compare | xval | export | fetch | upload
quettabench/runner.py     run: load, build the Trace, translate, launch, drive, serve, write
quettabench/provision.py  box setup, --dry-run plan, MISSING: and stop
quettabench/config/       schema (with topology rules), loader (yaml + --set + env), env_map
quettabench/workloads/    traces: live (with the profiles registry), sessions, grid, named traces and qbench fetch
                          (traces.py); arrival schedules
quettabench/engines/      adapters (vllm, sglang, quettaserve), drivers (with the reference adapter), launcher
quettabench/compare.py   pairs two runs' cells; serving table; withhold rules; agreement rows
quettabench/xval.py      one yaml per engine through the runner, then compare's tables
quettabench/upload.py    qbench upload: run dirs and traces to the bucket, never overwriting
quettabench/modes/serve.py  the one measurement procedure: replay, sessions, grid cells
quettabench/metrics/      percentiles, step fit, the results writer
quettabench/profiling/    sources the profiler attaches with
quettabench/probes/       kernel probes
quettabench/export/quettasim.py  the one route to QuettaSim: tp_comm, roofline_utils, serving_decode_grid,
                          kernel_tables
configs/                  models, runs, grids, hardware
docker/Dockerfile         qbench on the vLLM image (just image)
docs/runbooks/            the probe guide (probes.md)
docs/config.md            matrix axes and --set overrides
docs/session-replay.md    the session replay contract
docs/xval.md              engines head to head: fairness, the H200 point, kernels
tests/golden/             characterization fixtures
tests/contracts/          one test module per package area, plus the compare contracts and GPU smoke
tests/parity/             the committed HTTP-vs-in-process slope gate and its test
data/                     trace build scripts; not imported by the package
```

## Data

The bucket, an `s3://` trace root:

| prefix | contents |
|---|---|
| `traces/` | Trace payloads and `SHA256SUMS`. A sidecar at `traces/.qbench/<file>.json` records status. A retired payload can stay at its original path. |
| `runs/<gpu>/<run>/` | Completed measurements. Failed attempts go under `archive/failed/<gpu>/` and partial ones under `archive/partial/<gpu>/`, or `archive/failed-no-gpu/` and `archive/partial-no-gpu/` when the GPU was unknown (an attached server's run names none), so the point's ok rerun takes its name here. |

Run `qbench upload <run dir>...` on the box with bucket credentials. A probe run is refused: probe results leave only by `qbench export`. A live catalog key requires an explicit ok status. A completed run outside a grid gets a live key only on a named trace the bucket holds live, a live sidecar with the run's pinned sha256; a run on a `workload.source` outside a grid, on a trace the bucket does not hold live, or one that compare withholds as not comparable (`compare.not_comparable`) goes under `archive/non-comparable/<gpu>/`. The catalog name records the model, precision, parallelism, engine version, pinned workload and concurrency (or the grid). A digest adds the settings that change the measurement, when they differ from their defaults, so a name with every such setting at its default stands as before; an integral float reads as the int it equals, so `3600` and `3600.0` name one point. Failed and partial runs keep their status and an attempt name derived from the run name and full start timestamp. A malformed run is reported by directory and the batch continues.

Concurrent runs can share a results root when their point names differ. Each invocation reserves its point directories before preparing the matrix and holds them through server release, including with `--overwrite`. A runner creates its results root, with any missing parents, locks the root, shared, and its points, and locks nothing above the root; it refuses to empty a point that holds another active run's root or point. A directory with no read permission bits can host preassigned points, but qbench refuses to recursively clear that directory as a point. Process exit releases the locks. The results filesystem must support shared and exclusive directory locks across all participating runners.

A serving point records its measured summary with `run_status.status=finalizing` until the runner checks the server log and releases the server. With `--reuse-server`, each point waits for that shared release. Upload refuses a finalizing record. If the runner was killed during release, retain the record for diagnosis and rerun with `--overwrite` to replace it.

A normal run upload first creates its manifest claim under `.qbench-uploads/` with `If-None-Match: *`. A competitor that cannot create the claim stops before writing files. A create that finds the very bytes it sent already there counts as written: the SDK retries a PUT whose reply timed out, and the retry meets the first. The final `run.json` publishes the run. Upload scans and hashes private, streamed copies to keep bucket keys, inventory and transmitted bytes consistent. Each file is read in place for its sha256 and the secret scan before the claim; after it, each is copied, held to its claimed sha256, sent and removed before the next, so at most run.json's copy and one file sit on disk. Changes to the local inventory or contents before the final PUT stop publication, and from its record check on an upload holds the run dir's lock shared, so a run cannot write or empty the dir meanwhile. Once the final PUT succeeds, the bucket holds the validated snapshot, including for legacy or externally produced records. Later edits to the source directory do not update a published run. After an interruption use `qbench upload --resume <run dir>`. The claim must match the local inventory, including the SHA256 of run.json. Resume verifies existing objects against that inventory and conditionally creates missing ones. A completed publication or conflicting bytes cause a refusal.

`qbench upload --trace <file> --name <name>` validates the records before publication. A live upload reserves its file at `.qbench-uploads/traces/<file>.json` and then its name at `traces/.qbench/claims/<name>/<n>`. Both are created with `If-None-Match: *`. A filename reservation records the intended generation. If a different upload wins that generation, a later upload may reclaim the unused filename with `If-Match` on its abandoned reservation. A name index under `.qbench-uploads/trace-names/` lets lookups skip sidecar bodies for other published traces. Legacy sidecars identify their trace only in their contents. The payload and checksum precede the sidecar that makes the version resolvable. Use the same trace arguments with `--resume` after an interruption. The file claim must match. Resume checks an existing name claim or creates the missing generation. Retire an existing version by changing its sidecar status to `retired` and recording the reason. Its payload and claim stay in place. A new live version can then claim the next generation. An initially retired upload with `--status retired` goes under `traces/retired/`; `--retired-reason` is refused without it. The secret scan covers the trace file and its `--collected` and `--retired-reason` text. The shared `SHA256SUMS` listing uses conditional appends. `qbench fetch <name[@sha256]>` verifies the bytes and prints the cached path.

## Known open items

- `InProcessDriver` stays as the only path that returns token ids, text or logits.

### Isolated TP1 GEMM timing

Run `qbench quick-profile --model llama31_8b --gpu-label H200` with the native GEMM probe dependencies installed. The model key or YAML supplies the name and configured dtype. The shape does not depend on the model. The probe measures one synthetic BF16 eager matmul at M=1, N=4096, K=4096. A fresh directory under `quick-profile-results/` holds `report.json`, `report.md`, the native output and the probe log. The GPU label is operator input. The reports preserve the native timing method and leave unreported placement, clock and operation dtype unknown. An unsupported TP or an unsuccessful native probe exits nonzero and keeps the reason.
