# Kernel probes: tables for QuettaSim

Each run emits `ProbeRow`s into its `rows.jsonl` under `results/probes/<gpu>/`. `qbench export --only kernel_tables` builds QuettaSim's `kernel_data/graph/` and `kernel_data/eager/` tables from them, the layout `kernel_composed` interpolates. The live-server probes that sit beside them are listed under "Live-server probes" below.

The `kernel_composed` cost backend prices each serving step from measured kernel tables in QuettaSim's `data/kernel_data/`. Supporting a new GPU means profiling its kernels once and exporting the tables into that tree.

All probes time the production kernels (vLLM's `flash_attn_varlen_func`, `torch.matmul`, vLLM's vendored Gated-DeltaNet ops) with CUDA events, so no NCU is required and a torch plus vLLM environment is enough.

```bash
# from the QuettaBench repo root, any probe by module name, then its flags:
just probe gemm --gpu-label <gpu> --ncu
just probe elementwise --gpu-label <gpu>
just probe flash_attn --gpu-label <gpu> --head-config tp1 --n-heads 32 --n-kv-heads 8 --head-dim 128 --layers 32
```

Each probe run writes its own `results/probes/<gpu>/<probe>/<run-id>/` (`--out` changes the `results/probes/<gpu>/` part; the run id is the run's UTC start, e.g. `20261011T120000.000000Z`): its `rows.jsonl` and its `run.json` sit in that one dir, so `qbench export` drops the rows of a run whose `run.json` is not ok, and a later run never overwrites an earlier one. A run records its own measurements and any rows giving a `skipped` reason. Export and the measured row count omit skip-only rows. The export unions them (`kernel_tables`): a table with a row key is the union of the rows of every ok run of its probe, keyed on the probe's row key (flash_attn and chunked_prefill_attn on the head config `n_heads, n_kv_heads, head_dim`; gemm on `M, N, K`; moe on `tokens, n_experts, top_k, intermediate, hidden`; reparallel on `gpu, world, tp_from, tp_to, total_weight_gb`; softmax's attention tables on `head_config, phase, batch, q_len, kv_len, n_heads, n_kv_heads, head_dim, causal, dtype, fa_version` and its standalone table on `op, impl, phase, rows, cols, top_k, in_dtype, out_dtype`; kv_transfer on `gpu, kv_heads_per_rank, head_dim, block_size, layers, layout, tokens`; gemm's `fp8_act_quant` on its JSON key), and on a key conflict the run with the latest `provenance.pulled` (else `provenance.finished`) wins. A gemm or moe run without `--append` drops the rows of runs that finished before it. A table with no row key (one table per run: collective, vllm_allreduce, elementwise, gdn, moe routing) comes from the run with the latest `provenance.pulled` (else `provenance.finished`); collective and vllm_allreduce then merge as below. A probe that names its output file (`serving_stage_split --out`, `serving_decode_grid --out-raw`) writes its `run.json` beside that file and refuses a dir that already exists, so give each run a file in a new dir. Every probe run opens its `requests.jsonl` before it starts, so a run killed before it finishes leaves no `run.json` and export skips its rows. Every probe that emits `ProbeRow`s records each one as it is measured (kv_transfer's rank 1 hands each row to rank 0), so a crashed run's `rows.jsonl` holds every row measured before the crash; a run with no measured rows or other output file ends failed. A `ProbeRow` names its table as `<kind>/<file>`; its timing (`graph_replay`, `ncu`, `amortized_wallclock`, `eager`, `host_wallclock`, QuettaSim's mode words) picks `graph/` or `eager/`.

The one route to QuettaSim is the `kernel_tables` export builder: `qbench export --only kernel_tables --results results/probes --kernel-dest <QuettaSim data root>` (`$QUETTASIM_DATA`, or `../QuettaSim/data` for the in-repo tree) builds every `<kind>/<file>` table from the rows of the ok runs of its probe by the rule above into `<dest>/kernel_data/<dir>/<kind>/<file>` (`graph_replay`, `ncu` and `amortized_wallclock` rows to `graph/`, `eager` and `host_wallclock` rows to `eager/`), the paths `kernel_artifact_paths` in QuettaSim's `engine/backends/kernel_composed_cost.py` reads, each with the `<file>.meta.json` sidecar QuettaSim's `tools/kernel_manifest.py check` requires (mode, tool, reduce, gpu, measured). Two merges: the collective probe's and vllm_allreduce's `collectives/{gpu}_tp{N}.csv` rows become one table: the collective probe's rows (its `all_reduce` rows only when no vllm_allreduce run is there), then vllm_allreduce's `all_reduce` rows, which replace every `all_reduce` row of their world; gemm's `fp8_act_quant` joins the elementwise probe's `elementwise/{gpu}.json`. A table QuettaSim already holds is the oldest source: its rows stay unless a run holds their key (collectives on `op, world, bytes`, an empty `op` read as `all_reduce`), its repeated samples on a key included (but reparallel and kv_transfer keep the last), a JSON table's entries likewise, and the merge keeps its line ending, JSON indent and final newline. Its sidecar keeps its other fields, joins qbench's notes to its own and, when its rows stayed, spans `measured` over both and names both tools. Where its rows or columns would be dropped (a table with no row key, a gemm or moe run without `--append`, a run's table without a dest column) the export stops naming the file; `--replace-tables` replaces just those tables and their sidecars, and every other table still merges. `kernel_data/qbench_manifest.json` names the runs with rows in each table (when dest rows stayed, the runs its old entry named first, else `adopted from dest`), with the bench commit and export time, keeps the entries of tables this export did not write and its other keys, and stops the export when it is not an object with a `kernel_tables` object; with no table found it is not written. Schema contract: filenames `{gpu}[_tpN].csv`, timing split `graph/` (graphed decode) vs `eager/` (eager prefill), columns as QuettaSim's existing tables.

## Requirements
- `just` (recipe runner), and on the GPU box: python with `torch` + `vllm`.
- The target GPU. Recipes run locally, or over ssh on a fleet host (below).
- The kernel probes import `torch`, and `vllm` where they time vLLM's kernels: `flash_attn`, `chunked_prefill_attn` and `gdn` (with `triton`) at their top, `moe`, `softmax` and `vllm_allreduce` where they run one, `elementwise --vllm` and `gemm --dtype fp8`. `moe` also imports `flashinfer` for `--backend flashinfer` and `transformers` and `safetensors` for `--routing`, `reparallel` imports `numpy`, and the live-server probes `aiohttp`. They write JSON lines with the stdlib, no pandas. Keep it that way: LLMServingSim's profiler cannot run in its own documented image (`vllm/vllm-openai:v0.19.0` ships no pandas, which its `skew.py` and `meta.yaml` writer both import). Check before booking GPU time on a stock vLLM container.

## Quick start: add GPU `X`

1. Datasheet peaks: create `device_spec/X.yaml` (in QuettaSim) with `name: X`, `compute.peak_flops_per_s`, `memory.peak_bw_bytes_per_s`, `memory.total_bytes` (util_flops/util_bw are set in step 3). The YAML `name` must match the `--gpu-label` you profile with and the GT dir prefix.

2. Collect tables, from the repo root:
   ```
   just probe gemm --gpu-label X --ncu; just probe elementwise --gpu-label X     # GPU-generic
   just probe flash_attn --gpu-label X --head-config tp1 --n-heads <Hq> --n-kv-heads <Hkv> --head-dim <head_dim> --layers <L>
   just probe flash_attn --gpu-label X --head-config tp2 --n-heads <Hq/2> --n-kv-heads <Hkv/2> --head-dim <head_dim> --layers <L>  # tp2 shard
   just probe gdn --gpu-label X --gdn-geometry 9b --value-heads 32 --key-dim 128 --value-dim 128 --gdn-layers 24 --grid-size full  # Qwen3.5-style hybrids
   just probe moe --gpu-label X --geometries qwen3-30b-a3b,mixtral-8x7b,gpt-oss-20b,gpt-oss-120b --tp 1,2,4  # MoE models
   ```
   Rows land in `results/probes/X/<probe>/<run-id>/rows.jsonl`; the export builds QuettaSim's layout from them (`graph/` = graphed-decode-faithful, `eager/` = eager-prefill-faithful): `graph/gemm/X.csv`, `eager/elementwise/X.json`, `{graph,eager}/flash_attn/X[_tpN].csv` (decode; graph with `--ncu`), `eager/fa3_prefill/X[_tpN].csv` (prefill), `{graph,eager}/gdn/X_<geom>_{decode,prefill}.csv`, `eager/moe/X.csv` + `eager/moe/X_routing.json`.

3. Derive `util_flops` / `util_bw` for `X.yaml`: they anchor the analytic roofline fallback used for off-grid cells. Read them off the collected grids: `just -f $QUETTASIM/justfile derive-device gpu=X` prints both (does not edit the YAML).

4. Serving-dynamics blocks for `X.yaml` (`frontend:` / `tp_comm:` / `serving:`): the API-server host cost, tp>1 all-reduce, and per-step host overhead the kernel tables do not capture. Without them a GPU prices serving as a bare compute roofline with no frontend or comm overhead. If `X` already has GT:
   ```
   just -f $QUETTASIM/justfile serving-fit gpu=X model=<Model>   # fits frontend:+serving: FROM GT (no GPU)
   CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run --nproc_per_node=2 -m quettabench.probes.collective \
       --gpu-label X --hidden <H> --layers <L> --ops all_reduce,all_gather,reduce_scatter,all_to_all   # tp_comm:, 2 GPUs
   ```
   If `X` has no GT yet, `qbench profile --run results/<run> --source frontend --frontend-args "--gpu-label X --device-yaml <QuettaSim>/device_spec/<x>.yaml --model-yaml <model yaml> --tp 1"` measures frontend:+serving: against that run's live `vllm serve` into its `profile.json` (`frontend` section); the others print a YAML block to paste into `X.yaml`.

5. Validate against GT: `just -f $QUETTASIM/justfile xval serving` (or the suite that matches your GT) and check the cell-MAPE. See QuettaSim's `engine/README.md`.

## Running on a remote fleet host (ssh)

Set `REMOTE_HOST`, `GPU_ID` and `PYTHON_BIN`; `remote-probe` (`probes/base.py` `remote_probe`) makes its own remote dir with `mktemp -d /tmp/qbench-probes.XXXXXX`, rsyncs the probes package into it, runs the probe on `GPU_ID` (`NPROC=2 GPU_IDS=0,1` for the torchrun probes, `NCU_BIN` for `--ncu`) with `--run-id` from the local clock, and always rsyncs the run back into `results/probes/<gpu>/<probe>/<run-id>/`, a failed run's too, never overwriting a local file. The pulled `run.json` keeps the remote `provenance.finished` and gets `provenance.pulled` from the local clock, which export orders runs by; a `run.json` that cannot be stamped is warned about and left. It exits with the remote run's exit code and removes that remote dir alone once the pull succeeds; a failed pull keeps it and prints where. `--gpu-label`, `--gpu`, `--out`, `--out-dir` and `--run-id` are refused among the probe args, since remote-probe sets them. No earlier run goes up, since a run writes only its own rows. Pick a free GPU (`nvidia-smi` on the host) on shared hosts.
```
REMOTE_HOST=<host> GPU_ID=0 \
PYTHON_BIN=/home/<user>/miniconda3/envs/vllm/bin/python \
  just remote-probe gemm <gpu> --ncu --wide
```

## Probes
| probe | table (exported dir) | axis |
|---|---|---|
| `gemm` | `gemm/{gpu}.csv` (`--wide` → `gemm_wide/`; `--ncu` or `--graph` → `graph/`, else `eager/`) | M × (N,K); weights rotate past L2, as decode reads them from memory (moe rotates routings likewise) |
| `flash_attn` | decode → `flash_attn/{gpu}[_tpN].csv` (`graph/` with `--ncu` or `--graph`, else `eager/`); prefill → `fa3_prefill/{gpu}[_tpN].csv` (`eager/` always) | decode (kv×batch), prefill (seq) |
| `chunked_prefill_attn` | `fa3_cross/{gpu}.csv` (`eager/`) | chunked-prefill attention per layer over (q_len × resident_tokens), the rectangular shape neither the decode (q=1) nor the full-causal prefill grid covers; on long-ISL traces it dominates prefill attention FLOPs. One run per head config (`--n-heads/--n-kv-heads/--head-dim`); the export unions runs on the head config |
| `collective` | `collectives/{gpu}_tp{N}.csv` (`graph/`) | plain-NCCL collectives over decode-step payloads (torchrun); also prints a `tp_comm:` YAML block |
| `vllm_allreduce` | `collectives/{gpu}_tp{N}.csv` (all_reduce rows, `path=vllm`; `kernel_tables` merges them over the collective probe's) and `collectives/{gpu}_tp{N}_nccl_vs_vllm.csv` (`graph/`) | torchrun; times TP all-reduce through vLLM's own `GroupCoordinator` (custom allreduce on) next to plain NCCL. vLLM ≥0.27 fuses allreduce+rmsnorm under torch.compile (`fuse_allreduce_rms`), so this standalone grid over-prices graphed decode; see the hardware yaml's `tp_comm.source` in QuettaSim |
| `elementwise` | `elementwise/{gpu}.json` (`graph/` with `--graph`, else `eager/`) | affine `floor_us + bytes/eff_bw` per kernel. Prefer `--vllm --graph` (needs a vLLM env): it times the real fused kernels (`rms_norm`, `fused_add_rms_norm`, `silu_and_mul`, `rotary_embedding`, `reshape_and_cache_flash`) instead of multi-kernel torch-chain proxies, and adds the `fused_add_rmsnorm` + `kv_cache_write` entries the composition prefers when present (each fused entry replaces a two-kernel proxy pair). The torch-chain default overprices vLLM's fused ops by about 2-3 ms/step at 48 layers |
| `gdn` | decode → `gdn/{gpu}_{geom}_decode.csv` (`graph/` with `--ncu`, else `eager/`); prefill → `gdn/…_prefill.csv` (`eager/` always) | Gated-DeltaNet; prefill (seq), decode (batch) |
| `moe` | `moe/{gpu}.csv` + `moe/{gpu}_routing.json` (`graph/` with `--graph`, else `eager/`) | tokens × (n_experts, top_k, intermediate, hidden) |
| `moe --routing` (`just probe moe --routing --gpu-label <gpu> --model <model> --layer 1`) | `moe_routing/{model}_layer{L}.safetensors` | one MoE block's input, output, routing (topk_idx/topk_weight or router_logits) and stage tensors from one prefill, for an engine-side diff of routing, dispatch and combine; `--layers N` cuts the model like `engine.layers` (see README.md "Truncated-model verification") |
| `softmax` | `softmax/{gpu}_standalone.csv` (decode routing rows `graph/`, sampler and prefill rows `eager/`), `softmax/{gpu}_attention_split.csv` (decode `graph/`, prefill `eager/`), `softmax/{gpu}_attention_mix.csv` (`--ncu` only, `graph/`) | standalone: `torch.softmax(dtype=float32)` over sampler rows (batch × vocab 32000, 128256, 151936, 262144) and routing rows (tokens × 8, 64, 128, 256 experts), bf16 and fp32 in, plus vLLM's `topk_softmax` where vLLM imports (else a `skipped` row in the run's `rows.jsonl` says why, and export leaves it out of the table), with bytes and GB/s (a bf16 row's time and bytes include the cast torch runs to float32 first: 14 bytes an element, 8 for fp32); attention_split: flash_attn's decode and prefill axes, QK^T, softmax and PV timed as three ops beside the fused kernel on the same shape; attention_mix: the fused kernel's instruction shares per pipe, its occupancy and dram and shared throughput, read by ncu. See "Softmax" below |
| `reparallel` | `reparallel/{gpu}_reshard[_dp\|_ep].csv` (`eager/`) | torchrun; NVLink cost of switching parallelism in place (tp reshard, dp replica broadcast, ep expert restage; `--mode cross_node/plan` for cross-node, see the probe header) |
| `kv_transfer` (`quettabench/profiling/kv_transfer.py`, run under torchrun and recorded like a probe; the export unions its runs on its row key; the profiler source reads `rows.jsonl` only from a run whose status is `ok`) | `kv_transfer/{gpu}_nixl.csv` (`eager/`) | PD KV hand-off through NIXL/UCX, laid out as vLLM's NixlConnector issues it (descriptor list per (layer, block)) |
| `pd_proxy_overhead` (`quettabench/profiling/client_side.py` `pd_proxy_overhead_probe`, a profiler source; profile only, not exported) | the CSV at `--out` (e.g. `results/pd_proxy_overhead/{gpu}_pd_proxy_overhead.csv`), and profile.json `pd_proxy_overhead` | per-request host cost of a PD pair by prompt length (parse/template/tokenize/hash, paid on P and again on D) |

`flash_attn` decode rows exported before 30 Nov 2026 say `causal` False; the kernel ran with `causal=True`, as each decode row now says. With one query token the mask covers nothing, so the timings are the same.

The decode-step-vs-batch curve is a grid run: `qbench run configs/runs/decode_batch_llama.yaml` (grid `decode_batch`: ctx 20000, bs 1 2 4 8 11 16 24) writes the per-cell ms/step to `results/decode_batch_llama/`.

`quettabench/profiling/client_side.py` `frontend_probe` (a profiler source) is the live-server probe that fits the device-YAML `frontend:` + `serving:` blocks against a running `vllm serve` (`qbench profile --run results/<run> --source frontend --frontend-args "..."`, as in step 4 above), for GPUs with no GT yet. With GT, prefer the cheaper `just -f $QUETTASIM/justfile serving-fit`. It and `pd_proxy_overhead_probe` are consumer-coupled like the two emitters: they import the sim's `engine` package, so run them from a QuettaSim checkout (or with QuettaSim on `PYTHONPATH`), and both take the GPU's QuettaSim `device_spec/<gpu>.yaml` as the required `--device-yaml`.

### Why `moe` exists
Every other kernel family here has a measured table; the grouped MoE FFN has none. Without a table `sum_kernels._moe_ffn_us` prices it with an analytic roofline over touched bytes/FLOPs, scaled by `util_bw`/`util_flops`, scalars fitted on dense Llama GEMMs. A roofline has no launch cost and no tile quantization, so it is optimistic exactly where a grouped kernel is launch-bound (128 experts × ~1 token each). Measured against the lss-valid H100 numbers it is −51% at a 1-token decode step, −14.5% at 8, converging to −4% by 64. That batch-dependent deficit is what the flat `_decode_host_floor_us` constant patches today, which is why it cannot be right at more than one operating point. Measure the kernel and the constant can go.

Timing method: the launch-cost rationale above only holds for eager execution. vLLM CUDA-graphs MoE decode, so the decode-faithful grid is dispatch-free. Use `--graph` (CUDA-graph-replay timing -> `graph/moe/`, preferred by the loader); the eager default (`eager/moe/`) overpriced H200 graphed decode 2.3x (188us vs 80.8us/layer at 8 tokens). `--graph` works on hosts where NCU counters are locked (`RmProfilingAdminOnly: 1`); see `_timing.py`. Loading a measured MoE grid also retires the `_decode_host_floor_us` patch automatically.

`moe/{gpu}_routing.json` holds affine fits `floor_us + bytes / eff_bw_gb_s` over 128-expert, top-8 routing, each with its shape, dtype and vLLM version: `moe_topk` is `torch.topk` on float32 logits, not vLLM's routing kernel, kept under the name QuettaSim's `sum_kernels.py` reads; `torch_topk` is the same fit under its own name; `vllm_topk_softmax` is vLLM's `topk_softmax`, or the reason it was skipped. Tables exported before this fix stated `eff_bw_gb_s` 1e6 too high (bytes per us times 1e3), which priced routing at its floor alone.

MXFP4-expert models (gpt-oss) are swept for shape coverage but not priced off this bf16 grid: only the weight-read term scales with expert dtype, and a measured latency can't be decomposed after the fact. They keep the roofline until an MXFP4 grid exists.

### Softmax: what can be timed and what cannot
A softmax that runs as its own kernel has a kernel boundary, so nsys and CUDA events time it exactly: vLLM's MoE routing (`topk_softmax`, the `topkGating` kernel, or `moeSoftmax` then `moeTopK` for an expert count with no specialization) and torch's softmax kernels (`softmax_warp_forward`, `cunn_SoftMaxForward`) in the sampler or in unfused attention. `qbench profile --source kernels` puts them in the families `softmax (MoE routing)` and `softmax (standalone)`, each with calls, total ms, per-call mean, p50 and p99 (linear, as every qbench percentile but the two client loop-lag gates, serve's `loop_lag_ms` and `serving_decode_grid`'s `lag_p99_ms`) and its share of the summed kernel time. `topkGating` also runs `topk_sigmoid`; its short name does not say which.

Softmax inside fused attention (FlashAttention 2 and 3, FlashInfer, FlashMLA, TRT-LLM fmha) has no kernel boundary. No tool times it as a duration, and no table here gives it one. `attention_split` is the unfused stand-in: it shows what softmax costs when it is a separate pass over the score matrix (`softmax_share_pct` of the unfused QK^T + softmax + PV time), not what it costs inside the fused kernel. Both sides are non-causal and leave the 1/sqrt(d) scale out, so `fused_over_unfused` compares the same work. `attention_mix` reads the fused kernel's executed instructions per pipe from ncu: `xu_inst_share_pct` is the share of the XU pipe, which runs exp (MUFU.EX2) and also conversions and rsqrt, so it bounds the exp work from above. It is an instruction share, not a time. A kernel that computes part of its exp with FMA polynomials puts that part in `fma_inst_share_pct`. Each run keeps only the metrics its ncu lists (`ncu --query-metrics`) and names the rest in `metrics_missing`; the metric names the docs did not confirm offline are `UNVERIFIED_METRICS` in `probes/softmax.py`.

`--fa-version 0` picks the version as vLLM 0.31.0 does: FA3 on sm90, FA4 on sm100 when built, else FA2 (FA2 on an RTX PRO 6000). The export unions the softmax tables of every ok run, as it does flash_attn's: the attention tables keyed on the head config, phase, shape, `causal`, dtype and FA version, the standalone table on the op, impl, phase, shape, `top_k` and dtypes, a later run replacing an earlier one's row on its key, so each head config can be its own run.

## Measurement method: decode → NCU, prefill → cuda_event

Which timing method is *faithful* depends on how the kernel runs in serving, so `kernel_data` is split by timing (`graph/` vs `eager/`) and the loader reads each kernel from the right one:

- Decode is CUDA-graphed: the graph replays all decode kernels with no per-launch CPU dispatch, so NCU (pure kernel time) equals the achieved time. Decode grids + gemm + elementwise come from `graph/`. Add `--ncu` to the probe's flags (`just probe gemm --gpu-label X --ncu`, the same for `flash_attn` and `gdn`; it needs a real `ncu`: `NCU_BIN=/opt/nvidia/nsight-compute/2024.3.2/ncu`, not stock `/usr/bin/ncu`).
- Prefill is eager (dynamic shapes, not graphed): every kernel pays its dispatch cost, which cuda_event captures and NCU misses. Prefill grids come from `eager/`. The `flash`/`gdn` probes always emit prefill via cuda_event (even under `--ncu`, which only switches the *decode* grid).

The dispatch overhead is real and host-specific: GDN prefill's 8 tiny Triton sub-kernels floor at ~500µs on A100 (~62µs/launch) vs far less on H100, which is why NCU alone can't reconstruct prefill. Every table's method is recorded in QuettaSim's `data/kernel_data/PROVENANCE.md`; keep a GPU/kernel/phase on one method and re-collect rather than mix. `gemm` without `--ncu` times raw `torch.matmul` cuBLAS, not vLLM's GEMM; prefer `--ncu`.

## Notes / TODO
- `flash` and `gdn` grids are head-config specific: run them per model head config (and per tp shard), not once per GPU.
- `gdn` is first-cut: decode uses the generic recurrent op (the serving-faithful decode is `fused_sigmoid_gating_delta_rule_update`); the batch grid can OOM past B≈80 on the state path. 27B geometry is `--gdn-geometry 27b --value-heads 48`.
- Serving-dynamics blocks come from step 4: QuettaSim's `serving-fit` or `qbench profile --source frontend` (frontend: + serving:, GT-fit or live-server) and the collective probe (tp_comm:, all-reduce microbench, `quettabench/probes/collective.py`). `serving-fit` fits only the conc1 floor, which improves TTFT in isolation, but a large floor combined with another GPU's mult/lanes curves gives pathological high-concurrency arrival delays that worsen tp>1 TPOT; the floor and curves must be fit jointly against TTFT and TPOT. The collective probe measures the real all-reduce cost but over-corrects low-concurrency TPOT. Treat the output as a starting point.

## Live-server probes

`serving_decode_grid` and `serving_stage_split` drive a vLLM OpenAI server instead of a kernel; the exporters read their results.

`serving_stage_split` writes each (cached, new) cell's row as soon as it is measured. Every median in a row covers the same scored trials, and `frontend_residual_ms` is the median of each trial's TTFT less its own queue and prefill, not the difference of the three medians, which can come from different trials: a cell where one trial lacks a figure the others have (a reply with no output token, a `/metrics` scrape that failed) fails the run, and the rows before it stay in the CSV. A server metric missing from every trial leaves its column blank.

`qbench profile --source frontend` times TPOT as serve does, (e2el - ttft) / (output tokens - 1) with e2el ending at the last chunk with choices and the server's `completion_tokens`, never a chunk count. A reply under two reported tokens has no TPOT and stays out of the decode fit; a sweep where no reply has one fails.

## Install

The runner needs no GPU (`pip install -e .`). On a GPU host add the probe deps: `pip install -e ".[probe]"` (torch and vllm). Nsight Systems and the CUDA toolkit are system prerequisites. Pin torch and vllm to the versions your serving stack runs, or the kernel numbers will not match production.

## Data flow

Probe runs stay in `results/probes/`; `qbench export` turns results dirs into the tables QuettaSim reads. QuettaBench holds the tools, not the curated tables.

## Tests

`python3 -m pytest tests/contracts/test_probes.py tests/contracts/test_export.py` runs the probe contracts and export tests on fixtures, no GPU. One skips when its optional input is absent (the decode-grid `load_grid` check needs the consumer's `simulator` package), and `tests/contracts/test_probes_gpu.py` skips without CUDA.
