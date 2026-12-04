# Config: matrix sweeps and overrides

How a run yaml's `matrix:` expands into runs, and how `--set` and the other layers override a value.

## Matrix

A `matrix:` makes one run per point of its axes' product, all from one `just run`.
An axis is a dotted path with a list of choices, as in `mode.concurrency: [8, 32]`.
Paths joined by `+` are one axis that moves together: each choice lists one value per path, as in `mode.concurrency+engine.max_running: [[8, 64], [32, 256]]`.
Each point gets its own `results/<run>/`, named by the run name and the point's values.
A point that fails is recorded in its `run.json`, a `FAILED <run> (<status>): <reason>` line is printed at once, and the next point runs; the run exits with the first failed point's code. A probe that exits on its own (bad `probe_args`, a device it refuses) fails its point. Ctrl-C, SIGTERM and SIGHUP stop every point.
Run again, a point whose `run.json` is ok is kept (`SKIP <run>`) only when it is shown to be this point's: its config (all but `mode.stall_abort_s` and `hardware.ready_timeout_s`, which only decide when a run gives up, `workload.trace_root`, which only says where a trace's bytes come from, and the `compare` section, which only says how compare reads a run; a setting an older `run.json` lacks reads as its default; a named trace's pin and sidecar are in it), `provenance.trace_sha256` (a named trace's pinned sha256, a file's own), and `runner.RERUN_IDENTITY`: the sha256 of the quettabench source (`bench_source_sha256`, which works on a modified or rsync'd tree), the engine build (the engine package's version in `hardware.provision.py`, or the image ID docker holds for `engine.image`), the GPU name, the weights revision, the variables the server takes from the shell (`server_shell_env`, without the GPU picks; `hardware.server_env: inherit` passes the whole shell, which no record can show unchanged, so such a point is never kept) and what it replays (`workload_profile`: a named trace's sidecar, or the `configs/workloads.yaml` profile, its caps, system prompt, turns and sample size).
A point that ended aborted or failed runs again. Every other leftover is refused, with its dir and each field that differs or cannot be checked (an engine found on `PATH`, an attached server, a probe, a `run.json` from before the field was recorded): an ok run that is not shown identical, a partial run, a dir without a readable `run.json`. All refusals come in one message, before any dir is emptied; remove a named dir to run that point again, or pass `--overwrite` to run every point again. An ok run is never replaced without one of the two.
Pinned GPUs (`hardware.visible_devices`) that another process holds are refused once, before the first point; a list shorter than the engine's GPU count is refused.
Before a server qbench launches loads its weights, `run.json` records `provenance.preflight`, which no rerun or comparison reads: `model_disk`, the free bytes on the filesystem of a native server's local `engine.model` directory (a warning at zero) or why they are unknown, a denied lookup apart from a missing path, and `matched_kv`, what `runner.refuse_unfit_pool` read and worked out from the config (`basis: configured`, `room_bound: zero-reserve upper bound`, `runtime: unverified` until the startup log's check): the GPU 0 memory it read, the pool's `need_gib` and `room_gib`, or its `reason`, why it stopped or the type of what it raised (`pending` until it runs).
Room counts only when admission resolved the pin, by index or unique UUID, to GPU 0 alone and the server runs natively; otherwise `room_reason` says why it is not attributable. A pool over the room is still refused before launch, and a run off CPU whose accelerator has no name warns.

## Overrides

Precedence, highest first: `--set` > a `matrix:` point > env > run yaml > model yaml > hardware yaml > schema defaults, so a point's name shows the values it runs with.
Env reaches the config only through `config/env_map.py`, the only reader of `os.environ`.
A `--set` naming a matrix axis replaces its choices, so `--set 'mode.concurrency+engine.max_running=[[32, 256]]'` runs that point alone; a `--set` of one path of a joined axis beats the point, whose name then shows that value, and a `--set` of a block holding an axis path is refused.
`engine.extra.<engine>.<flag>` sets one flag in that engine's extra block and keeps the rest.
A whole `engine.extra.<engine>` from a higher layer replaces the block.
`engine.extra.vllm` and `engine.extra.sglang` scalars become server flags (vLLM's `max_logprobs: 20` is `--max-logprobs 20`, `true` a bare switch; `false` renders vLLM's `--no-` form or omits an SGLang switch, and is refused for a dotted vLLM key); a key that reaches a flag the adapter's table sets is refused, whether it names the flag, a dotted field inside it (`compilation_config.cudagraph_mode`) or a prefix the engine's argument parser expands to it (`enforce` for `--enforce-eager`).
Unknown keys are refused.
`qbench xval` takes the same `--set`, given to every engine; an `<engine>:` prefix (`--set sglang:engine.image=...`) sets a path for that engine only, and only a path the engine owns: `engine.image`, `engine.env`, `engine.port`, `engine.extra`, `hardware.provision`.
`just run <yaml> --dry-run` prints every value with its origin.
