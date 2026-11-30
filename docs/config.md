# Config: matrix sweeps and overrides

How a run yaml's `matrix:` expands into runs, and how `--set` and the other layers override a value.

## Matrix

A `matrix:` makes one run per point of its axes' product, all from one `just run`.
An axis is a dotted path with a list of choices, as in `mode.concurrency: [8, 32]`.
Paths joined by `+` are one axis that moves together: each choice lists one value per path, as in `mode.concurrency+engine.max_running: [[8, 64], [32, 256]]`.
Each point gets its own `results/<run>/`, named by the run name and the point's values.
A point that fails is recorded in its `run.json`, a `FAILED <run> (<status>): <reason>` line is printed at once, and the next point runs; the run exits with the first failed point's code. A probe that exits on its own (bad `probe_args`, a device it refuses) fails its point. Ctrl-C, SIGTERM and SIGHUP stop every point.
Pinned GPUs (`hardware.visible_devices`) that another process holds are refused once, before the first point; a list shorter than the engine's GPU count is refused.

## Overrides

Precedence, highest first: `--set` > env > run yaml > model yaml > hardware yaml > schema defaults.
Env reaches the config only through `config/env_map.py`, the only reader of `os.environ`.
A `--set` naming a matrix axis replaces its choices, so `--set 'mode.concurrency+engine.max_running=[[32, 256]]'` runs that point alone.
`engine.extra.<engine>.<flag>` sets one flag in that engine's extra block and keeps the rest.
A whole `engine.extra.<engine>` from a higher layer replaces the block.
`engine.extra.vllm` and `engine.extra.sglang` scalars become server flags (`chunked_prefill_size: 4096` is `--chunked-prefill-size 4096`, `true` a bare switch, `false` nothing); a key that reaches a flag the adapter's table sets is refused, whether it names the flag, a dotted field inside it (`compilation_config.cudagraph_mode`) or a prefix the engine's argument parser expands to it (`enforce` for `--enforce-eager`).
Unknown keys are refused.
`qbench xval` takes the same `--set`, given to every engine; an `<engine>:` prefix (`--set sglang:engine.image=...`) sets a path for that engine only, and only a path the engine owns: `engine.image`, `engine.env`, `engine.port`, `engine.extra`, `hardware.provision`.
`just run <yaml> --dry-run` prints every value with its origin.
