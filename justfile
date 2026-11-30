# Each recipe is one command line; the logic lives in quettabench/. qbench profile, compare and export need no
# recipe: run them as they are.

set dotenv-load := true
# "$@" passes recipe args on unsplit.
set positional-arguments

# cuda | rocm | tpu | neuron: picks the variable that names a probe's devices.
backend := env_var_or_default("QBENCH_BACKEND", "cuda")
visible_devices_env := if backend == "cuda" { "CUDA_VISIBLE_DEVICES" } else if backend == "rocm" { "HIP_VISIBLE_DEVICES" } else if backend == "tpu" { "TPU_VISIBLE_CHIPS" } else if backend == "neuron" { "NEURON_VISIBLE_DEVICES" } else { error("QBENCH_BACKEND must be cuda, rocm, tpu or neuron") }
gpu_id := env_var_or_default("GPU_ID", "0")
python_bin := env_var_or_default("PYTHON_BIN", "python3")
remote_host := env_var_or_default("REMOTE_HOST", "")
gpu_ids := env_var_or_default("GPU_IDS", "")
nproc := env_var_or_default("NPROC", "1")
ncu_bin := env_var_or_default("NCU_BIN", "")

default:
    @just --list

# Set up this box for the run yamls (--dry-run prints the plan; writes .env)
provision *args:
    {{python_bin}} -m quettabench.provision {{args}}

# One run yaml to results/<run>/; --dry-run prints each Config with its origins and its LaunchSpec, starting nothing
run cfg *args:
    {{python_bin}} -m quettabench.cli run {{cfg}} {{args}}

# One run yaml on several engines, then each engine against the first
xval *args:
    {{python_bin}} -m quettabench.cli xval {{args}}

# Before a run on a new box: the yaml, the trace, the client at --agents on a fake server, then --server PORT
confirm cfg *args:
    {{python_bin}} -m tools.confirm {{cfg}} {{args}}

# Named traces into the trace cache, each path printed: just fetch terminalbench89 [--root s3://<bucket>]
fetch *args:
    {{python_bin}} -m quettabench.cli fetch {{args}}

# Run dirs, or a trace (--trace FILE --name NAME), to the bucket; on the box with the bucket keys, never a GPU node
upload *args:
    {{python_bin}} -m quettabench.cli upload {{args}}

# Any probe by module name: just probe gemm "--gpu-label <gpu> --ncu"
probe name *args:
    {{visible_devices_env}}={{gpu_id}} {{python_bin}} -m quettabench.probes.{{name}} {{args}}

# Run a probe on REMOTE_HOST and pull the run back (NPROC>1: torchrun): just remote-probe gemm <gpu> --ncu
remote-probe name gpu="" *args:
    python3 -m quettabench.probes.base remote-probe --host "{{remote_host}}" --py "{{python_bin}}" --gpu-id "{{gpu_id}}" --gpu-ids "{{gpu_ids}}" --nproc "{{nproc}}" --ncu-bin "{{ncu_bin}}" -- "$@"

# qbench and vLLM in one image, qbench:<short sha>: just image [<vLLM image>] [build args]
image base="" *args:
    base="$1"; shift; docker build --network host ${base:+--build-arg "VLLM_IMAGE=$base"} ${HTTPS_PROXY:+--build-arg HTTPS_PROXY} ${HTTP_PROXY:+--build-arg HTTP_PROXY} ${NO_PROXY:+--build-arg NO_PROXY} --build-arg QBENCH_SHA=$(git rev-parse --short HEAD) "$@" -f docker/Dockerfile -t qbench:$(git rev-parse --short HEAD) .

test:
    python3 -m pytest tests -q

# CI hooks, mypy included, when pre-commit is installed, else ruff alone.
lint:
    if command -v pre-commit >/dev/null; then pre-commit run --all-files --hook-stage manual; else ruff check quettabench tests; fi
