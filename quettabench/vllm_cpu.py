"""Run the native vLLM CLI after its own interpreter resolves a CPU platform."""

import sys
from importlib.metadata import version
from pathlib import Path


def main():
    # The engine container can mount qbench by path without installing it.
    package = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == package:
        sys.path.pop(0)
    sys.path.insert(0, str(package.parent))
    try:
        from quettabench.config import env_map
    finally:
        sys.path.pop(0)
    env_map.apply_cpu_server_env()
    release = version("vllm")
    fix = "Use a CPU build or a vLLM release that honors VLLM_TARGET_DEVICE=cpu."
    try:
        from vllm.platforms import current_platform

        device = current_platform.device_type
        native_cpu = current_platform.is_cpu()
        platform = current_platform.device_name
    except Exception as exc:
        raise SystemExit(f"vLLM {release} could not resolve its native device: {exc}. {fix}") from exc
    if not native_cpu or device != "cpu":
        raise SystemExit(
            f"vLLM {release} selected platform {platform!r} with tensor device {device!r} for a CPU server. {fix}"
        )

    from vllm.entrypoints.cli.main import main as vllm_main

    return vllm_main()


if __name__ == "__main__":
    raise SystemExit(main())
