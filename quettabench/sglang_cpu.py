"""Keep SGLang 0.5.23 general hooks and exclude platform plugins before native startup."""

import runpy
import sys
from importlib.metadata import entry_points
from pathlib import Path


def main():
    # Stock engine containers mount this file by path and need not have qbench installed.
    package = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == package:
        sys.path.pop(0)
    sys.path.insert(0, str(package.parent))
    try:
        from quettabench.config import env_map
    finally:
        sys.path.pop(0)

    env_map.apply_cpu_server_env()
    settings = env_map.server_env()
    if settings.get("SGLANG_USE_MLX", "").lower() in {"true", "1", "yes", "y"}:
        raise SystemExit("SGLANG_USE_MLX selects the Metal GPU worker. Disable it for a managed CPU server.")

    # SGLang uses one name whitelist for both entry-point groups, including in spawned workers.
    general_hooks = entry_points(group="sglang.srt.plugins")
    general = {ep.name for ep in general_hooks}
    platforms = {ep.name for ep in entry_points(group="sglang.srt.platforms")}
    configured = settings.get("SGLANG_PLUGINS")
    selected = {name.strip() for name in configured.split(",") if name.strip()} if configured else general
    unsupported = (selected - general) | (selected & platforms)
    if unsupported:
        raise SystemExit(
            f"SGLANG_PLUGINS: {', '.join(sorted(unsupported))} cannot be selected for a managed CPU server. "
            "Choose installed general plugins whose names do not also select a platform, "
            "or use SGLANG_PLUGINS=, to disable plugins."
        )
    env_map.export({"SGLANG_PLUGINS": ",".join(sorted(selected)) or ","})
    if configured:
        # SGLang logs and skips an unimportable hook. An explicitly requested hook must reach native registration.
        for ep in general_hooks:
            if ep.name in selected:
                try:
                    ep.load()
                except Exception as exc:
                    raise SystemExit(f"SGLANG_PLUGINS: cannot import requested hook {ep.name!r}: {exc}") from exc
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
