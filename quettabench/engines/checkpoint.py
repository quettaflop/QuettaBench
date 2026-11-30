"""Resolve the local files used to identify model weights."""

from pathlib import Path

WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}


def hub_cache_dir(hf_home):
    """Hub client cache_dir for hardware.hf_home. An unset HF_HOME uses the client's default."""
    return str(Path(hf_home) / "hub") if hf_home else None
