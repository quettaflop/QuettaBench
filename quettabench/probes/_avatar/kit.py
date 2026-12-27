"""Run a pinned evaluator on the CPU. Never install packages or fetch weights during measurement."""

import hashlib
import io
import os
import signal
import subprocess
import tarfile
from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path

FFMPEG_SHA = "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"


def checked(path: Path, expected: str) -> Path:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name}: sha256 mismatch")
    return path


@dataclass
class Kit:
    root: Path
    work: Path

    def prepare(self, name: str, revision: str) -> str:
        # git archive reads the pinned commit, never the contents of the checkout.
        archive = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(self.root / "src"), "archive", "--format=tar", revision]
        )
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(self.work / "src", filter="data")

        packages = self.root / "env/lib/python3.10/site-packages"
        lock = Path(__file__).with_name(name + ".txt")
        versions = {d.name.lower().replace("_", "-"): d.version for d in distributions(path=[str(packages)])}
        for pin in lock.read_text().splitlines():
            package, version = pin.split("==")
            if versions.get(package) != version:
                raise ValueError(f"{name} requires {pin}, rebuild its isolated environment")

        binary = packages / "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
        (self.work / "ffmpeg").symlink_to(checked(binary, FFMPEG_SHA))
        if self.run(self.work, "-V").strip() != "Python 3.10.20":
            raise ValueError("the scorer requires CPython 3.10.20")
        return hashlib.sha256(lock.read_bytes()).hexdigest()

    def run(self, cwd: Path, *args: str | Path) -> str:
        # Give each child a private cache and no inherited credentials or GPU visibility.
        env = {
            "PATH": f"{self.work}:/usr/bin:/bin",
            "HOME": str(self.work),
            "TMPDIR": str(cwd),
            "IMAGEIO_FFMPEG_EXE": str(self.work / "ffmpeg"),
            "CUDA_VISIBLE_DEVICES": "",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "3",
            "MKL_NUM_THREADS": "3",
            "NUMBA_NUM_THREADS": "1",
        }
        command = [self.root / "env/bin/python", "-sB", *args]
        with subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as child:
            try:
                output, _ = child.communicate(timeout=1800)
            except BaseException:
                # The upstream programs spawn ffmpeg. Do not leave it running on interruption.
                os.killpg(child.pid, signal.SIGKILL)
                raise
            if child.returncode:
                raise RuntimeError(f"{Path(args[0]).name} exited with {child.returncode}")
        return output.decode(errors="replace")
