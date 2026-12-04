"""Start an engine server from a LaunchSpec, locally or in docker; stop it with its children."""

import contextlib
import glob
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from quettabench.config import env_map
from quettabench.config.schema import ConfigError
from quettabench.metrics.results import redact, secret

REPO = Path(__file__).resolve().parents[2]
SERVED_NAME_FLAG = "--served-model-name"
FOREIGN_GRACE_S = 10
# nsys hands a capture to an importer that writes the report after the server's process group is gone; a capture of a
# long serve run takes minutes.
NSYS_REPORT_WAIT_S = 1800
# memory.used under which a GPU counts as free.
IDLE_MIB = 1000
# A killed server's GPU memory comes back within seconds; one still held after this belongs to a server that lives on.
GPU_RELEASE_WAIT_S = 60
# Chosen, not measured: nvidia-smi answers within a second on a working host, and a hung driver must not hang a run.
NVIDIA_SMI_TIMEOUT_S = 60
DOCKER_TIMEOUT_S = 60
# A SIGKILLed process exits within seconds, device teardown included; one still there is stuck in the kernel.
KILL_WAIT_S = 60
LEFT_HELD: set[str] = set()
# What a request to a server that is down, still starting or not speaking HTTP raises ...
NO_ANSWER = (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException)
# ... and reading a discovery answer of another shape ({"data": null}).
ODD_ANSWER = (ValueError, AttributeError, TypeError)

# http_proxy would route local or cluster-private endpoints through a proxy that answers 403.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def urlopen(url, **kwargs):
    return _DIRECT.open(url, **kwargs)


@dataclass
class Handle:
    adapter: str
    endpoint: str
    pid: int
    results_dir: Path
    proc: subprocess.Popen
    gpu: str = ""
    container: str = ""
    container_id: str = ""
    backend: str = "cuda"
    nsys_report: str = ""  # the -o path of an nsys capture armed at launch
    devices: str = ""  # the GPUs it was started on, as CUDA_VISIBLE_DEVICES names them
    log_read: int = 0  # bytes of server.log already read for failure lines (observe.log_failures)
    held_gpus: list = field(default_factory=list)  # GPUs an nsys server still held after stop()
    left_running: list = field(default_factory=list)  # what stop() could not show gone, as docker or the kernel said

    def stop(self, grace_s=30):
        """SIGKILL what is left after grace_s; a container gets `docker stop` and removal. An nsys capture is waited
        for until its report is written, so the profiler never reads half of one, and its GPUs until they come free
        (unreleased_gpus): one still held is printed and kept in held_gpus, on every path that stops the server, and
        a container docker did not remove or a leader SIGKILL did not end in left_running. Either way its CUDA devices
        go in LEFT_HELD. It raises nothing, so a run's own failure stays the one reported."""
        if self.container:
            wait = max(grace_s, NSYS_REPORT_WAIT_S) if self.nsys_report else grace_s
            waited = False
            try:
                try:
                    subprocess.run(
                        ["docker", "stop", "-t", str(wait), self.container],
                        capture_output=True,
                        check=False,
                        timeout=wait + 10,
                    )
                except subprocess.TimeoutExpired:
                    print(
                        f"WARNING: docker stop {self.container} did not return in {wait + 10} s; removing it",
                        flush=True,
                    )
                else:
                    try:
                        self.proc.wait(timeout=grace_s + 10)
                        waited = True
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                try:
                    if not waited and self.proc.poll() is None:
                        self.proc.kill()
                        if stuck := self._outlives_kill():
                            print(f"WARNING: docker logs client {stuck}", flush=True)
                finally:
                    if left := remove(self.container):
                        self.left_running.append(left)
                        print(f"WARNING: {left}", flush=True)
                        self._mark_devices_held()
            return
        deadline = time.monotonic() + grace_s
        if self._signal_group(signal.SIGTERM):
            try:
                while time.monotonic() < deadline and self._signal_group(0):
                    self.proc.poll()  # A zombie leader would still count.
                    time.sleep(0.1)
            finally:
                # Also on a second Ctrl-C during the grace, so no server outlives qbench.
                self._signal_group(signal.SIGKILL)
        if stuck := self._outlives_kill():
            self.left_running.append(f"server {stuck}")
            print(f"WARNING: server {stuck}", flush=True)
            self._mark_devices_held()
        if self.nsys_report:
            wait_for_report(self.nsys_report, self.results_dir / "server.log")
            self.held_gpus = unreleased_gpus(self)
            if self.held_gpus:
                self._mark_devices_held()
                print(f"WARNING: GPU {', '.join(self.held_gpus)} not free after its nsys server stopped", flush=True)

    def _mark_devices_held(self):
        """A later pinned CUDA point checks these GPUs are free before it uses them (idle_gpus)."""
        if self.backend == "cuda" and self.devices:
            LEFT_HELD.update(d.strip() for d in self.devices.split(","))

    def _outlives_kill(self) -> str:
        """Waits KILL_WAIT_S for the SIGKILLed process; "" once it has exited, else what is left."""
        try:
            self.proc.wait(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            return f"pid {self.proc.pid} still running {KILL_WAIT_S} s after SIGKILL"
        return ""

    def _signal_group(self, sig):
        try:
            os.killpg(self.pid, sig)
        except ProcessLookupError:
            return False
        return True


def report_writers(report) -> list[int]:
    """Processes other than this one whose argv names the report: nsys and its importer."""
    pids = []
    for path in glob.glob("/proc/[0-9]*/cmdline"):
        pid = int(path.split("/")[2])
        try:
            if pid != os.getpid() and report.encode() in Path(path).read_bytes():
                pids.append(pid)
        except OSError:
            continue
    return pids


def wait_for_report(report, log, timeout_s=NSYS_REPORT_WAIT_S, poll_s=1.0, writers=report_writers):
    deadline = time.monotonic() + timeout_s
    while writers(report):
        if time.monotonic() > deadline:
            with Path(log).open("a") as f:
                f.write(f"qbench: nsys still writing {report} after {timeout_s} s; the report may be partial\n")
            return
        time.sleep(poll_s)


class NsysWindow:
    """Records an nsys-launched server's kernels for length_s seconds, start_s seconds after begin().

    `nsys start` and `nsys stop` go to the server's session; nsys writes the report during `nsys stop`. `nsys start`
    took 4 s to return on the H200, so the length counts from its return. end() stops a capture the run outlived, and
    returns what happened for run.json: a run shorter than start_s has no capture.
    """

    def __init__(self, session, report, start_s, length_s, log, path=None, run=subprocess.run, timer=threading.Timer):
        self.session, self.report, self.log = session, str(report), Path(log)
        self.start_s, self.length_s = start_s, length_s
        self.nsys = shutil.which("nsys", path=path) or "nsys"
        self._run, self._timer = run, timer
        self._lock = threading.Lock()
        self._timers = []
        self._t0 = time.monotonic()
        self._ended = False
        self.record = {"session": session, "start_s": start_s, "length_s": length_s, "captured": False}

    def begin(self):
        with self._lock:
            self._t0 = time.monotonic()
            self.record["began_at"] = datetime.now(timezone.utc).isoformat()
            self._after(self.start_s, self._start)
            return self.record.copy()

    def _after(self, delay, step):
        t = self._timer(delay, step)
        t.daemon = True
        t.start()
        self._timers.append(t)

    def end(self):
        with self._lock:
            self._ended = True
            for t in self._timers:
                t.cancel()
            self._stop_locked()
        return self.record.copy()

    def _start(self):
        with self._lock:
            if self._ended or "started_s" in self.record:
                return
            ok = self._nsys("start", f"--session={self.session}", "-o", self.report, "--force-overwrite=true")
            self.record["started_s"] = self._elapsed()
            if not ok:
                self.record["error"] = "nsys start failed; see nsys-window.log"
                return
            self._after(self.length_s, self._stop)

    def _stop(self):
        with self._lock:
            self._stop_locked()

    def _stop_locked(self):
        if "started_s" not in self.record or "stopped_s" in self.record or "error" in self.record:
            return
        ok = self._nsys("stop", f"--session={self.session}")
        self.record["stopped_s"] = self._elapsed()
        self.record["captured"] = ok and Path(self.report + ".nsys-rep").exists()
        if not self.record["captured"]:
            self.record["error"] = "nsys stop wrote no report; see nsys-window.log"

    def _nsys(self, *args):
        with self.log.open("a") as f:
            f.write(f"qbench: {self.nsys} {' '.join(args)}\n")
            f.flush()
            try:
                done = self._run(
                    [self.nsys, *args], stdout=f, stderr=subprocess.STDOUT, check=False, timeout=NSYS_REPORT_WAIT_S
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                f.write(f"qbench: {exc}\n")
                return False
        return done.returncode == 0

    def _elapsed(self):
        return round(time.monotonic() - self._t0, 3)


@dataclass
class NoServer:
    """Handle for a driver that starts the engine itself: nothing to stop."""

    results_dir: Path
    endpoint: str | None = None
    backend: str = "cuda"
    gpu: str = ""

    def stop(self):
        pass


@dataclass
class Attached:
    """Handle for a server qbench did not start: hardware.launcher=attach. stop() leaves it running."""

    results_dir: Path
    endpoint: str
    gpu: str = ""
    backend: str = "cuda"
    # What the server answered on /v1/models and its version endpoint (version_url) when qbench attached.
    served_models: list = field(default_factory=list)
    server_version: str | None = None

    def stop(self, grace_s=30):
        pass


def attach(spec, results_dir, timeout_s=60, poll_s=1.0):
    """Measure the server already answering on spec.port: it must be healthy and serve spec.served_name. engine.json
    records what it serves and the version it reports, with the launch spec qbench would have used, since its real
    argv and environment are not qbench's to know."""
    endpoint = f"http://127.0.0.1:{spec.port}"
    # The server's own key, where the yaml set one, so a server that guards /v1/models still answers discovery.
    headers = discovery_headers(spec)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urlopen(urllib.request.Request(endpoint + spec.health_path, headers=headers), timeout=poll_s) as resp:
                if resp.status == 200:
                    break
        except NO_ANSWER:
            pass
        if time.monotonic() > deadline:
            raise RuntimeError(f"hardware.launcher=attach: nothing healthy on {endpoint} after {timeout_s}s")
        time.sleep(poll_s)
    served = served_models(endpoint + "/v1/models", poll_s, headers)
    version = server_version(version_url(endpoint, spec.adapter), poll_s, headers)
    if spec.served_name and spec.served_name not in served:
        raise RuntimeError(f"hardware.launcher=attach: {endpoint} serves {served}, not {spec.served_name}")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "adapter": spec.adapter,
        "endpoint": endpoint,
        "attached": True,
        "served_models": served,
        "server_version": version,
        "expected_launch_spec": redact(asdict(spec)),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (results_dir / "engine.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return Attached(results_dir, endpoint, served_models=served, server_version=version)


def bearer_headers(api_key) -> dict:
    """The Authorization header a keyed server wants on every request, discovery included; empty without a key."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def discovery_headers(spec) -> dict:
    """The headers attach and any preflight send to a server, so a keyed server answers them as it answers runs."""
    return bearer_headers(spec.env.get(spec.api_key_env) if spec.api_key_env else None)


def served_models(models_url, timeout, headers=None):
    try:
        with urlopen(urllib.request.Request(models_url, headers=headers or {}), timeout=timeout) as resp:
            return [m.get("id") for m in json.load(resp).get("data", [])]
    except (*NO_ANSWER, *ODD_ANSWER):
        return []


# SGLang's version is read from /server_info, which carries the same "version" key.
VERSION_PATHS = {"sglang": "/server_info"}


def version_url(endpoint, adapter):
    return endpoint + VERSION_PATHS.get(adapter, "/version")


def server_version(url, timeout, headers=None):
    try:
        with urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as resp:
            return json.load(resp).get("version")
    except (*NO_ANSWER, *ODD_ANSWER):
        return None


def visible_env(backend, devices):
    """The env that limits a server to devices, and the inherited names to unset."""
    if backend == "rocm":
        # vLLM reads CUDA_VISIBLE_DEVICES on ROCm and refuses a differing HIP value.
        return {"HIP_VISIBLE_DEVICES": devices, "CUDA_VISIBLE_DEVICES": devices}, ()
    if backend == "tpu":
        # One process per chip group, like tpu-inference's external-LB example.
        chips = len(devices.split(","))
        return {
            "TPU_VISIBLE_CHIPS": devices,
            "TPU_CHIPS_PER_PROCESS_BOUNDS": f"1,{chips},1",
            "TPU_PROCESS_BOUNDS": "1,1,1",
        }, ()
    if backend == "neuron":
        # vllm-neuron picks cores from NEURON_VISIBLE_DEVICES and refuses NEURON_RT_VISIBLE_CORES.
        return {"NEURON_VISIBLE_DEVICES": devices}, ("NEURON_RT_VISIBLE_CORES",)
    return {"CUDA_VISIBLE_DEVICES": devices}, ()


def own_network(cfg) -> bool:
    """A docker launch whose container has a network of its own, reached through the port docker publishes on
    loopback; a tpu container shares the host's (device_flags)."""
    return cfg.hardware.launcher == "docker" and cfg.hardware.backend != "tpu"


def device_flags(backend, gpus):
    """From each vendor's vLLM container docs."""
    if backend == "cpu":
        return ["--runtime=runc"]
    if backend == "rocm":
        # vLLM's ROCm install guide (v0.30.0)
        return [
            "--group-add=video",
            "--cap-add=SYS_PTRACE",
            "--security-opt",
            "seccomp=unconfined",
            "--device",
            "/dev/kfd",
            "--device",
            "/dev/dri",
        ]
    if backend == "tpu":
        # tpu-inference's container quickstart (v0.30.0)
        return ["--privileged", "--net=host"]
    if backend == "neuron":
        # the Neuron DLC quickstart (SDK 2.32)
        devices = sorted(glob.glob("/dev/neuron[0-9]*"), key=lambda d: int(d[len("/dev/neuron") :]))
        if not devices:
            raise ConfigError("hardware.backend=neuron: no /dev/neuron* device on this host")
        return [*(f"--device={d}" for d in devices), "--cap-add", "SYS_ADMIN", "--cap-add", "IPC_LOCK"]
    return ["--gpus", f'"device={gpus}"']


def gpu_memory():
    """(index, uuid, MiB used) per cuda GPU, from nvidia-smi."""
    rows = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=NVIDIA_SMI_TIMEOUT_S,
    ).stdout.splitlines()
    return [
        (index, uuid, float(mib) if mib.replace(".", "", 1).isdigit() else None)
        for index, uuid, mib in (map(str.strip, row.split(",")) for row in rows if row)
    ]


def gpu_alias(device, memory):
    """CUDA accepts a unique UUID prefix as well as a numeric index or complete UUID."""
    matches = [
        index for index, uuid, _ in memory if device == index or (device.startswith("GPU-") and uuid.startswith(device))
    ]
    return matches[0] if len(matches) == 1 else None


def busy_gpus(devices, memory=None) -> list[str]:
    """Refuse an unknown device, unreadable memory counter or occupied GPU."""
    if memory is None:
        memory = gpu_memory()
    used = {index: mib for index, _, mib in memory}
    busy = []
    for device in (d.strip() for d in devices.split(",")):
        index = gpu_alias(device, memory)
        if index is None:
            busy.append(f"{device} (nvidia-smi lists no such GPU)")
        elif used[index] is None:
            busy.append(f"{device} (nvidia-smi reports no memory use)")
        elif used[index] >= IDLE_MIB:
            busy.append(f"{device} ({used[index]:.0f} MiB used)")
    return busy


def idle_gpus(n, backend, pinned=None):
    """Return the pins, or the first n idle CUDA devices (0..n-1 on other backends). CUDA pins are checked at
    matrix admission; recheck a GPU an earlier stop left held (LEFT_HELD) before another CUDA point uses it."""
    if backend != "cuda":
        return pinned or ",".join(str(i) for i in range(n))
    if pinned:
        pins = [d.strip() for d in pinned.split(",")]
        # Different identifiers of the same kind cannot name the same GPU.
        possible = [
            (pin, h)
            for pin in pins
            for h in LEFT_HELD
            if pin == h or pin.isdecimal() != h.isdecimal() or pin.startswith(h) or h.startswith(pin)
        ]
        if not possible:
            return pinned
        try:
            memory = gpu_memory()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            for pin, held in possible:
                if pin != held:
                    raise ConfigError(
                        f"hardware.visible_devices={pinned}: cannot tell whether {pin} names the retained GPU {held}; "
                        f"nvidia-smi failed: {exc}"
                    ) from exc
            raise ConfigError(
                f"hardware.visible_devices={pinned}: cannot check whether retained GPU {possible[0][1]} is free; "
                f"nvidia-smi failed: {exc}"
            ) from exc
        left = []
        for pin, held in possible:
            mine, theirs = gpu_alias(pin, memory), gpu_alias(held, memory)
            if pin == held or (mine is not None and mine == theirs):
                left.append(held)
            elif mine is None or theirs is None:
                raise ConfigError(
                    f"hardware.visible_devices={pinned}: cannot tell whether {pin} names the retained GPU {held}; "
                    "nvidia-smi lists no complete index/UUID pair for either identifier"
                )
        if left and (busy := busy_gpus(",".join(dict.fromkeys(left)), memory)):
            raise ConfigError(
                f"hardware.visible_devices={pinned}: GPU {', '.join(busy)} still held after an earlier point's server "
                "stopped; stop what holds it"
            )
        LEFT_HELD.difference_update(left)
        return pinned
    ids = [index for index, _, mib in gpu_memory() if mib is not None and mib < IDLE_MIB]
    if len(ids) < n:
        raise RuntimeError(f"NEED {n} FREE GPUS, have: {' '.join(ids) or 'none'}")
    return ",".join(ids[:n])


def unreleased_gpus(handle, wait_s=GPU_RELEASE_WAIT_S, poll_s=1.0) -> list[str]:
    """The GPUs a stopped nsys server ran on that are still in use after wait_s: under nsys the server can sit outside
    the process group stop() kills, and keep its GPUs. GPUs nvidia-smi cannot report on count as held, and its error
    is not raised, so stop() on a failing run leaves that run's own error the one reported."""
    if not isinstance(handle, Handle) or not handle.nsys_report or handle.backend != "cuda" or not handle.devices:
        return []
    deadline = time.monotonic() + wait_s
    try:
        while (held := busy_gpus(handle.devices)) and time.monotonic() < deadline:
            time.sleep(poll_s)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return [f"{handle.devices} (nvidia-smi failed: {e})"]
    return held


NVIDIA_SMI = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
# Backends whose accelerator has no name to read.
UNNAMED_BACKENDS = ("tpu", "cpu")
# backend -> (tool argv, the line prefix that carries the name)
IDENTITY = {
    "rocm": (
        ["amd-smi", "static", "-g", "0", "-a"],
        "MARKET_NAME:",
    ),  # how vLLM's own benchmark scripts read the card name
    "neuron": (["neuron-ls"], "instance-type:"),
}


def tool_lines(argv):
    """The non-empty stdout lines of a tool; none when it is missing or fails."""
    try:
        out = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=NVIDIA_SMI_TIMEOUT_S).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def accelerator(backend="cuda"):
    """("", None) when unavailable; never raises."""
    if backend in IDENTITY:
        argv, prefix = IDENTITY[backend]
        names = [line[len(prefix) :].strip() for line in tool_lines(argv) if line.startswith(prefix)]
        return (names[0] if names else ""), None
    if backend in UNNAMED_BACKENDS:
        return "", None
    lines = tool_lines(NVIDIA_SMI)
    if not lines or ", " not in lines[0]:
        return "", None
    name, mib = lines[0].rsplit(", ", 1)
    return name, int(float(mib)) * 2**20 if mib.replace(".", "", 1).isdigit() else None


def port_taken(port):
    """True when something already accepts TCP connections where qbench will connect."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except OSError:
        return False
    return True


def tagged(spec, token):
    """The spec whose server also answers to token as a model name; vLLM keeps the first name for requests. A server
    with one served name answers to the token alone, and requests still send spec.served_name."""
    argv = list(spec.server_argv)
    if SERVED_NAME_FLAG in argv and spec.single_served_name:
        argv[argv.index(SERVED_NAME_FLAG) + 1] = token
    elif SERVED_NAME_FLAG in argv:
        argv.insert(argv.index(SERVED_NAME_FLAG) + 2, token)
    else:
        argv += [SERVED_NAME_FLAG, *([] if spec.single_served_name else [spec.served_name]), token]
    return replace(spec, server_argv=tuple(argv))


def lists_token(models_url, token, headers, timeout):
    """True when /v1/models names token: only the server this launch started does."""
    try:
        with urlopen(urllib.request.Request(models_url, headers=headers), timeout=timeout) as resp:
            return token in [m.get("id") for m in json.load(resp).get("data", [])]
    except (*NO_ANSWER, *ODD_ANSWER):
        return False


def wait_healthy(proc, url, timeout_s, poll_s, owns=None):
    """With owns, a 200 only counts once owns() is true. A server that answers but is not ours is waited on
    for FOREIGN_GRACE_S (our own port bind may just be late), then refused instead of waiting out timeout_s."""
    deadline = time.monotonic() + timeout_s
    foreign_since = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode} before {url} answered")
        try:
            with urlopen(url, timeout=poll_s) as resp:
                if resp.status == 200:
                    if owns is None or owns():
                        return
                    foreign_since = foreign_since or time.monotonic()
                    if time.monotonic() - foreign_since > FOREIGN_GRACE_S:
                        raise RuntimeError(f"another server answers on {url}; ours is still starting")
        except NO_ANSWER:
            pass
        time.sleep(poll_s)
    raise TimeoutError(f"{url} not healthy after {timeout_s}s")


def remove(container) -> str:
    """docker rm -f; "" once the container is gone, else why it may not be."""
    try:
        done = subprocess.run(
            ["docker", "rm", "-f", container], capture_output=True, text=True, check=False, timeout=DOCKER_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return f"docker rm -f {container} did not return in {DOCKER_TIMEOUT_S} s"
    except OSError as e:
        return f"docker rm -f {container}: {e}"
    return f"docker rm -f {container} exited {done.returncode}: {done.stderr.strip()}" if done.returncode else ""


def stop_failure(handle) -> str | None:
    """Why a server's stop fails a point that had otherwise finished: GPUs it still holds, or what may still run."""
    if not isinstance(handle, Handle):
        return None
    if handle.held_gpus:
        return f"GPU {', '.join(handle.held_gpus)} not free after its nsys server stopped; stop what holds it"
    if handle.left_running:
        return f"{'; '.join(handle.left_running)}; the server may still hold its GPUs and port"
    return None


def container_name(run_name):
    """Random suffix so two runs of one yaml never collide."""
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "-", run_name)
    return f"qbench-{safe}-{os.getpid()}-{os.urandom(3).hex()}"


def docker_env(spec, cfg):
    """Env vars passed to the container with -e; engine.env beats a hardware.collective pin, as on a local launch."""
    hw = cfg.hardware
    return {
        **spec.env,
        **{k: v for k, v in hw.collective.items() if v and k not in spec.env},
        **({"HF_HOME": hw.hf_home} if hw.hf_home else {}),
        **(env_map.cpu_server_env(spec.env) if hw.backend == "cpu" else {}),
    }


def docker_argv(spec, cfg, gpus, results_dir):
    hw, run_dir = cfg.hardware, Path(results_dir).resolve()
    if not spec.image:
        raise ConfigError(f"{cfg.run_name}: hardware.launcher=docker needs engine.image")
    mounts = [hw.hf_home] if hw.hf_home else []
    model = spec.engine_kwargs.get("model") or cfg.engine.model
    if model and Path(model).is_absolute() and not any(Path(model).is_relative_to(m) for m in [*mounts, REPO]):
        mounts.append(model)
    if hw.backend == "cpu":
        for mount in [*mounts, REPO, run_dir]:
            path = Path(mount).resolve()
            if path == Path("/") or (path.is_relative_to("/dev") and not path.is_relative_to("/dev/shm")):
                raise ConfigError(f"CPU server cannot mount {mount}: the mount exposes host devices")
    env = docker_env(spec, cfg)
    hidden = docker_secrets(spec)
    devices = device_flags(hw.backend, gpus)
    ports = [] if "--net=host" in devices else ["-p", f"127.0.0.1:{spec.port}:{spec.port}"]
    return [
        "docker",
        "run",
        "-d",
        "--pull=never",  # A missing image fails here instead of downloading.
        "--init",
        "--name",
        container_name(cfg.run_name),
        *devices,
        "--ipc=host",
        f"--shm-size={hw.shm_size}",
        *ports,
        *(a for path in [*mounts, REPO] for a in ("-v", f"{path}:{path}:ro")),
        "-v",
        f"{run_dir}:{run_dir}",  # Read-write so nsys output outlives the container.
        *(a for k, v in env.items() for a in ("-e", k if k in hidden and (v or hw.backend != "cpu") else f"{k}={v}")),
        "--entrypoint",  # The argv's first word, so the image ENTRYPOINT does not prefix it.
        spec.server_argv[0],
        spec.image,
        *spec.server_argv[1:],
    ]


def docker_secrets(spec):
    return {k: v for k, v in spec.env.items() if secret(k)}


# The name start() adds to a server's served models, to tell a foreign server on the port apart; compare masks it.
LAUNCH_TOKEN = re.compile(r"qbench-[0-9a-f]{16}")


def start(spec, results_dir, *, backend="local", cfg=None, gpus="", timeout_s=1800, poll_s=1.0):
    if not spec.server_argv:
        raise ValueError(f"{spec.adapter}: the spec has no server to launch")
    if cfg and cfg.hardware.backend == "cpu":
        spec = replace(spec, env={**spec.env, **env_map.cpu_server_env(spec.env)})
        gpus = ""
    if port_taken(spec.port):
        raise RuntimeError(f"port {spec.port} already answers; another server is running there")
    token = ""
    if spec.served_name:
        token = f"qbench-{os.urandom(8).hex()}"
        spec = tagged(spec, token)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    endpoint = f"http://127.0.0.1:{spec.port}"
    accel = cfg.hardware.backend if cfg else "cuda"
    container = container_id = ""
    proc: subprocess.Popen | None = None
    handle: Handle | None = None
    # Inside the try: a server started in a session of its own would outlive an interrupt.
    try:
        if backend == "docker":
            argv = docker_argv(spec, cfg, gpus, results_dir)
            container = argv[argv.index("--name") + 1]
            secrets = docker_secrets(spec)
            try:
                run = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=DOCKER_TIMEOUT_S,
                    env=env_map.with_env(secrets) if secrets else None,
                )
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"docker run did not return in {DOCKER_TIMEOUT_S} s") from None
            if run.returncode != 0:
                with (results_dir / "server.log").open("w") as log:
                    log.write(run.stderr)
                    log.flush()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        subprocess.run(
                            ["docker", "logs", container],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=False,
                            timeout=DOCKER_TIMEOUT_S,
                        )
                raise RuntimeError(f"docker run exited with {run.returncode}: {run.stderr.strip()}")
            container_id, server = run.stdout.strip(), ["docker", "logs", "-f", container]
        else:
            server = spec.server_argv
        gpu = accelerator(accel)[0]
        with (results_dir / "server.log").open("w") as log:
            proc = subprocess.Popen(
                server,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=None if backend == "docker" else spec.child_env(),
            )
        handle = Handle(
            spec.adapter, endpoint, proc.pid, results_dir, proc, gpu, container, container_id, accel, devices=gpus
        )
        if spec.instrumentation == "nsys":
            # The container's nsys writes inside it, and docker stop returns once it has exited.
            handle.nsys_report = str(results_dir.resolve() / "nsys")
        models = endpoint + "/v1/models"
        # A keyed server refuses /v1/models without its key.
        headers = discovery_headers(spec)
        owns = (lambda: lists_token(models, token, headers, poll_s)) if token else None
        wait_healthy(proc, endpoint + spec.health_path, timeout_s, poll_s, owns)
        record = {
            "adapter": spec.adapter,
            "endpoint": endpoint,
            "pid": proc.pid,
            "launch_spec": redact(asdict(spec)),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "instrumentation": spec.instrumentation,
        }
        if container:
            record.update(container=container, container_id=container_id, image=spec.image)
        (results_dir / "engine.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    except BaseException:
        if proc is not None:
            (handle or Handle(spec.adapter, endpoint, proc.pid, results_dir, proc, container=container)).stop()
        elif container and (left := remove(container)):
            print(f"WARNING: {left}", flush=True)
        raise
    return handle
