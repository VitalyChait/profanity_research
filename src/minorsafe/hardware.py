"""GPU detection, hardware profile selection, server exclusivity, run lock, credential & preflight checks."""

from __future__ import annotations

import contextlib
import fcntl
import getpass
import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from minorsafe.utils import REPO_ROOT, get_logger, package_versions

log = get_logger(__name__)


@dataclass
class GPUInfo:
    index: int
    name: str
    memory_total_mb: int


@dataclass
class GPUStatus:
    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int = 0
    utilization_pct: int = 0
    temperature_c: int = 0


@dataclass
class ExclusivityReport:
    exclusive: bool
    gpu_processes: list[dict[str, Any]]
    gpu_busy_devices: list[dict[str, Any]]
    other_logged_in_users: list[str]
    active_lock: dict[str, Any] | None
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unified_system_memory_mb(default_mb: int = 122880) -> int:
    """Read MemTotal from /proc/meminfo for unified-memory GPUs (e.g. NVIDIA GB10) where nvidia-smi prints [N/A]."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                toks = line.split()
                if len(toks) >= 2:
                    return max(1024, int(toks[1]) // 1024)
    except Exception:
        pass
    return default_mb


def _safe_int(val: str, default: int = 0) -> int:
    if not isinstance(val, str):
        return default
    cleaned = val.strip().replace("%", "").strip()
    if not cleaned or "N/A" in cleaned.upper():
        return default
    try:
        return int(float(cleaned))
    except (TypeError, ValueError):
        return default


def _parse_mem_total_mb(raw: str) -> int | None:
    try:
        return int(float(raw.strip()))
    except (TypeError, ValueError):
        if isinstance(raw, str) and "N/A" in raw.upper():
            return _unified_system_memory_mb()
        return None


def parse_nvidia_smi(output: str) -> list[GPUInfo]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits``."""
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        mem_tot = _parse_mem_total_mb(parts[2])
        if mem_tot is None:
            continue
        gpus.append(GPUInfo(idx, parts[1], mem_tot))
    return gpus


def parse_nvidia_smi_status(output: str) -> list[GPUStatus]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu``."""
    statuses: list[GPUStatus] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        mem_tot = _parse_mem_total_mb(parts[2])
        if mem_tot is None:
            continue
        name = parts[1]
        mem_used = _safe_int(parts[3], 0) if len(parts) > 3 else 0
        util = _safe_int(parts[4], 0) if len(parts) > 4 else 0
        temp = _safe_int(parts[5], 0) if len(parts) > 5 else 0
        statuses.append(
            GPUStatus(
                index=idx,
                name=name,
                memory_total_mb=mem_tot,
                memory_used_mb=mem_used,
                utilization_pct=util,
                temperature_c=temp,
            )
        )
    return statuses


def detect_gpus() -> list[GPUInfo]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=20,
        )
    except Exception as exc:  # pragma: no cover
        log.warning("nvidia-smi failed: %s", exc)
        return []
    return parse_nvidia_smi(out)


def detect_gpu_status() -> list[GPUStatus]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=20,
        )
    except Exception as exc:  # pragma: no cover
        log.warning("nvidia-smi status query failed: %s", exc)
        return []
    return parse_nvidia_smi_status(out)


def choose_profile(gpus: list[GPUInfo] | list[GPUStatus]) -> str:
    """Map detected GPUs to a profile name in configs/hardware/."""
    if not gpus:
        return "cpu_debug"
    min_mem_gb = min(g.memory_total_mb for g in gpus) / 1024
    if len(gpus) >= 2 and min_mem_gb >= 70:
        return "multi_gpu_80gb"
    if min_mem_gb >= 70:
        return "gpu_80gb"
    if min_mem_gb >= 40:
        return "gpu_48gb"
    if min_mem_gb >= 20:
        return "gpu_24gb"
    return "cpu_debug"


def resolve_profile_name(name: str | None) -> str:
    if name and name != "auto":
        return name
    # O8: choose from the GPUs this process may use, not the host's physical inventory (two 80 GB cards with
    # one allocated must not select a tensor-parallel-2 profile).
    gpus = detect_gpus()
    indices = visible_gpu_indices()
    if indices is not None:
        gpus = [gpu for gpu in gpus if gpu.index in indices]
    prof = choose_profile(gpus)
    log.info("Auto-selected hardware profile %r for GPUs: %s", prof, [g.name for g in gpus] or "none")
    return prof


def gpu_summary() -> list[dict]:
    return [asdict(g) for g in detect_gpus()]


def gpu_is_exclusive(device_index: int = 0) -> bool:
    """True when no *other* process holds memory on the GPU (best-effort, via NVML)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
        me = os.getpid()
        return all(p.pid == me for p in procs)
    except Exception:
        return True


_DESKTOP_GPU_PROCS = {
    "xorg",
    "xwayland",
    "gnome-shell",
    "gnome-remote-desktop-daemon",
    "kwin_wayland",
    "kwin_x11",
    "plasmashell",
}


def visible_gpu_indices(
    cuda_visible: str | None = None, uuid_map: dict[str, int] | None = None
) -> set[int] | None:
    """Physical GPU indices named by a CUDA mask, or by the environment when omitted.

    None means unrestricted or unmappable. An explicitly empty mask exposes zero GPUs.
    Integer lists map directly and UUID lists are resolved through nvidia-smi.
    """
    raw = cuda_visible if cuda_visible is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    if raw.strip() in ("", "-1"):
        return set()
    parts = [part.strip() for part in raw.split(",")]
    if all(p.isdecimal() for p in parts):
        return {int(p) for p in parts}
    uuids = uuid_map if uuid_map is not None else _gpu_uuid_map()
    if all(part in uuids for part in parts):
        return {uuids[part] for part in parts}
    log.warning("Could not map CUDA_VISIBLE_DEVICES=%r to physical GPUs; checking the whole host.", raw)
    return None


def effective_gpu_indices(profile_pin: str | None) -> set[int] | None:
    """Use the process allocation when set, falling back to the hardware profile's pin."""
    return visible_gpu_indices(os.environ.get("CUDA_VISIBLE_DEVICES", profile_pin))


def _gpu_uuid_map() -> dict[str, int]:
    """Map NVIDIA GPU UUID strings to physical integer GPU indices."""
    if shutil.which("nvidia-smi") is None:
        return {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,gpu_uuid", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
    except Exception:  # pragma: no cover
        return {}
    mapping: dict[str, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            mapping[parts[1]] = int(parts[0])
    return mapping


def parse_nvidia_compute_apps(
    output: str,
    ignore_pids: set[int] | None = None,
    ignore_desktop: bool = True,
    allowed_uuids: set[str] | None = None,
    has_uuid_col: bool = False,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-compute-apps`` CSV rows, skipping our PID and desktop compositors."""
    ignored = {os.getpid()} if ignore_pids is None else set(ignore_pids)
    apps: list[dict[str, Any]] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if has_uuid_col:
            if len(parts) < 4:
                if strict and line.strip() != "No running processes found":
                    raise ValueError(f"unreadable nvidia-smi compute process row: {line!r}")
                continue
            gpu_uuid, pid_raw, proc_name, mem_raw = parts[0], parts[1], parts[2], parts[3]
            if allowed_uuids is not None and gpu_uuid not in allowed_uuids:
                continue
        else:
            if len(parts) < 3:
                continue
            pid_raw, proc_name, mem_raw = parts[0], parts[1], parts[2]
        try:
            pid = int(float(pid_raw))
        except ValueError:
            if strict:
                raise ValueError(f"unreadable nvidia-smi compute process PID: {pid_raw!r}") from None
            continue
        if pid in ignored:
            continue
        if ignore_desktop and Path(proc_name).name.lower() in _DESKTOP_GPU_PROCS:
            continue
        apps.append(
            {
                "pid": pid,
                "process_name": proc_name,
                "used_memory_mb": _safe_int(mem_raw, 0),
            }
        )
    return apps


def _resolve_current_user(current_user: str | None = None) -> str:
    if current_user:
        return current_user
    env_user = os.environ.get("USER")
    if env_user:
        return env_user
    return getpass.getuser()


def parse_who_users(
    output: str, current_user: str | None = None, ignore_idle_display: bool = True
) -> list[str]:
    """Parse ``who`` output and return sorted unique usernames other than ``current_user``.

    When ``ignore_idle_display`` is true, local GUI/display-manager seats (``seat0``, ``:0``, ``:1``,
    ``(login screen)``) are ignored so stale desktop sessions on shared lab hosts do not look active.
    """
    me = _resolve_current_user(current_user)
    others: set[str] = set()
    for line in output.strip().splitlines():
        toks = line.split()
        if not toks:
            continue
        if ignore_idle_display:
            tty = toks[1] if len(toks) > 1 else ""
            if tty in ("seat0", ":0", ":1") or "(login screen)" in line or "(:" in line:
                continue
        user = toks[0]
        if user and user != me:
            others.add(user)
    return sorted(others)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


# --------------------------------------------------------------------------- run lock
_LOCK_WRITE_GRACE_S = 30.0  # an unreadable lock this young may still be being written
_HELD_LOCKS: set[Path] = set()  # locks this process holds through acquire_run_lock


def slurm_job_id() -> str | None:
    """The SLURM job this process runs in (each array task has its own id), or None outside SLURM."""
    return os.environ.get("SLURM_JOB_ID", "").strip() or None


def default_lock_path(root: Path | None = None) -> Path:
    """Return the whole-checkout lock path, or the job-specific path under SLURM."""
    base = Path(root) if root else REPO_ROOT
    job = slurm_job_id()
    return base / ".minorsafe.lock" if job is None else base / ".minorsafe.locks" / f"slurm_{job}.lock"


def _lock_holder(lock_path: Path) -> tuple[str, dict[str, Any], str]:
    """Classify a lock file as ``free``, ``mine`` (this PID), ``held`` or ``stale``.

    Returns (state, holder payload, raw file text). A lock is live while its PID runs on this host. A lock
    taken on another host counts as live, because its PID can't be checked from here.
    """
    try:
        raw = lock_path.read_text(encoding="utf-8")
        mtime = lock_path.stat().st_mtime
    except FileNotFoundError:
        return "free", {}, ""
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        young = time.time() - mtime < _LOCK_WRITE_GRACE_S
        return ("held" if young else "stale"), {"pid": None, "phase": "unknown (unreadable lock file)"}, raw
    host = data.get("host")
    if host and host != socket.gethostname():
        return "held", data, raw
    pid = data.get("pid")
    if not isinstance(pid, int):
        return "stale", data, raw
    if pid == os.getpid():
        return "mine", data, raw
    return ("held" if _pid_alive(pid) else "stale"), data, raw


def _read_active_lock(lock_path: Path) -> dict[str, Any] | None:
    """The payload of a live lock held by another process, or None."""
    state, holder, _ = _lock_holder(lock_path)
    return holder if state == "held" else None


def _gpu_lock_paths(root: Path, gpu_indices: set[int] | None) -> list[Path]:
    if slurm_job_id() or not gpu_indices:
        return [default_lock_path(root)]
    return [root / ".minorsafe.locks" / f"gpu_{index}.lock" for index in sorted(gpu_indices)]


def _conflicting_gpu_locks(root: Path, gpu_indices: set[int] | None) -> list[Path]:
    paths = _gpu_lock_paths(root, gpu_indices)
    if slurm_job_id():
        return paths
    if gpu_indices:
        return [default_lock_path(root), *paths]
    return [*paths, *sorted((root / ".minorsafe.locks").glob("gpu_*.lock"))]


def _reservation_owner() -> int | None:
    """Accept a launcher reservation only from an ancestor of this Linux process."""
    owner = os.environ.get("MINORSAFE_GPU_RESERVATION_PID", "")
    if not owner.isdecimal() or len(owner) > 10 or int(owner) <= 1:
        return None
    owner_pid = int(owner)
    pid = os.getppid()
    while pid > 1:
        if pid == owner_pid:
            return pid
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            pid = int(next(line.split()[1] for line in status.splitlines() if line.startswith("PPid:")))
        except (OSError, StopIteration, ValueError):
            break
    return None


@contextlib.contextmanager
def _host_gpu_lock(lock_dir: Path, index: int, uuid: str):
    if not uuid.startswith("GPU-") or not all(c in "0123456789abcdefABCDEF-" for c in uuid[4:]):
        raise RuntimeError(f"Cannot reserve GPU {index}: invalid GPU UUID {uuid!r}.")
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    path = lock_dir / f"{uuid}.lock"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"GPU {index} ({uuid}) is reserved by another MinorSafe job.") from exc
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def reserve_gpu_runs(allocations: list[set[int] | None], *, phase: str, repo_root: Path | None = None):
    """Admit all allocations together and yield one independently releasable lease per allocation."""
    import fcntl

    root = repo_root if repo_root is not None else REPO_ROOT
    host_dir = os.environ.get("MINORSAFE_GPU_LOCK_DIR")
    if host_dir and not Path(host_dir).is_absolute():
        raise RuntimeError("MINORSAFE_GPU_LOCK_DIR must be an absolute path to the shared host directory.")
    host_uuids = {index: uuid for uuid, index in _gpu_uuid_map().items()} if host_dir else {}
    if host_dir and not host_uuids:
        raise RuntimeError("Cannot reserve host GPUs: nvidia-smi returned no physical GPU UUIDs.")

    gate = root / ".minorsafe.locks" / "admission"
    gate.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as locks:
        leases = [locks.enter_context(contextlib.ExitStack()) for _ in allocations]
        with gate.open("a") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            for indices in allocations:
                for path in _conflicting_gpu_locks(root, indices):
                    if path.resolve() in _HELD_LOCKS:
                        raise RuntimeError(f"This process already holds {path} (nested run lock)")
                    if holder := _read_active_lock(path):
                        scope = f"GPU {path.stem[4:]}" if path.name.startswith("gpu_") else "GPU allocation"
                        raise RuntimeError(f"{scope} is taken. {_lock_conflict(path, holder)}")
            for indices, lease in zip(allocations, leases, strict=True):
                for path in _gpu_lock_paths(root, indices):
                    lease.enter_context(acquire_run_lock(path, phase))
                if host_dir:
                    for index in sorted(indices or host_uuids):
                        if index not in host_uuids:
                            raise RuntimeError(f"Cannot resolve a physical UUID for GPU {index}.")
                        lease.enter_context(_host_gpu_lock(Path(host_dir), index, host_uuids[index]))
        yield leases


@contextlib.contextmanager
def acquire_gpu_run_lock(gpu_indices: set[int] | None, *, phase: str, repo_root: Path | None = None):
    """Reserve the GPU allocation or use the comparison supervisor's existing reservation."""
    root = repo_root if repo_root is not None else REPO_ROOT
    if slurm_job_id():
        with acquire_run_lock(default_lock_path(root), phase):
            yield
        return
    owner = _reservation_owner()
    if (
        owner is not None
        and gpu_indices
        and all(
            (_read_active_lock(path) or {}).get("pid") == owner for path in _gpu_lock_paths(root, gpu_indices)
        )
    ):
        yield
        return
    with reserve_gpu_runs([gpu_indices], phase=phase, repo_root=root):
        yield


def ensure_jit_toolchain() -> None:
    """Put the environment's ``ninja`` and the CUDA compiler on PATH before a vLLM engine starts.

    vLLM samples with FlashInfer kernels, which it compiles on first use when the GPU has no prebuilt ones
    (the GB10 on lab2). The compiler needs ``ninja`` from this environment and ``nvcc``. Neither is on PATH
    when the environment is not activated, and the teacher then died with ``No such file or directory:
    'ninja'`` after loading its weights (lab2, 2026-12-01).
    """
    import sys

    path = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    venv_bin = str(Path(sys.executable).parent)
    if venv_bin not in path:
        path.insert(0, venv_bin)
    if shutil.which("nvcc", path=os.pathsep.join(path)) is None:
        for home in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
            if home and (Path(home) / "bin" / "nvcc").is_file():
                path.append(str(Path(home) / "bin"))
                os.environ.setdefault("CUDA_HOME", home)
                break
    os.environ["PATH"] = os.pathsep.join(path)


@contextlib.contextmanager
def gpu_phase(profile, phase: str):
    """Apply a CLI phase's CUDA allocation and hold it for the lifetime of its GPU work."""
    if profile.device != "cuda":
        yield
        return
    if profile.cuda_visible_devices is not None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", profile.cuda_visible_devices)
    indices = effective_gpu_indices(profile.cuda_visible_devices)
    if indices is not None and len(indices) < profile.num_gpus:
        raise RuntimeError(f"Profile {profile.name!r} requires {profile.num_gpus} visible GPU(s).")
    with acquire_gpu_run_lock(indices, phase=phase):
        if os.environ.get("MINORSAFE_ALLOW_BUSY") != "1":
            report = check_server_exclusivity(
                gpu_indices=indices,
                shared_host=profile.shared_host,
                max_idle_mem_mb=1024 if profile.shared_host else 500,
                require_gpu_monitor=profile.shared_host,
            )
            if not report.exclusive:
                message = "; ".join(report.reasons)
                log.warning("GPU allocation is unavailable for %s: %s", phase, message)
                raise RuntimeError(message)
        yield


def check_server_exclusivity(
    current_user: str | None = None,
    max_idle_mem_mb: int = 500,
    max_idle_util_pct: int = 10,
    allow_other_sessions_same_user: bool = True,
    lock_path: Path | None = None,
    gpu_indices: set[int] | None = None,
    shared_host: bool = False,
    _nvidia_gpu_out: str | None = None,
    _nvidia_apps_out: str | None = None,
    _who_out: str | None = None,
    repo_root: Path | None = None,
    require_gpu_monitor: bool = False,
) -> ExclusivityReport:
    """Validate that target GPU(s), host users (unless shared_host), and run locks are clear.

    Scoped checks consider the allocated GPUs and any whole-checkout lock. Under SLURM the check uses
    the job's lock and skips the login check, as it does on a shared host.
    """
    me = _resolve_current_user(current_user)
    shared_host = shared_host or slurm_job_id() is not None
    target_indices = gpu_indices if gpu_indices is not None else visible_gpu_indices()
    reasons: list[str] = []

    if _nvidia_apps_out is not None:
        gpu_processes = parse_nvidia_compute_apps(_nvidia_apps_out)
    elif shutil.which("nvidia-smi") is not None:
        try:
            allowed_uuids: set[str] | None = None
            if target_indices is not None:
                umap = _gpu_uuid_map()
                if umap:
                    allowed_uuids = {u for u, idx in umap.items() if idx in target_indices}
                if require_gpu_monitor and not target_indices <= set(umap.values()):
                    raise RuntimeError("could not resolve all assigned GPU UUIDs")
            apps_out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=20,
            )
            gpu_processes = parse_nvidia_compute_apps(
                apps_out, allowed_uuids=allowed_uuids, has_uuid_col=True, strict=require_gpu_monitor
            )
        except Exception as exc:  # pragma: no cover
            if require_gpu_monitor:
                reasons.append(f"GPU process usage could not be verified: {exc}")
            else:
                log.warning("nvidia-smi compute-apps query failed: %s", exc)
            gpu_processes = []
    else:
        if require_gpu_monitor:
            reasons.append("GPU process usage could not be verified: nvidia-smi is unavailable.")
        gpu_processes = []

    gpu_statuses = (
        parse_nvidia_smi_status(_nvidia_gpu_out) if _nvidia_gpu_out is not None else detect_gpu_status()
    )
    if target_indices is not None:
        gpu_statuses = [g for g in gpu_statuses if g.index in target_indices]
    if require_gpu_monitor and (
        not gpu_statuses or (target_indices is not None and {g.index for g in gpu_statuses} != target_indices)
    ):
        reasons.append("GPU memory and utilization could not be verified for the allocation.")
    gpu_busy_devices = [
        asdict(g)
        for g in gpu_statuses
        if g.memory_used_mb > max_idle_mem_mb or g.utilization_pct > max_idle_util_pct
    ]

    if shared_host:
        who_text = ""
        other_users: list[str] = []
    else:
        if _who_out is not None:
            who_text = _who_out
        elif shutil.which("who") is not None:
            try:
                who_text = subprocess.check_output(["who"], text=True, timeout=10)
            except Exception:  # pragma: no cover
                who_text = ""
        else:
            who_text = ""

        other_users = parse_who_users(who_text, current_user=me)
    if _who_out is None and other_users and shutil.which("ps") is not None:
        try:
            ps_out = subprocess.check_output(["ps", "-eo", "user=,pcpu="], text=True, timeout=10)
            active_cpu_users: set[str] = set()
            for ln in ps_out.splitlines():
                ptoks = ln.split()
                if len(ptoks) >= 2:
                    try:
                        if float(ptoks[1]) >= 5.0:
                            active_cpu_users.add(ptoks[0])
                    except ValueError:
                        continue
            idle_users = [u for u in other_users if u not in active_cpu_users]
            if idle_users:
                log.warning(
                    "Idle logged-in user(s) with <5%% CPU ignored for exclusivity: %s",
                    ", ".join(idle_users),
                )
            other_users = [u for u in other_users if u in active_cpu_users]
        except Exception:  # pragma: no cover
            pass
    root = repo_root if repo_root is not None else REPO_ROOT
    lock_paths = [Path(lock_path)] if lock_path else _conflicting_gpu_locks(root, target_indices)
    owner = _reservation_owner() if lock_path is None else None
    active_lock = next(
        (
            holder
            for path in lock_paths
            if (holder := _read_active_lock(path))
            and (owner is None or path == default_lock_path(root) or holder.get("pid") != owner)
        ),
        None,
    )

    if gpu_processes:
        proc_desc = ", ".join(
            f"pid={p['pid']} ({p['process_name']}, {p['used_memory_mb']}MB)" for p in gpu_processes
        )
        reasons.append(f"{len(gpu_processes)} foreign GPU compute process(es) active: {proc_desc}")
    if gpu_busy_devices:
        dev_desc = ", ".join(
            f"gpu{d['index']} ({d['memory_used_mb']}MB, {d['utilization_pct']}%)" for d in gpu_busy_devices
        )
        reasons.append(
            f"GPU(s) exceed idle thresholds (>{max_idle_mem_mb}MB or >{max_idle_util_pct}%): {dev_desc}"
        )
    if other_users:
        reasons.append(f"Other user(s) logged into server: {', '.join(other_users)}")
    if not allow_other_sessions_same_user:
        same_user_sessions = sum(
            1 for ln in who_text.strip().splitlines() if ln.split() and ln.split()[0] == me
        )
        if same_user_sessions > 1:
            reasons.append(f"Multiple active sessions ({same_user_sessions}) for user {me!r}")
    if active_lock is not None:
        reasons.append(
            f"Active MinorSafe run lock held by PID {active_lock.get('pid')} "
            f"(phase={active_lock.get('phase')})"
        )

    return ExclusivityReport(
        exclusive=(len(reasons) == 0),
        gpu_processes=gpu_processes,
        gpu_busy_devices=gpu_busy_devices,
        other_logged_in_users=other_users,
        active_lock=active_lock,
        reasons=reasons,
    )


def _create_lock(lock_path: Path, payload: dict[str, Any]) -> bool:
    """Create the lock file holding ``payload`` atomically; False when it already exists."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return True


@contextlib.contextmanager
def _lock_claim_mutex(lock_path: Path):
    """Per-path mutex in system tempdir so lock creation and stale removal never race (O4)."""
    key = hashlib.sha256(str(Path(lock_path).resolve()).encode("utf-8")).hexdigest()[:24]
    claim_path = Path(tempfile.gettempdir()) / f"minorsafe_lock_claim_{key}.flock"
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    with open(claim_path, "a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _remove_stale_lock(lock_path: Path, seen: str, *, _claim_held: bool = False) -> None:
    """Delete the stale lock whose text was ``seen``, unless another process has replaced it since."""
    ctx = contextlib.nullcontext() if _claim_held else _lock_claim_mutex(lock_path)
    with ctx:
        try:
            current = lock_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        if current == seen:
            lock_path.unlink(missing_ok=True)


def _lock_conflict(lock_path: Path, holder: dict[str, Any]) -> str:
    msg = f"Another MinorSafe process holds {lock_path}: {holder}"
    host = holder.get("host")
    if host and host != socket.gethostname():
        msg += (
            f". It was taken on host {host!r}, where its PID can't be checked from here; delete the file if "
            "that run has ended."
        )
    return msg


@contextlib.contextmanager
def acquire_run_lock(lock_path: Path | None = None, phase: str = "run"):
    """Hold the MinorSafe run lock for the duration of a run.

    The lock file is created with ``O_CREAT | O_EXCL``, so of two runs starting together exactly one wins.
    A lock left by a run that died on this host (its PID is gone) is replaced. Under SLURM the lock covers
    only this job's allocation (see ``default_lock_path``).
    """
    resolved = Path(lock_path) if lock_path else default_lock_path()
    key = resolved.resolve()
    payload = {
        "pid": os.getpid(),
        "user": _resolve_current_user(),
        "host": socket.gethostname(),
        "phase": phase,
        "started_at": time.time(),
        "slurm_job_id": slurm_job_id(),
    }
    for _ in range(5):
        with _lock_claim_mutex(resolved):
            if _create_lock(resolved, payload):
                break
            state, holder, raw = _lock_holder(resolved)
            if state == "held":
                raise RuntimeError(_lock_conflict(resolved, holder))
            if state == "mine" and key in _HELD_LOCKS:
                raise RuntimeError(f"This process already holds {resolved} (nested run lock)")
            if state in ("stale", "mine"):  # "mine" here: left by an earlier process that had our PID
                log.warning("Removing stale MinorSafe run lock %s: %s", resolved, holder)
                _remove_stale_lock(resolved, raw, _claim_held=True)
    else:
        raise RuntimeError(f"Could not take {resolved}: other processes kept replacing it")
    _HELD_LOCKS.add(key)
    try:
        yield resolved
    finally:
        _HELD_LOCKS.discard(key)
        with _lock_claim_mutex(resolved):
            try:
                if json.loads(resolved.read_text(encoding="utf-8")) == payload:
                    resolved.unlink()
            except (OSError, ValueError):
                pass


def check_credential_safety(repo_root: Path | None = None) -> dict[str, Any]:
    """Verify ``.remote.env`` is gitignored, untracked in git, and has owner-only (0600) permissions."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    env_path = root / ".remote.env"
    env_exists = env_path.exists()
    errors: list[str] = []
    warnings: list[str] = []

    use_git = shutil.which("git") is not None and (root / ".git").exists()
    if use_git:
        ign_res = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-q", ".remote.env"],
            check=False,
        )
        gitignored = ign_res.returncode == 0
        trk_res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", ".remote.env"],
            capture_output=True,
            check=False,
        )
        tracked = trk_res.returncode == 0
    else:
        gi_path = root / ".gitignore"
        gi_lines = gi_path.read_text(encoding="utf-8").splitlines() if gi_path.exists() else []
        gitignored = any(ln.strip() == ".remote.env" for ln in gi_lines)
        tracked = False

    if not gitignored:
        errors.append(".remote.env is NOT ignored by .gitignore; add '.remote.env' before creating it.")
    if tracked:
        errors.append(".remote.env is tracked in git! Run `git rm --cached .remote.env` immediately.")

    mode_octal = "n/a"
    if env_exists:
        mode = stat.S_IMODE(env_path.stat().st_mode)
        if mode & 0o077 != 0:
            env_path.chmod(0o600)
            warnings.append(f"Tightened permissions on {env_path} from {oct(mode)} to 0o600.")
            mode = stat.S_IMODE(env_path.stat().st_mode)
        mode_octal = oct(mode)

    return {
        "ok": len(errors) == 0,
        "env_exists": env_exists,
        "gitignored": gitignored,
        "tracked": tracked,
        "mode_octal": mode_octal,
        "errors": errors,
        "warnings": warnings,
    }


def _existing_ancestor(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists() and cur.parent != cur:
        cur = cur.parent
    return cur


def hf_cache_dirs() -> dict[str, Path]:
    """Where Hugging Face really writes: each variable can move its cache to another mount (O14)."""
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    datasets = os.environ.get("HF_DATASETS_CACHE")
    return {
        "HF_HOME": home,
        "HF_HUB_CACHE": Path(hub) if hub else home / "hub",
        "HF_DATASETS_CACHE": Path(datasets) if datasets else home / "datasets",
    }


def estimated_downloads_gb(specs: list) -> tuple[float, list[str]]:
    """Rough size of the checkpoints in ``specs`` that are not yet in the local hub cache (O14).

    Uses ``params_b``: about 2 bytes per parameter for bf16 checkpoints and 0.6 for AWQ/GPTQ ones.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - huggingface_hub is a dependency
        return 0.0, []
    total, missing = 0.0, []
    for s in {s.hf_id: s for s in specs}.values():
        try:
            cached = isinstance(try_to_load_from_cache(s.hf_id, "config.json"), str)
        except Exception:
            cached = False
        if cached:
            continue
        per_param = 0.6 if any(q in s.hf_id.lower() for q in ("awq", "gptq")) else 2.0
        gb = float(s.params_b or 1.0) * per_param * 1e9 / 1024**3
        total += gb
        missing.append(f"{s.alias or s.hf_id} (~{gb:.0f} GB)")
    return round(total, 1), missing


def disk_requirements(root: Path, min_free_gb: float, download_gb: float) -> list[dict[str, Any]]:
    """Free space per mount that MinorSafe writes to: outputs, hub cache, datasets cache (O14).

    Every mount needs ``min_free_gb``; the hub cache's mount also needs room for the estimated downloads.
    Paths on the same mount are checked together.
    """
    from minorsafe.utils import DATA_DIR, RESULTS_DIR

    paths = {"repo": root, "data": DATA_DIR, "results": RESULTS_DIR, **hf_cache_dirs()}
    by_dev: dict[int, dict[str, Any]] = {}
    for label, path in paths.items():
        anchor = _existing_ancestor(path)
        dev = os.stat(anchor).st_dev
        vol = by_dev.setdefault(
            dev,
            {
                "paths": {},
                "free_gb": round(shutil.disk_usage(anchor).free / 1024**3, 2),
                "need_gb": min_free_gb,
            },
        )
        vol["paths"][label] = str(path)
        if label == "HF_HUB_CACHE":
            vol["need_gb"] = round(vol["need_gb"] + download_gb, 1)
    return list(by_dev.values())


def run_preflight_checks(
    profile_name: str = "auto",
    require_exclusive: bool = True,
    min_free_disk_gb: float | None = None,
    repo_root: Path | None = None,
    scope: str = "all",
) -> dict[str, Any]:
    """Run all initial checks before executing benchmarks (hardware, CUDA, exclusivity, secrets, disk, HF)."""
    import torch

    from minorsafe.config import load_hardware, load_models

    root = Path(repo_root) if repo_root else REPO_ROOT
    resolved = resolve_profile_name(profile_name)
    hw = load_hardware(resolved)
    effective_min_disk_gb = (
        (20.0 if hw.device == "cuda" else 5.0) if min_free_disk_gb is None else float(min_free_disk_gb)
    )
    models = load_models()

    gpus = detect_gpu_status()
    target_indices = effective_gpu_indices(hw.cuda_visible_devices)
    if target_indices is not None:
        gpus = [g for g in gpus if g.index in target_indices]
    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    bf16_supported = bool(torch.cuda.is_bf16_supported()) if cuda_available else False
    pkgs = package_versions()

    hf_home = hf_cache_dirs()["HF_HOME"]
    repo_free_gb = round(shutil.disk_usage(_existing_ancestor(root)).free / (1024**3), 2)
    hf_free_gb = round(
        shutil.disk_usage(_existing_ancestor(hf_cache_dirs()["HF_HUB_CACHE"])).free / (1024**3), 2
    )
    # Every checkpoint this profile and the data build may load: generators, guards, MLMs, teacher, judge.
    from minorsafe.config import load_data_spec

    data_aliases: list[str | None] = []
    if hw.device == "cuda":  # only GPU profiles run the teacher and judge
        try:
            data_spec = load_data_spec()
            data_aliases = [data_spec.synth_teacher, data_spec.synth_label_judge]
        except Exception:
            pass
    # ``scope="data"``: a data build loads only the teacher and judge, not the profile's generators.
    eval_judge = (hw.eval.judge_model,) if getattr(hw.eval, "judge_model", None) else ()
    profile_models = (
        ()
        if scope == "data"
        else (*hw.generators, *hw.decoder_guards, *hw.encoder_guards, *hw.encoder_mlms, *eval_judge)
    )
    teacher_fallback = (hw.teacher,) if (hw.teacher and not data_aliases) else ()
    wanted = {a for a in (*profile_models, *teacher_fallback, *data_aliases) if a}
    download_gb, to_download = estimated_downloads_gb([models[a] for a in sorted(wanted) if a in models])
    volumes = disk_requirements(root, effective_min_disk_gb, download_gb)

    gated_models = sorted({alias for alias in wanted if alias in models and models[alias].gated})
    hf_token_present = bool(os.environ.get("HF_TOKEN", "").strip())

    cred = check_credential_safety(root)
    excl = check_server_exclusivity(
        max_idle_mem_mb=1024 if hw.shared_host else 500,
        gpu_indices=target_indices,
        shared_host=hw.shared_host,
        repo_root=root,
    )

    errors: list[str] = list(cred["errors"])
    warnings: list[str] = list(cred["warnings"])

    if hw.device == "cuda":
        if not cuda_available:
            errors.append(f"Profile {resolved!r} requires CUDA, but torch.cuda.is_available() is False.")
        usable_gpus = min(len(gpus), device_count)
        if usable_gpus < max(1, hw.num_gpus):
            errors.append(
                f"Profile {resolved!r} requires >= {max(1, hw.num_gpus)} GPU(s), detected {usable_gpus} usable."
            )
        if gpus:
            min_gpu_gb = min(g.memory_total_mb for g in gpus) / 1024.0
            if min_gpu_gb < hw.min_vram_gb:
                errors.append(
                    f"Profile {resolved!r} requires >= {hw.min_vram_gb:.1f} GB VRAM, "
                    f"detected {min_gpu_gb:.1f} GB."
                )

    if require_exclusive and not excl.exclusive:
        errors.extend(excl.reasons)
    elif not excl.exclusive:
        warnings.extend(excl.reasons)

    for vol in volumes:
        if vol["free_gb"] < vol["need_gb"]:
            where = ", ".join(f"{k}={v}" for k, v in vol["paths"].items())
            extra = (
                f" (incl. ~{download_gb:.0f} GB of downloads: {', '.join(to_download)})"
                if download_gb and "HF_HUB_CACHE" in vol["paths"]
                else ""
            )
            errors.append(
                f"Low free disk space on the mount holding {where}: {vol['free_gb']:.2f} GB free, "
                f"{vol['need_gb']:.2f} GB needed{extra}."
            )

    if gated_models and not hf_token_present:
        warnings.append(
            f"HF_TOKEN is not set; gated models for profile {resolved!r} ({', '.join(gated_models)}) "
            "cannot be downloaded."
        )

    return {
        "ok": len(errors) == 0,
        "profile": resolved,
        "device": hw.device,
        "allow_placeholders": hw.allow_placeholders,
        "gpus": [asdict(g) for g in gpus],
        "cuda": {
            "available": cuda_available,
            "device_count": device_count,
            "bf16_supported": bf16_supported,
        },
        "packages": pkgs,
        "disk": {
            "repo_path": str(root),
            "repo_free_gb": repo_free_gb,
            "hf_home": str(hf_home),
            "hf_free_gb": hf_free_gb,
            "volumes": volumes,
            "estimated_downloads_gb": download_gb,
            "to_download": to_download,
        },
        "hf_auth": {
            "token_present": hf_token_present,
            "gated_models": gated_models,
        },
        "credential_safety": cred,
        "exclusivity": excl.to_dict(),
        "warnings": warnings,
        "errors": errors,
    }


def evict_hf_page_cache(cache_dir: Path | None = None) -> int:
    """Advise the kernel to drop page-cache pages for cached HF model files (useful on unified-memory GPUs)."""
    posix_fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is None or dontneed is None:
        return 0

    root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    ).expanduser()
    if not root.is_dir():
        return 0

    advised = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as fh:
                posix_fadvise(fh.fileno(), 0, 0, dontneed)
            advised += 1
        except OSError:
            continue
    return advised


def maybe_evict_uma_page_cache(cache_dir: Path | None = None) -> int:
    """Evict HF file page cache when ``MINORSAFE_EVICT_HF_CACHE=1`` or running on an initialized GB10 GPU."""
    if os.environ.get("MINORSAFE_EVICT_HF_CACHE") == "1":
        return evict_hf_page_cache(cache_dir)
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            if "gb10" in torch.cuda.get_device_name(0).lower():
                return evict_hf_page_cache(cache_dir)
    except Exception:
        return 0
    return 0
