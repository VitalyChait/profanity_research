"""claude_issues_found.md M9: the run lock must be atomic, and SLURM array tasks must not block each other."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import minorsafe.hardware as hw
from minorsafe.hardware import acquire_run_lock, check_server_exclusivity, default_lock_path

pytestmark = pytest.mark.unit

IDLE_GPU = "0, NVIDIA A100, 81920, 4, 0, 32\n"
OTHER_USER = "root pts/0 2026-11-19 10:00\nbob pts/1 2026-11-19 10:02\n"

# A MinorSafe run: signal ready, wait for the shared barrier file, check exclusivity and take the lock.
_RUN = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from minorsafe.hardware import acquire_gpu_run_lock, check_server_exclusivity, visible_gpu_indices
    root, idx, n_procs = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    sync = root / ".test_sync"
    (sync / "ready" / idx).write_text("1")
    deadline = time.monotonic() + 20.0
    while not (sync / "go").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for go barrier")
        time.sleep(0.01)
    indices = visible_gpu_indices()
    rep = check_server_exclusivity(current_user="root", repo_root=root, gpu_indices=indices, _nvidia_gpu_out={idle!r},
                                   _nvidia_apps_out="", _who_out={who!r})
    try:
        with acquire_gpu_run_lock(indices, phase="p", repo_root=root):
            (sync / "done" / idx).write_text("won")
            print("won", rep.exclusive, flush=True)
            while len(list((sync / "done").iterdir())) < n_procs:
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
    except RuntimeError:
        (sync / "done" / idx).write_text("lost")
        print("lost", rep.exclusive, flush=True)
    """
).format(idle=IDLE_GPU, who=OTHER_USER)


def _run_together(root: Path, envs: list[dict[str, str]]) -> list[tuple[str, bool]]:
    sync = root / ".test_sync"
    (sync / "ready").mkdir(parents=True, exist_ok=True)
    (sync / "done").mkdir(parents=True, exist_ok=True)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _RUN, str(root), str(i), str(len(envs))],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        for i, env in enumerate(envs)
    ]
    deadline = time.monotonic() + 20.0
    while len(list((sync / "ready").iterdir())) < len(envs):
        if time.monotonic() > deadline:
            for p in procs:
                p.kill()
            raise TimeoutError("Child processes did not reach barrier")
        time.sleep(0.01)
    (sync / "go").write_text("1")
    out = []
    for p in procs:
        word, exclusive = p.communicate(timeout=60)[0].split()
        out.append((word, exclusive == "True"))
    return out


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_") and k != "CUDA_VISIBLE_DEVICES"}
    return {**env, **extra}


def test_exactly_one_of_many_simultaneous_runs_gets_the_lock(tmp_path: Path):
    results = _run_together(tmp_path, [_env()] * 8)
    assert sorted(w for w, _ in results).count("won") == 1, results
    assert not (tmp_path / ".minorsafe.lock").exists()  # released by the winner


def test_slurm_array_tasks_on_one_node_run_side_by_side(tmp_path: Path):
    # run_grid.sbatch: six tasks with their own SLURM_JOB_ID start together on a node another user is on.
    results = _run_together(tmp_path, [_env(SLURM_JOB_ID=str(500 + i)) for i in range(6)])
    assert results == [("won", True)] * 6
    assert not any((tmp_path / ".minorsafe.locks").iterdir())


def test_disjoint_gpus_can_run_together_and_the_same_gpu_is_exclusive(tmp_path: Path):
    results = _run_together(tmp_path, [_env(CUDA_VISIBLE_DEVICES=gpu) for gpu in ("0", "1", "0", "1")])
    assert {results[0][0], results[2][0]} == {"won", "lost"}
    assert {results[1][0], results[3][0]} == {"won", "lost"}
    assert not list((tmp_path / ".minorsafe.locks").glob("gpu_*.lock"))


@pytest.mark.parametrize("reservation", [None, {0, 1}])
def test_broad_and_single_gpu_reservations_conflict_in_both_directions(tmp_path, monkeypatch, reservation):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    for first, second in [(reservation, {1}), ({1}, reservation)]:
        with hw.acquire_gpu_run_lock(first, phase="first", repo_root=tmp_path):
            with pytest.raises(RuntimeError, match="nested run lock"):
                with hw.acquire_gpu_run_lock(second, phase="second", repo_root=tmp_path):
                    pytest.fail("An overlapping reservation was admitted")


def test_new_gpu_reservation_respects_existing_checkout_lock(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    default_lock_path(tmp_path).write_text(json.dumps({"pid": os.getppid(), "phase": "legacy"}))
    report = check_server_exclusivity(
        repo_root=tmp_path, gpu_indices={1}, _nvidia_gpu_out=IDLE_GPU, _nvidia_apps_out="", shared_host=True
    )
    assert report.active_lock["phase"] == "legacy"
    with pytest.raises(RuntimeError, match="legacy"):
        with hw.acquire_gpu_run_lock({1}, phase="worker", repo_root=tmp_path):
            pytest.fail("A worker was admitted while the legacy lock was held")


def test_host_gpu_leases_coordinate_across_checkouts(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("MINORSAFE_GPU_LOCK_DIR", str(shared))
    monkeypatch.setattr(hw, "_gpu_uuid_map", lambda: {"GPU-a0": 0, "GPU-a1": 1})
    with hw.reserve_gpu_runs([{0}, {1}], phase="paired", repo_root=tmp_path / "first") as leases:
        with pytest.raises(RuntimeError, match="GPU 0 .*reserved"):
            with hw.acquire_gpu_run_lock({0}, phase="other", repo_root=tmp_path / "second"):
                pytest.fail("Host GPU 0 is reserved")
        leases[0].close()
        with hw.acquire_gpu_run_lock({0}, phase="other", repo_root=tmp_path / "second"):
            with pytest.raises(RuntimeError, match="GPU 1 .*reserved"):
                with hw.acquire_gpu_run_lock({1}, phase="other", repo_root=tmp_path / "second"):
                    pytest.fail("Host GPU 1 is still reserved")
    with hw.acquire_gpu_run_lock({1}, phase="other", repo_root=tmp_path / "second"):
        pass


def test_default_lock_path(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert default_lock_path(tmp_path) == tmp_path / ".minorsafe.lock"
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    assert default_lock_path(tmp_path) == tmp_path / ".minorsafe.locks" / "slurm_4242.lock"


def test_slurm_job_does_not_require_an_empty_node(monkeypatch, tmp_path: Path):
    kw = dict(current_user="root", _nvidia_gpu_out=IDLE_GPU, _nvidia_apps_out="", _who_out=OTHER_USER)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert check_server_exclusivity(lock_path=default_lock_path(tmp_path), **kw).exclusive is False
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    assert check_server_exclusivity(lock_path=default_lock_path(tmp_path), **kw).exclusive is True
    busy = dict(kw, _nvidia_gpu_out="0, NVIDIA A100, 81920, 16000, 85, 65\n")
    assert check_server_exclusivity(lock_path=default_lock_path(tmp_path), **busy).exclusive is False


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_lock_left_by_a_crashed_run_on_this_host_is_replaced(tmp_path: Path):
    lock = tmp_path / ".minorsafe.lock"
    lock.write_text(json.dumps({"pid": _dead_pid(), "host": hw.socket.gethostname(), "phase": "main"}))
    with acquire_run_lock(lock_path=lock, phase="guards"):
        assert json.loads(lock.read_text())["pid"] == os.getpid()
    assert not lock.exists()


def test_lock_from_another_host_is_never_assumed_dead(tmp_path: Path):
    lock = tmp_path / ".minorsafe.lock"
    lock.write_text(json.dumps({"pid": _dead_pid(), "host": "some-other-node", "phase": "main"}))
    with pytest.raises(RuntimeError, match="some-other-node.*delete the file"):
        with acquire_run_lock(lock_path=lock):
            pass
    assert hw._read_active_lock(lock)["host"] == "some-other-node"


def test_unreadable_lock_is_respected_while_young_and_replaced_when_old(tmp_path: Path):
    lock = tmp_path / ".minorsafe.lock"
    lock.write_text("")  # another process between O_EXCL create and write
    with pytest.raises(RuntimeError, match="Another MinorSafe process"):
        with acquire_run_lock(lock_path=lock):
            pass
    old = time.time() - 120
    os.utime(lock, (old, old))
    with acquire_run_lock(lock_path=lock):
        pass
    assert not lock.exists()


def test_nested_lock_in_one_process_is_refused(tmp_path: Path):
    lock = tmp_path / ".minorsafe.lock"
    with acquire_run_lock(lock_path=lock):
        with pytest.raises(RuntimeError, match="already holds"):
            with acquire_run_lock(lock_path=lock):
                pass
        assert lock.exists()  # the failed inner attempt must not release the outer lock
    assert not lock.exists()


def test_breaking_a_stale_lock_never_deletes_a_fresh_one(tmp_path: Path):
    # B judged the lock stale, but A replaced it with a live lock before B got to remove it.
    lock = tmp_path / ".minorsafe.lock"
    stale = json.dumps({"pid": _dead_pid(), "phase": "old"})
    fresh = json.dumps({"pid": os.getppid(), "phase": "A"})
    lock.write_text(fresh)
    hw._remove_stale_lock(lock, seen=stale)
    assert lock.read_text() == fresh
    assert [p.name for p in tmp_path.iterdir()] == [".minorsafe.lock"]
    lock.write_text(stale)
    hw._remove_stale_lock(lock, seen=stale)
    assert not lock.exists()


def test_release_leaves_a_lock_that_is_no_longer_ours(tmp_path: Path):
    lock = tmp_path / ".minorsafe.lock"
    with acquire_run_lock(lock_path=lock):
        lock.write_text(json.dumps({"pid": os.getppid(), "phase": "someone else"}))
    assert lock.exists()
