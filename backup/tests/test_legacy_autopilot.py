"""Archived legacy autopilot & restart_remote unit tests moved out of tests/unit/."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from minorsafe.utils import REPO_ROOT, write_json

BACKUP_SCRIPTS = REPO_ROOT / "backup" / "scripts"


def test_run_autopilot_dry_run():
    script = BACKUP_SCRIPTS / "run_autopilot.sh"
    res = subprocess.run(
        ["bash", str(script), "gpu_lab1", "--skip-quant"],
        env={**os.environ, "DRY_RUN": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    for expected in (
        "scripts/run_all_tests.sh gpu_lab1",
        "scripts/download_models.py --profile gpu_lab1 --check-gates",
        "scripts/run_phase.sh data gpu_lab1",
        "scripts/run_phase.sh pilot gpu_lab1",
        "scripts/run_msba.sh gpu_lab1 --skip-quant",
    ):
        assert expected in res.stdout, f"Missing {expected!r} in:\n{res.stdout}"


def test_restart_remote_dry_run(tmp_path: Path):
    env_file = tmp_path / ".remote.env"
    env_file.write_text('REMOTE_HOST="10.0.0.1"\nREMOTE_USER="vitaly"\n', encoding="utf-8")
    env_file.chmod(0o600)

    script = BACKUP_SCRIPTS / "restart_remote.sh"
    res = subprocess.run(
        ["bash", str(script), "gpu_lab1"],
        env={**os.environ, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    unescaped = res.stdout.replace("\\", "")
    assert "tmux kill-session" in unescaped
    assert "data/processed" in unescaped
    assert "run_autopilot.sh 'gpu_lab1' --with-tomography" in unescaped


def test_autopilot_refuses_a_second_instance_while_the_lock_is_held(tmp_path: Path):
    """O4: the single-instance claim is an flock, so a second launch fails before it touches anything."""
    if shutil.which("flock") is None:
        pytest.skip("flock not installed")
    (tmp_path / "scripts").mkdir()
    shutil.copy(BACKUP_SCRIPTS / "run_autopilot.sh", tmp_path / "scripts")
    log_dir = tmp_path / "results" / "logs"
    log_dir.mkdir(parents=True)
    (log_dir / "autopilot.pid").write_text("424242\n")
    holder = subprocess.Popen(["flock", str(log_dir / "autopilot.lock"), "sleep", "30"])
    try:
        for _ in range(50):
            probe = subprocess.run(["flock", "-n", str(log_dir / "autopilot.lock"), "true"])
            if probe.returncode != 0:
                break
            time.sleep(0.05)
        res = subprocess.run(
            ["bash", str(tmp_path / "scripts" / "run_autopilot.sh"), "cpu_debug"],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "DRY_RUN": "0"},
        )
    finally:
        holder.kill()
        holder.wait()
    assert res.returncode == 1
    assert "Another autopilot instance is already running (PID=424242" in res.stderr
    assert not list(log_dir.glob("autopilot_2*.log"))


def _autopilot_sandbox(tmp_path: Path, status_rc: int) -> Path:
    """Copy of run_autopilot.sh with stub python / phase scripts that log their calls."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(BACKUP_SCRIPTS / "run_autopilot.sh", root / "scripts" / "run_autopilot.sh")
    calls = root / "calls.log"
    (root / "scripts" / "run_phase.sh").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "run_phase $*" >> "{calls}"\n'
        'if [[ "$1" == data ]]; then mkdir -p data/processed && '
        "touch data/processed/examples.parquet data/processed/pairs.parquet; fi\n"
    )
    (root / "scripts" / "run_msba.sh").write_text(
        f'#!/usr/bin/env bash\necho "run_msba accept=${{MINORSAFE_ACCEPT_STALE_DATA:-unset}}" >> "{calls}"\n'
    )
    py = root / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "python $*" >> "{calls}"\n'
        'if [[ "$*" == *"data status"* ]]; then echo "stale: data-building code changed"; '
        f"exit {status_rc}; fi\nexit 0\n"
    )
    py.chmod(0o755)
    return root


def _run_autopilot(root: Path, *flags: str) -> subprocess.CompletedProcess:
    env = {
        k: v for k, v in os.environ.items() if k not in ("DRY_RUN", "PYTHON", "MINORSAFE_ACCEPT_STALE_DATA")
    }
    return subprocess.run(
        [
            "bash",
            str(root / "scripts" / "run_autopilot.sh"),
            "cpu_debug",
            "--skip-tests",
            "--skip-download",
            "--skip-pilot",
            *flags,
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _with_old_results(root: Path) -> None:
    write_json(root / "results" / "runs" / "main_grid" / "abc" / "manifest.json", {"run_id": "abc"})
    (root / "data" / "processed").mkdir(parents=True)
    for name in ("examples.parquet", "pairs.parquet"):
        (root / "data" / "processed" / name).write_bytes(b"old")


def test_autopilot_stops_instead_of_mixing_old_results_with_rebuilt_data(tmp_path: Path):
    root = _autopilot_sandbox(tmp_path, status_rc=3)
    _with_old_results(root)
    res = _run_autopilot(root)
    calls = (root / "calls.log").read_text()
    assert res.returncode == 1, res.stdout + res.stderr
    assert "--rebuild-data" in res.stdout
    assert "run_phase data" not in calls and "run_msba" not in calls
    assert (root / "results" / "runs" / "main_grid" / "abc" / "manifest.json").exists()


def test_autopilot_rebuild_data_archives_old_results_then_rebuilds(tmp_path: Path):
    root = _autopilot_sandbox(tmp_path, status_rc=3)
    _with_old_results(root)
    res = _run_autopilot(root, "--rebuild-data")
    calls = (root / "calls.log").read_text()
    assert res.returncode == 0, res.stdout + res.stderr
    assert "run_phase data cpu_debug" in calls and "run_msba accept=unset" in calls
    assert not (root / "results" / "runs").exists()
    archived = list((root / "results" / "stale_archive").glob("data_*/runs/main_grid/abc/manifest.json"))
    assert len(archived) == 1


def test_autopilot_skips_a_current_dataset_and_keep_data_skips_the_check(tmp_path: Path):
    root = _autopilot_sandbox(tmp_path, status_rc=0)
    _with_old_results(root)
    res = _run_autopilot(root)
    calls = (root / "calls.log").read_text()
    assert res.returncode == 0, res.stdout + res.stderr
    assert "data status --hardware cpu_debug" in calls and "run_phase data" not in calls

    (root / "calls.log").unlink()
    res = _run_autopilot(root, "--keep-data")
    calls = (root / "calls.log").read_text()
    assert res.returncode == 0, res.stdout + res.stderr
    assert "data status" not in calls and "run_phase data" not in calls
    assert "run_msba accept=1" in calls

    res = _run_autopilot(root, "--keep-data", "--rebuild-data")
    assert res.returncode == 1 and "mutually exclusive" in res.stderr
