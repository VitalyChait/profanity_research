"""Phase 10 unit tests: shell script syntax validation, model downloader dry-run, and remote orchestrator."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from minorsafe.utils import REPO_ROOT

pytestmark = pytest.mark.unit


def test_shell_scripts_syntax_valid():
    scripts = [
        REPO_ROOT / "setup.sh",
        REPO_ROOT / "scripts" / "setup_server.sh",
        REPO_ROOT / "scripts" / "env_sandbox.sh",
        REPO_ROOT / "scripts" / "snapshot_versions.sh",
        REPO_ROOT / "scripts" / "run_phase.sh",
        REPO_ROOT / "scripts" / "run_msba.sh",
        REPO_ROOT / "scripts" / "run_comparison.sh",
        REPO_ROOT / "scripts" / "run_all_tests.sh",
        REPO_ROOT / "scripts" / "run_autopilot.sh",
        REPO_ROOT / "scripts" / "activate.sh",
        REPO_ROOT / "scripts" / "remote.sh",
        REPO_ROOT / "scripts" / "restart_remote.sh",
        REPO_ROOT / "scripts" / "install_git_hooks.sh",
        REPO_ROOT / "scripts" / "slurm" / "run_grid.sbatch",
    ]
    for s in scripts:
        assert s.exists(), f"Missing script {s}"
        res = subprocess.run(["bash", "-n", str(s)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Syntax error in {s}: {res.stderr}"


def test_download_models_dry_run():
    script = REPO_ROOT / "scripts" / "download_models.py"
    assert script.exists()
    res = subprocess.run(
        [sys.executable, str(script), "--profile", "cpu_debug", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "tiny_llama" in res.stdout


def test_remote_script_dry_run_subcommands(tmp_path: Path):
    env_file = tmp_path / ".remote.env"
    env_file.write_text(
        "\n".join(
            [
                'REMOTE_HOST="10.0.0.1"',
                'REMOTE_PORT="22"',
                'REMOTE_USER="root"',
                'REMOTE_PASSWORD="test_secret_password"',
                'REMOTE_DIR="/root/profanity_research"',
                'REMOTE_PROFILE="gpu_80gb"',
                'REQUIRE_EXCLUSIVE="1"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)

    script = REPO_ROOT / "scripts" / "remote.sh"
    base_env = {**os.environ, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file)}

    cases: list[tuple[list[str], list[str]]] = [
        (["check"], ["ssh", "root@10.0.0.1"]),
        (["setup-ssh-key"], ["authorized_keys", "root@10.0.0.1"]),
        (
            ["sync"],
            [
                "rsync",
                "--exclude=/data/",
                "--exclude=.remote.env",
                "--exclude=.secrets/",
                "root@10.0.0.1:/root/profanity_research/",
            ],
        ),
        (["setup"], ["rsync", "ssh", "setup_server.sh", "preflight"]),
        (["preflight"], ["ssh", "preflight", "gpu_80gb"]),
        (["check-gates", "gpu_lab1"], ["rsync", "ssh", "download_models.py", "--check-gates", "gpu_lab1"]),
        (["run", "main", "gpu_80gb"], ["rsync", "ssh", "run_phase.sh", "main", "gpu_80gb"]),
        (["run", "main", "gpu_80gb", "--detach"], ["rsync", "ssh", "tmux", "minorsafe_main"]),
        (["stop"], ["ssh", "tmux kill-session", ".minorsafe.lock"]),
        (["reset"], ["ssh", "tmux kill-session", "data/processed", "results/runs"]),
        (["status"], ["ssh", "minorsafe.cli status", "nvidia-smi", "latest.log"]),
        (["info"], ["ssh", "nvidia-smi", "df -h"]),
        (["test-all", "gpu_lab1"], ["rsync", "ssh", "run_all_tests.sh", "CUDA_VISIBLE_DEVICES=0"]),
        (
            ["autopilot", "gpu_lab1"],
            [
                "rsync",
                "ssh",
                "download_models.py",
                "--check-gates",
                "run_autopilot.sh",
                "CUDA_VISIBLE_DEVICES=0",
            ],
        ),
        (["logs"], ["ssh", "tail", "latest.log"]),
        (["pull"], ["rsync", "--exclude=*.safetensors", "root@10.0.0.1:/root/profanity_research/results/"]),
    ]

    for argv, expected_substrings in cases:
        res = subprocess.run(
            ["bash", str(script), *argv],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"remote.sh {argv} failed: {res.stderr}\n{res.stdout}"
        assert "test_secret_password" not in res.stdout
        assert "test_secret_password" not in res.stderr
        unescaped = res.stdout.replace("\\", "")
        if argv == ["sync"]:
            assert "--exclude=data/" not in unescaped
        for sub in expected_substrings:
            assert sub in unescaped, f"Expected {sub!r} in output for {argv}: {unescaped}"

    # Non-root REMOTE_USER derives /home/<user>/profanity_research when REMOTE_DIR is omitted.
    std_env = tmp_path / ".remote_std.env"
    std_env.write_text('REMOTE_HOST="10.0.0.1"\nREMOTE_USER="std-ai"\n', encoding="utf-8")
    std_env.chmod(0o600)
    res_std = subprocess.run(
        ["bash", str(script), "sync"],
        env={**os.environ, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(std_env)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_std.returncode == 0, res_std.stderr
    assert "std-ai@10.0.0.1:/home/std-ai/profanity_research/" in res_std.stdout


def test_remote_dual_run_no_sync_uses_the_deployed_launcher(tmp_path: Path):
    env_file = tmp_path / ".remote_no_sync.env"
    env_file.write_text('REMOTE_HOST="10.0.0.1"\nREMOTE_USER="tester"\n', encoding="utf-8")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUDA_VISIBLE_DEVICES", "REMOTE_CUDA_VISIBLE_DEVICES")
    }
    env.update(DRY_RUN="1", COMPARISON_GPUS="0,1", REMOTE_ENV_FILE=str(env_file))
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "remote.sh"), "run", "comparison_dev", "gpu_lab1", "--no-sync"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    command = result.stdout.replace("\\", "")
    assert "COMPARISON_GPUS=0,1" in command
    assert "scripts/launch_comparison.py" in command
    assert "scripts/run_comparison.sh 'dev' 'gpu_lab1'" in command
    assert "CUDA_VISIBLE_DEVICES=" not in command
    assert "rsync" not in command and ".hf_token.env" not in command


def test_remote_multihost_lab2_pull_artifacts_and_gpu_csv_fields(tmp_path: Path):
    env_file = tmp_path / ".remote_lab2.env"
    env_file.write_text(
        "\n".join(
            [
                'REMOTE_HOST="10.0.0.1"',
                'REMOTE_USER="user1"',
                'REMOTE_DIR="/home/user1/profanity_research"',
                'REMOTE_PROFILE="gpu_lab1"',
                'REMOTE_HOST_LAB2="10.0.0.2"',
                'REMOTE_PORT_LAB2="2222"',
                'REMOTE_USER_LAB2="user2"',
                'REMOTE_DIR_LAB2="/home/user2/profanity_research"',
                'REMOTE_PROFILE_LAB2="gpu_gb10"',
                'REMOTE_ARCHIVE_DIR_LAB2="/home/user2/minorsafe_archive"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)
    script = REPO_ROOT / "scripts" / "remote.sh"
    base_env = {**os.environ, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file)}

    # --host lab2 routes ssh/profile to lab2_* variables
    res_pre = subprocess.run(
        ["bash", str(script), "--host", "lab2", "preflight"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_pre.returncode == 0, res_pre.stderr + res_pre.stdout
    assert "user2@10.0.0.2" in res_pre.stdout
    assert "2222" in res_pre.stdout
    assert "gpu_gb10" in res_pre.stdout

    # pull-artifacts fetches results/artifacts/ WITHOUT excluding safetensors/pt
    res_art = subprocess.run(
        ["bash", str(script), "--host=lab2", "pull-artifacts"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_art.returncode == 0, res_art.stderr + res_art.stdout
    unesc_art = res_art.stdout.replace("\\", "")
    # Every artifact store under results/ (shared and per study root), weights included.
    assert "user2@10.0.0.2:/home/user2/profanity_research/results/" in unesc_art
    assert "--include=artifacts/***" in unesc_art and "--exclude=*" in unesc_art
    assert "--exclude=*.safetensors" not in unesc_art
    one = subprocess.run(
        ["bash", str(script), "--host=lab2", "pull-artifacts", "method_comparison_test_v2"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert one.returncode == 0, one.stderr + one.stdout
    assert "profanity_research/results/method_comparison_test_v2/artifacts/" in one.stdout.replace("\\", "")
    bad = subprocess.run(
        ["bash", str(script), "pull-artifacts", "../etc"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0

    # archive-to-lab2 targets REMOTE_ARCHIVE_DIR_LAB2 + sha256 verification
    res_arch = subprocess.run(
        ["bash", str(script), "archive-to-lab2"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_arch.returncode == 0, res_arch.stderr + res_arch.stdout
    unesc_arch = res_arch.stdout.replace("\\", "")
    assert "user2@10.0.0.2:/home/user2/minorsafe_archive/data/processed/" in unesc_arch
    # Artifact-store weights are archived; stray weights elsewhere under results/ are not.
    assert unesc_arch.index("--include=artifacts/***") < unesc_arch.index("--exclude=*.safetensors")
    assert "sha256sum" in unesc_arch

    # A2: run_phase.sh records clocks, thermal slowdown, and power draw
    run_phase = (REPO_ROOT / "scripts" / "run_phase.sh").read_text(encoding="utf-8")
    for field in (
        "clocks.current.sm",
        "clocks_throttle_reasons.hw_thermal_slowdown",
        "power.draw",
        "clocks_throttle_reasons.sw_thermal_slowdown",
        "clocks_throttle_reasons.sw_power_cap",
    ):
        assert field in run_phase


def test_root_setup_script_dry_run(tmp_path: Path):
    env_file = tmp_path / ".remote.env"
    pw = "test_root_pw_value"
    env_file.write_text(
        "\n".join(
            [
                'REMOTE_HOST="10.0.0.1"',
                'REMOTE_USER="root"',
                f'REMOTE_PASSWORD="{pw}"',
                'REMOTE_DIR="/root/profanity_research"',
                'REMOTE_PROFILE="gpu_80gb"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)

    script = REPO_ROOT / "setup.sh"
    base_env = {**os.environ, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file)}

    res_local = subprocess.run(
        ["bash", str(script), "--local"], env=base_env, capture_output=True, text=True, check=False
    )
    assert res_local.returncode == 0, res_local.stderr + res_local.stdout
    assert pw not in res_local.stdout and pw not in res_local.stderr

    res_remote = subprocess.run(
        ["bash", str(script), "--remote"], env=base_env, capture_output=True, text=True, check=False
    )
    assert res_remote.returncode == 0, res_remote.stderr + res_remote.stdout
    for expected in ("authorized_keys", "root@10.0.0.1", "setup_server.sh"):
        assert expected in res_remote.stdout
    assert pw not in res_remote.stdout and pw not in res_remote.stderr

    res_check = subprocess.run(
        ["bash", str(script), "--check"], env=base_env, capture_output=True, text=True, check=False
    )
    assert res_check.returncode == 0, res_check.stderr + res_check.stdout
    assert "preflight" in res_check.stdout
    assert pw not in res_check.stdout and pw not in res_check.stderr


def test_snapshot_versions_creates_snapshot_file(tmp_path: Path):
    script = REPO_ROOT / "scripts" / "snapshot_versions.sh"
    env = {**os.environ, "DRY_RUN": "0"}
    res = subprocess.run(
        ["bash", str(script), str(tmp_path), "unit_test"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    latest = tmp_path / "versions_snapshot_latest.txt"
    assert latest.exists()
    snaps = list(tmp_path.glob("versions_snapshot_unit_test_*.txt"))
    assert len(snaps) == 1
    body = snaps[0].read_text(encoding="utf-8")
    assert "python3:" in body
    assert "minorsafe==" in body


def test_run_autopilot_dry_run():
    script = REPO_ROOT / "scripts" / "run_autopilot.sh"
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

    script = REPO_ROOT / "scripts" / "restart_remote.sh"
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


def test_remote_script_never_puts_hf_token_in_command_line(tmp_path: Path):
    env_file = tmp_path / ".remote.env"
    secret = "hf_super_secret_token_value_123"
    env_file.write_text(
        "\n".join(
            [
                'REMOTE_HOST="10.0.0.1"',
                'REMOTE_USER="vitaly"',
                'REMOTE_PROFILE="gpu_lab1"',
                f'HF_TOKEN="{secret}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)

    script = REPO_ROOT / "scripts" / "remote.sh"
    for argv in (
        ["setup", "gpu_lab1"],
        ["check-gates", "gpu_lab1"],
        ["run", "pilot", "gpu_lab1", "--detach"],
        ["autopilot", "gpu_lab1"],
    ):
        res = subprocess.run(
            ["bash", str(script), *argv],
            env={**os.environ, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr + res.stdout
        assert secret not in res.stdout
        assert secret not in res.stderr
        # O12: a per-launch staging file, consumed once; missing means an explicit error.
        staged = re.findall(r"\.hf_token\.([0-9]+\.[0-9]+)\.env", res.stdout)
        assert staged and len(set(staged)) == 1, res.stdout
        if argv[0] in ("run", "autopilot"):
            plain = res.stdout.replace("\\", "")  # the dry run prints %q-escaped commands
            assert "staged HF_TOKEN" in plain and "exit 1" in plain


def test_hook_installer_chains_a_foreign_hook_and_works_in_worktrees(tmp_path: Path):
    """O11: an existing pre-commit hook is kept and chained; a worktree (``.git`` is a file) gets the guard."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "scripts" / "install_git_hooks.sh", repo / "scripts")
    git = ["git", "-c", "user.email=t@example.com", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q", str(repo)], check=True)
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    foreign = hooks / "pre-commit"
    foreign.write_text("#!/usr/bin/env bash\necho foreign-hook-ran\n")
    foreign.chmod(0o755)

    def run(cwd: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(cwd / "scripts" / "install_git_hooks.sh")],
            capture_output=True,
            text=True,
            check=True,
        )

    run(repo)
    assert "minorsafe-secret-guard" in foreign.read_text()
    assert "foreign-hook-ran" in (hooks / "pre-commit.local").read_text()
    run(repo)  # idempotent: the guard is replaced, the chained hook untouched
    assert (hooks / "pre-commit.local").read_text().count("foreign-hook-ran") == 1

    (repo / "f.txt").write_text("x\n")
    subprocess.run([*git, "-C", str(repo), "add", "f.txt", "scripts"], check=True)
    commit = subprocess.run([*git, "-C", str(repo), "commit", "-qm", "c"], capture_output=True, text=True)
    assert commit.returncode == 0 and "foreign-hook-ran" in commit.stdout + commit.stderr

    wt = tmp_path / "wt"
    subprocess.run([*git, "-C", str(repo), "worktree", "add", "-q", str(wt)], check=True)
    assert (wt / ".git").is_file()
    assert "skipping" not in run(wt).stdout


def test_autopilot_refuses_a_second_instance_while_the_lock_is_held(tmp_path: Path):
    """O4: the single-instance claim is an flock, so a second launch fails before it touches anything."""
    if shutil.which("flock") is None:
        pytest.skip("flock not installed")
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO_ROOT / "scripts" / "run_autopilot.sh", tmp_path / "scripts")
    log_dir = tmp_path / "results" / "logs"
    log_dir.mkdir(parents=True)
    (log_dir / "autopilot.pid").write_text("424242\n")
    holder = subprocess.Popen(["flock", str(log_dir / "autopilot.lock"), "sleep", "30"])
    try:
        for _ in range(50):  # wait until the holder owns the lock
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
    assert not list(log_dir.glob("autopilot_2*.log"))  # stopped before creating its log


def test_lab1_to_lab2_copies_server_to_server_and_verifies(tmp_path: Path):
    """O15: lab1 -> lab2 copies go straight between the servers with a forwarded key and a checksum pass."""
    env_file = tmp_path / ".remote.env"
    env_file.write_text(
        "\n".join(
            [
                'REMOTE_HOST="10.0.0.1"',
                'REMOTE_USER="alice"',
                'REMOTE_SSH_KEY="/tmp/nonexistent_key"',
                'REMOTE_DIR="/home/alice/profanity_research"',
                'REMOTE_HOST_LAB2="10.0.0.2"',
                'REMOTE_USER_LAB2="bob"',
                'REMOTE_ARCHIVE_DIR_LAB2="/home/bob/minorsafe_archive"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)
    script = REPO_ROOT / "scripts" / "remote.sh"
    env = {**os.environ, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file)}

    def run(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(script), *argv], env=env, capture_output=True, text=True)

    res = run("lab1-to-lab2", ".cache/huggingface/hub/models--Org--M")
    assert res.returncode == 0, res.stderr
    out = res.stdout.replace("\\", "")
    assert "ForwardAgent=yes" in out and "alice@10.0.0.1" in out
    assert "${HOME}/.cache/huggingface/hub/models--Org--M" in out
    assert "bob@10.0.0.2:/home/bob/minorsafe_archive/lab1_home/.cache/huggingface/hub/" in out
    assert "--checksum --dry-run --itemize-changes" in out and "BatchMode=yes" in out

    back = run("lab1-to-lab2", "--restore", "results/old_root")
    assert back.returncode == 0, back.stderr
    plain = back.stdout.replace("\\", "")
    assert "bob@10.0.0.2:/home/bob/minorsafe_archive/lab1_home/results/old_root" in plain
    assert "${HOME}/results/" in plain

    for bad in ("../etc", "/etc/passwd", "a/../../b", "x y"):
        r = run("lab1-to-lab2", bad)
        assert r.returncode == 1 and "relative path under the lab1 home" in r.stderr, bad
    assert run("--host", "lab2", "lab1-to-lab2", "x").returncode == 1


def test_download_models_only_selects_named_aliases(capsys):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import download_models

    argv = sys.argv
    try:
        sys.argv = ["download_models.py", "--profile", "gpu_lab1", "--only", "gemma3_4b", "--dry-run"]
        assert download_models.main() == 0
        out = capsys.readouterr().out
        assert "requires 1 model(s)" in out and "google/gemma-3-4b-it" in out and "dataset" not in out
        sys.argv = ["download_models.py", "--profile", "gpu_lab1", "--only", "not_a_model", "--dry-run"]
        assert download_models.main() == 2
    finally:
        sys.argv = argv
