"""O2: remote.sh only syncs into, stops and resets a dedicated, marked project folder.

The helpers in scripts/remote_lib.sh run unchanged on the remote host, so they are exercised here against
temporary folders and real (harmless) processes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LIB = REPO / "scripts" / "remote_lib.sh"
REMOTE_SH = REPO / "scripts" / "remote.sh"
LINUX_PROC = sys.platform.startswith("linux") and Path("/proc/self/cwd").exists() and shutil.which("pgrep")

pytestmark = pytest.mark.unit


def _wait_until(pred, *, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for test synchronization condition")
        time.sleep(0.02)


def lib(cmd: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f"source {LIB}\n{cmd}"],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=60,
    )


@pytest.mark.parametrize(
    ("path", "ok"),
    [
        ("/home/tester/profanity_research", True),
        ("/home/tester/profanity_research/", True),
        ("/data/minorsafe", True),
        ("/", False),
        ("/home", False),
        ("/data", False),
        ("/home/tester", False),  # the home directory itself
        ("/home/tester/", False),
        ("relative/dir", False),
        ("~/profanity_research", False),
        ("/home/tester/../other", False),
        ("/home//tester/x", False),
        ("/home/tester/it's", False),
        ("/home/tester/a b", False),
    ],
)
def test_remote_dir_paths_must_be_dedicated_folders(path: str, ok: bool):
    r = lib(f"ms_check_dir_path {path!r} /home/tester")
    assert (r.returncode == 0) is ok, r.stderr


def test_project_guard_adopts_only_new_empty_or_minorsafe_folders(tmp_path: Path):
    marker = ".minorsafe_project"
    new = tmp_path / "new" / "proj"
    assert lib(f"ms_project_guard '{new}' adopt").returncode == 0
    assert (new / marker).is_file()

    empty = tmp_path / "empty"
    empty.mkdir()
    assert lib(f"ms_project_guard '{empty}' adopt").returncode == 0 and (empty / marker).is_file()

    checkout = tmp_path / "checkout"
    (checkout / "src" / "minorsafe").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text('[project]\nname = "minorsafe"\n')
    r = lib(f"ms_project_guard '{checkout}' adopt")
    assert r.returncode == 0 and (checkout / marker).is_file() and "Adopting" in r.stderr

    home_like = tmp_path / "home"
    home_like.mkdir()
    (home_like / ".bashrc").write_text("# user file\n")
    r = lib(f"ms_project_guard '{home_like}' adopt")
    assert r.returncode == 3 and not (home_like / marker).exists() and "refusing" in r.stderr

    # Destructive commands never create the marker.
    bare = tmp_path / "bare"
    bare.mkdir()
    assert lib(f"ms_project_guard '{bare}' require").returncode == 3
    assert not (bare / marker).exists()
    assert lib(f"ms_project_guard '{new}' require").returncode == 0


def _fake_job(cwd: Path) -> subprocess.Popen:
    """A process whose command line matches the MinorSafe pattern (`bash run_phase.sh`)."""
    script = cwd / "run_phase.sh"
    script.write_text("while true; do sleep 0.2; done\n")
    return subprocess.Popen(["bash", "run_phase.sh"], cwd=cwd)


@pytest.mark.skipif(not LINUX_PROC, reason="needs /proc and pgrep")
def test_stop_only_touches_processes_inside_the_project(tmp_path: Path):
    proj, other = tmp_path / "proj", tmp_path / "other"
    (proj / "results" / "logs").mkdir(parents=True)
    other.mkdir()
    (proj / ".minorsafe.lock").write_text("1")
    mine, theirs = _fake_job(proj), _fake_job(other)
    try:
        _wait_until(
            lambda: (
                str(mine.pid) in lib(f"ms_project_pids '{proj}'").stdout.split()
                and str(theirs.pid) in lib(f"ms_project_pids '{other}'").stdout.split()
            )
        )
        pids = lib(f"ms_project_pids '{proj}'").stdout.split()
        assert str(mine.pid) in pids and str(theirs.pid) not in pids

        r = lib(f"set +e\nms_stop '{proj}'", MS_STOP_GRACE="0.3")
        assert r.returncode == 0, r.stderr
        assert mine.wait(timeout=5) is not None
        assert theirs.poll() is None, "a run in another folder was stopped"
        assert not (proj / ".minorsafe.lock").exists()
    finally:
        for p in (mine, theirs):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)


@pytest.mark.skipif(not LINUX_PROC, reason="needs /proc and pgrep")
def test_duplicate_detached_launch_is_refused_not_killed(tmp_path: Path):
    proj, other = tmp_path / "proj", tmp_path / "other"
    (proj / "results" / "logs").mkdir(parents=True)
    other.mkdir()
    pidfile = proj / "results" / "logs" / "minorsafe_data.launch.pid"
    check = f"set -euo pipefail\nms_check_not_running '{proj}' minorsafe_data\necho free"
    assert lib(check).stdout.strip() == "free"  # no pidfile yet

    job = _fake_job(proj)
    try:
        _wait_until(lambda: str(job.pid) in lib(f"ms_project_pids '{proj}'").stdout.split())
        pidfile.write_text(f"{job.pid}\n")
        r = lib(check)
        assert r.returncode == 4 and "already running" in r.stderr
        assert job.poll() is None, "the running launch must not be killed"
    finally:
        job.kill()
        job.wait(timeout=5)
    assert lib(check).stdout.strip() == "free"  # stale pidfile

    stranger = _fake_job(other)  # live PID, but not running in this project
    try:
        _wait_until(lambda: str(stranger.pid) in lib(f"ms_project_pids '{other}'").stdout.split())
        pidfile.write_text(f"{stranger.pid}\n")
        assert lib(check).stdout.strip() == "free"
    finally:
        stranger.kill()
        stranger.wait(timeout=5)


def _remote_sh(
    tmp_path: Path,
    *args: str,
    remote_dir: str | None = None,
    file_lines: tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env_file = tmp_path / "fake.remote.env"
    lines = ["REMOTE_HOST=host.invalid", "REMOTE_USER=tester", "REMOTE_HOME=/home/tester", *file_lines]
    if remote_dir is not None:
        lines.append(f"REMOTE_DIR={remote_dir}")
    env_file.write_text("\n".join(lines) + "\n")
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "REMOTE_ENV_FILE": str(env_file),
        "DRY_RUN": "1",
        **(extra_env or {}),
    }
    return subprocess.run(
        ["bash", str(REMOTE_SH), *args], capture_output=True, text=True, env=env, cwd=REPO, timeout=60
    )


def test_remote_sh_sync_guards_the_folder_and_keeps_the_marker(tmp_path: Path):
    r = _remote_sh(tmp_path, "sync")
    assert r.returncode == 0, r.stderr
    assert "project-folder guard (adopt) on /home/tester/profanity_research" in r.stdout
    assert "--exclude=/.minorsafe_project" in r.stdout and "--delete" in r.stdout
    assert "source stamp .minorsafe_source.json" in r.stdout  # D7: the remote copy has no .git

    for bad in ("/", "/home/tester", "/home"):
        r = _remote_sh(tmp_path, "sync", remote_dir=bad)
        assert r.returncode == 1 and "REMOTE_DIR" in r.stderr and "rsync" not in r.stdout


def test_command_line_run_settings_override_the_env_file(tmp_path: Path):
    """`REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run ...` must reach the remote even when .remote.env says 1."""
    pinned = ('REQUIRE_EXCLUSIVE="1"',)
    r = _remote_sh(tmp_path, "run", "data", "gpu_lab1", "--detach", file_lines=pinned)
    assert r.returncode == 0, r.stderr
    assert "MINORSAFE_ALLOW_BUSY=1" not in r.stdout

    r = _remote_sh(
        tmp_path,
        "run",
        "data",
        "gpu_lab1",
        "--detach",
        file_lines=pinned,
        extra_env={"REQUIRE_EXCLUSIVE": "0"},
    )
    assert r.returncode == 0, r.stderr
    assert "MINORSAFE_ALLOW_BUSY=1" in r.stdout
    assert "REQUIRE_EXCLUSIVE=0 from the command line" in r.stderr

    # A second checkout beside the main one (M-D 5): REMOTE_DIR and the comparison settings win over the file,
    # and the folder guards still apply to the override.
    r = _remote_sh(
        tmp_path,
        "sync",
        remote_dir="/home/tester/profanity_research",
        extra_env={"REMOTE_DIR": "/home/tester/profanity_research_v3", "COMPARISON_TAG": "v3"},
    )
    assert r.returncode == 0, r.stderr
    assert "tester@host.invalid:/home/tester/profanity_research_v3/" in r.stdout
    assert "COMPARISON_TAG=v3 from the command line" in r.stderr
    r = _remote_sh(tmp_path, "sync", extra_env={"REMOTE_DIR": "/home/tester"})
    assert r.returncode == 1 and "REMOTE_DIR" in r.stderr and "rsync" not in r.stdout

    # Host and credentials are never taken from the caller's environment.
    r = _remote_sh(tmp_path, "sync", extra_env={"REMOTE_HOST": "elsewhere.invalid"})
    assert "tester@host.invalid" in r.stdout and "elsewhere.invalid" not in r.stdout


def test_remote_commands_never_match_their_own_process_pattern(tmp_path: Path):
    """The stop command's own shell must not look like a MinorSafe job (it carries the pattern text)."""
    pattern = re.search(r"^MS_PROC_PATTERN='([^']+)'", LIB.read_text(), re.M).group(1)
    stripped = "\n".join(line for line in LIB.read_text().splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(pattern, stripped)
    r = _remote_sh(tmp_path, "stop")
    assert r.returncode == 0, r.stderr
    assert "ms_stop" in r.stdout and not re.search(pattern, r.stdout)
    for old in ("kill-session -t '${SESSION}'", "kill-session -t 'minorsafe_autopilot'"):
        assert old not in REMOTE_SH.read_text()


@pytest.mark.skipif(not (LINUX_PROC and shutil.which("tmux")), reason="needs tmux, /proc and pgrep")
def test_tmux_sessions_are_matched_by_folder_and_never_duplicated(tmp_path: Path):
    proj, other = tmp_path / "proj", tmp_path / "other"
    for d in (proj, other):
        (d / "results" / "logs").mkdir(parents=True)
        (d / "run_phase.sh").write_text("while true; do sleep 0.2; done\n")
    tag = f"minorsafe_pytest_{os.getpid()}"
    mine, theirs = f"{tag}_a", f"{tag}_b"
    try:
        for name, d in ((mine, proj), (theirs, other)):
            subprocess.run(
                ["tmux", "new-session", "-d", "-s", name, f"cd {d} && bash run_phase.sh"], check=True
            )
        _wait_until(
            lambda: (
                mine in lib(f"ms_project_tmux_sessions '{proj}'").stdout.split()
                and theirs in lib(f"ms_project_tmux_sessions '{other}'").stdout.split()
            )
        )
        found = lib(f"ms_project_tmux_sessions '{proj}'").stdout.split()
        assert mine in found and theirs not in found
        r = lib(f"set -euo pipefail\nms_check_not_running '{proj}' {mine}")
        assert r.returncode == 4 and "already running" in r.stderr

        assert lib(f"set +e\nms_stop '{proj}'", MS_STOP_GRACE="0.3").returncode == 0
        alive = subprocess.run(["tmux", "has-session", "-t", f"={theirs}"]).returncode == 0
        gone = subprocess.run(["tmux", "has-session", "-t", f"={mine}"]).returncode != 0
        assert gone and alive, "stop must end this folder's session only"
    finally:
        for name in (mine, theirs):
            subprocess.run(["tmux", "kill-session", "-t", f"={name}"], capture_output=True)


def test_reset_keeps_the_frozen_corpus_unless_asked_to_wipe_it(tmp_path: Path):
    """The corpus is frozen: a plain reset must never delete data/processed (or the shared artifact store)."""
    for args in (("reset",), ("reset", "--keep-data")):
        r = _remote_sh(tmp_path, *args)
        assert r.returncode == 0, r.stderr
        assert "results/runs" in r.stdout
        assert "data/processed" not in r.stdout.replace("Kept data/processed", "")
        assert "results/artifacts" not in r.stdout

    r = _remote_sh(tmp_path, "reset", "--wipe-data")
    assert r.returncode == 0, r.stderr
    assert "rm -rf" in r.stdout and "/data/processed" in r.stdout and "--wipe-data: deleted" in r.stdout
    assert _remote_sh(tmp_path, "reset", "--bogus").returncode == 1


def test_pull_data_copies_the_remote_corpus_locally(tmp_path: Path):
    r = _remote_sh(tmp_path, "pull-data")
    assert r.returncode == 0, r.stderr
    assert "rsync" in r.stdout and "/home/tester/profanity_research/data/processed/" in r.stdout
    assert "--delete" not in r.stdout


def test_remote_download_stages_the_token_and_rejects_unsafe_aliases():
    import os
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src = (root / "scripts" / "remote.sh").read_text()
    block = src[src.index("    download)") : src.index(";;", src.index("    download)"))]
    assert "stage_remote_hf_token" in block and "--only" in block
    res = subprocess.run(
        ["bash", str(root / "scripts" / "remote.sh"), "download", "gpu_lab1", "gemma3_4b;rm -rf ~"],
        capture_output=True,
        text=True,
        env={**os.environ, "DRY_RUN": "1"},
    )
    assert res.returncode == 2 and "Usage" in res.stderr


@pytest.mark.skipif(not shutil.which("rsync"), reason="needs rsync")
def test_sync_never_sends_worktree_links_or_its_git_file(tmp_path: Path):
    # A git worktree may link .venv, data and results to the main checkout. The sync must leave the remote's own
    # folders alone instead of deleting them to copy the links across.
    r = _remote_sh(tmp_path, "sync")
    excludes = re.findall(r"(--exclude=\S+)", r.stdout)
    assert excludes

    local, remote, shared = tmp_path / "local", tmp_path / "remote", tmp_path / "shared"
    for name in (".venv", "data", "results", ".uv", ".cache", "models_cache"):
        (shared / name).mkdir(parents=True)
        (remote / name / "keep").mkdir(parents=True)
        (remote / name / "keep" / "file").write_text("remote")
    local.mkdir()
    for name in (".venv", "data", "results"):
        (local / name).symlink_to(shared / name)
    (local / "code.py").write_text("x = 1\n")
    (local / ".git").write_text("gitdir: /elsewhere/.git/worktrees/x\n")  # a git worktree's .git is a file

    subprocess.run(["rsync", "-a", "--delete", *excludes, f"{local}/", f"{remote}/"], check=True)

    for name in (".venv", "data", "results", ".uv", ".cache", "models_cache"):
        assert not (remote / name).is_symlink(), name
        assert (remote / name / "keep" / "file").read_text() == "remote", name
    assert (remote / "code.py").exists()
    assert not (remote / ".git").exists()


def test_every_script_remote_sh_launches_is_in_the_repo(tmp_path: Path):
    """remote.sh runs scripts from the synced checkout; a launcher for a removed script would fail on the server."""
    text = REMOTE_SH.read_text()
    launched = set(re.findall(r"\b(?:bash|python)\s+((?:scripts|backup)/[\w/.-]+\.(?:sh|py))", text))
    launched |= set(re.findall(r"test -f ((?:scripts|backup)/[\w/.-]+\.(?:sh|py))", text))
    assert {"scripts/run_comparison.sh", "scripts/run_phase.sh", "scripts/run_all_tests.sh"} <= launched
    assert sorted(p for p in launched if not (REPO / p).is_file()) == []
    assert "backup/" not in text


def test_the_removed_legacy_autopilot_is_an_unknown_subcommand(tmp_path: Path):
    """The v1-v2 autopilot launched backup/scripts/run_autopilot.sh, removed with backup/ on 11 Dec 2026."""
    r = _remote_sh(tmp_path, "autopilot", "gpu_lab1", remote_dir="/home/tester/work/profanity_research_v3")
    assert r.returncode == 1
    assert "Unknown subcommand: autopilot" in r.stderr
    assert "autopilot" not in r.stderr.split("Valid subcommands:", 1)[1]
