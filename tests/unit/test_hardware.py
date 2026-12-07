"""Phase 1 + remote ops unit tests: GPU detection, exclusivity, locks, secret safety, preflight, and smart logger."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import minorsafe.hardware as hw
from minorsafe.hardware import (
    GPUInfo,
    acquire_run_lock,
    check_credential_safety,
    check_server_exclusivity,
    choose_profile,
    parse_nvidia_compute_apps,
    parse_nvidia_smi,
    parse_nvidia_smi_status,
    parse_who_users,
    resolve_profile_name,
    run_preflight_checks,
    visible_gpu_indices,
)
from minorsafe.telemetry.logger import SmartRunLogger
from minorsafe.utils import write_json

pytestmark = pytest.mark.unit


def test_parse_nvidia_smi_output():
    sample = "0, NVIDIA A100-SXM4-80GB, 81920\n1, NVIDIA A100-SXM4-80GB, 81920\nbad_line_ignored\n"
    gpus = parse_nvidia_smi(sample)
    assert len(gpus) == 2
    assert gpus[0].index == 0
    assert gpus[0].name == "NVIDIA A100-SXM4-80GB"
    assert gpus[0].memory_total_mb == 81920


def test_choose_profile_across_vram_tiers():
    assert choose_profile([]) == "cpu_debug"
    assert choose_profile([GPUInfo(0, "GTX 1650", 4096)]) == "cpu_debug"
    assert choose_profile([GPUInfo(0, "RTX 4090", 24564)]) == "gpu_24gb"
    assert choose_profile([GPUInfo(0, "NVIDIA L40S", 46068)]) == "gpu_48gb"
    assert choose_profile([GPUInfo(0, "NVIDIA H100", 81559)]) == "gpu_80gb"
    assert (
        choose_profile([GPUInfo(0, "NVIDIA A100", 81920), GPUInfo(1, "NVIDIA A100", 81920)])
        == "multi_gpu_80gb"
    )


def test_resolve_profile_name_explicit():
    assert resolve_profile_name("cpu_debug") == "cpu_debug"
    assert resolve_profile_name("gpu_24gb") == "gpu_24gb"


def test_parse_nvidia_status_compute_apps_and_who():
    gpu_out = "0, NVIDIA A100-SXM4-80GB, 81920, 12, 0, 34\n1, NVIDIA A100-SXM4-80GB, 81920, 24000, 95, 68\n"
    statuses = parse_nvidia_smi_status(gpu_out)
    assert len(statuses) == 2
    assert statuses[0].memory_used_mb == 12
    assert statuses[1].utilization_pct == 95
    assert statuses[1].temperature_c == 68

    apps_out = "111, python3, 12000\n222, vllm, 24000\n"
    apps = parse_nvidia_compute_apps(apps_out, ignore_pids={111})
    assert len(apps) == 1
    assert apps[0]["pid"] == 222
    assert apps[0]["used_memory_mb"] == 24000

    who_out = (
        "root     pts/0        2026-11-19 10:00 (10.0.0.5)\n"
        "alice    pts/1        2026-11-19 10:05 (10.0.0.8)\n"
        "shubhranshu seat0     2026-10-21 15:56 (login screen)\n"
        "shubhranshu :1        2026-10-21 15:56 (:1)\n"
    )
    assert parse_who_users(who_out, current_user="root") == ["alice"]
    assert parse_who_users(who_out, current_user="alice") == ["root"]
    assert parse_who_users(who_out, current_user="root", ignore_idle_display=False) == [
        "alice",
        "shubhranshu",
    ]


def test_parse_nvidia_gb10_unified_memory_na(monkeypatch):
    gb10_basic = "0, NVIDIA GB10, [N/A]\n"
    gpus_local = parse_nvidia_smi(gb10_basic)
    assert len(gpus_local) == 1
    assert gpus_local[0].index == 0
    assert gpus_local[0].name == "NVIDIA GB10"
    assert gpus_local[0].memory_total_mb > 0

    monkeypatch.setattr("minorsafe.hardware._unified_system_memory_mb", lambda: 122880)
    gpus = parse_nvidia_smi(gb10_basic)
    assert choose_profile(gpus) == "gpu_80gb"

    gb10_status = "0, NVIDIA GB10, [N/A], [N/A], 0 %, 32\n"
    statuses = parse_nvidia_smi_status(gb10_status)
    assert len(statuses) == 1
    assert statuses[0].name == "NVIDIA GB10"
    assert statuses[0].memory_total_mb == 122880
    assert statuses[0].memory_used_mb == 0
    assert statuses[0].utilization_pct == 0
    assert statuses[0].temperature_c == 32


def test_check_server_exclusivity_cases(tmp_path: Path):
    lock_file = tmp_path / ".minorsafe.lock"
    idle_gpu = "0, NVIDIA A100, 81920, 4, 0, 32\n"
    busy_gpu = "0, NVIDIA A100, 81920, 16000, 85, 65\n"
    who_clean = "root pts/0 2026-11-19 10:00\n"
    who_other = "root pts/0 2026-11-19 10:00\nbob pts/1 2026-11-19 10:02\n"

    # 1. Idle GPU, no compute apps, no other users, no lock -> exclusive
    rep_ok = check_server_exclusivity(
        current_user="root",
        lock_path=lock_file,
        _nvidia_gpu_out=idle_gpu,
        _nvidia_apps_out="",
        _who_out=who_clean,
    )
    assert rep_ok.exclusive is True
    assert rep_ok.reasons == []

    # 2. Another user logged in
    rep_user = check_server_exclusivity(
        current_user="root",
        lock_path=lock_file,
        _nvidia_gpu_out=idle_gpu,
        _nvidia_apps_out="",
        _who_out=who_other,
    )
    assert rep_user.exclusive is False
    assert rep_user.other_logged_in_users == ["bob"]

    # 3. Foreign GPU compute process
    rep_proc = check_server_exclusivity(
        current_user="root",
        lock_path=lock_file,
        _nvidia_gpu_out=idle_gpu,
        _nvidia_apps_out="999999, python, 8192\n",
        _who_out=who_clean,
    )
    assert rep_proc.exclusive is False
    assert len(rep_proc.gpu_processes) == 1

    # 4. High GPU memory / utilization
    rep_busy = check_server_exclusivity(
        current_user="root",
        lock_path=lock_file,
        _nvidia_gpu_out=busy_gpu,
        _nvidia_apps_out="",
        _who_out=who_clean,
    )
    assert rep_busy.exclusive is False
    assert len(rep_busy.gpu_busy_devices) == 1

    # 5. Active lock held by another live PID
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        write_json(lock_file, {"pid": proc.pid, "phase": "main"})
        rep_lock = check_server_exclusivity(
            current_user="root",
            lock_path=lock_file,
            _nvidia_gpu_out=idle_gpu,
            _nvidia_apps_out="",
            _who_out=who_clean,
        )
        assert rep_lock.exclusive is False
        assert rep_lock.active_lock is not None
        assert rep_lock.active_lock["pid"] == proc.pid
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_acquire_run_lock_lifecycle_and_conflict(tmp_path: Path):
    lock_file = tmp_path / ".minorsafe.lock"
    with acquire_run_lock(lock_path=lock_file, phase="unit_test") as path:
        assert path.exists()
    assert not lock_file.exists()

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        write_json(lock_file, {"pid": proc.pid, "phase": "other_run"})
        with pytest.raises(RuntimeError, match="Another MinorSafe process holds"):
            with acquire_run_lock(lock_path=lock_file, phase="blocked"):
                pass
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_check_credential_safety_and_permissions(tmp_path: Path):
    # Real repo must ignore .remote.env and never track it
    real_cred = check_credential_safety()
    assert real_cred["ok"] is True
    assert real_cred["gitignored"] is True
    assert real_cred["tracked"] is False

    # Temp dir: auto-tighten loose permissions on .remote.env to 0600
    (tmp_path / ".gitignore").write_text(".remote.env\n", encoding="utf-8")
    env_p = tmp_path / ".remote.env"
    env_p.write_text('REMOTE_HOST="10.0.0.1"\n', encoding="utf-8")
    env_p.chmod(0o644)

    res = check_credential_safety(repo_root=tmp_path)
    assert res["ok"] is True
    assert res["env_exists"] is True
    assert res["mode_octal"] == "0o600"
    assert res["warnings"], "Expected permission-tightening warning"


def test_run_preflight_checks_cpu_debug():
    rep = run_preflight_checks("cpu_debug", require_exclusive=False)
    assert rep["ok"] is True
    assert rep["profile"] == "cpu_debug"
    assert "torch" in rep["packages"]
    assert rep["disk"]["repo_free_gb"] > 0
    assert rep["credential_safety"]["ok"] is True
    assert "exclusive" in rep["exclusivity"]


@pytest.mark.parametrize("mask", ["1", "GPU-card1"])
def test_lab1_preflight_checks_the_effective_gpu(tmp_path, monkeypatch, mask):
    statuses = [
        hw.GPUStatus(0, "Other worker's GPU", 24 * 1024, 8000, 70),
        hw.GPUStatus(1, "Assigned GPU", 48 * 1024, 10, 0),
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(hw, "detect_gpu_status", lambda: statuses)
    monkeypatch.setattr(hw, "_gpu_uuid_map", lambda: {"GPU-card0": 0, "GPU-card1": 1})
    monkeypatch.setattr(hw, "estimated_downloads_gb", lambda specs: (0, []))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    which = hw.shutil.which
    monkeypatch.setattr(hw.shutil, "which", lambda name: name if name == "nvidia-smi" else which(name))
    monkeypatch.setattr(hw.subprocess, "check_output", lambda *a, **k: "GPU-card0, 999, python, 8000\n")
    (tmp_path / ".gitignore").write_text(".remote.env\n")
    lock_dir = tmp_path / ".minorsafe.locks"
    lock_dir.mkdir()
    write_json(lock_dir / "gpu_0.lock", {"pid": os.getppid(), "phase": "other_worker"})

    report = run_preflight_checks("gpu_lab1", repo_root=tmp_path, min_free_disk_gb=0)
    assert report["ok"], report["errors"]
    assert [gpu["index"] for gpu in report["gpus"]] == [1]
    assert report["exclusivity"]["exclusive"]

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    report = run_preflight_checks("gpu_lab1", repo_root=tmp_path, min_free_disk_gb=0)
    assert [gpu["index"] for gpu in report["gpus"]] == [0]
    assert not report["ok"]
    assert report["exclusivity"]["active_lock"]["phase"] == "other_worker"
    assert report["exclusivity"]["gpu_processes"][0]["pid"] == 999


def test_smart_run_logger_writes_events_and_live_status(tmp_path: Path):
    slogger = SmartRunLogger(experiment="unit_exp", profile="cpu_debug", total_runs=2, log_dir=tmp_path)
    slogger.start_experiment(total_examples_per_run=4, seeds=[0])
    slogger.start_run(
        run_idx=1,
        run_id="m0a__tiny__fp32__abc",
        method="m0a_raw",
        model="tiny_llama",
        quant="fp32",
        setup_wall_s=0.1,
        setup_tokens=0,
    )
    slogger.log_batch(
        run_idx=1,
        run_id="m0a__tiny__fp32__abc",
        seed=0,
        batch_done=2,
        total_todo=4,
        batch_e2e_ms=12.5,
        decode_tok_per_s=40.0,
        peak_vram_mb=float("nan"),
        energy_j=float("nan"),
    )
    slogger.finish_run(run_idx=1, run_id="m0a__tiny__fp32__abc", n_rows=4, success_mean=0.75)
    slogger.finish_experiment(completed_runs=1)

    events = [json.loads(ln) for ln in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == [
        "experiment_start",
        "run_start",
        "batch_done",
        "run_done",
        "experiment_done",
    ]
    assert events[2]["peak_vram_mb"] is None
    live = json.loads((tmp_path / "live_status.json").read_text(encoding="utf-8"))
    assert live["state"] == "completed"
    assert live["experiment"] == "unit_exp"
    assert json.loads(slogger.job_status_path.read_text(encoding="utf-8"))["state"] == "completed"


def test_smart_run_logger_gives_concurrent_jobs_distinct_status_files(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    s1 = SmartRunLogger(experiment="exp_a", profile="cpu_debug", total_runs=1, log_dir=tmp_path)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    s2 = SmartRunLogger(experiment="exp_a", profile="cpu_debug", total_runs=1, log_dir=tmp_path)

    s1.start_experiment(total_examples_per_run=2, seeds=[0])
    s2.start_experiment(total_examples_per_run=2, seeds=[0])
    s2.finish_experiment(completed_runs=1)

    assert s1.job_status_path != s2.job_status_path
    assert json.loads(s1.job_status_path.read_text(encoding="utf-8"))["state"] == "running"
    assert json.loads(s2.job_status_path.read_text(encoding="utf-8"))["state"] == "completed"


def test_smart_run_logger_records_failure_and_traceback(tmp_path: Path):
    slogger = SmartRunLogger(experiment="unit_fail", profile="cpu_debug", total_runs=2, log_dir=tmp_path)
    slogger.start_experiment(total_examples_per_run=4, seeds=[0])
    slogger.start_run(
        run_idx=1,
        run_id="m0a__tiny__fp32__abc",
        method="m0a_raw",
        model="tiny_llama",
        quant="fp32",
        setup_wall_s=0.1,
        setup_tokens=0,
    )
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        slogger.fail_experiment(exc, completed_runs=1)

    events = [json.loads(ln) for ln in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "experiment_failed"
    assert events[-1]["error_type"] == "RuntimeError"
    assert events[-1]["error_message"] == "boom"
    assert events[-1]["completed_runs"] == 1
    assert "RuntimeError: boom" in events[-1]["traceback"]

    live = json.loads((tmp_path / "live_status.json").read_text(encoding="utf-8"))
    assert live["state"] == "failed"
    assert live["error_type"] == "RuntimeError"
    assert live["error_message"] == "boom"

    last_err = tmp_path / "last_error.txt"
    assert last_err.exists()
    assert "RuntimeError: boom" in last_err.read_text(encoding="utf-8")


def test_shared_host_gpu_pinning_and_desktop_process_filter(tmp_path: Path):
    from minorsafe.config import load_hardware

    lab1 = load_hardware("gpu_lab1")
    assert lab1.cuda_visible_devices == "0"
    assert lab1.shared_host is True
    assert lab1.teacher == "mistral_small_24b_awq"
    assert visible_gpu_indices("0") == {0}

    # Desktop compositor daemons on GPU 0 are ignored; foreign GPU 1 load is ignored when gpu_indices={0}.
    apps = parse_nvidia_compute_apps(
        "242603, /usr/libexec/gnome-remote-desktop-daemon, 430\n242493, /usr/lib/xorg/Xorg, 240\n"
    )
    assert apps == []

    dual_gpu_out = (
        "0, NVIDIA RTX 6000 Ada Generation, 49140, 676, 0, 32\n"
        "1, NVIDIA RTX 6000 Ada Generation, 49140, 40000, 99, 78\n"
    )
    rep = check_server_exclusivity(
        current_user="vitaly",
        max_idle_mem_mb=1024,
        lock_path=tmp_path / ".minorsafe.lock",
        gpu_indices={0},
        shared_host=True,
        _nvidia_gpu_out=dual_gpu_out,
        _nvidia_apps_out="",
        _who_out="shubhranshu pts/1 2026-11-20 14:03\n",
    )
    assert rep.exclusive is True

    # Real busy load on our own pinned GPU 0 must still fail exclusivity even on shared_host.
    busy_gpu0 = (
        "0, NVIDIA RTX 6000 Ada Generation, 49140, 22000, 95, 70\n"
        "1, NVIDIA RTX 6000 Ada Generation, 49140, 18, 0, 32\n"
    )
    rep_busy0 = check_server_exclusivity(
        current_user="vitaly",
        max_idle_mem_mb=1024,
        lock_path=tmp_path / ".minorsafe.lock",
        gpu_indices={0},
        shared_host=True,
        _nvidia_gpu_out=busy_gpu0,
        _nvidia_apps_out="",
    )
    assert rep_busy0.exclusive is False


def test_preflight_checks_every_cache_mount_and_counts_downloads(monkeypatch, tmp_path: Path):
    """O14: a redirected hub cache is checked, and room for uncached checkpoints is required."""
    from minorsafe.config import ModelSpec
    from minorsafe.hardware import disk_requirements, estimated_downloads_gb, hf_cache_dirs

    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "elsewhere" / "hub"))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)
    dirs = hf_cache_dirs()
    assert dirs["HF_HUB_CACHE"] == tmp_path / "elsewhere" / "hub"
    assert dirs["HF_DATASETS_CACHE"] == tmp_path / "home" / "datasets"

    big = ModelSpec(
        alias="big", hf_id="org/not-cached-70b", arch="decoder", role="generator", family="x", params_b=70
    )
    awq = ModelSpec(
        alias="q", hf_id="org/not-cached-awq", arch="decoder", role="generator", family="x", params_b=10
    )
    gb, missing = estimated_downloads_gb([big, awq, big])
    assert 130 < gb < 137 and len(missing) == 2  # 70e9 x 2 B + 10e9 x 0.6 B, duplicates counted once

    vols = disk_requirements(tmp_path, 20.0, gb)
    hub_vol = next(v for v in vols if "HF_HUB_CACHE" in v["paths"])
    assert hub_vol["need_gb"] == round(20.0 + gb, 1)
    assert all(v["need_gb"] >= 20.0 for v in vols)


def test_auto_profile_and_gpu_checks_follow_the_actual_allocation(monkeypatch):
    """O8: profile choice and device checks use the allocated GPUs, environment first, UUID masks resolved."""
    import minorsafe.hardware as hwmod
    from minorsafe.hardware import effective_gpu_indices

    two_big = [GPUInfo(0, "NVIDIA A100", 81920), GPUInfo(1, "NVIDIA A100", 81920)]
    monkeypatch.setattr(hwmod, "detect_gpus", lambda: two_big)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resolve_profile_name("auto") == "multi_gpu_80gb"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert resolve_profile_name("auto") == "gpu_80gb"  # one card allocated: no tensor-parallel profile

    umap = {"GPU-aaaa": 0, "GPU-bbbb": 1}
    assert visible_gpu_indices("GPU-bbbb", uuid_map=umap) == {1}
    assert visible_gpu_indices("GPU-aaaa,GPU-bbbb", uuid_map=umap) == {0, 1}
    assert visible_gpu_indices("GPU-zzzz", uuid_map=umap) is None  # unresolvable: not guessed
    assert visible_gpu_indices("", uuid_map=umap) == set()

    # The environment's allocation wins over the profile's pin; the pin applies only when nothing is set.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert effective_gpu_indices("0") == {1}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert effective_gpu_indices("0") == set()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert effective_gpu_indices("0") == {0}
    assert effective_gpu_indices(None) is None


def test_gpu_commands_without_their_own_lock_take_the_run_lock(tmp_path: Path, monkeypatch):
    """O4: data build, judge crosscheck and tomography refuse to start while another job holds the GPU."""
    import minorsafe.cli as cli
    import minorsafe.hardware as hwmod

    monkeypatch.setattr(hwmod, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("MINORSAFE_GPU_LOCK_DIR", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("MINORSAFE_ALLOW_BUSY", "1")  # The test exercises the lock without a CUDA host.
    lock_file = tmp_path / ".minorsafe.locks" / "gpu_1.lock"
    with cli._gpu_job_lock("gpu_lab1", "judge_crosscheck"):
        assert json.loads(lock_file.read_text())["phase"] == "judge_crosscheck"
    assert not lock_file.exists()

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        write_json(lock_file, {"pid": proc.pid, "phase": "main"})
        with pytest.raises(RuntimeError, match="GPU 1 is taken"):
            with cli._gpu_job_lock("gpu_lab1", "tomography"):
                pass
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    # CPU profiles never touch the lock.
    with cli._gpu_job_lock("cpu_debug", "data_build"):
        pass


def test_status_flags_a_running_live_status_that_stopped_updating():
    """O10: a crashed job leaves state=running behind; `status` must say it is stale, not show it as live."""
    from datetime import datetime, timedelta, timezone

    from minorsafe.cli import LIVE_STALE_AFTER_S, _stale_live_note

    now = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
    old = (now - timedelta(seconds=LIVE_STALE_AFTER_S + 600)).isoformat(timespec="seconds")
    fresh = (now - timedelta(seconds=60)).isoformat(timespec="seconds")
    assert "STALE" in _stale_live_note({"state": "running", "updated_at": old}, now=now)
    assert _stale_live_note({"state": "running", "updated_at": fresh}, now=now) is None
    assert _stale_live_note({"state": "done", "updated_at": old}, now=now) is None
    assert _stale_live_note({"state": "running", "updated_at": "garbage"}, now=now) is None


def test_evict_hf_page_cache_and_maybe_evict_uma(tmp_path: Path, monkeypatch):
    sub = tmp_path / "hub" / "model"
    sub.mkdir(parents=True)
    f1 = sub / "weights.safetensors"
    f2 = sub / "config.json"
    f1.write_bytes(b"weights")
    f2.write_text("{}", encoding="utf-8")

    called: list[int] = []

    def _fake_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        assert offset == 0 and length == 0
        called.append(fd)

    monkeypatch.setattr(hw.os, "posix_fadvise", _fake_fadvise, raising=False)
    monkeypatch.setattr(hw.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    assert hw.evict_hf_page_cache(tmp_path / "missing") == 0
    assert hw.evict_hf_page_cache(tmp_path) == 2
    assert len(called) == 2

    # Error on one file must be skipped cleanly rather than aborting eviction
    def _flaky_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        if len(called) == 2:
            called.append(-1)
            raise OSError("busy")
        called.append(fd)

    monkeypatch.setattr(hw.os, "posix_fadvise", _flaky_fadvise, raising=False)
    assert hw.evict_hf_page_cache(tmp_path) == 1

    # maybe_evict_uma_page_cache honors MINORSAFE_EVICT_HF_CACHE=1 without initializing CUDA
    called.clear()
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("MINORSAFE_EVICT_HF_CACHE", "1")
    assert hw.maybe_evict_uma_page_cache() == 2

    # When env flag is off on a non-GB10 host (or uninitialized CUDA), no files are evicted
    called.clear()
    monkeypatch.delenv("MINORSAFE_EVICT_HF_CACHE", raising=False)
    assert hw.maybe_evict_uma_page_cache() == 0
