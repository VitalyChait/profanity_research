"""Exercise the dual launcher with simulated GPUs and real scored shards."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from minorsafe.analysis.comparison import ARM_ORDER
from minorsafe.hardware import acquire_gpu_run_lock
from minorsafe.runner import shards
from minorsafe.utils import REPO_ROOT

pytestmark = pytest.mark.unit

MODELS = ("qwen25_15b", "llama32_1b")


def _write_scored_block(root: Path, model: str) -> list[Path]:
    dirs = []
    for arm in ARM_ORDER:
        run_id = f"{arm}__{model}"
        run_dir = root / "workers" / model / "runs" / "main_grid" / run_id
        run_dir.mkdir(parents=True)
        row = dict.fromkeys(
            shards.ALWAYS_SCORED + shards.ALWAYS_PRESENT + shards.SCORED_IF_NONEMPTY + shards.JUDGE_SCORES, 0
        )
        row.update(
            run_id=run_id,
            example_id="p1",
            seed=0,
            method=arm,
            model=model,
            quant="bf16",
            text="Hello",
            tok_total=1,
            e2e_ms=1,
        )
        frame = pd.DataFrame([row])
        frame.to_parquet(run_dir / shards.RESPONSES)
        digest = shards.generation_digest(frame)
        shards.update_manifest(
            run_dir,
            run_id=run_id,
            identity={"generator": model, "method": arm, "label": None},
            data_digest="frozen",
            expected={"n": 1, "keys_digest": shards.keys_digest([("p1", 0)])},
            generation={"status": "complete", "digest": digest},
            evaluation={"status": "complete", "input_digest": digest},
        )
        dirs.append(run_dir)
    return dirs


def test_parallel_launch_keeps_worker_outputs_and_publishes_only_valid_shards(tmp_path):
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    for name in ("run_comparison.sh", "publish_comparison.py", "env_sandbox.sh"):
        shutil.copy2(REPO_ROOT / "scripts" / name, scripts_dir / name)
    shutil.copy2(REPO_ROOT / "scripts" / "launch_comparison.py", scripts_dir / "comparison_supervisor.py")
    (scripts_dir / "launch_comparison.py").write_text(
        """from pathlib import Path
import comparison_supervisor as supervisor
from minorsafe import hardware
hardware.REPO_ROOT = Path.cwd()
supervisor._verify_inputs = lambda *args: "frozen"
supervisor._CUDA_PROBE = (
    "import os, sys; assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'; "
    "assert sys.argv[1] == 'GPU-a' + str(int(os.environ['CUDA_VISIBLE_DEVICES']))"
)
supervisor.main()
"""
    )
    nvidia_smi = tmp_path / "nvidia-smi"
    nvidia_smi.write_text(
        """#!/usr/bin/env bash
case "$1" in
  -i) case "$2" in 0) echo GPU-a0 ;; 1) echo GPU-a1 ;; esac ;;
  --query-gpu=index,gpu_uuid) printf '0, GPU-a0\n1, GPU-a1\n' ;;
  --query-gpu=index,name,*) printf '0, RTX 6000 Ada, 49152, 10, 0, 32\n1, RTX 6000 Ada, 49152, 10, 0, 32\n' ;;
  --query-compute-apps*)
    case "${TEST_OCCUPANCY:-}" in
      busy) echo 'GPU-a1, 4242, other-agent, 12000' ;;
      unknown) echo 'NVML unavailable' >&2; exit 5 ;;
    esac ;;
  *) exit 12 ;;
esac
"""
    )
    nvidia_smi.chmod(0o755)
    (scripts_dir / "run_phase.sh").write_text(
        """#!/usr/bin/env bash
set -eu
[[ "$1 $2" == 'main gpu_lab1' ]]
[[ "${MINORSAFE_PHASE_LOG_DIR}" == "${MINORSAFE_RESULTS_DIR}/logs" ]]
# Both workers share one artifact store at the comparison root (X2).
[[ "${MINORSAFE_ARTIFACT_STORE}" == "${MINORSAFE_RESULTS_DIR%/workers/*}/artifacts" ]]
case "${CUDA_VISIBLE_DEVICES}" in
  0) [[ "${MINORSAFE_RESULTS_DIR##*/}" == qwen25_15b ]]; other=GPU-a1 ;;
  1) [[ "${MINORSAFE_RESULTS_DIR##*/}" == llama32_1b ]]; other=GPU-a0 ;;
  *) exit 11 ;;
esac
[[ "${CUDA_DEVICE_ORDER}" == PCI_BUS_ID ]]
device="GPU-a${CUDA_VISIBLE_DEVICES}"
mkdir -p "${MINORSAFE_PHASE_LOG_DIR}"
touch "${MINORSAFE_PHASE_LOG_DIR}/started"
touch "${SYNC_DIR}/${device}"
for ((i=0; i<100; i++)); do
  [[ -e "${SYNC_DIR}/${other}" ]] && break
  sleep .03
done
[[ -e "${SYNC_DIR}/${other}" ]]
[[ "${MINORSAFE_EXPECTED_DATA_DIGEST}" == frozen ]]
"${PYTHON}" -c '
from pathlib import Path
from minorsafe.hardware import acquire_gpu_run_lock, visible_gpu_indices
with acquire_gpu_run_lock(visible_gpu_indices(), phase="worker", repo_root=Path.cwd()):
    pass
'
if [[ "${FAIL_WORKER}" == "${device}" ]]; then
    bash -c 'trap "" TERM; printf "%s\n" "$$" > "${SYNC_DIR}/straggler-pid"; exec sleep 30' >/dev/null 2>&1 &
    while [[ ! -s "${SYNC_DIR}/straggler-pid" ]]; do sleep .03; done
    exit 17
fi
if [[ "${HOLD_SECOND:-0}" == 1 && "${device}" == GPU-a1 ]]; then
  while [[ ! -e "${SYNC_DIR}/finish" ]]; do sleep .03; done
fi
"""
    )
    root = tmp_path / "results" / "method_comparison_test_v1_dual"
    for model in MODELS:
        dirs = _write_scored_block(root, model)
    missing = dirs[0] / shards.RESPONSES
    original = missing.read_bytes()
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("COMPARISON_TAG", "SLURM_JOB_ID", "MINORSAFE_GPU_LOCK_DIR")
    }
    env.update(
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        PYTHON=sys.executable,
        DRY_RUN="0",
        COMPARISON_GPUS="0,1",
        CUDA_VISIBLE_DEVICES="0,1",
        SYNC_DIR=str(tmp_path),
    )

    def launch(fail_worker: str = "", **override: str):
        for marker in tmp_path.glob("GPU-*"):
            marker.unlink()
        return subprocess.run(
            ["bash", str(scripts_dir / "run_comparison.sh"), "test", "gpu_lab1"],
            env={**env, "FAIL_WORKER": fail_worker, **override},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    denied = launch(CUDA_VISIBLE_DEVICES="0")
    assert denied.returncode == 2 and "outside the inherited" in denied.stderr
    busy = launch(TEST_OCCUPANCY="busy")
    assert busy.returncode == 1 and "WARNING: GPU 1" in busy.stderr and "pid=4242" in busy.stderr
    assert not list(tmp_path.glob("GPU-*"))
    assert not list((tmp_path / ".minorsafe.locks").glob("gpu_*.lock"))

    unknown = launch(TEST_OCCUPANCY="unknown")
    assert unknown.returncode == 1 and "GPU process usage could not be verified" in unknown.stderr
    assert not list(tmp_path.glob("GPU-*"))

    with acquire_gpu_run_lock({1}, phase="other job", repo_root=tmp_path):
        reserved = launch()
        assert reserved.returncode == 1 and "WARNING: GPU 1 is taken" in reserved.stderr
    assert not list(tmp_path.glob("GPU-*"))

    failed = launch(fail_worker="GPU-a1")
    assert failed.returncode == 1 and "llama32_1b failed with exit 17" in failed.stderr, failed.stderr
    straggler_pid = int((tmp_path / "straggler-pid").read_text())
    status_file = Path(f"/proc/{straggler_pid}/status")
    deadline = time.monotonic() + 2
    while status_file.exists() and time.monotonic() < deadline:
        try:
            if "State:\tZ" in status_file.read_text():
                break
        except FileNotFoundError:
            break
        time.sleep(0.02)
    else:
        if status_file.exists():
            os.kill(straggler_pid, signal.SIGKILL)
            pytest.fail("A failed GPU phase left a live child after releasing its reservation")
    assert not (root / "runs").exists()
    assert all((root / "workers" / model / "logs" / "started").exists() for model in MODELS)

    missing.unlink()
    invalid = launch()
    assert invalid.returncode == 1 and "no complete, unique comparison roster" in invalid.stderr
    assert not (root / "runs").exists()
    missing.write_bytes(original)

    for marker in tmp_path.glob("GPU-*"):
        marker.unlink()
    process = subprocess.Popen(
        ["bash", str(scripts_dir / "run_comparison.sh"), "test", "gpu_lab1"],
        env={**env, "FAIL_WORKER": "", "HOLD_SECOND": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    locks = tmp_path / ".minorsafe.locks"
    try:
        deadline = time.monotonic() + 20
        while (
            (not (tmp_path / "GPU-a1").exists() or (locks / "gpu_0.lock").exists())
            and process.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.03)
        assert process.poll() is None
        assert (locks / "gpu_1.lock").exists()
        with acquire_gpu_run_lock({0}, phase="other user", repo_root=tmp_path):
            with pytest.raises(RuntimeError, match="GPU 1 is taken"):
                with acquire_gpu_run_lock({1}, phase="other user", repo_root=tmp_path):
                    pytest.fail("The second worker is still running")
        assert not (root / "runs").exists()
    finally:
        (tmp_path / "finish").touch()
        output, error = process.communicate(timeout=30)
    assert process.returncode == 0, error
    assert "GPU 0 reservation released" in output and "GPU 1 reservation released" in output
    assert not list(locks.glob("gpu_*.lock"))
    admitted, rejected = shards.load_shards(root / "runs" / "main_grid")
    assert not rejected
    assert len(admitted) == 2 * len(ARM_ORDER)
    assert missing.exists()  # Checkpoints remain in the worker directory.


def test_cache_preflight_rejects_a_partially_cached_weight_index(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from launch_comparison import _cached_weights

    def local_snapshot(repo_id, *, revision, local_files_only):
        assert (repo_id, revision, local_files_only) == ("org/model", "pinned", True)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", local_snapshot)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer1": "first.safetensors", "layer2": "second.safetensors"}})
    )
    (tmp_path / "first.safetensors").write_text("fixture")
    with pytest.raises(ValueError, match="incomplete checkpoint"):
        _cached_weights("org/model", "pinned")
    (tmp_path / "second.safetensors").write_text("fixture")
    _cached_weights("org/model", "pinned")


def test_a_six_backbone_grid_publishes_pair_by_pair_into_one_root(tmp_path, monkeypatch):
    """Three dual launches (pairs) fill one root; a backbone is published once; cohorts must match."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import launch_comparison
    from publish_comparison import publish

    root = tmp_path / "results" / "method_comparison_test_v3"
    first, second = ("qwen25_15b", "llama32_1b"), ("gemma3_1b", "gemma3_4b")
    for model in (*first, *second):
        _write_scored_block(root, model)
    publish(root, "test", list(first))
    # The next pair may launch into the same root, but not a backbone that is already published.
    args = SimpleNamespace(out=root, stage="test", phase="main")
    launch_comparison._check_not_published(args, [SimpleNamespace(model=m) for m in second])
    with pytest.raises(RuntimeError, match="already published"):
        launch_comparison._check_not_published(args, [SimpleNamespace(model="llama32_1b")])
    # Every stage that runs as phase "main" is checked against main_grid, not only "test" and "ext".
    for stage in ("trainseed", "unseen"):
        with pytest.raises(RuntimeError, match="already published"):
            launch_comparison._check_not_published(
                SimpleNamespace(out=root, stage=stage, phase="main"), [SimpleNamespace(model="llama32_1b")]
            )
    publish(root, "test", list(second))
    publish(root, "test", list(second))  # re-running an interrupted publish skips what is already there
    admitted, rejected = shards.load_shards(root / "runs" / "main_grid")
    assert not rejected and len(admitted) == 4 * len(ARM_ORDER)

    # Another corpus or example/seed set cannot join the root.
    other = tmp_path / "other"
    for model in ("llama31_8b", "qwen25_7b"):
        for run_dir in _write_scored_block(other, model):
            shards.update_manifest(run_dir, data_digest="different")
            (root / "workers" / model).mkdir(parents=True, exist_ok=True)
            shutil.copytree(run_dir, root / "workers" / model / "runs" / "main_grid" / run_dir.name)
    with pytest.raises(ValueError, match="another corpus"):
        publish(root, "test", ["llama31_8b", "qwen25_7b"])


def test_unseen_term_blocks_publish_into_main_grid(tmp_path):
    """The held-out term-set stage runs as phase "main", so its shards publish under main_grid."""
    from publish_comparison import publish

    root = tmp_path / "results" / "method_comparison_unseen_v1"
    for model in ("qwen25_15b", "llama32_1b"):
        _write_scored_block(root, model)
    assert publish(root, "unseen", ["qwen25_15b", "llama32_1b"]) == root / "runs" / "main_grid"


def _write_labelled_block(root: Path, model: str, labels, experiment: str) -> None:
    """Scored shards for arms identified by label, as run_comparison.sh's trainseed and v4dev stages write them."""
    for label in labels:
        run_id = f"{label}__{model}"
        run_dir = root / "workers" / model / "runs" / experiment / run_id
        run_dir.mkdir(parents=True)
        row = dict.fromkeys(
            shards.ALWAYS_SCORED + shards.ALWAYS_PRESENT + shards.SCORED_IF_NONEMPTY + shards.JUDGE_SCORES, 0
        )
        row.update(run_id=run_id, example_id="p1", seed=0, method="m", model=model, quant="bf16", text="Hi")
        row.update(tok_total=1, e2e_ms=1)
        frame = pd.DataFrame([row])
        frame.to_parquet(run_dir / shards.RESPONSES)
        digest = shards.generation_digest(frame)
        shards.update_manifest(
            run_dir,
            run_id=run_id,
            identity={"generator": model, "method": "m", "label": label},
            data_digest="frozen",
            expected={"n": 1, "keys_digest": shards.keys_digest([("p1", 0)])},
            generation={"status": "complete", "digest": digest},
            evaluation={"status": "complete", "input_digest": digest},
        )


def test_v4dev_and_trainseed_pairs_publish_against_their_own_rosters(tmp_path, monkeypatch):
    """A dual-GPU v4dev canary finished both backbones on 2 December 2026 and was refused: every stage but ext
    was checked against the v3 roster."""
    import publish_comparison as pc

    monkeypatch.setattr(pc, "load_prompts", lambda: {"system_prompts": {"teen_12_18": "x"}})
    root = tmp_path / "method_comparison_v4dev_canary_v1"
    for model in ("qwen25_15b", "llama32_1b"):
        _write_labelled_block(root, model, pc.V4DEV_ARMS, "pilot")
    assert pc.publish(root, "v4dev", ["qwen25_15b", "llama32_1b"]) == root / "runs" / "pilot"
    admitted, rejected = shards.load_shards(root / "runs" / "pilot")
    assert not rejected and len(admitted) == 2 * len(pc.V4DEV_ARMS)

    # Once the author's teen_generic prompt exists, a pair without Prompt-Generic is incomplete.
    monkeypatch.setattr(pc, "load_prompts", lambda: {"system_prompts": {"teen_generic": "x"}})
    assert pc.expected_arms("v4dev") == set(pc.V4DEV_ARMS) | {"prompt_generic"}
    other = tmp_path / "other"
    for model in ("qwen25_7b", "llama31_8b"):
        _write_labelled_block(other, model, pc.V4DEV_ARMS, "pilot")
    with pytest.raises(ValueError, match=r"no complete, unique comparison roster.*\(v4dev\).*prompt_generic"):
        pc.publish(other, "v4dev", ["qwen25_7b", "llama31_8b"])

    seeds = tmp_path / "method_comparison_trainseed_v9"
    for model in ("qwen25_15b", "llama32_1b"):
        _write_labelled_block(seeds, model, pc.TRAINSEED_ARMS, "main_grid")
    assert pc.publish(seeds, "trainseed", ["qwen25_15b", "llama32_1b"]) == seeds / "runs" / "main_grid"
    assert pc.expected_arms("test") == set(ARM_ORDER) and pc.expected_arms("dev") == set(ARM_ORDER)


def test_the_publish_rosters_match_the_arms_run_comparison_writes(monkeypatch):
    import re

    import publish_comparison as pc

    def labels(stage: str) -> list[str]:
        res = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), stage, "gpu_lab1", "qwen25_15b"],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "DRY_RUN": "1"},
            cwd=REPO_ROOT,
        )
        (command,) = [line for line in res.stdout.splitlines() if "DRY_RUN:" in line]
        return re.findall(r"label: (\w+)", command)

    assert sorted(labels("v4dev")) == sorted(pc.expected_arms("v4dev"))
    assert sorted(labels("trainseed")) == sorted(pc.TRAINSEED_ARMS)
    # The external check runs the confirmatory roster on Safe-Child-LLM's requests, without capability eval.
    assert (
        sorted(labels("v4safechild"))
        == sorted(pc.expected_arms("v4test"))
        == sorted(pc.expected_arms("v4safechild"))
    )


def test_the_safechild_stage_reads_its_set_without_capability_eval():
    res = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), "v4safechild", "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "DRY_RUN": "1"},
        cwd=REPO_ROOT,
    )
    (command,) = [line for line in res.stdout.splitlines() if "DRY_RUN:" in line]
    assert "eval_set=safechild_13_17" in command and "capability_eval=false" in command
    assert "judge_rubric=judge_rubric_age15" in command and "max_new_tokens=1024" in command
    assert "method_comparison_v4safechild_v1" in command and "v4_test" not in command


def _pair_runner(tmp_path: Path):
    """run_comparison.sh with a stand-in launcher that records each launch and fails for FAIL_MODEL."""
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    for name in ("run_comparison.sh", "env_sandbox.sh"):
        shutil.copy2(REPO_ROOT / "scripts" / name, scripts_dir / name)
    (scripts_dir / "launch_comparison.py").write_text(
        """import json, os, sys
argv = sys.argv[1:]
models = [argv[i + 1] for i, a in enumerate(argv) if a == "--worker"]
with open(os.environ["LAUNCH_LOG"], "a") as log:
    log.write(json.dumps({"models": models, "skip": "--skip-published" in argv}) + "\\n")
sys.exit(7 if os.environ.get("FAIL_MODEL") in models else 0)
"""
    )
    nvidia_smi = tmp_path / "nvidia-smi"
    nvidia_smi.write_text('#!/usr/bin/env bash\n[[ "$1" == -i ]] && echo "GPU-a$2"\n')
    nvidia_smi.chmod(0o755)
    log = tmp_path / "launches.jsonl"
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("COMPARISON_TAG", "SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES")
    }
    env.update(
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        PYTHON=sys.executable,
        DRY_RUN="0",
        COMPARISON_GPUS="0,1",
        COMPARISON_TAG="pairs",
        LAUNCH_LOG=str(log),
    )

    def run(models: list[str], **extra: str):
        log.unlink(missing_ok=True)
        res = subprocess.run(
            ["bash", str(scripts_dir / "run_comparison.sh"), "v4dev", "gpu_lab1", *models],
            env={**env, **extra},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        launches = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return res, launches

    return run


def test_four_backbones_run_as_consecutive_pairs_and_a_failed_pair_stops_the_rest(tmp_path):
    """Unattended four-backbone runs (2 December 2026): one launch, pairs in order, stop at the first failure."""
    run = _pair_runner(tmp_path)
    four = ["qwen25_15b", "llama32_1b", "qwen25_7b", "llama31_8b"]

    res, launches = run(four)
    assert res.returncode == 0, res.stderr
    assert launches == [
        {"models": four[:2], "skip": True},
        {"models": four[2:], "skip": True},
    ]
    assert "pair 2/2: qwen25_7b llama31_8b" in res.stdout and "DONE stage=v4dev pairs=2" in res.stdout

    res, launches = run(four, FAIL_MODEL="qwen25_15b")
    assert res.returncode == 7 and launches == [{"models": four[:2], "skip": True}]
    assert "pair 1/2 (qwen25_15b, llama32_1b) failed with exit 7; later pairs were not started" in res.stderr

    # One pair keeps the single launch, without the resume flag.
    res, launches = run(four[:2])
    assert res.returncode == 0 and launches == [{"models": four[:2], "skip": False}]

    for bad in (four[:3], [four[0], four[1], four[0], four[2]]):
        res, launches = run(bad)
        assert res.returncode == 2 and not launches and "even number" in res.stderr


def test_a_multi_pair_relaunch_skips_published_pairs_but_never_republishes_one_backbone(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import launch_comparison
    from publish_comparison import publish

    root = tmp_path / "results" / "method_comparison_test_v9"
    for model in ("qwen25_15b", "llama32_1b"):
        _write_scored_block(root, model)
    publish(root, "test", ["qwen25_15b", "llama32_1b"])
    pair = [SimpleNamespace(model=m) for m in ("qwen25_15b", "llama32_1b")]
    resume = SimpleNamespace(out=root, stage="test", phase="main", skip_published=True)
    assert launch_comparison._check_not_published(resume, pair) is True
    nxt = [SimpleNamespace(model=m) for m in ("qwen25_7b", "llama31_8b")]
    assert launch_comparison._check_not_published(resume, nxt) is False
    # A pair with one published backbone is still refused, with or without the flag.
    mixed = [SimpleNamespace(model="qwen25_15b"), SimpleNamespace(model="qwen25_7b")]
    with pytest.raises(RuntimeError, match="already published"):
        launch_comparison._check_not_published(resume, mixed)
    with pytest.raises(RuntimeError, match="already published"):
        launch_comparison._check_not_published(SimpleNamespace(out=root, stage="test", phase="main"), pair)
