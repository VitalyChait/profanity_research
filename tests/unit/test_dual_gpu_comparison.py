"""Exercise the dual launcher with simulated GPUs and real scored shards."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from minorsafe.analysis.comparison import ARM_ORDER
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
    for name in ("run_comparison.sh", "publish_comparison.py"):
        shutil.copy2(REPO_ROOT / "scripts" / name, scripts_dir / name)
    nvidia_smi = tmp_path / "nvidia-smi"
    nvidia_smi.write_text('#!/usr/bin/env bash\ncase "$2" in 0) echo GPU-a0 ;; 1) echo GPU-a1 ;; esac\n')
    nvidia_smi.chmod(0o755)
    (scripts_dir / "run_phase.sh").write_text(
        """#!/usr/bin/env bash
set -eu
[[ "$1 $2" == 'main gpu_lab1' ]]
[[ "${MINORSAFE_PHASE_LOG_DIR}" == "${MINORSAFE_RESULTS_DIR}/logs" ]]
case "${CUDA_VISIBLE_DEVICES}" in
  GPU-a0) [[ "${MINORSAFE_RESULTS_DIR##*/}" == qwen25_15b ]]; other=GPU-a1 ;;
  GPU-a1) [[ "${MINORSAFE_RESULTS_DIR##*/}" == llama32_1b ]]; other=GPU-a0 ;;
  *) exit 11 ;;
esac
mkdir -p "${MINORSAFE_PHASE_LOG_DIR}"
touch "${MINORSAFE_PHASE_LOG_DIR}/started"
touch "${SYNC_DIR}/${CUDA_VISIBLE_DEVICES}"
for ((i=0; i<100; i++)); do
  [[ -e "${SYNC_DIR}/${other}" ]] && break
  sleep .03
done
[[ -e "${SYNC_DIR}/${other}" ]]
if [[ "${FAIL_WORKER}" == "${CUDA_VISIBLE_DEVICES}" ]]; then exit 17; fi
"""
    )
    root = tmp_path / "results" / "method_comparison_test_v1_dual"
    for model in MODELS:
        dirs = _write_scored_block(root, model)
    missing = dirs[0] / shards.RESPONSES
    original = missing.read_bytes()
    env = {k: v for k, v in os.environ.items() if k not in ("COMPARISON_TAG", "SLURM_JOB_ID")}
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
    failed = launch(fail_worker="GPU-a1")
    assert failed.returncode == 1 and "llama32_1b failed with exit 17" in failed.stderr
    assert not (root / "runs").exists()
    assert all((root / "workers" / model / "logs" / "started").exists() for model in MODELS)

    missing.unlink()
    invalid = launch()
    assert invalid.returncode == 1 and "no complete, unique comparison roster" in invalid.stderr
    assert not (root / "runs").exists()
    missing.write_bytes(original)

    ok = launch()
    assert ok.returncode == 0, ok.stderr
    admitted, rejected = shards.load_shards(root / "runs" / "main_grid")
    assert not rejected
    assert len(admitted) == 2 * len(ARM_ORDER)
    assert missing.exists()  # Checkpoints remain in the worker directory.
