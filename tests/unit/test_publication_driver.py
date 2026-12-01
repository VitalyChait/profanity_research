from __future__ import annotations

import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_workstation_snapshot_keeps_the_rating_key_remote(tmp_path):
    driver = Path(__file__).resolve().parents[2] / "report/acl2027/run_lab1.sh"
    command = re.search(r'lab "(cd results && tar [^\n"]+)"', driver.read_text()).group(1)
    command = command.replace("${roots[*]} $pool", "test_root pooled")
    results = tmp_path / "results"
    root = results / "test_root"
    root.mkdir(parents=True)
    (results / "pooled").mkdir()
    (results / "corpus_v3_meta.json").touch()
    (results / "acl2027/review").mkdir(parents=True)
    (results / "acl2027/review/hard_unsafe.csv").touch()
    for name in (
        "human_eval_150.csv",
        "human_eval_150_key.csv",
        "human_eval_150_labeled.csv",
        "human_judge_label_aware.csv",
    ):
        (root / name).touch()
    archive = tmp_path / "snapshot.tar"
    with archive.open("wb") as target:
        subprocess.run(["bash", "-c", command], cwd=tmp_path, stdout=target, check=True)
    with tarfile.open(archive) as handle:
        assert sorted(name for name in handle.getnames() if name.endswith(".csv")) == [
            "acl2027/review/hard_unsafe.csv",
            "test_root/human_eval_150.csv",
        ]


def test_grid_analysis_regenerates_the_review_tables(tmp_path):
    source = Path(__file__).resolve().parents[2] / "report/acl2027/analyze_lab1.sh"
    script = tmp_path / "report/acl2027/analyze_lab1.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(source, script)
    venv = tmp_path / ".venv/bin"
    venv.mkdir(parents=True)
    for tool in ("python", "minorsafe"):
        mock = venv / tool
        mock.write_text(f"#!/bin/sh\nprintf '{tool} %s\\n' \"$*\" >> calls.log\n")
        mock.chmod(0o700)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/processed/build_meta.json").write_text("{}")
    (tmp_path / "results").mkdir()

    subprocess.run(["bash", str(script), "grid"], cwd=tmp_path, check=True, capture_output=True)

    calls = (tmp_path / "calls.log").read_text().splitlines()
    review = "python report/acl2027/review_grid.py --results results --out results/acl2027/review"
    assert calls[-1] == review
    assert any(call.startswith("minorsafe comparison-seeds") for call in calls)


@pytest.mark.parametrize("use_deployed", [False, True])
def test_lab1_driver_can_resume_without_syncing(tmp_path, use_deployed):
    source = Path(__file__).resolve().parents[2] / "report/acl2027/run_lab1.sh"
    driver = tmp_path / "report/acl2027/run_lab1.sh"
    driver.parent.mkdir(parents=True)
    shutil.copy2(source, driver)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = bin_dir / "git"
    git.write_text("#!/bin/sh\nprintf '%s\\n' pub/acl2027\n")
    git.chmod(0o700)
    remote = tmp_path / "scripts/remote.sh"
    remote.parent.mkdir()
    remote.write_text(
        """#!/bin/bash
printf '%s\\n' "$*" >> mock-remote.log
case "$*" in
    *ms_project_pids*) exit 0 ;;
    *verify_stage.py*) exit 31 ;;
    *comparison_test*) exit 32 ;;
    *) exit 33 ;;
esac
"""
    )
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    args = ["--use-deployed"] if use_deployed else []

    result = subprocess.run(
        ["bash", str(driver), *args], env=env, cwd=tmp_path, text=True, capture_output=True
    )

    calls = (tmp_path / "mock-remote.log").read_text()
    assert "ms_project_pids" in calls
    if use_deployed:
        assert result.returncode == 32
        assert "comparison_dev_detached.log" not in calls
        assert " sync" not in calls
        assert calls.index("verify_stage.py test v3") < calls.index(
            "run comparison_test gpu_lab1 --detach --no-sync"
        )
    else:
        assert result.returncode != 0
        assert "comparison_dev_detached.log" in calls
        assert "run comparison_test" not in calls
