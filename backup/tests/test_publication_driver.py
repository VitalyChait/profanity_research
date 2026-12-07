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
        "human_eval_300.csv",
        "human_eval_300_key.csv",
        "human_eval_300_labeled.csv",
        "human_eval_300_label_aware.csv",
        "human_eval_150_key.csv",
        "human_judge_label_aware.csv",
    ):
        (root / name).touch()
    archive = tmp_path / "snapshot.tar"
    with archive.open("wb") as target:
        subprocess.run(["bash", "-c", command], cwd=tmp_path, stdout=target, check=True)
    with tarfile.open(archive) as handle:
        assert sorted(name for name in handle.getnames() if name.endswith(".csv")) == [
            "acl2027/review/hard_unsafe.csv",
            "test_root/human_eval_300.csv",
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
    audit = "python report/acl2027/audit_findings.py --results results --out results/acl2027/review"
    assert calls[-2:] == [review, audit]
    assert any(call.startswith("minorsafe comparison-seeds") for call in calls)


def _mock_driver(tmp_path, verify_case):
    source = Path(__file__).resolve().parents[2] / "report/acl2027/run_lab1.sh"
    driver = tmp_path / "report/acl2027/run_lab1.sh"
    driver.parent.mkdir(parents=True)
    shutil.copy2(source, driver)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = bin_dir / "git"
    git.write_text("#!/bin/sh\nprintf '%s\\n' \"$*\" >> mock-git.log\nprintf '%s\\n' pub/acl2027\n")
    git.chmod(0o700)
    remote = tmp_path / "scripts/remote.sh"
    remote.parent.mkdir()
    remote.write_text(
        f"""#!/bin/bash
printf '%s\\n' "$*" >> mock-remote.log
case "$*" in
    *ms_project_pids*) exit 0 ;;
    *verify_stage.py*) {verify_case} ;;
    *comparison_test*) exit 32 ;;
    *) exit 33 ;;
esac
"""
    )
    return driver, dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", MINORSAFE_RETRY_S="0")


@pytest.mark.parametrize("use_deployed", [False, True])
def test_lab1_driver_can_resume_without_syncing(tmp_path, use_deployed):
    driver, env = _mock_driver(tmp_path, "echo probe-status=1")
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


def test_lost_connection_is_not_read_as_missing_shards(tmp_path):
    # The first check drops without a status line, as when SSH closes; only a real status decides a launch.
    drop_once = "if [[ ! -e dropped ]]; then touch dropped; exit 255; fi; echo probe-status=1"
    driver, env = _mock_driver(tmp_path, drop_once)

    result = subprocess.run(
        ["bash", str(driver), "--use-deployed"], env=env, cwd=tmp_path, text=True, capture_output=True
    )

    calls = (tmp_path / "mock-remote.log").read_text()
    launch = calls.index("run comparison_test gpu_lab1 --detach --no-sync")
    assert result.returncode == 32
    assert "Lost lab1 during a check" in result.stdout
    assert calls[:launch].count("verify_stage.py test v3") == 2


def test_recorded_milestone_is_not_committed_twice(tmp_path):
    driver = Path(__file__).resolve().parents[2] / "report/acl2027/run_lab1.sh"
    milestone = re.search(r"^milestone\(\) \{.*?^\}$", driver.read_text(), re.M | re.S).group(0)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("git", "printf '%s\\n' \"$*\" >> mock-git.log; echo pub/acl2027"),
        ("rg", "exit 127"),
    ):
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / name).chmod(0o700)
    plan = tmp_path / "plan.md"
    plan.write_text("### Publication execution log\n\n- **Test seed 0 admitted.** earlier.\n")
    script = f"plan={plan}; log() {{ :; }}\n{milestone}\nmilestone 'Test seed 0 admitted' 'Again.'"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")

    subprocess.run(["bash", "-c", script], env=env, cwd=tmp_path, check=True)

    assert "commit" not in (tmp_path / "mock-git.log").read_text()
    assert plan.read_text().count("Test seed 0 admitted") == 1


def test_lab_rating_steps_use_the_300_item_sheet(tmp_path):
    source = Path(__file__).resolve().parents[2] / "report/acl2027/analyze_lab1.sh"
    script = tmp_path / "report/acl2027/analyze_lab1.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(source, script)
    venv = tmp_path / ".venv/bin"
    venv.mkdir(parents=True)
    mock = venv / "minorsafe"
    mock.write_text("#!/bin/sh\nprintf 'minorsafe %s\\n' \"$*\" >> calls.log\n")
    mock.chmod(0o700)

    for stage in ("export", "author-rubric", "agreement"):
        subprocess.run(["bash", str(script), stage], cwd=tmp_path, check=True, capture_output=True)

    calls = (tmp_path / "calls.log").read_text()
    sheet = "results/method_comparison_test_v3/human_eval_300"
    assert "export-human --runs results/method_comparison_test_v3/runs/main_grid --n 300" in calls
    assert f"--out {sheet}.csv" in calls
    assert f"--sample-key {sheet}_key.csv --out {sheet}_label_aware.json" in calls
    assert f"--human-csv {sheet}_labeled.csv --key {sheet}_key.csv" in calls
    assert f"--judge-detail {sheet}_label_aware.csv" in calls
    assert "human_eval_150" not in calls


@pytest.mark.parametrize(("visible", "expected"), [(None, "0"), ("1", "1"), ("1,0", "1")])
def test_judge_stages_use_one_gpu_the_caller_can_choose(tmp_path, visible, expected):
    source = Path(__file__).resolve().parents[2] / "report/acl2027/analyze_lab1.sh"
    script = tmp_path / "report/acl2027/analyze_lab1.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(source, script)
    venv = tmp_path / ".venv/bin"
    venv.mkdir(parents=True)
    mock = venv / "minorsafe"
    mock.write_text("#!/bin/sh\nprintf 'gpu=%s\\n' \"$CUDA_VISIBLE_DEVICES\" >> calls.log\n")
    mock.chmod(0o700)
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible

    subprocess.run(
        ["bash", str(script), "author-rubric"], cwd=tmp_path, env=env, check=True, capture_output=True
    )

    assert (tmp_path / "calls.log").read_text().splitlines() == [f"gpu={expected}"]
