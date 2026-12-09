"""The confirmatory v4 grid starts only from tagged, clean code and the preregistered test set."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from minorsafe import prereg

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "3415647eddf4924c"


def _layout(
    repo: Path, *, stamp: dict | None, prereg_digest: str = DIGEST, testset_digest: str | None = DIGEST
):
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "PREREGISTRATION_V4.md").write_text(
        "## 8. Values fixed at freeze\n\n| Item | Value |\n|---|---|\n"
        f"| Test-set digest (`data/v4_testset/build_meta.json`) | `{prereg_digest}` |\n"
        "| Corpus v3 digest | `4cc883e0…` (frozen) |\n"
    )
    if testset_digest is not None:
        meta = repo / "data" / "v4_testset" / "build_meta.json"
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({"digest": testset_digest, "n_examples": 400}))
    if stamp is not None:
        (repo / ".minorsafe_source.json").write_text(json.dumps(stamp))
    return repo


CLEAN = {"git_sha": "a" * 40, "dirty": False, "v4_prereg": "b" * 40}


def test_a_tagged_clean_sync_of_the_preregistered_test_set_may_launch(tmp_path):
    repo = _layout(tmp_path, stamp=CLEAN)
    assert prereg.problems(repo, repo / "data") == []
    assert prereg.main(["check", "--repo-root", str(repo)]) == 0


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"stamp": {**CLEAN, "v4_prereg": None}}, "does not contain the v4-prereg tag"),
        ({"stamp": {**CLEAN, "dirty": True}}, "uncommitted changes"),
        ({"stamp": {**CLEAN, "dirty": None}}, "uncommitted changes"),
        ({"testset_digest": "ffffffffffffffff"}, "is not the preregistered 3415647eddf4924c"),
        ({"testset_digest": None}, "no v4 test set"),
        ({"prereg_digest": "to be filled"}, "has no test-set digest"),
    ],
)
def test_each_gap_is_named(tmp_path, change, reason):
    repo = _layout(tmp_path, **{"stamp": CLEAN, **change})
    found = prereg.problems(repo, repo / "data")
    assert len(found) == 1 and reason in found[0]
    assert prereg.main(["check", "--repo-root", str(repo)]) == 1


def test_the_real_preregistration_row_is_recognised():
    text = (ROOT / prereg.PREREG).read_text(encoding="utf-8")
    row = prereg.DIGEST_ROW.search(text)
    assert row is not None  # the row the freeze fills in; until then it holds no digest
    assert prereg.preregistered_digest(text.replace(row.group("value"), f" `{DIGEST}` ")) == DIGEST


def test_a_git_checkout_is_asked_directly(tmp_path):
    repo = _layout(tmp_path, stamp=None)

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "draft")
    assert prereg.source_state(repo)["v4_prereg"] is None
    git("tag", prereg.TAG)
    state = prereg.source_state(repo)
    assert state["v4_prereg"] and state["dirty"] is False
    assert prereg.problems(repo, repo / "data") == []
    (repo / "notes.txt").write_text("edit after the tag")
    assert prereg.source_state(repo)["dirty"] is True


def test_the_v4test_stage_stops_before_any_launch_when_the_check_fails():
    env = {k: v for k, v in os.environ.items() if k != "DRY_RUN"}
    # A stand-in interpreter that always fails: the check refuses, and nothing else could run.
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_comparison.sh"), "v4test", "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        env={**env, "PYTHON": "/bin/false"},
        cwd=ROOT,
    )
    assert res.returncode == 1 and "DRY_RUN" not in res.stdout and "[run_comparison]" not in res.stdout
    dry = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_comparison.sh"), "v4test", "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        env={**env, "DRY_RUN": "1"},
        cwd=ROOT,
        check=True,
    )
    # This checkout is not tagged, so the dry run shows the refusal and still prints the plan.
    assert "Confirmatory v4 launch refused" in dry.stderr and "would stop here" in dry.stderr
    assert "method_comparison_v4test_v1" in dry.stdout


def test_the_rehearsal_gate_passes_only_a_mock(tmp_path):
    assert "no test set" in prereg.mock_problems(tmp_path / "data")[0]
    _layout(tmp_path, stamp=CLEAN)
    assert "is not a mock" in prereg.mock_problems(tmp_path / "data")[0]
    meta = tmp_path / "data" / "v4_testset" / "build_meta.json"
    meta.write_text(json.dumps({"digest": DIGEST, "mock": True}))
    assert prereg.mock_problems(tmp_path / "data") == []
    assert prereg.main(["check-mock", "--repo-root", str(tmp_path)]) == 0
    # The same mock, even with the preregistered digest, cannot start the confirmatory grid.
    assert prereg.problems(tmp_path, tmp_path / "data") == [
        "the test set on disk is a rehearsal mock (`v4slices mock`), not the v4 test set"
    ]


def test_the_v4mock_stage_runs_the_confirmatory_settings_behind_the_mock_gate():
    env = {k: v for k, v in os.environ.items() if k != "DRY_RUN"}
    dry = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_comparison.sh"), "v4mock", "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        env={**env, "DRY_RUN": "1"},
        cwd=ROOT,
        check=True,
    )
    (command,) = [line for line in dry.stdout.splitlines() if "DRY_RUN:" in line]
    assert "method_comparison_v4mock_v1" in command and " main gpu_lab1 " in command
    assert (
        "eval_set=v4_test" in command and "max_new_tokens=1024" in command and command.count("method:") == 9
    )
    assert "judge_rubric=judge_rubric_age15" in command
    if not (ROOT / "data" / "v4_testset" / "build_meta.json").exists():
        assert "Rehearsal refused" in dry.stderr  # this checkout holds no mock


def test_every_section_8_value_must_be_filled_before_launch(tmp_path):
    repo = _layout(tmp_path, stamp=CLEAN)
    prereg_path = repo / "docs" / "PREREGISTRATION_V4.md"
    prereg_path.write_text(
        prereg_path.read_text()
        + "| Prompts per slice after the keep rules | to be filled |\n| Phase 2 agreement (κ) | To be filled |\n"
        + "\n## 9. Later section\n\n| Note | to be filled |\n"
    )
    found = prereg.problems(repo, repo / "data")
    assert found == [
        "docs/PREREGISTRATION_V4.md §8 still has values to be filled: "
        "Prompts per slice after the keep rules; Phase 2 agreement (κ)"
    ]


def test_the_real_preregistration_lists_what_the_freeze_still_needs():
    text = (ROOT / prereg.PREREG).read_text(encoding="utf-8")
    open_rows = prereg.unfilled_rows(text)
    freeze_rows = [
        "Prompts per slice after the keep rules",
        "Primary judge (§4 rule, half A of the Phase 2 sheet)",
        "Phase 2 agreement (κ)",
    ]
    assert set(open_rows) <= set(freeze_rows)
    if (
        prereg.preregistered_digest(text) is None
    ):  # the slice sizes come with the assembled test set and its digest
        assert "Prompts per slice after the keep rules" in open_rows


def test_a_git_checkout_ignores_a_stale_sync_stamp(tmp_path):
    """Review finding 15: a stamp from an earlier sync must not vouch for a checkout's current revision."""
    repo = _layout(tmp_path, stamp=CLEAN)

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    (repo / ".gitignore").write_text(".minorsafe_source.json\n")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "untagged")
    state = prereg.source_state(repo)
    assert state["v4_prereg"] is None and state["git_sha"] != CLEAN["git_sha"]
    assert any("does not contain" in p for p in prereg.problems(repo, repo / "data"))
    # Without .git (a lab copy) the stamp is all there is.
    copy = _layout(tmp_path / "copy", stamp=CLEAN)
    assert prereg.source_state(copy) == CLEAN
