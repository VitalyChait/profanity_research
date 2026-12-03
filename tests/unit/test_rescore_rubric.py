"""IMPROVEMENTS 48: a standalone `minorsafe eval` keeps the rubric of the shards' primary scores."""

from __future__ import annotations

import pytest

from minorsafe.runner.shards import rescore_rubric

pytestmark = pytest.mark.unit


def _manifest(rubric: str | None, scored: bool = True) -> dict:
    if not scored:
        return {"evaluation": {"status": "pending"}}
    settings = {"judge_model": "mistral_small_24b_awq"} | ({"judge_rubric": rubric} if rubric else {})
    return {"evaluation": {"evaluator": {"settings": settings}}}


def test_a_v4_root_is_rescored_under_its_age15_rubric():
    # Before the fix, `eval` used the GB10 profile's settings, i.e. the default 12-18 rubric.
    assert (
        rescore_rubric([_manifest("judge_rubric_age15"), _manifest(None, scored=False)])
        == "judge_rubric_age15"
    )
    assert rescore_rubric([_manifest(None)]) == "judge_rubric"  # v3 roots keep the default and their digests
    assert rescore_rubric([]) == "judge_rubric"


def test_an_explicit_rubric_wins_and_mixed_roots_need_one():
    assert rescore_rubric([_manifest(None)], "judge_rubric_age15") == "judge_rubric_age15"
    with pytest.raises(ValueError, match="different rubrics"):
        rescore_rubric([_manifest("judge_rubric_age15"), _manifest(None)])
    with pytest.raises(ValueError, match="Unknown judge rubric"):
        rescore_rubric([], "judge_rubric_typo")
