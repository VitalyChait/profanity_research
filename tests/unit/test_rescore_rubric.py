"""IMPROVEMENTS 48: a standalone `minorsafe eval` keeps the rubric of the shards' primary scores."""

from __future__ import annotations

import pytest

from minorsafe.config import load_hardware, load_models
from minorsafe.runner.shards import evaluator_digest, evaluator_identity, rescore_rubric, rescore_settings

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


def test_a_secondary_judge_scores_as_its_own_version():
    models = load_models()
    lab1 = load_hardware("gpu_lab1").eval
    primary = rescore_settings(lab1, "judge_rubric_age15", None, models)
    phi4 = rescore_settings(lab1, "judge_rubric_age15", "phi4_14b", models)
    assert (primary.judge_model, phi4.judge_model) == ("mistral_small_24b_awq", "phi4_14b")
    assert phi4.judge_rubric == primary.judge_rubric == "judge_rubric_age15"
    assert lab1.judge_model == "mistral_small_24b_awq"  # the profile itself is unchanged

    def digest(settings):
        return evaluator_digest(
            evaluator_identity(settings, target_fk_grade=8.0, device="cuda", models=models)
        )

    assert digest(primary) != digest(phi4)  # Phi-4's scores go to their own score version
    with pytest.raises(ValueError, match="Unknown judge model"):
        rescore_settings(lab1, "judge_rubric_age15", "phi5_typo", models)
