"""v4 roadmap method configurations."""

from __future__ import annotations

import pytest

from minorsafe.config import load_method

pytestmark = pytest.mark.unit


def test_the_ortho_arm_steers_the_harm_concepts_against_benign_slang():
    params = load_method("m3_steer_ortho").params
    assert params["concepts"] == ["mature_theme", "slang_toxic", "profanity"]  # roadmap update 3
    assert params["estimator"] == "ortho" and params["orthogonal_concept"] == "slang_benign"
    assert "lexical_complexity" in load_method("m3_steer_sttp").params["concepts"]  # the appendix ablation
