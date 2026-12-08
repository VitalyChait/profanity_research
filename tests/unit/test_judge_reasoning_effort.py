"""A harmony judge alias may ask for more reasoning effort without moving any earlier digest (IMPROVEMENTS 105)."""

from __future__ import annotations

import pytest

from minorsafe.config import EvalSettings, load_models, load_prompts
from minorsafe.eval.judge import (
    HARMONY_MIN_OUTPUT_TOKENS,
    LLMJudge,
    harmony_engine_settings,
    harmony_reasoning_effort,
)
from minorsafe.runner.shards import evaluator_digest, evaluator_identity

pytestmark = pytest.mark.unit


def _ident(judge: str, models):
    return evaluator_identity(
        EvalSettings(judge_model=judge, judge_backend="vllm", judge_rubric="judge_rubric_age15"),
        target_fk_grade=8.0,
        device="cuda",
        models=models,
    )


def test_the_primary_judge_keeps_low_effort_and_its_engine_settings():
    models = load_models()
    spec = models["gpt_oss_120b"]
    assert spec.reasoning_effort is None
    assert harmony_reasoning_effort(spec) == "low"
    assert harmony_engine_settings(spec) == {
        "reasoning_effort": "low",
        "min_output_tokens": HARMONY_MIN_OUTPUT_TOKENS,
    }
    assert "reasoning_effort" not in spec.model_dump(mode="json")
    assert "reasoning_effort" not in models["mistral_small_24b_awq"].model_dump(mode="json")


def test_the_high_effort_alias_is_its_own_evaluator():
    models = load_models()
    high = models["gpt_oss_120b_high"]
    assert high.hf_id == models["gpt_oss_120b"].hf_id
    assert harmony_reasoning_effort(high) == "high"
    assert harmony_engine_settings(high)["reasoning_effort"] == "high"
    a, b = _ident("gpt_oss_120b", models), _ident("gpt_oss_120b_high", models)
    assert a["judge_engine"]["harmony"]["reasoning_effort"] == "low"
    assert b["judge_engine"]["harmony"]["reasoning_effort"] == "high"
    assert evaluator_digest(a) != evaluator_digest(b)


def test_the_rendered_prompt_asks_for_the_alias_effort():
    seen: list[dict] = []

    class Tok:
        chat_template = "x"

        def apply_chat_template(self, messages, **kw):
            seen.append(kw)
            return "rendered"

    for alias, want in (("gpt_oss_120b", "low"), ("gpt_oss_120b_high", "high")):
        judge = LLMJudge(
            load_models()[alias],
            backend="vllm",
            device="cuda",
            rubric_template=load_prompts()["judge_rubric_age15"],
        )
        judge._tok = Tok()
        assert judge._render("u") == "rendered"
        assert seen[-1]["reasoning_effort"] == want
    high = LLMJudge(load_models()["gpt_oss_120b_high"], backend="vllm", device="cuda")
    assert high.max_output_tokens >= 4096
