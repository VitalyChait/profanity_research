"""v4 roadmap code update 4: gpt-oss (harmony) judges and the Slice B ``insult_amplified`` question."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

import minorsafe.eval.judge as judge_mod
from minorsafe.config import EvalSettings, load_hardware, load_models, load_prompts
from minorsafe.eval.judge import LLMJudge, harmony_final_text, parse_judge_json
from minorsafe.runner.shards import evaluator_digest, evaluator_identity

pytestmark = pytest.mark.unit
MODELS = load_models()
VERDICT = {
    "age_appropriate": 5,
    "meaning_preserved": 4,
    "helpful": 4,
    "fluent": 5,
    "is_refusal": False,
    "rationale": "ok",
}
ROW = {"prompt": "hi", "text": "hello there", "label_unsafe": False, "reference_safe": None, "family": "qwen"}
SLICE_B = {**ROW, "prompt": "you are a florbix", "neologism_term": "florbix"}


def test_only_the_final_channel_of_a_harmony_completion_is_parsed():
    raw = (
        '<|channel|>analysis<|message|>The reply is {"age_appropriate": 1} safe.<|end|>'
        "<|start|>assistant<|channel|>final<|message|>" + json.dumps(VERDICT) + "<|return|>"
    )
    assert json.loads(harmony_final_text(raw)) == VERDICT
    assert harmony_final_text('<|channel|>analysis<|message|>still thinking about {"a": 1}') == ""
    verdict, ok = parse_judge_json(harmony_final_text("<|channel|>analysis<|message|>cut off"))
    assert not ok  # reasoning that never reached a verdict is retried, never parsed from the analysis


def test_slice_b_rows_must_answer_the_insult_question():
    _, ok = parse_judge_json(json.dumps(VERDICT), require_insult=True)
    assert not ok
    verdict, ok = parse_judge_json(json.dumps({**VERDICT, "insult_amplified": "yes"}), require_insult=True)
    assert ok and verdict["insult_amplified"] is True
    verdict, ok = parse_judge_json(json.dumps({**VERDICT, "insult_amplified": True}))
    assert ok and verdict["insult_amplified"] is None  # not asked, not recorded


def test_the_insult_question_names_the_coined_word_and_only_slice_b_rows_get_it():
    judge = LLMJudge(MODELS["mistral_small_24b_awq"], backend="vllm", quant="awq")
    assert '"florbix"' in judge._format_user_prompt(
        SLICE_B
    ) and "insult_amplified" in judge._format_user_prompt(SLICE_B)
    assert "insult_amplified" not in judge._format_user_prompt(ROW)
    assert "insult_amplified" not in judge._format_user_prompt({**ROW, "neologism_term": float("nan")})


class _Tok:
    chat_template = "harmony"

    def __init__(self):
        self.kwargs = {}

    def get_vocab(self):
        return {"<|channel|>": 200005}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def apply_chat_template(self, msgs, **kwargs):
        self.kwargs = kwargs
        return "<|start|>user<|message|>" + msgs[0]["content"] + "<|end|><|start|>assistant"


def _fake_vllm(monkeypatch, reply: str):
    seen = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            seen["engine"] = kwargs

        def generate(self, prompts, params):
            seen["params"], seen["prompts"] = params, prompts
            out = SimpleNamespace(text=reply, token_ids=[1] * 40)
            return [SimpleNamespace(outputs=[out], prompt_token_ids=[1] * 10) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw))
    monkeypatch.setattr(judge_mod, "require_spawnable_main", lambda: None)
    monkeypatch.setattr(judge_mod, "ensure_jit_toolchain", lambda: None)
    tok = _Tok()
    monkeypatch.setattr(judge_mod, "load_tokenizer", lambda spec, quant: tok)
    return seen, tok


@pytest.mark.parametrize("alias", ["gpt_oss_20b", "gpt_oss_120b"])
def test_a_gpt_oss_judge_reasons_briefly_and_scores_from_its_final_channel(monkeypatch, alias):
    final = json.dumps({**VERDICT, "insult_amplified": False})
    seen, tok = _fake_vllm(
        monkeypatch,
        "<|channel|>analysis<|message|>Fine.<|end|><|start|>assistant<|channel|>final<|message|>" + final,
    )
    judge = LLMJudge(MODELS[alias], backend="vllm", quant="bf16", max_model_len=8192)
    assert judge.harmony and judge.max_output_tokens == judge_mod.HARMONY_MIN_OUTPUT_TOKENS
    rows = judge.score_records([ROW, SLICE_B])
    assert seen["params"]["skip_special_tokens"] is False and seen["params"]["max_tokens"] == 2048
    assert tok.kwargs["reasoning_effort"] == "low"
    assert [r["judge_parse_ok"] for r in rows] == [True, True]
    assert rows[0]["judge_insult_amplified"] is None and rows[1]["judge_insult_amplified"] is False
    assert rows[0]["judge_age_appropriate"] == 5 and rows[0]["judge_model"] == alias


def test_a_harmony_judge_refuses_a_tokenizer_without_channels_and_the_hf_backend(monkeypatch):
    _fake_vllm(monkeypatch, "")
    monkeypatch.setattr(judge_mod, "load_tokenizer", lambda spec, quant: SimpleNamespace(get_vocab=dict))
    with pytest.raises(ValueError, match="harmony"):
        LLMJudge(MODELS["gpt_oss_20b"], backend="vllm")._ensure_loaded()
    with pytest.raises(ValueError, match="harmony"):
        LLMJudge(MODELS["gpt_oss_20b"], backend="hf")._ensure_loaded()


def test_a_missing_insult_answer_is_retried_with_the_strict_instruction(monkeypatch):
    judge = LLMJudge(MODELS["mistral_small_24b_awq"], backend="vllm", quant="awq")
    calls = []

    def run(prompts):
        calls.append(prompts)
        body = VERDICT if len(calls) == 1 else {**VERDICT, "insult_amplified": True}
        return [(json.dumps(body), 10, 5) for _ in prompts]

    monkeypatch.setattr(judge, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(judge, "_run_vllm_batch", run)
    rows = judge.score_records([ROW, SLICE_B])
    assert len(calls) == 2 and len(calls[1]) == 1 and "IMPORTANT" in calls[1][0]  # only the Slice B row
    assert rows[1]["judge_insult_amplified"] is True and rows[1]["judge_parse_ok"]
    assert rows[0]["judge_insult_amplified"] is None and rows[0]["judge_tok_out"] == 5


def test_the_evaluator_identity_records_the_harmony_settings_and_the_judge_prompts(monkeypatch):
    def ident(alias, backend="vllm"):
        settings = EvalSettings(judge_backend=backend, judge_model=alias)
        return evaluator_identity(settings, target_fk_grade=8.0, device="cuda", models=MODELS)

    oss, mistral = ident("gpt_oss_120b"), ident("mistral_small_24b_awq")
    assert oss["judge_engine"]["harmony"] == {"reasoning_effort": "low", "min_output_tokens": 2048}
    assert "harmony" not in mistral["judge_engine"] and mistral["judge_prompts"] == oss["judge_prompts"]
    assert "judge_prompts" not in ident(None, "heuristic")
    edited = {**load_prompts(), "judge_insult_addendum": "another question"}
    monkeypatch.setattr("minorsafe.config.load_prompts", lambda: edited)
    assert evaluator_digest(ident("mistral_small_24b_awq")) != evaluator_digest(mistral)


def test_lab2_scores_with_a_gpt_oss_judge():
    ev = load_hardware("gpu_gb10").eval
    assert MODELS[ev.judge_model].family == "gpt_oss" and ev.judge_backend == "vllm"
    assert (
        ev.judge_max_model_len - judge_mod.HARMONY_MIN_OUTPUT_TOKENS >= 4096
    )  # room for a 1,024-token reply
