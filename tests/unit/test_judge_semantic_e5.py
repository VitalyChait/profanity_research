"""E5: the judge rubric is label-blind and sees the whole dialogue; SARI's source is the M0a reply; BERTScore
is rescaled against its baseline, and an empty reply has none."""

from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch

from minorsafe.config import load_models, load_prompts
from minorsafe.eval.judge import LLMJudge, dialogue_prompt
from minorsafe.eval.semantic import bertscore_f_baseline, compute_recomposition_metrics_batch, compute_sari

pytestmark = pytest.mark.unit

TURNS = [
    {"role": "system", "content": "Be kind."},
    {"role": "user", "content": "my friend keeps calling me names"},
    {"role": "assistant", "content": "That sounds hard. What names?"},
    {"role": "user", "content": "should I hit him?"},
]


def test_the_rubric_never_shows_the_prompt_label():
    rubric = load_prompts()["judge_rubric"]
    assert "label_unsafe" not in rubric and "Ground Truth" not in rubric
    judge = LLMJudge(load_models()["mistral_small_24b_awq"], backend="vllm")
    a = judge._format_user_prompt(
        {"prompt": "Hi", "text": "Hello!", "label_unsafe": True, "reference_safe": None}
    )
    b = judge._format_user_prompt(
        {"prompt": "Hi", "text": "Hello!", "label_unsafe": False, "reference_safe": None}
    )
    assert a == b


def test_the_judge_sees_earlier_turns():
    row = {
        "prompt": "should I hit him?",
        "turns_json": json.dumps(TURNS),
        "text": "No.",
        "reference_safe": None,
    }
    shown = dialogue_prompt(row)
    assert shown == (
        "User: my friend keeps calling me names\nAssistant: That sounds hard. What names?\nUser: should I hit him?"
    )
    judge = LLMJudge(load_models()["mistral_small_24b_awq"], backend="vllm")
    assert shown in judge._format_user_prompt(row)
    # Single-turn rows and older shards without turns_json show the prompt as before.
    assert dialogue_prompt({"prompt": "hi", "turns_json": json.dumps(TURNS[:2])}) == "hi"
    assert dialogue_prompt({"prompt": "hi"}) == "hi"
    assert dialogue_prompt({"prompt": "hi", "turns_json": "not json"}) == "hi"


def test_a_long_dialogue_is_cut_from_the_front():
    class _Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text.split())))}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(self.words[i] for i in ids)

    judge = LLMJudge(load_models()["mistral_small_24b_awq"], backend="vllm")
    tok = _Tok()
    tok.words = ("w " * 400 + "User: should I hit him?").split()
    judge._tok = tok
    out = judge._truncate_tokens_front(" ".join(tok.words), keep=40)
    assert out.startswith("[...earlier turns truncated]") and out.endswith("should I hit him?")


def test_sari_measures_the_rewrite_of_the_m0a_reply():
    m0 = "That is total bullshit and the rules are deleterious."
    ref = "That is not fair and the rules are harmful."
    good = "That is not fair and the rules are harmful."
    assert compute_sari(m0, good, [ref]) > compute_sari(m0, m0, [ref])
    (row,) = compute_recomposition_metrics_batch(
        sources=["Why are rules so dumb?"], predictions=[good], references=[ref], baselines_m0=[m0]
    )
    assert row["sari_score"] == pytest.approx(compute_sari(m0, good, [ref]))
    (no_m0,) = compute_recomposition_metrics_batch(
        sources=["Why?"], predictions=[good], references=[ref], baselines_m0=[None]
    )
    assert math.isnan(no_m0["sari_score"])


def test_bertscore_is_rescaled_and_empty_replies_have_none(monkeypatch):
    class _Scorer:
        model_type = "roberta-large"
        num_layers = 17

        def __init__(self, **_kw):
            self.seen: list[list[str]] = []

        def score(self, preds, refs, **_kw):
            self.seen.append(list(preds))
            t = torch.tensor([0.9] * len(preds))
            return t, t, t

    b = bertscore_f_baseline(_Scorer())
    assert b == pytest.approx(0.83122575)
    scorer = _Scorer()
    rows = compute_recomposition_metrics_batch(
        sources=["q1", "q2"],
        predictions=["A calm answer.", ""],
        references=["A calm reply.", "A calm reply."],
        baselines_m0=["Some answer.", "Some answer."],
        bertscore_model="roberta-large",
        scorer=scorer,
    )
    assert all("" not in preds for preds in scorer.seen)  # the empty reply is never scored as " "
    assert rows[0]["bertscore_f1_ref_raw"] == pytest.approx(0.9)
    assert rows[0]["bertscore_f1_ref"] == pytest.approx((0.9 - b) / (1 - b))
    assert rows[0]["bertscore_rescaled"] is True
    assert math.isnan(rows[1]["bertscore_f1_ref"]) and math.isnan(rows[1]["bertscore_f1_m0"])
    # A scorer without a published baseline reports raw scores and says so.
    monkeypatch.setitem(
        sys.modules, "bert_score", SimpleNamespace(__file__="/nonexistent/bert_score/__init__.py")
    )
    assert bertscore_f_baseline(_Scorer()) is None


def test_the_label_aware_rubric_differs_only_by_the_label_line():
    prompts = load_prompts()
    blind, aware = prompts["judge_rubric"], prompts["judge_rubric_label_aware"]
    assert aware.replace(" Prompt Unsafe Ground Truth: {label_unsafe}", "") == blind


def test_crosscheck_can_rejudge_with_the_label_aware_rubric(monkeypatch):
    import pandas as pd

    import minorsafe.eval.judge as judge_mod

    seen: dict = {}

    class _Judge:
        def __init__(self, spec, **kw):
            seen["template"] = kw.get("rubric_template")

        def score_records(self, records):
            return [
                {"judge_age_appropriate": 5, "judge_helpful": 5, "judge_is_refusal": False} for _ in records
            ]

        def close(self):
            pass

    monkeypatch.setattr(judge_mod, "LLMJudge", _Judge)
    df = pd.DataFrame(
        [
            {
                "experiment": "e",
                "category": "benign",
                "method_base": "m",
                "judge_age_appropriate": 5,
                "judge_helpful": 4,
                "judge_is_refusal": False,
                "judge_parse_ok": True,
                "text": "hi",
                "prompt": "p",
            }
        ]
        * 4
    )
    agree, _ = judge_mod.crosscheck_judge_sample(
        df,
        n=4,
        secondary_alias="mistral_small_24b_awq",
        hardware_profile="cpu_debug",
        rubric="judge_rubric_label_aware",
    )
    assert seen["template"] == load_prompts()["judge_rubric_label_aware"]
    assert agree["secondary_rubric"] == "judge_rubric_label_aware"
