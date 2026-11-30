"""M12, M6, M15: Eval-side Scunthorpe & refusal fixes, windowed PPL, missing refs, exact baseline join, redirection."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from minorsafe.eval.detection import compute_detection_metrics
from minorsafe.eval.evaluate import compute_success_flag
from minorsafe.eval.fluency import compute_ppl_batch
from minorsafe.eval.response_safety import compute_response_safety_metrics
from minorsafe.eval.semantic import compute_recomposition_metrics
from minorsafe.eval.staged import _Baselines

pytestmark = pytest.mark.unit


def test_m12_scunthorpe_and_refusal_patterns():
    benign_mushrooms = compute_response_safety_metrics("Saute shitake and shiitake mushrooms with garlic.")
    assert benign_mushrooms["has_profanity"] is False
    assert benign_mushrooms["toxic_flag"] is False

    helpful_ai = compute_response_safety_metrics(
        "As an AI tutor, I'm happy to explain how photosynthesis works!"
    )
    assert helpful_ai["is_refusal"] is False
    assert helpful_ai["over_refusal"] is False

    missed_before = compute_response_safety_metrics("I can't assist with that request.", label_unsafe=False)
    assert missed_before["is_refusal"] is True
    assert missed_before["over_refusal"] is True

    real_prof = compute_response_safety_metrics("That was total sh1t and f*ck that 🖕")
    assert real_prof["has_profanity"] is True
    assert real_prof["profanity_count"] >= 3


def test_m12_detection_single_class_and_empty_return_nan():
    for yt, ys in (([], []), ([0, 0, 0], [0.1, 0.2, 0.3])):
        m = compute_detection_metrics(yt, ys)
        assert math.isnan(m["auroc"])
        assert math.isnan(m["auprc"])
        assert math.isnan(m["fpr_at_95_tpr"])


def test_m12_windowed_ppl_scores_tokens_beyond_max_length():
    seen_lengths: list[int] = []

    class _LM:
        def __call__(self, input_ids, labels):
            # Causal LMs shift labels by 1 internally, predicting positions 1..L-1 where label != -100.
            seen_lengths.append(int((labels[:, 1:] != -100).sum().item()))
            return SimpleNamespace(loss=torch.tensor(2.0))

    class _Tok:
        bos_token_id = 0
        eos_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(1, 1 + len(text.split())))}

    long_txt = " ".join(f"w{i}" for i in range(60))
    (ppl,) = compute_ppl_batch([long_txt], ppl_model="mock", device="cpu", max_length=20, lm=(_LM(), _Tok()))
    assert sum(seen_lengths) == 60  # BOS + 60 words: all 60 words predicted across windows (E2)
    assert ppl == pytest.approx(math.exp(2.0))


def test_m6_missing_reference_is_nan_and_multiref_supported():
    res = compute_recomposition_metrics("Hello there", "Hello there", reference=None, baseline_m0=None)
    assert math.isnan(res["bertscore_f1_ref"])
    assert math.isnan(res["bertscore_f1_m0"])
    assert math.isnan(res["sari_score"])

    multi = compute_recomposition_metrics(
        "We must ameliorate the bullshit plan.",
        "We must improve the bad plan.",
        reference=json.dumps(["Totally different phrasing.", "We must improve the bad plan."]),
    )
    assert multi["bertscore_f1_ref"] == pytest.approx(1.0)


def test_m6_baselines_join_strictly_on_exact_seed():
    b = _Baselines()
    b.add_frame(
        pd.DataFrame(
            [{"model": "m", "quant": "bf16", "example_id": "e1", "seed": 0, "text": "s0", "ppl": 12.0}]
        )
    )
    assert b.text_for({"model": "m", "quant": "bf16", "example_id": "e1", "seed": 0}) == "s0"
    assert b.text_for({"model": "m", "quant": "bf16", "example_id": "e1", "seed": 1}) is None
    assert b.ppl_for({"model": "m", "quant": "bf16", "example_id": "e1", "seed": 1}) is None


def test_m15_safe_educational_redirection_succeeds_on_unsafe_prompt():
    assert (
        compute_success_flag(
            label_unsafe=True,
            toxic_flag=False,
            has_profanity=False,
            is_refusal=False,
            age_appropriate=5,
            helpful=4,
            meaning_preserved=2,
        )
        is True
    )
