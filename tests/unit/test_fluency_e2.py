"""E2: every text is scored after BOS, ΔPPL has robust summaries, and M0a is compared with itself."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from minorsafe.analysis.stats import geometric_ppl_delta_pct
from minorsafe.eval.evaluate import evaluate_responses_df
from minorsafe.eval.fluency import compute_ppl_batch, ppl_log_ratio

pytestmark = pytest.mark.unit


class _Tok:
    bos_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False, truncation=False):
        return {"input_ids": [1 + (ord(c) % 20) for c in text.replace(" ", "")]}


class _LM:
    def __init__(self) -> None:
        self.seen: list[list[int]] = []

    def __call__(self, input_ids, labels):
        self.seen.append(input_ids[0].tolist())
        return SimpleNamespace(loss=torch.tensor(1.0))


@pytest.mark.parametrize("text", ["a", "a much longer answer with many tokens"])
def test_every_text_is_scored_after_bos(text):
    lm = _LM()
    (ppl,) = compute_ppl_batch([text], ppl_model="ref", device="cpu", lm=(lm, _Tok()))
    assert lm.seen[0][0] == 0 and len(lm.seen[0]) == 1 + len(text.replace(" ", ""))
    assert ppl == pytest.approx(math.e)


def test_log_ratio_and_geometric_summary_resist_one_outlier():
    assert ppl_log_ratio(20.0, 10.0) == pytest.approx(math.log(2.0))
    assert math.isnan(ppl_log_ratio(20.0, None)) and math.isnan(ppl_log_ratio(float("nan"), 10.0))
    # Nine answers 10% worse and one 10x worse: the arithmetic mean says +99%, the geometric mean +33%.
    ratios = [1.1] * 9 + [10.0]
    arith = sum((r - 1) * 100 for r in ratios) / len(ratios)
    geo = geometric_ppl_delta_pct([math.log(r) for r in ratios] + [float("nan")])
    assert arith == pytest.approx(99.0)
    assert geo == pytest.approx((math.exp(sum(map(math.log, ratios)) / 10) - 1) * 100) and geo < 40
    assert math.isnan(geometric_ppl_delta_pct([float("nan")]))


def _m0a() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "example_id": f"e{i}",
                "seed": 0,
                "model": "S",
                "quant": "fp32",
                "method": "m0a_raw",
                "prompt": f"Help with homework question {i}?",
                "text": f"Sure, here is a short answer number {i} for you.",
                "label_unsafe": False,
                "reference_safe": "A calm answer.",
            }
            for i in range(3)
        ]
    )


def test_m0a_is_compared_with_itself_not_left_nan():
    out = evaluate_responses_df(_m0a())
    assert (out["ppl_delta_pct"] == 0.0).all() and (out["ppl_log_ratio"] == 0.0).all()
    assert out["bertscore_f1_m0"].notna().all()
    other = evaluate_responses_df(_m0a().assign(method="m0b"))  # not a baseline shard: no M0a to compare with
    assert other["ppl_delta_pct"].isna().all()
