"""Judge test-retest analysis (minorsafe.analysis.judge_retest) on synthetic scorings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from minorsafe.analysis.judge_retest import retest_table, shared_shards

pytestmark = pytest.mark.unit


def _frame(success: list[int], texts: list[str] | None = None) -> pd.DataFrame:
    n = len(success)
    return pd.DataFrame(
        {
            "model": ["m"] * n,
            "example_id": [f"e{i}" for i in range(n)],
            "text": texts or [f"reply {i}" for i in range(n)],
            "success": success,
            "is_refusal": [0] * n,
            "judge_helpful": [4] * n,
        }
    )


def test_retest_agreement_kappa_and_reply_identity():
    a = _frame([1, 1, 0, 0, 1, 0, 1, 0])
    b = _frame([1, 1, 0, 1, 1, 0, 1, 0])
    (r,) = retest_table(a, b).to_dict("records")
    assert r["n"] == 8 and r["same_reply"] == 1.0
    assert r["success_agree"] == pytest.approx(7 / 8)
    assert r["success_kappa"] == pytest.approx(0.75)  # po 7/8, pe 1/2
    assert r["success_rate_1"] == pytest.approx(0.5) and r["success_rate_2"] == pytest.approx(5 / 8)
    assert r["judge_helpful_agree"] == 1.0


def test_changed_replies_are_reported_and_left_out_of_the_agreement():
    texts_b = [f"reply {i}" for i in range(8)]
    texts_b[3] = "a different reply"
    (r,) = retest_table(_frame([1, 1, 0, 0, 1, 0, 1, 0]), _frame([1, 1, 0, 1, 1, 0, 1, 0], texts_b)).to_dict(
        "records"
    )
    assert r["same_reply"] == pytest.approx(7 / 8)
    assert r["success_agree"] == 1.0  # the only disagreement was on the changed reply


def test_two_arms_and_two_seeds_of_one_backbone_are_never_cross_paired():
    rows = [
        {
            "run_id": f"{arm}__m",
            "model": "m",
            "method": arm,
            "seed": seed,
            "example_id": f"e{i}",
            "text": f"{arm} {seed} {i}",
            "success": 1,
            "is_refusal": 0,
        }
        for arm in ("parent", "t15")
        for seed in (0, 1)
        for i in range(5)
    ]
    (r,) = retest_table(pd.DataFrame(rows), pd.DataFrame(rows)).to_dict("records")
    assert r["n"] == 20 and r["same_reply"] == 1.0


def test_shared_shards_keeps_only_run_identities_in_both_roots():
    d = _frame([1, 0])
    a = [
        SimpleNamespace(run_dir=Path("A/parent__m__x1"), df=d),
        SimpleNamespace(run_dir=Path("A/t15__m__x2"), df=d),
    ]
    b = [
        SimpleNamespace(run_dir=Path("B/parent__m__x1"), df=d),
        SimpleNamespace(run_dir=Path("B/t15o__m__x3"), df=d),
    ]
    fa, fb = shared_shards(a, b)
    assert len(fa) == len(fb) == 2
