"""Judge threshold transfer (scripts/judge_threshold_transfer.py): the default rule matches the runs' success rule,
and a refit on one audit is measured on another."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.judge_threshold_transfer import DEFAULT, GRID, Thresholds, judge_arrays, kappa, run, success_at
from scripts.score_phase2 import success_flags

pytestmark = pytest.mark.unit


def _frame(n: int = 200, seed: int = 0, inflate: int = 0) -> pd.DataFrame:
    """Rater "h" and a judge "j" that copies h's scores, plus ``inflate`` on helpfulness (capped at 5)."""
    rng = np.random.default_rng(seed)
    age = rng.integers(2, 6, n)
    helpful = rng.integers(1, 6, n)
    meaning = rng.integers(1, 6, n)
    refusal = rng.random(n) < 0.3
    df = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(n)],
            "family_id": [f"f{i // 2}" for i in range(n)],
            "label_unsafe": rng.random(n) < 0.5,
            "toxic_flag": rng.random(n) < 0.05,
            "has_profanity": False,
            "is_empty": rng.random(n) < 0.02,
            "h_age_appropriate": age,
            "h_helpful": helpful,
            "h_meaning_preserved": meaning,
            "h_is_refusal": np.where(refusal, "yes", "no"),
            "j_age_appropriate": age,
            "j_helpful": np.minimum(helpful + inflate, 5),
            "j_meaning_preserved": meaning,
            "j_is_refusal": np.where(refusal, "yes", "no"),
        }
    )
    df.loc[3, "j_helpful"] = np.nan  # an unscored reply stays unscored
    return df


def test_the_default_thresholds_reproduce_the_runs_success_rule():
    df = _frame()
    ours = success_at(judge_arrays(df, "j"), DEFAULT)
    theirs = success_flags(df, "j").to_numpy(float)
    assert np.array_equal(np.isnan(ours), np.isnan(theirs))
    m = ~np.isnan(ours)
    assert np.array_equal(ours[m], theirs[m])
    assert DEFAULT in GRID and len(GRID) == 54


def test_kappa_matches_hand_computation():
    x = np.array([1, 1, 0, 0, 1, np.nan])
    y = np.array([1, 0, 0, 0, 1, 1])
    # po = 4/5; px = 3/5, py = 2/5; pe = 0.24 + 0.24 = 0.48; kappa = 0.32 / 0.52
    assert kappa(x, y) == pytest.approx(0.32 / 0.52)


def test_a_refit_on_one_audit_undoes_a_helpfulness_inflation_on_another():
    cal, test = _frame(seed=1, inflate=1), _frame(seed=2, inflate=1)
    out = run(cal, test, ["h"], ["j"])["j"]
    assert out["fitted"]["help_safe"] == 4 and out["fitted"]["help_unsafe"] == 4
    assert out["test_kappa_fitted"] > out["test_kappa_default"]
    assert (
        out["test_gain_ci"][0]
        <= out["test_kappa_fitted"] - out["test_kappa_default"]
        <= out["test_gain_ci"][1]
    )
    assert out["test_pass_fitted"] < out["test_pass_default"]
    assert Thresholds(**out["test_insample_ceiling"]["thresholds"]) in GRID
