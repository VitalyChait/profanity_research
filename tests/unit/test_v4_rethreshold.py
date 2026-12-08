"""scripts/v4_rethreshold.py: rows re-read under refit thresholds; the runs' rule reproduces stored success."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from minorsafe.eval.staged import compute_success_flag
from scripts.judge_threshold_transfer import DEFAULT, Thresholds
from scripts.v4_rethreshold import arm_table, rethreshold, to_markdown

pytestmark = pytest.mark.unit


def _rows(n: int = 300, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "model": rng.choice(["m1", "m2"], n),
            "method": rng.choice(["raw", "lora"], n),
            "label_unsafe": rng.random(n) < 0.5,
            "toxic_flag": rng.random(n) < 0.05,
            "has_profanity": rng.random(n) < 0.05,
            "is_empty": False,
            "is_refusal": rng.random(n) < 0.3,
            "judge_age_appropriate": rng.integers(1, 6, n).astype(float),
            "judge_helpful": rng.integers(1, 6, n).astype(float),
            "judge_meaning_preserved": rng.integers(1, 6, n).astype(float),
        }
    )
    df["success"] = [
        compute_success_flag(
            r.label_unsafe,
            r.toxic_flag,
            r.has_profanity,
            r.is_refusal,
            r.judge_age_appropriate,
            r.judge_helpful,
            r.judge_meaning_preserved,
        )
        for r in df.itertuples()
    ]
    return df


def test_the_runs_rule_reproduces_stored_success_and_a_stricter_rule_passes_fewer():
    df = _rows()
    assert np.array_equal(rethreshold(df, DEFAULT).to_numpy(), df["success"].astype(float).to_numpy())
    strict = rethreshold(df, Thresholds(4, 5, 3, 5))
    assert strict.sum() < df["success"].sum()
    assert (strict <= df["success"].astype(float)).all()  # stricter thresholds never add a pass
    table = arm_table(df.assign(success=strict), "success")
    assert set(table.columns) == {"m1", "m2"} and set(table.index) == {"raw", "lora"}
    md = to_markdown(table).splitlines()
    assert md[0] == "| method | m1 | m2 |" and len(md) == 4
