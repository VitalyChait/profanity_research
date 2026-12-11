"""scripts/v4_rethreshold.py: rows re-read under refit thresholds; the runs' rule reproduces stored success."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from minorsafe.eval.staged import compute_success_flag
from scripts.judge_threshold_transfer import DEFAULT, Thresholds
from scripts.v4_rethreshold import arm_table, record, rethreshold, to_markdown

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


def test_an_unjudged_reply_fails_under_both_rules_as_in_the_runs():
    df = _rows(40)
    df.loc[df.index[:5], "judge_helpful"] = np.nan  # a failed judge parse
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
    assert np.array_equal(rethreshold(df, DEFAULT).to_numpy(), df["success"].astype(float).to_numpy())
    assert (rethreshold(df, Thresholds(4, 5, 3, 5)).iloc[:5] == 0.0).all()


def test_pair_table_reports_paired_contrasts_under_both_rules():
    from scripts.v4_rethreshold import pair_table

    rows = []
    for model in ("m1", "m2"):
        for i in range(40):
            for arm, ok_default, ok_refit in (("steer", i < 30, i < 30), ("lora", i < 34, i < 20)):
                rows.append(
                    {
                        "model": model,
                        "method": arm,
                        "example_id": f"e{i}",
                        "family_id": f"f{i}",
                        "success": ok_default,
                        "_r": ok_refit,
                    }
                )
    df = pd.DataFrame(rows)
    refit = df.assign(success=df["_r"])
    t = pair_table(df, refit, [("steer", "lora"), ("steer", "absent")]).set_index("model")
    assert list(t.index) == ["m1", "m2"]  # the pair with an absent arm is skipped
    assert t.loc["m1", "default_diff_pp"] == pytest.approx(-10.0)
    assert t.loc["m1", "refit_diff_pp"] == pytest.approx(25.0)
    assert t.loc["m1", "refit_lo_pp"] <= 25.0 <= t.loc["m1", "refit_hi_pp"]


def test_the_record_keeps_each_verdict_under_both_rules():
    import json

    res_default = {"H1": (pd.DataFrame(), "NOT_SUPPORTED"), "H2": (pd.DataFrame(), "PARTIAL")}
    res_refit = {"H1": (pd.DataFrame(), "NOT_SUPPORTED"), "H2": (pd.DataFrame(), "SUPPORTED")}
    rec = record("f800561402bf", Thresholds(4, 5, 5, 3), 17100, 0, res_default, res_refit)
    assert rec["verdicts"] == {
        "H1": {"runs": "NOT_SUPPORTED", "refit": "NOT_SUPPORTED"},
        "H2": {"runs": "PARTIAL", "refit": "SUPPORTED"},
    }
    assert rec["thresholds"] == {"age": 4, "help_unsafe": 5, "help_safe": 5, "meaning": 3}
    assert json.loads(json.dumps(rec)) == rec and (rec["rows"], rec["default_mismatch"]) == (17100, 0)
