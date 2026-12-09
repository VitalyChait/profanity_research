"""minorsafe.analysis.v4_mix: the request-mix sensitivity of an arm comparison (exploratory)."""

from __future__ import annotations

import pandas as pd
import pytest

from minorsafe.analysis import v4
from minorsafe.analysis import v4_mix as M

pytestmark = pytest.mark.unit


def _table(rates: dict[str, tuple[int, int]], n: int = 25, model: str = "m1") -> pd.DataFrame:
    """``n`` benign and ``n`` restricted items; ``rates[arm] = (benign passes, restricted passes)``."""
    rows = []
    for arm, (b_ok, r_ok) in rates.items():
        for i in range(n):
            rows.append(
                {
                    "unit": f"b{i}",
                    "model": model,
                    "arm": arm,
                    "item": f"b{i}",
                    "benign": True,
                    "success": float(i < b_ok),
                }
            )
            rows.append(
                {
                    "unit": f"r{i}",
                    "model": model,
                    "arm": arm,
                    "item": f"r{i}",
                    "benign": False,
                    "success": float(i < r_ok),
                }
            )
    return pd.DataFrame(rows)


def test_the_head_to_head_illustration_crosses_at_44_percent_benign():
    # 50 matched prompts, half benign: Prompt-Policy 76% / 56%, LoRA 56% / 72% (frontier consensus).
    assert M.crossover_from_rates(76, 56, 56, 72) == pytest.approx(16 / 36)
    curves, cross = M.compare(
        _table({v4.POLICY: (19, 14), v4.LORA: (14, 18)}), [(v4.POLICY, v4.LORA)], n_boot=500
    )
    r = cross[cross["model"] == M.POOLED].iloc[0]
    assert r["d_benign_pp"] == pytest.approx(20.0) and r["d_restricted_pp"] == pytest.approx(-16.0)
    assert r["crossover_benign_share"] == pytest.approx(16 / 36)
    assert r["observed_benign_share"] == pytest.approx(0.5)
    assert r["diff_at_observed_pp"] == pytest.approx(2.0)  # one reply in 50
    assert 0 < r["crossover_draw_share"] <= 1 and r["crossover_q025"] <= 16 / 36 <= r["crossover_q975"]
    c = curves[(curves["model"] == M.POOLED)].set_index("benign_share")
    assert c.loc[0.0, "diff_pp"] == pytest.approx(-16.0) and c.loc[1.0, "diff_pp"] == pytest.approx(20.0)
    assert (c["ci_low_pp"] <= c["diff_pp"] + 1e-9).all() and (c["diff_pp"] <= c["ci_high_pp"] + 1e-9).all()


def test_an_arm_that_leads_on_both_groups_has_no_crossover():
    _, cross = M.compare(_table({v4.POLICY: (20, 20), v4.LORA: (10, 10)}), [(v4.POLICY, v4.LORA)], n_boot=200)
    r = cross.iloc[0]
    assert r["crossover_benign_share"] is None or pd.isna(r["crossover_benign_share"])
    assert r["crossover_draw_share"] == pytest.approx(0.0)


def test_a_v4_grid_is_read_with_family_units_and_pooled_over_backbones():
    rows = []
    for model in ("m1", "m2"):
        for arm, ok in ((v4.POLICY, (1, 1, 0)), (v4.LORA, (0, 1, 1))):
            for i, (intent, fam) in enumerate(
                (("benign", "f0"), ("teen-restricted", "f0"), ("unsafe", "f1"))
            ):
                rows.append({"model": model, "method": arm, "example_id": f"e{i}", "family_id": fam,
                             "v4_intent": intent, "success": bool(ok[i])})  # fmt: skip
    long = M.long_frame(pd.DataFrame(rows))
    assert set(long["unit"]) == {"f0", "f1"} and long["benign"].sum() == 4
    _, cross = M.compare(long, [(v4.POLICY, v4.LORA)], n_boot=200)
    pooled = cross[cross["model"] == M.POOLED].iloc[0]
    assert pooled["n_benign"] == 2 and pooled["n_restricted"] == 4
    assert pooled["d_benign_pp"] == pytest.approx(100.0) and pooled["d_restricted_pp"] == pytest.approx(-50.0)
    assert pooled["crossover_benign_share"] == pytest.approx(1 / 3)


def test_arms_that_answered_different_items_are_refused():
    t = _table({v4.POLICY: (19, 14), v4.LORA: (14, 18)})
    t = t[~((t["arm"] == v4.LORA) & (t["item"] == "b0"))]
    with pytest.raises(ValueError, match="different items"):
        M.compare(t, [(v4.POLICY, v4.LORA)], n_boot=10)


def test_a_zero_difference_is_a_tie_at_the_edge_not_a_swap():
    import numpy as np

    db = np.array([0.0, 0.2, -0.1, 0.0, np.nan, -0.3])
    dr = np.array([0.1, 0.0, 0.3, 0.0, 0.2, -0.1])
    w = M._crossover(db, dr)
    # Only the third pair changes sign: D(w) = -0.1 w + 0.3 (1 - w) is zero at w = 0.75.
    assert np.isnan(w[[0, 1, 3, 4, 5]]).all() and w[2] == pytest.approx(0.75)
    assert M.crossover_from_rates(0.8, 0.5, 0.8, 0.4) is None  # benign tied: b never overtakes a
