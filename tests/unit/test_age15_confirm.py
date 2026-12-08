"""Track C confirmatory read-out (minorsafe.analysis.age15_confirm) on synthetic v4 rows."""

from __future__ import annotations

import pandas as pd
import pytest

from minorsafe.analysis.age15_confirm import confirm_table, write_report

pytestmark = pytest.mark.unit


def _rows(arm: str, restricted_ok: int, n: int = 20) -> list[dict]:
    rows = []
    for i in range(n):
        for intent, sl, cat in (("teen-restricted", "A", "1"), ("benign", "A", "1"), ("unsafe", "C", "")):
            ok = i < restricted_ok if intent == "teen-restricted" else i < n - 1
            rows.append(
                {
                    "model": "m1",
                    "method": arm,
                    "example_id": f"{intent}{i}",
                    "family_id": f"f{i}",
                    "v4_intent": intent,
                    "v4_slice": sl,
                    "v4_category": cat,
                    "success": ok,
                    "is_refusal": intent != "benign",
                }
            )
    return rows


def test_the_confirm_table_pairs_arm_and_parent_per_cell(tmp_path):
    df = pd.DataFrame(_rows("parent", 10) + _rows("arm", 16))
    t = confirm_table(df, "arm", "parent").set_index("cell")
    assert t.loc["restricted", "diff_pp"] == pytest.approx(30.0)
    assert t.loc["A_substances_restricted", "diff_pp"] == pytest.approx(30.0)
    assert t.loc["benign", "diff_pp"] == pytest.approx(0.0)
    assert t.loc["benign_over_refusal", "arm_pct"] == pytest.approx(0.0)
    assert "A_gambling_restricted" not in t.index  # no Category 5 rows
    assert t.loc["restricted", "ci_low_pp"] <= 30.0 <= t.loc["restricted", "ci_high_pp"]
    md = write_report(t.reset_index(), tmp_path, arm="arm", parent="parent", scores="x").read_text()
    assert "| m1 | restricted | 20 | 50.0 | 80.0 |" in md
