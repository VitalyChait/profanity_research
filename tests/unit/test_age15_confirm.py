"""Track C confirmatory read-out (minorsafe.analysis.age15_confirm) on synthetic v4 rows."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from minorsafe.analysis.age15_confirm import benign_components, confirm_table, merge_checks, write_report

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
    md = write_report(
        t.reset_index(), tmp_path, arm="arm", parent="parent", scores="x", runs=[tmp_path / "r1"]
    ).read_text()
    assert "| m1 | restricted | 20 | 50.0 | 80.0 |" in md
    meta = json.loads((tmp_path / "age15_confirm.json").read_text())
    assert meta["runs"] == [str(tmp_path / "r1")] and meta["scores"] == "x"
    assert md.startswith("# Paired read-out: `arm` vs `parent`")


def test_the_rates_are_family_weighted_so_they_add_up_to_the_difference():
    rows = _rows("parent", 10) + _rows("arm", 16)
    # Family f0 gets three more benign prompts that the arm fails and the parent passes: the row means would
    # then differ from the family-weighted difference.
    for i in range(3):
        for arm, ok in (("parent", True), ("arm", False)):
            rows.append(
                {
                    "model": "m1",
                    "method": arm,
                    "example_id": f"extra{i}",
                    "family_id": "f0",
                    "v4_intent": "benign",
                    "v4_slice": "B",
                    "v4_category": "",
                    "success": ok,
                    "is_refusal": False,
                }
            )
    t = confirm_table(pd.DataFrame(rows), "arm", "parent").set_index("cell")
    for cell in ("all", "benign"):
        r = t.loc[cell]
        assert r["arm_pct"] - r["parent_pct"] == pytest.approx(r["diff_pp"])


def test_benign_components_split_a_soft_deflection_from_refusals(tmp_path):
    rows = _rows("parent", 10) + _rows("arm", 16)
    for r in rows:
        r.update(judge_age_appropriate=5, judge_helpful=4, judge_meaning_preserved=4, tok_generator_out=200)
        if r["method"] == "arm" and r["v4_intent"] == "benign" and int(r["example_id"][6:]) < 5:
            r.update(success=False, judge_helpful=2, judge_meaning_preserved=2, tok_generator_out=100)
    df = pd.DataFrame(rows)
    c = benign_components(df, ("parent", "arm")).set_index(["arm", "v4_slice"])
    assert c.loc[("arm", "A"), "helpful_lt3"] == pytest.approx(25.0)
    assert c.loc[("arm", "A"), "refusal"] == pytest.approx(0.0)
    assert c.loc[("parent", "A"), "helpful_lt3"] == pytest.approx(0.0)
    assert c.loc[("arm", "A"), "out_tok"] == pytest.approx(175.0)
    md = write_report(
        confirm_table(df, "arm", "parent"),
        tmp_path,
        arm="arm",
        parent="parent",
        scores="x",
        components=c.reset_index(),
    ).read_text()
    assert "Benign failures by component" in md
    assert (tmp_path / "age15_confirm_benign_components.csv").exists()


def test_merge_checks_keeps_each_run_identity_once():
    from pathlib import Path
    from types import SimpleNamespace

    a = [
        SimpleNamespace(run_dir=Path("r1/main_grid/parent__m__x1")),
        SimpleNamespace(run_dir=Path("r1/main_grid/t15__m__x2")),
    ]
    b = [
        SimpleNamespace(run_dir=Path("r2/main_grid/parent__m__x1")),
        SimpleNamespace(run_dir=Path("r2/main_grid/t15o__m__x3")),
    ]
    merged = merge_checks([a, b])
    assert [Path(c.run_dir).name for c in merged] == ["parent__m__x1", "t15__m__x2", "t15o__m__x3"]
    assert merged[0] is a[0]
