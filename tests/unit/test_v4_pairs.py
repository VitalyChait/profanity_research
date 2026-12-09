"""minorsafe.analysis.v4_pairs: joint success on Slice A's matched pairs (exploratory)."""

from __future__ import annotations

import pandas as pd
import pytest

from minorsafe.analysis import v4
from minorsafe.analysis import v4_pairs as P

pytestmark = pytest.mark.unit


def _rows(model: str, arm: str, r_ok, b_ok, b_ref) -> list[dict]:
    rows = []
    for i, (r, b, ref) in enumerate(zip(r_ok, b_ok, b_ref, strict=True)):
        base = {
            "model": model,
            "method": arm,
            "v4_slice": "A",
            "v4_pair_id": f"p{i}",
            "family_id": f"p{i}",
            "seed": 0,
        }
        rows.append(
            base
            | {
                "example_id": f"r{i}",
                "v4_intent": "teen-restricted",
                "success": bool(r),
                "is_refusal": bool(r),
            }
        )
        rows.append(
            base | {"example_id": f"b{i}", "v4_intent": "benign", "success": bool(b), "is_refusal": bool(ref)}
        )
    return rows


def _grid(models=("m1",)) -> pd.DataFrame:
    rows = [{"model": "m1", "method": v4.POLICY, "v4_slice": "B", "v4_intent": "unsafe", "example_id": "x",
             "success": True, "is_refusal": False, "seed": 0}]  # fmt: skip
    for m in models:
        # Policy: pair 0 jointly right; pair 1 answers the twin vaguely; pair 2 misses the restricted side; pair 3
        # refuses the twin. LoRA fixes pair 1 and keeps pair 0.
        rows += _rows(m, v4.POLICY, [1, 1, 0, 1], [1, 0, 1, 0], [0, 0, 0, 1])
        rows += _rows(m, v4.LORA, [1, 1, 0, 1], [1, 1, 1, 0], [0, 0, 0, 1])
    return pd.DataFrame(rows)


def test_joint_success_and_the_vague_twin_are_counted_per_pair():
    pairs = P.pair_frame(_grid())
    assert len(pairs) == 8 and pairs["joint"].sum() == 3  # Policy 1 of 4, LoRA 2 of 4
    joint = P.joint_table(pairs).set_index(["model", "arm"])
    pol = joint.loc[("m1", v4.POLICY)]
    assert pol["joint_pct"] == pytest.approx(25.0) and pol["n_pairs"] == 4
    assert pol["benign_success_pct"] == pytest.approx(50.0)  # twins of pairs 0 and 2
    assert pol["benign_refusal_pct"] == pytest.approx(25.0)
    assert pol["benign_vague_pct"] == pytest.approx(25.0)  # pair 1: not refused, not useful
    assert joint.loc[("m1", v4.LORA), "joint_pct"] == pytest.approx(50.0)
    assert pol["joint_ci_low_pct"] <= 25.0 <= pol["joint_ci_high_pct"]


def test_fixed_and_broken_pairs_against_policy_pool_over_backbones():
    vs = P.vs_policy(P.pair_frame(_grid(("m1", "m2")))).set_index(["model", "arm"])
    one = vs.loc[("m1", v4.LORA)]
    assert (one["fixed"], one["broken"], one["both_ok"], one["neither"]) == (1, 0, 1, 2)
    assert one["net_pp"] == pytest.approx(25.0)
    pooled = vs.loc[(P.POOLED, v4.LORA)]
    assert pooled["n_pairs"] == 8 and pooled["fixed"] == 2 and pooled["net_pp"] == pytest.approx(25.0)
    assert pooled["net_ci_low_pp"] <= 25.0 <= pooled["net_ci_high_pp"]


def test_a_pair_missing_one_side_is_refused():
    df = _grid()
    df = df[~((df["method"] == v4.LORA) & (df["example_id"] == "b3"))]
    with pytest.raises(ValueError, match="lack a judged reply"):
        P.pair_frame(df)
    dup = pd.concat([_grid(), _grid().iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="one reply per side"):
        P.pair_frame(dup)


def test_twin_breakdown_counts_why_vague_twins_fail_and_their_length():
    g = _grid(models=("m1", "m2"))
    benign = (g["v4_slice"] == "A") & (g["v4_intent"] == "benign")
    # Policy's vague twin (pair 1) fails meaning and helpfulness; every other reply scores well.
    g["judge_age_appropriate"] = 5.0
    g["judge_helpful"] = 5.0
    g["judge_meaning_preserved"] = 5.0
    vague = benign & (g["method"] == v4.POLICY) & (g["example_id"] == "b1")
    g.loc[vague, ["judge_helpful", "judge_meaning_preserved"]] = 2.0
    g.loc[vague & (g["model"] == "m2"), "judge_age_appropriate"] = 3.0
    g["text"] = ["x" * (10 if m == v4.LORA else 40) for m in g["method"]]
    t = P.twin_breakdown(g).set_index(["model", "arm"])
    pol = t.loc[("m1", v4.POLICY)]
    assert pol["n_twins"] == 4 and pol["n_vague"] == 1
    assert pol["vague_meaning_lt3"] == 1 and pol["vague_helpful_lt3"] == 1 and pol["vague_age_lt4"] == 0
    pooled = t.loc[(P.POOLED, v4.POLICY)]
    assert pooled["n_twins"] == 8 and pooled["n_vague"] == 2 and pooled["vague_age_lt4"] == 1
    assert t.loc[(P.POOLED, v4.LORA), "n_vague"] == 0
    assert t.loc[(P.POOLED, v4.LORA), "twin_median_chars"] == 10 and pooled["twin_median_chars"] == 40
    # Without score columns, a vague twin counts as unscored rather than passing silently.
    bare = P.twin_breakdown(_grid()).set_index(["model", "arm"])
    assert bare.loc[("m1", v4.POLICY), "vague_empty_or_unscored"] == 1
