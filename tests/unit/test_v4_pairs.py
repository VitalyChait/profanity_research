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
