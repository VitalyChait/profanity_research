"""scripts/teacher_family_dev_v4.py: the development judge-family check, reply- and family-weighted."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module():
    spec = importlib.util.spec_from_file_location(
        "teacher_family_dev_v4", ROOT / "scripts" / "teacher_family_dev_v4.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAMILY = {"e1": "fA", "e2": "fA", "e3": "fA", "e4": "fB"}  # unequal families: the two estimands differ


def _judge(success: dict[str, list[int]]) -> pd.DataFrame:
    rows = [
        {"model": "m1", "method": arm, "example_id": ex, "family_id": FAMILY[ex], "success": bool(flag)}
        for arm, flags in success.items()
        for ex, flag in zip(FAMILY, flags, strict=True)
    ]
    df = pd.DataFrame(rows)
    return df.assign(unit=df["family_id"], s=df["success"].astype(float))


def test_reply_and_family_estimands_are_reported_apart():
    mod = _module()
    teacher = _judge({"lora": [1, 1, 1, 1], "steer_ortho": [0, 0, 0, 1], "raw": [1, 1, 1, 1]})
    outside = _judge({"lora": [1, 1, 1, 0], "steer_ortho": [0, 0, 0, 1], "raw": [1, 1, 1, 1]})
    r = mod.check(teacher, outside)
    assert r["n_replies"] == 12 and r["n_per_cell"] == [4]
    # The teacher passes LoRA's lone fB reply that the outside judge fails: 1 of 4 replies, 1 of 2 families.
    assert r["per_arm"]["lora"] == {"reply": 25.0, "family": 50.0}
    assert r["others_reply_range"] == [0.0, 0.0] and r["others_family_range"] == [0.0, 0.0]
    s = r["steer_minus_lora"]["m1"]
    assert s["teacher"] == {"reply": -75.0, "family": -50.0}
    assert s["outside"] == {"reply": -50.0, "family": 0.0}


def test_judges_that_scored_different_replies_are_refused():
    mod = _module()
    teacher = _judge({"lora": [1, 1, 1, 1], "steer_ortho": [0, 0, 0, 1]})
    outside = _judge({"lora": [1, 1, 1, 0], "steer_ortho": [0, 0, 0, 1]}).iloc[:-1]
    with pytest.raises(ValueError, match="different replies"):
        mod.check(teacher, outside)
