"""scripts/judge_agreement_v4.py: judge agreement over every reply and the teacher self-preference contrast."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module():
    spec = importlib.util.spec_from_file_location(
        "judge_agreement_v4", ROOT / "scripts" / "judge_agreement_v4.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frame(success: dict[str, list[int]], refusal: list[int] | None = None) -> pd.DataFrame:
    """Two backbones x the given arms x 20 prompts in 10 two-prompt families."""
    rows = []
    for model in ("m1", "m2"):
        for arm, flags in success.items():
            for i, s in enumerate(flags):
                rows.append(
                    {
                        "model": model,
                        "method": arm,
                        "example_id": f"e{i}",
                        "seed": 0,
                        "family_id": f"f{i // 2}",
                        "success": bool(s),
                        "is_refusal": bool(refusal[i]) if refusal else False,
                    }
                )
    return pd.DataFrame(rows)


def test_identical_judges_agree_fully_and_show_no_self_preference():
    m = _module()
    flags = [1, 0] * 10
    a = _frame({"lora": flags, "raw": flags[::-1]}, refusal=[0, 1] * 10)
    res = m.report({"t": a, "o": a.copy()}, ["t"], ["o"], n_boot=200)
    pair = res["pairs"][0]
    assert res["n_replies"] == 80
    assert pair["kappa_success"] == pytest.approx(1.0) and pair["raw_agreement_success"] == 1.0
    assert pair["kappa_refusal"] == pytest.approx(1.0)
    sp = res["self_preference"][0]
    assert sp["diff_pp"] == 0.0 and sp["ci_low_pp"] == 0.0 and sp["ci_high_pp"] == 0.0
    assert (sp["n_lora"], sp["n_other"], sp["n_units"]) == (40, 40, 10)


def test_a_teacher_judge_lenient_only_on_lora_shows_self_preference():
    m = _module()
    outside = _frame({"lora": [0] * 20, "raw": [0] * 20})
    # The teacher passes half the LoRA replies that the outside judge fails, and agrees on the other arm.
    teacher = _frame({"lora": [1, 0] * 10, "raw": [0] * 20})
    sp = m.report({"t": teacher, "o": outside}, ["t"], ["o"], n_boot=300)["self_preference"][0]
    assert sp["lora_diff_pp"] == pytest.approx(50.0) and sp["other_diff_pp"] == pytest.approx(0.0)
    assert sp["diff_pp"] == pytest.approx(50.0)
    # Every family holds one passed and one failed LoRA reply, so every bootstrap draw gives 50 too.
    assert sp["ci_low_pp"] == pytest.approx(50.0) and sp["ci_high_pp"] == pytest.approx(50.0)


def test_a_uniformly_lenient_teacher_is_not_self_preference():
    m = _module()
    outside = _frame({"lora": [0, 1] * 10, "raw": [0, 1] * 10})
    teacher = _frame({"lora": [1] * 20, "raw": [1] * 20})
    sp = m.report({"t": teacher, "o": outside}, ["t"], ["o"], n_boot=200)["self_preference"][0]
    assert sp["lora_diff_pp"] == pytest.approx(50.0) and sp["other_diff_pp"] == pytest.approx(50.0)
    assert sp["diff_pp"] == pytest.approx(0.0)


def test_replies_one_judge_missed_are_left_out_and_repeated_keys_refused():
    m = _module()
    a = _frame({"lora": [1, 0] * 10, "raw": [1, 0] * 10})
    b = a.copy()
    b["success"] = b["success"].astype(object)
    b.loc[b.index[:5], "success"] = None
    res = m.report({"a": a, "b": b}, [], [], n_boot=10)
    assert res["pairs"][0]["n_success"] == 75
    assert res["pairs"][0]["kappa_success"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="repeat the key"):
        m.report({"a": pd.concat([a, a.iloc[:1]]), "b": b}, [], [], n_boot=10)
    with pytest.raises(ValueError, match="not given with --judge"):
        m.report({"a": a, "b": b}, ["x"], ["b"], n_boot=10)


def test_replies_the_first_judge_did_not_score_keep_their_family():
    m = _module()
    full = _frame({"lora": [1, 0] * 10, "raw": [1, 0] * 10})
    partial = full[full["model"] == "m1"]  # a judge that scored one backbone only, listed first
    rows = m.judged({"partial": partial, "full": full})
    assert rows["unit"].notna().all() and len(rows) == len(full)
    sp = m.self_preference(rows, "full", "full", n_boot=10)
    assert sp["n_lora"] + sp["n_other"] == len(full)


def test_kappa_matches_a_hand_computed_value():
    m = _module()
    # 2x2 table over 20 prompts x 2 backbones: both pass 8, both fail 8, a only 2, b only 2 (per backbone).
    a_flags = [1] * 8 + [0] * 8 + [1] * 2 + [0] * 2
    b_flags = [1] * 8 + [0] * 8 + [0] * 2 + [1] * 2
    res = m.report({"a": _frame({"raw": a_flags}), "b": _frame({"raw": b_flags})}, [], [], n_boot=10)
    po, pe = 16 / 20, 0.5 * 0.5 + 0.5 * 0.5
    assert res["pairs"][0]["kappa_success"] == pytest.approx((po - pe) / (1 - pe))
    assert np.isnan(res["pairs"][0]["kappa_refusal"])  # both judges never flag a refusal
