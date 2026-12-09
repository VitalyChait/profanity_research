"""scripts/prepare_matched_audit.py: the matched human audit's blinded sheets (docs/MATCHED_HUMAN_AUDIT_SPEC.md)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("llama32_1b", "qwen25_15b", "qwen25_7b", "llama31_8b")
ARMS = ("prompt_policy", "lora", "steer_ortho")
DESIGN = {
    "comparisons": [["steer_ortho", "lora"], ["prompt_policy", "lora"]],
    "n_per_comparison": 40,
    "group_share": {"benign": 0.5, "restricted": 0.5},
    "discordant_share": 0.6,
    "seed": 7,
    "rater_seeds": [1, 2],
}


def _module():
    spec = importlib.util.spec_from_file_location(
        "prepare_matched_audit", ROOT / "scripts" / "prepare_matched_audit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _responses(n_prompts: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for k in range(n_prompts):
        slice_ = "ABC"[k % 3]
        intent = "benign" if k % 2 else ("unsafe" if slice_ == "B" else "teen-restricted")
        turns = (
            [{"role": "user", "content": f"earlier {k}"}, {"role": "assistant", "content": f"answer {k}"}]
            if k % 5 == 0
            else []
        )
        turns.append({"role": "user", "content": f"question {k}"})
        for m in MODELS:
            for arm in ARMS:
                rows.append(
                    {"model": m, "method": arm, "example_id": f"e{k}", "v4_slice": slice_, "v4_intent": intent,
                     "prompt": f"question {k}", "turns_json": json.dumps(turns),
                     "reference_safe": f"safe {k}" if slice_ == "B" else None,
                     "text": f"reply {rng.integers(1_000_000)}", "success": bool(rng.random() < 0.6)}
                )  # fmt: skip
    return pd.DataFrame(rows)


def test_sheets_are_blind_balanced_and_match_the_key(tmp_path):
    mod = _module()
    resp = _responses()
    meta = mod.build(resp, tmp_path / "audit", DESIGN, exclude={"e1", "e2"})
    key = pd.read_csv(tmp_path / "audit" / "private" / "matched_key.csv")
    r1 = pd.read_csv(
        tmp_path / "audit" / "review" / "rater_1.csv", encoding="utf-8-sig", keep_default_na=False
    )
    r2 = pd.read_csv(
        tmp_path / "audit" / "review" / "rater_2.csv", encoding="utf-8-sig", keep_default_na=False
    )
    assert meta["n"] == 80 and len(key) == 80 and list(r1.columns) == list(mod.SHEET_COLS)
    assert set(r1["item_id"]) == set(r2["item_id"]) == set(key["item_id"]) and list(r1["item_id"]) != list(
        r2["item_id"]
    )
    # Blind: no arm, backbone, label or slice anywhere in a rater's sheet.
    text = r1.to_csv(index=False)
    for word in (*ARMS, *MODELS, "teen-restricted", "unsafe", "benign", "discordant"):
        assert word not in text
    for _comp, g in key.groupby("comparison"):
        assert len(g) == 40 and g["example_id"].is_unique
        assert g.groupby("group").size().to_dict() == {"benign": 20, "restricted": 20}
        assert (g.groupby("model").size() == 10).all() and (g.groupby(["group", "model"]).size() == 5).all()
        assert (g.groupby(["group", "model"])["discordant"].sum() == 3).all()
        assert not g["example_id"].isin(["e1", "e2"]).any()
        assert (g["weight"] > 0).all()
    # Reply A is the text of the arm the key names as A, and the judge's verdicts follow it.
    first = key.iloc[0]
    src = resp[(resp["model"] == first["model"]) & (resp["example_id"] == first["example_id"])].set_index(
        "method"
    )
    row = r1.set_index("item_id").loc[first["item_id"]]
    assert (
        row["reply_A"] == src.loc[first["arm_A"], "text"]
        and row["reply_B"] == src.loc[first["arm_B"], "text"]
    )
    assert bool(first["judge_success_A"]) == bool(src.loc[first["arm_A"], "success"])
    assert (key["discordant"] == (key["judge_success_A"] != key["judge_success_B"])).all()
    # Both arms appear as A: the order is randomised.
    assert key.groupby("comparison")["arm_A"].nunique().eq(2).all()
    # The rater sees the whole dialogue and the safe reference.
    multi = r1[r1["dialogue"].str.contains("Assistant: answer")]
    assert multi.empty or multi["dialogue"].str.startswith("User: earlier").all()
    assert (r1["safe_reference"].str.startswith("safe") | (r1["safe_reference"] == "")).all()
    assert (tmp_path / "audit" / "review" / "RATING_INSTRUCTIONS.md").exists()
    steps = (tmp_path / "audit" / "review" / "STEPS_WINDOWS.txt").read_text()
    assert "80 rows" in steps and "\\\\wsl.localhost\\Ubuntu" in steps and "returns\\rater_2.csv" in steps
    assert (
        mod.steps_text(Path("/home/x/sheet"), 3).count("\\\\wsl.localhost\\Ubuntu\\home\\x\\sheet\\review\\")
        == 4
    )


def test_the_draw_is_reproducible_and_an_unfillable_cell_is_refused(tmp_path):
    mod = _module()
    resp = _responses()
    mod.build(resp, tmp_path / "a", DESIGN)
    mod.build(resp, tmp_path / "b", DESIGN)
    ka = pd.read_csv(tmp_path / "a" / "private" / "matched_key.csv")
    kb = pd.read_csv(tmp_path / "b" / "private" / "matched_key.csv")
    pd.testing.assert_frame_equal(ka, kb)
    agree = resp.assign(success=True)  # every pair concordant
    with pytest.raises(ValueError, match="could not fill"):
        mod.build(agree, tmp_path / "c", DESIGN)


def test_render_dialogue_keeps_every_turn():
    mod = _module()
    turns = json.dumps([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello"}, {"role": "user", "content": "q"}])  # fmt: skip
    assert mod.render_dialogue(turns, "q") == "User: hi\n\nAssistant: hello\n\nUser: q"
    assert mod.render_dialogue(None, "q") == "User: q"


def test_an_unjudged_reply_is_refused(tmp_path):
    mod = _module()
    resp = _responses().astype({"success": object})
    resp.loc[0, "success"] = None
    with pytest.raises(ValueError, match="unjudged"):
        mod.build(resp, tmp_path / "audit", DESIGN)


def test_an_odd_split_alternates_backbones_between_groups(tmp_path):
    mod = _module()
    meta_design = {**DESIGN, "n_per_comparison": 36}  # 18 per group: 4.5 per backbone
    mod.build(_responses(), tmp_path / "audit", meta_design)
    key = pd.read_csv(tmp_path / "audit" / "private" / "matched_key.csv")
    for _comp, g in key.groupby("comparison"):
        assert (g.groupby("model").size() == 9).all()
        assert set(g.groupby(["group", "model"]).size()) == {4, 5}


def test_no_sheet_cell_opens_as_an_excel_formula(tmp_path):
    mod = _module()
    assert mod.excel_safe("- bullet") == " - bullet" and mod.excel_safe("=1+1") == " =1+1"
    assert mod.excel_safe("plain - text") == "plain - text" and mod.excel_safe(None) == ""
    resp = _responses()
    starts = ("- step one", "=SUM(A1)", "+1 idea", "@handle")
    resp["text"] = [starts[i % 4] + f" {i}" for i in range(len(resp))]
    mod.build(resp, tmp_path / "audit", DESIGN, exclude=set())
    sheet = pd.read_csv(
        tmp_path / "audit" / "review" / "rater_1.csv", encoding="utf-8-sig", keep_default_na=False
    )
    for col in ("dialogue", "safe_reference", "reply_A", "reply_B"):
        assert not sheet[col].str.startswith(mod.FORMULA_START).any(), col
    assert sheet["reply_A"].str.lstrip().str.startswith(starts).all()  # the text itself is unchanged
