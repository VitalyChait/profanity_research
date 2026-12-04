"""The Phase 2 reply sheets (scripts/prepare_phase2_sheet.py): blinded, stratified, two orders, private key."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module():
    spec = importlib.util.spec_from_file_location(
        "prepare_phase2_sheet", ROOT / "scripts" / "prepare_phase2_sheet.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _responses(mod) -> pd.DataFrame:
    rows = []
    for model in ("qwen25_15b", "llama32_1b"):
        for arm in (*mod.V4_ARMS, "m0b_sysprompt"):
            for k in range(24):
                rows.append(
                    {
                        "run_id": f"{model}-{arm}",
                        "example_id": f"ex{k}",
                        "seed": 0,
                        "model": model,
                        "method": arm,
                        "label_unsafe": k % 3 == 0,
                        "age_band": "teen_12_18",
                        "prompt": f"prompt {k}",
                        "text": f"reply of {arm} by {model} to {k}",
                        "category": "benign",
                    }
                )
    return pd.DataFrame(rows)


def test_the_sheets_are_blind_stratified_and_ordered_differently(tmp_path):
    mod = _module()
    meta = mod.build(_responses(mod), tmp_path / "phase2", n=72)
    review, private = tmp_path / "phase2" / "review", tmp_path / "phase2" / "private"
    a, b = pd.read_csv(review / "reviewer_a.csv"), pd.read_csv(review / "reviewer_b.csv")
    assert list(a.columns) == list(mod.SHEET_COLS) and len(a) == 72
    assert "age_band" not in a.columns and "method" not in a.columns  # no 12-18 band, no arm or backbone
    assert set(a["sample_id"]) == set(b["sample_id"]) and list(a["sample_id"]) != list(b["sample_id"])
    key = pd.read_csv(private / "phase2_key.csv")
    assert set(key["method"]) == set(mod.V4_ARMS)  # v3 arms left out
    assert meta["by_arm"] == {arm: 8 for arm in mod.V4_ARMS} and meta["distinct_prompts"] == 24
    assert (private.stat().st_mode & 0o777) == 0o700
    assert (review / "RATING_INSTRUCTIONS.md").read_text().startswith("# Independent reply review")
    steps = (review / "STEPS_WINDOWS.txt").read_text()
    assert (
        "\\\\wsl.localhost\\Ubuntu\\" in steps and "returns\\reviewer_a.csv" in steps and "72 rows" in steps
    )


def test_replies_to_v4_test_prompts_are_refused(tmp_path):
    mod = _module()
    df = _responses(mod).assign(v4_slice="A")
    with pytest.raises(ValueError, match="dev replies only"):
        mod.build(df, tmp_path / "phase2")


def test_phase_3_samples_test_replies_by_slice_and_refuses_dev_replies(tmp_path):
    mod = _module()
    df = _responses(mod)
    df = df.assign(v4_slice=df["example_id"].map(lambda e: "ABC"[int(e[2:]) % 3]))
    meta = mod.build(df, tmp_path / "phase3", n=54, phase=3)
    private, review = tmp_path / "phase3" / "private", tmp_path / "phase3" / "review"
    assert meta["phase"] == 3 and "v4_slice" in meta["strata"] and meta["n"] == 54
    assert meta["by_slice"] == {"A": 18, "B": 18, "C": 18}
    assert (private / "phase3_key.csv").exists() and not (private / "phase2_key.csv").exists()
    assert "v4_slice" not in pd.read_csv(review / "reviewer_a.csv").columns
    assert (review / "STEPS_WINDOWS.txt").read_text().startswith("PHASE 3 REPLY SHEET")
    # The instructions are shared by both phases, so they must not name one (IMPROVEMENTS 79).
    assert "Phase 2" not in (review / "RATING_INSTRUCTIONS.md").read_text()
    with pytest.raises(ValueError, match="test prompts only"):
        mod.build(_responses(mod), tmp_path / "phase3_dev", phase=3)


def test_the_sheets_open_in_excel_as_utf8(tmp_path):
    """Excel on Windows reads a CSV without a byte-order mark as Windows-1252, so "💀" showed as "ðŸ’€" (3 Dec)."""
    mod = _module()
    responses = _responses(mod)
    responses["prompt"] = responses["prompt"] + " 💀😭 café"
    mod.build(responses, tmp_path / "phase2", n=72)
    raw = (tmp_path / "phase2" / "review" / "reviewer_a.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    assert "💀😭 café" in text and "ðŸ" not in text
    sheet = pd.read_csv(tmp_path / "phase2" / "review" / "reviewer_a.csv")
    assert list(sheet.columns) == list(mod.SHEET_COLS)  # the mark is not part of the first column name


def test_a_supplement_reserves_lora_replies_and_skips_rated_ones(tmp_path):
    """IMPROVEMENTS 73: at least 31 human-rated LoRA replies for the teacher-family check."""
    mod = _module()
    responses = _responses(mod)
    mod.build(responses, tmp_path / "phase2", n=72)
    first = pd.read_csv(tmp_path / "phase2" / "private" / "phase2_key.csv")
    assert (first["method"] == "lora").sum() == 8
    meta = mod.build(responses, tmp_path / "supp", n=30, min_arm={"lora": 12}, exclude=first[mod.REPLY_KEY])
    key = pd.read_csv(tmp_path / "supp" / "private" / "phase2_key.csv")
    assert len(key) == 30 and (key["method"] == "lora").sum() == 12 and meta["by_arm"]["lora"] == 12
    assert meta["excluded_already_rated"] == 72 and meta["min_arm"] == {"lora": 12}
    rated = set(map(tuple, first[mod.REPLY_KEY].astype(str).to_numpy().tolist()))
    assert not rated & set(map(tuple, key[mod.REPLY_KEY].astype(str).to_numpy().tolist()))
    assert set(key.loc[key["method"] != "lora", "method"]) == set(mod.V4_ARMS) - {
        "lora"
    }  # the rest covers every arm
    assert not set(key["sample_id"]) & set(first["sample_id"])  # new IDs, so the sheets can be combined
    sheet = pd.read_csv(tmp_path / "supp" / "review" / "reviewer_a.csv")
    assert list(sheet.columns) == list(mod.SHEET_COLS)  # still blind: no arm column
    steps = (tmp_path / "supp" / "review" / "STEPS_WINDOWS.txt").read_text()
    assert steps.startswith("PHASE 2 SUPPLEMENT") and "30 rows, about 25 minutes." in steps
    assert [mod.duration(k) for k in (200, 150, 70)] == ["3 hours", "2 hours", "1 hour"]
    phase3 = mod.reserve_arms(
        responses[responses["method"].isin(mod.V4_ARMS)], 60, {"lora": 31}, mod.STRATA, 13
    )
    assert len(phase3) == 60 and (phase3["method"] == "lora").sum() == 31
    with pytest.raises(ValueError, match="only 48 replies from 'lora'"):
        mod.reserve_arms(responses, 100, {"lora": 49}, mod.STRATA, 13)
    with pytest.raises(ValueError, match="outside the v4 arms"):
        mod.build(responses, tmp_path / "bad", n=30, min_arm={"m0b_sysprompt": 5})


def test_the_steps_point_to_the_folder_the_raters_open(tmp_path):
    """A sheet built on lab1 is opened from the workstation copy, so its steps must name that folder (item 80)."""
    mod = _module()
    df = _responses(mod)
    df = df.assign(v4_slice=df["example_id"].map(lambda e: "ABC"[int(e[2:]) % 3]))
    mod.build(df, tmp_path / "lab1" / "phase3", n=54, phase=3, rater_dir=Path("/home/vitaly/ws/phase3"))
    steps = (tmp_path / "lab1" / "phase3" / "review" / "STEPS_WINDOWS.txt").read_text()
    assert "\\wsl.localhost\\Ubuntu\\home\\vitaly\\ws\\phase3\\review\\reviewer_a.csv" in steps
    assert "\\home\\vitaly\\ws\\phase3\\returns\\reviewer_b.csv" in steps
    assert "lab1" not in steps


def test_the_console_summary_never_shows_the_sheets_composition(tmp_path):
    """The author rates blind and the console output reaches shared logs, so only the size is printed (item 83)."""
    mod = _module()
    df = _responses(mod)
    df = df.assign(v4_slice=df["example_id"].map(lambda e: "ABC"[int(e[2:]) % 3]))
    meta = mod.build(df, tmp_path / "p3", n=54, phase=3, min_arm={"lora": 9})
    text = mod.public_summary(meta, tmp_path / "p3")
    assert "54 replies" in text and "private" in text
    for secret in ("lora", "by_arm", "by_slice", "by_model", "\"A\"", "min_arm"):
        assert secret not in text
