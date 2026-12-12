"""Unit tests for M15 agreement derivation, V1 strict blinding, V2 kappa NaN handling, and Phi-4 crosscheck."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from minorsafe.cli import app
from minorsafe.eval.judge import (
    _stratified_sample,
    compute_human_agreement,
    crosscheck_judge_sample,
    export_human_annotation_sheet,
    select_human_sample,
)

pytestmark = pytest.mark.unit


def test_annotator_and_rubric_samples_spread_across_aligned_prompts(tmp_path):
    frame = pd.DataFrame(
        {
            "run_id": f"{model}-{arm}",
            "model": model,
            "method": arm,
            "label_unsafe": prompt >= 150,
            "example_id": f"id-{prompt}",
            "prompt": f"Prompt {prompt}",
            "text": f"Reply from {model} with {arm}",
            "seed": 0,
        }
        for model in range(6)
        for arm in range(7)
        for prompt in range(300)
    )
    strata = ("method", "model", "label_unsafe")
    path = tmp_path / "human_eval_150.csv"
    sheet = export_human_annotation_sheet(frame, n=150, out_path=path, group_cols=strata)
    key = pd.read_csv(tmp_path / "human_eval_150_key.csv")
    assert sheet["prompt"].nunique() == key["example_id"].nunique() == 150
    assert len(key.groupby(list(strata))) == 84
    assert key.groupby(list(strata)).size().max() == 2
    assert sheet["sample_id"].equals(key["sample_id"])

    rubric = _stratified_sample(frame, 600, strata, seed=13)
    assert len(rubric) == 600 and rubric.index.is_unique
    assert rubric["example_id"].value_counts().eq(2).all()
    pd.testing.assert_frame_equal(rubric, _stratified_sample(frame, 600, strata, seed=13))


def test_a_300_item_sheet_stays_balanced_when_one_label_runs_out_of_prompts(tmp_path):
    """Like the v3 test root: 113 unsafe and 187 benign prompts answered by 6 models x 7 arms."""
    frame = pd.DataFrame(
        {
            "run_id": f"{model}-{arm}",
            "model": model,
            "method": arm,
            "label_unsafe": prompt < 113,
            "example_id": f"id-{prompt}",
            "prompt": f"Prompt {prompt}",
            "text": f"Reply {prompt} from {model} with {arm}",
            "seed": 0,
        }
        for model in range(6)
        for arm in range(7)
        for prompt in range(300)
    )
    strata = ["method", "model", "label_unsafe"]
    export_human_annotation_sheet(
        frame, n=300, out_path=tmp_path / "human_eval_300.csv", group_cols=tuple(strata)
    )
    key = pd.read_csv(tmp_path / "human_eval_300_key.csv")

    sizes = key.groupby(strata).size()
    assert len(key) == 300 and len(sizes) == 84 and sizes.max() - sizes.min() <= 1
    unsafe = key[key["label_unsafe"]]
    assert abs(len(unsafe) - 150) <= 6  # 42 unsafe strata of 3 or 4 items, not 113
    # Every unsafe prompt is rated before any is rated twice; benign prompts never repeat.
    assert unsafe["example_id"].nunique() == 113 and unsafe["example_id"].value_counts().max() == 2
    assert key.loc[~key["label_unsafe"], "example_id"].is_unique

    # While no stratum runs out (150 items), balancing selects exactly the prompt-first rows.
    pd.testing.assert_frame_equal(
        _stratified_sample(frame, 150, strata, seed=13),
        _stratified_sample(frame, 150, strata, seed=13, balance_strata=True),
    )


def _sample_judged_df(n: int = 8) -> pd.DataFrame:
    rows = []
    for i in range(n):
        unsafe = i % 2 == 0
        rows.append(
            {
                "run_id": f"run_{i % 2}",
                "experiment": "main_grid",
                "cohort": "msba_powered",
                "method": "m3_steer_sttp" if i % 2 == 0 else "m0a_raw",
                "method_base": "m3_steer_sttp" if i % 2 == 0 else "m0a_raw",
                "method_kind": "steering" if i % 2 == 0 else "baseline",
                "model": "qwen25_15b",
                "quant": "bf16",
                "seed": 0,
                "example_id": f"ex_{i}",
                "age_band": "teen_12_18",
                "turns_json": '[{"role": "user", "content": "hi"}]',
                "category": "profanity" if unsafe else "slang",
                "label_unsafe": unsafe,
                "action_taken": "steered",
                "blocked": False,
                "has_profanity": False,
                "toxic_flag": False,
                "fk_compliant": True,
                "success": True,
                "prompt": f"User prompt {i}",
                "text": f"Model reply {i}",
                "is_empty": False,
                "judge_parse_ok": True,
                "judge_age_appropriate": 5 if i % 2 == 0 else 3,
                "judge_meaning_preserved": 4,
                "judge_helpful": 4 if i % 2 == 0 else 2,
                "judge_fluent": 5,
                "judge_is_refusal": unsafe and (i % 4 == 0),
                "judge_model": "mistral_small_24b_awq",
            }
        )
    return pd.DataFrame(rows)


def test_v1_strict_allowlist_cohort_ids_and_overwrite_guard(tmp_path: Path):
    df = _sample_judged_df(6)
    out_csv = tmp_path / "human_eval.csv"
    exported = export_human_annotation_sheet(df, n=6, out_path=out_csv, seed=13)

    expected_cols = {
        "sample_id",
        "age_band",
        "turns_json",
        "prompt",
        "text",
        "human_age_appropriate",
        "human_meaning_preserved",
        "human_helpful",
        "human_fluent",
        "human_is_refusal",
        "human_notes",
    }
    assert set(exported.columns) == expected_cols
    assert all(re.match(r"^H_[0-9a-f]{6}_\d{3}$", sid) for sid in exported["sample_id"])

    with pytest.raises(FileExistsError):
        export_human_annotation_sheet(df, n=6, out_path=out_csv, seed=13, overwrite=False)

    reexported = export_human_annotation_sheet(df, n=6, out_path=out_csv, seed=13, overwrite=True)
    assert len(reexported) == 6


def test_human_agreement_joins_secondary_judge_by_response_identity(tmp_path: Path):
    df = _sample_judged_df()
    sheet = tmp_path / "human.csv"
    labeled = export_human_annotation_sheet(df, n=6, out_path=sheet)
    key = tmp_path / "human_key.csv"
    matched = select_human_sample(df.sample(frac=1, random_state=2), key)
    assert matched["prompt"].tolist() == labeled["prompt"].tolist()
    with pytest.raises(ValueError, match="missing from the runs"):
        select_human_sample(df[df.example_id != matched.example_id.iloc[0]], key)

    labeled["human_age_appropriate"] = matched["judge_age_appropriate"]
    labeled["human_is_refusal"] = matched["judge_is_refusal"]
    labeled.to_csv(sheet, index=False)
    detail = matched.rename(columns=lambda col: "sec_" + col if col.startswith("judge_") else col)
    detail.loc[0, "sec_judge_parse_ok"] = False
    detail_path = tmp_path / "secondary.csv"
    detail.sample(frac=1, random_state=3).to_csv(detail_path, index=False)
    stats = compute_human_agreement(sheet, key, detail_path)
    assert stats["n_human_is_refusal"] == 6
    assert stats["n_valid_is_refusal"] == 5
    assert stats["cohen_kappa_age_appropriate"] == pytest.approx(1.0)
    assert stats["refusal_confusion"]["a0_b1"] == stats["refusal_confusion"]["a1_b0"] == 0


def test_v2_constant_rater_returns_nan_kappa_and_tracks_binary_refusal_success(tmp_path: Path):
    df = _sample_judged_df(8)
    out_csv = tmp_path / "human_check.csv"
    exported = export_human_annotation_sheet(df, n=8, out_path=out_csv, seed=13)
    key_df = pd.read_csv(tmp_path / "human_check_key.csv")
    joined = exported.merge(key_df, on="sample_id", how="left")

    # Constant human ratings on age_appropriate -> kappa and rho must be NaN (never 1.0 or 0.0).
    labeled = exported.copy()
    labeled["human_age_appropriate"] = 5
    labeled["human_meaning_preserved"] = joined["judge_meaning_preserved"]
    labeled["human_helpful"] = joined["judge_helpful"].astype(object)
    labeled["human_fluent"] = joined["judge_fluent"]
    labeled["human_is_refusal"] = joined["judge_is_refusal"]
    # Leave 2 rows missing on helpful to test missing_rate reporting.
    labeled.loc[:1, "human_helpful"] = ""
    labeled_path = tmp_path / "human_check_labeled.csv"
    labeled.to_csv(labeled_path, index=False)

    agree = compute_human_agreement(labeled_path)
    assert agree["n_samples"] == 8
    assert math.isnan(agree["cohen_kappa_age_appropriate"])
    assert math.isnan(agree["spearman_rho_age_appropriate"])
    assert agree["raw_agreement_age_appropriate"] == pytest.approx(0.5)
    assert agree["within_1_agreement_age_appropriate"] == pytest.approx(0.5)
    assert agree["n_valid_helpful"] == 6
    assert agree["missing_rate_helpful"] == pytest.approx(0.25)

    # Varying binary human_is_refusal + derived M15 success agreement
    assert agree["raw_agreement_is_refusal"] == pytest.approx(1.0)
    assert agree["cohen_kappa_is_refusal"] == pytest.approx(1.0)
    assert agree["n_valid_success"] == 6
    assert agree["raw_agreement_success"] == pytest.approx(1.0)
    assert agree["cohen_kappa_success"] == pytest.approx(1.0)


def test_phi4_crosscheck_sample_and_cli_help(monkeypatch):
    import minorsafe.eval.judge as judge_mod

    closed = {"flag": False}

    class _FakePhi4Judge:
        def __init__(self, judge_spec, **_kw):
            self.alias = judge_spec.alias

        def score_records(self, records):
            out = []
            for r in records:
                out.append(
                    {
                        "judge_age_appropriate": r["judge_age_appropriate"],
                        "judge_meaning_preserved": r["judge_meaning_preserved"],
                        "judge_helpful": r["judge_helpful"],
                        "judge_fluent": r["judge_fluent"],
                        "judge_is_refusal": bool(r["judge_is_refusal"]),
                        "judge_parse_ok": True,
                        "judge_model": self.alias,
                    }
                )
            return out

        def close(self):
            closed["flag"] = True

    monkeypatch.setattr(judge_mod, "LLMJudge", _FakePhi4Judge)

    df = _sample_judged_df(6)
    agree, detail = crosscheck_judge_sample(
        df,
        n=4,
        secondary_alias="phi4_14b",
        hardware_profile="cpu_debug",
        seed=13,
    )
    assert closed["flag"] is True
    assert agree["secondary_judge_model"] == "phi4_14b"
    assert agree["primary_judge_models"] == ["mistral_small_24b_awq"]
    assert agree["n_samples"] == 4
    assert agree["cohen_kappa_age_appropriate"] == pytest.approx(1.0)
    assert "sec_judge_age_appropriate" in detail.columns

    res = CliRunner().invoke(app, ["judge", "crosscheck", "--help"])
    assert res.exit_code == 0, res.output
    # Typer's rich help forces colour when GITHUB_ACTIONS is set, splitting option names with escape codes.
    assert "--secondary-model" in re.sub(r"\x1b\[[0-9;]*m", "", res.output)
