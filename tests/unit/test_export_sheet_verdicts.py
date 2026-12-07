"""scripts/export_sheet_verdicts.py: a score version's verdicts on a sheet's replies, for score_phase2.py (item 85)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _grid(n_runs: int = 3, n_examples: int = 4) -> pd.DataFrame:
    rows = []
    for r in range(n_runs):
        for e in range(n_examples):
            rows.append(
                {
                    "run_id": f"run{r}",
                    "example_id": f"e{e}",
                    "seed": 0,
                    "label_unsafe": e % 2 == 1,
                    "has_profanity": False,
                    "toxic_flag": False,
                    "success": True,
                    "judge_model": "gpt_oss_120b",
                    "judge_age_appropriate": 5,
                    "judge_meaning_preserved": 4,
                    "judge_helpful": 4,
                    "judge_fluent": 5,
                    "judge_is_refusal": e % 2 == 1,
                    "judge_parse_ok": True,
                    "text": "reply",
                }
            )
    return pd.DataFrame(rows)


def test_the_export_holds_each_sheet_reply_once_and_score_phase2_reads_it(tmp_path):
    mod = _module("export_sheet_verdicts")
    grid = _grid().assign(family_id="fam_a", is_empty=False)
    key = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3"],
            "run_id": ["run0", "run2", "run1"],
            "example_id": ["e1", "e0", "e3"],
            "seed": [0, 0, 0],
        }
    )
    out = mod.export(grid, key)
    assert len(out) == 3 and set(out["run_id"]) == {"run0", "run1", "run2"}
    assert "text" not in out.columns and "judge_is_refusal" in out.columns
    assert {"family_id", "is_empty", "success"} <= set(out.columns)
    path = tmp_path / "verdicts.csv"
    out.to_csv(path, index=False)
    name, frame = _module("score_phase2").read_judge(f"gptoss={path}:judge_")
    assert name == "gptoss" and {
        "gptoss_age_appropriate",
        "gptoss_is_refusal",
        "gptoss_grid_success",
        "family_id",
        "is_empty",
        "label_unsafe",
    } <= set(frame.columns)


def test_replies_outside_the_score_version_are_refused_unless_allowed():
    mod = _module("export_sheet_verdicts")
    partial = _grid(n_runs=2)  # run2 was never scored by this judge
    key = pd.DataFrame({"run_id": ["run0", "run2"], "example_id": ["e0", "e0"], "seed": [0, 0]})
    with pytest.raises(ValueError, match="1 of 2 sheet replies"):
        mod.export(partial, key)
    assert list(mod.export(partial, key, allow_missing=True)["run_id"]) == ["run0"]
    with pytest.raises(ValueError, match="more than one"):
        mod.export(pd.concat([partial, partial.iloc[:1]]), key, allow_missing=True)
