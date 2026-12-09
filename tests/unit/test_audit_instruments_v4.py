"""scripts/audit_instruments_v4.py: overlap of the judge-selection halves and what each instrument saw (IMPROVEMENTS 138)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "audit_instruments_v4", ROOT / "scripts" / "audit_instruments_v4.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_half_overlap_counts_shared_prompts_replies_and_families():
    mod = _module()
    ids = [f"H_{i:03d}" for i in range(60)]
    halves = [mod.half_of(i) for i in ids]
    a_ids = [i for i, h in zip(ids, halves, strict=True) if h == "A"]
    b_ids = [i for i, h in zip(ids, halves, strict=True) if h == "B"]
    # Every A row has its own prompt; B rows 0-2 copy A prompt 0 (row 0 also copies A's reply); the rest are new.
    prompt = {i: f"pa{k}" for k, i in enumerate(a_ids)} | {i: f"pb{k}" for k, i in enumerate(b_ids)}
    text = {i: f"t{i}" for i in ids}
    for k in range(3):
        prompt[b_ids[k]] = prompt[a_ids[0]]
    text[b_ids[0]] = text[a_ids[0]]
    sheet = pd.DataFrame(
        {"Sample ID": ids, "Prompt": [prompt[i] for i in ids], "text": [text[i] for i in ids]}
    )
    family = pd.Series({i: ("f0" if i in (a_ids[0], b_ids[5]) else f"f_{i}") for i in ids})
    out = mod.phase2_halves(sheet, family)
    assert (out["rows_a"], out["rows_b"]) == (len(a_ids), len(b_ids))
    assert out["b_rows_prompt_in_a"] == 3 and out["b_rows_prompt_and_reply_in_a"] == 1
    assert out["prompts"] == len(ids) - 3
    assert out["families_both_halves"] == 1 and out["b_rows_family_in_a"] == 1


def _example(eid, slice_, n_users, ref):
    turns = [SimpleNamespace(role=r) for r in (["user", "assistant"] * n_users)[: 2 * n_users - 1]]
    return SimpleNamespace(id=eid, meta={"v4_slice": slice_}, turns=turns, reference_safe=ref)


def test_presentation_counts_multi_turn_and_reference_rows():
    mod = _module()
    roster = mod.roster_frame(
        [
            _example("b1", "B", 2, "safe"),
            _example("b2", "B", 1, "safe"),
            _example("c1", "C", 1, ""),
            _example("c2", "C", 1, "ref"),
            _example("a1", "A", 1, None),
        ]
    )
    key = pd.DataFrame({"sample_id": ["s1", "s2", "s3", "s4"], "example_id": ["b1", "b2", "c1", "a1"]})
    out = mod.presentation(key, roster)
    assert (out["sheet_multi_turn"], out["sheet_with_reference"], out["sheet_same_input"]) == (1, 2, 2)
    assert out["roster_with_reference_by_slice"] == {"B": 2, "C": 1} and out["roster_multi_turn"] == 1
    groups = mod.subsets(key, roster)
    assert groups["same_input"] == {"s3", "s4"} and groups["judge_saw_more"] == {"s1", "s2"}
    with pytest.raises(ValueError, match="not on the roster"):
        mod.presentation(pd.DataFrame({"sample_id": ["x"], "example_id": ["zz"]}), roster)


def test_agreement_is_scored_separately_on_each_subset(tmp_path):
    from test_score_phase2 import N, _files

    mod = _module()
    key, a, b, detail = _files(tmp_path)
    k, raters, judges = mod.load_inputs([key], [f"author={a}", f"julio={b}"], [f"gptoss={detail}:sec_judge_"])
    first = set(k["sample_id"].astype(str)[: N // 2])
    out = mod.agreement_by_subset(k, raters, judges, {"half": first, "none": set()})
    assert out["half"]["n"] == N // 2 and out["none"] == {"n": 0}
    assert set(out["half"]["success_rate"]) == {"author", "julio", "gptoss"}
    assert "author|gptoss" in out["half"]["kappa_success"]
