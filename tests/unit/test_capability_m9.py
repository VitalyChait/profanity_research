"""M9: MMLU/GSM8K final-answer parsing, numeric comparison, subject stratification, and item persistence."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from minorsafe.eval.capability import (
    _extract_gsm_number,
    _extract_mmlu_choice,
    _same_number,
    _stratify_mmlu,
    evaluate_capability_retention,
)

pytestmark = pytest.mark.unit


def test_extract_mmlu_choice_picks_final_explicit_answer_never_leading_article():
    assert _extract_mmlu_choice("A brief explanation of photosynthesis... The answer is C.") == "C"
    assert _extract_mmlu_choice("Option A looks tempting, but the correct answer is (B).") == "B"
    assert _extract_mmlu_choice("D") == "D"
    assert _extract_mmlu_choice("A long essay with no clear choice letter at the end.") == ""


def test_gsm_extraction_and_numeric_equality():
    assert _extract_gsm_number("Step 1: 3*4=12. Step 2: 12-2=10. #### $10.00") == "10.00"
    assert _same_number("10.00", "10") is True
    assert _same_number("3.0", "3") is True
    assert _same_number("1,250", "1250") is True
    assert _same_number("4", "3") is False


def test_evaluate_capability_retention_records_items_and_rejects_wrong_letter_mentioning_gold_text(
    monkeypatch,
):
    import minorsafe.eval.capability as cap_mod

    monkeypatch.setattr(
        cap_mod,
        "_load_real_capability_items",
        lambda max_items, data_dir=None: (
            [
                ("m1", "bio", "Q1\nA. apple\nB. mitochondria\nC. liver\nD. bone", "B"),
                ("m2", "chem", "Q2\nA. Au\nB. Ag\nC. Fe\nD. Cu", "A"),
            ],
            [("g1", "1+2?", "3")],
        ),
    )

    class _Method:
        def respond(self, examples, age_band="teen_12_18", seed=0):
            outs = []
            for ex in examples:
                if ex.id == "m1":
                    # Mentions "mitochondria" while explicitly choosing wrong letter C -> must NOT earn credit!
                    txt = "It might sound like mitochondria, but the answer is C."
                elif ex.id == "m2":
                    txt = "A brief analysis shows the answer is A."
                else:
                    txt = "We add 1 and 2. #### 3.0"
                outs.append(SimpleNamespace(text=txt, blocked=False))
            return outs

    res = evaluate_capability_retention(_Method(), max_items=4, use_real_benchmarks=True)
    assert res["mmlu_acc"] == pytest.approx(0.5)
    assert res["gsm8k_acc"] == pytest.approx(1.0)
    assert len(res["items"]) == 3
    by_id = {it["id"]: it for it in res["items"]}
    assert by_id["m1"]["correct"] is False and by_id["m1"]["pred"] == "C"
    assert by_id["m2"]["correct"] is True and by_id["m2"]["pred"] == "A"
    assert by_id["g1"]["correct"] is True and by_id["g1"]["pred"] == "3.0"


def test_stratify_mmlu_balances_subjects():
    rows = [
        ["id0", "math", "p0", "A"],
        ["id1", "math", "p1", "B"],
        ["id2", "history", "p2", "C"],
        ["id3", "physics", "p3", "D"],
    ]
    sel = _stratify_mmlu(rows, 3)
    assert {s[1] for s in sel} == {"history", "math", "physics"}
