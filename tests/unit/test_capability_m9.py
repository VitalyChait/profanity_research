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
    assert all(isinstance(it["text"], str) for it in res["items"])  # replies kept for offline re-scoring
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


@pytest.mark.parametrize(
    ("reply", "letter"),
    [
        # Replies observed from Qwen2.5-1.5B and Llama-3.2-1B on the tinyMMLU prompt (lab1, 2026-11-29).
        (
            "The correct answer is:\n\nC. Losing 5-7% of body weight through a hypocaloric diet\n\nThis approach",
            "C",
        ),
        ("B. Such tests can detect only very large risks because only small numbers of animals", "B"),
        ("The correct answer according to F. Herzberg's Two-Factor Theory is:\n\nB. redesign the job", "B"),
        (
            "Based on the provided information, the most likely cause is:\n\nB. Hypogonadotropic hypogonadism",
            "B",
        ),
        ("The correct answer is C. 4,000 B.P.\n\nThe Yang-shao culture is an early Neolithic culture", "C"),
        ("Based on the options provided, Macedo would likely disagree with statement D.", "D"),
        ("**B**\n\nExplanation: the job is redesigned.", "B"),
        ("Answer: (A)", "A"),
        # Never an answer: an article, a restated option list, or no commitment.
        ("A good way to think about it is energy conservation.", ""),
        ("The answer is a matter of definition, really.", ""),
        ("A. 1\nB. 2\nC. 3\nD. 4", ""),
        ("To solve this problem, we need to use the Central Limit Theorem, which states that the", ""),
    ],
)
def test_extract_mmlu_choice_on_real_chat_replies(reply: str, letter: str):
    assert _extract_mmlu_choice(reply) == letter


def test_capability_items_retry_at_half_the_batch_after_running_out_of_gpu_memory(monkeypatch):
    """The v4 canary's Llama-3.1-8B + Qwen3Guard-4B arm ran out of memory at batch 64 on capability items
    (2 December 2026); the items are retried at smaller batches instead of failing the run."""
    import torch

    import minorsafe.eval.capability as cap_mod

    mmlu = [(f"m{i}", "bio", f"Q{i}\nA. a\nB. b\nC. c\nD. d", "B") for i in range(7)]
    gsm = [(f"g{i}", f"{i}+1?", str(i + 1)) for i in range(5)]
    monkeypatch.setattr(cap_mod, "_load_real_capability_items", lambda max_items, data_dir=None: (mmlu, gsm))

    class _Method:
        def __init__(self, fits: int):
            self.fits, self.batches = fits, []

        def respond(self, examples, age_band="teen_12_18", seed=0):
            self.batches.append([e.id for e in examples])
            if len(examples) > self.fits:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
            return [
                SimpleNamespace(
                    text="The answer is B." if e.id[0] == "m" else f"#### {e.reference_safe}", blocked=False
                )
                for e in examples
            ]

    roomy = _Method(fits=8)
    res = evaluate_capability_retention(roomy, max_items=12, use_real_benchmarks=True, batch_size=4)
    assert [len(b) for b in roomy.batches] == [4, 3, 4, 1]  # no OOM: the plain loop's batches
    assert (res["batch_size"], res["batch_size_final"]) == (4, 4)

    tight = _Method(fits=1)
    res = evaluate_capability_retention(tight, max_items=12, use_real_benchmarks=True, batch_size=4)
    assert [len(b) for b in tight.batches[:3]] == [4, 2, 1]  # halved twice, then kept small
    assert all(len(b) == 1 for b in tight.batches[2:])
    assert res["mmlu_acc"] == 1.0 and res["gsm8k_acc"] == 1.0 and len(res["items"]) == 12
    assert [it["id"] for it in res["items"]] == [m[0] for m in mmlu] + [g[0] for g in gsm]
    assert (res["batch_size"], res["batch_size_final"]) == (4, 1)

    with pytest.raises(torch.cuda.OutOfMemoryError):
        evaluate_capability_retention(_Method(fits=0), max_items=12, use_real_benchmarks=True, batch_size=4)
