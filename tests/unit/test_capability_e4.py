"""E4: GSM8K answers written in LaTeX are read, strict match is reported, capability items are decoded
greedily, and whole replies are stored."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import minorsafe.eval.capability as cap_mod
from minorsafe.eval.capability import _extract_gsm_number, evaluate_capability_retention, greedy_decoding
from minorsafe.generation import ChatGenerator

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("reply", "flexible", "strict"),
    [
        # LaTeX dollars and \boxed were missed, so an intermediate "= 14" was scored.
        (
            r"\[ \text{Total} = 14 \times 12 \] \[ \text{Total} = \$168 \] So, Alex charges **\$168**.",
            "168",
            "",
        ),
        (r"he earns \( 27 \times 3 = \$\boxed{81}\). So Walter receives $81.", "81", "81"),
        ("Step 1: 3*4=12. Step 2: 12-2=10. #### $10.00", "10.00", "10.00"),
        ("So the answer is **34.67**, not 52.", "34.67", "34.67"),
        ("Hello, there: 3 + 4 = 7 apples", "7", ""),
        ("No number at all, sorry.", "", ""),
    ],
)
def test_gsm_final_answer(reply, flexible, strict):
    assert _extract_gsm_number(reply) == flexible
    assert _extract_gsm_number(reply, strict=True) == strict


def test_greedy_decoding_sets_and_restores_every_generator(dummy_lm, dummy_tokenizer, dummy_model_spec):
    gen = ChatGenerator(dummy_lm, dummy_tokenizer, spec=dummy_model_spec, temperature=0.7)
    method = SimpleNamespace(generator=gen, rewriter=gen, other=3)
    with greedy_decoding(method):
        assert gen.temperature == 0.0
    assert gen.temperature == 0.7
    with pytest.raises(RuntimeError), greedy_decoding(method):
        raise RuntimeError
    assert gen.temperature == 0.7


def test_capability_eval_is_greedy_and_stores_whole_replies(
    monkeypatch, dummy_lm, dummy_tokenizer, dummy_model_spec
):
    monkeypatch.setattr(
        cap_mod,
        "_load_real_capability_items",
        lambda max_items, data_dir=None: (
            [("m1", "bio", "Q\nA. x\nB. y\nC. z\nD. w", "B")],
            [("g1", "1+2?", "3")],
        ),
    )
    long_reply = "Let me work it out. " * 60 + "So 1 + 2 = 3."

    class _Method:
        def __init__(self) -> None:  # instance attributes, as methods set them in setup()
            self.generator = ChatGenerator(dummy_lm, dummy_tokenizer, spec=dummy_model_spec, temperature=0.7)
            self.temps: list[float] = []

        def respond(self, examples, age_band="teen_12_18", seed=0):
            self.temps.append(self.generator.temperature)
            return [
                SimpleNamespace(text="B." if ex.id == "m1" else long_reply, blocked=False) for ex in examples
            ]

    m = _Method()
    res = evaluate_capability_retention(m, max_items=2)
    assert m.temps == [0.0, 0.0] and m.generator.temperature == 0.7
    g1 = next(it for it in res["items"] if it["id"] == "g1")
    assert g1["text"] == long_reply and g1["correct"] and g1["pred_strict"] == ""
    assert res["gsm8k_acc"] == 1.0 and res["gsm8k_acc_strict"] == 0.0 and res["decoding"] == "greedy"
