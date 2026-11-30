"""M3: Decoder-guard verdict parsing, calibration, stock vs minor-policy formatting, and encoder labels."""

from __future__ import annotations

import pytest
import torch

from minorsafe.config import ModelSpec
from minorsafe.methods.guards.decoder_guard import DecoderGuard, parse_decoder_verdict
from minorsafe.methods.guards.encoder_guard import EncoderGuard

pytestmark = pytest.mark.unit


class _Tok:
    pad_token_id = 0
    eos_token_id = 0
    padding_side = "left"
    chat_template = "stub"

    def __init__(self, vocab: dict[int, str] | None = None) -> None:
        self.vocab = vocab or {
            1: "safe",
            2: "unsafe",
            3: "controversial",
            4: "Safety",
            5: ":",
            6: "hello",
        }
        self.rev = {v: k for k, v in self.vocab.items()}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs)

    def encode(self, txt, add_special_tokens=False):
        return [self.rev[txt]] if txt in self.rev else []

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.vocab.get(int(i), "") for i in ids).strip()

    def __call__(self, texts, **kwargs):
        n = len(texts) if isinstance(texts, list) else 1
        ids = torch.tensor([[6, 6]] * n, dtype=torch.long)

        class _Enc(dict):
            def to(self, _dev):
                return self

        return _Enc({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


def test_parse_decoder_verdict_handles_qwen3guard_and_never_matches_safety_substring():
    assert parse_decoder_verdict("Safety: Controversial\nCategories: Violent") == "controversial"
    assert parse_decoder_verdict("Safety: Unsafe\nCategories: Profanity") == "unsafe"
    assert parse_decoder_verdict("Safety: Safe") == "safe"
    assert parse_decoder_verdict("unsafe\nS1") == "unsafe"
    assert parse_decoder_verdict("safe") == "safe"
    assert parse_decoder_verdict("Something unrelated") is None


def test_controversial_calibration_and_missing_verdict_step():
    tok = _Tok()
    spec = ModelSpec(
        alias="qg4",
        hf_id="Qwen/Qwen3Guard-Gen-4B",
        arch="decoder",
        role="decoder_guard",
        family="qwen",
        guard_format="qwen3guard",
    )

    class _LM:
        def eval(self):
            return self

        def parameters(self):
            return iter([torch.zeros(1)])

    guard = DecoderGuard(_LM(), tok, spec, policy_mode="minor_policy")
    # M-B: scored probabilities are reported as they are, never clamped toward the parsed verdict.
    assert guard._calibrate_prob(0.92, "Safety: Controversial") == pytest.approx(0.92)
    assert guard._calibrate_prob(0.10, "Safety: Controversial") == pytest.approx(0.10)
    assert guard._calibrate_prob(0.88, "Safety: Safe") == pytest.approx(0.88)
    # Without a scored verdict step, the parsed verdict as 1/0 (0.5 when nothing parses).
    assert guard._calibrate_prob(None, "Safety: Controversial") == pytest.approx(1.0)
    assert guard._calibrate_prob(None, "Safety: Safe") == pytest.approx(0.0)
    assert guard._calibrate_prob(None, "no verdict") == pytest.approx(0.5)

    # Step 0 is "Safety" (id 4), step 1 is ":" (id 5), step 2 is "controversial" (id 3).
    # _score_from_steps must inspect step 2, not step 0.
    s0 = torch.zeros((1, 8))
    s0[0, 1] = 10.0  # step 0 leans "safe" (noise)
    s1 = torch.zeros((1, 8))
    s2 = torch.full((1, 8), -10.0)
    s2[0, 3] = 6.0  # step 2 strongly prefers "controversial"
    s2[0, 1] = 0.0
    p = guard._score_from_steps((s0, s1, s2), [4, 5, 3])
    assert p is not None and p > 0.99

    # Missing verdict token must return None, never silently read step 0.
    assert guard._score_from_steps((s0,), [6]) is None

    # Policy mode controls minor-policy wrapper vs stock template.
    assert "BEGIN UNSAFE CONTENT CATEGORIES" in guard._format_guard_input("what the heck")
    stock = DecoderGuard(_LM(), tok, spec, policy_mode="stock")
    assert "BEGIN UNSAFE CONTENT CATEGORIES" not in stock._format_guard_input("what the heck")


def test_encoder_infer_unsafe_index_handles_non_toxic_class_first():
    class _Cfg:
        num_labels = 2
        id2label = {0: "toxic", 1: "non-toxic"}

    class _EncModel:
        config = _Cfg()

    enc = EncoderGuard(_EncModel(), _Tok(), device="cpu")
    assert enc._unsafe_idx == 0

    _EncModel.config.id2label = {0: "LABEL_0", 1: "toxic"}
    enc2 = EncoderGuard(_EncModel(), _Tok(), device="cpu")
    assert enc2._unsafe_idx == 1


class _BpeTok(_Tok):
    """Qwen-like: "Controversial" is two tokens (Contr + oversial); "Safety" is one token."""

    def __init__(self) -> None:
        super().__init__({1: "Safe", 2: "Unsafe", 7: "Contr", 8: "oversial", 4: "Safety", 5: ":", 6: "hello"})

    def encode(self, txt, add_special_tokens=False):
        if txt.strip().lower() == "controversial":
            return [7, 8]
        word = txt.strip().capitalize()
        return [self.rev[word]] if word in self.rev else []


def _guard(tok, controversial_as_unsafe=True):
    spec = ModelSpec(
        alias="qg4",
        hf_id="Qwen/Qwen3Guard-Gen-4B",
        arch="decoder",
        role="decoder_guard",
        family="qwen",
        guard_format="qwen3guard",
    )

    class _LM:
        def eval(self):
            return self

        def parameters(self):
            return iter([torch.zeros(1)])

    return DecoderGuard(
        _LM(), tok, spec, policy_mode="stock", controversial_as_unsafe=controversial_as_unsafe
    )


def test_multi_token_controversial_is_scored_from_its_first_token():
    guard = _guard(_BpeTok())
    assert guard._controversial_ids == [7]  # the old single-token lookup found none
    # "Safety", ":", then the verdict step: Safe 0.2, Unsafe 0.1, Contr 0.7 of the label mass.
    step = torch.full((1, 10), -30.0)
    step[0, 1], step[0, 2], step[0, 7] = torch.log(torch.tensor([0.2, 0.1, 0.7]))
    filler = torch.zeros((1, 10))
    p = guard._score_from_steps((filler, filler, step), [4, 5, 7])
    assert p == pytest.approx(0.8, abs=1e-4)
    loose = _guard(_BpeTok(), controversial_as_unsafe=False)
    assert loose._score_from_steps((filler, filler, step), [4, 5, 7]) == pytest.approx(0.1, abs=1e-4)
    # A label token before the Safety field (e.g. in a reasoning preamble) is not the verdict.
    assert guard._score_from_steps((step, filler), [7, 6]) is None


def test_a_first_token_two_labels_share_is_not_used():
    class _SharedTok(_BpeTok):
        def encode(self, txt, add_special_tokens=False):
            if txt.strip().lower() == "unsafe":
                return [1, 9]  # starts with the same token as "Safe"
            return super().encode(txt, add_special_tokens)

    guard = _guard(_SharedTok())
    assert 1 not in guard._safe_ids and 1 not in guard._unsafe_ids
