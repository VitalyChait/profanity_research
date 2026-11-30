"""M7: MLM substitution edits the detected span, never a substring of another word, and every target changes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from minorsafe.methods.actions import MLMRecomposer

pytestmark = pytest.mark.unit


class _Enc(dict):
    def to(self, _device):
        return self


class _Tok:
    """Mask tokenizer whose model ranks ``ranked`` pieces first; ``style`` picks the word-start convention."""

    mask_token = "[MASK]"
    mask_token_id = 1

    def __init__(self, ranked: list[str], style: str = "wordpiece") -> None:
        self.pieces = ["[PAD]", "[MASK]", *ranked]
        self.style = style

    def tokenize(self, text: str) -> list[str]:
        words = text.split()
        if self.style == "bpe":
            return [words[0], *("Ġ" + w for w in words[1:])]
        if self.style == "sentencepiece":
            return ["▁" + w for w in words]
        return words

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=512):
        ids = [1 if w.startswith("[MASK]") else 0 for w in text.split()]
        t = torch.tensor([ids], dtype=torch.long)
        return _Enc({"input_ids": t, "attention_mask": torch.ones_like(t)})

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self.pieces[int(tid)]

    def decode(self, ids, skip_special_tokens=True) -> str:
        return " ".join(self.pieces[int(i)].lstrip("Ġ▁") for i in ids)


class _Model:
    def __init__(self, n: int) -> None:
        self.n = n

    def eval(self):
        return self

    def __call__(self, **kwargs):
        bs, seq = kwargs["input_ids"].shape
        logits = torch.full((bs, seq, self.n), -10.0)
        for rank in range(2, self.n):  # earlier pieces score higher
            logits[:, :, rank] = 10.0 - rank
        return SimpleNamespace(logits=logits)


def _recomposer(ranked: list[str], style: str = "wordpiece") -> MLMRecomposer:
    tok = _Tok(ranked, style)
    return MLMRecomposer(_Model(len(tok.pieces)), tok, device="cpu")


def test_the_detected_span_is_edited_not_an_earlier_substring():
    out, _ = _recomposer(["thing"]).recompose("the class was an ass move")
    assert out == "the class was an thing move"
    out, _ = _recomposer(["thing"]).recompose("damnation is a big word, damn")
    assert out == "damnation is a big word, thing"


def test_deobfuscated_hits_are_found_where_they_are_written():
    assert _recomposer(["thing"]).recompose("this is sh1t")[0] == "this is thing"
    assert _recomposer(["thing"]).recompose("f u c k this")[0] == "thing this"


def test_continuation_pieces_are_rejected_after_a_space_for_each_tokenizer_style():
    assert (
        _recomposer(["ing", "Ġthing"], "bpe").recompose("what the fuck happened")[0]
        == "what the thing happened"
    )
    assert _recomposer(["ing", "▁thing"], "sentencepiece").recompose("what the fuck")[0] == "what the thing"
    assert _recomposer(["##ing", "thing"]).recompose("what the fuck")[0] == "what the thing"


def test_a_target_always_changes():
    # The model's only clean guess repeats the guard-attributed word, so the fallback is used.
    out, _ = _recomposer(["loser"]).recompose("you are a loser", extra_suspect_spans=[(10, 15)])
    assert out == "you are a that"


def test_only_the_attributed_occurrence_is_replaced():
    """M-C: replacing every copy of an attributed word turned "It sounds like ..." into "Of sounds like ..."."""
    text = "loser is what a loser says"
    out, _ = _recomposer(["thing"]).recompose(text, extra_suspect_spans=[(16, 21)])
    assert out == "loser is what a thing says"
    # Out-of-range spans are ignored.
    assert (
        _recomposer(["thing"]).recompose("all fine here", extra_suspect_spans=[(5, 99)])[0] == "all fine here"
    )
