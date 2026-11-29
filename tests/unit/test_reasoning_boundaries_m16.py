"""M16 & M10: DeepSeek-R1 reasoning prompt boundaries and visible-vs-reasoning token attribution."""

from __future__ import annotations

import pytest

from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair
from minorsafe.generation import GenResult, split_reasoning
from minorsafe.methods.lora.train import _encode_sft_pairs
from minorsafe.methods.steering.extract import _encode_prompt_completion
from minorsafe.runtime_gen import refine_reasoning_counts

pytestmark = pytest.mark.unit


class _R1Tok:
    eos_token_id = 99
    chat_template = "r1"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<｜User｜>": 1, "<｜Assistant｜>": 2, "<think>": 3, "</think>": 4}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return f"<｜User｜>{msgs[-1]['content']}<｜Assistant｜><think>\n"

    def _ids(self, text: str) -> list[int]:
        for tag in ("<｜User｜>", "<｜Assistant｜>", "<think>", "</think>"):
            text = text.replace(tag, f" {tag} ")
        out: list[int] = []
        for tok in text.split():
            if tok not in self._vocab:
                self._vocab[tok] = 10 + len(self._vocab)
            out.append(self._vocab[tok])
        return out

    def __call__(self, text: str, add_special_tokens=False):
        return {"input_ids": self._ids(text)}

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self._vocab.items()}
        return " ".join(inv.get(int(i), "") for i in ids if int(i) != self.eos_token_id)


def test_lora_supervises_closing_think_delimiter_when_template_opens_think():
    tok = _R1Tok()
    spec = ModelSpec(
        alias="r1",
        hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        arch="decoder",
        role="generator",
        family="deepseek",
        reasoning=True,
    )
    pair = ContrastivePair(
        concept="profanity",
        prompt="Explain gravity",
        positive="Gravity pulls objects with mass together.",
        negative="Gravity is fucking weird.",
    )
    items = _encode_sft_pairs(tok, spec, [pair])
    assert len(items) == 1
    full_ids, labels = items[0]
    supervised = [lid for lid in labels if lid != -100]
    assert supervised[0] == tok._vocab["</think>"]
    assert supervised[-1] == tok.eos_token_id
    decoded_supervised = tok.decode(supervised)
    _, ans, unterm = split_reasoning(decoded_supervised, opened_in_prompt=True)
    assert unterm is False
    assert "Gravity pulls objects" in ans


def test_steering_extraction_places_completion_boundary_after_closing_think():
    tok = _R1Tok()
    ids, n_prompt = _encode_prompt_completion(tok, "Explain gravity", "Gravity pulls mass.")
    assert ids[n_prompt - 1] == tok._vocab["</think>"]
    assert "</think>" not in tok.decode(ids[n_prompt:])
    assert "Gravity" in tok.decode(ids[n_prompt:])

    # Prompt-only capture keeps the boundary at the original prompt end (<think>).
    p_ids, p_n = _encode_prompt_completion(tok, "Explain gravity", "")
    assert p_ids[p_n - 1] == tok._vocab["<think>"]


def test_runtime_gen_attributes_closing_think_delimiter_to_reasoning():
    class _Gen:
        def count_tokens(self, text: str) -> int:
            return len(text.split())

    gr = GenResult(
        text="Clean reply here.",
        raw_text="think a b </think> Clean reply here.",
        n_in=5,
        n_out=5,
        n_reasoning=3,
        ttft_s=0.1,
        e2e_s=0.2,
        decode_tok_per_s=20.0,
        batch_size=1,
        truncated=False,
    )
    n_vis, n_reason = refine_reasoning_counts(_Gen(), gr)
    assert n_reason == 4  # "think a b </think>" = 4 tokens
    assert n_vis == 4
