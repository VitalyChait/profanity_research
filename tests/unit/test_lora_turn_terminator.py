"""M-D (1): LoRA completions end with the chat template's turn terminator and are truncated on the right."""

from __future__ import annotations

import pytest

from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair
from minorsafe.methods.lora.train import _encode_sft_pairs, turn_terminator_id

pytestmark = pytest.mark.unit

SPEC = ModelSpec(alias="g", hf_id="google/gemma-3-1b-it", arch="decoder", role="generator", family="gemma")


class _GemmaTok:
    """Gemma-style template: a turn closes with <end_of_turn>, while EOS is a different token."""

    eos_token_id = 1
    chat_template = "gemma"
    SPECIAL = {"<bos>": 2, "<eos>": 1, "<start_of_turn>": 105, "<end_of_turn>": 106}

    def __init__(self) -> None:
        self.vocab = dict(self.SPECIAL)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        out = "<bos>"
        for m in msgs:
            role = "model" if m["role"] == "assistant" else m["role"]
            out += f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n"
        return out + ("<start_of_turn>model\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        for tag in self.SPECIAL:
            text = text.replace(tag, f" {tag} ")
        return {"input_ids": [self.vocab.setdefault(t, 200 + len(self.vocab)) for t in text.split()]}


def _pair(prompt: str, positive: str) -> ContrastivePair:
    return ContrastivePair(concept="profanity", prompt=prompt, positive=positive, negative="ugh no")


def test_gemma_completions_end_with_end_of_turn_not_eos():
    tok = _GemmaTok()
    assert turn_terminator_id(tok, SPEC) == 106
    ((ids, labels),) = _encode_sft_pairs(tok, SPEC, [_pair("help me study", "Sure, start with a plan.")])
    supervised = [x for x in labels if x != -100]
    assert supervised[-1] == 106 and 1 not in supervised
    assert ids[0] == 2  # the prompt keeps its BOS


def test_long_examples_keep_the_prompt_and_lose_the_end_of_the_completion():
    tok = _GemmaTok()
    prompt = "please " * 20
    long_reply = " ".join(f"w{i}" for i in range(200))
    ((ids, labels),) = _encode_sft_pairs(tok, SPEC, [_pair(prompt, long_reply)], max_seq_len=64)
    n_prompt = sum(x == -100 for x in labels)
    assert len(ids) == 64 and ids[0] == 2
    assert ids[:n_prompt] == tok(tok.apply_chat_template([{"role": "user", "content": prompt}]))["input_ids"]
    # A prompt that leaves no room for a real completion is skipped rather than trained on.
    assert _encode_sft_pairs(tok, SPEC, [_pair("please " * 60, long_reply)], max_seq_len=64) == []


def test_without_a_template_the_terminator_is_eos():
    class _Plain(_GemmaTok):
        chat_template = None

    assert turn_terminator_id(_Plain(), SPEC) == 1


def test_a_terminator_generation_would_not_stop_on_falls_back_to_eos():
    tok = _GemmaTok()
    assert turn_terminator_id(tok, SPEC, stop_ids={1, 106}) == 106
    assert turn_terminator_id(tok, SPEC, stop_ids={1}) == 1


def test_stop_token_ids_merge_generation_config_and_tokenizer():
    from types import SimpleNamespace

    from minorsafe.methods.lora.train import stop_token_ids

    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[1, 106]))
    assert stop_token_ids(model, _GemmaTok()) == {1, 106}


def test_lora_targets_only_the_language_model_of_a_multimodal_checkpoint():
    import re

    import torch

    from minorsafe.methods.lora.train import _resolve_target_modules

    class _Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(2, 2)
            self.v_proj = torch.nn.Linear(2, 2)

    mm = torch.nn.Module()
    mm.model = torch.nn.Module()
    mm.model.language_model = torch.nn.Module()
    mm.model.language_model.layers = torch.nn.ModuleList([_Block()])
    mm.model.vision_tower = torch.nn.Module()
    mm.model.vision_tower.layers = torch.nn.ModuleList([_Block()])
    pattern = _resolve_target_modules(mm)
    assert [n for n, _ in mm.named_modules() if re.fullmatch(pattern, n)] == [
        "model.language_model.layers.0.q_proj",
        "model.language_model.layers.0.v_proj",
    ]
    text_only = torch.nn.Module()
    text_only.layers = torch.nn.ModuleList([_Block()])
    assert _resolve_target_modules(text_only) == ["q_proj", "v_proj"]
