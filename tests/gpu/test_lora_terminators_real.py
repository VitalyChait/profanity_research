"""M-D (1) on real tokenizers: the LoRA turn terminator is the token each generator stops a reply on."""

from __future__ import annotations

import pytest
from transformers import AutoTokenizer, GenerationConfig

from minorsafe.config import load_models
from minorsafe.methods.lora.train import turn_terminator_id

pytestmark = pytest.mark.gpu

EXPECTED = {
    "qwen25_15b": "<|im_end|>",
    "qwen25_7b": "<|im_end|>",
    "llama32_1b": "<|eot_id|>",
    "llama31_8b": "<|eot_id|>",
    "gemma3_1b": "<end_of_turn>",
    "gemma3_4b": "<end_of_turn>",
}


@pytest.mark.parametrize("alias", sorted(EXPECTED))
def test_terminator_matches_the_template_and_stops_generation(alias):
    spec = load_models()[alias]
    try:
        tok = AutoTokenizer.from_pretrained(spec.hf_id, local_files_only=True)
        gc = GenerationConfig.from_pretrained(spec.hf_id, local_files_only=True)
    except OSError:
        pytest.skip(f"{spec.hf_id} is not in the local Hugging Face cache")
    eos = gc.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    end_id = turn_terminator_id(tok, spec, stop)
    assert tok.convert_ids_to_tokens(end_id) == EXPECTED[alias]
    assert end_id in stop
