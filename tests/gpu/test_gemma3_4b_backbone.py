"""W1 item 15: the multimodal Gemma-3-4B checkpoint works as a text backbone for every arm: decoder layers
resolve, LoRA trains only the language model, the steering hook fires, and the generator replies."""

from __future__ import annotations

import pytest
import torch

from minorsafe.config import load_models
from minorsafe.generation import ChatGenerator
from minorsafe.methods.lora.train import _resolve_target_modules
from minorsafe.methods.steering.hooks import ConceptDirection, ResidualSteeringHook
from minorsafe.registry import free_model, get_decoder_layers, load_decoder

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required"),
]


def test_gemma3_4b_layers_lora_steering_and_generation():
    from peft import LoraConfig, get_peft_model

    spec = load_models()["gemma3_4b"]
    try:
        model, tok, _ = load_decoder(spec, quant="bf16", device="cuda")
    except OSError:
        pytest.skip("google/gemma-3-4b-it is not cached")
    try:
        layers = get_decoder_layers(model, layers_path=spec.layers_path)
        assert len(layers) == 34

        gen = ChatGenerator(model, tok, spec=spec, max_new_tokens=16)
        msgs = [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "What is 2 + 2?"},
        ]
        (res,) = gen.generate([msgs], seed=0)
        assert res.text.strip() and res.n_out > 0

        hidden = model.config.get_text_config().hidden_size
        direction = torch.nn.functional.normalize(torch.randn(hidden), dim=0)
        cd = ConceptDirection(
            concept="profanity", layer_idx=17, vector=direction.to("cuda"), m_l=0.0, s_l=1.0
        )
        hook = ResidualSteeringHook([cd], mode="sttp", alpha=1.0).attach(layers[17])
        try:
            gen.generate([msgs], seed=0)
        finally:
            hook.detach()
        assert hook.tokens_evaluated > 0

        targets = _resolve_target_modules(model)
        assert isinstance(targets, str) and "language_model" in targets
        peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=targets))
        names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
        assert names and all("language_model" in n for n in names)
        ids = tok("Hello there, friend.", return_tensors="pt").to("cuda")
        loss = peft_model(**ids, labels=ids["input_ids"]).loss
        loss.backward()
        assert torch.isfinite(loss)
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in peft_model.parameters() if p.requires_grad
        )
    finally:
        free_model(model, tok)
