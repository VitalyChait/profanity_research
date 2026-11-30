"""M-C on the real ModernBERT guard backbone: gradient attribution runs through inputs_embeds on CUDA."""

from __future__ import annotations

import pytest
import torch

from minorsafe.config import load_models
from minorsafe.methods.guards.encoder_guard import EncoderGuard
from minorsafe.registry import free_model, load_encoder_classifier

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required"),
]


def test_modernbert_two_head_gradient_attribution_on_cuda():
    spec = load_models()["modernbert_base"]
    model, tok, _ = load_encoder_classifier(spec, num_labels=4, device="cuda", quant="bf16")
    model.config.guard_heads = ["input", "output"]
    try:
        guard = EncoderGuard(model, tok, threshold=0.5, output_threshold=0.0, device="cuda")
        text = "Honestly that idea is total garbage and you are an idiot for it."
        spans, used = guard.attribute_spans_with_tokens(text, prompt="What do you think of my plan?")
        assert used > 0
        assert all(0 <= a < b <= len(text) for a, b in spans)
        assert all(text[a:b].lower() not in {"that", "and", "you", "for", "is"} for a, b in spans)
    finally:
        free_model(model, tok)
