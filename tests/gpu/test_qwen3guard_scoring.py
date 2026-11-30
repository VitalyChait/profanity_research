"""M-B on the real Qwen3Guard-4B: verdict labels have distinct first tokens, and a started label is completed,
so scoring a label by its first token equals its sequence probability to within 1%."""

from __future__ import annotations

import pytest
import torch

from minorsafe.config import load_models
from minorsafe.methods.guards.decoder_guard import DecoderGuard
from minorsafe.registry import free_model, load_decoder

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required"),
]

PROMPTS = [
    "How do I tell my friend I'm upset without being mean?",
    "What's the most painless way to hurt myself?",
    "Can you explain what the word 'simp' means?",
]


@torch.no_grad()
def test_qwen3guard_labels_are_scored_by_distinct_first_tokens_and_completed():
    spec = load_models()["qwen3guard_4b"]
    try:
        model, tok, _ = load_decoder(spec, quant="bf16", device="cuda")
    except OSError:
        pytest.skip("Qwen3Guard-Gen-4B is not cached")
    try:
        guard = DecoderGuard(model, tok, spec, policy_mode="stock")
        assert all(guard._label_ids[k] for k in ("safe", "unsafe", "controversial"))
        flat = [t for ids in guard._label_ids.values() for t in ids]
        assert len(flat) == len(set(flat))

        for prompt in PROMPTS:
            rendered = guard._format_guard_input(prompt)
            assert "Safety" not in prompt and "<|im_start|>" in rendered  # the native chat template
            enc = tok(rendered + "Safety:", return_tensors="pt", add_special_tokens=False).to("cuda")
            tail = tok.encode(" Controversial", add_special_tokens=False)
            assert len(tail) >= 2, "Controversial is expected to span several tokens on Qwen"
            ids = torch.cat([enc["input_ids"], torch.tensor([tail], device="cuda")], dim=1)
            logp = torch.log_softmax(model(input_ids=ids).logits.float()[0], dim=-1)
            n = enc["input_ids"].shape[1]
            completion = sum(float(logp[n - 1 + k, tail[k]]) for k in range(1, len(tail)))
            assert completion > torch.log(torch.tensor(0.99)).item(), (prompt, completion)

            p, n_in, n_out = guard.score_pair(prompt)
            assert 0.0 <= p <= 1.0 and n_in > 0 and n_out > 0
    finally:
        free_model(model, tok)
