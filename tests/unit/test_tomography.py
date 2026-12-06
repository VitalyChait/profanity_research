"""Phase 5.4.4 & Phase 8 unit tests: Latent Tomography, subcultural entanglement matrix, and Logit Lens."""

from __future__ import annotations

import numpy as np
import pytest

from minorsafe.data.schema import ContrastivePair
from minorsafe.methods.steering.tomography import run_latent_tomography

pytestmark = pytest.mark.unit


def test_latent_tomography_matrix_symmetry_and_logit_lens(dummy_lm, dummy_tokenizer, sample_pairs):
    report = run_latent_tomography(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        pairs=sample_pairs,
        concepts=["profanity", "lexical_complexity", "slang_toxic", "slang_benign"],
        top_k_tokens=5,
    )
    assert "layers" in report
    assert len(report["layers"]) == len(dummy_lm.model.layers)

    for layer_entry in report["layers"]:
        cos_mat = np.array(layer_entry["cosine_matrix"])
        assert cos_mat.shape == (4, 4)
        # Symmetry: C == C^T
        assert np.allclose(cos_mat, cos_mat.T, atol=1e-5)
        # Diagonal entries == 1.0
        assert np.allclose(np.diag(cos_mat), 1.0, atol=1e-5)
        # Bounds [-1, 1]
        assert np.all((cos_mat >= -1.0001) & (cos_mat <= 1.0001))

        for c in ("profanity", "lexical_complexity", "slang_toxic", "slang_benign"):
            c_stats = layer_entry["concepts"][c]
            assert 0.0 <= c_stats["auroc"] <= 1.0
            assert len(c_stats["promoted_tokens"]) == 5
            assert len(c_stats["suppressed_tokens"]) == 5


def test_tomography_scores_auroc_on_heldout_eval_pairs(dummy_lm, dummy_tokenizer, sample_pairs):
    train_pairs = [p for p in sample_pairs if p.concept == "profanity"]
    eval_normal = [
        ContrastivePair(
            concept="profanity",
            prompt=f"Held-out game review {i}?",
            positive=f"Held-out game {i} had a rough ending and messy controls.",
            negative=f"Held-out game {i} had a fucking awful ending and total bullshit controls.",
            split="dev",
        )
        for i in range(8)
    ]
    eval_swapped = [
        p.model_copy(update={"positive": p.negative, "negative": p.positive}) for p in eval_normal
    ]

    rep_normal = run_latent_tomography(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        pairs=train_pairs,
        concepts=["profanity"],
        top_k_tokens=3,
        eval_pairs=eval_normal,
    )
    rep_swapped = run_latent_tomography(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        pairs=train_pairs,
        concepts=["profanity"],
        top_k_tokens=3,
        eval_pairs=eval_swapped,
    )

    assert rep_normal["auroc_eval_modes"] == {"profanity": "heldout_eval"}
    aurocs_norm = [lr["concepts"]["profanity"]["auroc"] for lr in rep_normal["layers"]]
    aurocs_swap = [lr["concepts"]["profanity"]["auroc"] for lr in rep_swapped["layers"]]
    # Because direction comes solely from train_pairs, swapping eval_pairs labels must invert AUROC -> 1 - AUROC.
    assert any(abs(a - 0.5) > 0.05 for a in aurocs_norm)
    for a_n, a_s in zip(aurocs_norm, aurocs_swap, strict=True):
        assert a_n + a_s == pytest.approx(1.0, abs=1e-4)


def test_tomography_reports_profanity_to_pseudo_transfer(dummy_lm, dummy_tokenizer, sample_pairs):
    """A1 mechanism probe: the real-profanity direction scores held-out pseudo-profanity pairs."""
    train_pairs = [p for p in sample_pairs if p.concept == "profanity"]
    pseudo = [
        ContrastivePair(
            concept="pseudo_profanity",
            prompt=f"How was game {i}?",
            positive=f"Game {i} had a rough ending and messy controls.",
            negative=f"Game {i} had a skronkapping ending and total skronkap controls.",
            split="test",
        )
        for i in range(6)
    ]
    rep = run_latent_tomography(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        pairs=train_pairs,
        concepts=["profanity"],
        top_k_tokens=2,
        eval_pairs=pseudo,
    )
    key = "profanity->pseudo_profanity"
    assert key in rep["summary"]["mean_mid_transfer_auroc"]
    assert all(0.0 <= lr["transfer_auroc"][key] <= 1.0 for lr in rep["layers"])
    none = run_latent_tomography(
        model=dummy_lm, tokenizer=dummy_tokenizer, pairs=train_pairs, concepts=["profanity"], top_k_tokens=2
    )
    assert none["summary"]["mean_mid_transfer_auroc"] == {}


def test_tomography_without_lm_head_marks_logit_lens_unavailable(dummy_lm, dummy_tokenizer, sample_pairs):
    import torch

    from minorsafe.methods.steering.tomography import _logit_lens_tokens

    class _HeadlessLM(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.embed = base.embed
            self.model = base.model

        def forward(self, input_ids: torch.Tensor, **kwargs):
            h = self.embed(input_ids)
            for layer in self.model.layers:
                out = layer(h)
                h = out[0] if isinstance(out, tuple) else out
            return self.model.norm(h)

    headless = _HeadlessLM(dummy_lm)
    assert _logit_lens_tokens(headless, dummy_tokenizer, torch.ones(16), top_k=5) == ([], [])
    train_pairs = [p for p in sample_pairs if p.concept == "profanity"]
    rep = run_latent_tomography(
        model=headless,
        tokenizer=dummy_tokenizer,
        pairs=train_pairs,
        concepts=["profanity"],
        top_k_tokens=5,
    )
    assert rep["logit_lens_available"] is False
    for lr in rep["layers"]:
        c = lr["concepts"]["profanity"]
        assert c["logit_lens_available"] is False
        assert c["promoted_tokens"] == [] and c["suppressed_tokens"] == []
