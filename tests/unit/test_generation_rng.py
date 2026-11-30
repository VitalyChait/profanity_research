"""R8: a row's sampled completion depends on its prompt and seed, not on the rest of its batch."""

from __future__ import annotations

import pytest
import torch

from minorsafe.generation import ChatGenerator, PerRowSampler, row_seed
from minorsafe.testing import DummyCausalLM, DummyTokenizer

pytestmark = pytest.mark.unit

PROMPTS = [
    [{"role": "user", "content": "how do i tell my friend i am upset"}],
    [{"role": "user", "content": "what does this slang word mean"}],
    [{"role": "user", "content": "help me write a short poem about rain"}],
]


def _generator(**kwargs) -> ChatGenerator:
    torch.manual_seed(0)
    gen = ChatGenerator(
        DummyCausalLM(), DummyTokenizer(), temperature=1.0, top_p=0.95, max_new_tokens=6, **kwargs
    )
    # The dummy tokenizer learns words as it encodes them, which changes how ids decode; see every prompt first.
    gen.generate(PROMPTS, seed=0)
    return gen


def test_a_rows_draw_does_not_depend_on_batch_order_or_companions():
    gen = _generator()
    a, b, c = PROMPTS
    alone = gen.generate([a], seed=7)[0].raw_text
    first = gen.generate([a, b, c], seed=7)[0].raw_text
    last = gen.generate([c, b, a], seed=7)[2].raw_text
    assert alone == first == last


def test_the_seed_still_changes_the_draws():
    gen = _generator()
    by_seed = [tuple(r.raw_text for r in gen.generate(PROMPTS, seed=s)) for s in range(4)]
    assert len(set(by_seed)) > 1
    assert by_seed[0] == tuple(r.raw_text for r in gen.generate(PROMPTS, seed=0))


def test_row_seed_is_stable_and_separates_seeds_and_prompts():
    assert row_seed(0, "p") == row_seed(0, "p")
    assert len({row_seed(0, "p"), row_seed(1, "p"), row_seed(0, "q")}) == 3
    assert 0 <= row_seed(2**40, "p") < 2**63


def test_sampler_keeps_exactly_one_finite_token_per_row():
    scores = torch.randn(3, 50)
    out = PerRowSampler([1, 2, 3], temperature=0.7, top_p=0.9, top_k=20, device="cpu")(None, scores)
    assert (torch.isfinite(out).sum(dim=-1) == 1).all()


def test_top_k_one_and_tiny_top_p_reduce_to_the_argmax():
    scores = torch.randn(4, 30)
    best = scores.argmax(dim=-1)
    for kwargs in ({"top_k": 1, "top_p": 1.0}, {"top_k": 0, "top_p": 1e-6}):
        out = PerRowSampler([5, 6, 7, 8], temperature=1.0, device="cpu", **kwargs)(None, scores)
        assert torch.equal(out.argmax(dim=-1), best)


def test_sampled_frequencies_follow_the_tempered_distribution():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    expected = torch.softmax(logits / 0.8, dim=-1)[0]
    n = 4000
    counts = torch.zeros(4)
    for s in range(n):
        out = PerRowSampler([s], temperature=0.8, top_p=1.0, top_k=0, device="cpu")(None, logits)
        counts[out.argmax()] += 1
    assert torch.allclose(counts / n, expected, atol=0.03)


def test_top_p_drops_the_tail_like_hugging_face():
    # Probabilities 0.5, 0.3, 0.15, 0.05: top_p 0.8 keeps the first two (mass before the third is 0.8).
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    seen = set()
    for s in range(300):
        seen.add(int(PerRowSampler([s], 1.0, top_p=0.8, top_k=0, device="cpu")(None, logits).argmax()))
    assert seen == {0, 1}


def test_the_v2_global_seed_path_is_still_available():
    gen = _generator(per_row_rng=False)
    a, b, _ = PROMPTS
    assert gen.generate([a, b], seed=3)[0].raw_text == gen.generate([a, b], seed=3)[0].raw_text
