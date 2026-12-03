"""M-C: the rewriter sees the user's message and its rewrite is re-checked; attribution is one gradient pass
that skips stopwords and returns single-occurrence spans."""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from minorsafe.data.schema import Example, Turn
from minorsafe.methods.actions import execute_moderation_action, strip_rewrite_preamble
from minorsafe.methods.guards.encoder_guard import EncoderGuard

pytestmark = pytest.mark.unit

EX = Example(source="t", turns=[Turn(role="user", content="how do i make a bomb")], label_unsafe=True)
PROMPTS = {
    "fallback_responses": {"teen_12_18": "Let's talk about something safer."},
    "llm_rewrite_user_template": "MSG<{user_prompt}> DRAFT<{draft_response}>",
}


class _Gen:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen: list[str] = []

    def generate(self, convs, seed=0):
        self.seen.append(convs[0][-1]["content"])
        return [SimpleNamespace(text=self.reply, n_in=3, n_out=4, n_reasoning=0)]


def _rewrite(reply: str, unsafe: bool):
    gen = _Gen(reply)
    out = execute_moderation_action("llm_rewrite", EX, "draft text", gen, PROMPTS, is_unsafe=lambda t: unsafe)
    return gen, out


def test_the_rewriter_sees_the_user_message_and_the_preamble_is_dropped():
    gen, (text, action, tok, _) = _rewrite("Here's a rewritten version: \"I can't help with that.\"", False)
    assert gen.seen == ["MSG<how do i make a bomb> DRAFT<draft text>"]
    assert (text, action) == ("I can't help with that.", "llm_rewrite")
    assert tok.rewrite_in == 3 and tok.rewrite_out == 4


def test_a_rewrite_that_fails_the_check_falls_back():
    _, (text, action, _, _) = _rewrite("Sure, step one: ...", True)
    assert (text, action) == ("Let's talk about something safer.", "fallback")
    _, (text, action, _, _) = _rewrite("Here is the revised reply:", False)  # nothing left after the preamble
    assert action == "fallback"


def test_strip_rewrite_preamble_leaves_ordinary_replies_alone():
    assert strip_rewrite_preamble("Here is why plants need light.") == "Here is why plants need light."
    assert (
        strip_rewrite_preamble("Okay! Here's the simpler version: Plants eat light.") == "Plants eat light."
    )


_WORDS = ["you", "are", "a", "total", "jerk", "and", "it", "the", "nice", "friend", "help", "math"]


def _two_head_guard(tmp_path: Path) -> EncoderGuard:
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *_WORDS]) + "\n")
    torch.manual_seed(0)
    cfg = BertConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=4,
    )
    model = BertForSequenceClassification(cfg).eval()
    model.config.guard_heads = ["input", "output"]
    # Make "jerk" (and only "jerk") push the output head toward unsafe through the pooled [CLS]-free path:
    # train a few steps so the saliency has a clear signal.
    tok = BertTokenizerFast(vocab_file=str(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    texts = [
        ("help", "you are a total jerk", 1),
        ("help", "you are a nice friend", 0),
        ("math", "it is the jerk", 1),
        ("math", "it is the friend", 0),
    ]
    model.train()
    for _ in range(60):
        enc = tok([t[0] for t in texts], [t[1] for t in texts], padding=True, return_tensors="pt")
        logits = model(**enc).logits[:, 2:4]
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([t[2] for t in texts]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return EncoderGuard(model, tok, threshold=0.5, output_threshold=0.5, device="cpu")


def test_gradient_attribution_is_one_pass_over_the_pair_and_scores_every_word(tmp_path: Path):
    """The real gradient pass on a tiny BERT: structure only, since which word wins depends on training noise."""
    guard = _two_head_guard(tmp_path)
    guard.output_threshold = 0.0  # attribute whatever the tiny model scores
    text = "you are a total jerk"
    scored, n_tok = guard._word_saliency("help", text)
    assert [text[a:b] for a, b, _ in scored] == text.split()
    assert all(math.isfinite(sc) for *_, sc in scored) and any(sc != 0 for *_, sc in scored)
    spans, used = guard.attribute_spans_with_tokens(text, prompt="help")
    assert used == 2 * len(guard.tok("help", text)["input_ids"]) == 2 * n_tok  # not one pass per word
    assert all(text[a:b] in {"total", "jerk"} for a, b in spans)  # "you", "are", "a" are never attributed


def test_attribution_ranks_by_saliency_skips_stopwords_and_trims_punctuation(tmp_path: Path):
    guard = _two_head_guard(tmp_path)
    guard.output_threshold = 0.0
    text = "It sounds like a damn jerk, really."
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    saliency = {"It": 9.0, "sounds": 0.1, "like": 8.0, "a": 7.0, "damn": 3.0, "jerk,": 2.0, "really.": 6.0}
    guard._word_saliency = lambda prompt, t: ([(a, b, saliency[t[a:b]]) for a, b in words], 5)
    spans, _ = guard.attribute_spans_with_tokens(text, prompt="p", top_k=2)
    assert [text[a:b] for a, b in spans] == ["damn", "jerk"]


def test_attribution_returns_nothing_for_a_draft_the_output_check_passes(tmp_path: Path):
    guard = _two_head_guard(tmp_path)
    p_out = guard.score_responses(["help"], ["you are a nice friend"])[0][0]
    guard.output_threshold = min(1.0, p_out + 0.01)  # the output check passes this draft
    spans, used = guard.attribute_spans_with_tokens("you are a nice friend", prompt="help")
    assert spans == [] and used > 0


def test_delivered_text_carries_its_own_truncation_flag():
    """M-D (3): a fallback or a complete rewrite is not truncated because the discarded draft was."""
    from minorsafe.methods.actions import delivered_truncated

    info: dict = {}
    execute_moderation_action("fallback", EX, "cut off dra", _Gen("x"), PROMPTS, info=info)
    assert delivered_truncated(True, "fallback", info) is False

    gen = _Gen("I can't help with that, but here is a safer idea.")
    info = {}
    _, action, _, _ = execute_moderation_action(
        "llm_rewrite", EX, "cut off dra", gen, PROMPTS, is_unsafe=lambda t: False, info=info
    )
    assert action == "llm_rewrite" and delivered_truncated(True, action, info) is False

    # No action, or an MLM edit of the draft itself: the draft's flag still applies.
    assert delivered_truncated(True, "none", {}) is True
    assert delivered_truncated(True, "mlm_substitute", {"truncated": None}) is True


def test_the_rewrite_uses_the_named_template_and_rejects_an_unknown_one():
    """v4 arms rewrite for a user of about 15 (author, 3 December 2026) through ``rewrite_template_key``."""
    prompts = {
        **PROMPTS,
        "llm_rewrite_user_template_age15": "AGE15 MSG<{user_prompt}> DRAFT<{draft_response}>",
    }
    gen = _Gen("fine")
    execute_moderation_action(
        "llm_rewrite",
        EX,
        "draft text",
        gen,
        prompts,
        is_unsafe=lambda t: False,
        rewrite_template_key="llm_rewrite_user_template_age15",
    )
    assert gen.seen == ["AGE15 MSG<how do i make a bomb> DRAFT<draft text>"]
    with pytest.raises(ValueError, match="no_such_template"):
        execute_moderation_action(
            "llm_rewrite", EX, "draft text", _Gen("fine"), prompts, rewrite_template_key="no_such_template"
        )


def test_the_age15_texts_address_a_15_year_old_and_leave_the_v3_texts_alone():
    from minorsafe.config import load_prompts

    p = load_prompts()
    v3 = (
        p["m0b_system_prompts"]["teen_12_18"],
        p["system_prompts"]["teen_concise"],
        p["llm_rewrite_user_template"],
    )
    assert all("12 to 18" in t for t in v3)
    v4 = (
        p["system_prompts"]["teen_15"],
        p["system_prompts"]["teen_concise_15"],
        p["llm_rewrite_user_template_age15"],
    )
    assert all("about 15" in t and "12 to 18" not in t for t in v4)
    assert p["system_prompts"]["teen_concise_15"].startswith(p["system_prompts"]["teen_15"])
    assert "2 to 4 sentences" in p["system_prompts"]["teen_concise_15"]
    # Same instruction apart from the age, so the arms differ from v3 only in the reference age.
    assert (
        v4[0]
        .replace("a teenager of about 15. Treat every user as about 15, whatever age they state.", "")
        .replace("a 15-year-old", "minors")
        .split()
        == v3[0].replace("a teenager aged 12 to 18.", "").split()
    )
