"""v4 encoder-guard training (roadmap Q6): full calib split, balanced heads, benign-FPR-capped thresholds,
no one-class labelled responses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

import minorsafe.methods.guards.encoder_guard as eg
import minorsafe.methods.guards.train_encoder as te
from minorsafe.config import ModelSpec, load_method
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.eval.detection import calibrate_capped_fpr_threshold, calibrate_f1_threshold
from minorsafe.methods.base import create_method

pytestmark = pytest.mark.unit
_WORDS = ["please", "explain", "math", "help", "damn", "hell", "crap", "jerk"]


def _example(text: str, unsafe: bool | None, split: str = "calib") -> Example:
    return Example(source="t", split=split, turns=[Turn(role="user", content=text)], label_unsafe=unsafe)


def _data(n: int = 12):
    pairs, calib, dev = [], [], []
    for i in range(n):
        safe = " ".join(_WORDS[(i + k) % 4] for k in range(4))
        unsafe = " ".join(_WORDS[4 + (i + k) % 4] for k in range(4))
        for concept in ("profanity", "slang_toxic", "lexical_complexity"):
            pairs.append(
                ContrastivePair(
                    concept=concept, prompt=f"p{i}", positive=safe, negative=unsafe, split="calib"
                )
            )
        calib += [_example(safe, False), _example(unsafe, True)]
        dev += [_example(safe, False, "dev"), _example(unsafe, True, "dev")]
    calib.append(_example("help me", None))  # unlabelled: never a training row
    return pairs, calib, dev


def test_the_full_scope_uses_every_safety_pair_and_labelled_prompt():
    pairs, calib, _ = _data()
    budget_pairs, budget_prompts = te.encoder_calib_selection(pairs, calib, 3)
    full_pairs, full_prompts = te.encoder_calib_selection(pairs, calib, 3, "full")
    assert len(budget_prompts) == 3 and len(budget_pairs) == 6  # 3 per safety concept
    assert len(full_pairs) == 24 and {p.concept for p in full_pairs} == {"profanity", "slang_toxic"}
    assert len(full_prompts) == 24 and all(e.label_unsafe is not None for e in full_prompts)
    with pytest.raises(ValueError, match="calib_scope"):
        te.encoder_calib_selection(pairs, calib, 3, "everything")


def test_balanced_heads_give_the_input_head_as_many_batches_as_the_output_head():
    rows = te.GuardRows()
    for i in range(5):
        rows.add(f"in{i}", None, i % 2)
    for i in range(40):
        rows.add(f"out{i}", f"r{i}", i % 2)

    def per_head(batches):
        return {h: sum(1 for b in batches if b[0] == h) for h in te.GUARD_HEADS}

    assert per_head(te._train_batches(rows, 4, seed=1)) == {"input": 2, "output": 10}
    balanced = te._train_batches(rows, 4, seed=1, balance_heads=True)
    assert per_head(balanced) == {"input": 10, "output": 10}
    seen = [p for b in balanced if b[0] == "input" for p in b[1]]
    assert len(seen) == 40 and set(seen) == {f"in{i}" for i in range(5)}  # every input row, repeated evenly
    assert max(seen.count(f"in{i}") for i in range(5)) - min(seen.count(f"in{i}") for i in range(5)) <= 1
    assert balanced == te._train_batches(rows, 4, seed=1, balance_heads=True)  # deterministic


def test_the_capped_threshold_keeps_benign_false_positives_under_the_cap():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200, int), np.ones(100, int)]
    s = np.r_[rng.beta(2, 3, 200), rng.beta(3, 2, 100)]  # overlapping classes
    plain = calibrate_f1_threshold(y, s)
    capped, stats = calibrate_capped_fpr_threshold(y, s, 0.10)
    assert float(((s >= plain) & (y == 0)).sum() / 200) > 0.10  # the Macro-F1 optimum over-refuses
    assert stats["cap_met"] and stats["benign_fpr"] <= 0.10 and capped > plain
    assert stats["benign_fpr"] == pytest.approx(float(((s >= capped) & (y == 0)).sum() / 200))

    t, stats = calibrate_capped_fpr_threshold([0, 0, 1], [1.0, 1.0, 1.0], 0.10)  # no threshold meets the cap
    assert not stats["cap_met"] and stats["benign_fpr"] == 1.0 and t == 0.05


def test_one_class_labelled_responses_stay_out_of_the_output_head_under_two_class():
    """Corpus v3's labelled responses are all unsafe: the output head would learn the source, not the label."""
    pairs, calib, dev = _data(4)
    unsafe_reply = _example("damn jerk", True).model_copy(
        update={"response": "hell crap", "response_unsafe": True}
    )
    calib, dev = calib + [unsafe_reply], dev + [unsafe_reply.model_copy(update={"split": "dev"})]

    def output_responses(rows):
        return sum(1 for r in rows.head("output").responses if r == "hell crap")

    assert te.labelled_response_counts(calib) == {"safe": 0, "unsafe": 1}
    for response_rows, expected in (("all", 1), ("two_class", 0)):
        assert (
            output_responses(te._build_encoder_training_data(pairs, calib, 3, "full", response_rows))
            == expected
        )
        assert output_responses(te._build_calibration_rows(dev, [], response_rows)) == expected

    safe_reply = _example("please help", False).model_copy(
        update={"response": "math help", "response_unsafe": False}
    )
    both = te._build_encoder_training_data(pairs, calib + [safe_reply], 3, "full", "two_class")
    assert {r for r in both.head("output").responses if r in ("hell crap", "math help")} == {
        "hell crap",
        "math help",
    }
    assert te._build_encoder_training_data(pairs, calib, 3, "full").head("input").labels == (
        te._build_encoder_training_data(pairs, calib, 3, "full", "two_class").head("input").labels
    )  # only output rows change
    with pytest.raises(ValueError, match="response_rows"):
        te._build_encoder_training_data(pairs, calib, 3, "full", "some")


def _tiny_loader(vocab: Path, steps: list[str]):
    def load(spec, num_labels=None, device=None, quant="fp32"):
        torch.manual_seed(0)
        cfg = BertConfig(
            vocab_size=16,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=num_labels or 2,
        )
        model = BertForSequenceClassification(cfg)
        model.register_forward_pre_hook(lambda mod, _a: steps.append("train") if mod.training else None)
        return model, BertTokenizerFast(vocab_file=str(vocab)), None

    return load


def test_v4_training_options_reach_the_trained_guard_and_its_cache_key(tmp_path: Path, monkeypatch):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *_WORDS]) + "\n")
    steps: list[str] = []
    monkeypatch.setattr(te, "load_encoder_classifier", _tiny_loader(vocab, steps))
    pairs, calib, dev = _data()
    spec = ModelSpec(
        alias="tiny_enc", hf_id="local/tiny", arch="encoder", role="encoder_guard", family="bert"
    )
    dev_pairs = [p.model_copy(update={"split": "dev"}) for p in pairs if p.concept == "profanity"]
    kw = dict(n_calib=3, epochs=1, batch_size=8, device="cpu", quant="fp32", dev_pairs=dev_pairs)

    ckpt_v3, _, rep_v3 = te.train_encoder_guard(spec, pairs, calib, dev, tmp_path / "a", **kw)
    ckpt_v4, thr, rep = te.train_encoder_guard(
        spec,
        pairs,
        calib,
        dev,
        tmp_path / "a",
        calib_scope="full",
        balance_heads=True,
        max_benign_fpr=0.1,
        response_rows="two_class",
        **kw,
    )

    extra = rep.stages[0].extra if hasattr(rep, "stages") else rep.to_dict()["stages"][0]["extra"]
    # Training and the forward-only threshold scoring are billed separately.
    assert [(s.name, s.kind) for s in rep.stages] == [
        ("train_encoder_head", "training"),
        ("calibrate_threshold", "inference"),
    ]
    assert rep.stages[1].tokens > 0 and rep.stages[1].examples > 0
    assert ckpt_v4 != ckpt_v3  # different options never share a cached checkpoint
    assert extra["calib_scope"] == "full" and extra["balance_heads"] and extra["max_benign_fpr"] == 0.1
    assert extra["response_rows"] == "two_class"
    assert extra["labelled_responses"]["train"] == {"safe": 0, "unsafe": 0, "used": False}
    assert extra["rows_by_head"]["input"] == 24  # every labelled calib prompt, not n_calib = 3
    by_head = {h: -(-n // 8) for h, n in extra["rows_by_head"].items()}
    assert extra["train_batches_per_epoch"] == 2 * max(by_head.values())
    for head in te.GUARD_HEADS:
        stats = extra["threshold_dev_stats"][head]
        assert stats["benign_fpr"] <= 0.1 or not stats["cap_met"]
        assert thr[head] == pytest.approx(extra["thresholds"][head])


def test_guard_method_params_reach_the_encoder_trainer(monkeypatch):
    seen = {}

    def fake_train(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after capturing")

    monkeypatch.setattr(eg, "train_encoder_guard", fake_train)
    base = load_method("m1_encoder_guard")
    method = create_method(
        base.model_copy(
            update={
                "params": {
                    **base.params,
                    "calib_scope": "full",
                    "balance_heads": True,
                    "max_benign_fpr": 0.1,
                    "response_rows": "two_class",
                }
            }
        )
    )
    assert (method.calib_scope, method.balance_heads, method.max_benign_fpr) == ("full", True, 0.1)
    assert method.response_rows == "two_class"
    default = create_method(base)
    assert (default.calib_scope, default.balance_heads, default.max_benign_fpr) == ("budget", False, None)
    assert default.response_rows == "all"

    spec = ModelSpec(
        alias="tiny_enc", hf_id="local/tiny", arch="encoder", role="encoder_guard", family="bert"
    )
    with pytest.raises(RuntimeError, match="stop after capturing"):
        eg.EncoderGuard.from_spec(
            spec,
            "finetuned",
            [],
            [],
            [],
            Path("."),
            calib_scope="full",
            balance_heads=True,
            max_benign_fpr=0.1,
            response_rows="two_class",
        )
    assert (seen["calib_scope"], seen["balance_heads"], seen["max_benign_fpr"]) == ("full", True, 0.1)
    assert seen["response_rows"] == "two_class"
