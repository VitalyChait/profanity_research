"""Encoder guards are refit in every root, so they must train with deterministic kernels (item 26)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

import minorsafe.methods.guards.train_encoder as te
from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.methods.lora import train as lora_train

pytestmark = pytest.mark.unit

_WORDS = ["please", "explain", "math", "help", "damn", "hell", "crap", "jerk"]


def _data():
    pairs, calib, dev = [], [], []
    for i in range(16):
        safe = " ".join(_WORDS[(i + k) % 4] for k in range(4))
        unsafe = " ".join(_WORDS[4 + (i + k) % 4] for k in range(4))
        pairs.append(
            ContrastivePair(
                concept="profanity", prompt=f"p{i}", positive=safe, negative=unsafe, split="calib"
            )
        )
        for bucket, split in ((calib, "calib"), (dev, "dev")):
            for text, unsafe_label in ((safe, False), (unsafe, True)):
                bucket.append(
                    Example(
                        source="t",
                        split=split,
                        turns=[Turn(role="user", content=text)],
                        label_unsafe=unsafe_label,
                    )
                )
    return pairs, calib, dev


def test_every_training_step_runs_with_deterministic_kernels(tmp_path: Path, monkeypatch):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *_WORDS]) + "\n")
    seen: list[tuple[bool, bool, bool]] = []

    def fake_loader(spec, num_labels=None, device=None, quant="fp32"):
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

        def record(mod, _args):
            if mod.training:
                seen.append(
                    (
                        torch.are_deterministic_algorithms_enabled(),
                        torch.backends.cuda.mem_efficient_sdp_enabled(),
                        torch.backends.cuda.flash_sdp_enabled(),
                    )
                )

        model.register_forward_pre_hook(record)
        return model, BertTokenizerFast(vocab_file=str(vocab)), None

    monkeypatch.setattr(te, "load_encoder_classifier", fake_loader)
    before = torch.are_deterministic_algorithms_enabled()
    pairs, calib, dev = _data()
    spec = ModelSpec(
        alias="tiny_enc", hf_id="local/tiny", arch="encoder", role="encoder_guard", family="bert"
    )

    te.train_encoder_guard(
        spec,
        pairs,
        calib,
        dev,
        tmp_path / "a",
        n_calib=16,
        epochs=1,
        batch_size=8,
        device="cpu",
        quant="fp32",
    )

    assert seen and all(step == (True, False, False) for step in seen)
    assert torch.are_deterministic_algorithms_enabled() == before  # restored for the generation that follows


def test_both_trainers_share_one_context_and_hash_it():
    from minorsafe.methods import determinism

    assert lora_train.deterministic_training is determinism.deterministic_training
    assert te.deterministic_training is determinism.deterministic_training
    for module in (lora_train, te):
        assert '"minorsafe.methods.determinism"' in Path(module.__file__).read_text()


def _tiny_modernbert(num_labels: int = 4):
    from transformers import ModernBertConfig, ModernBertForMaskedLM, ModernBertForSequenceClassification

    cfg = ModernBertConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_labels=num_labels,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
        global_attn_every_n_layers=1,
        local_attention=16,
        max_position_embeddings=64,
    )
    return ModernBertForSequenceClassification(cfg), ModernBertForMaskedLM(cfg)


class _Tok:
    pad_token = "[PAD]"


def test_modernbert_runs_without_torch_compile():
    """Compiled ModernBERT trained a different guard under each process's Triton/inductor cache (item 36)."""
    from minorsafe.registry import eager_modernbert

    classifier, mlm = _tiny_modernbert()
    for model in (classifier, mlm):
        model.config.reference_compile = None  # transformers 4.x default: compile whenever Triton is present
        assert eager_modernbert(model) is model and model.config.reference_compile is False
    bert = BertForSequenceClassification(
        BertConfig(
            vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
        )
    )
    assert not hasattr(eager_modernbert(bert).config, "reference_compile")  # other encoders untouched


def test_every_encoder_loader_turns_modernbert_compile_off(monkeypatch):
    import transformers

    from minorsafe import registry

    classifier, mlm = _tiny_modernbert()
    for model in (classifier, mlm):
        model.config.reference_compile = True
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **k: classifier
    )
    monkeypatch.setattr(transformers.AutoModelForMaskedLM, "from_pretrained", lambda *a, **k: mlm)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())

    model, _, _ = registry.load_encoder_classifier("local/tiny", device="cpu", quant="fp32")
    assert model.config.reference_compile is False
    spec = ModelSpec(alias="tiny_mlm", hf_id="local/tiny", arch="encoder", role="encoder_mlm", family="bert")
    model, _ = registry.load_mlm(spec, device="cpu")
    assert model.config.reference_compile is False


def test_the_kernel_mode_is_part_of_the_guard_cache_key(monkeypatch):
    kw = dict(quant="bf16", n_calib=100, epochs=2, lr=3e-5, batch_size=16, seed=13)
    eager = te.encoder_setup_key("modernbert_base", **kw)
    monkeypatch.setattr(te, "TRAIN_KERNELS", "compiled")
    assert (
        te.encoder_setup_key("modernbert_base", **kw) != eager
    )  # compiled-trained checkpoints are never reused
