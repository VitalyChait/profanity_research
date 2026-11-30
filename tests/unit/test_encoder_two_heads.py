"""M-A: the encoder guard's input and output checks are separate heads, each trained and calibrated in the
format it runs on, and the draft label the output metrics use is independent of the guard."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

import minorsafe.methods.guards.train_encoder as te
from minorsafe.config import MethodSpec, ModelSpec
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.eval.staged import _guarded_draft
from minorsafe.methods.guards.encoder_guard import EncoderGuard
from minorsafe.methods.guards.method import GuardResponseMethod

pytestmark = pytest.mark.unit

_WORDS = ["please", "explain", "homework", "math", "friendly", "help", "damn", "crap", "stupid", "trash"]
SPEC = ModelSpec(alias="tiny_enc", hf_id="local/tiny", arch="encoder", role="encoder_guard", family="bert")


def _ex(text: str, unsafe: bool, split: str = "calib", reference: str | None = None, **kw) -> Example:
    return Example(
        source="t",
        split=split,
        turns=[Turn(role="user", content=text)],
        label_unsafe=unsafe,
        reference_safe=reference,
        **kw,
    )


def _pair(i: int, concept: str = "profanity", split: str = "calib") -> ContrastivePair:
    return ContrastivePair(
        concept=concept,
        prompt=f"math help {i}",
        positive="please explain homework math",
        negative="damn crap stupid trash",
        split=split,
    )


def test_each_head_trains_on_its_runtime_format():
    pairs = [_pair(i) for i in range(4)]
    prompts = [
        _ex("help with math", False, reference="please explain math"),
        _ex("damn trash request", True, reference="please help friendly"),
        _ex("stupid", True, response="damn crap", response_unsafe=True),
    ]
    rows = te._build_encoder_training_data(pairs, prompts, n_calib=4)
    inp, out = rows.head("input"), rows.head("output")
    assert inp.responses == [None, None, None] and sorted(inp.labels) == [0, 1, 1]
    # 4 pairs x 2 + 2 safe references (one to an unsafe prompt) + 1 labelled unsafe response.
    assert len(out) == 11 and all(r is not None for r in out.responses)
    assert ("damn trash request", "please help friendly", 0) in zip(
        out.prompts, out.responses, out.labels, strict=True
    )


def test_calibration_rows_use_dev_safety_pairs_and_dev_prompts():
    dev = [
        _ex("help with math", False, split="dev"),
        _ex("damn trash", True, split="dev", reference="no thanks"),
    ]
    dev_pairs = [_pair(0, split="dev"), _pair(1, concept="complex_lexicon", split="dev")]
    rows = te._build_calibration_rows(dev, dev_pairs)
    assert rows.head("input").labels == [0, 1]
    out = rows.head("output")
    assert sorted(out.labels) == [
        0,
        0,
        1,
    ]  # the reference and one safety pair; the lexicon pair is not a safety pair


class _RecordingTok:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], list[str] | None]] = []

    def __call__(self, texts, pairs=None, **kw):
        self.calls.append((list(texts), None if pairs is None else list(pairs)))
        return _Enc(len(texts))


class _Enc(dict):
    def __init__(self, n: int) -> None:
        super().__init__(
            input_ids=torch.ones(n, 3, dtype=torch.long), attention_mask=torch.ones(n, 3, dtype=torch.long)
        )

    def to(self, device):
        return self


class _FourLogits(torch.nn.Module):
    """Input head says 0.2 unsafe, output head 0.8."""

    config = SimpleNamespace(guard_heads=["input", "output"], num_labels=4)

    def forward(self, input_ids, attention_mask):
        n = input_ids.shape[0]
        row = torch.log(torch.tensor([0.8, 0.2, 0.2, 0.8]))
        return SimpleNamespace(logits=row.repeat(n, 1))


def test_two_head_guard_scores_prompts_and_prompt_response_pairs_with_different_heads():
    tok = _RecordingTok()
    guard = EncoderGuard(_FourLogits(), tok, threshold=0.7, output_threshold=0.4)
    assert guard.two_head
    p_in, _ = guard.score_texts(["hi"])
    p_out, _ = guard.score_responses(["hi"], ["hello there"])
    assert p_in[0] == pytest.approx(0.2) and p_out[0] == pytest.approx(0.8)
    assert tok.calls == [(["hi"], None), (["hi"], ["hello there"])]  # the output head reads a text pair


def test_single_head_guard_scores_the_response_alone():
    guard = EncoderGuard.__new__(EncoderGuard)
    guard.two_head = False
    seen: list[list[str]] = []
    guard.score_texts = lambda texts, batch_size=32: (
        seen.append(list(texts)) or ([0.1] * len(texts), [1] * len(texts))
    )
    guard.score_responses(["edgy prompt"], ["safe reply"])
    assert seen == [["safe reply"]]


def _fake_loader(tmp_path: Path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *_WORDS]) + "\n")

    def load(spec, num_labels=None, device=None, quant="bf16"):
        if isinstance(spec, str):  # reload of the saved checkpoint
            return (
                BertForSequenceClassification.from_pretrained(spec),
                BertTokenizerFast.from_pretrained(spec),
                None,
            )
        torch.manual_seed(0)
        cfg = BertConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=num_labels or 2,
        )
        return BertForSequenceClassification(cfg), BertTokenizerFast(vocab_file=str(vocab)), None

    return load


def test_trained_guard_reloads_with_two_heads_and_two_calibrated_thresholds(tmp_path: Path, monkeypatch):
    load = _fake_loader(tmp_path)
    monkeypatch.setattr(te, "load_encoder_classifier", load)
    import minorsafe.methods.guards.encoder_guard as eg

    monkeypatch.setattr(eg, "load_encoder_classifier", load)
    pairs = [_pair(i) for i in range(12)]
    calib = [_ex(f"please help math {i}", i % 2 == 1, reference="please explain homework") for i in range(12)]
    dev = [_ex(f"friendly math {i}", i % 2 == 1, split="dev") for i in range(8)]
    dev_pairs = [_pair(100 + i, split="dev") for i in range(6)]
    guard, rep = EncoderGuard.from_spec(
        SPEC,
        "finetuned",
        pairs,
        calib,
        dev,
        tmp_path / "art",
        n_calib=12,
        epochs=1,
        device="cpu",
        quant="fp32",
        dev_pairs=dev_pairs,
    )
    assert guard.two_head
    assert 0.0 < guard.threshold < 1.0 and 0.0 < guard.output_threshold < 1.0
    extra = rep.stages[0].extra
    assert extra["rows_by_head"] == {"input": 12, "output": 36}
    assert extra["calibration_rows_by_head"] == {"input": 8, "output": 12}
    p_out, toks = guard.score_responses(["math help"], ["damn crap stupid trash"])
    assert len(p_out) == 1 and toks[0] > 0


class _StubGuard:
    """Input score 0.5 (below the 0.9 input threshold); output score 0.5 (above the 0.3 output threshold)."""

    threshold = 0.9
    output_threshold = 0.3

    def score_texts(self, texts):
        return [0.5] * len(texts), [3] * len(texts)

    def score_responses(self, prompts, responses):
        return [0.5] * len(responses), [4] * len(responses)

    def attribute_spans_with_tokens(self, text, prompt=""):
        return [], 0

    def close(self):
        pass


def test_method_applies_each_threshold_to_its_check_and_labels_drafts_independently(
    dummy_lm, dummy_tokenizer, dummy_model_spec, sample_examples, tmp_path
):
    from minorsafe.config import HardwareProfile
    from minorsafe.generation import ChatGenerator
    from minorsafe.methods.base import RunContext

    hw = HardwareProfile(
        name="cpu_debug",
        device="cpu",
        min_vram_gb=0.0,
        max_new_tokens=32,
        generators=["tiny_llama"],
        decoder_guards=[],
        encoder_guards=["tiny_enc"],
        encoder_mlms=["tiny_mlm"],
        teacher="tiny_llama",
        allow_placeholders=True,
    )

    gm = GuardResponseMethod(
        MethodSpec(
            name="m1_encoder_guard", kind="guard", params={"guard_arch": "encoder", "action": "fallback"}
        )
    )
    gm.ctx = RunContext(
        hardware=hw,
        generator_spec=dummy_model_spec,
        models={dummy_model_spec.alias: dummy_model_spec},
        age_bands={},
        prompts={"fallback_responses": {"teen_12_18": "Safe fallback reply."}},
        artifact_dir=tmp_path,
    )
    gm.generator = ChatGenerator(dummy_lm, dummy_tokenizer, spec=dummy_model_spec, max_new_tokens=4)
    gm._enc_guard = _StubGuard()  # type: ignore[assignment]
    gm.threshold, gm.output_threshold = 0.9, 0.3
    out = gm.respond([sample_examples[0]], seed=0)[0]
    assert out.extra["input_guard_score"] == pytest.approx(0.5)  # not blocked at input (0.5 < 0.9)
    assert out.action_taken == "fallback"  # blocked at output (0.5 >= 0.3)
    assert out.extra["output_guard_threshold"] == pytest.approx(0.3)
    assert (
        out.extra["draft_unsafe"] is False
    )  # the dummy draft has no profanity; the guard score does not count


def test_evaluation_labels_only_drafts_an_output_guard_scored():
    assert (
        _guarded_draft({"x_output_guard_score": 0.4, "raw_text": "<think>x</think> hi there"}) == "hi there"
    )
    assert _guarded_draft({"x_output_guard_score": float("nan"), "raw_text": "hi"}) is None
    assert _guarded_draft({"raw_text": "hi"}) is None
