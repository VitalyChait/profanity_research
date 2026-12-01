"""R3 / AC-5: trained artifacts are reused only under the inputs they were built from."""

from __future__ import annotations

from pathlib import Path

import pytest

from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.methods.artifacts import IDENTITY_FILE, artifact_identity, code_digest
from minorsafe.methods.steering.extract import extract_or_load_directions
from minorsafe.methods.steering.sweep import sweep_steering_hyperparams
from minorsafe.utils import read_json, write_json

pytestmark = pytest.mark.unit


def _extract(lm, tok, pairs, store: Path, *, concepts=("profanity", "lexical_complexity"), data_digest="d1"):
    return extract_or_load_directions(
        model=lm,
        tokenizer=tok,
        model_alias="tiny_llama",
        quant="fp32",
        pairs=pairs,
        concepts=list(concepts),
        layer_indices=[1],
        artifact_dir=store,
        n_calib=6,
        data_digest=data_digest,
    )


def test_steering_vectors_are_rebuilt_when_data_order_or_identity_changes(
    dummy_lm, dummy_tokenizer, sample_pairs, tmp_path: Path
):
    store = tmp_path / "artifacts"
    _, rep = _extract(dummy_lm, dummy_tokenizer, sample_pairs, store)
    assert rep.cached is False
    (first,) = store.glob("steer_tiny_llama_fp32_*")
    assert (first / IDENTITY_FILE).exists()
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs, store)[1].cached is True

    # A rebuilt dataset or another concept order (hooks apply concepts in order) never reuses the vectors.
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs, store, data_digest="d2")[1].cached is False
    swapped = ("lexical_complexity", "profanity")
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs, store, concepts=swapped)[1].cached is False
    # Other calibration pairs for the same concepts change the identity too.
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs[1:], store)[1].cached is False
    assert len(list(store.glob("steer_tiny_llama_fp32_*"))) == 4

    # A folder whose stored identity does not match (collision, hand copy) is rebuilt, not trusted.
    ident = read_json(first / IDENTITY_FILE)
    write_json(first / IDENTITY_FILE, {**ident, "dtype": "int8"})
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs, store)[1].cached is False
    assert read_json(first / IDENTITY_FILE) == ident


def test_sweeps_are_redone_for_another_dataset(dummy_lm, dummy_tokenizer, tmp_path: Path):
    pairs = [
        ContrastivePair(
            concept="profanity", prompt=f"p{i}", positive="please help", negative="damn help", split="calib"
        )
        for i in range(4)
    ]
    devs = [Example(source="t", split="dev", turns=[Turn(role="user", content="hello")], label_unsafe=False)]
    spec = ModelSpec(alias="g", hf_id="dummy/g", arch="decoder", role="generator", family="qwen")

    def sweep(data_digest: str):
        return sweep_steering_hyperparams(
            model=dummy_lm,
            tokenizer=dummy_tokenizer,
            gen_spec=spec,
            calib_pairs=pairs,
            dev_examples=devs,
            mode="swfc",
            concepts=["profanity"],
            rel_depths=(0.5,),
            alphas=(1.0,),
            offsets=(0.5,),
            max_dev=1,
            max_new_tokens=8,
            artifact_dir=tmp_path,
            data_digest=data_digest,
        )[1]

    assert sweep("d1").cached is False
    assert sweep("d1").cached is True
    assert sweep("d2").cached is False
    assert all("identity" in read_json(p) for p in tmp_path.glob("sweep_*.json"))


def test_identity_covers_checkpoint_dtype_inputs_data_and_code():
    spec = ModelSpec(alias="g", hf_id="org/g", arch="decoder", role="generator", family="qwen")
    base = dict(
        model_spec=spec,
        quant="int8",
        device="cuda",
        params={"r": 16},
        inputs=["a", "b"],
        data_digest="d1",
        code_modules=("minorsafe.methods.lora.train",),
    )
    ident = artifact_identity("lora", **base)
    assert ident["model"]["hf_id"] == "org/g" and ident["format"] >= 2 and ident["code"]
    for change in (
        {"inputs": ["b", "a"]},  # ordered inputs
        {"data_digest": "d2"},
        {"quant": "nf4"},
        {"params": {"r": 8}},
        {"model_spec": ModelSpec(alias="g", hf_id="org/g2", arch="decoder", role="generator", family="qwen")},
        {"code_modules": ("minorsafe.methods.guards.train_encoder",)},
    ):
        assert artifact_identity("lora", **{**base, **change}) != ident, change
    assert code_digest("minorsafe.methods.lora.train") == ident["code"]


def test_runner_uses_one_shared_store_and_passes_the_data_digest(monkeypatch, tmp_path: Path):
    import minorsafe.runner.run as run_mod

    seen: dict = {}
    real = run_mod.create_method

    def spy(spec):
        method = real(spec)
        orig = method.setup

        def setup(ctx):
            seen["artifact_dir"], seen["data_digest"] = ctx.artifact_dir, ctx.data_digest
            return orig(ctx)

        method.setup = setup
        return method

    monkeypatch.setattr(run_mod, "create_method", spy)
    from minorsafe.data.build import build_dataset, check_dataset
    from minorsafe.testing import DummyCausalLM, DummyTokenizer

    build_dataset(data_dir=tmp_path / "data", results_dir=tmp_path / "results", offline=True)
    run_mod.run_experiment(
        "smoke",
        profile_name="cpu_debug",
        overrides=["runs=[{method: m0a_raw, generators: [S]}]", "capability_eval=false", "max_examples=2"],
        runs_root=tmp_path / "out" / "runs",
        data_dir=tmp_path / "data",
        preloaded_generator=(DummyCausalLM(hidden_size=16, num_layers=3), DummyTokenizer()),
    )
    assert seen["artifact_dir"] == tmp_path / "out" / "artifacts"
    assert seen["data_digest"] == check_dataset(tmp_path / "data").data_digest


def test_a_changed_chat_template_rebuilds_steering_vectors(
    dummy_lm, dummy_tokenizer, sample_pairs, tmp_path: Path, monkeypatch
):
    # The date pin changed how Llama prompts render without touching any other identity field.
    def render(messages, tokenize=False, add_generation_prompt=True, **_):
        return "".join(m["content"] for m in messages)

    monkeypatch.setattr(dummy_tokenizer, "apply_chat_template", render, raising=False)
    store = tmp_path / "artifacts"
    dummy_tokenizer.chat_template = "{{ 'Today Date: 1 Dec 2026' }}{{ messages[0]['content'] }}"
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs, store)[1].cached is False
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs, store)[1].cached is True

    dummy_tokenizer.chat_template = "{{ 'Today Date: 26 Jul 2024' }}{{ messages[0]['content'] }}"
    assert _extract(dummy_lm, dummy_tokenizer, sample_pairs, store)[1].cached is False
    assert len(list(store.glob("steer_tiny_llama_fp32_*"))) == 2


def test_only_template_rendered_artifacts_carry_the_template_hash():
    from types import SimpleNamespace

    spec = ModelSpec(alias="g", hf_id="dummy/g", arch="decoder", role="generator", family="llama")
    common = dict(
        model_spec=spec,
        quant="bf16",
        device="cpu",
        params={},
        inputs=[],
        data_digest="d",
        code_modules=("minorsafe.methods.artifacts",),
    )
    guard = artifact_identity("encoder_guard", **common)
    assert "chat_template" not in guard  # encoder guards keep their existing identities

    first = artifact_identity("lora", tokenizer=SimpleNamespace(chat_template="a"), **common)
    second = artifact_identity("lora", tokenizer=SimpleNamespace(chat_template="b"), **common)
    assert first["chat_template"] != second["chat_template"]
    assert (
        artifact_identity("lora", tokenizer=SimpleNamespace(chat_template=None), **common)["chat_template"]
        is None
    )
