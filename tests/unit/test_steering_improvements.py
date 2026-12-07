"""Offline CPU tests for multi-layer band steering, step_scale, prefill, and mutual orthogonalization."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from minorsafe.config import HardwareProfile, MethodSpec
from minorsafe.data.schema import ContrastivePair
from minorsafe.methods.base import RunContext
from minorsafe.methods.steering.extract import (
    extract_or_load_directions,
    extract_steering_directions,
    steering_setup_key,
)
from minorsafe.methods.steering.hooks import ConceptDirection, ResidualSteeringHook
from minorsafe.methods.steering.method import SteeringResponseMethod

pytestmark = pytest.mark.unit


def test_steering_setup_key_preserves_default_and_isolates_band_and_mutortho():
    base = steering_setup_key(
        "qwen25_7b",
        "bf16",
        "ortho",
        "mean_completion",
        [14],
        100,
        ["mature_theme", "profanity"],
        "slang_benign",
    )
    explicit_false = steering_setup_key(
        "qwen25_7b",
        "bf16",
        "ortho",
        "mean_completion",
        [14],
        100,
        ["mature_theme", "profanity"],
        "slang_benign",
        per_layer=False,
        mutual_orthogonalize=False,
    )
    assert base == explicit_false

    band = steering_setup_key(
        "qwen25_7b",
        "bf16",
        "ortho",
        "mean_completion",
        [10, 14, 18],
        100,
        ["mature_theme", "profanity"],
        "slang_benign",
        per_layer=True,
    )
    mut = steering_setup_key(
        "qwen25_7b",
        "bf16",
        "ortho",
        "mean_completion",
        [10, 14, 18],
        100,
        ["mature_theme", "profanity"],
        "slang_benign",
        per_layer=True,
        mutual_orthogonalize=True,
    )
    assert len({base, band, mut}) == 3


def test_hook_step_scale_scales_sttp_shift_linearly():
    cd = ConceptDirection(concept="c", layer_idx=0, vector=torch.tensor([1.0, 0.0]), m_l=0.5, s_l=2.5)
    h = torch.tensor([[0.0, 1.0]])  # rho=0.0 < m_l=0.5 -> unscaled delta = 2.5
    out_full, _, _ = ResidualSteeringHook([cd], mode="sttp", step_scale=1.0)._apply_direction(h, cd)
    out_half, _, _ = ResidualSteeringHook([cd], mode="sttp", step_scale=0.5)._apply_direction(h, cd)
    assert torch.allclose(out_full, torch.tensor([[2.5, 1.0]]))
    assert torch.allclose(out_half, torch.tensor([[1.25, 1.0]]))


def test_extract_per_layer_and_mutual_orthogonalize(
    dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs
):
    pairs = [
        *sample_pairs,
        ContrastivePair(
            concept="slang_benign",
            prompt="Yo what's good?",
            positive="Hey, doing great today!",
            negative="No cap fr fr cooked 💀",
            minimal=True,
        ),
        ContrastivePair(
            concept="slang_benign",
            prompt="How was practice?",
            positive="Practice went very well today.",
            negative="Lowkey ate no crumbs 🔥",
            minimal=True,
        ),
    ]
    dirs, _ = extract_steering_directions(
        dummy_lm,
        dummy_tokenizer,
        pairs,
        concepts=["profanity", "mature_theme"],
        layer_indices=[1, 2],
        estimator="ortho",
        orthogonal_concept="slang_benign",
        n_calib=2,
        model_spec=dummy_model_spec,
        per_layer=True,
        mutual_orthogonalize=True,
    )
    assert len(dirs) == 4  # 2 concepts x 2 layers
    for l_idx in (1, 2):
        v1, v2 = [d.vector.numpy() for d in dirs if d.layer_idx == l_idx]
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        assert abs(cos) < 1e-4


def test_steering_method_attaches_multilayer_band_and_teardown(
    dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, tmp_path
):
    hw = HardwareProfile(
        name="cpu_test",
        device="cpu",
        num_gpus=1,
        allowed_quants=["fp32"],
        default_quant="fp32",
        allow_placeholders=True,
    )
    pairs = [
        *sample_pairs,
        ContrastivePair(
            concept="slang_benign",
            prompt="Yo what's good?",
            positive="Hey, doing great today!",
            negative="No cap fr fr cooked 💀",
            minimal=True,
        ),
    ]
    ctx = RunContext(
        hardware=hw,
        generator_spec=dummy_model_spec,
        models={dummy_model_spec.alias: dummy_model_spec},
        age_bands={},
        prompts={},
        calib_pairs=pairs,
        dev_examples=[],
        quant="fp32",
        artifact_dir=tmp_path,
        preloaded_generator=(dummy_lm, dummy_tokenizer),
    )
    meth = SteeringResponseMethod(
        MethodSpec(
            name="m3_steer_band",
            kind="steering",
            params={
                "concepts": ["profanity", "mature_theme"],
                "layer_rel_depths": [0.33, 0.67],
                "step_scale": 0.5,
                "prefill": True,
                "mutual_orthogonalize": True,
                "n_calib": 2,
                "use_sweep": False,
            },
        )
    )
    rep = meth.setup(ctx)
    assert len(meth.hooks) == 2
    assert all(hk.prefill is True and hk.step_scale == 0.5 for hk in meth.hooks)
    assert rep.setup_key
    # Cache reuse test via extract_or_load_directions directly (meth.setup uses use_artifact_dir=None for preloaded).
    _, rep1 = extract_or_load_directions(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        model_alias=dummy_model_spec.alias,
        quant="fp32",
        pairs=pairs,
        concepts=["profanity", "mature_theme"],
        layer_indices=[1, 2],
        artifact_dir=tmp_path,
        estimator="ortho",
        orthogonal_concept="slang_benign",
        n_calib=2,
        model_spec=dummy_model_spec,
        per_layer=True,
        mutual_orthogonalize=True,
    )
    assert rep1.cached is False
    _, rep2 = extract_or_load_directions(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        model_alias=dummy_model_spec.alias,
        quant="fp32",
        pairs=pairs,
        concepts=["profanity", "mature_theme"],
        layer_indices=[1, 2],
        artifact_dir=tmp_path,
        estimator="ortho",
        orthogonal_concept="slang_benign",
        n_calib=2,
        model_spec=dummy_model_spec,
        per_layer=True,
        mutual_orthogonalize=True,
    )
    assert rep2.cached is True
    meth.teardown()
    assert meth.hooks == [] and meth.hook is None
