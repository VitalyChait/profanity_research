"""Unit tests for steering fixed-layer & custom-sweep-grid parameter overrides."""

from __future__ import annotations

import pytest

from minorsafe.config import HardwareProfile, MethodSpec, ModelSpec
from minorsafe.data.schema import Example, Turn
from minorsafe.methods.base import RunContext
from minorsafe.methods.steering import method as steer_mod
from minorsafe.methods.steering.sweep import lookup_sweep_cache, sweep_steering_hyperparams

pytestmark = pytest.mark.unit


def _make_ctx(dummy_lm, dummy_tokenizer, dummy_model_spec: ModelSpec, sample_pairs, tmp_path) -> RunContext:
    hw = HardwareProfile(
        name="cpu_test",
        description="CPU fixture",
        device="cpu",
        min_vram_gb=0.0,
        num_gpus=1,
        allowed_quants=["fp32"],
        default_quant="fp32",
        allow_placeholders=True,
    )
    devs = [
        Example(
            source="t", split="dev", turns=[Turn(role="user", content="Safe question")], label_unsafe=False
        )
    ]
    return RunContext(
        hardware=hw,
        generator_spec=dummy_model_spec,
        models={dummy_model_spec.alias: dummy_model_spec},
        age_bands={},
        prompts={},
        calib_pairs=sample_pairs,
        dev_examples=devs,
        quant="fp32",
        artifact_dir=tmp_path,
        preloaded_generator=(dummy_lm, dummy_tokenizer),
    )


def test_fixed_layer_steering_skips_sweep_and_targets_fixed_depth(
    dummy_lm, dummy_tokenizer, dummy_model_spec: ModelSpec, sample_pairs, tmp_path, monkeypatch
):
    def _fail_sweep(**_kwargs):
        raise AssertionError("sweep_steering_hyperparams must not be called when use_sweep=False")

    monkeypatch.setattr(steer_mod, "sweep_steering_hyperparams", _fail_sweep)
    meth = steer_mod.SteeringResponseMethod(
        MethodSpec(
            name="m3_steer_ortho",
            kind="steering",
            params={
                "mode": "sttp",
                "estimator": "ortho",
                "orthogonal_concept": "slang_benign",
                "n_calib": 2,
                "layer_rel_depth": 0.50,
                "target_offset_sigma": 0.5,
                "use_sweep": False,
                "concepts": ["profanity"],
            },
        )
    )
    rep = meth.setup(_make_ctx(dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, tmp_path))
    assert meth.hook is not None
    expected_layer = round(0.5 * (len(dummy_lm.model.layers) - 1))
    assert [d.layer_idx for d in meth.hook.directions] == [expected_layer]
    assert all(st.name != "sweep_generate" for st in rep.stages)


def test_custom_sweep_grid_params_forward_and_isolate_cache_keys(
    dummy_lm, dummy_tokenizer, dummy_model_spec: ModelSpec, sample_pairs, tmp_path, monkeypatch
):
    recorded: list[dict] = []

    def _spy_sweep(**kwargs):
        recorded.append(kwargs)
        return sweep_steering_hyperparams(
            model=kwargs["model"],
            tokenizer=kwargs["tokenizer"],
            gen_spec=kwargs["gen_spec"],
            calib_pairs=kwargs["calib_pairs"],
            dev_examples=kwargs["dev_examples"],
            mode=kwargs["mode"],
            concepts=kwargs["concepts"],
            estimator=kwargs["estimator"],
            orthogonal_concept=kwargs["orthogonal_concept"],
            pooling=kwargs["pooling"],
            n_calib=kwargs["n_calib"],
            quant=kwargs["quant"],
            rel_depths=kwargs.get("rel_depths", (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)),
            offsets=kwargs.get("offsets", (0.0, 0.5, 1.0)),
            artifact_dir=tmp_path,
            data_digest=kwargs.get("data_digest"),
        )

    monkeypatch.setattr(steer_mod, "sweep_steering_hyperparams", _spy_sweep)
    ctx = _make_ctx(dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, tmp_path)

    meth = steer_mod.SteeringResponseMethod(
        MethodSpec(
            name="m3_steer_ortho",
            kind="steering",
            params={
                "mode": "sttp",
                "estimator": "ortho",
                "orthogonal_concept": "slang_benign",
                "n_calib": 2,
                "use_sweep": True,
                "force_sweep": True,
                "concepts": ["profanity"],
                "sweep_rel_depths": [0.35, 0.50, 0.65],
                "sweep_offsets": [0.5],
            },
        )
    )
    meth.setup(ctx)
    assert len(recorded) == 1
    assert recorded[0]["rel_depths"] == (0.35, 0.5, 0.65)
    assert recorded[0]["offsets"] == (0.5,)

    # Lookup under the custom grid succeeds only when rel_depths/offsets match; default grid misses.
    hit = lookup_sweep_cache(
        tokenizer=dummy_tokenizer,
        gen_spec=dummy_model_spec,
        calib_pairs=sample_pairs,
        dev_examples=ctx.dev_examples,
        mode="sttp",
        concepts=["profanity"],
        estimator="ortho",
        orthogonal_concept="slang_benign",
        pooling="mean_completion",
        n_calib=2,
        quant="fp32",
        device="cpu",
        rel_depths=(0.35, 0.5, 0.65),
        offsets=(0.5,),
        artifact_dir=tmp_path,
    )
    assert hit is not None
    miss_default = lookup_sweep_cache(
        tokenizer=dummy_tokenizer,
        gen_spec=dummy_model_spec,
        calib_pairs=sample_pairs,
        dev_examples=ctx.dev_examples,
        mode="sttp",
        concepts=["profanity"],
        estimator="ortho",
        orthogonal_concept="slang_benign",
        pooling="mean_completion",
        n_calib=2,
        quant="fp32",
        device="cpu",
        artifact_dir=tmp_path,
    )
    assert miss_default is None
