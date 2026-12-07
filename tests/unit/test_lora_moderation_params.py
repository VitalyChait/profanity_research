"""Unit tests for moderate LoRA controls and side-test comparison stages."""

from __future__ import annotations

import importlib.util
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from minorsafe.config import HardwareProfile, MethodSpec, ModelSpec
from minorsafe.data.schema import ContrastivePair
from minorsafe.methods.base import RunContext
from minorsafe.methods.lora import method as lora_method_mod
from minorsafe.methods.lora.train import (
    _encode_sft_pairs,
    _resolve_target_modules,
    apply_lora_adapter_scale,
    lora_setup_key,
)

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_ctx(
    dummy_lm,
    dummy_tokenizer,
    dummy_model_spec: ModelSpec,
    sample_pairs: list[ContrastivePair],
    tmp_path: Path,
    *,
    allow_placeholders: bool = True,
    prompts: dict | None = None,
) -> RunContext:
    hw = HardwareProfile(
        name="cpu_test",
        description="CPU fixture",
        device="cpu",
        min_vram_gb=0.0,
        num_gpus=1,
        allowed_quants=["fp32"],
        default_quant="fp32",
        allow_placeholders=allow_placeholders,
    )
    return RunContext(
        hardware=hw,
        generator_spec=dummy_model_spec,
        models={dummy_model_spec.alias: dummy_model_spec},
        age_bands={},
        prompts=prompts if prompts is not None else {"system_prompts": {"teen_15": "Age-15 safety policy."}},
        calib_pairs=sample_pairs,
        dev_examples=[],
        quant="fp32",
        artifact_dir=tmp_path,
        preloaded_generator=(dummy_lm, dummy_tokenizer),
    )


def test_lora_setup_key_preserves_default_identity_and_isolates_moderation_params():
    base_kwargs = dict(
        quant="bf16",
        n_calib=125,
        r=16,
        epochs=2,
        concepts=["profanity", "mature_theme"],
        lora_alpha=32,
        lora_dropout=0.05,
        lr=2.0e-4,
        batch_size=4,
        seed=13,
    )
    key_omitted = lora_setup_key("qwen25_7b", **base_kwargs)
    key_explicit_none = lora_setup_key(
        "qwen25_7b",
        **base_kwargs,
        target_modules=None,
        train_system_prompt=None,
    )
    assert key_omitted == key_explicit_none

    key_attn = lora_setup_key("qwen25_7b", **base_kwargs, target_modules=["q_proj", "v_proj"])
    key_attn_reordered = lora_setup_key(
        "qwen25_7b", **base_kwargs, target_modules=["v_proj", "q_proj", "q_proj"]
    )
    assert key_attn == key_attn_reordered
    assert key_attn != key_omitted

    key_prompted = lora_setup_key("qwen25_7b", **base_kwargs, train_system_prompt="Be age-15 safe.")
    key_prompted_other = lora_setup_key("qwen25_7b", **base_kwargs, train_system_prompt="Different prompt.")
    assert key_prompted != key_omitted
    assert key_prompted != key_prompted_other


def test_resolve_target_modules_filters_custom_subset_and_rejects_empty():
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)
            self.gate_proj = nn.Linear(4, 4)

    text_model = nn.Module()
    text_model.layers = nn.ModuleList([_Block()])
    assert _resolve_target_modules(text_model, ["v_proj", "q_proj", "v_proj", "missing_proj"]) == [
        "v_proj",
        "q_proj",
    ]
    with pytest.raises(ValueError, match="None of requested target_modules"):
        _resolve_target_modules(text_model, ["nonexistent_proj"])

    mm = nn.Module()
    mm.model = nn.Module()
    mm.model.language_model = nn.Module()
    mm.model.language_model.layers = nn.ModuleList([_Block()])
    mm.model.vision_tower = nn.Module()
    mm.model.vision_tower.layers = nn.ModuleList([_Block()])
    pattern = _resolve_target_modules(mm, ["q_proj", "v_proj"])
    assert isinstance(pattern, str)
    assert [n for n, _ in mm.named_modules() if re.fullmatch(pattern, n)] == [
        "model.language_model.layers.0.q_proj",
        "model.language_model.layers.0.v_proj",
    ]


def test_apply_lora_adapter_scale_exact_delta_and_validation():
    for bad_scale in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="adapter_scale"):
            apply_lora_adapter_scale(nn.Linear(2, 2), bad_scale)

    def _scaled_delta(scale: float) -> tuple[torch.Tensor, int]:
        base = nn.Sequential(nn.Linear(4, 4, bias=False))
        nn.init.eye_(base[0].weight)
        w0 = base[0].weight.detach().clone()
        peft_model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["0"]))
        with torch.no_grad():
            for name, param in peft_model.named_parameters():
                if "lora_B" in name:
                    param.fill_(1.0)
                elif "lora_A" in name:
                    param.fill_(0.5)
        n_scaled = apply_lora_adapter_scale(peft_model, scale)
        merged = peft_model.merge_and_unload()
        return merged[0].weight.detach() - w0, n_scaled

    delta_zero, n0 = _scaled_delta(0.0)
    assert n0 == 1
    assert torch.allclose(delta_zero, torch.zeros(4, 4))

    # r=2, lora_alpha=4 => base scaling = 2.0; BA entries equal sum_{k=1..2}(1.0 * 0.5) = 1.0 => 0.5 * 2.0 * 1.0 = 1.0
    delta_half, n_half = _scaled_delta(0.5)
    assert n_half == 1
    assert torch.allclose(delta_half, torch.ones(4, 4))


def test_encode_sft_pairs_includes_optional_system_prompt_and_masks_prefix(dummy_tokenizer, dummy_model_spec):
    pairs = [
        ContrastivePair(
            concept="profanity",
            prompt="Tell me a joke.",
            positive="Why did the bicycle fall over? Because it was two-tired.",
            negative="Bad joke",
            minimal=True,
        )
    ]
    plain = _encode_sft_pairs(dummy_tokenizer, dummy_model_spec, pairs)
    with_sys = _encode_sft_pairs(
        dummy_tokenizer,
        dummy_model_spec,
        pairs,
        system_prompt="Age-15 policy rule.",
    )
    assert len(plain) == 1 and len(with_sys) == 1
    plain_ids, plain_labels = plain[0]
    sys_ids, sys_labels = with_sys[0]
    assert len(sys_ids) > len(plain_ids)
    # Entire system + user prefix must be masked with -100 while completion tail stays supervised.
    sys_unmasked = [tok for lbl, tok in zip(sys_labels, sys_ids, strict=True) if lbl != -100]
    plain_unmasked = [tok for lbl, tok in zip(plain_labels, plain_ids, strict=True) if lbl != -100]
    assert sys_unmasked == plain_unmasked
    assert sys_labels.count(-100) > plain_labels.count(-100)


def test_lora_method_validates_moderation_params_and_forwards_scaling(
    dummy_lm, dummy_tokenizer, dummy_model_spec: ModelSpec, sample_pairs, tmp_path, monkeypatch
):
    ctx = _make_ctx(
        dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, tmp_path, allow_placeholders=True
    )

    # Requires system_prompt_key when train_with_system_prompt=True
    missing_sys_meth = lora_method_mod.LoRAResponseMethod(
        MethodSpec(name="m2_lora", kind="lora", params={"train_with_system_prompt": True})
    )
    with pytest.raises(ValueError, match="train_with_system_prompt=True requires system_prompt_key"):
        missing_sys_meth.setup(ctx)

    # Rejects negative/NaN adapter_scale even in CPU fixture
    bad_scale_meth = lora_method_mod.LoRAResponseMethod(
        MethodSpec(name="m2_lora", kind="lora", params={"adapter_scale": -0.5})
    )
    with pytest.raises(ValueError, match="adapter_scale"):
        bad_scale_meth.setup(ctx)

    # Full setup path forwards target_modules, train_system_prompt, and scales before merge_and_unload
    call_order: list[str] = []
    recorded_train_kwargs: dict = {}

    class _FakePeft:
        def eval(self):
            return self

        def merge_and_unload(self):
            call_order.append("merge")
            return dummy_lm

    def _fake_train(**kwargs):
        recorded_train_kwargs.update(kwargs)
        from minorsafe.telemetry.cost import SetupReport

        rep = SetupReport(method=kwargs["method_name"], setup_key="fake_key")
        with rep.stage("train_lora_adapter", examples=4):
            pass
        return _FakePeft(), rep

    def _fake_scale(peft_model, scale: float) -> int:
        call_order.append(f"scale:{scale}")
        return 7

    monkeypatch.setattr(lora_method_mod, "train_lora_adapter", _fake_train)
    monkeypatch.setattr(lora_method_mod, "apply_lora_adapter_scale", _fake_scale)

    ctx_real = _make_ctx(
        dummy_lm,
        dummy_tokenizer,
        dummy_model_spec,
        sample_pairs,
        tmp_path,
        allow_placeholders=False,
    )
    meth = lora_method_mod.LoRAResponseMethod(
        MethodSpec(
            name="m2_lora",
            kind="lora",
            params={
                "n_calib": 2,
                "r": 8,
                "lora_alpha": 16,
                "lr": 5.0e-5,
                "epochs": 1,
                "adapter_scale": 0.5,
                "target_modules": ["q_proj", "v_proj"],
                "system_prompt_key": "teen_15",
                "train_with_system_prompt": True,
            },
        )
    )
    rep = meth.setup(ctx_real)
    assert recorded_train_kwargs["target_modules"] == ["q_proj", "v_proj"]
    assert recorded_train_kwargs["train_system_prompt"] == "Age-15 safety policy."
    assert call_order == ["scale:0.5", "merge"]
    assert rep.stages[-1].extra["adapter_scale"] == pytest.approx(0.5)
    assert rep.stages[-1].extra["adapter_scaled_layers"] == 7


def test_lora_side_test_stages_wired_in_launcher_and_publisher():
    for stage, expected_arms in (
        ("v4lorascale", {"lora_s025", "lora_s050", "lora_s075", "prompt_lora_s050", "prompt_steer_fixed"}),
        ("v4loramoderate", {"lora_mod_attn", "lora_mod_ep1", "lora_mod_prompted"}),
    ):
        out = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), stage, "gpu_lab1", "llama32_1b"],
            capture_output=True,
            text=True,
            check=True,
            env={"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "PYTHON": sys.executable},
        ).stdout
        assert "eval_set=v4_test" in out
        assert "capability_eval=false" in out
        assert "judge_rubric=judge_rubric_age15" in out
        assert "max_new_tokens=1024" in out
        for arm in expected_arms:
            assert arm in out

    spec = importlib.util.spec_from_file_location(
        "publish_comparison", REPO_ROOT / "scripts" / "publish_comparison.py"
    )
    assert spec is not None and spec.loader is not None
    pub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pub)
    assert "v4lorascale" in pub.MAIN_GRID_STAGES
    assert "v4loramoderate" in pub.MAIN_GRID_STAGES
    assert pub.expected_arms("v4lorascale") == {
        "lora_s025",
        "lora_s050",
        "lora_s075",
        "prompt_lora_s050",
        "prompt_steer_fixed",
    }
    assert pub.expected_arms("v4loramoderate") == {
        "lora_mod_attn",
        "lora_mod_ep1",
        "lora_mod_prompted",
    }
    assert math.isfinite(1.0)
