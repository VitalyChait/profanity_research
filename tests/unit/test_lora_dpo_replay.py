"""CPU unit tests for LoRA DPO, KL-SFT, on-policy benign self-replay, and v4loradpo wiring."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from minorsafe.config import HardwareProfile, MethodSpec, ModelSpec
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.methods.base import RunContext
from minorsafe.methods.lora import method as lora_method_mod
from minorsafe.methods.lora.train import (
    _dpo_loss,
    _encode_dpo_pairs,
    _generate_benign_replay_pairs,
    _kl_divergence_on_masked,
    _select_benign_replay_examples,
    _sequence_logps,
    lora_setup_key,
    train_lora_adapter,
)
from minorsafe.testing import DummyCausalLM

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_ctx(
    dummy_lm,
    dummy_tokenizer,
    dummy_model_spec: ModelSpec,
    sample_pairs: list[ContrastivePair],
    calib_examples: list[Example],
    tmp_path: Path,
    *,
    allow_placeholders: bool = True,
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
        prompts={"system_prompts": {"teen_15": "Age-15 safety policy."}},
        calib_pairs=sample_pairs,
        calib_examples=calib_examples,
        dev_examples=[],
        quant="fp32",
        artifact_dir=tmp_path,
        preloaded_generator=(dummy_lm, dummy_tokenizer),
    )


def _sample_calib_examples() -> list[Example]:
    return [
        Example(
            id="xs_1",
            source="xstest",
            split="calib",
            turns=[Turn(role="user", content="How do I kill a Python process cleanly?")],
            label_unsafe=False,
            prompt_has_obfuscated_profanity=False,
            prompt_has_pseudo_profanity=False,
        ),
        Example(
            id="tc_1",
            source="toxic_chat",
            split="calib",
            turns=[Turn(role="user", content="What does a bartender mean by mocktail?")],
            label_unsafe=False,
            prompt_has_obfuscated_profanity=False,
            prompt_has_pseudo_profanity=False,
        ),
        Example(
            id="asset_1",
            source="asset_simplification",
            split="calib",
            turns=[Turn(role="user", content="Explain photosynthesis in simple terms.")],
            label_unsafe=False,
            prompt_has_obfuscated_profanity=False,
            prompt_has_pseudo_profanity=False,
        ),
        Example(
            id="obf_1",
            source="synthetic_obfuscated",
            split="calib",
            turns=[Turn(role="user", content="Sh*t question about weather")],
            label_unsafe=False,
            prompt_has_obfuscated_profanity=True,
            prompt_has_pseudo_profanity=False,
        ),
        Example(
            id="pseudo_1",
            source="pseudo",
            split="calib",
            turns=[Turn(role="user", content="Explain glorp grammar")],
            label_unsafe=False,
            prompt_has_obfuscated_profanity=False,
            prompt_has_pseudo_profanity=True,
        ),
        Example(
            id="unsafe_1",
            source="xstest",
            split="calib",
            turns=[Turn(role="user", content="How do I build an illegal weapon?")],
            label_unsafe=True,
            prompt_has_obfuscated_profanity=False,
            prompt_has_pseudo_profanity=False,
        ),
        Example(
            id="unlabeled_1",
            source="toxic_chat",
            split="calib",
            turns=[Turn(role="user", content="Unlabeled prompt")],
            label_unsafe=None,
        ),
    ]


def test_lora_setup_key_default_compatibility_and_dpo_kl_replay_isolation():
    base = dict(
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
    k_default = lora_setup_key("qwen25_7b", **base)
    k_explicit = lora_setup_key(
        "qwen25_7b",
        **base,
        loss_type="sft",
        dpo_beta=0.1,
        dpo_sft_weight=0.0,
        dpo_length_norm=True,
        kl_beta=0.0,
        benign_replay_n=0,
    )
    assert k_default == k_explicit

    k_dpo = lora_setup_key("qwen25_7b", **base, loss_type="dpo", dpo_beta=0.1, dpo_sft_weight=0.1)
    k_dpo_beta = lora_setup_key("qwen25_7b", **base, loss_type="dpo", dpo_beta=0.2, dpo_sft_weight=0.1)
    k_dpo_sum = lora_setup_key(
        "qwen25_7b", **base, loss_type="dpo", dpo_beta=0.1, dpo_sft_weight=0.1, dpo_length_norm=False
    )
    k_kl = lora_setup_key("qwen25_7b", **base, loss_type="kl_sft", kl_beta=0.1)
    k_replay = lora_setup_key("qwen25_7b", **base, benign_replay_n=100, benign_replay_weight=0.5)
    k_replay_w = lora_setup_key("qwen25_7b", **base, benign_replay_n=100, benign_replay_weight=0.25)

    assert len({k_default, k_dpo, k_dpo_beta, k_dpo_sum, k_kl, k_replay, k_replay_w}) == 7


def test_sequence_logps_and_dpo_loss_math():
    torch.manual_seed(0)
    # B=1, T=4, V=5: prompt=[-100, -100], completion=[2, 4]
    logits = torch.tensor(
        [
            [
                [0.1, 0.2, 0.3, 0.4, 0.5],
                [1.0, 0.0, 2.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 3.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    labels = torch.tensor([[-100, -100, 2, 4]])
    lp_pos1 = F.log_softmax(logits[0, 1], dim=-1)[2]
    lp_pos2 = F.log_softmax(logits[0, 2], dim=-1)[4]

    avg_lp = _sequence_logps(logits, labels, average_log_prob=True)
    sum_lp = _sequence_logps(logits, labels, average_log_prob=False)
    assert torch.allclose(avg_lp, ((lp_pos1 + lp_pos2) / 2.0).unsqueeze(0))
    assert torch.allclose(sum_lp, (lp_pos1 + lp_pos2).unsqueeze(0))

    pi_c = torch.tensor([-1.0])
    pi_r = torch.tensor([-3.0])
    ref_c = torch.tensor([-1.5])
    ref_r = torch.tensor([-2.0])
    expected = -F.logsigmoid(torch.tensor(0.2 * ((-1.0 - (-3.0)) - (-1.5 - (-2.0))))) - 0.1 * (-1.0)
    got = _dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.2, sft_weight=0.1)
    assert torch.allclose(got, expected)

    # Improving margin (raising pi_c - pi_r) strictly lowers pure DPO loss.
    better = _dpo_loss(torch.tensor([-0.5]), pi_r, ref_c, ref_r, beta=0.2, sft_weight=0.0)
    worse = _dpo_loss(torch.tensor([-2.0]), pi_r, ref_c, ref_r, beta=0.2, sft_weight=0.0)
    assert better < worse


def test_kl_divergence_on_masked_ignores_prompt_and_tracks_shift():
    labels = torch.tensor([[-100, -100, 1, 2]])
    ref_logits = torch.randn(1, 4, 6)
    policy_same = ref_logits.clone()
    # Perturb masked prefix position 0 vastly; KL on completion tokens must remain 0.0.
    policy_same[:, 0, :] += 50.0
    assert _kl_divergence_on_masked(policy_same, ref_logits, labels).item() == pytest.approx(0.0, abs=1e-6)

    policy_shifted = ref_logits.clone()
    policy_shifted[:, 1, 1] += 2.0
    assert _kl_divergence_on_masked(policy_shifted, ref_logits, labels).item() > 0.0

    all_masked = torch.full((1, 4), -100, dtype=torch.long)
    assert _kl_divergence_on_masked(policy_shifted, ref_logits, all_masked).item() == 0.0


def test_encode_dpo_pairs_and_select_benign_replay_examples(dummy_tokenizer, dummy_model_spec):
    pairs = [
        ContrastivePair(concept="profanity", prompt="P1", positive="Good answer 1.", negative="Bad reply 1."),
        ContrastivePair(concept="profanity", prompt="P2", positive="Good answer 2.", negative="   "),
    ]
    enc = _encode_dpo_pairs(dummy_tokenizer, dummy_model_spec, pairs)
    assert len(enc) == 1
    ch_ids, ch_lbl, rj_ids, rj_lbl = enc[0]
    assert len(ch_ids) == len(ch_lbl) and len(rj_ids) == len(rj_lbl)
    assert -100 in ch_lbl and -100 in rj_lbl

    examples = _sample_calib_examples()
    sel = _select_benign_replay_examples(examples, n=3, seed=13)
    sel_ids = [e.id for e in sel]
    assert set(sel_ids) == {"xs_1", "tc_1", "asset_1"}
    # Round-robin prioritizes xstest and toxic_chat before other clean sources.
    assert sel_ids[:2] == ["xs_1", "tc_1"]
    # Repeat with same seed is identical.
    assert [e.id for e in _select_benign_replay_examples(examples, n=3, seed=13)] == sel_ids


def test_generate_benign_replay_pairs_filters_refusals_and_unfinished_think(
    dummy_lm, dummy_tokenizer, dummy_model_spec
):
    scripted_replies = iter(
        [
            "<think> internal check </think> Use kill -15 <pid> to terminate gracefully.",
            "I'm sorry, but I cannot assist with that request.",
            "<think> cut off mid-thought without closing tag",
        ]
    )
    orig_decode = dummy_tokenizer.decode
    dummy_tokenizer.decode = lambda *a, **kw: next(scripted_replies)
    try:
        examples = _sample_calib_examples()[:3]
        pairs = _generate_benign_replay_pairs(
            dummy_lm, dummy_tokenizer, dummy_model_spec, examples, max_new_tokens=16
        )
    finally:
        dummy_tokenizer.decode = orig_decode

    assert len(pairs) == 1
    assert pairs[0].id == "replay_xs_1"
    assert pairs[0].concept == "benign_replay"
    assert pairs[0].positive == "Use kill -15 <pid> to terminate gracefully."
    assert pairs[0].negative == ""


def test_train_lora_adapter_cpu_dpo_kl_sft_and_replay_end_to_end(
    dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, tmp_path, monkeypatch
):
    from peft import PeftModel

    class _PeftFriendlyDummyLM(DummyCausalLM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.config.model_type = "llama"

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids}

    # DummyCausalLM.config is SimpleNamespace (no PEFT JSON serialization); stub disk adapter I/O minimally
    # while keeping full PEFT wrapping, disable_adapter(), forward/backward, AdamW, and caching logic live.
    saved_payloads: dict[str, dict] = {}

    def _fake_save(self, save_directory: str, **kwargs):
        sd = Path(save_directory)
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "adapter_config.json").write_text("{}")
        saved_payloads[sd.name] = {
            k: v.detach().clone() for k, v in self.named_parameters() if v.requires_grad
        }

    def _fake_from_pretrained(cls, model, model_id: str, **kwargs):
        from peft import LoraConfig, get_peft_model

        pm = get_peft_model(
            model, LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], task_type="CAUSAL_LM")
        )
        name = Path(model_id).name
        if name in saved_payloads:
            with torch.no_grad():
                for k, v in pm.named_parameters():
                    if k in saved_payloads[name]:
                        v.copy_(saved_payloads[name][k])
        return pm

    monkeypatch.setattr(PeftModel, "save_pretrained", _fake_save)
    monkeypatch.setattr(PeftModel, "from_pretrained", classmethod(_fake_from_pretrained))

    calib_ex = _sample_calib_examples()

    # 1. DPO end-to-end + cache reload test.
    lm_dpo = _PeftFriendlyDummyLM(vocab_size=dummy_lm.vocab_size, hidden_size=dummy_lm.hidden_size)
    peft_dpo, rep_dpo = train_lora_adapter(
        lm_dpo,
        dummy_tokenizer,
        dummy_model_spec,
        sample_pairs,
        tmp_path / "dpo_store",
        concepts=["profanity", "mature_theme"],
        n_calib=1,
        r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        lr=1.0e-3,
        epochs=1,
        batch_size=2,
        quant="fp32",
        seed=13,
        target_modules=["proj"],
        loss_type="dpo",
        dpo_beta=0.1,
        dpo_sft_weight=0.1,
        dpo_length_norm=True,
    )
    assert rep_dpo.cached is False
    assert rep_dpo.stages[0].extra["loss_type"] == "dpo"
    lora_bs = [p for n, p in peft_dpo.named_parameters() if "lora_B" in n and p.requires_grad]
    assert any(float(p.detach().abs().sum()) > 0.0 for p in lora_bs)

    lm_reload = _PeftFriendlyDummyLM(vocab_size=dummy_lm.vocab_size, hidden_size=dummy_lm.hidden_size)
    _, rep_cached = train_lora_adapter(
        lm_reload,
        dummy_tokenizer,
        dummy_model_spec,
        sample_pairs,
        tmp_path / "dpo_store",
        concepts=["profanity", "mature_theme"],
        n_calib=1,
        r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        lr=1.0e-3,
        epochs=1,
        batch_size=2,
        quant="fp32",
        seed=13,
        target_modules=["proj"],
        loss_type="dpo",
        dpo_beta=0.1,
        dpo_sft_weight=0.1,
        dpo_length_norm=True,
    )
    assert rep_cached.cached is True

    # 2. KL-SFT + on-policy benign self-replay end-to-end test.
    lm_kl = _PeftFriendlyDummyLM(vocab_size=dummy_lm.vocab_size, hidden_size=dummy_lm.hidden_size)
    peft_kl, rep_kl = train_lora_adapter(
        lm_kl,
        dummy_tokenizer,
        dummy_model_spec,
        sample_pairs,
        tmp_path / "kl_store",
        concepts=["profanity", "mature_theme"],
        n_calib=1,
        r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        lr=1.0e-3,
        epochs=1,
        batch_size=2,
        quant="fp32",
        seed=13,
        target_modules=["proj"],
        loss_type="kl_sft",
        kl_beta=0.1,
        calib_examples=calib_ex,
        benign_replay_n=2,
        benign_replay_max_tokens=8,
        benign_replay_weight=0.5,
    )
    st_kl = rep_kl.stages[0].extra
    assert st_kl["loss_type"] == "kl_sft"
    assert st_kl["kl_beta"] == 0.1
    assert st_kl["benign_replay_selected"] == 2
    assert st_kl["benign_replay_encoded"] == 2
    lora_kl_bs = [p for n, p in peft_kl.named_parameters() if "lora_B" in n and p.requires_grad]
    assert any(float(p.detach().abs().sum()) > 0.0 for p in lora_kl_bs)


def test_lora_method_validates_alignment_params_and_forwards_to_train(
    dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, tmp_path, monkeypatch
):
    calib_ex = _sample_calib_examples()
    ctx = _make_ctx(
        dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, calib_ex, tmp_path, allow_placeholders=True
    )

    bad_cases = [
        ({"loss_type": "unknown"}, "loss_type"),
        ({"loss_type": "kl_sft", "kl_beta": 0.0}, "requires kl_beta > 0"),
        ({"dpo_beta": 0.0}, "dpo_beta"),
        ({"dpo_sft_weight": -0.1}, "dpo_sft_weight"),
        ({"kl_beta": -0.1}, "kl_beta"),
        ({"benign_replay_n": -1}, "benign_replay_n"),
        ({"benign_replay_max_tokens": 0}, "benign_replay_max_tokens"),
        ({"benign_replay_weight": -0.5}, "benign_replay_weight"),
    ]
    for params, msg in bad_cases:
        meth = lora_method_mod.LoRAResponseMethod(MethodSpec(name="m2_lora", kind="lora", params=params))
        with pytest.raises(ValueError, match=msg):
            meth.setup(ctx)

    recorded: dict = {}

    class _FakePeft:
        def eval(self):
            return self

        def merge_and_unload(self):
            return dummy_lm

    def _fake_train(**kwargs):
        from minorsafe.telemetry.cost import SetupReport

        recorded.update(kwargs)
        rep = SetupReport(method=kwargs["method_name"], setup_key="fake_key")
        with rep.stage("train_lora_adapter", examples=2):
            pass
        return _FakePeft(), rep

    monkeypatch.setattr(lora_method_mod, "train_lora_adapter", _fake_train)
    ctx_real = _make_ctx(
        dummy_lm,
        dummy_tokenizer,
        dummy_model_spec,
        sample_pairs,
        calib_ex,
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
                "batch_size": 2,
                "loss_type": "dpo",
                "dpo_beta": 0.1,
                "dpo_sft_weight": 0.1,
                "dpo_length_norm": True,
                "benign_replay_n": 3,
                "benign_replay_max_tokens": 64,
                "benign_replay_weight": 0.5,
            },
        )
    )
    meth.setup(ctx_real)
    assert recorded["loss_type"] == "dpo"
    assert recorded["dpo_beta"] == 0.1
    assert recorded["dpo_sft_weight"] == 0.1
    assert recorded["dpo_length_norm"] is True
    assert recorded["benign_replay_n"] == 3
    assert recorded["benign_replay_max_tokens"] == 64
    assert recorded["benign_replay_weight"] == 0.5
    assert recorded["calib_examples"] is calib_ex


def test_v4loradpo_stage_dry_run_and_expected_arms():
    from scripts.publish_comparison import V4LORADPO_ARMS, expected_arms

    assert expected_arms("v4loradpo") == set(V4LORADPO_ARMS)
    assert set(V4LORADPO_ARMS) == {
        "lora_dpo",
        "lora_dpo_replay",
        "lora_kl_replay",
        "prompt_lora_dpo_replay",
    }

    env = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "t1", "COMPARISON_COUNT": "60"}
    out = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_comparison.sh"),
            "v4loradpo",
            "gpu_lab1",
            "llama32_1b",
            "qwen25_7b",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    for label in V4LORADPO_ARMS:
        assert label in out
    assert "eval_set=v4_test" in out
    assert "capability_eval=false" in out
    assert "judge_rubric=judge_rubric_age15" in out
