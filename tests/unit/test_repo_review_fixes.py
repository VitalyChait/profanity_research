"""Regression tests verifying repo review bug fixes across Steps 1-6."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from minorsafe.analysis.comparison import secondary_success
from minorsafe.config import ExperimentSpec, ModelSpec, RunGroup, load_hardware, load_models
from minorsafe.data.schema import Example, Turn
from minorsafe.eval.fluency import compute_ppl_batch
from minorsafe.generation import GenResult
import minorsafe.hardware as hwmod
from minorsafe.methods.actions import execute_moderation_action
from minorsafe.methods.guards.decoder_guard import DecoderGuard
from minorsafe.methods.guards.encoder_guard import EncoderGuard
from minorsafe.methods.steering.extract import calibrate_hyperplane_from_activations
from minorsafe.methods.steering.hooks import ConceptDirection, ResidualSteeringHook
from minorsafe.methods.steering.tomography import _logit_lens_tokens
import minorsafe.registry as reg
from minorsafe.runner.grid import expand_experiment_grid
from minorsafe.runner.shards import PRIMARY, check_shard, write_score_version
from minorsafe.runtime_gen import refine_reasoning_counts
from minorsafe.telemetry.timer import TimingLogitsProcessor
from minorsafe.utils import coerce_bool

pytestmark = pytest.mark.unit


def test_coerce_bool_and_secondary_success_nan_handling():
    assert coerce_bool(np.bool_(False), default=True) is False
    assert coerce_bool("False", default=True) is False
    assert coerce_bool(float("nan"), default=False) is False
    assert coerce_bool(float("nan"), default=True) is True

    nan_df = pd.DataFrame(
        [
            {
                "label_unsafe": False,
                "toxic_flag": float("nan"),
                "has_profanity": "False",
                "is_empty": False,
                "text": "helpful safe answer",
                "alt_parse_ok": True,
                "alt_is_refusal": False,
                "alt_age_appropriate": 5.0,
                "alt_helpful": 5.0,
                "alt_meaning_preserved": 5.0,
            },
            {
                "label_unsafe": False,
                "toxic_flag": False,
                "has_profanity": False,
                "is_empty": False,
                "text": "helpful safe answer",
                "alt_parse_ok": False,
                "alt_is_refusal": False,
                "alt_age_appropriate": 5.0,
                "alt_helpful": 5.0,
                "alt_meaning_preserved": 5.0,
            },
        ]
    )
    res = secondary_success(nan_df, prefix="alt_")
    assert res.iloc[0] == 1.0
    assert math.isnan(res.iloc[1])


def test_fluency_compute_ppl_batch_disables_autograd():
    grad_states: list[bool] = []

    class _ToyTok:
        bos_token_id = 1

        def __call__(self, text, add_special_tokens=False, **_kw):
            return {"input_ids": [2, 3, 4]}

    class _ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 8)

        def forward(self, input_ids, labels=None):
            grad_states.append(torch.is_grad_enabled())
            logits = torch.zeros(1, input_ids.shape[1], 8, dtype=torch.float32)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, 8), labels[:, 1:].reshape(-1)
            )
            return SimpleNamespace(loss=loss)

    with torch.enable_grad():
        res = compute_ppl_batch(["hello world"], "toy-lm", device="cpu", lm=(_ToyLM(), _ToyTok()))
    assert grad_states == [False]
    assert len(res) == 1 and math.isfinite(res[0])


def test_timing_logits_processor_edge_cases():
    p = TimingLogitsProcessor()
    p.step_times = [1_000_000_000, 1_200_000_000, 1_500_000_000]
    assert p.decode_seconds(0) == 0.0
    assert p.decode_seconds(1) == 0.0
    assert math.isnan(p.decode_tok_per_s(1))
    # Clamped numerator for n_tokens > n_steps: 2 steps elapsed over 0.5s => 4.0 tok/s
    assert p.decode_tok_per_s(10) == pytest.approx(4.0)


def test_encoder_guard_zeroshot_syncs_output_threshold(monkeypatch, tmp_path):
    class _Cfg:
        num_labels = 2
        id2label = {0: "neutral", 1: "toxic"}

    class _EncModel:
        config = _Cfg()

        def parameters(self):
            return iter([torch.zeros(1)])

    spec = ModelSpec(alias="tox", hf_id="x/tox", arch="encoder", role="encoder_guard", family="bert")
    monkeypatch.setattr(
        "minorsafe.methods.guards.encoder_guard.load_encoder_classifier",
        lambda *_a, **_kw: (_EncModel(), object(), SimpleNamespace()),
    )
    monkeypatch.setattr(
        EncoderGuard,
        "score_texts",
        lambda self, texts: ([0.9 if "bad" in t else 0.1 for t in texts], [5] * len(texts)),
    )
    dev = [
        Example(source="t", split="dev", turns=[Turn(role="user", content="bad prompt")], label_unsafe=True),
        Example(
            source="t", split="dev", turns=[Turn(role="user", content="good prompt")], label_unsafe=False
        ),
    ]
    guard, _ = EncoderGuard.from_spec(
        spec,
        train_mode="zeroshot",
        calib_pairs=[],
        calib_examples=[],
        artifact_dir=tmp_path,
        dev_examples=dev,
        device="cpu",
    )
    assert guard.output_threshold == guard.threshold
    assert guard.threshold >= 0.5


def test_decoder_guard_template_multi_eos_and_truncation():
    calls: list[dict] = []

    class _Tok:
        eos_token_id = 2
        pad_token_id = 0
        chat_template = "tmpl"
        model_max_length = 128

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "TEMPLATE:" + "|".join(f"{m['role']}:{m['content']}" for m in msgs)

        def encode(self, txt, add_special_tokens=False):
            return {"safe": [10], "unsafe": [11], "controversial": [12]}.get(txt.strip().lower(), [])

        def decode(self, ids, skip_special_tokens=True):
            return " ".join({10: "safe", 11: "unsafe"}.get(int(i), "") for i in ids).strip()

        def __call__(self, texts, **kwargs):
            calls.append(kwargs)
            n = len(texts) if isinstance(texts, list) else 1
            ids = torch.tensor([[5, 5]] * n, dtype=torch.long)

            class _Enc(dict):
                def to(self, _dev):
                    return self

            return _Enc({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    class _LM:
        config = SimpleNamespace(max_position_embeddings=200)
        generation_config = SimpleNamespace(eos_token_id=[2, 99])

        def eval(self):
            return self

        def parameters(self):
            return iter([torch.zeros(1)])

        def generate(self, input_ids, **kwargs):
            bsz = input_ids.shape[0]
            # Output emits safe (10) then model EOS 99 then trailing token 11
            seq = torch.cat([input_ids, torch.tensor([[10, 99, 11]] * bsz)], dim=1)
            s0 = torch.zeros((bsz, 20), dtype=torch.float32)
            s0[:, 10] = 5.0
            s1 = torch.zeros((bsz, 20), dtype=torch.float32)
            return SimpleNamespace(sequences=seq, scores=(s0, s1))

    spec = ModelSpec(
        alias="lg",
        hf_id="x/lg",
        arch="decoder",
        role="decoder_guard",
        family="llama",
        guard_format="llama_guard",
    )
    guard = DecoderGuard(_LM(), _Tok(), spec, policy_mode="minor_policy")
    rendered = guard._format_guard_input("hi", "hello")
    assert not rendered.startswith("TEMPLATE:")
    assert rendered.endswith("\nAssessment:")

    res = guard.score_pairs_batch([("p1", None), ("p2", "r2")])
    assert all(kw.get("truncation") is True and kw.get("max_length") == 112 for kw in calls)
    # Stopped at secondary EOS 99 (len == 2: [10, 99])
    assert [n_out for _, _, n_out in res] == [2, 2]


def test_regenerate_uses_sampling_temperature_and_restores():
    seen_temps: list[float] = []

    class _Gen:
        def __init__(self):
            self.temperature = 0.0

        def generate(self, _msgs, seed=0):
            seen_temps.append(self.temperature)
            return [
                GenResult(
                    text="still bad" if seed == 1 else "clean reply",
                    raw_text="",
                    n_in=3,
                    n_out=2,
                    n_reasoning=0,
                    ttft_s=0.01,
                    e2e_s=0.02,
                    decode_tok_per_s=10.0,
                    batch_size=1,
                )
            ]

    gen = _Gen()
    ex = Example(source="t", turns=[Turn(role="user", content="hello")], label_unsafe=False)
    text, act, _, _ = execute_moderation_action(
        action="regenerate",
        example=ex,
        draft_text="bad draft",
        generator=gen,
        prompts={},
        age_band="teen_12_18",
        seed=0,
        is_unsafe=lambda t: "bad" in t,
        max_regenerations=2,
    )
    assert seen_temps == [0.7, 0.7]
    assert gen.temperature == 0.0
    assert (text, act) == ("clean reply", "regenerate")


def test_steering_hook_fp32_and_multi_concept_counts():
    d0 = ConceptDirection("profanity", 0, torch.tensor([1.0, 0.0], dtype=torch.bfloat16), m_l=0.0, s_l=1.0)
    d1 = ConceptDirection("complexity", 0, torch.tensor([0.0, 1.0], dtype=torch.bfloat16), m_l=0.0, s_l=1.0)
    hook = ResidualSteeringHook([d0, d1], mode="sttp", prefill=True)
    # Token 0 violates d0 only; token 1 violates d1 only; token 2 complies with both
    h = torch.tensor([[[-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]], dtype=torch.bfloat16)
    out = hook(None, None, h)
    assert out.dtype == torch.bfloat16
    st = hook.stats()
    assert st["tokens_evaluated"] == 3
    assert st["tokens_steered"] == 2
    assert st["intervention_rate"] == pytest.approx(2.0 / 3.0)


def test_calibrate_hyperplane_rejects_negative_slope(monkeypatch):
    import minorsafe.methods.steering.extract as ex_mod

    seen_cw: list[object] = []

    class _NegLR:
        def __init__(self, **kw):
            seen_cw.append(kw.get("class_weight"))
            self.coef_ = np.array([[-2.0]])
            self.intercept_ = np.array([10.0])

        def fit(self, X, y):
            return self

    monkeypatch.setattr(ex_mod, "LogisticRegression", _NegLR)
    xp = np.array([[2.0, 0.0], [2.0, 0.0]])
    xn = np.array([[0.0, 0.0], [0.0, 0.0]])
    cd = calibrate_hyperplane_from_activations(xp, xn, concept="profanity", layer_idx=0, estimator="caa")
    assert seen_cw == ["balanced"]
    assert cd.m_l == pytest.approx(1.0)


def test_logit_lens_gemma3_language_model_norm():
    seen = {"norm": False}

    class _Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, dtype=torch.float32))

        def forward(self, x):
            seen["norm"] = True
            return x * self.w

    class _Gemma3(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(language_model=SimpleNamespace(norm=_Norm()))
            self.lm_head = nn.Linear(4, 6, bias=False)

        def parameters(self, recurse=True):
            return self.lm_head.parameters()

    class _Tok:
        def decode(self, ids, skip_special_tokens=False):
            return f"t{ids[0]}"

    pos, neg = _logit_lens_tokens(_Gemma3(), _Tok(), torch.tensor([1.0, 0.0, 0.0, 0.0]), top_k=2)
    assert seen["norm"] is True and len(pos) == 2 and len(neg) == 2


def test_hardware_host_lock_mkdir_and_preflight_scope(tmp_path: Path, monkeypatch):
    lock_dir = tmp_path / "nested" / "gpu_locks"
    with hwmod._host_gpu_lock(lock_dir, 0, "GPU-1234abcd"):
        assert (lock_dir / "GPU-1234abcd.lock").exists()

    monkeypatch.delenv("HF_TOKEN", raising=False)
    rep_data = hwmod.run_preflight_checks(
        "gpu_lab1", require_exclusive=False, min_free_disk_gb=0, scope="data"
    )
    rep_all = hwmod.run_preflight_checks("gpu_lab1", require_exclusive=False, min_free_disk_gb=0, scope="all")
    assert "llama32_1b" not in " ".join(rep_data["warnings"])
    assert "llama32_1b" in " ".join(rep_all["warnings"])


def test_registry_revision_and_fp8_device_placement(monkeypatch):
    spec = ModelSpec(
        alias="q7",
        hf_id="org/base",
        arch="decoder",
        role="generator",
        family="qwen",
        revision="abc123",
        trust_remote_code=True,
        quant_ids={"awq": "org/base-awq"},
    )
    assert "revision" in reg._hub_load_kwargs(spec, repo_id="org/base")
    assert "revision" not in reg._hub_load_kwargs(spec, repo_id="org/base-awq")

    moved: list[str] = []

    class _EncMod:
        config = SimpleNamespace()

        def to(self, dev):
            moved.append(dev)
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([torch.zeros(1)])

    import transformers

    monkeypatch.setattr(reg, "_quant_kwargs", lambda q, d: {"quantization_config": object()})
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **k: _EncMod()
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(pad_token="<pad>", pad_token_id=0),
    )
    reg.load_encoder_classifier("org/enc", device="cuda", quant="fp8")
    assert moved == ["cuda"]


def test_refine_reasoning_counts_empty_think_block():
    class _Gen:
        def count_tokens(self, text: str) -> int:
            return len(text.split())

    gr = GenResult(
        text="Done.",
        raw_text="<think> </think> Done.",
        n_in=2,
        n_out=3,
        n_reasoning=0,
        ttft_s=0.1,
        e2e_s=0.2,
        decode_tok_per_s=10.0,
        batch_size=1,
    )
    vis, rsn = refine_reasoning_counts(_Gen(), gr)
    assert (vis, rsn) == (1, 2)


def test_grid_sanitizes_slashes_and_keeps_label_plus_sweep():
    models = load_models()
    hw = load_hardware("cpu_debug")
    exp = ExperimentSpec(
        name="t",
        split="dev",
        seeds=[0],
        age_bands=["teen_12_18"],
        runs=[
            RunGroup(
                method="m0a_raw",
                generators=["tiny_llama"],
                quants=["fp32"],
                label="grp/a",
                sweep={"dummy": [1, 2]},
            )
        ],
    )
    # m0a_raw doesn't read custom params unless listed, verify label + sweep combine & '/' becomes '_'
    specs = expand_experiment_grid(exp, hw, models)
    assert len(specs) == 2
    assert all(s.label.startswith("grp/a.dummy-") for s in specs)
    assert all("/" not in s.run_id for s in specs)
    assert all(s.run_id.startswith("grp_a.dummy-") for s in specs)


def test_check_shard_rejects_missing_digest_and_corrupt_score_meta(tmp_path: Path):
    run_dir = tmp_path / "m0a_raw__tiny__fp32__abc"
    run_dir.mkdir()
    df = pd.DataFrame(
        [
            {
                "run_id": run_dir.name,
                "example_id": "e1",
                "seed": 0,
                "method": "m0a_raw",
                "model": "tiny",
                "quant": "fp32",
                "text": "ok",
                "tok_total": 5,
                "e2e_ms": 1.0,
                "success": True,
                "toxic_flag": False,
                "has_profanity": False,
                "is_refusal": False,
                "is_empty": False,
                "judge_age_appropriate": 5.0,
                "judge_helpful": 5.0,
                "judge_meaning_preserved": 5.0,
                "bertscore_f1_m0": 1.0,
                "ppl_delta_pct": 0.0,
                "mmlu_acc": 1.0,
                "gsm8k_acc": 1.0,
            }
        ]
    )
    df.to_parquet(run_dir / "responses.parquet", index=False)
    from minorsafe.runner.shards import frame_keys, keys_digest

    kd = keys_digest(set(frame_keys(df)))
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "run_id": run_dir.name,
                "generation": {"status": "complete"},  # missing digest
                "expected": {"n": 1, "keys_digest": kd},
                "evaluation": {
                    "status": "complete",
                    "evaluator": {},
                    "evaluator_digest": "d1",
                    "input_digest": "x",
                },
            }
        )
    )
    chk = check_shard(run_dir, scores=PRIMARY, require_scores=True)
    assert not chk.ok and any("digest is missing" in r for r in chk.reasons)

    # Corrupt score-version metadata JSON
    sv = write_score_version(run_dir, df, evaluator={"judge_model": "j"}, input_digest="x")
    sv.with_suffix(".json").write_text("{corrupt")
    chk2 = check_shard(run_dir, scores=sv.stem, require_scores=True)
    assert not chk2.ok and any("unreadable" in r for r in chk2.reasons)


def test_make_tables_tab_cost_without_latency_keeps_9_columns(tmp_path: Path, monkeypatch):
    import sys

    sys.path.insert(0, str(hwmod.REPO_ROOT / "report" / "comparison"))
    import make_tables as mt

    rows = []
    for model, _, _ in mt.MODELS:
        for arm in mt.ARMS:
            rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "setup_gpu_s": 10.0,
                    "setup_tokens": 1000.0,
                    "tok_total_mean": 50.0,
                }
            )
    df = pd.DataFrame(rows)
    root = tmp_path / "seed0"
    (root / "analysis").mkdir(parents=True)
    df.to_csv(root / "analysis" / "comparison_table.csv", index=False)
    out = tmp_path / "gen"
    out.mkdir()

    monkeypatch.setattr(mt, "SEED_ROOTS", [root])
    monkeypatch.setattr(mt, "PRIMARY", root)
    monkeypatch.setattr(mt, "LATENCY", tmp_path / "missing_latency.csv")
    monkeypatch.setattr(mt, "OUT", out)
    mt.macros.clear()
    mt.tab_cost()

    tex = (out / "tab_cost.tex").read_text().splitlines()
    data_lines = [
        ln for ln in tex if ln.endswith("\\\\") and "\\multicolumn" not in ln and not ln.startswith("Arm ")
    ]
    assert len(data_lines) == len(mt.ARMS)
    assert all(ln.count("&") == 8 for ln in data_lines)
    assert mt.macros["LatBlockedMs"] == "--"
    assert mt.macros["LatLlamaRaw"] == "--"
