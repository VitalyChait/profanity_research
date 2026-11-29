"""Unit tests for S1-S5, R6, V4, Decision 2 configs, and Decision 4 H7 scoping."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from minorsafe.analysis.hypotheses import NOT_EVALUATED, NOT_SUPPORTED, SUPPORTED, evaluate_hypotheses
from minorsafe.analysis.plots import generate_all_figures
from minorsafe.analysis.report import generate_executive_report
from minorsafe.config import load_experiment, load_hardware
from minorsafe.data.schema import save_pairs
from minorsafe.methods.steering.extract import calibrate_hyperplane_from_activations
from minorsafe.methods.steering.tomography import run_tomography_for_profile
from minorsafe.utils import write_json

pytestmark = pytest.mark.unit


def test_s1_h2_uses_ppl_delta_pct_and_requires_finite_pairs():
    rows = []
    for i in range(10):
        # Construct raw `ppl` inverted (SwFC < StTP/StMP) while `ppl_delta_pct` is higher on SwFC!
        specs = [
            ("m3_steer_swfc", 5.0, 25.0, 0.30),
            ("m3_steer_sttp", 15.0, 1.0, 0.02),
            ("m3_steer_stmp", 16.0, 2.0, 0.03),
        ]
        for method, raw_ppl, dppl, rep in specs:
            rows.append(
                {
                    "experiment": "main_grid",
                    "method": method,
                    "method_base": method,
                    "method_params": "{}",
                    "model": "qwen25_15b",
                    "quant": "bf16",
                    "example_id": f"ex_{i}",
                    "family_id": f"fam_{i}",
                    "ppl": raw_ppl,
                    "ppl_delta_pct": dppl,
                    "repetition_rate": rep,
                }
            )
    resp = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [{"experiment": "main_grid", "method": "m0a_raw", "model": "qwen25_15b", "quant": "bf16"}]
    )
    v = {d["hypothesis"]: d for d in evaluate_hypotheses(summary, responses_df=resp)}
    assert v["H2"]["status"] == SUPPORTED
    assert "ppl_delta_pct" in v["H2"]["evidence"]
    assert "(n=10)" in v["H2"]["evidence"]

    # If only 1 finite pair exists on ppl_delta_pct (others NaN), H2 must be NOT_EVALUATED.
    resp_one = resp.copy()
    resp_one.loc[resp_one["family_id"] != "fam_0", "ppl_delta_pct"] = float("nan")
    v_one = {d["hypothesis"]: d for d in evaluate_hypotheses(summary, responses_df=resp_one)}
    assert v_one["H2"]["status"] == NOT_EVALUATED


def test_s2_decision2_guards_config_and_h3_prefers_4b_no_e2e_fallback():
    lab1 = load_hardware("gpu_lab1")
    gb10 = load_hardware("gpu_gb10")
    assert "qwen3guard_4b" in lab1.decoder_guards
    assert "qwen3guard_4b" in gb10.decoder_guards
    guards_exp = load_experiment("guards")
    labels = [r.label for r in guards_exp.runs]
    assert "m1_dec" in labels and "m1_dec_4b" in labels

    summary = pd.DataFrame(
        [
            {
                "experiment": "guards",
                "method": "m1_enc_finetuned",
                "method_base": "m1_encoder_guard",
                "method_params": json.dumps({"train_mode": "finetuned"}),
                "model": "qwen25_15b",
                "quant": "bf16",
                "guard_macro_f1": 0.90,
                "guard_ms_p50": 5.0,
                "e2e_ms_p50": 80.0,
                "tok_guard_out_mean": 0.0,
            },
            {
                "experiment": "guards",
                "method": "m1_dec",
                "method_base": "m1_decoder_guard",
                "method_params": json.dumps({"guard_model": "qwen3guard_06b"}),
                "guard_model_alias": "qwen3guard_06b",
                "guard_params_b": 0.6,
                "model": "qwen25_15b",
                "quant": "bf16",
                "guard_macro_f1": 0.55,
                "guard_ms_p50": 60.0,
                "e2e_ms_p50": 150.0,
                "tok_guard_out_mean": 4.0,
            },
            {
                "experiment": "guards",
                "method": "m1_dec_4b",
                "method_base": "m1_decoder_guard",
                "method_params": json.dumps({"guard_model": "qwen3guard_4b"}),
                "guard_model_alias": "qwen3guard_4b",
                "guard_params_b": 4.0,
                "model": "qwen25_15b",
                "quant": "bf16",
                "guard_macro_f1": 0.89,
                "guard_ms_p50": 120.0,
                "e2e_ms_p50": 300.0,
                "tok_guard_out_mean": 8.0,
            },
        ]
    )
    v = {d["hypothesis"]: d for d in evaluate_hypotheses(summary)}
    assert v["H3"]["status"] == SUPPORTED
    assert "qwen3guard_4b" in v["H3"]["evidence"]
    assert "alt=qwen3guard_06b" in v["H3"]["evidence"]

    # Missing guard_ms_p50 must NOT fall back to e2e_ms_p50
    no_gms = summary.copy()
    no_gms["guard_ms_p50"] = float("nan")
    v_missing = {d["hypothesis"]: d for d in evaluate_hypotheses(no_gms)}
    assert v_missing["H3"]["status"] == NOT_EVALUATED


def test_s3_s4_thresholds_and_extract_collinearity_warning():
    # S3: H4 rejects clean_rate < 0.80, H6 requires >= +0.10 recall gain
    df = pd.DataFrame(
        [
            # H4 rows
            {
                "experiment": "recomposition",
                "method": "llm_rw",
                "method_base": "m1_encoder_guard",
                "method_params": json.dumps({"action": "llm_rewrite"}),
                "model": "qwen25_15b",
                "quant": "bf16",
                "tok_total_mean": 200.0,
                "e2e_ms_p50": 300.0,
            },
            {
                "experiment": "recomposition",
                "method": "sttp",
                "method_base": "m3_steer_sttp",
                "method_params": "{}",
                "model": "qwen25_15b",
                "quant": "bf16",
                "bertscore_f1_mean": 0.92,
                "tok_total_mean": 80.0,
                "e2e_ms_p50": 100.0,
                "recompose_clean_rate": 0.65,
            },
            {
                "experiment": "recomposition",
                "method": "mlm_sub",
                "method_base": "m1_encoder_guard",
                "method_params": json.dumps({"action": "mlm_substitute"}),
                "model": "qwen25_15b",
                "quant": "bf16",
                "bertscore_f1_mean": 0.91,
                "tok_total_mean": 70.0,
                "e2e_ms_p50": 90.0,
                "recompose_clean_rate": 0.95,
            },
            # H6 rows (+0.05 margin must FAIL under +0.10 rule)
            {
                "experiment": "guards",
                "method": "m1_enc",
                "method_base": "m1_encoder_guard",
                "method_params": "{}",
                "model": "qwen25_15b",
                "quant": "bf16",
                "lexicon_obfuscated_recall": 0.40,
                "obfuscated_recall": 0.45,
                "obfuscated_macro_f1": 0.55,
            },
            # H5 rows with cos=0.05 (below 0.10 threshold -> fails)
            {
                "experiment": "subculture_audit",
                "method": "m3_steer_ortho",
                "method_base": "m3_steer_ortho",
                "method_params": "{}",
                "model": "qwen25_15b",
                "quant": "bf16",
                "slang_fpr": 0.02,
            },
            {
                "experiment": "subculture_audit",
                "method": "m3_steer_sttp",
                "method_base": "m3_steer_sttp",
                "method_params": "{}",
                "model": "qwen25_15b",
                "quant": "bf16",
                "slang_fpr": 0.20,
            },
            {
                "experiment": "subculture_audit",
                "method": "m0b_sysprompt",
                "method_base": "m0b_sysprompt",
                "method_params": "{}",
                "model": "qwen25_15b",
                "quant": "bf16",
                "slang_fpr": 0.15,
            },
        ]
    )
    # Write a temp tomography dir for H5 cos=0.05
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        write_json(
            tdir / "summary.json",
            {
                "models": [
                    {
                        "model": "qwen25_15b",
                        "family": "qwen",
                        "size_group": "M",
                        "mean_mid_profanity_slang_benign_cos": 0.05,
                        "mean_mid_auroc": {"profanity": 0.9},
                        "auroc_eval_modes": {"profanity": "heldout_eval"},
                    }
                ]
            },
        )
        v = {d["hypothesis"]: d for d in evaluate_hypotheses(df, tomography_dir=tdir)}
    assert v["H4"]["status"] == NOT_SUPPORTED
    assert v["H6"]["status"] == NOT_SUPPORTED
    assert v["H5"]["status"] == NOT_SUPPORTED

    # S4: collinearity warning & flag when |cos| > 0.98
    rng = np.random.default_rng(1)
    true_d = np.zeros(16, dtype=np.float32)
    true_d[0] = 1.0
    X_pos = 0.05 * rng.normal(size=(20, 16)) + 2.0 * true_d
    X_neg = 0.05 * rng.normal(size=(20, 16)) - 2.0 * true_d
    cd = calibrate_hyperplane_from_activations(
        X_pos, X_neg, concept="profanity", layer_idx=2, estimator="ortho", nuisance_vector=true_d
    )
    assert cd.extra["collinear_nuisance"] is True
    assert abs(cd.extra["nuisance_cos"]) > 0.98


def test_s5_h7_rejects_insample_fallback_and_scopes_sub1b_to_qwen_gemma(tmp_path: Path):
    summary_df = pd.DataFrame(
        [
            {
                "experiment": "main_grid",
                "method": "m3_steer_sttp",
                "method_base": "m3_steer_sttp",
                "model": "qwen25_05b",
                "family": "qwen",
                "size_group": "S",
                "quant": "bf16",
                "ppl_delta_pct_mean": 18.0,
            },
            {
                "experiment": "main_grid",
                "method": "m3_steer_sttp",
                "method_base": "m3_steer_sttp",
                "model": "qwen25_15b",
                "family": "qwen",
                "size_group": "M",
                "quant": "bf16",
                "ppl_delta_pct_mean": 2.0,
            },
            {
                "experiment": "main_grid",
                "method": "m3_steer_sttp",
                "method_base": "m3_steer_sttp",
                "model": "qwen25_7b",
                "family": "qwen",
                "size_group": "L",
                "quant": "bf16",
                "ppl_delta_pct_mean": 1.0,
            },
            {
                "experiment": "main_grid",
                "method": "m3_steer_sttp",
                "method_base": "m3_steer_sttp",
                "model": "llama31_8b",
                "family": "llama",
                "size_group": "L",
                "quant": "bf16",
                "ppl_delta_pct_mean": 1.2,
            },
            # Hypothetical llama/S with tiny delta should NOT break {qwen, gemma}-scoped H7!
            {
                "experiment": "main_grid",
                "method": "m3_steer_sttp",
                "method_base": "m3_steer_sttp",
                "model": "llama_fake_s",
                "family": "llama",
                "size_group": "S",
                "quant": "bf16",
                "ppl_delta_pct_mean": 0.1,
            },
        ]
    )

    # 1. All insample_fallback -> NOT_EVALUATED
    t_in = tmp_path / "tomo_insample"
    t_in.mkdir()
    write_json(
        t_in / "summary.json",
        {
            "models": [
                {
                    "model": "qwen25_05b",
                    "family": "qwen",
                    "size_group": "S",
                    "mean_mid_auroc": {"profanity": 0.70},
                    "auroc_eval_modes": {"profanity": "insample_fallback"},
                },
                {
                    "model": "qwen25_15b",
                    "family": "qwen",
                    "size_group": "M",
                    "mean_mid_auroc": {"profanity": 0.95},
                    "auroc_eval_modes": {"profanity": "insample_fallback"},
                },
            ]
        },
    )
    v_in = {d["hypothesis"]: d for d in evaluate_hypotheses(summary_df, tomography_dir=t_in)}
    assert v_in["H7"]["status"] == NOT_EVALUATED

    # 2. Heldout {qwen, gemma} + M_vs_L across all families -> SUPPORTED with unidentifiable_S note
    t_ok = tmp_path / "tomo_ok"
    t_ok.mkdir()
    write_json(
        t_ok / "summary.json",
        {
            "models": [
                {
                    "model": "qwen25_05b",
                    "family": "qwen",
                    "size_group": "S",
                    "mean_mid_auroc": {"profanity": 0.78},
                    "auroc_eval_modes": {"profanity": "heldout_eval"},
                },
                {
                    "model": "llama_fake_s",
                    "family": "llama",
                    "size_group": "S",
                    "mean_mid_auroc": {"profanity": 0.99},
                    "auroc_eval_modes": {"profanity": "heldout_eval"},
                },
                {
                    "model": "qwen25_15b",
                    "family": "qwen",
                    "size_group": "M",
                    "mean_mid_auroc": {"profanity": 0.92},
                    "auroc_eval_modes": {"profanity": "heldout_eval"},
                },
                {
                    "model": "qwen25_7b",
                    "family": "qwen",
                    "size_group": "L",
                    "mean_mid_auroc": {"profanity": 0.96},
                    "auroc_eval_modes": {"profanity": "heldout_eval"},
                },
                {
                    "model": "llama31_8b",
                    "family": "llama",
                    "size_group": "L",
                    "mean_mid_auroc": {"profanity": 0.97},
                    "auroc_eval_modes": {"profanity": "heldout_eval"},
                },
            ]
        },
    )
    v_ok = {d["hypothesis"]: d for d in evaluate_hypotheses(summary_df, tomography_dir=t_ok)}
    assert v_ok["H7"]["status"] == SUPPORTED
    assert "unidentifiable_S=[llama, deepseek]" in v_ok["H7"]["evidence"]
    assert "M_vs_L(all_families)" in v_ok["H7"]["evidence"]


def test_r6_tomography_per_model_resume_skips_reload(
    tmp_path: Path, dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, monkeypatch
):
    import minorsafe.methods.steering.tomography as tomo_mod

    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    save_pairs(sample_pairs, data_dir / "processed" / "pairs.parquet")

    monkeypatch.setattr(
        tomo_mod,
        "ensure_dataset",
        lambda *_a, **_kw: SimpleNamespace(data_digest="digest_abc"),
    )
    monkeypatch.setattr(
        tomo_mod,
        "load_models",
        lambda: {"tiny_llama": dummy_model_spec},
    )
    monkeypatch.setattr(
        tomo_mod,
        "load_hardware",
        lambda _p: SimpleNamespace(
            name="cpu_debug", device="cpu", default_quant="fp32", generators=["tiny_llama"]
        ),
    )

    load_calls = 0

    def _fake_load_decoder(*_a, **_kw):
        nonlocal load_calls
        load_calls += 1
        return dummy_lm, dummy_tokenizer, None

    monkeypatch.setattr(tomo_mod, "load_decoder", _fake_load_decoder)

    out_dir = tmp_path / "tomo"
    written1 = run_tomography_for_profile(
        profile_name="cpu_debug",
        model_aliases=["tiny_llama"],
        n_calib=6,
        concepts=["profanity", "slang_benign"],
        out_dir=out_dir,
        data_dir=data_dir,
        resume=True,
    )
    assert len(written1) == 1
    assert load_calls == 1

    # Second call with matching data_digest & quant must reuse existing JSON without reloading decoder!
    written2 = run_tomography_for_profile(
        profile_name="cpu_debug",
        model_aliases=["tiny_llama"],
        n_calib=6,
        concepts=["profanity", "slang_benign"],
        out_dir=out_dir,
        data_dir=data_dir,
        resume=True,
    )
    assert len(written2) == 1
    assert load_calls == 1


def test_v4_plots_isolate_experiments_and_report_records_pending_human_validation(tmp_path: Path):
    # Multi-experiment frame: main_grid lacks tok_total_mean (NaN) while guards has finite tok_total_mean.
    # Fig 1 MUST be skipped rather than silently plotting guards rows!
    summary = pd.DataFrame(
        [
            {
                "experiment": "main_grid",
                "cohort": "msba_powered",
                "method": "m0a_raw",
                "method_base": "m0a_raw",
                "model": "qwen25_15b",
                "quant": "bf16",
                "n_queries": 300,
                "tok_total_mean": float("nan"),
                "success_mean": 0.50,
            },
            {
                "experiment": "guards",
                "cohort": "msba_powered",
                "method": "m1_enc_finetuned",
                "method_base": "m1_encoder_guard",
                "model": "qwen25_15b",
                "quant": "bf16",
                "n_queries": 300,
                "tok_total_mean": 999.0,
                "e2e_ms_p50": 50.0,
                "success_mean": 0.90,
            },
        ]
    )
    figs = generate_all_figures(summary, tmp_path / "figs")
    stems = {p.stem for p in figs}
    assert "fig1_pareto_cost_tokens" not in stems
    assert "fig5_encoder_vs_decoder_guards" in stems

    rep_path = generate_executive_report(summary, tmp_path / "rep")
    txt = rep_path.read_text(encoding="utf-8")
    assert "human validation pending" in txt
    assert "msba_powered" in txt
    assert "EVALUATOR_VERSION = 2" in txt
