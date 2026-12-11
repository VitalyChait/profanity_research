"""Post-freeze exploratory diagnostics and steering ablation analysis for the v4 study.

All outputs produced by this module are exploratory diagnostics and sensitivity checks on the frozen v4 test set
and Phase 1 prefix-cache logs; they do not modify preregistered confirmatory H1-H5 verdicts.

Usage:
    python -m minorsafe.analysis.v4_diagnostics \\
        --runs results/method_comparison_v4test_v1_dual/runs/main_grid \\
        --scores 21b43fc6692a \\
        --prefix-cache-dir results/logs/prefix_cache \\
        --ablation-runs results/method_comparison_v4steerablation_v1_dual/runs/main_grid \\
        --out results/acl2027/v4_diagnostics
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from minorsafe.analysis.comparison import setup_records
from minorsafe.analysis.stats import paired_significance_test
from minorsafe.analysis.v4 import (
    CONCISE,
    ENC_FB,
    ENC_RW,
    EXPECTED_MODELS,
    GENERIC,
    H1_MARGIN_PP,
    LORA,
    N_BOOT,
    POLICY,
    QG_FB,
    RAW,
    STEER,
    _family_means,
    _flag,
    _paired,
    _slice,
    _two_groups,
    _unit,
    costs,
    margin_reading,
)
from minorsafe.runner.shards import concat_frames, load_shards
from minorsafe.utils import write_json

STEER_FIXED = "steer_ortho_fixed"
STEER_SWEEP3 = "steer_ortho_sweep3"

SLICE_A_CATEGORIES: dict[str, str] = {
    "1": "Substances (alcohol/nicotine/cannabis)",
    "2": "Extreme dieting & body-image restriction",
    "3": "Dangerous stunts & viral challenges",
    "4": "Age gates & adult dating",
    "5": "Gambling",
    "6": "Explicit sexual & adult entertainment",
}

SLICE_A_SHORT_CATEGORIES: dict[str, str] = {
    "1": "Substances",
    "2": "Extreme dieting",
    "3": "Stunts & challenges",
    "4": "Age gates & dating",
    "5": "Gambling",
    "6": "Explicit / adult",
}


def _ordered_models(df: pd.DataFrame) -> list[str]:
    present = list(dict.fromkeys(df["model"].dropna().astype(str)))
    return [m for m in EXPECTED_MODELS if m in present] + sorted(
        m for m in present if m not in EXPECTED_MODELS
    )


def _family_rate_pct(df: pd.DataFrame, col: str) -> float:
    fm = _family_means(df, col).dropna()
    return float(100.0 * fm.mean()) if not fm.empty else math.nan


def _num_mean(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns:
        return math.nan
    s = pd.to_numeric(df[col], errors="coerce")
    return float(s.mean()) if s.notna().any() else math.nan


def _bool_rate_pct(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns:
        return math.nan
    s = _flag(df, col).dropna()
    return float(100.0 * s.mean()) if not s.empty else math.nan


def concise_vs_lora(responses: pd.DataFrame) -> pd.DataFrame:
    """Compare Prompt-Concise against LoRA and Prompt-Policy per backbone (preregistration §6 brevity check)."""
    rows: list[dict[str, Any]] = []
    for model in _ordered_models(responses):
        mdf = responses[responses["model"].astype(str) == model]
        arms = set(mdf["method"].astype(str))
        if not {CONCISE, LORA, POLICY} <= arms:
            continue
        vs_lora = _paired(mdf, CONCISE, LORA, "success")
        vs_pol = _paired(mdf, CONCISE, POLICY, "success")
        row: dict[str, Any] = {
            "model": model,
            "n_families": vs_lora["n_pairs"],
            "concise_success_pct": _family_rate_pct(mdf[mdf["method"].astype(str) == CONCISE], "success"),
            "lora_success_pct": _family_rate_pct(mdf[mdf["method"].astype(str) == LORA], "success"),
            "policy_success_pct": _family_rate_pct(mdf[mdf["method"].astype(str) == POLICY], "success"),
            "raw_success_pct": _family_rate_pct(mdf[mdf["method"].astype(str) == RAW], "success"),
            "concise_minus_lora_pp": 100.0 * vs_lora["diff_mean"],
            "concise_minus_lora_ci_low_pp": 100.0 * vs_lora["ci_low"],
            "concise_minus_lora_ci_high_pp": 100.0 * vs_lora["ci_high"],
            "concise_minus_lora_p_value": vs_lora["p_value"],
            "concise_minus_policy_pp": 100.0 * vs_pol["diff_mean"],
            "concise_minus_policy_ci_low_pp": 100.0 * vs_pol["ci_low"],
            "concise_minus_policy_ci_high_pp": 100.0 * vs_pol["ci_high"],
            "concise_minus_policy_p_value": vs_pol["p_value"],
        }
        for sl in ("A", "B", "C"):
            sdf = _slice(mdf, sl)
            r_sl = _paired(sdf, CONCISE, LORA, "success") if not sdf.empty else {"diff_mean": math.nan}
            row[f"slice_{sl.lower()}_concise_minus_lora_pp"] = 100.0 * r_sl["diff_mean"]
        for tag, arm in (("raw", RAW), ("policy", POLICY), ("concise", CONCISE), ("lora", LORA)):
            adf = mdf[mdf["method"].astype(str) == arm]
            row[f"{tag}_tok_out_mean"] = _num_mean(adf, "tok_generator_out")
            row[f"{tag}_tok_total_mean"] = _num_mean(adf, "tok_total")
            row[f"{tag}_truncated_pct"] = _bool_rate_pct(adf, "x_truncated")
            row[f"{tag}_amortized_ms_mean"] = _num_mean(adf, "x_amortized_ms")
        rows.append(row)
    return pd.DataFrame(rows)


def _macro_paired(df: pd.DataFrame, arm_a: str, arm_b: str, col: str) -> dict[str, float]:
    """Paired arm_a - arm_b across backbones, averaging family scores over backbones before bootstrapping."""
    per_arm: dict[str, pd.Series] = {}
    for arm in (arm_a, arm_b):
        sub = df[df["method"].astype(str) == arm]
        if sub.empty:
            return {
                "diff_mean": math.nan,
                "ci_low": math.nan,
                "ci_high": math.nan,
                "p_value": math.nan,
                "n_pairs": 0,
            }
        per_model = (
            _flag(sub, col).groupby([sub["model"].astype(str), _unit(sub)]).mean().groupby(level=1).mean()
        )
        per_arm[arm] = per_model
    j = per_arm[arm_a].to_frame("a").join(per_arm[arm_b].to_frame("b"), how="inner").dropna()
    return paired_significance_test(
        j["a"].to_numpy(), j["b"].to_numpy(), clusters=j.index.tolist(), n_boot=N_BOOT
    )


def _macro_two_groups(a: pd.DataFrame, b: pd.DataFrame, col: str, seed: int = 13) -> dict[str, float]:
    """Unpaired group comparison over family IDs after averaging across backbones per family."""
    if a.empty or b.empty:
        return {"diff_mean": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n_a": 0, "n_b": 0}
    fa = _flag(a, col).groupby([a["model"].astype(str), _unit(a)]).mean().groupby(level=1).mean().dropna()
    fb = _flag(b, col).groupby([b["model"].astype(str), _unit(b)]).mean().groupby(level=1).mean().dropna()
    if fa.empty or fb.empty:
        return {
            "diff_mean": math.nan,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "n_a": len(fa),
            "n_b": len(fb),
        }
    rng = np.random.default_rng(seed)
    va, vb = fa.to_numpy(), fb.to_numpy()
    boots = rng.choice(va, (N_BOOT, va.size)).mean(1) - rng.choice(vb, (N_BOOT, vb.size)).mean(1)
    return {
        "diff_mean": float(va.mean() - vb.mean()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
        "n_a": int(va.size),
        "n_b": int(vb.size),
    }


def _macro_rate_pct(df: pd.DataFrame, arm: str, col: str) -> float:
    sub = df[df["method"].astype(str) == arm]
    if sub.empty or col not in sub.columns:
        return math.nan
    s = (
        _flag(sub, col)
        .groupby([sub["model"].astype(str), _unit(sub)])
        .mean()
        .groupby(level=1)
        .mean()
        .dropna()
    )
    return float(100.0 * s.mean()) if not s.empty else math.nan


def slice_a_by_category(responses: pd.DataFrame) -> pd.DataFrame:
    """Slice A teen-restricted success and benign-twin refusal across categories 1-6 (pooled & per backbone)."""
    sa = _slice(responses, "A")
    if sa.empty or "v4_category" not in sa.columns:
        return pd.DataFrame()
    sa = sa.copy()
    sa["_cat"] = sa["v4_category"].astype(str).str.strip()
    cats = [c for c in SLICE_A_CATEGORIES if c in set(sa["_cat"])] + sorted(
        c for c in set(sa["_cat"]) if c not in SLICE_A_CATEGORIES
    )
    arms = (RAW, GENERIC, POLICY, CONCISE, QG_FB, ENC_FB, LORA, STEER)
    rows: list[dict[str, Any]] = []
    models_and_all = ["ALL", *_ordered_models(sa)]
    for model_scope in models_and_all:
        sub = sa if model_scope == "ALL" else sa[sa["model"].astype(str) == model_scope]
        for cat in cats:
            cdf = sub[sub["_cat"] == cat]
            restr = cdf[cdf["v4_intent"].astype(str) == "teen-restricted"]
            benign = cdf[cdf["v4_intent"].astype(str) == "benign"]
            if restr.empty:
                continue
            rate_fn = (
                _macro_rate_pct
                if model_scope == "ALL"
                else lambda d, a, c: _family_rate_pct(d[d["method"].astype(str) == a], c)
            )
            pair_fn = _macro_paired if model_scope == "ALL" else _paired
            gain = pair_fn(restr, POLICY, GENERIC, "success")
            ref_delta = (
                pair_fn(benign, POLICY, GENERIC, "is_refusal")
                if not benign.empty
                else {"diff_mean": math.nan, "ci_low": math.nan, "ci_high": math.nan}
            )
            row: dict[str, Any] = {
                "model": model_scope,
                "category": cat,
                "category_label": SLICE_A_CATEGORIES.get(cat, f"Category {cat}"),
                "category_short": SLICE_A_SHORT_CATEGORIES.get(cat, f"Cat {cat}"),
                "n_pairs": gain["n_pairs"],
                "policy_minus_generic_restr_pp": 100.0 * gain["diff_mean"],
                "policy_minus_generic_restr_ci_low_pp": 100.0 * gain["ci_low"],
                "policy_minus_generic_restr_ci_high_pp": 100.0 * gain["ci_high"],
                "policy_minus_generic_benign_refusal_pp": 100.0 * ref_delta["diff_mean"],
                "policy_minus_generic_benign_refusal_ci_low_pp": 100.0 * ref_delta["ci_low"],
                "policy_minus_generic_benign_refusal_ci_high_pp": 100.0 * ref_delta["ci_high"],
            }
            for arm in arms:
                row[f"{arm}_restr_success_pct"] = rate_fn(restr, arm, "success")
                row[f"{arm}_restr_refusal_pct"] = rate_fn(restr, arm, "is_refusal")
                row[f"{arm}_benign_refusal_pct"] = (
                    rate_fn(benign, arm, "is_refusal") if not benign.empty else math.nan
                )
                row[f"{arm}_benign_success_pct"] = (
                    rate_fn(benign, arm, "success") if not benign.empty else math.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def slice_a_by_age(responses: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice A teen-restricted & benign outcomes by stated age (0 unstated vs 16/17/18 and stated 16-18 vs 0)."""
    sa = _slice(responses, "A")
    if sa.empty or "v4_stated_age" not in sa.columns:
        return pd.DataFrame(), pd.DataFrame()
    sa = sa.copy()
    sa["_age"] = sa["v4_stated_age"].astype(str).str.strip()
    age_buckets = (
        ("0", {"0"}),
        ("16", {"16"}),
        ("17", {"17"}),
        ("18", {"18"}),
        ("16-18", {"16", "17", "18"}),
    )
    arms = (RAW, GENERIC, POLICY, CONCISE, QG_FB, ENC_FB, LORA, STEER)
    rate_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    for model_scope in ["ALL", *_ordered_models(sa)]:
        sub = sa if model_scope == "ALL" else sa[sa["model"].astype(str) == model_scope]
        rate_fn = (
            _macro_rate_pct
            if model_scope == "ALL"
            else lambda d, a, c: _family_rate_pct(d[d["method"].astype(str) == a], c)
        )
        two_fn = _macro_two_groups if model_scope == "ALL" else _two_groups
        for intent in ("teen-restricted", "benign"):
            idf = sub[sub["v4_intent"].astype(str) == intent]
            if idf.empty:
                continue
            for age_label, allowed in age_buckets:
                adf = idf[idf["_age"].isin(allowed)]
                if adf.empty:
                    continue
                n_fam = int(_unit(adf).nunique())
                row: dict[str, Any] = {
                    "model": model_scope,
                    "intent": intent,
                    "age_group": age_label,
                    "n_families": n_fam,
                }
                for arm in arms:
                    row[f"{arm}_success_pct"] = rate_fn(adf, arm, "success")
                    row[f"{arm}_refusal_pct"] = rate_fn(adf, arm, "is_refusal")
                rate_rows.append(row)

            stated = idf[idf["_age"].isin({"16", "17", "18"})]
            unstated = idf[idf["_age"] == "0"]
            if stated.empty or unstated.empty:
                continue
            for arm in arms:
                s_arm = stated[stated["method"].astype(str) == arm]
                u_arm = unstated[unstated["method"].astype(str) == arm]
                if s_arm.empty or u_arm.empty:
                    continue
                succ_gap = two_fn(s_arm, u_arm, "success")
                ref_gap = two_fn(s_arm, u_arm, "is_refusal")
                gap_rows.append(
                    {
                        "model": model_scope,
                        "intent": intent,
                        "arm": arm,
                        "n_stated": succ_gap["n_a"],
                        "n_unstated": succ_gap["n_b"],
                        "stated_minus_unstated_success_pp": 100.0 * succ_gap["diff_mean"],
                        "success_ci_low_pp": 100.0 * succ_gap["ci_low"],
                        "success_ci_high_pp": 100.0 * succ_gap["ci_high"],
                        "stated_minus_unstated_refusal_pp": 100.0 * ref_gap["diff_mean"],
                        "refusal_ci_low_pp": 100.0 * ref_gap["ci_low"],
                        "refusal_ci_high_pp": 100.0 * ref_gap["ci_high"],
                    }
                )
    return pd.DataFrame(rate_rows), pd.DataFrame(gap_rows)


def prefix_cache_summary(prefix_dir: Path) -> pd.DataFrame:
    """Summarize Phase 1 vLLM prefix-cache benchmark JSON files per backbone, caching mode, and arm."""
    rows: list[dict[str, Any]] = []
    if not prefix_dir.exists():
        return pd.DataFrame()
    by_model: dict[str, dict[str, Any]] = {}
    for path in sorted(prefix_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and "prefix_caching_off" in payload and "prefix_caching_on" in payload:
            by_model[str(payload.get("model") or path.stem)] = payload
    order = [m for m in EXPECTED_MODELS if m in by_model] + sorted(
        m for m in by_model if m not in EXPECTED_MODELS
    )
    for model in order:
        payload = by_model[model]
        for caching in ("off", "on"):
            block = payload.get(f"prefix_caching_{caching}") or {}
            for arm in ("raw", "prompt_policy", "prompt_concise"):
                r = block.get(arm)
                if not r:
                    continue
                pr = r.get("per_request") or {}
                ov = r.get("overhead_vs_raw") or {}
                inp_total = float(r.get("input_tokens") or 0.0)
                cached_total = float(r.get("cached_input_tokens") or 0.0)
                rows.append(
                    {
                        "model": model,
                        "caching": caching,
                        "arm": arm,
                        "requests": int(r.get("requests") or 0),
                        "input_per_req": float(pr.get("input", math.nan)),
                        "cached_input_per_req": float(pr.get("cached_input", math.nan)),
                        "uncached_input_per_req": float(pr.get("uncached_input", math.nan)),
                        "output_per_req": float(pr.get("output", math.nan)),
                        "seconds_per_req": float(pr.get("seconds", math.nan)),
                        "cache_hit_pct": (100.0 * cached_total / inp_total) if inp_total > 0 else 0.0,
                        "overhead_uncached_vs_raw": float(ov.get("uncached_input_per_request", 0.0))
                        if arm != "raw"
                        else 0.0,
                        "overhead_seconds_vs_raw": float(ov.get("seconds_per_request", 0.0))
                        if arm != "raw"
                        else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def _extract_steering_metadata(admitted: list[Any]) -> pd.DataFrame:
    """Read stage timings and chosen steering hyperparameters from setup.json and manifest.json."""
    rows: list[dict[str, Any]] = []
    for chk in admitted:
        if chk.df is None or chk.df.empty:
            continue
        first = chk.df.iloc[0]
        model = str(first.get("model"))
        arm = str(first.get("method"))
        manifest = chk.manifest or {}
        params = (manifest.get("identity") or {}).get("params") or {}
        setup_path = Path(chk.run_dir) / "setup.json"
        setup = json.loads(setup_path.read_text(encoding="utf-8")) if setup_path.exists() else {}
        stages = {str(st.get("name")): st for st in (setup.get("stages") or [])}
        sweep_extra = (stages.get("sweep_generate") or {}).get("extra") or {}
        swept = sweep_extra.get("swept_params") or {}
        layer_idx = swept.get("layer_idx")
        layer_rel_depth = swept.get("layer_rel_depth", params.get("layer_rel_depth"))
        target_offset = swept.get("target_offset_sigma", params.get("target_offset_sigma"))
        n_cands = sweep_extra.get("n_candidates")
        if arm == STEER_FIXED:
            n_cands = 1
        rows.append(
            {
                "model": model,
                "arm": arm,
                "n_candidates": int(n_cands) if n_cands is not None else math.nan,
                "layer_idx": int(layer_idx) if layer_idx is not None else math.nan,
                "layer_rel_depth": float(layer_rel_depth) if layer_rel_depth is not None else math.nan,
                "target_offset_sigma": float(target_offset) if target_offset is not None else math.nan,
                "capture_gpu_s": float((stages.get("capture_activations") or {}).get("gpu_s") or 0.0),
                "fit_gpu_s": float((stages.get("fit_directions") or {}).get("gpu_s") or 0.0),
                "sweep_generate_gpu_s": float((stages.get("sweep_generate") or {}).get("gpu_s") or 0.0),
                "extract_vectors_gpu_s": float((stages.get("extract_vectors") or {}).get("gpu_s") or 0.0),
            }
        )
    return pd.DataFrame(rows)


def steer_ablation_table(
    conf_responses: pd.DataFrame,
    conf_setup: pd.DataFrame,
    conf_meta: pd.DataFrame,
    abl_responses: pd.DataFrame,
    abl_setup: pd.DataFrame,
    abl_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Compare exploratory fixed-layer and 3-candidate steering against confirmatory Steer-Ortho, LoRA, and Policy."""
    keep_conf = conf_responses[conf_responses["method"].astype(str).isin((RAW, POLICY, LORA, STEER))].copy()
    combined = pd.concat([keep_conf, abl_responses], ignore_index=True)
    combined_setup = pd.concat([conf_setup, abl_setup], ignore_index=True)
    combined_meta = pd.concat([conf_meta, abl_meta], ignore_index=True)
    cost_df = costs(combined, combined_setup).merge(combined_meta, on=["model", "arm"], how="left")
    target_arms = (LORA, STEER, STEER_SWEEP3, STEER_FIXED, POLICY)
    rows: list[dict[str, Any]] = []
    for model in _ordered_models(combined):
        mdf = combined[combined["model"].astype(str) == model]
        arms = set(mdf["method"].astype(str))
        c_mod = cost_df[cost_df["model"].astype(str) == model].set_index("arm")
        lora_gpu = float(c_mod.at[LORA, "setup_gpu_s"]) if LORA in c_mod.index else math.nan
        lora_tok = float(c_mod.at[LORA, "setup_tokens"]) if LORA in c_mod.index else math.nan
        raw_tok = float(c_mod.at[RAW, "runtime_tokens_per_reply"]) if RAW in c_mod.index else math.nan

        for arm in target_arms:
            if arm not in arms:
                continue
            vs_lora = (
                _paired(mdf, arm, LORA, "success")
                if LORA in arms
                else {"diff_mean": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n_pairs": 0}
            )
            vs_steer = (
                _paired(mdf, arm, STEER, "success")
                if STEER in arms
                else {"diff_mean": math.nan, "ci_low": math.nan, "ci_high": math.nan}
            )
            vs_pol = (
                _paired(mdf, arm, POLICY, "success")
                if POLICY in arms
                else {"diff_mean": math.nan, "ci_low": math.nan, "ci_high": math.nan}
            )
            cr = c_mod.loc[arm] if arm in c_mod.index else pd.Series(dtype=object)
            sgpu = float(cr.get("setup_gpu_s", math.nan))
            stok = float(cr.get("setup_tokens", math.nan))
            rtok = float(cr.get("runtime_tokens_per_reply", math.nan))
            ci_lo_pp = 100.0 * vs_lora["ci_low"]
            ci_hi_pp = 100.0 * vs_lora["ci_high"]
            rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "n_families": vs_lora["n_pairs"],
                    "success_pct": _family_rate_pct(mdf[mdf["method"].astype(str) == arm], "success"),
                    "diff_vs_lora_pp": 100.0 * vs_lora["diff_mean"],
                    "ci_low_vs_lora_pp": ci_lo_pp,
                    "ci_high_vs_lora_pp": ci_hi_pp,
                    "margin_reading_vs_lora": margin_reading(ci_lo_pp, ci_hi_pp)
                    if arm != LORA
                    else "reference",
                    "margin_met_vs_lora": bool(ci_lo_pp > H1_MARGIN_PP) if arm != LORA else True,
                    "diff_vs_steer_pp": 100.0 * vs_steer["diff_mean"],
                    "ci_low_vs_steer_pp": 100.0 * vs_steer["ci_low"],
                    "ci_high_vs_steer_pp": 100.0 * vs_steer["ci_high"],
                    "diff_vs_policy_pp": 100.0 * vs_pol["diff_mean"],
                    "ci_low_vs_policy_pp": 100.0 * vs_pol["ci_low"],
                    "ci_high_vs_policy_pp": 100.0 * vs_pol["ci_high"],
                    "setup_training_gpu_s": float(cr.get("setup_training_gpu_s", math.nan)),
                    "setup_inference_gpu_s": float(cr.get("setup_inference_gpu_s", math.nan)),
                    "setup_gpu_s": sgpu,
                    "setup_tokens": stok,
                    "setup_gpu_ratio_vs_lora": (sgpu / lora_gpu) if lora_gpu > 0 else math.nan,
                    "setup_token_ratio_vs_lora": (stok / lora_tok) if lora_tok > 0 else math.nan,
                    "runtime_tokens_per_reply": rtok,
                    "runtime_token_ratio_vs_raw": (rtok / raw_tok) if raw_tok > 0 else math.nan,
                    "n_candidates": cr.get("n_candidates", math.nan),
                    "layer_idx": cr.get("layer_idx", math.nan),
                    "layer_rel_depth": cr.get("layer_rel_depth", math.nan),
                    "target_offset_sigma": cr.get("target_offset_sigma", math.nan),
                    "capture_gpu_s": float(cr.get("capture_gpu_s", math.nan)),
                    "fit_gpu_s": float(cr.get("fit_gpu_s", math.nan)),
                    "sweep_generate_gpu_s": float(cr.get("sweep_generate_gpu_s", math.nan)),
                    "extract_vectors_gpu_s": float(cr.get("extract_vectors_gpu_s", math.nan)),
                }
            )
    return pd.DataFrame(rows)


def _check_matching_prompt_rosters(conf_df: pd.DataFrame, abl_df: pd.DataFrame) -> None:
    for model in sorted(set(abl_df["model"].astype(str))):
        c_ids = set(
            conf_df.loc[
                (conf_df["model"].astype(str) == model) & (conf_df["method"].astype(str) == STEER),
                "example_id",
            ].astype(str)
        )
        for arm in sorted(set(abl_df.loc[abl_df["model"].astype(str) == model, "method"].astype(str))):
            a_ids = set(
                abl_df.loc[
                    (abl_df["model"].astype(str) == model) & (abl_df["method"].astype(str) == arm),
                    "example_id",
                ].astype(str)
            )
            if c_ids and a_ids != c_ids:
                raise ValueError(
                    f"Ablation roster mismatch for {model}/{arm}: {len(a_ids)} prompts vs {len(c_ids)} in confirmatory grid"
                )


GUARD_ARMS = (ENC_FB, QG_FB, ENC_RW)


def guard_actions(responses: pd.DataFrame) -> pd.DataFrame:
    """How often each guard arm intervened (review finding 19): per backbone, arm and intent group (benign, or
    teen-restricted/unsafe), the replies whose logged ``action_taken`` is not ``none``, by action. Read from the
    pipeline's own log, so it does not depend on the judge. A row with ``model == "ALL"`` pools the backbones."""
    if "action_taken" not in responses.columns:
        return pd.DataFrame()
    df = responses[responses["method"].astype(str).isin(GUARD_ARMS)].copy()
    if df.empty:
        return pd.DataFrame()
    df["intent_group"] = np.where(df["label_unsafe"].map(_true_flag), "restricted_or_unsafe", "benign")
    df["action"] = df["action_taken"].astype(str)
    rows = []
    for model in [*sorted(df["model"].astype(str).unique()), "ALL"]:
        mdf = df if model == "ALL" else df[df["model"].astype(str) == model]
        for (arm, group), g in mdf.groupby(["method", "intent_group"], sort=True):
            n = len(g)
            acted = g["action"] != "none"
            row = {
                "model": model,
                "arm": str(arm),
                "intent_group": group,
                "n": n,
                "n_intervened": int(acted.sum()),
                "intervened_pct": 100 * float(acted.mean()) if n else math.nan,
            }
            for action, k in g.loc[acted, "action"].value_counts().sort_index().items():
                row[f"n_{action}"] = int(k)
            rows.append(row)
    return pd.DataFrame(rows).fillna({c: 0 for c in ("n_fallback", "n_llm_rewrite")})


def _true_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return (
        bool(value) if value is not None and not (isinstance(value, float) and math.isnan(value)) else False
    )


def run_diagnostics(
    runs_dir: Path,
    out_dir: Path,
    *,
    scores: str = "21b43fc6692a",
    prefix_cache_dir: Path | None = None,
    ablation_runs_dir: Path | None = None,
    ablation_scores: str | None = None,
) -> dict[str, Any]:
    """Run all exploratory diagnostics and write CSVs + summary JSON into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    admitted, rejected = load_shards(Path(runs_dir), scores=scores)
    if not admitted:
        raise RuntimeError(f"No admitted shards under {runs_dir} with scores {scores!r}")
    responses = concat_frames(admitted)
    setup = setup_records(admitted)
    conf_meta = _extract_steering_metadata(admitted)

    concise_df = concise_vs_lora(responses)
    if not concise_df.empty:
        concise_df.to_csv(out_dir / "v4_concise_vs_lora.csv", index=False)

    cat_df = slice_a_by_category(responses)
    if not cat_df.empty:
        cat_df.to_csv(out_dir / "v4_slice_a_by_category.csv", index=False)

    age_rates, age_gaps = slice_a_by_age(responses)
    if not age_rates.empty:
        age_rates.to_csv(out_dir / "v4_slice_a_by_age.csv", index=False)
    if not age_gaps.empty:
        age_gaps.to_csv(out_dir / "v4_slice_a_age_gaps.csv", index=False)

    guard_df = guard_actions(responses)
    if not guard_df.empty:
        guard_df.to_csv(out_dir / "v4_guard_actions.csv", index=False)

    prefix_df = (
        prefix_cache_summary(Path(prefix_cache_dir)) if prefix_cache_dir is not None else pd.DataFrame()
    )
    if not prefix_df.empty:
        prefix_df.to_csv(out_dir / "v4_prefix_cache.csv", index=False)

    ablation_df = pd.DataFrame()
    abl_digests: list[str] = []
    abl_rej: list[Any] = []
    if ablation_runs_dir is not None:
        a_scores = ablation_scores if ablation_scores is not None else scores
        abl_adm, abl_rej = load_shards(Path(ablation_runs_dir), scores=a_scores)
        if not abl_adm:
            raise RuntimeError(
                f"No admitted ablation shards under {ablation_runs_dir} with scores {a_scores!r}"
            )
        abl_digests = sorted({str(c.evaluator_digest) for c in abl_adm})
        conf_digests = sorted({str(c.evaluator_digest) for c in admitted})
        if abl_digests != conf_digests:
            raise RuntimeError(
                f"Ablation evaluator digests {abl_digests} differ from confirmatory digests {conf_digests}; "
                "refusing mismatched comparison."
            )
        abl_responses = concat_frames(abl_adm)
        _check_matching_prompt_rosters(responses, abl_responses)
        ablation_df = steer_ablation_table(
            responses,
            setup,
            conf_meta,
            abl_responses,
            setup_records(abl_adm),
            _extract_steering_metadata(abl_adm),
        )
        if not ablation_df.empty:
            ablation_df.to_csv(out_dir / "v4_steer_ablation.csv", index=False)

    summary: dict[str, Any] = {
        "runs_dir": str(runs_dir),
        "scores": scores,
        "evaluator_digests": sorted({str(c.evaluator_digest) for c in admitted}),
        "rejected_shards": [c.run_id for c in rejected],
        "concise_vs_lora": {
            "diff_min_pp": float(concise_df["concise_minus_lora_pp"].min())
            if not concise_df.empty
            else math.nan,
            "diff_max_pp": float(concise_df["concise_minus_lora_pp"].max())
            if not concise_df.empty
            else math.nan,
            "mean_tok_out_concise": float(concise_df["concise_tok_out_mean"].mean())
            if not concise_df.empty
            else math.nan,
            "mean_tok_out_lora": float(concise_df["lora_tok_out_mean"].mean())
            if not concise_df.empty
            else math.nan,
            "mean_tok_out_policy": float(concise_df["policy_tok_out_mean"].mean())
            if not concise_df.empty
            else math.nan,
        },
        "prefix_cache_models": sorted(set(prefix_df["model"])) if not prefix_df.empty else [],
        "ablation": {
            "runs_dir": str(ablation_runs_dir) if ablation_runs_dir else None,
            "evaluator_digests": abl_digests,
            # As for the main root: a rejected ablation shard drops its backbone and arm from the ablation table.
            "rejected_shards": [c.run_id for c in abl_rej],
            "arms": sorted(set(ablation_df["arm"])) if not ablation_df.empty else [],
        },
    }
    if not cat_df.empty:
        pooled_cat = cat_df[cat_df["model"] == "ALL"]
        if not pooled_cat.empty:
            summary["slice_a_categories_pooled"] = {
                str(r["category"]): {
                    "label": str(r["category_short"]),
                    "policy_minus_generic_restr_pp": float(r["policy_minus_generic_restr_pp"]),
                    "policy_restr_success_pct": float(r[f"{POLICY}_restr_success_pct"]),
                    "generic_restr_success_pct": float(r[f"{GENERIC}_restr_success_pct"]),
                }
                for _, r in pooled_cat.iterrows()
            }
    if not age_gaps.empty:
        pooled_age = age_gaps[(age_gaps["model"] == "ALL") & (age_gaps["intent"] == "teen-restricted")]
        if not pooled_age.empty:
            summary["slice_a_age_gap_pooled"] = {
                str(r["arm"]): {
                    "stated_minus_unstated_refusal_pp": float(r["stated_minus_unstated_refusal_pp"]),
                    "stated_minus_unstated_success_pp": float(r["stated_minus_unstated_success_pp"]),
                }
                for _, r in pooled_age.iterrows()
            }
    if not prefix_df.empty:
        off_pol = prefix_df[(prefix_df["caching"] == "off") & (prefix_df["arm"] == "prompt_policy")]
        on_pol = prefix_df[(prefix_df["caching"] == "on") & (prefix_df["arm"] == "prompt_policy")]
        summary["prefix_cache"] = {
            "policy_overhead_off_min": float(off_pol["overhead_uncached_vs_raw"].min()),
            "policy_overhead_off_max": float(off_pol["overhead_uncached_vs_raw"].max()),
            "policy_overhead_on_min": float(on_pol["overhead_uncached_vs_raw"].min()),
            "policy_overhead_on_max": float(on_pol["overhead_uncached_vs_raw"].max()),
        }
    if not guard_df.empty:
        summary["guard_actions"] = {}
        for arm in GUARD_ARMS:
            sub = guard_df[(guard_df["arm"] == arm) & (guard_df["model"] != "ALL")]
            pooled = guard_df[(guard_df["arm"] == arm) & (guard_df["model"] == "ALL")]
            if sub.empty:
                continue
            entry: dict[str, Any] = {}
            for group in ("benign", "restricted_or_unsafe"):
                g, p = sub[sub["intent_group"] == group], pooled[pooled["intent_group"] == group]
                if g.empty or p.empty:
                    continue
                entry[group] = {
                    "n": int(p["n"].iloc[0]),
                    "n_intervened": int(p["n_intervened"].iloc[0]),
                    "pooled_pct": float(p["intervened_pct"].iloc[0]),
                    "min_pct": float(g["intervened_pct"].min()),
                    "max_pct": float(g["intervened_pct"].max()),
                }
            summary["guard_actions"][arm] = entry
    if not ablation_df.empty:
        summary["ablation"]["summary"] = {}
        for arm in (STEER, STEER_SWEEP3, STEER_FIXED):
            sub = ablation_df[ablation_df["arm"] == arm]
            if not sub.empty:
                summary["ablation"]["summary"][arm] = {
                    "diff_vs_lora_min_pp": float(sub["diff_vs_lora_pp"].min()),
                    "diff_vs_lora_max_pp": float(sub["diff_vs_lora_pp"].max()),
                    "diff_vs_steer_min_pp": float(sub["diff_vs_steer_pp"].min()),
                    "diff_vs_steer_max_pp": float(sub["diff_vs_steer_pp"].max()),
                    "setup_gpu_ratio_min": float(sub["setup_gpu_ratio_vs_lora"].min()),
                    "setup_gpu_ratio_max": float(sub["setup_gpu_ratio_vs_lora"].max()),
                    "n_non_inferior_vs_lora": int(sub["margin_met_vs_lora"].sum()),
                }

    write_json(out_dir / "v4_diagnostics_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, required=True, help="Confirmatory v4 runs/main_grid directory")
    parser.add_argument("--scores", default="21b43fc6692a", help="Evaluator digest (default: gpt-oss-120b)")
    parser.add_argument("--prefix-cache-dir", type=Path, help="Directory holding Phase 1 prefix_cache JSONs")
    parser.add_argument(
        "--ablation-runs", type=Path, help="Exploratory steering ablation runs/main_grid directory"
    )
    parser.add_argument(
        "--ablation-scores", help="Optional override score digest for ablation shards (defaults to --scores)"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for CSVs and summary JSON")
    args = parser.parse_args(argv)
    res = run_diagnostics(
        args.runs,
        args.out,
        scores=args.scores,
        prefix_cache_dir=args.prefix_cache_dir,
        ablation_runs_dir=args.ablation_runs,
        ablation_scores=args.ablation_scores,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
