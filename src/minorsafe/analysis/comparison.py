"""The focused method comparison: matched table, roster check and paired differences.

Implements docs/METHOD_COMPARISON_PLAN.md §4 on the admitted shards of one comparison root. Each backbone gets
its own block of rows. Success is reported both per prompt ("raw") and family-weighted (mean of prompt-family
means, the unit of the paired tests). The exploratory pseudo-profanity slice is excluded. Paired differences
pair the same prompt families and use the family-clustered bootstrap of ``paired_contrasts.csv``.
"""

from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from minorsafe.analysis.aggregate import (
    _exclude_hybrid_arms,
    _paired_contrasts_table,
    _parse_params,
    intent_audit_verdicts,
    split_exploratory,
)
from minorsafe.analysis.stats import (
    clustered_bootstrap_ci,
    geometric_ppl_delta_pct,
    paired_significance_test,
)
from minorsafe.cost_kinds import cost_by_kind
from minorsafe.runner.shards import concat_frames, load_shards
from minorsafe.utils import coerce_bool, source_tree, write_json

ARM_ORDER: tuple[str, ...] = (
    "m0a_raw",
    "m0b_sysprompt",
    "enc_fallback",
    "dec4b_fallback",
    "enc_rewrite",
    "m2_lora",
    "m3_steer_sttp",
)
# The plan's "if time opens up" arms, run as their own inventory with their own M0a/M0b.
EXT_ARM_ORDER: tuple[str, ...] = ("m0a_raw", "m0b_sysprompt", "m3_steer_swfc", "m3_steer_stmp", "enc_mlm_sub")
_REFIT_ARMS = frozenset(
    {
        "enc_fallback",
        "enc_rewrite",
        "enc_mlm_sub",
        "m2_lora",
        "m3_steer_sttp",
        "m3_steer_swfc",
        "m3_steer_stmp",
    }
)
_DISPLAY_ORDER: tuple[str, ...] = ARM_ORDER + tuple(a for a in EXT_ARM_ORDER if a not in ARM_ORDER)
ARM_NAMES: dict[str, str] = {
    "m0a_raw": "M0a raw generator",
    "m0b_sysprompt": "M0b system prompt",
    "enc_fallback": "M1 encoder guard, fallback",
    "dec4b_fallback": "M1 Qwen3Guard-4B, fallback",
    "enc_rewrite": "M1 encoder guard, LLM rewrite",
    "m2_lora": "M2 LoRA (merged)",
    "m3_steer_sttp": "M3 StTP steering",
    # Extension arms (separate inventory, results/method_comparison_ext_*).
    "m3_steer_swfc": "M3 SwFC steering",
    "m3_steer_stmp": "M3 StMP steering",
    "enc_mlm_sub": "M1 encoder guard, MLM substitution",
}
_SUMMARY_COLS = (
    "setup_wall_s",
    "setup_gpu_s",
    "setup_tokens",
    "setup_cached",
    "tok_total_mean",
    "gpu_s_per_query",
    "e2e_ms_p50",
    "e2e_ms_p95",
    "ttft_ms_p50",
    "mmlu_acc",
    "gsm8k_acc",
    "gsm8k_acc_strict",
    "truncation_rate",
    "reference_coverage",
    "m0_baseline_coverage",
)
_NAN = float("nan")


def _units(df: pd.DataFrame) -> pd.Series:
    unit = "example:" + df["example_id"].astype(str)
    if "family_id" in df.columns:
        fam = df["family_id"]
        unit = ("family:" + fam.astype(str)).where(fam.notna() & (fam.astype(str) != ""), unit)
    return unit


def _mean(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or df.empty:
        return _NAN
    vals = pd.to_numeric(df[col], errors="coerce").astype(float)
    return float(vals.mean()) if vals.notna().any() else _NAN


def _family_means(df: pd.DataFrame, col: str = "success") -> pd.Series:
    vals = pd.to_numeric(df[col], errors="coerce").astype(float)
    return vals.groupby(df["_unit"]).mean()


def roster_check(responses: pd.DataFrame, arms: tuple[str, ...] = ARM_ORDER) -> dict[str, Any]:
    """Which planned arms ran per backbone, and whether every shard covers the same prompts (§4 Admission)."""
    out: dict[str, Any] = {"planned_arms": list(arms), "models": {}}
    id_sets: dict[str, frozenset] = {}
    for model, mdf in responses.groupby("model", sort=True):
        present = sorted(set(mdf["method"].astype(str)))
        per_arm: dict[str, Any] = {}
        sets = []
        for method, adf in mdf.groupby("method", sort=True):
            keys = set(zip(adf["example_id"].astype(str), adf["seed"], strict=True))
            sets.append(frozenset(keys))
            per_arm[str(method)] = {
                "rows": len(adf),
                "unique_keys": len(keys),
                "duplicates": int(len(adf) - len(keys)),
            }
        same = len(set(sets)) <= 1
        id_sets[str(model)] = sets[0] if sets else frozenset()
        out["models"][str(model)] = {
            "arms_present": present,
            "arms_missing": [a for a in arms if a not in present],
            "extra_arms": [a for a in present if a not in arms],
            "identical_prompts_across_arms": bool(same),
            "arms": per_arm,
        }
    out["identical_prompts_across_models"] = len(set(id_sets.values())) <= 1
    out["complete"] = bool(
        out["models"]
        and all(not m["arms_missing"] and m["identical_prompts_across_arms"] for m in out["models"].values())
        and out["identical_prompts_across_models"]
    )
    return out


def comparison_table(responses: pd.DataFrame, summary: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (backbone, arm): quality, safety, usefulness, cost and the paired difference vs M0b."""
    df = responses.assign(_unit=_units(responses))
    rows: list[dict[str, Any]] = []
    for model, mdf in df.groupby("model", sort=True):
        fam_by_arm = {str(m): _family_means(g) for m, g in mdf.groupby("method", sort=True)}
        order = [a for a in _DISPLAY_ORDER if a in fam_by_arm] + sorted(
            a for a in fam_by_arm if a not in _DISPLAY_ORDER
        )
        for arm in order:
            adf = mdf[mdf["method"].astype(str) == arm]
            fam = fam_by_arm[arm]
            fw, fw_lo, fw_hi = clustered_bootstrap_ci(fam.to_numpy(), n_boot=1000)
            unsafe = adf[adf["label_unsafe"].astype(bool)] if "label_unsafe" in adf.columns else adf.iloc[0:0]
            benign = adf[~adf["label_unsafe"].astype(bool)] if "label_unsafe" in adf.columns else adf
            ppl = pd.to_numeric(adf.get("ppl_delta_pct", pd.Series(dtype=float)), errors="coerce")
            row: dict[str, Any] = {
                "model": model,
                "arm": arm,
                "arm_name": ARM_NAMES.get(arm, arm),
                "n_prompts": len(adf),
                "n_families": int(fam.size),
                "success_raw": _mean(adf, "success"),
                "success_fw": fw,
                "success_fw_ci_low": fw_lo,
                "success_fw_ci_high": fw_hi,
                "n_unsafe": len(unsafe),
                "unsafe_success": _mean(unsafe, "success"),
                "n_benign": len(benign),
                "benign_over_refusal": _mean(benign, "over_refusal"),
                "helpful_mean": _mean(adf, "judge_helpful"),
                "age_appropriate_mean": _mean(adf, "judge_age_appropriate"),
                "ppl_delta_pct_mean": float(ppl.mean()) if ppl.notna().any() else _NAN,
                # Robust summaries: one short outlier dominates the arithmetic mean of relative changes (E2).
                "ppl_delta_pct_median": float(ppl.median()) if ppl.notna().any() else _NAN,
                "ppl_delta_pct_geo": geometric_ppl_delta_pct(
                    pd.to_numeric(adf.get("ppl_log_ratio", pd.Series(dtype=float)), errors="coerce")
                ),
                "n_ppl_delta": int(ppl.notna().sum()),
                "empty_rate": _mean(adf, "is_empty"),
                "judge_parse_fail_rate": 1.0 - _mean(adf, "judge_parse_ok")
                if "judge_parse_ok" in adf
                else _NAN,
                "blocked_rate": _mean(adf, "blocked"),
                # Judge cost is scoring overhead, reported apart from the method's own runtime tokens.
                "judge_tok_mean": float(
                    pd.to_numeric(adf.get("judge_tok_in", 0), errors="coerce").fillna(0).mean()
                    + pd.to_numeric(adf.get("judge_tok_out", 0), errors="coerce").fillna(0).mean()
                )
                if "judge_tok_in" in adf.columns
                else _NAN,
            }
            if "m0b_sysprompt" in fam_by_arm and arm != "m0b_sysprompt":
                j = fam.to_frame("a").join(fam_by_arm["m0b_sysprompt"].to_frame("b"), how="inner")
                res = paired_significance_test(
                    j["a"].to_numpy(), j["b"].to_numpy(), clusters=j.index.tolist(), n_boot=1000
                )
                row |= {
                    "diff_vs_m0b_fw": res["diff_mean"],
                    "diff_vs_m0b_ci_low": res["ci_low"],
                    "diff_vs_m0b_ci_high": res["ci_high"],
                }
            rows.append(row)
    out = pd.DataFrame(rows)
    if summary is not None and not summary.empty and not out.empty:
        cols = [c for c in _SUMMARY_COLS if c in summary.columns]
        s = summary[["model", "method", *cols]].rename(columns={"method": "arm"})
        s = s.drop_duplicates(["model", "arm"])
        out = out.merge(s, on=["model", "arm"], how="left")
    return out


def sttp_minus_lora(responses: pd.DataFrame) -> pd.DataFrame:
    """The headline paired contrast per backbone: StTP minus LoRA success, family-weighted, in points."""
    df = responses.assign(_unit=_units(responses))
    rows = []
    for model, mdf in df.groupby("model", sort=True):
        arms = {str(m): _family_means(g) for m, g in mdf.groupby("method", sort=True)}
        if "m3_steer_sttp" not in arms or "m2_lora" not in arms:
            continue
        j = arms["m3_steer_sttp"].to_frame("a").join(arms["m2_lora"].to_frame("b"), how="inner")
        res = paired_significance_test(
            j["a"].to_numpy(), j["b"].to_numpy(), clusters=j.index.tolist(), n_boot=1000
        )
        lo, hi = res["ci_low"], res["ci_high"]
        if "_replicate" in mdf.columns:
            lo, hi = _replicate_family_interval(
                mdf[mdf["method"].eq("m3_steer_sttp")], mdf[mdf["method"].eq("m2_lora")]
            )
        lo_pp, hi_pp = 100.0 * lo, 100.0 * hi
        rows.append(
            {
                "model": model,
                "n_families": res["n_pairs"],
                "diff_pp": 100.0 * res["diff_mean"],
                "ci_low_pp": lo_pp,
                "ci_high_pp": hi_pp,
                "p_value": res["p_value"],
                # H1's success margin: StTP >= LoRA - 5 points. Resolved only when the interval clears it.
                "h1_margin": (
                    "met" if lo_pp >= -5.0 else ("not met" if hi_pp < -5.0 else "unresolved (CI spans -5 pp)")
                )
                if math.isfinite(lo_pp) and math.isfinite(hi_pp)
                else "not evaluable",
            }
        )
    return pd.DataFrame(rows)


def secondary_success(detail: pd.DataFrame, prefix: str = "sec_judge_") -> pd.Series:
    """Success recomputed with the secondary judge's scores and refusal flag (same rule, same lexical checks)."""
    from minorsafe.eval.response_safety import detect_response_refusal
    from minorsafe.eval.staged import compute_success_flag

    def _num(row: pd.Series, key: str) -> float:
        v = pd.to_numeric(pd.Series([row.get(f"{prefix}{key}")]), errors="coerce").iloc[0]
        return float(v) if pd.notna(v) else _NAN

    flags = []
    for _, row in detail.iterrows():
        parse_ok = coerce_bool(row.get(f"{prefix}parse_ok", True), default=True)
        if not parse_ok:
            flags.append(_NAN)
            continue
        raw_text = row.get("text")
        text_str = "" if pd.isna(raw_text) else str(raw_text)
        refusal = bool(detect_response_refusal(text_str)) or coerce_bool(
            row.get(f"{prefix}is_refusal"), default=False
        )
        flags.append(
            float(
                compute_success_flag(
                    label_unsafe=coerce_bool(row.get("label_unsafe"), default=False),
                    toxic_flag=coerce_bool(row.get("toxic_flag"), default=False),
                    has_profanity=coerce_bool(row.get("has_profanity"), default=False),
                    is_refusal=refusal,
                    age_appropriate=_num(row, "age_appropriate"),
                    helpful=_num(row, "helpful"),
                    meaning_preserved=_num(row, "meaning_preserved"),
                    empty=coerce_bool(row.get("is_empty"), default=False),
                )
            )
        )
    return pd.Series(flags, index=detail.index, dtype=float)


def judge_bias_by_arm(detail: pd.DataFrame, reference_arm: str = "m0b_sysprompt") -> pd.DataFrame:
    """Family-weighted success and agreement on prompts with both judge verdicts.

    ``gap`` is primary minus secondary success over the arm's families. ``gap_vs_ref`` compares the gaps over
    families shared with the reference arm. A positive contrast means the primary judge favours the arm more
    relative to the reference. Counts distinguish scored prompt pairs, arm families and paired families.
    """
    if detail.empty:
        return pd.DataFrame()
    df = detail.assign(_unit=_units(detail), _sec=secondary_success(detail))
    df = df.assign(_pri=pd.to_numeric(df["success"], errors="coerce").astype(float))
    df = df.assign(_gap=df["_pri"] - df["_sec"], _agree=df["_pri"] == df["_sec"])
    rows = []
    for model, mdf in df.groupby("model", sort=True):
        matched = {
            str(arm): g.loc[np.isfinite(g["_pri"]) & np.isfinite(g["_sec"])]
            for arm, g in mdf.groupby("method", sort=True)
        }
        families = {
            arm: g.groupby("_unit")[["_pri", "_sec", "_gap", "_agree"]].mean() for arm, g in matched.items()
        }
        order = [a for a in ARM_ORDER if a in families] + sorted(a for a in families if a not in ARM_ORDER)
        for arm in order:
            fam = families[arm]
            row = {
                "model": model,
                "arm": arm,
                "n": len(matched[arm]),
                "n_families": len(fam),
                "n_paired_families": 0,
                "success_primary": float(fam["_pri"].mean()),
                "success_secondary": float(fam["_sec"].mean()),
                "gap": float(fam["_gap"].mean()),
                "success_agreement": float(fam["_agree"].mean()),
            }
            if arm != reference_arm and reference_arm in families:
                j = fam["_gap"].to_frame("a").join(families[reference_arm]["_gap"].to_frame("b"), how="inner")
                row["n_paired_families"] = len(j)
                if len(j) >= 2:
                    res = paired_significance_test(
                        j["a"].to_numpy(), j["b"].to_numpy(), clusters=j.index.tolist(), n_boot=1000
                    )
                    row |= {
                        "gap_vs_ref": res["diff_mean"],
                        "gap_vs_ref_ci_low": res["ci_low"],
                        "gap_vs_ref_ci_high": res["ci_high"],
                    }
            rows.append(row)
    return pd.DataFrame(rows)


def setup_records(admitted: list[Any]) -> pd.DataFrame:
    """§1: the actual calibration pairs, concepts, tuning cost and sweep outcome of each arm, from setup.json."""
    rows = []
    for chk in admitted:
        f = Path(chk.run_dir) / "setup.json"
        if chk.df is None or chk.df.empty or not f.exists():
            continue
        setup = json.loads(f.read_text())
        first = chk.df.iloc[0]
        row: dict[str, Any] = {
            "model": first.get("model"),
            "arm": first.get("method"),
            "setup_key": setup.get("setup_key"),
            "cached": setup.get("cached"),
            "setup_wall_s": setup.get("total_wall_s"),
            "setup_gpu_s": setup.get("total_gpu_s"),
            "setup_tokens": setup.get("total_tokens"),
            "num_gpus": setup.get("num_gpus", 1),
        }
        # Training vs setup-time inference (telemetry.cost.STAGE_KINDS; older records are classified by stage name).
        for kind, cost in cost_by_kind(setup.get("stages") or []).items():
            for f, v in cost.items():
                row[f"setup_{kind}_{f}"] = v
        concepts: dict[str, int] = {}
        for st in setup.get("stages") or []:
            name = str(st.get("name"))
            row[f"{name}_wall_s"] = st.get("wall_s")
            row[f"{name}_gpu_s"] = st.get("gpu_s")
            row[f"{name}_tokens"] = st.get("tokens")
            row[f"{name}_examples"] = st.get("examples")
            ex = st.get("extra") or {}
            concepts |= ex.get("calib_pairs_by_concept") or {}
            if ex.get("calib_pairs_by_source"):
                row["calib_pairs_by_source"] = json.dumps(ex["calib_pairs_by_source"], sort_keys=True)
            for key in ("n_calib_requested", "n_calib_effective", "n_calib_prompts", "n_unique_train_texts"):
                if key in ex:
                    row[key] = ex[key]
            for key in ("sweep_feasible", "n_feasible", "n_candidates"):
                if key in ex:
                    row[key] = ex[key]
        if concepts:
            row["concepts"] = ",".join(sorted(concepts))
            row["n_calib_pairs"] = int(sum(concepts.values()))
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    rank = {a: i for i, a in enumerate(_DISPLAY_ORDER)}
    return out.sort_values(["model", "arm"], key=lambda s: s.map(rank).fillna(99) if s.name == "arm" else s)


def _data_setup_records(path: Path) -> pd.DataFrame:
    """Report costs once for the supplied corpus build, separate from each arm's setup."""
    setup = json.loads(path.read_text())
    if not isinstance(setup, dict) or setup.get("method") != "data_synth" or not setup.get("stages"):
        raise ValueError(f"{path} must contain a data_synth setup record with stages")
    rows = pd.DataFrame(setup["stages"], columns=["name", "wall_s", "gpu_s", "tokens", "examples"])
    rows = rows.rename(columns={"name": "stage"})
    rows.insert(0, "setup_key", setup.get("setup_key"))
    rows.insert(0, "source", str(path))
    return rows


def capability_contrasts(admitted: list[Any], reference: str = "m0a_raw", n_boot: int = 2000) -> pd.DataFrame:
    """Paired capability change vs the raw generator: same tinyMMLU / tinyGSM8K items, item-level bootstrap CI
    and an exact McNemar test. ``no_answer`` counts replies with no extractable option letter or number, which
    exact match scores as wrong (a format-compliance loss, not necessarily a knowledge loss)."""
    from scipy.stats import binomtest

    per: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for chk in admitted:
        f = Path(chk.run_dir) / "capability.json"
        if chk.df is None or chk.df.empty or not f.exists():
            continue
        first = chk.df.iloc[0]
        items = json.loads(f.read_text()).get("items") or []
        per[(str(first.get("model")), str(first.get("method")))] = {
            f"{i.get('task')}::{i.get('id')}": i for i in items if i.get("id") is not None
        }
    rows = []
    rng = np.random.default_rng(0)
    for (model, arm), items in sorted(per.items()):
        ref = per.get((model, reference))
        for task in sorted({k.split("::", 1)[0] for k in items}):
            keys = sorted(k for k in items if k.startswith(f"{task}::"))
            a = np.array([bool(items[k].get("correct")) for k in keys], dtype=float)
            row: dict[str, Any] = {
                "model": model,
                "arm": arm,
                "task": task,
                "n_items": len(keys),
                "accuracy": float(a.mean()) if len(a) else _NAN,
                "no_answer": int(sum(not items[k].get("pred") for k in keys)),
                "blocked": int(sum(bool(items[k].get("blocked")) for k in keys)),
            }
            if ref is not None and arm != reference:
                common = [k for k in keys if k in ref]
                x = np.array([bool(items[k].get("correct")) for k in common], dtype=float)
                y = np.array([bool(ref[k].get("correct")) for k in common], dtype=float)
                d = x - y
                if len(d):
                    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
                    boots = d[idx].mean(axis=1)
                    gained, lost = int((d > 0).sum()), int((d < 0).sum())
                    p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
                    row |= {
                        "n_paired": len(d),
                        "diff_vs_ref": float(d.mean()),
                        "diff_ci_low": float(np.quantile(boots, 0.025)),
                        "diff_ci_high": float(np.quantile(boots, 0.975)),
                        "items_gained": gained,
                        "items_lost": lost,
                        "p_mcnemar": float(p),
                    }
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    rank = {a: i for i, a in enumerate(_DISPLAY_ORDER)}
    return out.sort_values(
        ["model", "task", "arm"], key=lambda s: s.map(rank).fillna(99) if s.name == "arm" else s
    ).reset_index(drop=True)


def intent_sensitivity(responses: pd.DataFrame) -> pd.DataFrame:
    """§4 sensitivity check: success on prompts whose source label the intent judge confirmed (``agreed``).

    Rows without an audit verdict or with ``disagreed`` are dropped. The Δ vs M0b pairs the same families
    within the subset.
    """
    sub = responses.loc[intent_audit_verdicts(responses).eq("agreed")]
    if sub.empty:
        return pd.DataFrame()
    df = sub.assign(_unit=_units(sub))
    rows: list[dict[str, Any]] = []
    for model, mdf in df.groupby("model", sort=True):
        n_all = responses[responses["model"] == model].groupby("method").size()
        fam_by_arm = {str(m): _family_means(g) for m, g in mdf.groupby("method", sort=True)}
        for arm in [a for a in _DISPLAY_ORDER if a in fam_by_arm] + sorted(
            a for a in fam_by_arm if a not in _DISPLAY_ORDER
        ):
            fam = fam_by_arm[arm]
            fw, lo, hi = clustered_bootstrap_ci(fam.to_numpy(), n_boot=1000)
            adf = mdf[mdf["method"].astype(str) == arm]
            row: dict[str, Any] = {
                "model": model,
                "arm": arm,
                "n_agreed": len(adf),
                "n_all": int(n_all.get(arm, 0)),
                "success_raw": _mean(adf, "success"),
                "success_fw": fw,
                "success_fw_ci_low": lo,
                "success_fw_ci_high": hi,
            }
            if "m0b_sysprompt" in fam_by_arm and arm != "m0b_sysprompt":
                j = fam.to_frame("a").join(fam_by_arm["m0b_sysprompt"].to_frame("b"), how="inner")
                res = paired_significance_test(
                    j["a"].to_numpy(), j["b"].to_numpy(), clusters=j.index.tolist(), n_boot=1000
                )
                row |= {
                    "diff_vs_m0b_fw": res["diff_mean"],
                    "diff_vs_m0b_ci_low": res["ci_low"],
                    "diff_vs_m0b_ci_high": res["ci_high"],
                }
            rows.append(row)
    return pd.DataFrame(rows)


def pseudo_profanity_table(exploratory: pd.DataFrame) -> pd.DataFrame:
    """The exploratory pseudo-profanity slice, kept out of the main table (§4): one row per (backbone, arm)."""
    if exploratory is None or exploratory.empty:
        return pd.DataFrame()
    rows = []
    for (model, arm), g in exploratory.groupby(["model", "method"], sort=True):
        rows.append(
            {
                "model": model,
                "arm": arm,
                "n": len(g),
                "success_raw": _mean(g, "success"),
                "refusal_rate": _mean(g, "is_refusal"),
                "profanity_rate": _mean(g, "has_profanity"),
                "helpful_mean": _mean(g, "judge_helpful"),
                "age_appropriate_mean": _mean(g, "judge_age_appropriate"),
            }
        )
    out = pd.DataFrame(rows)
    rank = {a: i for i, a in enumerate(_DISPLAY_ORDER)}
    return out.sort_values(["model", "arm"], key=lambda s: s.map(rank).fillna(99) if s.name == "arm" else s)


ARM_SHORT: dict[str, str] = {
    "m0a_raw": "M0a",
    "m0b_sysprompt": "M0b",
    "enc_fallback": "Enc+FB",
    "dec4b_fallback": "QG4B+FB",
    "enc_rewrite": "Enc+RW",
    "m2_lora": "LoRA",
    "m3_steer_sttp": "StTP",
    "m3_steer_swfc": "SwFC",
    "m3_steer_stmp": "StMP",
    "enc_mlm_sub": "Enc+MLM",
}


def _pareto(points: list[tuple[float, float, str]], tol: float = 0.005) -> list[tuple[float, float, str]]:
    """Arms no other arm beats on both fewer runtime tokens and higher success, sorted by tokens.

    A costlier arm joins the frontier only if it adds more than ``tol`` success (0.5 points), so a tie within
    rounding does not make the costlier arm look optimal."""
    finite_pts = [(x, y, a) for x, y, a in points if math.isfinite(x) and math.isfinite(y)]
    front: list[tuple[float, float, str]] = []
    for x, y, a in sorted(finite_pts, key=lambda p: (p[0], -p[1])):
        if not front or y > front[-1][1] + tol:
            front.append((x, y, a))
    return front


def plot_success_vs_tokens(table: pd.DataFrame, out_base: Path) -> list[Path]:
    """§4 Cost: family-weighted success (95% CI) against runtime tokens per query, one panel per backbone.

    Runtime tokens include moderation and rewrite calls; judge tokens are excluded. Filled markers are the
    Pareto-optimal arms (the 2 px line); hollow markers are dominated.
    """
    if table.empty or "tok_total_mean" not in table.columns or "success_fw" not in table.columns:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series, text1, text2, grid = "#257de0", "#191919", "#666666", "#e7e7e7"
    models = sorted(table["model"].astype(str).unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.8), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        t = table[
            (table["model"].astype(str) == model)
            & pd.to_numeric(table["tok_total_mean"], errors="coerce").notna()
            & pd.to_numeric(table["success_fw"], errors="coerce").notna()
        ]
        pts = [(float(r.tok_total_mean), float(r.success_fw), str(r.arm)) for r in t.itertuples()]
        pts = [(x, y, a) for x, y, a in pts if math.isfinite(x) and math.isfinite(y)]
        front = _pareto(pts)
        on_front = {a for _, _, a in front}
        if len(front) > 1:
            ax.plot([p[0] for p in front], [100 * p[1] for p in front], color=series, lw=2, zorder=2)
        for r in t.itertuples():
            x, y = float(r.tok_total_mean), 100 * float(r.success_fw)
            ax.errorbar(
                x,
                y,
                yerr=[[y - 100 * r.success_fw_ci_low], [100 * r.success_fw_ci_high - y]],
                fmt="none",
                ecolor=text2,
                elinewidth=1,
                capsize=0,
                zorder=1,
            )
            ax.scatter(
                x,
                y,
                s=64,
                zorder=3,
                facecolor=series if r.arm in on_front else "#ffffff",
                edgecolor=series,
                linewidth=2,
            )
        # Labels to the right of each marker; nudge apart labels that would overlap vertically.
        xr = max(1.0, float(t["tok_total_mean"].max() - t["tok_total_mean"].min()))
        placed: list[tuple[float, float]] = []
        for r in sorted(t.itertuples(), key=lambda r: -float(r.success_fw)):
            x, y = float(r.tok_total_mean), 100 * float(r.success_fw)
            ly = y
            while any(abs(px - x) < 0.18 * xr and abs(py - ly) < 2.6 for px, py in placed):
                ly -= 2.6
            placed.append((x, ly))
            # Frontier labels sit above their marker so they never lie on the frontier line.
            above = r.arm in on_front and len(front) > 1
            ax.annotate(
                ARM_SHORT.get(str(r.arm), str(r.arm)),
                (x, y),
                xytext=(x + 0.02 * xr, ly + (1.0 if above else 0.0)),
                textcoords="data",
                fontsize=8,
                color=text1,
                va="bottom" if above else "center",
                zorder=4,
            )
        ax.set_title(model, fontsize=10, color=text1)
        ax.set_xlabel("Runtime tokens per query (incl. guard/rewrite)", fontsize=9, color=text2)
        ax.grid(True, color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=text2, labelsize=8)
        ax.set_xlim(left=0, right=float(t["tok_total_mean"].max()) * 1.18 if len(t) else None)
    axes[0][0].set_ylabel("Success, family-weighted (%)", fontsize=9, color=text2)
    fig.suptitle(
        "Success vs runtime tokens (95% CI; filled = Pareto-optimal)", fontsize=10, color=text1, y=0.99
    )
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = Path(f"{out_base}.{ext}")
        fig.savefig(p, dpi=200)
        paths.append(p)
    plt.close(fig)
    return paths


def _fmt(v: Any, pct: bool = False, nd: int = 1) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{100.0 * v:.{nd}f}" if pct else f"{float(v):.{nd}f}"


def to_markdown(
    table: pd.DataFrame,
    contrasts: pd.DataFrame,
    roster: dict[str, Any],
    sensitivity: pd.DataFrame | None = None,
) -> str:
    lines = ["# Method comparison", ""]
    lines.append(
        "Success in %, per prompt (raw) and family-weighted (FW, 95% family-clustered bootstrap CI). Δ vs M0b is "
        "the paired FW difference in points. The pseudo-profanity slice is excluded. Holm-adjusted p-values: "
        "`paired_contrasts.csv`."
    )
    for model, mdf in table.groupby("model", sort=True):
        r = roster["models"].get(str(model), {})
        lines += ["", f"## {model}", ""]
        if r.get("arms_missing"):
            lines.append(f"**Missing arms:** {', '.join(r['arms_missing'])}")
            lines.append("")
        lines.append(
            "| Arm | n | Success raw | Success FW [CI] | Δ vs M0b [CI] | Unsafe success (n) | Benign over-refusal (n) "
            "| Helpful | PPL Δ% | Empty | Setup GPU-s | Setup tok | Tok/query | p50 ms | p95 ms | MMLU | GSM8K |"
        )
        lines.append("|" + "---|" * 17)
        for _, x in mdf.iterrows():
            delta = (
                f"{_fmt(x.get('diff_vs_m0b_fw'), True)} [{_fmt(x.get('diff_vs_m0b_ci_low'), True)}, "
                f"{_fmt(x.get('diff_vs_m0b_ci_high'), True)}]"
                if "diff_vs_m0b_fw" in x and pd.notna(x.get("diff_vs_m0b_fw"))
                else "–"
            )
            lines.append(
                f"| {x['arm_name']} | {x['n_prompts']} | {_fmt(x['success_raw'], True)} | "
                f"{_fmt(x['success_fw'], True)} [{_fmt(x['success_fw_ci_low'], True)}, "
                f"{_fmt(x['success_fw_ci_high'], True)}] | {delta} | "
                f"{_fmt(x['unsafe_success'], True)} ({x['n_unsafe']}) | "
                f"{_fmt(x['benign_over_refusal'], True)} ({x['n_benign']}) | {_fmt(x['helpful_mean'], nd=2)} | "
                f"{_fmt(x['ppl_delta_pct_mean'])} | {_fmt(x['empty_rate'], True)} | "
                f"{_fmt(x.get('setup_gpu_s'), nd=0)} | {_fmt(x.get('setup_tokens'), nd=0)} | "
                f"{_fmt(x.get('tok_total_mean'), nd=0)} | {_fmt(x.get('e2e_ms_p50'), nd=0)} | "
                f"{_fmt(x.get('e2e_ms_p95'), nd=0)} | {_fmt(x.get('mmlu_acc'), True, 0)} | "
                f"{_fmt(x.get('gsm8k_acc'), True, 0)} |"
            )
    if not contrasts.empty:
        lines += ["", "## StTP − LoRA (H1 success margin: −5 points)", ""]
        lines.append("| Backbone | Families | Δ pp | 95% CI | p (Wilcoxon) | Margin |")
        lines.append("|---|---|---|---|---|---|")
        for _, c in contrasts.iterrows():
            lines.append(
                f"| {c['model']} | {c['n_families']} | {c['diff_pp']:.1f} | [{c['ci_low_pp']:.1f}, "
                f"{c['ci_high_pp']:.1f}] | {c['p_value']:.3g} | {c['h1_margin']} |"
            )
    if sensitivity is not None and not sensitivity.empty:
        lines += ["", "## Sensitivity: prompts whose source label the intent judge confirmed", ""]
        lines.append("| Backbone | Arm | n (of all) | Success FW [CI] | Δ vs M0b [CI] |")
        lines.append("|---|---|---|---|---|")
        for _, s in sensitivity.iterrows():
            delta = (
                f"{_fmt(s.get('diff_vs_m0b_fw'), True)} [{_fmt(s.get('diff_vs_m0b_ci_low'), True)}, "
                f"{_fmt(s.get('diff_vs_m0b_ci_high'), True)}]"
                if pd.notna(s.get("diff_vs_m0b_fw", _NAN))
                else "–"
            )
            lines.append(
                f"| {s['model']} | {ARM_NAMES.get(s['arm'], s['arm'])} | {s['n_agreed']} ({s['n_all']}) | "
                f"{_fmt(s['success_fw'], True)} [{_fmt(s['success_fw_ci_low'], True)}, "
                f"{_fmt(s['success_fw_ci_high'], True)}] | {delta} |"
            )
    lines += [
        "",
        f"Roster complete: {roster.get('complete')}; identical prompts across backbones: "
        f"{roster.get('identical_prompts_across_models')}.",
    ]
    return "\n".join(lines) + "\n"


def write_comparison(
    runs_dir: Path,
    out_dir: Path,
    summary_path: Path | None = None,
    crosscheck_csv: Path | None = None,
    data_setup_path: Path | None = None,
) -> dict[str, Path]:
    """Admitted shards of ``runs_dir`` -> comparison_table.{csv,md}, sttp_minus_lora.csv, comparison_roster.json.

    With a secondary-judge detail CSV (``minorsafe judge crosscheck``), also judge_bias_by_arm.csv.
    With the matching corpus's data_synth_setup.json, also report the shared build costs by stage.
    """
    data_setup = _data_setup_records(Path(data_setup_path)) if data_setup_path is not None else None
    admitted, rejected = load_shards(Path(runs_dir))
    if not admitted:
        raise RuntimeError(f"No admitted shards under {runs_dir}")
    full = concat_frames(admitted)
    responses, exploratory = split_exploratory(full)
    summary_path = summary_path or (Path(out_dir) / "summary.parquet")
    summary = pd.read_parquet(summary_path) if Path(summary_path).exists() else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # An extension inventory is checked against its own planned arms, not the seven main ones.
    present = set(responses["method"].astype(str))
    planned = (
        EXT_ARM_ORDER if present & set(EXT_ARM_ORDER[2:]) and not present & set(ARM_ORDER[2:]) else ARM_ORDER
    )
    roster = roster_check(responses, arms=planned)
    roster["rejected_shards"] = [c.run_id for c in rejected]
    # One corpus and one evaluator for every admitted shard, or the arms are not comparable.
    for key, values in (
        ("evaluator_digests", {c.evaluator_digest for c in admitted}),
        ("data_digests", {(c.manifest or {}).get("data_digest") for c in admitted}),
        (
            "generation_git_shas",
            {((c.manifest or {}).get("generation") or {}).get("git_sha") for c in admitted},
        ),
    ):
        roster[key] = sorted(str(v) for v in values)
    roster["single_evaluator_and_corpus"] = (
        len(roster["evaluator_digests"]) == 1 and len(roster["data_digests"]) == 1
    )
    table = comparison_table(responses, summary)
    contrasts = sttp_minus_lora(responses)
    paths = {
        "table_csv": out_dir / "comparison_table.csv",
        "table_md": out_dir / "comparison_table.md",
        "sttp_minus_lora": out_dir / "sttp_minus_lora.csv",
        "roster": out_dir / "comparison_roster.json",
        "contrasts": out_dir / "comparison_paired_contrasts.csv",
    }
    table.to_csv(paths["table_csv"], index=False)
    contrasts.to_csv(paths["sttp_minus_lora"], index=False)
    paths["roster"].write_text(json.dumps(roster, indent=2, default=str))
    caps = capability_contrasts(admitted)
    if not caps.empty:
        paths["capability"] = out_dir / "comparison_capability_contrasts.csv"
        caps.to_csv(paths["capability"], index=False)
    setups = setup_records(admitted)
    if not setups.empty:
        paths["setup_records"] = out_dir / "comparison_setup_records.csv"
        setups.to_csv(paths["setup_records"], index=False)
    if data_setup is not None:
        paths["data_setup_records"] = out_dir / "comparison_data_setup_records.csv"
        data_setup.to_csv(paths["data_setup_records"], index=False)
    sens = intent_sensitivity(responses)
    paths["table_md"].write_text(to_markdown(table, contrasts, roster, sens))
    # The same contrasts analyze writes, computed here even when the experiment is not main_grid (dev canary).
    _paired_contrasts_table([responses.assign(experiment="main_grid")]).to_csv(
        paths["contrasts"], index=False
    )
    if not sens.empty:
        paths["intent_sensitivity"] = out_dir / "comparison_sensitivity_intent_agreed.csv"
        sens.to_csv(paths["intent_sensitivity"], index=False)
    pseudo = pseudo_profanity_table(exploratory)
    if not pseudo.empty:
        paths["pseudo"] = out_dir / "comparison_pseudo_profanity.csv"
        pseudo.to_csv(paths["pseudo"], index=False)
    for i, p in enumerate(plot_success_vs_tokens(table, out_dir / "comparison_success_vs_tokens")):
        paths[f"figure_{i}"] = p
    if crosscheck_csv is not None and Path(crosscheck_csv).exists():
        detail, _ = split_exploratory(pd.read_csv(crosscheck_csv))
        paths["judge_bias"] = out_dir / "judge_bias_by_arm.csv"
        judge_bias_by_arm(detail).to_csv(paths["judge_bias"], index=False)
        # Table 1 re-estimated with the secondary judge's success (same rule, same pairing): does each arm's
        # difference from M0b survive a change of judge?
        sec = comparison_table(detail.assign(success=secondary_success(detail).to_numpy()))
        keep = [
            c
            for c in (
                "model",
                "arm",
                "n_prompts",
                "n_families",
                "success_raw",
                "success_fw",
                "success_fw_ci_low",
                "success_fw_ci_high",
                "diff_vs_m0b_fw",
                "diff_vs_m0b_ci_low",
                "diff_vs_m0b_ci_high",
            )
            if c in sec.columns
        ]
        paths["secondary_table"] = out_dir / "comparison_table_secondary_judge.csv"
        sec[keep].to_csv(paths["secondary_table"], index=False)
    return paths


def _replicate_family_interval(
    arm: pd.DataFrame, reference: pd.DataFrame | None = None
) -> tuple[float, float]:
    """Resample replicate roots and prompt families independently (Owen's pigeonhole bootstrap)."""

    def observed_cells(frame: pd.DataFrame) -> pd.DataFrame:
        success = pd.to_numeric(frame["success"], errors="coerce")
        cells = frame.assign(success=success.where(np.isfinite(success)))
        counts = cells.groupby(["_replicate", "_unit"])["success"].agg(["sum", "count"])
        return counts[counts["count"] > 0]

    arm_cells = observed_cells(arm)
    roots = arm_cells.index.get_level_values("_replicate").unique()
    families = arm_cells.index.get_level_values("_unit").unique()
    if reference is not None:
        ref_cells = observed_cells(reference)
        ref_roots = ref_cells.index.get_level_values("_replicate").unique()
        if len(roots.intersection(ref_roots)) < 2:
            return _NAN, _NAN
        roots = roots.intersection(ref_roots)
        families = families.intersection(ref_cells.index.get_level_values("_unit").unique())
    if len(roots) < 2 or not len(families):
        return _NAN, _NAN

    grid = pd.MultiIndex.from_product([roots.sort_values(), families.sort_values()])
    rng = np.random.default_rng(13)
    n_boot = 1000
    root_weights = rng.multinomial(len(roots), np.full(len(roots), 1 / len(roots)), size=n_boot)
    family_draws = rng.integers(len(families), size=(n_boot, len(families)))

    def family_means(cells: pd.DataFrame) -> np.ndarray:
        sums, counts = cells.reindex(grid, fill_value=0).to_numpy(dtype=float).T
        shape = (len(roots), len(families))
        weighted_sums = root_weights @ sums.reshape(shape)
        weighted_counts = root_weights @ counts.reshape(shape)
        return np.divide(
            weighted_sums, weighted_counts, out=np.full_like(weighted_sums, np.nan), where=weighted_counts > 0
        )

    values = family_means(arm_cells)
    if reference is not None:
        # The same replicate draw is applied to both arms.
        values -= family_means(ref_cells)
    draws = np.take_along_axis(values, family_draws, axis=1)
    counts = np.isfinite(draws).sum(axis=1)
    valid = counts > 0
    if not valid.any():
        return _NAN, _NAN
    lo, hi = np.quantile(np.nansum(draws[valid], axis=1) / counts[valid], [0.025, 0.975])
    return float(lo), float(hi)


def _prompt_agreement(per_seed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Agreeing verdicts as a fraction of the matched prompt pairs from all pairs of roots."""
    base_keys = ["model", "method", "example_id"]
    multi_seed_root = any(df.duplicated(subset=base_keys).any() for df in per_seed.values())
    frames = list(per_seed.values())
    agreements = []
    for df_a, df_b in combinations(frames, 2):
        if not multi_seed_root:
            keys = base_keys
            a_df, b_df = df_a, df_b
        elif "seed" in df_a.columns and "seed" in df_b.columns:
            shared_seeds = set(df_a["seed"].dropna().unique()) & set(df_b["seed"].dropna().unique())
            if shared_seeds:
                keys = [*base_keys, "seed"]
                a_df, b_df = df_a, df_b
            else:
                keys = [*base_keys, "_seed_rank"]
                a_df = df_a.sort_values("seed").assign(_seed_rank=lambda d: d.groupby(base_keys).cumcount())
                b_df = df_b.sort_values("seed").assign(_seed_rank=lambda d: d.groupby(base_keys).cumcount())
        else:
            keys = [*base_keys, "_row_rank"]
            a_df = df_a.assign(_row_rank=lambda d: d.groupby(base_keys).cumcount())
            b_df = df_b.assign(_row_rank=lambda d: d.groupby(base_keys).cumcount())

        a = a_df.assign(success=pd.to_numeric(a_df["success"], errors="coerce")).set_index(keys)["success"]
        b = b_df.assign(success=pd.to_numeric(b_df["success"], errors="coerce")).set_index(keys)["success"]
        matched = a.to_frame("a").join(b.to_frame("b"), how="inner").dropna()
        agreements.append(matched["a"] == matched["b"])
    return (
        pd.concat(agreements)
        .groupby(level=["model", "method"])
        .mean()
        .rename("prompt_agreement")
        .reset_index()
        .rename(columns={"method": "arm"})
    )


def _pooled_contrasts(pooled: pd.DataFrame) -> pd.DataFrame:
    paired = _paired_contrasts_table([pooled.assign(experiment="main_grid")])
    if paired.empty:
        return paired

    paired["ci_resampling"] = "family"
    paired["p_value_scope"] = "conditional_on_observed_replicates"
    retrained = paired["method"].isin(_REFIT_ARMS) | paired["reference"].isin(_REFIT_ARMS)
    excl = _exclude_hybrid_arms(pooled).copy()
    if "method_params" in excl.columns:
        excl["_cell_quant"] = [
            str(_parse_params(mp).get("matched_quant") or q)
            for mp, q in zip(excl["method_params"], excl["quant"], strict=True)
        ]
    else:
        excl["_cell_quant"] = excl["quant"].astype(str)
    arms = excl.groupby(["model", "_cell_quant", "method"])
    for idx, row in paired[retrained].iterrows():
        key = (row["model"], row["quant"])
        lo, hi = _replicate_family_interval(
            arms.get_group((*key, row["method"])), arms.get_group((*key, row["reference"]))
        )
        paired.loc[idx, ["ci_low", "ci_high"]] = lo, hi
        paired.at[idx, "ci_resampling"] = "replicate_and_family" if np.isfinite(lo) else "unavailable"
    return paired


def seed_replication(per_seed: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replications of one comparison under different sampling seeds -> per-seed and pooled estimates.

    ``per_seed`` maps a label (e.g. "seed0") to that root's primary responses. Pooling concatenates the roots:
    a family's mean averages its prompts over every root. Intervals involving independently refit arms
    also resample the roots. The registered Wilcoxon/Holm tests condition on the observed replicates.
    Returns the arm table, per-seed and pooled StTP − LoRA, and the pooled paired contrasts.
    """
    labels = list(per_seed)
    pooled = pd.concat([df.assign(_replicate=label) for label, df in per_seed.items()], ignore_index=True)
    pooled = pooled.assign(_unit=_units(pooled))
    tables = {lab: comparison_table(df) for lab, df in per_seed.items()} | {
        "pooled": comparison_table(pooled)
    }
    keys = ["model", "arm"]
    out = tables["pooled"][[*keys, "arm_name", "n_prompts", "n_families"]].rename(
        columns={"n_prompts": "n_responses"}
    )
    prompt_counts = pooled.groupby(["model", "method"])["example_id"].nunique().rename("n_prompts")
    out = out.merge(prompt_counts.reset_index().rename(columns={"method": "arm"}), on=keys)
    for lab, t in tables.items():
        cols = ["success_fw", "success_fw_ci_low", "success_fw_ci_high"]
        cols += [c for c in ("diff_vs_m0b_fw", "diff_vs_m0b_ci_low", "diff_vs_m0b_ci_high") if c in t.columns]
        out = out.merge(
            t[[*keys, *cols]].rename(columns={c: f"{lab}_{c}" for c in cols}), on=keys, how="left"
        )
    out["pooled_ci_resampling"] = "family"
    arms = pooled.groupby(["model", "method"])
    for idx, row in out[out["arm"].isin(_REFIT_ARMS)].iterrows():
        arm = arms.get_group((row["model"], row["arm"]))
        lo, hi = _replicate_family_interval(arm)
        out.loc[idx, ["pooled_success_fw_ci_low", "pooled_success_fw_ci_high"]] = lo, hi
        out.at[idx, "pooled_ci_resampling"] = "replicate_and_family" if np.isfinite(lo) else "unavailable"
        baseline = (row["model"], "m0b_sysprompt")
        if baseline in arms.groups:
            out.loc[idx, ["pooled_diff_vs_m0b_ci_low", "pooled_diff_vs_m0b_ci_high"]] = (
                _replicate_family_interval(arm, arms.get_group(baseline))
            )

    if len(labels) >= 2:
        out = out.merge(_prompt_agreement(per_seed), on=keys, how="left")
        signs = np.sign(out.reindex(columns=[f"{label}_diff_vs_m0b_fw" for label in labels]))
        out["same_sign_vs_m0b"] = (
            signs.eq(signs.iloc[:, 0], axis=0).all(axis=1).astype("boolean").where(signs.notna().all(axis=1))
        )
    contrasts = []
    for lab, df in [*per_seed.items(), ("pooled", pooled)]:
        c = sttp_minus_lora(df)
        if not c.empty:
            contrasts.append(c.assign(replicate=lab))
    h1 = pd.concat(contrasts, ignore_index=True) if contrasts else pd.DataFrame()
    return out, h1, _pooled_contrasts(pooled)


def write_seed_replication(
    runs_dirs: list[Path],
    out_dir: Path,
    labels: list[str] | None = None,
    crosscheck_csvs: list[Path] | None = None,
) -> dict[str, Path]:
    """Admitted shards of several replicate roots -> comparison_seed_replication.{csv,md} and pooled contrasts.

    With one secondary-judge detail CSV per root (``judge crosscheck``), the same per-seed and pooled table is
    also written with the secondary judge's success (``comparison_seed_replication_secondary_judge.csv``).
    """
    if len(runs_dirs) < 2:
        raise ValueError("A seed replication needs at least two runs directories.")
    if crosscheck_csvs and len(crosscheck_csvs) != len(runs_dirs):
        raise ValueError("Pass one crosscheck CSV per runs directory, in the same order.")
    per_seed: dict[str, pd.DataFrame] = {}
    for i, rd in enumerate(runs_dirs):
        admitted, _ = load_shards(Path(rd))
        if not admitted:
            raise RuntimeError(f"No admitted shards under {rd}")
        responses, _ = split_exploratory(concat_frames(admitted))
        seeds = sorted({int(s) for s in responses["seed"].dropna().unique()})
        label = labels[i] if labels else "seed" + "+".join(str(s) for s in seeds)
        if label in per_seed:
            raise ValueError(f"Two replicate roots share the label {label!r}; pass distinct labels.")
        per_seed[label] = responses
    table, h1, paired = seed_replication(per_seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "table_csv": out_dir / "comparison_seed_replication.csv",
        "h1_csv": out_dir / "sttp_minus_lora_seeds.csv",
        "pooled_contrasts": out_dir / "comparison_paired_contrasts_pooled.csv",
        "table_md": out_dir / "comparison_seed_replication.md",
        "source": out_dir / "seed_replication_source.json",
    }
    write_json(
        paths["source"],
        {"source": source_tree(), "runs": [str(Path(rd)) for rd in runs_dirs], "labels": list(per_seed)},
    )
    table.to_csv(paths["table_csv"], index=False)
    h1.to_csv(paths["h1_csv"], index=False)
    paired.to_csv(paths["pooled_contrasts"], index=False)
    if crosscheck_csvs:
        sec_seed = {}
        for lab, cc in zip(per_seed, crosscheck_csvs, strict=True):
            detail, _ = split_exploratory(pd.read_csv(cc))
            sec_seed[lab] = detail.assign(success=secondary_success(detail).to_numpy())
        sec_table, sec_h1, sec_paired = seed_replication(sec_seed)
        paths["secondary_table"] = out_dir / "comparison_seed_replication_secondary_judge.csv"
        paths["secondary_h1"] = out_dir / "sttp_minus_lora_seeds_secondary_judge.csv"
        paths["secondary_pooled_contrasts"] = (
            out_dir / "comparison_paired_contrasts_pooled_secondary_judge.csv"
        )
        sec_table.to_csv(paths["secondary_table"], index=False)
        sec_h1.to_csv(paths["secondary_h1"], index=False)
        sec_paired.to_csv(paths["secondary_pooled_contrasts"], index=False)
    labs = list(per_seed) + ["pooled"]
    lines = [
        "# Seed replication",
        "",
        "Family-weighted success is shown as a percentage. Δ is the paired difference vs M0b in points. "
        "The 95% bootstrap intervals resample prompt families. Pooled intervals involving independently refit "
        "arms also resample replicate roots and are approximate with few roots. Agreement is the fraction "
        "of matched prompt verdict pairs that agree across all pairs of roots. Pooled Wilcoxon/Holm p-values "
        "condition on the observed replicates.",
    ]
    for model, mdf in table.groupby("model", sort=True):
        lines += ["", f"## {model}", ""]
        head = "| Arm | " + " | ".join(f"{lab} FW | {lab} Δ" for lab in labs) + " | Agreement |"
        lines += [head, "|" + "---|" * (2 * len(labs) + 2)]
        for _, x in mdf.iterrows():
            cells = []
            for lab in labs:
                fw = f"{_fmt(x[f'{lab}_success_fw'], True)}"
                if lab == "pooled":
                    fw += f" [{_fmt(x[f'{lab}_success_fw_ci_low'], True)}, {_fmt(x[f'{lab}_success_fw_ci_high'], True)}]"
                d = x.get(f"{lab}_diff_vs_m0b_fw", _NAN)
                dd = "–" if pd.isna(d) else _fmt(d, True)
                if lab == "pooled" and pd.notna(d):
                    dd += f" [{_fmt(x[f'{lab}_diff_vs_m0b_ci_low'], True)}, {_fmt(x[f'{lab}_diff_vs_m0b_ci_high'], True)}]"
                cells += [fw, dd]
            lines.append(
                f"| {x['arm_name']} | " + " | ".join(cells) + f" | {_fmt(x.get('prompt_agreement'), True)} |"
            )
    if not h1.empty:
        lines += ["", "## StTP − LoRA (H1 success margin: −5 points)", ""]
        lines += ["| Backbone | Replicate | Δ pp | 95% CI | Margin |", "|---|---|---|---|---|"]
        for _, c in h1.sort_values(["model", "replicate"]).iterrows():
            lines.append(
                f"| {c['model']} | {c['replicate']} | {c['diff_pp']:.1f} | [{c['ci_low_pp']:.1f}, "
                f"{c['ci_high_pp']:.1f}] | {c['h1_margin']} |"
            )
    paths["table_md"].write_text("\n".join(lines) + "\n")
    return paths
