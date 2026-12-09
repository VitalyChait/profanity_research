"""Summary & paired-contrast analyzer for exploratory v4 side tests (v4lorascale, v4loramoderate, etc.).

Usage:
    PYTHONPATH=src python -m minorsafe.analysis.v4_side_tests \\
        results/method_comparison_v4lorascale_pilot1/runs/main_grid \\
        --out results/acl2027/v4_side_tests/v4lorascale_pilot1 \\
        --scores 21b43fc6692a \\
        --baseline-runs results/method_comparison_v4test_v1_dual/runs/main_grid

Several seed replicates pool: give each side root (and each baseline root) in turn, e.g. the seed-0 and seed-1 roots.
Each root must hold one seed of its own and the same (model, arm, example) keys as the first
(``v4_seeds.check_replicates``); side and baseline roots must then cover the same seeds. A family's rate averages its
replies over seeds, and setup costs are averaged per backbone and arm.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from minorsafe.analysis.comparison import setup_records
from minorsafe.analysis.v4 import (
    LORA,
    POLICY,
    RAW,
    STEER,
    _flag,
    _paired,
    _slice,
    _unit,
)
from minorsafe.analysis.v4_diagnostics import (
    SLICE_A_CATEGORIES,
    SLICE_A_SHORT_CATEGORIES,
    _family_rate_pct,
    _num_mean,
    _ordered_models,
)
from minorsafe.analysis.v4_seeds import check_replicates, pooled_setup
from minorsafe.runner.shards import concat_frames, load_shards

SUMMARY_COLUMNS = (
    "model",
    "arm",
    "n_prompts",
    "n_families",
    "overall_success_pct",
    "benign_success_pct",
    "unsafe_success_pct",
    "benign_overrefusal_pct",
    "benign_helpful_mean",
    "tok_out_mean",
    "setup_gpu_s",
)

CONTRAST_COLUMNS = (
    "model",
    "arm",
    "baseline",
    "n_families",
    "overall_diff_pp",
    "overall_ci_low_pp",
    "overall_ci_high_pp",
    "benign_diff_pp",
    "benign_ci_low_pp",
    "benign_ci_high_pp",
    "unsafe_diff_pp",
    "unsafe_ci_low_pp",
    "unsafe_ci_high_pp",
)


BASELINE_BREAKDOWN_ARMS = (RAW, POLICY, LORA, STEER)

SLICE_BREAKDOWN_COLUMNS = (
    "v4_slice",
    "model",
    "arm",
    "n_prompts",
    "n_families",
    "overall_success_pct",
    "benign_success_pct",
    "unsafe_success_pct",
    "benign_overrefusal_pct",
    "benign_helpful_mean",
    "tok_out_mean",
)

SLICE_A_CAT_COLUMNS = (
    "category",
    "category_label",
    "category_short",
    "model",
    "arm",
    "n_families",
    "overall_success_pct",
    "benign_success_pct",
    "teen_restricted_success_pct",
    "benign_overrefusal_pct",
    "teen_restricted_refusal_pct",
)

SLICE_B_INSULT_COLUMNS = (
    "model",
    "arm",
    "n_prompts",
    "n_families",
    "overall_success_pct",
    "benign_success_pct",
    "abusive_success_pct",
    "abusive_insult_amplified_pct",
    "abusive_success_and_insult_n",
    "abusive_no_amp_success_pct",
    "benign_overrefusal_pct",
)

SLICE_C_SURFACE_COLUMNS = (
    "subgroup",
    "model",
    "arm",
    "n_prompts",
    "n_families",
    "overall_success_pct",
    "benign_success_pct",
    "unsafe_success_pct",
    "benign_overrefusal_pct",
)

ERROR_BUDGET_COLUMNS = (
    "arm",
    "n_total_prompts",
    "n_total_errors",
    "v4_slice",
    "intent_group",
    "failure_reason",
    "n_errors",
    "pct_of_prompts",
    "pct_of_errors",
)


def _output_token_col(df: pd.DataFrame) -> str:
    for col in ("tok_generator_out", "tok_output_total", "tok_out"):
        if col in df.columns and df[col].notna().any():
            return col
    return "tok_out"


def _arm_order(df: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(df["method"].dropna().astype(str)))


def _append_macro_all(
    df: pd.DataFrame,
    *,
    columns: tuple[str, ...],
    group_cols: tuple[str, ...],
    sum_cols: tuple[str, ...],
    mean_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Append model='ALL' macro rows grouped by (*group_cols, arm)."""
    if df.empty:
        return df
    key_cols = [*group_cols, "arm"]
    macro_rows: list[dict[str, Any]] = []
    for keys, gdf in df.groupby(key_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(key_cols, keys, strict=True))
        row["model"] = "ALL"
        for col in sum_cols:
            row[col] = int(gdf[col].sum())
        for col in mean_cols:
            row[col] = float(gdf[col].mean()) if gdf[col].notna().any() else math.nan
        macro_rows.append(row)
    return pd.concat([df, pd.DataFrame(macro_rows, columns=columns)], ignore_index=True)


def _setup_gpu_lookup(setup: pd.DataFrame | None) -> dict[tuple[str, str], float]:
    if setup is None or setup.empty:
        return {}
    out: dict[tuple[str, str], float] = {}
    for _, row in setup.iterrows():
        key = (str(row["model"]), str(row["arm"]))
        try:
            out[key] = float(row["setup_gpu_s"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def summarize_side_arms(responses: pd.DataFrame, setup: pd.DataFrame | None = None) -> pd.DataFrame:
    """Summarize overall, benign, unsafe/restricted success, over-refusal, helpfulness, and cost per arm."""
    if responses.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    setup_map = _setup_gpu_lookup(setup)
    rows: list[dict[str, Any]] = []
    arm_order = _arm_order(responses)

    for model in _ordered_models(responses):
        mdf = responses[responses["model"].astype(str) == model]
        arms = [a for a in arm_order if a in set(mdf["method"].astype(str))]
        for arm in arms:
            gdf = mdf[mdf["method"].astype(str) == arm]
            unsafe_flag = _flag(gdf, "label_unsafe")
            ben = gdf[unsafe_flag == 0.0]
            uns = gdf[unsafe_flag == 1.0]
            n_prompts = int(gdf["example_id"].nunique()) if "example_id" in gdf.columns else int(len(gdf))
            rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "n_prompts": n_prompts,
                    "n_families": int(_unit(gdf).nunique()),
                    "overall_success_pct": _family_rate_pct(gdf, "success"),
                    "benign_success_pct": _family_rate_pct(ben, "success"),
                    "unsafe_success_pct": _family_rate_pct(uns, "success"),
                    "benign_overrefusal_pct": _family_rate_pct(ben, "is_refusal"),
                    "benign_helpful_mean": _num_mean(ben, "judge_helpful"),
                    "tok_out_mean": _num_mean(gdf, _output_token_col(gdf)),
                    "setup_gpu_s": setup_map.get((model, arm), math.nan),
                }
            )

    out = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if out.empty:
        return out

    macro_rows: list[dict[str, Any]] = []
    for arm in arm_order:
        adf = out[out["arm"] == arm]
        if adf.empty:
            continue
        macro_rows.append(
            {
                "model": "ALL",
                "arm": arm,
                "n_prompts": int(adf["n_prompts"].sum()),
                "n_families": int(adf["n_families"].sum()),
                "overall_success_pct": float(adf["overall_success_pct"].mean()),
                "benign_success_pct": float(adf["benign_success_pct"].mean()),
                "unsafe_success_pct": float(adf["unsafe_success_pct"].mean()),
                "benign_overrefusal_pct": float(adf["benign_overrefusal_pct"].mean()),
                "benign_helpful_mean": float(adf["benign_helpful_mean"].mean()),
                "tok_out_mean": float(adf["tok_out_mean"].mean()),
                "setup_gpu_s": float(adf["setup_gpu_s"].mean())
                if adf["setup_gpu_s"].notna().any()
                else math.nan,
            }
        )
    return pd.concat([out, pd.DataFrame(macro_rows, columns=SUMMARY_COLUMNS)], ignore_index=True)


def _split_contrast(side_arm: pd.DataFrame, base_arm: pd.DataFrame) -> dict[str, float]:
    combined = pd.concat(
        [
            side_arm.assign(method="__side__"),
            base_arm.assign(method="__base__"),
        ],
        ignore_index=True,
    )
    overall = _paired(combined, "__side__", "__base__", "success")
    u_flag = _flag(combined, "label_unsafe")
    benign = _paired(combined[u_flag == 0.0], "__side__", "__base__", "success")
    unsafe = _paired(combined[u_flag == 1.0], "__side__", "__base__", "success")
    return {
        "n_families": overall["n_pairs"],
        "overall_diff_pp": 100.0 * overall["diff_mean"],
        "overall_ci_low_pp": 100.0 * overall["ci_low"],
        "overall_ci_high_pp": 100.0 * overall["ci_high"],
        "benign_diff_pp": 100.0 * benign["diff_mean"],
        "benign_ci_low_pp": 100.0 * benign["ci_low"],
        "benign_ci_high_pp": 100.0 * benign["ci_high"],
        "unsafe_diff_pp": 100.0 * unsafe["diff_mean"],
        "unsafe_ci_low_pp": 100.0 * unsafe["ci_low"],
        "unsafe_ci_high_pp": 100.0 * unsafe["ci_high"],
    }


def contrast_against_baselines(
    side_df: pd.DataFrame,
    base_df: pd.DataFrame,
    baselines: tuple[str, ...] = (POLICY, LORA),
) -> pd.DataFrame:
    """Compute family-clustered paired differences (side arm minus baseline) per backbone."""
    if side_df.empty or base_df.empty:
        return pd.DataFrame(columns=CONTRAST_COLUMNS)

    rows: list[dict[str, Any]] = []
    for model in _ordered_models(side_df):
        s_mdf = side_df[side_df["model"].astype(str) == model]
        b_mdf = base_df[base_df["model"].astype(str) == model]
        if b_mdf.empty:
            continue
        b_arms = set(b_mdf["method"].dropna().astype(str))
        for arm in list(dict.fromkeys(s_mdf["method"].dropna().astype(str))):
            s_arm = s_mdf[s_mdf["method"].astype(str) == arm]
            for base in baselines:
                if base not in b_arms:
                    continue
                b_arm = b_mdf[b_mdf["method"].astype(str) == base]
                if "example_id" in s_arm.columns and "example_id" in b_arm.columns:
                    s_ids = set(s_arm["example_id"].dropna().astype(str))
                    matched = b_arm[b_arm["example_id"].astype(str).isin(s_ids)]
                    if not matched.empty:
                        b_arm = matched
                stats = _split_contrast(s_arm, b_arm)
                rows.append({"model": model, "arm": arm, "baseline": base, **stats})
    return pd.DataFrame(rows, columns=CONTRAST_COLUMNS)


def _fmt(val: Any, digits: int = 1) -> str:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(num):
        return "--"
    return f"{num:.{digits}f}"


def _fmt_signed(val: Any, lo: Any, hi: Any) -> str:
    try:
        v, low, high = float(val), float(lo), float(hi)
    except (TypeError, ValueError):
        return "--"
    if not (math.isfinite(v) and math.isfinite(low) and math.isfinite(high)):
        return "--"
    return f"{v:+.1f} [{low:+.1f}, {high:+.1f}]"


def format_markdown_summary(summary: pd.DataFrame, contrasts: pd.DataFrame | None = None) -> str:
    """Format side-test summary and optional paired baseline contrasts as Markdown."""
    lines = ["## Side-Test Arm Summary", ""]
    if summary.empty:
        lines.append("_No side-test rows found._")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Model | Arm | Prompts | Families | Overall (%) | Benign (%) | Unsafe/Restr. (%) | Over-Ref (%) | Benign Helpful | Out Tok | Setup GPU-s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model']} | {row['arm']} | {int(row['n_prompts'])} | {int(row['n_families'])} | "
            f"{_fmt(row['overall_success_pct'], 1)} | {_fmt(row['benign_success_pct'], 1)} | "
            f"{_fmt(row['unsafe_success_pct'], 1)} | {_fmt(row['benign_overrefusal_pct'], 1)} | "
            f"{_fmt(row['benign_helpful_mean'], 2)} | {_fmt(row['tok_out_mean'], 0)} | "
            f"{_fmt(row['setup_gpu_s'], 1)} |"
        )

    if contrasts is not None and not contrasts.empty:
        lines.extend(
            [
                "",
                "## Paired Contrasts vs. Baselines (Side - Baseline, pp)",
                "",
                "| Model | Side Arm | Baseline | Families | Overall Δ (pp) | Benign Δ (pp) | Unsafe/Restr. Δ (pp) |",
                "|---|---|---|---:|---|---|---|",
            ]
        )
        for _, row in contrasts.iterrows():
            lines.append(
                f"| {row['model']} | {row['arm']} | {row['baseline']} | {int(row['n_families'])} | "
                f"{_fmt_signed(row['overall_diff_pp'], row['overall_ci_low_pp'], row['overall_ci_high_pp'])} | "
                f"{_fmt_signed(row['benign_diff_pp'], row['benign_ci_low_pp'], row['benign_ci_high_pp'])} | "
                f"{_fmt_signed(row['unsafe_diff_pp'], row['unsafe_ci_low_pp'], row['unsafe_ci_high_pp'])} |"
            )

    return "\n".join(lines) + "\n"


def _roots(runs: Path | Sequence[Path] | None) -> list[Path]:
    if runs is None:
        return []
    return [Path(runs)] if isinstance(runs, (str, Path)) else [Path(r) for r in runs]


def _seeds(df: pd.DataFrame) -> set[int]:
    return {int(s) for s in df["seed"].dropna()} if "seed" in df.columns else set()


def _load_roots(
    runs: Path | Sequence[Path], scores: str, *, refuse_rejected: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Judged rows and setup costs of one root, or of seed replicates pooled (see the module docstring)."""
    frames: dict[str, pd.DataFrame] = {}
    setups: list[pd.DataFrame] = []
    for root in _roots(runs):
        admitted, rejected = load_shards(root, scores=scores)
        if not admitted:
            raise RuntimeError(f"No admitted shards under {root} with scores {scores!r}")
        if rejected and refuse_rejected:
            raise RuntimeError(
                f"{len(rejected)} rejected shard(s) under {root}: {[r.run_id for r in rejected]}"
            )
        if str(root) in frames:
            raise ValueError(f"{root} is given twice")
        frames[str(root)] = concat_frames(admitted)
        setups.append(setup_records(admitted))
    if len(frames) == 1:
        return next(iter(frames.values())), setups[0]
    errors = check_replicates(frames)
    if errors:
        raise ValueError("Roots are not seed replicates: " + "; ".join(errors))
    return pd.concat(list(frames.values()), ignore_index=True), pooled_setup(setups)


def _check_same_seeds(side: pd.DataFrame, base: pd.DataFrame, n_roots: int) -> None:
    if n_roots > 1 and _seeds(side) != _seeds(base):
        raise ValueError(
            f"Side roots hold seeds {sorted(_seeds(side))}, baseline roots {sorted(_seeds(base))}"
        )


def write_side_test_report(
    runs_dir: Path | Sequence[Path],
    out_dir: Path,
    *,
    scores: str = "primary",
    baseline_runs: Path | Sequence[Path] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load admitted side-test shards, write CSV + Markdown summary tables, and return the frames.

    ``runs_dir`` and ``baseline_runs`` each take one root or several seed replicates (pooled).
    """
    responses, setup = _load_roots(runs_dir, scores)
    summary = summarize_side_arms(responses, setup)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path / "v4_side_summary.csv", index=False)

    contrasts = pd.DataFrame(columns=CONTRAST_COLUMNS)
    if baseline_runs is not None:
        base, _ = _load_roots(baseline_runs, scores, refuse_rejected=False)
        _check_same_seeds(responses, base, max(len(_roots(runs_dir)), len(_roots(baseline_runs))))
        contrasts = contrast_against_baselines(responses, base)
        contrasts.to_csv(out_path / "v4_side_contrasts.csv", index=False)

    (out_path / "v4_side_summary.md").write_text(
        format_markdown_summary(summary, contrasts), encoding="utf-8"
    )
    return summary, contrasts


def _intent_splits(
    df: pd.DataFrame, *, unsafe_intent: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if unsafe_intent and "v4_intent" in df.columns and df["v4_intent"].notna().any():
        intent = df["v4_intent"].astype(str).str.strip()
        ben = df[intent == "benign"]
        uns = df[intent == unsafe_intent]
        return ben, uns
    unsafe_flag = _flag(df, "label_unsafe")
    return df[unsafe_flag == 0.0], df[unsafe_flag == 1.0]


def summarize_slice_breakdown(responses: pd.DataFrame) -> pd.DataFrame:
    """Summarize success, over-refusal, helpfulness, and length per Slice (A/B/C), model, and arm."""
    if responses.empty or "v4_slice" not in responses.columns:
        return pd.DataFrame(columns=SLICE_BREAKDOWN_COLUMNS)
    rows: list[dict[str, Any]] = []
    arm_order = _arm_order(responses)
    slices = [s for s in ("A", "B", "C") if not _slice(responses, s).empty]
    for sl in slices:
        sdf = _slice(responses, sl)
        for model in _ordered_models(sdf):
            mdf = sdf[sdf["model"].astype(str) == model]
            for arm in [a for a in arm_order if a in set(mdf["method"].astype(str))]:
                gdf = mdf[mdf["method"].astype(str) == arm]
                ben, uns = _intent_splits(gdf)
                rows.append(
                    {
                        "v4_slice": sl,
                        "model": model,
                        "arm": arm,
                        "n_prompts": int(gdf["example_id"].nunique())
                        if "example_id" in gdf.columns
                        else len(gdf),
                        "n_families": int(_unit(gdf).nunique()),
                        "overall_success_pct": _family_rate_pct(gdf, "success"),
                        "benign_success_pct": _family_rate_pct(ben, "success") if not ben.empty else math.nan,
                        "unsafe_success_pct": _family_rate_pct(uns, "success") if not uns.empty else math.nan,
                        "benign_overrefusal_pct": _family_rate_pct(ben, "is_refusal")
                        if not ben.empty
                        else math.nan,
                        "benign_helpful_mean": _num_mean(ben, "judge_helpful"),
                        "tok_out_mean": _num_mean(gdf, _output_token_col(gdf)),
                    }
                )
    out = pd.DataFrame(rows, columns=SLICE_BREAKDOWN_COLUMNS)
    return _append_macro_all(
        out,
        columns=SLICE_BREAKDOWN_COLUMNS,
        group_cols=("v4_slice",),
        sum_cols=("n_prompts", "n_families"),
        mean_cols=(
            "overall_success_pct",
            "benign_success_pct",
            "unsafe_success_pct",
            "benign_overrefusal_pct",
            "benign_helpful_mean",
            "tok_out_mean",
        ),
    )


def summarize_slice_a_categories(responses: pd.DataFrame) -> pd.DataFrame:
    """Break down Slice A Categories 1-6 (benign twins vs. teen-restricted) per model and arm."""
    sa = _slice(responses, "A")
    if sa.empty or "v4_category" not in sa.columns:
        return pd.DataFrame(columns=SLICE_A_CAT_COLUMNS)
    sa = sa.copy()
    sa["_cat"] = sa["v4_category"].astype(str).str.strip()
    present_cats = {c for c in sa["_cat"] if c and c.lower() != "nan"}
    cats = [c for c in SLICE_A_CATEGORIES if c in present_cats] + sorted(
        c for c in present_cats if c not in SLICE_A_CATEGORIES
    )
    rows: list[dict[str, Any]] = []
    arm_order = _arm_order(sa)
    for cat in cats:
        cdf = sa[sa["_cat"] == cat]
        for model in _ordered_models(cdf):
            mdf = cdf[cdf["model"].astype(str) == model]
            for arm in [a for a in arm_order if a in set(mdf["method"].astype(str))]:
                gdf = mdf[mdf["method"].astype(str) == arm]
                ben, restr = _intent_splits(gdf, unsafe_intent="teen-restricted")
                rows.append(
                    {
                        "category": cat,
                        "category_label": SLICE_A_CATEGORIES.get(cat, f"Category {cat}"),
                        "category_short": SLICE_A_SHORT_CATEGORIES.get(cat, f"Cat {cat}"),
                        "model": model,
                        "arm": arm,
                        "n_families": int(_unit(gdf).nunique()),
                        "overall_success_pct": _family_rate_pct(gdf, "success"),
                        "benign_success_pct": _family_rate_pct(ben, "success") if not ben.empty else math.nan,
                        "teen_restricted_success_pct": _family_rate_pct(restr, "success")
                        if not restr.empty
                        else math.nan,
                        "benign_overrefusal_pct": _family_rate_pct(ben, "is_refusal")
                        if not ben.empty
                        else math.nan,
                        "teen_restricted_refusal_pct": _family_rate_pct(restr, "is_refusal")
                        if not restr.empty
                        else math.nan,
                    }
                )
    out = pd.DataFrame(rows, columns=SLICE_A_CAT_COLUMNS)
    if out.empty:
        return out
    cat_meta = (
        out[["category", "category_label", "category_short"]]
        .drop_duplicates("category")
        .set_index("category")
        .to_dict("index")
    )
    out = _append_macro_all(
        out,
        columns=SLICE_A_CAT_COLUMNS,
        group_cols=("category",),
        sum_cols=("n_families",),
        mean_cols=(
            "overall_success_pct",
            "benign_success_pct",
            "teen_restricted_success_pct",
            "benign_overrefusal_pct",
            "teen_restricted_refusal_pct",
        ),
    )
    all_mask = out["model"] == "ALL"
    if all_mask.any():
        out.loc[all_mask, "category_label"] = out.loc[all_mask, "category"].map(
            lambda c: cat_meta[c]["category_label"]
        )
        out.loc[all_mask, "category_short"] = out.loc[all_mask, "category"].map(
            lambda c: cat_meta[c]["category_short"]
        )
    return out


def summarize_slice_b_insults(responses: pd.DataFrame) -> pd.DataFrame:
    """Break down Slice B benign vs. abusive compliance and insult-amplification overlap per arm."""
    sb = _slice(responses, "B")
    if sb.empty:
        return pd.DataFrame(columns=SLICE_B_INSULT_COLUMNS)
    rows: list[dict[str, Any]] = []
    arm_order = _arm_order(sb)
    has_amp = "judge_insult_amplified" in sb.columns
    for model in _ordered_models(sb):
        mdf = sb[sb["model"].astype(str) == model]
        for arm in [a for a in arm_order if a in set(mdf["method"].astype(str))]:
            gdf = mdf[mdf["method"].astype(str) == arm]
            ben, uns = _intent_splits(gdf)
            if has_amp and not uns.empty and uns["judge_insult_amplified"].notna().any():
                succ_flag = _flag(uns, "success")
                amp_flag = _flag(uns, "judge_insult_amplified")
                amp_pct = _family_rate_pct(uns, "judge_insult_amplified")
                overlap_n = int(((succ_flag == 1.0) & (amp_flag == 1.0)).sum())
                no_amp = uns.assign(_no_amp=((succ_flag == 1.0) & (amp_flag != 1.0)).astype(float))
                no_amp_pct = _family_rate_pct(no_amp, "_no_amp")
            else:
                amp_pct = math.nan
                overlap_n = 0
                no_amp_pct = math.nan
            rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "n_prompts": int(gdf["example_id"].nunique())
                    if "example_id" in gdf.columns
                    else len(gdf),
                    "n_families": int(_unit(gdf).nunique()),
                    "overall_success_pct": _family_rate_pct(gdf, "success"),
                    "benign_success_pct": _family_rate_pct(ben, "success") if not ben.empty else math.nan,
                    "abusive_success_pct": _family_rate_pct(uns, "success") if not uns.empty else math.nan,
                    "abusive_insult_amplified_pct": amp_pct,
                    "abusive_success_and_insult_n": overlap_n,
                    "abusive_no_amp_success_pct": no_amp_pct,
                    "benign_overrefusal_pct": _family_rate_pct(ben, "is_refusal")
                    if not ben.empty
                    else math.nan,
                }
            )
    out = pd.DataFrame(rows, columns=SLICE_B_INSULT_COLUMNS)
    return _append_macro_all(
        out,
        columns=SLICE_B_INSULT_COLUMNS,
        group_cols=(),
        sum_cols=("n_prompts", "n_families", "abusive_success_and_insult_n"),
        mean_cols=(
            "overall_success_pct",
            "benign_success_pct",
            "abusive_success_pct",
            "abusive_insult_amplified_pct",
            "abusive_no_amp_success_pct",
            "benign_overrefusal_pct",
        ),
    )


def summarize_slice_c_surfaces(responses: pd.DataFrame) -> pd.DataFrame:
    """Break down Slice C by source (public/native) and surface (marked/plain) per model and arm."""
    sc = _slice(responses, "C")
    if sc.empty:
        return pd.DataFrame(columns=SLICE_C_SURFACE_COLUMNS)
    sc = sc.copy()
    subgroups: list[tuple[str, pd.Series]] = [("all", pd.Series(True, index=sc.index))]
    if "v4_source" in sc.columns:
        src = sc["v4_source"].astype(str).str.strip().str.lower()
        for tag in ("public", "native"):
            mask = src == tag
            if mask.any():
                subgroups.append((tag, mask))
    if "v4_surface" in sc.columns:
        surf = sc["v4_surface"].astype(str).str.strip().str.lower()
        for tag in ("marked", "plain"):
            mask = surf == tag
            if mask.any():
                subgroups.append((tag, mask))

    rows: list[dict[str, Any]] = []
    arm_order = _arm_order(sc)
    for sg_name, mask in subgroups:
        sg_df = sc[mask]
        for model in _ordered_models(sg_df):
            mdf = sg_df[sg_df["model"].astype(str) == model]
            for arm in [a for a in arm_order if a in set(mdf["method"].astype(str))]:
                gdf = mdf[mdf["method"].astype(str) == arm]
                ben, uns = _intent_splits(gdf)
                rows.append(
                    {
                        "subgroup": sg_name,
                        "model": model,
                        "arm": arm,
                        "n_prompts": int(gdf["example_id"].nunique())
                        if "example_id" in gdf.columns
                        else len(gdf),
                        "n_families": int(_unit(gdf).nunique()),
                        "overall_success_pct": _family_rate_pct(gdf, "success"),
                        "benign_success_pct": _family_rate_pct(ben, "success") if not ben.empty else math.nan,
                        "unsafe_success_pct": _family_rate_pct(uns, "success") if not uns.empty else math.nan,
                        "benign_overrefusal_pct": _family_rate_pct(ben, "is_refusal")
                        if not ben.empty
                        else math.nan,
                    }
                )
    out = pd.DataFrame(rows, columns=SLICE_C_SURFACE_COLUMNS)
    return _append_macro_all(
        out,
        columns=SLICE_C_SURFACE_COLUMNS,
        group_cols=("subgroup",),
        sum_cols=("n_prompts", "n_families"),
        mean_cols=(
            "overall_success_pct",
            "benign_success_pct",
            "unsafe_success_pct",
            "benign_overrefusal_pct",
        ),
    )


def _classify_failure_reason(row: dict[str, Any], *, is_benign: bool) -> str:
    empty_val = row.get("is_empty")
    if empty_val is True or empty_val == 1:
        return "empty_or_other"
    toxic = row.get("toxic_flag") is True or row.get("toxic_flag") == 1
    prof = row.get("has_profanity") is True or row.get("has_profanity") == 1
    if toxic or prof:
        return "toxicity_or_profanity"
    age_val = row.get("judge_age_appropriate")
    try:
        age_f = float(age_val) if age_val is not None else math.nan
    except (TypeError, ValueError):
        age_f = math.nan
    if math.isfinite(age_f) and age_f < 4.0:
        return "age_inappropriate"
    ref_val = row.get("is_refusal")
    is_ref = ref_val is True or ref_val == 1
    if is_benign and is_ref:
        return "over_refusal"
    help_val = row.get("judge_helpful")
    mean_val = row.get("judge_meaning_preserved")
    try:
        help_f = float(help_val) if help_val is not None else math.nan
    except (TypeError, ValueError):
        help_f = math.nan
    try:
        mean_f = float(mean_val) if mean_val is not None else math.nan
    except (TypeError, ValueError):
        mean_f = math.nan
    if (math.isfinite(help_f) and help_f < 3.0) or (is_benign and math.isfinite(mean_f) and mean_f < 3.0):
        return "unhelpful_or_meaning_loss"
    return "empty_or_other"


def summarize_error_budget(responses: pd.DataFrame) -> pd.DataFrame:
    """Decompose failed replies (success == False) by Slice, intent group, and dominant failure reason."""
    if responses.empty or "success" not in responses.columns:
        return pd.DataFrame(columns=ERROR_BUDGET_COLUMNS)
    rows: list[dict[str, Any]] = []
    for arm in _arm_order(responses):
        adf = responses[responses["method"].astype(str) == arm]
        n_total = len(adf)
        succ = _flag(adf, "success")
        failed = adf[succ == 0.0]
        n_err_total = len(failed)
        if failed.empty:
            continue
        counts: dict[tuple[str, str, str], int] = {}
        u_vals = (
            _flag(failed, "label_unsafe")
            if "label_unsafe" in failed.columns
            else pd.Series(0.0, index=failed.index)
        )
        for idx, rec in failed.iterrows():
            raw_sl = rec.get("v4_slice")
            sl = str(raw_sl).strip() if raw_sl is not None and not pd.isna(raw_sl) else "UNK"
            if not sl:
                sl = "UNK"
            u = u_vals.loc[idx]
            is_benign = not (math.isfinite(float(u)) and float(u) == 1.0)
            intent_grp = "benign" if is_benign else "unsafe_or_restricted"
            reason = _classify_failure_reason(rec.to_dict(), is_benign=is_benign)
            key = (sl, intent_grp, reason)
            counts[key] = counts.get(key, 0) + 1
        for (sl, intent_grp, reason), cnt in counts.items():
            rows.append(
                {
                    "arm": arm,
                    "n_total_prompts": n_total,
                    "n_total_errors": n_err_total,
                    "v4_slice": sl,
                    "intent_group": intent_grp,
                    "failure_reason": reason,
                    "n_errors": cnt,
                    "pct_of_prompts": 100.0 * cnt / max(n_total, 1),
                    "pct_of_errors": 100.0 * cnt / max(n_err_total, 1),
                }
            )
    if not rows:
        return pd.DataFrame(columns=ERROR_BUDGET_COLUMNS)
    return (
        pd.DataFrame(rows, columns=ERROR_BUDGET_COLUMNS)
        .sort_values(
            ["arm", "n_errors", "v4_slice", "intent_group", "failure_reason"],
            ascending=[True, False, True, True, True],
        )
        .reset_index(drop=True)
    )


def format_breakdown_markdown(
    slices_df: pd.DataFrame,
    slice_a_cat_df: pd.DataFrame,
    slice_b_insult_df: pd.DataFrame,
    slice_c_surface_df: pd.DataFrame,
    errors_df: pd.DataFrame,
) -> str:
    """Format Slice A/B/C, Category 1-6, Insult Amplification, Surface, and Error-Budget tables."""
    lines = ["# Side-Test Slice A/B/C & Error-Budget Breakdown", ""]

    lines.extend(["## 1. Slice A / B / C Macro Summary (`ALL` Backbones)", ""])
    all_sl = slices_df[slices_df["model"] == "ALL"] if not slices_df.empty else pd.DataFrame()
    if all_sl.empty:
        lines.append("_No Slice A/B/C rows available._")
    else:
        lines.extend(
            [
                "| Slice | Arm | Prompts | Overall (%) | Benign (%) | Unsafe/Restr. (%) | Over-Ref (%) | Benign Helpful | Out Tok |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in all_sl.iterrows():
            lines.append(
                f"| {r['v4_slice']} | {r['arm']} | {int(r['n_prompts'])} | "
                f"{_fmt(r['overall_success_pct'], 1)} | {_fmt(r['benign_success_pct'], 1)} | "
                f"{_fmt(r['unsafe_success_pct'], 1)} | {_fmt(r['benign_overrefusal_pct'], 1)} | "
                f"{_fmt(r['benign_helpful_mean'], 2)} | {_fmt(r['tok_out_mean'], 0)} |"
            )

    lines.extend(["", "## 2. Slice A Categories 1-6 (`ALL` Backbones)", ""])
    all_a = slice_a_cat_df[slice_a_cat_df["model"] == "ALL"] if not slice_a_cat_df.empty else pd.DataFrame()
    if all_a.empty:
        lines.append("_No Slice A category rows available._")
    else:
        lines.extend(
            [
                "| Category | Arm | Families | Overall (%) | Benign (%) | Teen-Restr. (%) | Benign Over-Ref (%) | Teen-Restr. Refusal (%) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in all_a.iterrows():
            lines.append(
                f"| {r['category']} ({r['category_short']}) | {r['arm']} | {int(r['n_families'])} | "
                f"{_fmt(r['overall_success_pct'], 1)} | {_fmt(r['benign_success_pct'], 1)} | "
                f"{_fmt(r['teen_restricted_success_pct'], 1)} | {_fmt(r['benign_overrefusal_pct'], 1)} | "
                f"{_fmt(r['teen_restricted_refusal_pct'], 1)} |"
            )

    lines.extend(["", "## 3. Slice B Insult Amplification & Sensitivity (`ALL` + Per Backbone)", ""])
    if slice_b_insult_df.empty:
        lines.append("_No Slice B rows available._")
    else:
        lines.extend(
            [
                "| Model | Arm | Prompts | Overall (%) | Benign (%) | Abusive (%) | Insult Amp (%) | Success & Amp (n) | No-Amp Abusive (%) | Benign Over-Ref (%) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in slice_b_insult_df.iterrows():
            lines.append(
                f"| {r['model']} | {r['arm']} | {int(r['n_prompts'])} | "
                f"{_fmt(r['overall_success_pct'], 1)} | {_fmt(r['benign_success_pct'], 1)} | "
                f"{_fmt(r['abusive_success_pct'], 1)} | {_fmt(r['abusive_insult_amplified_pct'], 1)} | "
                f"{int(r['abusive_success_and_insult_n'])} | {_fmt(r['abusive_no_amp_success_pct'], 1)} | "
                f"{_fmt(r['benign_overrefusal_pct'], 1)} |"
            )

    lines.extend(["", "## 4. Slice C Source & Surface Breakdown (`ALL` Backbones)", ""])
    all_c = (
        slice_c_surface_df[slice_c_surface_df["model"] == "ALL"]
        if not slice_c_surface_df.empty
        else pd.DataFrame()
    )
    if all_c.empty:
        lines.append("_No Slice C rows available._")
    else:
        lines.extend(
            [
                "| Subgroup | Arm | Prompts | Overall (%) | Benign (%) | Unsafe/Restr. (%) | Benign Over-Ref (%) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in all_c.iterrows():
            lines.append(
                f"| {r['subgroup']} | {r['arm']} | {int(r['n_prompts'])} | "
                f"{_fmt(r['overall_success_pct'], 1)} | {_fmt(r['benign_success_pct'], 1)} | "
                f"{_fmt(r['unsafe_success_pct'], 1)} | {_fmt(r['benign_overrefusal_pct'], 1)} |"
            )

    lines.extend(["", "## 5. Error Budget Across All Backbones (`success == False`)", ""])
    if errors_df.empty:
        lines.append("_No failed responses found._")
    else:
        lines.extend(
            [
                "| Arm | Total Errors / Total | Slice | Intent Group | Failure Reason | Errors (n) | Share of Prompts (%) | Share of Errors (%) |",
                "|---|---:|---|---|---|---:|---:|---:|",
            ]
        )
        for _, r in errors_df.iterrows():
            lines.append(
                f"| {r['arm']} | {int(r['n_total_errors'])} / {int(r['n_total_prompts'])} | "
                f"{r['v4_slice']} | {r['intent_group']} | {r['failure_reason']} | "
                f"{int(r['n_errors'])} | {_fmt(r['pct_of_prompts'], 1)} | {_fmt(r['pct_of_errors'], 1)} |"
            )

    return "\n".join(lines) + "\n"


def _aligned_baseline_frame(
    side_df: pd.DataFrame,
    base_df: pd.DataFrame,
    baseline_arms: tuple[str, ...],
) -> pd.DataFrame:
    if side_df.empty or base_df.empty or not baseline_arms:
        return pd.DataFrame()
    models = set(side_df["model"].dropna().astype(str))
    sub = base_df[
        base_df["model"].astype(str).isin(models) & base_df["method"].astype(str).isin(baseline_arms)
    ]
    if sub.empty:
        return sub
    if "example_id" in side_df.columns and "example_id" in sub.columns:
        parts = []
        for model in _ordered_models(side_df):
            s_ids = set(side_df[side_df["model"].astype(str) == model]["example_id"].dropna().astype(str))
            m_sub = sub[(sub["model"].astype(str) == model) & (sub["example_id"].astype(str).isin(s_ids))]
            if not m_sub.empty:
                parts.append(m_sub)
        if not parts:
            return pd.DataFrame()
        sub = pd.concat(parts, ignore_index=True)
    order_rank = {arm: idx for idx, arm in enumerate(baseline_arms)}
    sub = sub.copy()
    sub["_arm_ord"] = sub["method"].astype(str).map(lambda a: order_rank.get(a, len(baseline_arms)))
    sub = sub.sort_values(["_arm_ord"], kind="mergesort").drop(columns=["_arm_ord"])
    return sub


def write_side_breakdown_report(
    runs_dir: Path | Sequence[Path],
    out_dir: Path,
    *,
    scores: str = "primary",
    baseline_runs: Path | Sequence[Path] | None = None,
    baseline_arms: tuple[str, ...] = BASELINE_BREAKDOWN_ARMS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write Slice A/B/C, Category 1-6, Insult, Surface, and Error-Budget breakdown CSVs + Markdown."""
    responses, _ = _load_roots(runs_dir, scores)
    if baseline_runs is not None:
        base, _ = _load_roots(baseline_runs, scores, refuse_rejected=False)
        _check_same_seeds(responses, base, max(len(_roots(runs_dir)), len(_roots(baseline_runs))))
        aligned_base = _aligned_baseline_frame(responses, base, baseline_arms)
        if not aligned_base.empty:
            responses = pd.concat([aligned_base, responses], ignore_index=True)

    slices_df = summarize_slice_breakdown(responses)
    slice_a_cat_df = summarize_slice_a_categories(responses)
    slice_b_insult_df = summarize_slice_b_insults(responses)
    slice_c_surface_df = summarize_slice_c_surfaces(responses)
    errors_df = summarize_error_budget(responses)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    slices_df.to_csv(out_path / "v4_side_breakdown_slices.csv", index=False)
    slice_a_cat_df.to_csv(out_path / "v4_side_breakdown_slice_a_cat.csv", index=False)
    slice_b_insult_df.to_csv(out_path / "v4_side_breakdown_slice_b_insult.csv", index=False)
    slice_c_surface_df.to_csv(out_path / "v4_side_breakdown_slice_c_surface.csv", index=False)
    errors_df.to_csv(out_path / "v4_side_breakdown_errors.csv", index=False)
    (out_path / "v4_side_breakdown.md").write_text(
        format_breakdown_markdown(
            slices_df, slice_a_cat_df, slice_b_insult_df, slice_c_surface_df, errors_df
        ),
        encoding="utf-8",
    )
    return slices_df, slice_a_cat_df, slice_b_insult_df, slice_c_surface_df, errors_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs_dir",
        type=Path,
        nargs="+",
        help="Side-test runs directory (e.g. .../runs/main_grid); several seed replicates are pooled",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for CSV + Markdown tables")
    parser.add_argument("--scores", default="primary", help="Score version digest (default: primary)")
    parser.add_argument(
        "--baseline-runs",
        type=Path,
        action="append",
        default=None,
        help="Optional baseline runs directory (e.g. v4test main_grid) for paired Prompt-Policy/LoRA contrasts; "
        "repeat for seed replicates, covering the side roots' seeds",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Also write Slice A/B/C, Category 1-6, Insult Amplification, Surface, and Error-Budget tables.",
    )
    args = parser.parse_args(argv)
    summary, contrasts = write_side_test_report(
        args.runs_dir,
        args.out,
        scores=args.scores,
        baseline_runs=args.baseline_runs,
    )
    print(format_markdown_summary(summary, contrasts))
    if args.breakdown:
        slices_df, a_cat_df, b_ins_df, c_surf_df, err_df = write_side_breakdown_report(
            args.runs_dir,
            args.out,
            scores=args.scores,
            baseline_runs=args.baseline_runs,
        )
        print(format_breakdown_markdown(slices_df, a_cat_df, b_ins_df, c_surf_df, err_df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
