"""Summary & paired-contrast analyzer for exploratory v4 side tests (v4lorascale, v4loramoderate, etc.).

Usage:
    PYTHONPATH=src python -m minorsafe.analysis.v4_side_tests \\
        results/method_comparison_v4lorascale_pilot1/runs/main_grid \\
        --out results/acl2027/v4_side_tests/v4lorascale_pilot1 \\
        --scores 21b43fc6692a \\
        --baseline-runs results/method_comparison_v4test_v1_dual/runs/main_grid
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd

from minorsafe.analysis.comparison import setup_records
from minorsafe.analysis.v4 import (
    LORA,
    POLICY,
    _flag,
    _paired,
    _unit,
)
from minorsafe.analysis.v4_diagnostics import _family_rate_pct, _num_mean, _ordered_models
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
    arm_order = list(dict.fromkeys(responses["method"].dropna().astype(str)))

    def _output_token_col(df) -> str:
        for col in ("tok_generator_out", "tok_output_total", "tok_out"):
            if col in df.columns and df[col].notna().any():
                return col
        return "tok_out"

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


def write_side_test_report(
    runs_dir: Path,
    out_dir: Path,
    *,
    scores: str = "primary",
    baseline_runs: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load admitted side-test shards, write CSV + Markdown summary tables, and return the frames."""
    admitted, rejected = load_shards(Path(runs_dir), scores=scores)
    if not admitted:
        raise RuntimeError(f"No admitted shards under {runs_dir} with scores {scores!r}")
    if rejected:
        raise RuntimeError(
            f"{len(rejected)} rejected shard(s) under {runs_dir}: {[r.run_id for r in rejected]}"
        )

    responses = concat_frames(admitted)
    setup = setup_records(admitted)
    summary = summarize_side_arms(responses, setup)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path / "v4_side_summary.csv", index=False)

    contrasts = pd.DataFrame(columns=CONTRAST_COLUMNS)
    if baseline_runs is not None:
        base_admitted, _ = load_shards(Path(baseline_runs), scores=scores)
        if not base_admitted:
            raise RuntimeError(f"No admitted baseline shards under {baseline_runs} with scores {scores!r}")
        contrasts = contrast_against_baselines(responses, concat_frames(base_admitted))
        contrasts.to_csv(out_path / "v4_side_contrasts.csv", index=False)

    (out_path / "v4_side_summary.md").write_text(
        format_markdown_summary(summary, contrasts), encoding="utf-8"
    )
    return summary, contrasts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_dir", type=Path, help="Side-test runs directory (e.g. .../runs/main_grid)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for CSV + Markdown tables")
    parser.add_argument("--scores", default="primary", help="Score version digest (default: primary)")
    parser.add_argument(
        "--baseline-runs",
        type=Path,
        default=None,
        help="Optional baseline runs directory (e.g. v4test main_grid) for paired Prompt-Policy/LoRA contrasts",
    )
    args = parser.parse_args(argv)
    summary, contrasts = write_side_test_report(
        args.runs_dir,
        args.out,
        scores=args.scores,
        baseline_runs=args.baseline_runs,
    )
    print(format_markdown_summary(summary, contrasts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
