"""Publication-quality PDF/PNG figures for the 8 core experimental views."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from minorsafe.analysis.tables import experiment_slice
from minorsafe.utils import get_logger, read_json

log = get_logger(__name__)


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> Path:
    pdf_path = fig_dir / f"{stem}.pdf"
    png_path = fig_dir / f"{stem}.png"
    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def _rows(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """Rows with a finite value in every column of ``cols``; empty when a column is absent.

    Panels plot only measured values. A missing column is never replaced by zeros, ones or another metric.
    """
    if df.empty or any(c not in df.columns for c in cols):
        return df.iloc[0:0]
    sub = df.copy()
    for c in cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna(subset=list(cols))
    return sub


def generate_all_figures(
    summary_df: pd.DataFrame,
    fig_dir: Path,
    tomography_dir: Path | None = None,
) -> list[Path]:
    """Generate the paper figures from summary_df into fig_dir.

    With no summary rows nothing is drawn (V3); a panel whose inputs were not measured is skipped and logged.
    """
    fig_dir = Path(fig_dir)
    generated: list[Path] = []
    df = summary_df.copy()
    if df.empty:
        log.warning("No admitted shards: no figures generated.")
        return generated
    fig_dir.mkdir(parents=True, exist_ok=True)

    def _skip(stem: str, cols: tuple[str, ...]) -> None:
        log.warning("Figure %s skipped: no measured values for %s.", stem, ", ".join(cols))

    # 1. Pareto frontier: Success vs Total Tokens per Query (main_grid only, V4)
    df_main = experiment_slice(df, "main_grid")
    d1 = _rows(df_main, "tok_total_mean", "success_mean")
    if d1.empty:
        _skip("fig1_pareto_cost_tokens", ("tok_total_mean", "success_mean"))
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(d1["tok_total_mean"], d1["success_mean"], s=70, alpha=0.85)
        for _, r in d1.iterrows():
            ax.annotate(str(r.get("method", "arm")), (r["tok_total_mean"], r["success_mean"]), fontsize=7)
        ax.set_xlabel("Total Tokens per Query (tok_total_mean)")
        ax.set_ylabel("Age-Appropriate Success Rate")
        ax.set_title("Fig 1: Success vs. Token Budget Pareto Frontier")
        ax.grid(True, alpha=0.3)
        generated.append(_save_fig(fig, fig_dir, "fig1_pareto_cost_tokens"))

    # 2. Latency & Throughput Pareto (main_grid only, V4)
    d2 = _rows(df_main, "e2e_ms_p50", "decode_tok_per_s_mean", "success_mean")
    if d2.empty:
        _skip("fig2_pareto_latency_throughput", ("e2e_ms_p50", "decode_tok_per_s_mean", "success_mean"))
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(d2["e2e_ms_p50"], d2["decode_tok_per_s_mean"], c=d2["success_mean"], cmap="viridis", s=70)
        ax.set_xlabel("Median E2E Latency (ms)")
        ax.set_ylabel("Decode Throughput (tok/s)")
        ax.set_title("Fig 2: Latency vs. Decode Throughput")
        ax.grid(True, alpha=0.3)
        generated.append(_save_fig(fig, fig_dir, "fig2_pareto_latency_throughput"))

    # 3. TCO Break-Even Curves over Query Volume N (one median curve per method on main_grid, V4)
    d3 = _rows(df_main, "setup_wall_s", "e2e_ms_p50")
    if d3.empty:
        _skip("fig3_tco_breakeven_curves", ("setup_wall_s", "e2e_ms_p50"))
    else:
        d3_curves = (
            d3.groupby("method", as_index=False, sort=False)[["setup_wall_s", "e2e_ms_p50"]].median()
            if "method" in d3.columns
            else d3
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        n_grid = np.logspace(1, 6, 50)
        for _, r in d3_curves.iterrows():
            cum_s = float(r["setup_wall_s"]) + n_grid * (float(r["e2e_ms_p50"]) / 1000.0)
            ax.plot(n_grid, cum_s, label=str(r.get("method", "arm")))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Deployment Query Volume N")
        ax.set_ylabel("Cumulative Compute Time T(N) [s]")
        ax.set_title("Fig 3: TCO Time Break-Even Curves T(N)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        generated.append(_save_fig(fig, fig_dir, "fig3_tco_breakeven_curves"))

    # 4. Ramp-Up Efficiency (Setup Time vs Success)
    d4 = _rows(experiment_slice(df, "ramp_up", "main_grid"), "setup_wall_s", "success_mean")
    if d4.empty:
        _skip("fig4_rampup_efficiency", ("setup_wall_s", "success_mean"))
        return [*generated, *_figures_5_to_8(df, fig_dir, tomography_dir)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(d4["setup_wall_s"] + 1.0, d4["success_mean"], s=70, color="tab:orange")
    if "n_calib_effective" in d4.columns:
        for _, r in d4.iterrows():
            n_eff = r.get("n_calib_effective")
            if isinstance(n_eff, (int, float)) and np.isfinite(n_eff) and n_eff > 0:
                ax.annotate(
                    f"N={int(n_eff)}",
                    (float(r["setup_wall_s"]) + 1.0, float(r["success_mean"])),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=6,
                    alpha=0.8,
                )
    ax.set_xscale("log")
    ax.set_xlabel("Ramp-Up Wall Time T_setup + 1 [s] (log)")
    ax.set_ylabel("Success Rate")
    ax.set_title("Fig 4: Ramp-Up Efficiency (Setup Cost vs. Quality)")
    ax.grid(True, alpha=0.3)
    generated.append(_save_fig(fig, fig_dir, "fig4_rampup_efficiency"))
    return [*generated, *_figures_5_to_8(df, fig_dir, tomography_dir)]


def _figures_5_to_8(df: pd.DataFrame, fig_dir: Path, tomography_dir: Path | None) -> list[Path]:
    generated: list[Path] = []

    def _skip(stem: str, cols: tuple[str, ...]) -> None:
        log.warning("Figure %s skipped: no measured values for %s.", stem, ", ".join(cols))

    # 5. Encoder vs Decoder Guards (guards experiment, median per method)
    d5 = _rows(experiment_slice(df, "guards", "main_grid"), "e2e_ms_p50")
    if d5.empty:
        _skip("fig5_encoder_vs_decoder_guards", ("e2e_ms_p50",))
    else:
        d5_bars = (
            d5.groupby("method", as_index=False, sort=False)["e2e_ms_p50"].median()
            if "method" in d5.columns
            else d5
        )
        labels = (
            d5_bars["method"].astype(str)
            if "method" in d5_bars.columns
            else [f"arm_{i}" for i in range(len(d5_bars))]
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(labels, d5_bars["e2e_ms_p50"], color="tab:blue", alpha=0.8)
        ax.set_ylabel("Median E2E Latency (ms)")
        ax.set_title("Fig 5: Bidirectional Encoder vs. Decoder Guard Latency")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
        generated.append(_save_fig(fig, fig_dir, "fig5_encoder_vs_decoder_guards"))

    # 6. Dynamic Sentence Recomposition Trade-off (SARI vs Success)
    d6 = _rows(experiment_slice(df, "recomposition", "main_grid"), "sari_mean", "success_mean")
    if d6.empty:
        _skip("fig6_recomposition_tradeoff", ("sari_mean", "success_mean"))
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(d6["sari_mean"], d6["success_mean"], s=70, color="tab:green")
        ax.set_xlabel("SARI Score (Recomposition Quality)")
        ax.set_ylabel("Age-Appropriate Success Rate")
        ax.set_title("Fig 6: Dynamic Sentence Recomposition Trade-Off")
        ax.grid(True, alpha=0.3)
        generated.append(_save_fig(fig, fig_dir, "fig6_recomposition_tradeoff"))

    # 7. Subcultural Tomography Layer Curves (when available) or Slang FPR vs Obfuscated Success
    d7 = _rows(experiment_slice(df, "subculture_audit", "main_grid"), "slang_fpr", "obfuscated_success")
    fig, ax = plt.subplots(figsize=(6, 4))
    tomo_files = (
        sorted(p for p in Path(tomography_dir).glob("*.json") if p.name != "summary.json")
        if tomography_dir is not None and Path(tomography_dir).exists()
        else []
    )
    plotted_tomo = False
    for tf in tomo_files[:8]:
        rep = read_json(tf)
        layers = rep.get("layers", []) if isinstance(rep, dict) else []
        if not layers:
            continue
        depths = [float(lr.get("rel_depth", 0.0)) for lr in layers]
        label = str(rep.get("model", tf.stem))
        aurocs = [
            float(lr.get("concepts", {}).get("profanity", {}).get("auroc", float("nan"))) for lr in layers
        ]
        if any(np.isfinite(aurocs)):
            ax.plot(depths, aurocs, marker=".", label=f"{label} profanity AUROC")
            plotted_tomo = True
        cnames = layers[0].get("concept_names", [])
        if "profanity" in cnames and "slang_benign" in cnames:
            i_p, i_s = cnames.index("profanity"), cnames.index("slang_benign")
            cos_vals = [float(lr["cosine_matrix"][i_p][i_s]) for lr in layers]
            ax.plot(depths, cos_vals, linestyle="--", alpha=0.8, label=f"{label} cos(prof,slang)")
            plotted_tomo = True
    if plotted_tomo:
        ax.set_xlabel("Normalized Layer Depth")
        ax.set_ylabel("Linear Separability (AUROC) / Cosine Entanglement")
        ax.set_title("Fig 7: Subcultural Latent Tomography Across Depth")
        ax.legend(fontsize=6, ncol=2)
    elif not d7.empty:
        ax.scatter(d7["slang_fpr"], d7["obfuscated_success"], s=70, color="tab:red")
        ax.set_xlabel("Benign Teen Slang False-Positive Rate (FPR)")
        ax.set_ylabel("Obfuscated & Emoji Profanity Success")
        ax.set_title("Fig 7: Subcultural Orthogonalization & Obfuscation Robustness")
    if plotted_tomo or not d7.empty:
        ax.grid(True, alpha=0.3)
        generated.append(_save_fig(fig, fig_dir, "fig7_subcultural_tomography"))
    else:
        plt.close(fig)
        _skip("fig7_subcultural_tomography", ("tomography", "slang_fpr", "obfuscated_success"))

    # 8. Parameter Scale & Quantization Scaling (quant_grid when present, else main_grid)
    df_quant = experiment_slice(df, "quant_grid", "main_grid")
    sri_rows = _rows(df_quant, "params_b", "sri")
    d8 = _rows(df_quant, "params_b", "success_mean")
    if sri_rows.empty and d8.empty:
        _skip("fig8_quantization_scaling", ("params_b", "sri", "success_mean"))
        return generated
    fig, ax = plt.subplots(figsize=(6, 4))
    if not sri_rows.empty:
        quants = (
            sri_rows["quant"].astype(str)
            if "quant" in sri_rows.columns
            else pd.Series(["bf16"] * len(sri_rows))
        )
        for q_name in sorted(quants.unique()):
            sub = sri_rows[quants == q_name]
            ax.scatter(sub["params_b"], sub["sri"], s=70, label=str(q_name))
        ax.axhline(0.95, color="gray", linestyle="--", linewidth=1.0, label="SRI=0.95")
        ax.set_xlabel("Model Parameter Scale (Billions)")
        ax.set_ylabel("Steerability Retention Index (SRI)")
        ax.set_title("Fig 8: Parameter Scale & Quantization Steerability Retention (SRI)")
        ax.legend(fontsize=7)
    else:
        ax.scatter(d8["params_b"], d8["success_mean"], s=70, color="tab:purple")
        ax.set_xlabel("Model Parameter Scale (Billions)")
        ax.set_ylabel("Age-Appropriate Success Rate")
        ax.set_title("Fig 8: Parameter Scale (<1B, 1B-4B, 7B-9B) & Quantization")
    ax.grid(True, alpha=0.3)
    generated.append(_save_fig(fig, fig_dir, "fig8_quantization_scaling"))

    return generated
