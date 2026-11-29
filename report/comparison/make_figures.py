"""Figures for the comparison paper, regenerated from the archived analysis CSVs.

Usage: .venv/bin/python report/comparison/make_figures.py

Reads every seed root that exists (results/method_comparison_test_v2, ..._v2s1, ..._v2s2) and the pooled
seed analysis (results/method_comparison_seeds_v3/analysis if present, else ..._seeds_v2/analysis). Writes PDFs
to report/comparison/figures/ and prints the pooled numbers each figure shows.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
SEED_ROOTS = [REPO / "results" / f"method_comparison_test_{tag}" for tag in ("v2", "v2s1", "v2s2")]
POOLED_DIRS = [REPO / "results" / f"method_comparison_seeds_{v}" / "analysis" for v in ("v3", "v2")]

ARMS = [
    "m0a_raw",
    "m0b_sysprompt",
    "enc_fallback",
    "dec4b_fallback",
    "enc_rewrite",
    "m2_lora",
    "m3_steer_sttp",
]
LABEL = {
    "m0a_raw": "M0a raw",
    "m0b_sysprompt": "M0b prompt",
    "enc_fallback": "Enc+FB",
    "dec4b_fallback": "QG4B+FB",
    "enc_rewrite": "Enc+RW",
    "m2_lora": "LoRA",
    "m3_steer_sttp": "StTP",
}
MODELS = [("llama32_1b", "Llama-3.2-1B"), ("qwen25_15b", "Qwen2.5-1.5B")]
# Categorical slots 1-2 of the validated reference palette (two series pass every all-pairs check).
COLOR = {"llama32_1b": "#257de0", "qwen25_15b": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def _save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=220)


def seed_tables() -> pd.DataFrame:
    """Per-seed comparison tables stacked, one row per (seed root, model, arm)."""
    frames = []
    for root in SEED_ROOTS:
        csv = root / "analysis" / "comparison_table.csv"
        if csv.exists():
            frames.append(pd.read_csv(csv).assign(root=root.name))
    if not frames:
        raise SystemExit("No comparison_table.csv under results/method_comparison_test_v2*")
    return pd.concat(frames, ignore_index=True)


def pooled_table() -> tuple[pd.DataFrame, Path]:
    for d in POOLED_DIRS:
        csv = d / "comparison_seed_replication.csv"
        if csv.exists():
            return pd.read_csv(csv), d
    raise SystemExit("No pooled seed analysis found")


def fig_contrasts(pooled: pd.DataFrame, n_seeds: int) -> None:
    """Forest plot: pooled family-weighted success difference from M0b, per arm and backbone."""
    arms = [a for a in ARMS if a != "m0b_sysprompt"]
    fig, ax = plt.subplots(figsize=(3.35, 2.6), layout="constrained")
    offsets = {"llama32_1b": -0.17, "qwen25_15b": 0.17}
    for model, name in MODELS:
        d = pooled[pooled["model"] == model].set_index("arm")
        for i, arm in enumerate(arms):
            r = d.loc[arm]
            y = i + offsets[model]
            mid, lo, hi = (
                100 * r[c]
                for c in ("pooled_diff_vs_m0b_fw", "pooled_diff_vs_m0b_ci_low", "pooled_diff_vs_m0b_ci_high")
            )
            ax.plot([lo, hi], [y, y], color=COLOR[model], lw=1.4, solid_capstyle="round")
            ax.plot(
                mid, y, "o", ms=4.6, color=COLOR[model], mec="white", mew=0.8, label=name if i == 0 else None
            )
    ax.axvline(0, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_yticks(range(len(arms)), [LABEL[a] for a in arms], color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Difference from M0b prompt (success points)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0, borderaxespad=0.1)
    _save(fig, "contrasts_vs_m0b")
    plt.close(fig)


def _label_points(ax, xs, ys, labels, nudges):
    for x, y, lab in zip(xs, ys, labels, strict=True):
        dx, dy, ha = nudges.get(lab, (4, 3, "left"))
        ax.annotate(
            lab,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            color=INK,
            fontsize=6.8,
        )


def fig_tradeoff(means: pd.DataFrame, n_seeds: int) -> None:
    """Benign over-refusal (x) against unsafe-prompt success (y): the arms differ almost only along x."""
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True, layout="constrained")
    nudges = {
        "M0b prompt": (4, -5, "left"),
        "LoRA": (4, 5, "left"),
        "M0a raw": (4, -4, "left"),
        "StTP": (-4, 5, "right"),
        "Enc+RW": (4, 2, "left"),
    }
    for ax, (model, name) in zip(axes, MODELS, strict=True):
        d = means[means["model"] == model].set_index("arm").loc[ARMS]
        x, y = 100 * d["benign_over_refusal"], 100 * d["unsafe_success"]
        ax.scatter(x, y, s=26, color=COLOR[model], edgecolor="white", linewidth=0.8, zorder=3)
        _label_points(ax, x, y, [LABEL[a] for a in ARMS], nudges)
        ax.set_title(name, loc="left", color=INK, fontsize=8)
        ax.set_xlabel("Benign prompts refused (%)")
        ax.set_xlim(-3, 80)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Unsafe prompts handled (%)")
    axes[0].set_ylim(84, 101)
    _save(fig, "safety_vs_overrefusal")
    plt.close(fig)


def fig_cost(means: pd.DataFrame, n_seeds: int) -> None:
    """Family-weighted success against runtime tokens per query, per backbone."""
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True, layout="constrained")
    nudges = {
        "M0b prompt": (4, 5, "left"),
        "M0a raw": (4, -5, "left"),
        "StTP": (-4, -5, "right"),
        "Enc+RW": (4, 4, "left"),
    }
    for ax, (model, name) in zip(axes, MODELS, strict=True):
        d = means[means["model"] == model].set_index("arm").loc[ARMS]
        x, y = d["tok_total_mean"], 100 * d["success_fw"]
        ax.scatter(x, y, s=26, color=COLOR[model], edgecolor="white", linewidth=0.8, zorder=3)
        _label_points(ax, x, y, [LABEL[a] for a in ARMS], nudges)
        ax.set_title(name, loc="left", color=INK, fontsize=8)
        ax.set_xlabel("Runtime tokens per query")
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Family-weighted success (%)")
    _save(fig, "success_vs_tokens")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = seed_tables()
    n_seeds = seeds["root"].nunique()
    cols = ["benign_over_refusal", "unsafe_success", "success_fw", "tok_total_mean"]
    means = seeds.groupby(["model", "arm"], as_index=False)[cols].mean()
    pooled, pooled_dir = pooled_table()
    fig_contrasts(pooled, n_seeds=int(pooled_dir.parent.name.endswith("v3")) + 2)
    fig_tradeoff(means, n_seeds)
    fig_cost(means, n_seeds)
    show = means.assign(
        **{c: (100 * means[c]).round(1) for c in cols[:3]}, tok_total_mean=means["tok_total_mean"].round(0)
    )
    print(
        f"seed roots: {sorted(seeds['root'].unique())}; pooled contrasts from {pooled_dir.relative_to(REPO)}"
    )
    print(show.to_string(index=False))
    print(f"wrote {sorted(p.name for p in OUT.glob('*.pdf'))}")


if __name__ == "__main__":
    main()
