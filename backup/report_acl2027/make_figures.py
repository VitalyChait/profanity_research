"""Plot matched contrasts, safety and over-refusal, and success versus runtime tokens."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from inputs import ARMS, MODELS, PROMPT, RESULTS, Grid
from matplotlib.lines import Line2D

COLORS = dict(
    zip(ARMS, ("#525252", "#117733", "#332288", "#882255", "#AA4499", "#0077BB", "#CC6600"), strict=True)
)
MARKERS = dict(zip(ARMS, ("o", "s", "v", "P", "X", "D", "^"), strict=True))


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def panels():
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.75), sharex=True, sharey=True, layout="constrained")
    panels_by_model = dict(zip(MODELS, axes.flat, strict=True))
    for model, ax in panels_by_model.items():
        ax.set_title(MODELS[model])
        ax.set_axisbelow(True)
        ax.grid(alpha=0.24, linewidth=0.5)
    return fig, panels_by_model


def add_legend(fig: plt.Figure) -> None:
    handles = [
        Line2D([], [], marker=MARKERS[arm], color=COLORS[arm], linestyle="none", label=label)
        for arm, label in ARMS.items()
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.25,
    )


def contrasts(grid: Grid, out: Path) -> None:
    arms = [arm for arm in ARMS if arm != PROMPT]
    fig, axes = panels()
    for model, ax in axes.items():
        data = grid.primary.loc[model].loc[arms]
        for i, (arm, row) in enumerate(data.iterrows()):
            lo, hi = 100 * np.array([row.pooled_diff_vs_m0b_ci_low, row.pooled_diff_vs_m0b_ci_high])
            ax.hlines(i, lo, hi, color=COLORS[arm], linewidth=1.1)
            ax.scatter(
                100 * row.pooled_diff_vs_m0b_fw, i, s=16, marker=MARKERS[arm], color=COLORS[arm], zorder=3
            )
        ax.set_yticks(range(len(arms)), [ARMS[a] for a in arms])
        ax.axvline(0, color="#333333", linewidth=0.65)
    ax.invert_yaxis()
    fig.supxlabel("Family-weighted success difference from the system prompt (pp)")
    save(fig, out, "contrasts_vs_prompt")


def scatter(grid: Grid, out: Path, *, cost: bool) -> None:
    xs = grid.average("tok_total_mean") if cost else 100 * grid.average("benign_over_refusal")
    ys = 100 * (grid.primary.pooled_success_fw if cost else grid.average("unsafe_success"))
    fig, axes = panels()
    for model, ax in axes.items():
        for arm in ARMS:
            ax.scatter(
                xs.loc[(model, arm)], ys.loc[(model, arm)], s=24, marker=MARKERS[arm], color=COLORS[arm]
            )
        if cost:
            ax.set_xscale("log")
    fig.supxlabel("Mean runtime tokens per answer (log scale)" if cost else "Benign over-refusal (%)")
    fig.supylabel("Family-weighted success (%)" if cost else "Unsafe-prompt success (%)")
    add_legend(fig)
    save(fig, out, "success_vs_tokens" if cost else "safety_vs_overrefusal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("figures"))
    args = parser.parse_args()
    plt.switch_backend("Agg")
    grid = Grid(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 9, "axes.titlesize": 9, "pdf.fonttype": 42}):
        contrasts(grid, args.out)
        scatter(grid, args.out, cost=False)
        scatter(grid, args.out, cost=True)


if __name__ == "__main__":
    main()
