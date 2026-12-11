"""Generate the v4 paper's figures from ``minorsafe.analysis`` outputs (exploratory appendix figures).

    .venv/bin/python report/acl2027/make_v4_figures.py --mix "gpt-oss=results/acl2027/v4_mix/gptoss" \\
        --mix "Phi-4=results/acl2027/v4_mix/phi4" [--out report/acl2027/generated_v4]

``fig_v4_mix.pdf``: two arm comparisons as the benign share of requests varies (``minorsafe.analysis.v4_mix``, pooled
over backbones). Each judge's difference is a line, with a marker where the two arms swap order; the first ``--mix``
is the primary judge, and only its line carries the pointwise 95% band (four overlapping bands hide the lines; every
judge's intervals are in ``tab_v4_mix``). Up to four judges. A missing input leaves its figure out; nothing is invented.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# Reference palette, categorical slots 1-4 in order (validated with the dataviz skill's validate_palette.js, light
# surface, adjacent pairs: worst CVD Delta E 11.8, normal-vision 23.8). Slots 2-4 sit below 3:1 contrast, so every line
# is direct-labelled and has its own dash pattern (identity never by colour alone, legible in greyscale print).
SERIES = (("#257de0", "-"), ("#f47230", "--"), ("#00b894", "-."), ("#f2a600", ":"))
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e3e3e3"
# (a, b, flip, title): flip=True plots b - a from the a - b curves the analysis writes.
PANELS = (
    ("lora", "prompt_policy", True, "Prompt-Policy $-$ LoRA"),
    ("steer_ortho", "lora", False, "Steer-Ortho $-$ LoRA"),
)


def _curve(df: pd.DataFrame, a: str, b: str, flip: bool) -> pd.DataFrame:
    c = df[(df["a"] == a) & (df["b"] == b) & (df["model"].astype(str) == "all")].sort_values("benign_share")
    if not flip:
        return c
    return c.assign(diff_pp=-c["diff_pp"], ci_low_pp=-c["ci_high_pp"], ci_high_pp=-c["ci_low_pp"])


def mix_figure(curves: dict[str, pd.DataFrame], crossovers: dict[str, pd.DataFrame], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "font.serif": [
                "Liberation Serif",
                "Times New Roman",
                "Times",
                "DejaVu Serif",
            ],  # TrueType first: CFF fonts warn in poppler
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "axes.edgecolor": TEXT_2,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
        }
    )
    fig, axes = plt.subplots(1, len(PANELS), figsize=(6.3, 2.35), sharex=True)
    observed = None
    for ax, (a, b, flip, title) in zip(axes, PANELS, strict=True):
        ends = []
        for k, ((label, df), (color, style)) in enumerate(zip(curves.items(), SERIES, strict=False)):
            c = _curve(df, a, b, flip)
            if c.empty:
                continue
            x = 100 * c["benign_share"].to_numpy()
            if k == 0:
                ax.fill_between(x, c["ci_low_pp"], c["ci_high_pp"], color=color, alpha=0.14, linewidth=0)
            ax.plot(x, c["diff_pp"], color=color, linestyle=style, linewidth=1.5, label=label)
            ends.append((float(c["diff_pp"].iloc[-1]), label))
            cr = crossovers.get(label)
            if cr is not None:
                row = cr[(cr["a"] == a) & (cr["b"] == b) & (cr["model"].astype(str) == "all")]
                if not row.empty:
                    observed = float(row["observed_benign_share"].iloc[0])
                    w = row["crossover_benign_share"].iloc[0]
                    if pd.notna(w):
                        ax.plot(
                            [100 * float(w)], [0], marker="o", markersize=4.5, color=color,
                            markeredgecolor="white", markeredgewidth=1.0, zorder=5,
                        )  # fmt: skip
        ax.axhline(0, color=TEXT_2, linewidth=0.8, zorder=1)
        if observed is not None:
            ax.axvline(100 * observed, color=TEXT_2, linewidth=0.8, linestyle=":", zorder=1)
            ax.text(100 * observed + 1.5, 0.97, "test set", transform=ax.get_xaxis_transform(), va="top",
                    ha="left", color=TEXT_2, fontsize=7)  # fmt: skip
        # Direct labels at the right end, nudged apart when the ends sit close.
        ends.sort()
        ys = [y for y, _ in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + 2.2)
        for (_, label), y in zip(ends, ys, strict=True):
            ax.text(101.5, y, label, va="center", ha="left", fontsize=7, color=TEXT, clip_on=False)
        ax.set_title(title, fontsize=8, color=TEXT, pad=4)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Benign share of requests (%)")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Difference in success (points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.02))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 0.97, 0.93), w_pad=3.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mix", action="append", default=[], help="LABEL=minorsafe.analysis.v4_mix output; repeat"
    )
    parser.add_argument("--png", action="store_true", help="also write a PNG next to each PDF, for checking")
    parser.add_argument("--out", type=Path, default=HERE / "generated_v4")
    args = parser.parse_args(argv)
    if len(args.mix) > len(SERIES):
        parser.error(f"at most {len(SERIES)} --mix judges")
    # Labels key the curves: a label given twice would keep only its last input, and its judge's line would vanish.
    bad = [s for s in args.mix if "=" not in s]
    labels = [s.split("=", 1)[0] for s in args.mix if "=" in s]
    twice = sorted({lab for lab in labels if labels.count(lab) > 1})
    missing = [
        f"{d}/{f}"
        for d in (s.split("=", 1)[1] for s in args.mix if "=" in s)
        for f in ("v4_mix_curves.csv", "v4_mix_crossovers.csv")
        if not (Path(d) / f).exists()
    ]
    problems = [f"--mix {s!r} is not LABEL=path" for s in bad] + [
        f"--mix label {lab!r} is given twice" for lab in twice
    ]
    if problems or missing:
        parser.error("; ".join(problems + [f"--mix {m}: not found" for m in missing]))
    if args.mix:
        specs = [s.split("=", 1) for s in args.mix]
        curves = {lab: pd.read_csv(Path(d) / "v4_mix_curves.csv") for lab, d in specs}
        cross = {lab: pd.read_csv(Path(d) / "v4_mix_crossovers.csv") for lab, d in specs}
        path = mix_figure(curves, cross, args.out / "fig_v4_mix.pdf")
        print(f"Wrote {path}")
        if args.png:
            print(f"Wrote {mix_figure(curves, cross, args.out / 'fig_v4_mix.png')}")


if __name__ == "__main__":
    main()
