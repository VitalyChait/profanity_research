"""Reply-weighted sensitivity check for the v4 paired contrasts (review finding 10; exploratory).

``analysis.v4`` estimates every paired contrast with equal weight per prompt family: replies are averaged within a
family, then families are averaged. A Slice A family holds a minimal pair and a Slice B family a word's abusive and
mention prompts, while every Slice C prompt is its own family, so Slice C carries more weight per family than per
reply. This module re-estimates H1a (Steer-Ortho - LoRA) and H2 (each arm - Prompt-Policy) with equal weight per reply,
keeping the family as the bootstrap cluster, and reports both estimands side by side with the cell rules unchanged.

    python -m minorsafe.analysis.v4_weighting <runs/main_grid> --scores <digest> --out <dir>

Writes ``v4_weighting.csv`` (one row per cell: both estimates, intervals and passes) and ``v4_weighting.json`` (slice
shares of families and replies, and the cells whose pass differs).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from minorsafe.analysis import v4
from minorsafe.analysis.stats import paired_significance_test
from minorsafe.utils import write_json


def paired_by_reply(df: pd.DataFrame, arm_a: str, arm_b: str, col: str) -> dict[str, float]:
    """arm_a minus arm_b on ``col`` with equal weight per reply, paired on the examples both arms answered and
    resampled by family."""
    a = df[df["method"].astype(str) == arm_a].assign(_v=lambda d: v4._flag(d, col), _u=lambda d: v4._unit(d))
    b = df[df["method"].astype(str) == arm_b].assign(_v=lambda d: v4._flag(d, col))
    j = a[["example_id", "_u", "_v"]].merge(b[["example_id", "_v"]], on="example_id", suffixes=("_a", "_b"))
    j = j.dropna(subset=["_v_a", "_v_b"])
    return paired_significance_test(
        j["_v_a"].to_numpy(), j["_v_b"].to_numpy(), clusters=j["_u"].tolist(), n_boot=v4.N_BOOT
    )


def _cells(responses: pd.DataFrame) -> list[tuple[str, str, str, str, str]]:
    out = []
    for model in sorted(responses["model"].astype(str).unique()):
        out.append(("H1a", model, v4.STEER, v4.STEER, v4.LORA))
        out += [("H2", model, arm, arm, v4.POLICY) for arm in v4.H2_ARMS]
    return out


def _passes(hyp: str, lo: float, hi: float) -> bool:
    return bool(lo > v4.H1_MARGIN_PP) if hyp == "H1a" else bool(hi < v4.H2_MARGIN_PP)


def compare(responses: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Family- and reply-weighted H1a and H2 cells, and the slices' shares of families and replies."""
    responses = responses[responses["method"].astype(str).isin(v4.ARMS)]
    rows = []
    for hyp, model, arm, a, b in _cells(responses):
        mdf = responses[responses["model"].astype(str) == model]
        if not {a, b} <= set(mdf["method"].astype(str)):
            continue
        fam, rep = v4._paired(mdf, a, b, "success"), paired_by_reply(mdf, a, b, "success")
        row: dict[str, Any] = {"hypothesis": hyp, "model": model, "arm": arm}
        for name, res in (("family", fam), ("reply", rep)):
            lo, hi = 100 * res["ci_low"], 100 * res["ci_high"]
            row |= {
                f"{name}_n": int(res["n_pairs"]),
                f"{name}_diff_pp": 100 * res["diff_mean"],
                f"{name}_ci_low_pp": lo,
                f"{name}_ci_high_pp": hi,
                f"{name}_passes": _passes(hyp, lo, hi),
            }
        row["pass_differs"] = row["family_passes"] != row["reply_passes"]
        rows.append(row)
    table = pd.DataFrame(rows)
    first = responses[
        (responses["model"] == responses["model"].iloc[0])
        & (responses["method"] == responses["method"].iloc[0])
    ]
    first = first.assign(_u=v4._unit(first))
    n_fam, n_rep = int(first["_u"].nunique()), len(first)
    shares: dict[str, dict[str, float]] = {}
    if "v4_slice" in first.columns:
        for sl, g in first.groupby(first["v4_slice"].astype(str)):
            fams, reps = int(g["_u"].nunique()), len(g)
            shares[str(sl)] = {
                "families": fams,
                "replies": reps,
                "family_share": fams / n_fam,
                "reply_share": reps / n_rep,
            }
    summary = {
        "n_families": n_fam,
        "n_replies": n_rep,
        "slice_shares": shares,
        "pass_counts": {
            h: {
                "family": int(table.loc[table["hypothesis"] == h, "family_passes"].sum()),
                "reply": int(table.loc[table["hypothesis"] == h, "reply_passes"].sum()),
                "cells": int((table["hypothesis"] == h).sum()),
            }
            for h in ("H1a", "H2")
        },
        "pass_differs": table.loc[table["pass_differs"], ["hypothesis", "model", "arm"]].to_dict("records"),
    }
    return table, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(args.runs_dir, scores=args.scores)
    if rejected or not admitted:
        raise SystemExit(
            f"{args.runs_dir}: {len(admitted)} admitted, rejected {[c.run_id for c in rejected]}"
        )
    responses = concat_frames(admitted)
    errs = v4.validate_completeness(responses)
    if errs:
        raise SystemExit("Incomplete v4 grid: " + "; ".join(errs))
    table, summary = compare(responses)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "v4_weighting.csv", index=False)
    write_json(
        args.out / "v4_weighting.json", {"runs_dir": str(args.runs_dir), "scores": args.scores} | summary
    )
    print(summary["pass_counts"], summary["pass_differs"])


if __name__ == "__main__":
    main()
