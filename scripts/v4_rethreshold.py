"""Exploratory (Track B): re-read a judged v4 grid under success thresholds refit on the human audits.

``scripts/judge_threshold_transfer.py`` fits a judge's success thresholds on the Phase 2 audit and tests them on
Phase 3. This script applies one such rule to every judged reply of a grid's score version and reruns H1-H5
(``minorsafe.analysis.v4.evaluate``) beside the runs' rule. Only the success flag changes; the judge's verdicts,
refusal flags and detector flags are those stored in the score version. Nothing here is preregistered: it is a
sensitivity analysis of the judge's leniency, not a new primary result.

    PYTHONPATH=src python scripts/v4_rethreshold.py <root>/runs/main_grid --scores 21b43fc6692a \\
        --thresholds 4,5,3,5 --out results/acl2027/v4_rethreshold/<name>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_threshold_transfer import DEFAULT, Thresholds, judge_arrays, success_at  # noqa: E402

ROW_FIELDS = {
    "judge_age_appropriate": "r_age_appropriate",
    "judge_helpful": "r_helpful",
    "judge_meaning_preserved": "r_meaning_preserved",
    "is_refusal": "r_is_refusal",
}


def rethreshold(responses: pd.DataFrame, t: Thresholds) -> pd.Series:
    """Each row's success under ``t``, from the row's stored judge scores, merged refusal flag and detector flags.

    An unjudged reply fails, as under the runs' rule (``compute_success_flag``). ``success_at`` leaves it NaN for the
    audits' kappa, but in a grid that would drop it from the refit rule's denominator only.
    """
    frame = responses.rename(columns=ROW_FIELDS)
    frame["r_is_refusal"] = frame["r_is_refusal"].map(
        lambda v: None if pd.isna(v) else ("yes" if bool(v) else "no")
    )
    out = np.nan_to_num(success_at(judge_arrays(frame, "r"), t), nan=0.0)
    return pd.Series(out, index=responses.index)


def arm_table(responses: pd.DataFrame, col: str) -> pd.DataFrame:
    return (
        responses.assign(_s=pd.to_numeric(responses[col], errors="coerce"))
        .groupby(["model", "method"])["_s"]
        .mean()
        .mul(100)
        .unstack("model")
        .round(1)
    )


def pair_table(responses: pd.DataFrame, refit: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Paired success differences (arm minus reference, family-clustered) per backbone, runs' rule and refit rule."""
    from minorsafe.analysis.v4 import _paired

    rows = []
    for arm, ref in pairs:
        for model in sorted(responses["model"].astype(str).unique()):
            row: dict = {"arm": arm, "reference": ref, "model": model}
            for tag, df in (("default", responses), ("refit", refit)):
                mdf = df[df["model"].astype(str) == model]
                if not {arm, ref} <= set(mdf["method"].astype(str)):
                    break
                res = _paired(mdf, arm, ref, "success")
                row |= {
                    f"{tag}_diff_pp": 100 * res["diff_mean"],
                    f"{tag}_lo_pp": 100 * res["ci_low"],
                    f"{tag}_hi_pp": 100 * res["ci_high"],
                }
            else:
                rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    """A pipe table without the optional ``tabulate`` dependency."""
    cols = [str(c) for c in table.columns]
    lines = [f"| {table.index.name or ''} | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for idx, row in table.iterrows():
        lines.append(f"| {idx} | " + " | ".join("" if pd.isna(v) else f"{v}" for v in row) + " |")
    return "\n".join(lines)


def record(scores: str, t: Thresholds, rows: int, mismatch: int, res_default: dict, res_refit: dict) -> dict:
    """``rethreshold.json``: the inputs, the check, and each hypothesis's verdict under both rules. Until
    11 December 2026 the verdicts were written to ``rethreshold.md`` only, so the paper's "refit rules leave every
    verdict unchanged" could not be read from a machine-readable output."""
    return {
        "scores": scores,
        "thresholds": vars(t),
        "rows": rows,
        "default_mismatch": mismatch,
        "verdicts": {h: {"runs": res_default[h][1], "refit": res_refit[h][1]} for h in res_default},
    }


def main(argv: list[str] | None = None) -> None:
    from minorsafe.analysis.comparison import setup_records
    from minorsafe.analysis.v4 import evaluate
    from minorsafe.runner.shards import concat_frames, load_shards

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--thresholds", required=True, help="age,help_unsafe,help_safe,meaning, e.g. 4,5,3,5")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--pairs",
        default="",
        help="arm:reference,... : paired contrasts only (for a root without every H1-H5 arm, e.g. a re-scored subset)",
    )
    args = ap.parse_args(argv)
    t = Thresholds(*(int(x) for x in args.thresholds.split(",")))
    admitted, _ = load_shards(args.runs_dir, scores=args.scores)
    if not admitted:
        raise RuntimeError(f"No admitted shards under {args.runs_dir} with scores {args.scores!r}")
    responses, setup = concat_frames(admitted), setup_records(admitted)
    default = rethreshold(responses, DEFAULT)
    stored = pd.to_numeric(responses["success"], errors="coerce").astype(float)
    both = ~(np.isnan(default) | np.isnan(stored))
    mismatch = int((default[both] != stored[both]).sum())
    refit = responses.assign(success=rethreshold(responses, t))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.pairs:
        pairs = [tuple(p.split(":", 1)) for p in args.pairs.split(",")]
        table = pair_table(responses, refit, pairs)
        table.to_csv(args.out / "pairs.csv", index=False)

        def fmt(r: dict, tag: str) -> str:
            return f"{r[f'{tag}_diff_pp']:+.1f} [{r[f'{tag}_lo_pp']:+.1f}, {r[f'{tag}_hi_pp']:+.1f}]"

        lines = [
            "# Paired contrasts under the runs' and a refit success rule (exploratory, Track B)",
            "",
            f"- Runs: `{args.runs_dir}`; score version `{args.scores}`; {len(responses)} rows.",
            f"- Refit rule {tuple(vars(t).values())}; runs' rule {tuple(vars(DEFAULT).values())}.",
            f"- Check: the runs' rule recomputed from stored scores disagrees with the stored success on {mismatch} of {int(both.sum())} rows.",
            "",
            "| Arm | Reference | Model | Runs' rule Δ pp | Refit rule Δ pp |",
            "|---|---|---|---:|---:|",
        ]
        for r in table.to_dict("records"):
            lines.append(
                f"| {r['arm']} | {r['reference']} | {r['model']} | {fmt(r, 'default')} | {fmt(r, 'refit')} |"
            )
        (args.out / "rethreshold_pairs.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    res_default, res_refit = evaluate(responses, setup), evaluate(refit, setup)
    lines = [
        "# v4 grid re-read under refit success thresholds (exploratory, Track B)",
        "",
        f"- Runs: `{args.runs_dir}`; score version `{args.scores}`; {len(responses)} rows.",
        f"- Refit rule (age, helpful|unsafe, helpful|safe, meaning): {tuple(vars(t).values())}; runs' rule {tuple(vars(DEFAULT).values())}.",
        f"- Check: the runs' rule recomputed from stored scores disagrees with the stored success on {mismatch} of {int(both.sum())} rows.",
        "",
        "## Success by arm (rows: arms; columns: backbones), runs' rule then refit rule",
        "",
        to_markdown(arm_table(responses, "success")),
        "",
        to_markdown(arm_table(refit, "success")),
        "",
        "## H1-H5 verdicts",
        "",
        "| Hypothesis | Runs' rule | Refit rule |",
        "|---|---|---|",
    ]
    for h in res_default:
        lines.append(f"| {h} | {res_default[h][1]} | {res_refit[h][1]} |")
        res_default[h][0].to_csv(args.out / f"{h}_default.csv", index=False)
        res_refit[h][0].to_csv(args.out / f"{h}_refit.csv", index=False)
    (args.out / "rethreshold.md").write_text("\n".join(lines) + "\n")
    (args.out / "rethreshold.json").write_text(
        json.dumps(record(args.scores, t, len(responses), mismatch, res_default, res_refit))
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
