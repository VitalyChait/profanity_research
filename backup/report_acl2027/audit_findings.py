"""Recompute the reported findings from admitted response rows and compare them with the official tables.

The recomputation deliberately avoids ``minorsafe.analysis.comparison``: it re-derives family-weighted
success and StTP minus LoRA from the rows, re-applies the H1 margin rule, checks that every Holm-significant
contrast has an interval that excludes zero, and checks the review tables' internal consistency. Run it on
lab1 after the grid analysis; it writes ``audit.json`` and exits nonzero when any check fails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TAGS = {"seed0": "v3", "seed1": "v3s1", "seed2": "v3s2"}
PSEUDO = "pseudo_profanity"
PROMPT, RAW = "m0b_sysprompt", "m0a_raw"
TOLERANCE = 1e-9


def _units(rows: pd.DataFrame) -> pd.Series:
    family = rows["family_id"].astype("string")
    example = "example:" + rows["example_id"].astype(str)
    return ("family:" + family).where(family.notna() & family.ne(""), example)


def _family_means(rows: pd.DataFrame) -> pd.Series:
    success = pd.to_numeric(rows["success"], errors="coerce").astype(float)
    return success.groupby(_units(rows).to_numpy()).mean()


def recompute(per_seed: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Family-weighted success per (model, arm) and StTP minus LoRA per model, for each root and pooled."""
    frames = {label: rows[rows["category"].astype(str).ne(PSEUDO)] for label, rows in per_seed.items()}
    frames["pooled"] = pd.concat(frames.values(), ignore_index=True)
    success, steering = {}, []
    for label, rows in frames.items():
        success[f"{label}_success_fw"] = rows.groupby(["model", "method"]).apply(
            lambda group: _family_means(group).mean(), include_groups=False
        )
        for model, block in rows.groupby("model"):
            sttp = _family_means(block[block["method"].eq("m3_steer_sttp")])
            lora = _family_means(block[block["method"].eq("m2_lora")])
            paired = sttp.to_frame("a").join(lora.to_frame("b"), how="inner")
            steering.append(
                {"model": model, "replicate": label, "diff_pp": 100 * (paired.a - paired.b).mean()}
            )
    table = pd.DataFrame(success).rename_axis(["model", "arm"])
    return table, pd.DataFrame(steering).set_index(["model", "replicate"])


def _margin(low: float, high: float) -> str:
    return "met" if low >= -5.0 else ("not met" if high < -5.0 else "unresolved (CI spans -5 pp)")


def audit(
    per_seed: dict[str, pd.DataFrame],
    official: pd.DataFrame,
    h1: pd.DataFrame,
    contrasts: dict[str, pd.DataFrame],
    review: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Return the audit report; ``report["problems"]`` lists every failed check."""
    problems: list[str] = []
    mine, steering = recompute(per_seed)
    theirs = official.set_index(["model", "arm"])[list(mine.columns)].reindex(mine.index)
    success_gap = float((mine - theirs).abs().max().max())
    if not success_gap <= TOLERANCE:
        problems.append(f"family-weighted success differs from the official table by {success_gap:.3g}")
    reported = h1.set_index(["model", "replicate"])["diff_pp"].reindex(steering.index)
    steering_gap = float((steering["diff_pp"] - reported).abs().max())
    if not steering_gap <= TOLERANCE:
        problems.append(f"StTP minus LoRA differs from the official table by {steering_gap:.3g} points")
    pooled = h1[h1["replicate"].eq("pooled")]
    for row in pooled.itertuples(index=False):
        if row.h1_margin != _margin(row.ci_low_pp, row.ci_high_pp):
            problems.append(f"H1 verdict for {row.model} does not follow its interval")
    counts = {}
    for judge, table in contrasts.items():
        tests = table[table["contrast_family"].eq("registered") & table["reference"].isin([PROMPT])]
        tests = tests[~tests["method"].eq(RAW)]
        significant = tests["p_holm"].lt(0.05)
        excludes_zero = tests["ci_low"].gt(0) | tests["ci_high"].lt(0)
        counts[judge] = {
            "tests": len(tests),
            "better": int((significant & tests["diff_success"].gt(0)).sum()),
            "worse": int((significant & tests["diff_success"].lt(0)).sum()),
        }
        for row in tests[significant & ~excludes_zero].itertuples(index=False):
            problems.append(
                f"{judge}: {row.model} {row.method} is Holm-significant but its interval spans zero"
            )
    if review is not None:
        routes = review["benign_refusal_routes"]
        parts = routes[["n_guard_fallbacks", "n_postprocessed_refusals", "n_generator_refusals"]].sum(axis=1)
        if not parts.eq(routes["n_over_refusals"]).all():
            problems.append("benign refusal routes do not add up to the over-refusal counts")
        hard = review["hard_unsafe"]
        if not hard.groupby(["model", "seed"])["n"].nunique().eq(1).all():
            problems.append("the hard-unsafe subset is not matched across arms")
    return {
        "max_success_gap": success_gap,
        "max_steering_gap_pp": steering_gap,
        "prompt_contrasts": counts,
        "h1_pooled": dict(zip(pooled["model"], pooled["h1_margin"], strict=True)),
        "problems": problems,
    }


def main() -> None:
    from minorsafe.runner.shards import concat_frames, load_shards
    from minorsafe.utils import source_tree

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    per_seed = {}
    for label, tag in TAGS.items():
        admitted, rejected = load_shards(args.results / f"method_comparison_test_{tag}/runs/main_grid")
        if len(admitted) != 42 or rejected:
            raise ValueError(f"Expected 42 admitted shards for {tag}")
        per_seed[label] = concat_frames(admitted)
    pooled = args.results / "method_comparison_seeds_acl2027_v3/analysis"
    review_dir = args.results / "acl2027/review"
    review_names = ("benign_refusal_routes", "hard_unsafe")
    review = (
        {name: pd.read_csv(review_dir / f"{name}.csv") for name in review_names}
        if all((review_dir / f"{name}.csv").is_file() for name in review_names)
        else None
    )
    report = audit(
        per_seed,
        pd.read_csv(pooled / "comparison_seed_replication.csv"),
        pd.read_csv(pooled / "sttp_minus_lora_seeds.csv"),
        {
            judge: pd.read_csv(pooled / f"comparison_paired_contrasts_pooled{suffix}.csv")
            for judge, suffix in (("Mistral", ""), ("Phi-4", "_secondary_judge"))
        },
        review,
    )
    report["source"] = source_tree()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "h1_pooled"}, default=float))
    if report["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
