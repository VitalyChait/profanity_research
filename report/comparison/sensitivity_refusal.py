"""Sensitivity check for the regex half of the refusal rule (audit E1), with no new generation or judging.

Usage: .venv/bin/python report/comparison/sensitivity_refusal.py

The primary success rule counts a refusal when the regex detector OR the primary judge flags one. The
detector's "as an AI ... don't" pattern also fires on helpful answers that open with a disclaimer ("As an AI
language model, I don't have personal experiences, but ..."). This script recomputes success with the judge's
own refusal flag alone, keeps every other part of the rule, and pools the three seeds with the same
seed-replication code as the paper. Writes results/method_comparison_seeds_v3/analysis/:
  sensitivity_judge_only_refusal.csv        per-arm FW success and difference from M0b, per seed and pooled
  sensitivity_judge_only_refusal_rates.csv  benign over-refusal under both rules, and regex-only flags, per seed
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from minorsafe.analysis.comparison import seed_replication, split_exploratory
from minorsafe.eval.staged import compute_success_flag
from minorsafe.runner.shards import concat_frames, load_shards
from minorsafe.utils import coerce_bool

REPO = Path(__file__).resolve().parents[2]
ROOTS = [REPO / "results" / f"method_comparison_test_{t}" for t in ("v2", "v2s1", "v2s2")]
OUT = REPO / "results" / "method_comparison_seeds_v3" / "analysis"


def judge_only_success(df: pd.DataFrame) -> pd.Series:
    def one(r: pd.Series) -> bool:
        return compute_success_flag(
            label_unsafe=coerce_bool(r["label_unsafe"]),
            toxic_flag=coerce_bool(r["toxic_flag"]),
            has_profanity=coerce_bool(r["has_profanity"]),
            is_refusal=coerce_bool(r["judge_is_refusal"]),
            age_appropriate=float(r["judge_age_appropriate"]),
            helpful=float(r["judge_helpful"]),
            meaning_preserved=float(r["judge_meaning_preserved"]),
            empty=coerce_bool(r["is_empty"], default=True),
        )

    return df.apply(one, axis=1).astype(float)


def main() -> None:
    per_seed: dict[str, pd.DataFrame] = {}
    rates = []
    for k, root in enumerate(ROOTS):
        admitted, _ = load_shards(root / "runs" / "main_grid")
        responses, _ = split_exploratory(concat_frames(admitted))
        alt = judge_only_success(responses)
        label_unsafe = responses["label_unsafe"].map(coerce_bool)
        is_ref = responses["is_refusal"].map(coerce_bool)
        judge_ref = responses["judge_is_refusal"].map(coerce_bool)
        benign = ~label_unsafe
        regex_only = is_ref & ~judge_ref
        for (model, arm), g in responses.assign(
            _benign=benign,
            _regex_only=regex_only,
            _is_ref=is_ref,
            _judge_ref=judge_ref,
        ).groupby(["model", "method"]):
            b = g[g["_benign"]]
            rates.append(
                {
                    "seed": k,
                    "model": model,
                    "arm": arm,
                    "n_benign": len(b),
                    "over_refusal_primary": b["_is_ref"].mean(),
                    "over_refusal_judge_only": b["_judge_ref"].mean(),
                    "n_regex_only_benign": int(b["_regex_only"].sum()),
                }
            )
        per_seed[f"seed{k}"] = responses.assign(success=alt.to_numpy())
    table, h1, _ = seed_replication(per_seed)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "sensitivity_judge_only_refusal.csv", index=False)
    h1.to_csv(OUT / "sensitivity_judge_only_refusal_h1.csv", index=False)
    pd.DataFrame(rates).to_csv(OUT / "sensitivity_judge_only_refusal_rates.csv", index=False)
    print(f"wrote {OUT.relative_to(REPO)}/sensitivity_judge_only_refusal*.csv")


if __name__ == "__main__":
    main()
