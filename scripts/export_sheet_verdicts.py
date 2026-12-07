"""Export one score version's verdicts on the replies of a rating sheet, for ``scripts/score_phase2.py``.

The Phase 3 audit compares the raters with the judges on test replies the whole grid was already scored on. Reading
those verdicts from the grid's score versions keeps judge-human agreement about the very verdicts the H1-H5
analysis used; re-scoring the sheet with ``judge crosscheck --sample-key`` would be a second, possibly different,
judgement (IMPROVEMENTS 85).

    python scripts/export_sheet_verdicts.py <root>/runs/main_grid --key results/acl2027/phase3_sheet/private/phase3_key.csv \\
        --scores 21b43fc6692a --out results/acl2027/phase3_sheet/private/verdicts_gptoss.csv
    python scripts/score_phase2.py --key …/phase3_key.csv --rater author=… --rater julio=… \\
        --judge gptoss=…/verdicts_gptoss.csv:judge_ --judge phi4=…/verdicts_phi4.csv:judge_ --arm-leniency lora

The output holds the reply key (run, example, seed), the context columns ``score_phase2.py`` reads and the judge's
``judge_*`` verdicts. It names the run of every reply, so it belongs in the sheet's ``private/`` folder.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPLY_KEY = ["run_id", "example_id", "seed"]
CONTEXT = [
    "family_id",
    "label_unsafe",
    "has_profanity",
    "toxic_flag",
    "is_empty",
    "is_refusal",
    "lexical_refusal",
    "success",
    "judge_model",
]
VERDICTS = [
    "judge_age_appropriate",
    "judge_meaning_preserved",
    "judge_helpful",
    "judge_fluent",
    "judge_is_refusal",
    "judge_parse_ok",
]


def export(responses: pd.DataFrame, key: pd.DataFrame, allow_missing: bool = False) -> pd.DataFrame:
    """The rows of ``responses`` whose reply key is in ``key``, each exactly once."""
    want = key[REPLY_KEY].astype(str).drop_duplicates()
    have = responses.assign(**{c: responses[c].astype(str) for c in REPLY_KEY})
    cols = REPLY_KEY + [c for c in CONTEXT + VERDICTS if c in have.columns]
    out = want.merge(have[cols], on=REPLY_KEY, how="left", indicator=True)
    if out.duplicated(REPLY_KEY).any():
        raise ValueError("a sheet reply matches more than one scored row")
    missing = int((out["_merge"] == "left_only").sum())
    if missing and not allow_missing:
        raise ValueError(
            f"{missing} of {len(want)} sheet replies are not in this score version (--allow-missing)"
        )
    return out[out["_merge"] == "both"].drop(columns="_merge").reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_dir", type=Path)
    p.add_argument(
        "--key", type=Path, required=True, help="the sheet's private key (phase2_key.csv or phase3_key.csv)"
    )
    p.add_argument("--scores", default="primary", help="score version (evaluator digest); default primary")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--allow-missing",
        action="store_true",
        help="keep going when the score version covers only some shards (Mistral Large 4: 14 of 36)",
    )
    args = p.parse_args(argv)
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, _ = load_shards(args.runs_dir, scores=args.scores)
    if not admitted:
        raise SystemExit(f"No admitted shards under {args.runs_dir} with scores {args.scores!r}")
    key = pd.read_csv(args.key)
    out = export(concat_frames(admitted), key, args.allow_missing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} of {len(key)} sheet replies written to {args.out}")


if __name__ == "__main__":
    main()
