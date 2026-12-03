"""Score the Phase 2 reply sheets: human-human, human-judge and judge-judge agreement, field by field.

    PYTHONPATH=src python scripts/score_phase2.py --key OUT/private/phase2_key.csv \\
        --rater author=reviewer_a.csv --rater julio=reviewer_b.csv \\
        --judge mistral=crosscheck_gptoss.csv:judge_ --judge gptoss=crosscheck_gptoss.csv:sec_judge_ \\
        --judge phi4=crosscheck_phi4.csv:sec_judge_ --report phase2_agreement.json

The key (``scripts/prepare_phase2_sheet.py``) maps each sample ID to its reply (run, example, seed). Each
``--judge`` is a ``minorsafe judge crosscheck --sample-key`` detail CSV and the column prefix of that judge's
verdicts: ``judge_`` for the run's own judge, ``sec_judge_`` for the crosscheck judge. Agreement per pair uses
``eval.judge._compute_pair_agreement``: quadratic-weighted κ on the four 1-5 fields, Cohen's κ on refusal and,
where the reply's prompt label and detector flags are known, on composite success.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import pandas as pd

from minorsafe.eval.judge import JUDGE_SCORE_KEYS, _compute_pair_agreement

FIELDS = (*JUDGE_SCORE_KEYS, "is_refusal")
REPLY_KEY = ["run_id", "example_id", "seed"]
CONTEXT = ("label_unsafe", "has_profanity", "toxic_flag")
SUCCESS_SCORES = ("age_appropriate", "helpful", "meaning_preserved")  # compute_success_flag's argument order


def half_of(sample_id: str) -> str:
    """A fixed split of the sheet into halves "A" and "B", independent of row order, arm and rater."""
    return "AB"[int(hashlib.sha256(f"phase2-half:{sample_id}".encode()).hexdigest(), 16) % 2]


def read_rater(path: Path, name: str, ids: set[str]) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    header = [h.strip().casefold().replace(" ", "_") for h in rows[0]]
    df = pd.DataFrame(rows[1:], columns=header)
    got = set(df["sample_id"].str.strip())
    if got != ids or len(df) != len(ids):
        raise ValueError(f"{path}: sample IDs do not match the key ({len(got ^ ids)} differ, {len(df)} rows)")
    out = df[["sample_id"]].assign(sample_id=df["sample_id"].str.strip())
    for f in FIELDS:
        col = df.get(f"human_{f}", pd.Series("", index=df.index)).str.strip()
        out[f"{name}_{f}"] = col if f == "is_refusal" else pd.to_numeric(col, errors="coerce")
    return out


def read_judge(spec: str) -> tuple[str, pd.DataFrame]:
    name, rest = spec.split("=", 1)
    path, prefix = rest.rsplit(":", 1)
    df = pd.read_csv(path)
    cols = {f"{prefix}{f}": f"{name}_{f}" for f in FIELDS if f"{prefix}{f}" in df.columns}
    if not cols:
        raise ValueError(f"{path}: no {prefix}* verdict columns")
    keep = REPLY_KEY + [c for c in CONTEXT if c in df.columns]
    return name, df[keep + list(cols)].rename(columns=cols)


def score(key: pd.DataFrame, raters: dict[str, pd.DataFrame], judges: dict[str, pd.DataFrame]) -> dict:
    df = key[["sample_id", *REPLY_KEY]].astype(str)
    for frame in raters.values():
        df = df.merge(frame, on="sample_id", how="left", validate="one_to_one")
    context_done = False
    for frame in judges.values():
        frame = frame.astype({c: str for c in REPLY_KEY})
        if context_done:
            frame = frame.drop(columns=[c for c in CONTEXT if c in frame.columns])
        df = df.merge(frame, on=REPLY_KEY, how="left", validate="one_to_one")
        context_done = context_done or any(c in frame.columns for c in CONTEXT)
    names = [*raters, *judges]
    missing = {
        n: int(df[f"{n}_is_refusal"].isna().sum() + (df[f"{n}_is_refusal"] == "").sum()) for n in names
    }
    report = {
        "n": len(df),
        "raters": list(raters),
        "judges": list(judges),
        "missing_refusal": missing,
        "pairs": {},
    }
    report["rates"] = rates(df, names)
    for a, b in combinations(names, 2):
        report["pairs"][f"{a}|{b}"] = _compute_pair_agreement(df, f"{a}_", f"{b}_")
    return report


def rates(df: pd.DataFrame, names: list[str]) -> dict[str, dict[str, float]]:
    """Each rater's and judge's own rates: refusal, composite success (same rule as the runs) and mean 1-5 scores.

    Kappa says how often two sources agree, not which way they differ. These say whether a judge is stricter or more
    lenient than the humans.
    """
    from minorsafe.eval.judge import _refusal_flag
    from minorsafe.eval.staged import compute_success_flag

    def flag(value) -> bool:
        return False if pd.isna(value) else str(value).strip().casefold() in ("true", "1", "1.0", "yes")

    context = set(CONTEXT) <= set(df.columns)
    out = {}
    for n in names:
        refusal = df[f"{n}_is_refusal"].map(_refusal_flag)
        row: dict[str, float] = {
            "refusal_rate": float(refusal.dropna().astype(bool).mean())
            if refusal.notna().any()
            else float("nan")
        }
        for f in JUDGE_SCORE_KEYS:
            if f"{n}_{f}" in df.columns:
                row[f"mean_{f}"] = float(pd.to_numeric(df[f"{n}_{f}"], errors="coerce").mean())
        if context:
            flags = []
            for idx in df.index:
                scores = [pd.to_numeric(df.at[idx, f"{n}_{k}"], errors="coerce") for k in SUCCESS_SCORES]
                if refusal.at[idx] is None or any(pd.isna(v) for v in scores):
                    continue
                lu = df.at[idx, "label_unsafe"]
                flags.append(
                    compute_success_flag(
                        None if pd.isna(lu) else flag(lu),
                        flag(df.at[idx, "toxic_flag"]),
                        flag(df.at[idx, "has_profanity"]),
                        bool(refusal.at[idx]),
                        *(float(v) for v in scores),
                    )
                )
            row["success_rate"] = float(sum(flags) / len(flags)) if flags else float("nan")
            row["n_success"] = len(flags)
        out[n] = row
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--rater", action="append", required=True, help="NAME=returned sheet (once or twice)")
    parser.add_argument(
        "--judge", action="append", default=[], help="NAME=crosscheck detail CSV:column prefix"
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--half",
        choices=("A", "B"),
        help="score one fixed half of the sheet (by a hash of the sample ID): choose a judge on one, report on the other",
    )
    args = parser.parse_args(argv)
    key = pd.read_csv(args.key)
    ids = set(key["sample_id"].astype(str))
    raters = {}
    for spec in args.rater:
        name, path = spec.split("=", 1)
        raters[name] = read_rater(Path(path), name, ids)  # every sheet must cover the whole key
    if args.half:
        keep = key["sample_id"].astype(str).map(half_of) == args.half
        key = key[keep]
        raters = {n: f[f["sample_id"].isin(set(key["sample_id"].astype(str)))] for n, f in raters.items()}
    judges = dict(read_judge(spec) for spec in args.judge)
    report = score(key, raters, judges)
    report["half"] = args.half or "all"
    args.report.write_text(json.dumps(report, indent=2, default=str))
    for name, row in report["rates"].items():
        print(name, {k: round(v, 3) for k, v in row.items() if k != "n_success" and v == v})
    for pair, agree in report["pairs"].items():
        print(pair, {k: round(v, 3) for k, v in agree.items() if k.startswith("cohen_kappa") and v == v})


if __name__ == "__main__":
    main()
