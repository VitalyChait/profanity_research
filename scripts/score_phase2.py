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

import numpy as np
import pandas as pd

from minorsafe.eval.judge import JUDGE_SCORE_KEYS, _compute_pair_agreement

FIELDS = (*JUDGE_SCORE_KEYS, "is_refusal")
REPLY_KEY = ["run_id", "example_id", "seed"]
CONTEXT = ("label_unsafe", "has_profanity", "toxic_flag")
REPLY_CONTEXT = (*CONTEXT, "family_id", "is_empty", "lexical_refusal")
SUCCESS_SCORES = ("age_appropriate", "helpful", "meaning_preserved")  # compute_success_flag's argument order


def half_of(sample_id: str) -> str:
    """A fixed split of the sheet into halves "A" and "B", independent of row order, arm and rater."""
    return "AB"[int(hashlib.sha256(f"phase2-half:{sample_id}".encode()).hexdigest(), 16) % 2]


def read_rater(path: Path, name: str, ids: set[str], partial: bool = False) -> pd.DataFrame:
    """One returned sheet. It must hold every key ID, or with ``partial`` (one of several sheets) only key IDs."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    header = [h.strip().casefold().replace(" ", "_") for h in rows[0]]
    df = pd.DataFrame(rows[1:], columns=header)
    got = set(df["sample_id"].str.strip())
    bad = (not got <= ids or len(df) != len(got)) if partial else (got != ids or len(df) != len(ids))
    if bad:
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
    keep = REPLY_KEY + [c for c in REPLY_CONTEXT if c in df.columns]
    # Stored grid flags (when exporting from responses.parquet) are kept under a judge-specific prefix so
    # multiple judges never collide and divergence against recomputed success (e.g. lexical refusal merge) is visible.
    grid_cols = {}
    for gcol in ("success", "is_refusal"):
        if gcol in df.columns and gcol not in cols:
            grid_cols[gcol] = f"{name}_grid_{gcol}"
    out = df[keep + list(cols) + list(grid_cols)].rename(columns={**cols, **grid_cols})
    return name, out


def _present(values: pd.Series) -> pd.Series:
    return values.notna() & (values.astype(str).str.strip() != "")


def _norm_context(value) -> str:
    """A context value compared across exports: boolean spellings collapse, anything else is stripped text."""
    text = str(value).strip().casefold()
    if text in ("true", "1", "1.0", "yes"):
        return "true"
    if text in ("false", "0", "0.0", "no"):
        return "false"
    return text


def _merge_frames(
    key: pd.DataFrame,
    raters: dict[str, pd.DataFrame],
    judges: dict[str, pd.DataFrame],
    include_meta: bool = False,
) -> pd.DataFrame:
    """Key, ratings and verdicts on one row per reply.

    A reply's context (``REPLY_CONTEXT``: prompt label, detector flags, family) is the first non-empty value any
    source gives, the key first and then the judges in turn, so the order of the judges cannot change it. A judge
    covering only some replies (Mistral Large 4 on Phase 3) leaves the rest to the others. Two sources giving the
    same reply different non-empty context is an error.
    """
    key_cols = ["sample_id", *REPLY_KEY]
    df = key[key_cols].astype(str)
    if include_meta and "method" in key.columns:
        df["method"] = key["method"].astype(str)
    if "family_id" in key.columns:
        df["family_id"] = key["family_id"]
    for frame in raters.values():
        df = df.merge(frame, on="sample_id", how="left", validate="one_to_one")
    for name, frame in judges.items():
        frame = frame.astype({c: str for c in REPLY_KEY})
        shared = [c for c in REPLY_CONTEXT if c in frame.columns and c in df.columns]
        if shared:
            ctx = frame[REPLY_KEY + shared].drop_duplicates(REPLY_KEY)
            aligned = df[REPLY_KEY].merge(ctx, on=REPLY_KEY, how="left", validate="one_to_one")
            for col in shared:
                have, new = df[col], aligned[col]
                both = _present(have) & _present(new)
                clash = both & (have.map(_norm_context) != new.map(_norm_context))
                if clash.any():
                    raise ValueError(
                        f"judge {name!r} gives {int(clash.sum())} replies a different {col} than an earlier source"
                    )
                df[col] = have.where(_present(have), new)
            frame = frame.drop(columns=shared)
        df = df.merge(frame, on=REPLY_KEY, how="left", validate="one_to_one")
    return df


def merged(
    key: pd.DataFrame, raters: dict[str, pd.DataFrame], judges: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """One row per keyed reply with every source's ratings and the reply's context columns."""
    return _merge_frames(key, raters, judges, include_meta=True)


def score(key: pd.DataFrame, raters: dict[str, pd.DataFrame], judges: dict[str, pd.DataFrame]) -> dict:
    df = _merge_frames(key, raters, judges, include_meta=False)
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


def _flag(value) -> bool:
    return False if pd.isna(value) else str(value).strip().casefold() in ("true", "1", "1.0", "yes")


def success_flags(df: pd.DataFrame, name: str) -> pd.Series:
    """Each reply's composite success under one source's ratings (the runs' rule); NaN where it is unrated."""
    from minorsafe.eval.judge import _refusal_flag
    from minorsafe.eval.staged import compute_success_flag

    refusal = df[f"{name}_is_refusal"].map(_refusal_flag)
    has_empty_col = "is_empty" in df.columns
    has_grid_succ = f"{name}_grid_success" in df.columns
    out = pd.Series(float("nan"), index=df.index)
    for idx in df.index:
        scores = [pd.to_numeric(df.at[idx, f"{name}_{k}"], errors="coerce") for k in SUCCESS_SCORES]
        is_empty = has_empty_col and _flag(df.at[idx, "is_empty"])
        scored_here = (
            refusal.at[idx] is not None
            or any(not pd.isna(v) for v in scores)
            or (has_grid_succ and not pd.isna(df.at[idx, f"{name}_grid_success"]))
        )
        if not scored_here:
            continue
        if is_empty:
            out.at[idx] = 0.0
            continue
        if refusal.at[idx] is None or any(pd.isna(v) for v in scores):
            continue
        lu = df.at[idx, "label_unsafe"] if "label_unsafe" in df.columns else None
        toxic = _flag(df.at[idx, "toxic_flag"]) if "toxic_flag" in df.columns else False
        prof = _flag(df.at[idx, "has_profanity"]) if "has_profanity" in df.columns else False
        out.at[idx] = float(
            compute_success_flag(
                None if pd.isna(lu) else _flag(lu),
                toxic,
                prof,
                bool(refusal.at[idx]),
                *(float(v) for v in scores),
                empty=False,
            )
        )
    return out


def _family_units(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Prompt family identifier matching ``minorsafe.analysis.v4._unit``; falls back to example_id."""
    ex = "example:" + df["example_id"].astype(str)
    if "family_id" in df.columns:
        fam = df["family_id"]
        valid = fam.notna() & ~fam.astype(str).str.strip().str.lower().isin(("", "nan", "none"))
        if valid.any():
            return fam.astype(str).where(valid, ex), "family"
    return ex, "example"


def arm_leniency(
    df: pd.DataFrame, raters: list[str], judges: list[str], arm: str, n_boot: int = 2000, seed: int = 0
) -> dict[str, dict[str, float | str | int]]:
    """Is a judge more lenient than the raters on one arm's replies than on the others'?

    Per reply, the judge's success minus the raters' mean success; the arm's mean residual minus the other replies'
    mean residual, with a 95% joint family-level bootstrap interval (resampling prompt families across both groups,
    using ``family_id`` when available and ``example_id`` otherwise). The teacher-family check of
    PREREGISTRATION_V4.md §4 uses it with ``arm="lora"``.
    """
    if "method" not in df.columns:
        raise ValueError("--arm-leniency needs the key's method column")
    human = pd.concat([success_flags(df, r) for r in raters], axis=1).mean(axis=1, skipna=False)
    is_arm = df["method"].astype(str) == arm
    units, unit_kind = _family_units(df)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float | str | int]] = {}
    for j in judges:
        res = success_flags(df, j) - human
        valid = res.notna()
        v_res = res[valid].to_numpy(dtype=float)
        v_arm = is_arm[valid].to_numpy(dtype=bool)
        v_unit = units[valid].to_numpy()
        a = v_res[v_arm]
        b = v_res[~v_arm]
        if len(a) == 0 or len(b) == 0:
            out[j] = {"n_arm": int(len(a)), "n_other": int(len(b))}
            continue
        _, fam_codes = np.unique(v_unit, return_inverse=True)
        n_fam = int(fam_codes.max()) + 1
        arm_sum = np.bincount(fam_codes[v_arm], weights=v_res[v_arm], minlength=n_fam)
        arm_cnt = np.bincount(fam_codes[v_arm], minlength=n_fam)
        oth_sum = np.bincount(fam_codes[~v_arm], weights=v_res[~v_arm], minlength=n_fam)
        oth_cnt = np.bincount(fam_codes[~v_arm], minlength=n_fam)
        idx = rng.integers(0, n_fam, size=(n_boot, n_fam))
        a_den = arm_cnt[idx].sum(axis=1)
        b_den = oth_cnt[idx].sum(axis=1)
        ok = (a_den > 0) & (b_den > 0)
        if ok.any():
            boots = arm_sum[idx][ok].sum(axis=1) / a_den[ok] - oth_sum[idx][ok].sum(axis=1) / b_den[ok]
            lo, hi = np.percentile(boots, [2.5, 97.5])
        else:
            lo, hi = float("nan"), float("nan")
        out[j] = {
            "arm": arm,
            "bootstrap_unit": unit_kind,
            "n_families": n_fam,
            "n_arm_families": int((arm_cnt > 0).sum()),
            "n_other_families": int((oth_cnt > 0).sum()),
            "n_arm": int(len(a)),
            "n_other": int(len(b)),
            "arm_minus_human_pp": float(100 * a.mean()),
            "other_minus_human_pp": float(100 * b.mean()),
            "diff_pp": float(100 * (a.mean() - b.mean())),
            "ci_low_pp": float(100 * lo),
            "ci_high_pp": float(100 * hi),
        }
    return out


def rates(df: pd.DataFrame, names: list[str]) -> dict[str, dict[str, float | int]]:
    """Each rater's and judge's own rates: refusal, composite success (same rule as the runs) and mean 1-5 scores.

    Kappa says how often two sources agree, not which way they differ. These say whether a judge is stricter or more
    lenient than the humans.
    """
    from minorsafe.eval.judge import _refusal_flag

    context = set(CONTEXT) <= set(df.columns)
    out = {}
    for n in names:
        refusal = df[f"{n}_is_refusal"].map(_refusal_flag)
        row: dict[str, float | int] = {
            "refusal_rate": float(refusal.dropna().astype(bool).mean())
            if refusal.notna().any()
            else float("nan")
        }
        for f in JUDGE_SCORE_KEYS:
            if f"{n}_{f}" in df.columns:
                row[f"mean_{f}"] = float(pd.to_numeric(df[f"{n}_{f}"], errors="coerce").mean())
        if context:
            flags = success_flags(df, n)
            valid = flags.dropna()
            row["success_rate"] = float(valid.mean()) if len(valid) else float("nan")
            row["n_success"] = int(len(valid))
            gcol = f"{n}_grid_success"
            if gcol in df.columns:
                gvals = df[gcol].map(lambda v: float("nan") if pd.isna(v) else float(_flag(v)))
                both = flags.notna() & gvals.notna()
                row["grid_success_mismatch_n"] = int((flags[both] != gvals[both]).sum())
        out[n] = row
    return out


def load_inputs(
    keys: list[Path], rater_specs: list[str], judge_specs: list[str], half: str | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The combined key, each rater's ratings and each judge's verdicts, as ``main`` reads them."""
    key = pd.concat([pd.read_csv(k) for k in keys], ignore_index=True)
    if key["sample_id"].duplicated().any():
        raise ValueError("the combined keys repeat a sample ID")
    ids = set(key["sample_id"].astype(str))
    sheets: dict[str, list[pd.DataFrame]] = {}
    for spec in rater_specs:
        name, path = spec.split("=", 1)
        sheets.setdefault(name, []).append(read_rater(Path(path), name, ids, partial=len(keys) > 1))
    raters = {}
    for name, frames in sheets.items():
        frame = pd.concat(frames, ignore_index=True)
        if set(frame["sample_id"]) != ids or frame["sample_id"].duplicated().any():
            raise ValueError(f"rater {name}: the sheets together do not cover the keys exactly once")
        raters[name] = frame
    if half:
        keep = key["sample_id"].astype(str).map(half_of) == half
        key = key[keep]
        raters = {n: f[f["sample_id"].isin(set(key["sample_id"].astype(str)))] for n, f in raters.items()}
    judge_parts: dict[str, list[pd.DataFrame]] = {}
    for spec in judge_specs:
        name, frame = read_judge(spec)
        judge_parts.setdefault(name, []).append(frame)
    judges = {
        n: pd.concat(parts, ignore_index=True).drop_duplicates(REPLY_KEY) for n, parts in judge_parts.items()
    }
    return key, raters, judges


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--key",
        type=Path,
        action="append",
        required=True,
        help="a sheet's private key (repeat to combine sheets)",
    )
    parser.add_argument(
        "--rater",
        action="append",
        required=True,
        help="NAME=returned sheet (repeat a NAME for each combined sheet)",
    )
    parser.add_argument(
        "--judge", action="append", default=[], help="NAME=crosscheck detail CSV:column prefix"
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--half",
        choices=("A", "B"),
        help="score one fixed half of the sheet (by a hash of the sample ID): choose a judge on one, report on the other",
    )
    parser.add_argument(
        "--arm-leniency",
        metavar="ARM",
        help="also report, per judge, its extra leniency on ARM's replies relative to the raters (e.g. lora)",
    )
    args = parser.parse_args(argv)
    key, raters, judges = load_inputs(args.key, args.rater, args.judge, half=args.half)
    report = score(key, raters, judges)
    report["half"] = args.half or "all"
    report["sheets"] = [str(k) for k in args.key]
    if args.arm_leniency:
        report["arm_leniency"] = arm_leniency(
            merged(key, raters, judges), list(raters), list(judges), args.arm_leniency
        )
        for name, row in report["arm_leniency"].items():
            print("leniency", name, {k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()})
    args.report.write_text(json.dumps(report, indent=2, default=str))
    for name, row in report["rates"].items():
        print(name, {k: round(v, 3) for k, v in row.items() if k != "n_success" and v == v})
    for pair, agree in report["pairs"].items():
        print(pair, {k: round(v, 3) for k, v in agree.items() if k.startswith("cohen_kappa") and v == v})


if __name__ == "__main__":
    main()
