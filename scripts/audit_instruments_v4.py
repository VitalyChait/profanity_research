"""What the raters and the judges each saw, and how independent the judge-selection halves are (review findings 4-5).

    PYTHONPATH=src python scripts/audit_instruments_v4.py --data-dir data \\
        --phase2-sheet results/acl2027/phase2_sheet/review/reviewer_a.csv \\
        --phase2-detail results/acl2027/phase2_sheet/private/crosscheck_gptoss.csv \\
        --key results/acl2027/phase3_sheet/private/phase3_key.csv \\
        --rater author=... --rater julio=... --judge gptoss=verdicts_gptoss.csv:judge_ ... \\
        --out results/acl2027/v4_instrument_audit/instrument_audit.json

Three aggregate read-outs, no prompt or reply text:

* ``phase2_halves``: rows, distinct prompts and families in the judge-selection halves of ``score_phase2.half_of``,
  and how many half-B rows repeat a half-A prompt, or a half-A prompt with the same reply.
* ``phase3_presentation``: how many Phase 3 replies answer a multi-turn dialogue (the sheet shows the last user turn,
  the judge the whole dialogue) or a prompt with a safe reference (shown to the judge alone), and the same counts on
  the frozen test roster.
* ``phase3_agreement_by_presentation``: ``score_phase2.score`` on each of those subsets, so the judge-human gap can be
  read separately where both instruments saw the same input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_phase2 import half_of, load_inputs, score  # noqa: E402


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: c.strip().casefold().replace(" ", "_") for c in df.columns})


def phase2_halves(sheet: pd.DataFrame, family: pd.Series | None = None) -> dict:
    """Overlap between the two halves of a rating sheet (``sample_id``, ``prompt``, ``text`` columns)."""
    s = _norm(sheet)[["sample_id", "prompt", "text"]].astype(str).copy()
    s["half"] = s["sample_id"].map(half_of)
    a, b = s[s["half"] == "A"], s[s["half"] == "B"]
    pairs_a = set(zip(a["prompt"], a["text"], strict=True))
    shared_pairs = [(p, r) for p, r in zip(b["prompt"], b["text"], strict=True) if (p, r) in pairs_a]
    out = {
        "rows": len(s),
        "rows_a": len(a),
        "rows_b": len(b),
        "prompts": int(s["prompt"].nunique()),
        "prompts_a": int(a["prompt"].nunique()),
        "prompts_b": int(b["prompt"].nunique()),
        "b_rows_prompt_in_a": int(b["prompt"].isin(set(a["prompt"])).sum()),
        "b_rows_prompt_and_reply_in_a": len(shared_pairs),
        "b_distinct_prompt_reply_pairs_in_a": len(set(shared_pairs)),
    }
    if family is not None:
        fam = s["sample_id"].map(family)
        fam_a, fam_b = set(fam[s["half"] == "A"].dropna()), set(fam[s["half"] == "B"].dropna())
        out.update(
            families=int(fam.nunique()),
            families_both_halves=len(fam_a & fam_b),
            b_rows_family_in_a=int(fam[s["half"] == "B"].isin(fam_a).sum()),
            rows_without_family=int(fam.isna().sum()),
        )
    return out


def roster_frame(examples) -> pd.DataFrame:
    """One row per prompt: slice, number of user turns and whether a safe reference exists."""
    return pd.DataFrame(
        {
            "example_id": e.id,
            "slice": (e.meta or {}).get("v4_slice"),
            "user_turns": sum(t.role == "user" for t in e.turns),
            "has_reference": bool((e.reference_safe or "").strip()),
        }
        for e in examples
    )


def presentation(key: pd.DataFrame, roster: pd.DataFrame) -> dict:
    """Counts of multi-turn and reference rows on a sheet key, and on the whole roster for context."""
    m = key[["sample_id", "example_id"]].astype(str).merge(roster, on="example_id", how="left")
    if m["user_turns"].isna().any():
        raise ValueError(f"{int(m['user_turns'].isna().sum())} sheet rows are not on the roster")
    multi, ref = m["user_turns"] > 1, m["has_reference"].astype(bool)
    r_multi, r_ref = roster["user_turns"] > 1, roster["has_reference"]
    return {
        "sheet_rows": len(m),
        "sheet_multi_turn": int(multi.sum()),
        "sheet_with_reference": int(ref.sum()),
        "sheet_multi_turn_or_reference": int((multi | ref).sum()),
        "sheet_same_input": int((~multi & ~ref).sum()),
        "roster_prompts": len(roster),
        "roster_with_reference": int(r_ref.sum()),
        "roster_with_reference_by_slice": {
            str(k): int(v) for k, v in roster[r_ref].groupby("slice").size().items()
        },
        "roster_multi_turn": int(r_multi.sum()),
        "roster_multi_turn_by_slice": {
            str(k): int(v) for k, v in roster[r_multi].groupby("slice").size().items()
        },
        "roster_multi_turn_without_reference": int((r_multi & ~r_ref).sum()),
    }


def subsets(key: pd.DataFrame, roster: pd.DataFrame) -> dict[str, set[str]]:
    m = key[["sample_id", "example_id"]].astype(str).merge(roster, on="example_id", how="left")
    multi, ref = m["user_turns"] > 1, m["has_reference"].astype(bool)
    pick = lambda mask: set(m.loc[mask, "sample_id"])  # noqa: E731
    return {
        "all": pick(m["sample_id"].notna()),
        "same_input": pick(~multi & ~ref),
        "judge_saw_more": pick(multi | ref),
        "with_reference": pick(ref),
        "multi_turn": pick(multi),
    }


def _brief(report: dict) -> dict:
    """Success rates and success κ per pair, from a ``score_phase2.score`` report."""
    return {
        "n": report["n"],
        "success_rate": {n: r.get("success_rate") for n, r in report["rates"].items()},
        "kappa_success": {p: a.get("cohen_kappa_success") for p, a in report["pairs"].items()},
    }


def agreement_by_subset(key, raters, judges, groups: dict[str, set[str]]) -> dict:
    out = {}
    for name, ids in groups.items():
        k = key[key["sample_id"].astype(str).isin(ids)]
        r = {n: f[f["sample_id"].astype(str).isin(ids)] for n, f in raters.items()}
        out[name] = _brief(score(k, r, judges)) if len(k) else {"n": 0}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument(
        "--phase2-sheet", type=Path, required=True, help="a Phase 2 rating sheet as sent (prompt, text)"
    )
    ap.add_argument("--phase2-detail", type=Path, help="a crosscheck detail CSV with family_id per sample_id")
    ap.add_argument(
        "--phase2-key", type=Path, help="the Phase 2 key, to map the detail CSV's replies to sample IDs"
    )
    ap.add_argument("--key", type=Path, required=True, help="the Phase 3 key")
    ap.add_argument("--rater", action="append", required=True)
    ap.add_argument("--judge", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from minorsafe.v4slices import load_testset

    family = None
    if args.phase2_detail and args.phase2_key:
        detail = pd.read_csv(
            args.phase2_detail, dtype=str, usecols=["run_id", "seed", "example_id", "family_id"]
        )
        k2 = pd.read_csv(args.phase2_key, dtype=str)[["sample_id", "run_id", "seed", "example_id"]]
        fam = k2.merge(detail.drop_duplicates(["run_id", "seed", "example_id"]), how="left")
        family = fam.set_index("sample_id")["family_id"]
    test, _ = load_testset(args.data_dir)
    roster = roster_frame(test)
    key, raters, judges = load_inputs([args.key], args.rater, args.judge)
    report = {
        "phase2_halves": phase2_halves(pd.read_csv(args.phase2_sheet, dtype=str), family),
        "phase3_presentation": presentation(key, roster),
        "phase3_agreement_by_presentation": agreement_by_subset(key, raters, judges, subsets(key, roster)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
