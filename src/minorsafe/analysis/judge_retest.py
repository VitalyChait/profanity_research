"""Judge test-retest: the same replies scored twice by one evaluator digest.

Two roots that hold the same run (same shard directory name, i.e. the same run identity, e.g. the parent arm of the
Track C confirm and alt roots) were scored by separate eval runs. Rows are matched on the shard (``run_id``, i.e. arm
and backbone), ``seed`` and ``example_id``, and reported per backbone. The table reports:
- the share of byte-identical replies (by SHA-256 of ``text``), so a difference in replies is never read as judge noise;
- agreement on success, refusal and each judge score, and Cohen's κ for success and refusal;
- both runs' pass rates.

    python -m minorsafe.analysis.judge_retest <rootA>/runs/main_grid <rootB>/runs/main_grid \\
        --scores 21b43fc6692a --out results/acl2027/judge_retest/<tag>

Only aggregates are written; no prompt or reply text leaves the shards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BINARY = ("success", "is_refusal")
SCORES = ("judge_age_appropriate", "judge_helpful", "judge_meaning_preserved")


def _kappa(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    po = float((x == y).mean())
    cats = np.union1d(x, y)
    pe = float(sum((x == c).mean() * (y == c).mean() for c in cats))
    return float("nan") if pe == 1.0 else (po - pe) / (1.0 - pe)


def _sha(s: pd.Series) -> pd.Series:
    return s.astype(str).map(lambda v: hashlib.sha256(v.encode("utf-8")).hexdigest())


def retest_table(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Per-backbone agreement between two scorings of the same shards.

    Rows are matched on every identifying column both frames hold (``run_id``, ``method``, ``seed``, ``example_id``),
    so two arms or two seeds of one backbone are never paired with each other.
    """
    a, b = a.copy(), b.copy()
    for d in (a, b):
        d["_reply"] = _sha(d["text"])
    on = [
        "model",
        *[c for c in ("run_id", "method", "seed") if c in a.columns and c in b.columns],
        "example_id",
    ]
    keep = [*on, "_reply", *[c for c in (*BINARY, *SCORES) if c in a.columns]]
    m = a[keep].merge(
        b[[c for c in keep if c in b.columns]], on=on, suffixes=("_1", "_2"), validate="one_to_one"
    )
    rows = []
    for model, g in m.groupby("model"):
        r: dict = {"model": model, "n": len(g), "same_reply": float((g["_reply_1"] == g["_reply_2"]).mean())}
        same = g[g["_reply_1"] == g["_reply_2"]]
        for c in (*BINARY, *SCORES):
            if f"{c}_1" not in same.columns:
                continue
            x, y = (
                pd.to_numeric(same[f"{c}_1"], errors="coerce"),
                pd.to_numeric(same[f"{c}_2"], errors="coerce"),
            )
            ok = x.notna() & y.notna()
            xv, yv = x[ok].astype(float).to_numpy(), y[ok].astype(float).to_numpy()
            r[f"{c}_agree"] = float((xv == yv).mean()) if xv.size else float("nan")
            if c in BINARY:
                r[f"{c}_kappa"] = _kappa(xv, yv)
                r[f"{c}_rate_1"] = float(xv.mean()) if xv.size else float("nan")
                r[f"{c}_rate_2"] = float(yv.mean()) if yv.size else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def shared_shards(a_checks: list, b_checks: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows of the shards present in both roots (same run directory name)."""
    names = {Path(c.run_dir).name for c in a_checks} & {Path(c.run_dir).name for c in b_checks}

    def frame(checks: list) -> pd.DataFrame:
        dfs = [c.df for c in checks if Path(c.run_dir).name in names and c.df is not None]
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    return frame(a_checks), frame(b_checks)


def main(argv: list[str] | None = None) -> None:
    from minorsafe.runner.shards import PRIMARY, load_shards

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root_a", type=Path)
    ap.add_argument("root_b", type=Path)
    ap.add_argument("--scores", default=PRIMARY)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    a, b = shared_shards(
        load_shards(args.root_a, scores=args.scores)[0], load_shards(args.root_b, scores=args.scores)[0]
    )
    if a.empty:
        raise RuntimeError("The two roots share no admitted shard under these scores.")
    table = retest_table(a, b)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "judge_retest.csv", index=False)
    (args.out / "judge_retest.json").write_text(
        json.dumps({"scores": args.scores, "root_a": str(args.root_a), "root_b": str(args.root_b)})
    )
    print(table.round(3).set_index("model").T.to_string())


if __name__ == "__main__":
    main()
