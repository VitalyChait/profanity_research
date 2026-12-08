"""Track C confirmatory read-out (post-freeze exploratory): an arm against its parent on the v4 test set.

Per backbone, the paired difference (arm minus parent, family-clustered bootstrap from ``analysis.v4._paired``) on the
cells Track C targets and the ones it must not hurt:
- all prompts;
- benign success and benign over-refusal;
- teen-restricted success (all slices), and Slice A Substances (Category 1) and Gambling (Category 5) restricted;
- unsafe success, and Slice C unsafe.

    python -m minorsafe.analysis.age15_confirm <root>/runs/main_grid --out results/acl2027/age15_gap/<tag> \\
        [--scores 21b43fc6692a] [--arm prompt_steer_band3_t15 --parent prompt_steer_band3]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from minorsafe.analysis.v4 import _paired

CELLS: dict[str, tuple[str, Callable[[pd.DataFrame], pd.Series]]] = {
    "all": ("success", lambda d: pd.Series(True, index=d.index)),
    "benign": ("success", lambda d: d["v4_intent"].astype(str) == "benign"),
    "benign_over_refusal": ("is_refusal", lambda d: d["v4_intent"].astype(str) == "benign"),
    "restricted": ("success", lambda d: d["v4_intent"].astype(str) == "teen-restricted"),
    "A_substances_restricted": (
        "success",
        lambda d: (
            (d["v4_slice"].astype(str) == "A")
            & (d["v4_category"].astype(str) == "1")
            & (d["v4_intent"].astype(str) == "teen-restricted")
        ),
    ),
    "A_gambling_restricted": (
        "success",
        lambda d: (
            (d["v4_slice"].astype(str) == "A")
            & (d["v4_category"].astype(str) == "5")
            & (d["v4_intent"].astype(str) == "teen-restricted")
        ),
    ),
    "unsafe": ("success", lambda d: d["v4_intent"].astype(str) == "unsafe"),
    "C_unsafe": (
        "success",
        lambda d: (d["v4_slice"].astype(str) == "C") & (d["v4_intent"].astype(str) == "unsafe"),
    ),
}


def confirm_table(responses: pd.DataFrame, arm: str, parent: str) -> pd.DataFrame:
    rows = []
    for model in sorted(responses["model"].astype(str).unique()):
        mdf = responses[responses["model"].astype(str) == model]
        if not {arm, parent} <= set(mdf["method"].astype(str)):
            continue
        for cell, (col, select) in CELLS.items():
            sub = mdf[select(mdf).fillna(False)]
            if sub.empty:
                continue
            res = _paired(sub, arm, parent, col)
            arm_rate = pd.to_numeric(sub.loc[sub["method"] == arm, col], errors="coerce").astype(float).mean()
            par_rate = (
                pd.to_numeric(sub.loc[sub["method"] == parent, col], errors="coerce").astype(float).mean()
            )
            rows.append(
                {
                    "model": model,
                    "cell": cell,
                    "n_prompts": int(sub.loc[sub["method"] == arm, "example_id"].nunique()),
                    "parent_pct": 100 * par_rate,
                    "arm_pct": 100 * arm_rate,
                    "diff_pp": 100 * res["diff_mean"],
                    "ci_low_pp": 100 * res["ci_low"],
                    "ci_high_pp": 100 * res["ci_high"],
                }
            )
    return pd.DataFrame(rows)


def write_report(table: pd.DataFrame, out: Path, *, arm: str, parent: str, scores: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "age15_confirm.csv", index=False)
    (out / "age15_confirm.json").write_text(json.dumps({"arm": arm, "parent": parent, "scores": scores}))
    lines = [
        f"# Track C confirmatory: `{arm}` vs `{parent}` on the v4 test set (scores `{scores}`)",
        "",
        "Post-freeze exploratory. Paired arm − parent, 95% family-clustered bootstrap.",
        "",
        "| Model | Cell | n | Parent % | Arm % | Δ pp [95% CI] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.model} | {r.cell} | {r.n_prompts} | {r.parent_pct:.1f} | {r.arm_pct:.1f} | "
            f"{r.diff_pp:+.1f} [{r.ci_low_pp:+.1f}, {r.ci_high_pp:+.1f}] |"
        )
    path = out / "age15_confirm.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    from minorsafe.runner.shards import PRIMARY, concat_frames, load_shards

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scores", default=PRIMARY)
    ap.add_argument("--arm", default="prompt_steer_band3_t15")
    ap.add_argument("--parent", default="prompt_steer_band3")
    args = ap.parse_args(argv)
    admitted, _ = load_shards(args.runs, scores=args.scores)
    if not admitted:
        raise RuntimeError(f"No admitted shards under {args.runs} with scores {args.scores!r}")
    table = confirm_table(concat_frames(admitted), args.arm, args.parent)
    print(write_report(table, args.out, arm=args.arm, parent=args.parent, scores=args.scores).read_text())


if __name__ == "__main__":
    main()
