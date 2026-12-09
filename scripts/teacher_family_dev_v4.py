"""The development-data judge-family check behind the Discussion's second finding (main_v4.tex, "Two findings").

On the Phase 2 development run (``method_comparison_v4dev_phase2_dev``, 2,160 replies: 9 arms x 4 backbones x 60
prompts), a judge from the LoRA teacher's family (Mistral-Small, ``primary``) and a family-free judge (Phi-4,
``7d515462d200``) scored every reply. Two read-outs, each under the estimand of what it describes:

* ``per_arm``: the judges' success difference d = success_teacher - success_outside per arm, in points. ``reply``
  averages d over the arm's replies, as the preregistered teacher self-preference check does (PREREGISTRATION_V4.md
  §6, ``scripts/judge_agreement_v4.py``); ``family`` averages family means within each backbone, then backbones.
* ``steer_minus_lora``: Steer-Ortho's success minus LoRA's per backbone under each judge. ``family`` is H1's
  estimand (``minorsafe.analysis.v4``: family means, then their mean); ``reply`` is the plain reply mean.

The paper quotes the ``reply`` leniency (LoRA +4.6, other arms -2.1 to +3.3) and the ``family`` contrast (Llama-3.2-1B
-6.7 under the teacher's family, +4.1 under Phi-4). No prompt or reply text is read or written.

    PYTHONPATH=src python scripts/teacher_family_dev_v4.py results/method_comparison_v4dev_phase2_dev/runs/pilot \\
        --teacher primary --outside 7d515462d200 --out results/acl2027/teacher_family_dev/teacher_family_dev.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from minorsafe.analysis import v4
from minorsafe.runner.shards import load_shards

KEY = ["model", "method", "example_id"]
LORA, STEER = "lora", "steer_ortho"


def _rows(runs: Path, scores: str) -> pd.DataFrame:
    admitted, rejected = load_shards(runs, scores=scores)
    if not admitted or rejected:
        raise SystemExit(f"{runs} under {scores}: {len(admitted)} shards admitted, {len(rejected)} rejected")
    df = pd.concat([c.df for c in admitted], ignore_index=True)
    return df.assign(unit=v4._unit(df), s=df["success"].astype(float))


def _family_mean(df: pd.DataFrame, col: str, by: list[str]) -> pd.Series:
    """Mean of family means within each (model, *by) cell."""
    return df.groupby(["model", *by, "unit"])[col].mean().groupby(["model", *by]).mean()


def check(teacher: pd.DataFrame, outside: pd.DataFrame) -> dict:
    m = teacher[[*KEY, "unit", "s"]].merge(
        outside[[*KEY, "s"]], on=KEY, suffixes=("_t", "_o"), validate="one_to_one"
    )
    if len(m) != len(teacher) or len(m) != len(outside):
        raise ValueError(
            f"the judges scored different replies: {len(teacher)}, {len(outside)}, {len(m)} shared"
        )
    m["d"] = m["s_t"] - m["s_o"]
    reply = 100 * m.groupby("method")["d"].mean()
    family = 100 * _family_mean(m, "d", ["method"]).groupby("method").mean()
    per_arm = {
        a: {"reply": round(float(reply[a]), 2), "family": round(float(family[a]), 2)}
        for a in sorted(reply.index)
    }
    steer: dict[str, dict] = {}
    for model, g in m.groupby("model"):
        cell: dict[str, dict] = {}
        for judge in ("t", "o"):
            col = f"s_{judge}"
            r = g.groupby("method")[col].mean()
            f = _family_mean(g, col, ["method"]).droplevel(0)
            cell["teacher" if judge == "t" else "outside"] = {
                "reply": round(100 * float(r[STEER] - r[LORA]), 2),
                "family": round(100 * float(f[STEER] - f[LORA]), 2),
            }
        steer[str(model)] = cell
    others = {k: v for k, v in per_arm.items() if k != LORA}
    return {
        "n_replies": int(len(m)),
        "n_per_cell": sorted(int(x) for x in m.groupby(["model", "method"]).size().unique()),
        "per_arm": per_arm,
        "lora_reply": per_arm[LORA]["reply"],
        "others_reply_range": [
            min(v["reply"] for v in others.values()),
            max(v["reply"] for v in others.values()),
        ],
        "lora_family": per_arm[LORA]["family"],
        "others_family_range": [
            min(v["family"] for v in others.values()),
            max(v["family"] for v in others.values()),
        ],
        "steer_minus_lora": steer,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--teacher", required=True, help="score version of the teacher-family judge")
    ap.add_argument("--outside", required=True, help="score version of the family-free judge")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    report = check(_rows(args.runs, args.teacher), _rows(args.runs, args.outside))
    report.update(runs=str(args.runs), teacher=args.teacher, outside=args.outside)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
