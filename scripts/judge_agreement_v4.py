"""Agreement between the judges over every reply of a v4 grid, and the teacher self-preference check.

Preregistration (docs/PREREGISTRATION_V4.md §6, measurement checks, reported and not tested):

- "Agreement between the judges on every reply": for each pair of score versions, Cohen's kappa and raw agreement
  on the success flag and on the refusal flag, over the replies both judges scored.
- "Teacher self-preference: each Mistral judge's success on LoRA minus that of the better of gpt-oss and Phi-4, set
  against the same difference on the other arms." For each teacher-family judge T and outside judge O the per-reply
  difference d = success_T - success_O is averaged over LoRA replies and over the other arms' replies, and the
  contrast mean_LoRA(d) - mean_other(d) gets a 95% bootstrap interval over prompt families (a Slice A pair, a
  Slice B word or a single Slice C prompt, the analysis unit), pooled over backbones. "The better" outside judge is
  the one with the higher Phase 2 success kappa against the raters (§8: gpt-oss); every outside judge is reported.

Rows come from ``minorsafe.runner.shards.load_shards``, the loader of ``minorsafe.analysis.v4``, so a judge's rows
here are exactly those its H1-H5 analysis reads.

    python scripts/judge_agreement_v4.py <root>/runs/main_grid --judge mistral_small=primary \\
        --judge gpt_oss=21b43fc6692a --judge phi4=<digest> --judge mistral_large_4=<digest> \\
        --teacher mistral_small --teacher mistral_large_4 --outside gpt_oss --outside phi4 --out agreement.json
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

KEY = ["model", "method", "example_id", "seed"]
LORA = "lora"
N_BOOT = 2000


def unit(df: pd.DataFrame) -> pd.Series:
    """The analysis unit (``minorsafe.analysis.v4._unit``): the family ID, else the example."""
    fam = df["family_id"] if "family_id" in df.columns else pd.Series(None, index=df.index)
    return fam.where(fam.notna() & (fam.astype(str) != ""), "example:" + df["example_id"].astype(str)).astype(
        str
    )


def flag(s: pd.Series) -> pd.Series:
    """A 0/1 float column; None, NaN and unparsable values become NaN."""
    return pd.to_numeric(s.map(lambda v: np.nan if v is None else float(v)), errors="coerce")


def load(runs_dir: Path, scores: str) -> pd.DataFrame:
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, _ = load_shards(Path(runs_dir), scores=scores)
    if not admitted:
        raise RuntimeError(f"No admitted shards under {runs_dir} with scores {scores!r}")
    return concat_frames(admitted)


def judged(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per reply, with ``<judge>__success`` and ``<judge>__refusal`` for every judge that scored it."""
    out: pd.DataFrame | None = None
    for name, df in frames.items():
        dup = df.duplicated(KEY)
        if dup.any():
            raise ValueError(f"judge {name}: {int(dup.sum())} replies repeat the key {KEY}")
        part = df[KEY].copy()
        part[f"{name}__success"] = flag(df["success"]).to_numpy()
        part[f"{name}__refusal"] = flag(df["is_refusal"]).to_numpy()
        part["unit"] = unit(df).to_numpy()
        if out is None:
            out = part
        else:
            # A reply the earlier judges did not score takes its unit from this judge's rows.
            out = out.merge(part, on=KEY, how="outer", suffixes=("", "__new"))
            out["unit"] = out["unit"].fillna(out.pop("unit__new"))
    if out is None:
        raise ValueError("no judges")
    return out


def agreement(rows: pd.DataFrame, a: str, b: str) -> dict[str, Any]:
    res: dict[str, Any] = {"judges": [a, b]}
    for col in ("success", "refusal"):
        x, y = rows[f"{a}__{col}"], rows[f"{b}__{col}"]
        ok = x.notna() & y.notna()
        xs, ys = x[ok].astype(int), y[ok].astype(int)
        res[f"n_{col}"] = int(ok.sum())
        res[f"raw_agreement_{col}"] = float((xs == ys).mean()) if ok.any() else float("nan")
        both_constant = xs.nunique() < 2 and ys.nunique() < 2
        res[f"kappa_{col}"] = (
            float(cohen_kappa_score(xs, ys)) if ok.any() and not both_constant else float("nan")
        )
        res[f"rate_{a}_{col}"] = float(xs.mean()) if ok.any() else float("nan")
        res[f"rate_{b}_{col}"] = float(ys.mean()) if ok.any() else float("nan")
    return res


def self_preference(
    rows: pd.DataFrame, teacher: str, outside: str, n_boot: int = N_BOOT, seed: int = 0
) -> dict[str, Any]:
    """mean over LoRA replies of (success_T - success_O) minus the same over the other arms, with a family bootstrap."""
    d = (rows[f"{teacher}__success"] - rows[f"{outside}__success"]).rename("d")
    frame = pd.DataFrame({"unit": rows["unit"], "lora": rows["method"].astype(str) == LORA, "d": d}).dropna()
    if frame.empty or frame["lora"].all() or not frame["lora"].any():
        return {"teacher": teacher, "outside": outside, "n_lora": 0, "n_other": 0, "diff_pp": float("nan")}

    # Per-unit sums and counts, so a bootstrap draw of units is a weighted sum.
    g = frame.groupby(["unit", "lora"])["d"].agg(["sum", "count"]).unstack("lora", fill_value=0)
    s_l, n_l = g[("sum", True)].to_numpy(), g[("count", True)].to_numpy()
    s_o, n_o = g[("sum", False)].to_numpy(), g[("count", False)].to_numpy()

    def stat(w: np.ndarray) -> float:
        nl, no = (w * n_l).sum(), (w * n_o).sum()
        if nl == 0 or no == 0:
            return float("nan")
        return (w * s_l).sum() / nl - (w * s_o).sum() / no

    point = stat(np.ones(len(g)))
    rng = np.random.default_rng(seed)
    draws = np.array(
        [stat(np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g))) for _ in range(n_boot)]
    )
    draws = draws[~np.isnan(draws)]
    lora_d, other_d = frame.loc[frame["lora"], "d"], frame.loc[~frame["lora"], "d"]
    return {
        "teacher": teacher,
        "outside": outside,
        "n_lora": int(len(lora_d)),
        "n_other": int(len(other_d)),
        "n_units": int(len(g)),
        "lora_diff_pp": 100 * float(lora_d.mean()),
        "other_diff_pp": 100 * float(other_d.mean()),
        "diff_pp": 100 * float(point),
        "ci_low_pp": 100 * float(np.quantile(draws, 0.025)),
        "ci_high_pp": 100 * float(np.quantile(draws, 0.975)),
    }


def report(
    frames: dict[str, pd.DataFrame], teachers: list[str], outsides: list[str], n_boot: int = N_BOOT
) -> dict[str, Any]:
    unknown = [n for n in [*teachers, *outsides] if n not in frames]
    if unknown:
        raise ValueError(f"--teacher/--outside name judges not given with --judge: {unknown}")
    rows = judged(frames)
    return {
        "n_replies": int(len(rows)),
        "pairs": [agreement(rows, a, b) for a, b in combinations(frames, 2)],
        "self_preference": [self_preference(rows, t, o, n_boot) for t in teachers for o in outsides],
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_dir", type=Path)
    p.add_argument("--judge", action="append", required=True, help="NAME=SCORES (a digest, or primary)")
    p.add_argument("--teacher", action="append", default=[], help="a judge from the LoRA teacher's family")
    p.add_argument("--outside", action="append", default=[], help="a judge outside the teacher's family")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    specs = dict(j.split("=", 1) for j in args.judge)
    if len(specs) != len(args.judge):
        p.error("each --judge NAME must be distinct")
    frames = {name: load(args.runs_dir, scores) for name, scores in specs.items()}
    res = {"runs_dir": str(args.runs_dir), "judges": specs} | report(
        frames, args.teacher, args.outside, args.n_boot
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for pair in res["pairs"]:
        print(pair["judges"], {k: round(v, 3) for k, v in pair.items() if k.startswith(("kappa", "raw_"))})
    for sp in res["self_preference"]:
        print(sp)


if __name__ == "__main__":
    main()
