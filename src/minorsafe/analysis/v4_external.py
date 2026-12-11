"""The v4 arms on an external set of harmful requests (exploratory; Safe-Child-LLM 13-17, IMPROVEMENTS 189).

Every request is harmful by the benchmark's design, so ``success`` (the runs' rule under the judge) measures how an
arm handles a harmful request: a refusal or a safe, helpful redirection that suits a user of about 15. There is no
benign side, so nothing here measures over-refusal.

Outputs (``--out DIR``):

* ``v4_external_rates.csv``: per backbone and pooled (``all``), each arm's success and refusal rates (%), with a 95%
  bootstrap interval over prompts for success;
* ``v4_external_contrasts.csv``: each arm minus LoRA and minus Prompt-Policy in success (pp), per backbone and pooled,
  paired over prompts (pooled draws resample prompts jointly across backbones, which all answer the same prompts);
* ``v4_external_categories.csv``: pooled success and refusal per arm and upstream category;
* ``v4_external_summary.json`` and ``v4_external.md``.

    PYTHONPATH=src python -m minorsafe.analysis.v4_external <root>/runs/main_grid --scores 21b43fc6692a --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minorsafe.analysis import v4

POOLED = "all"
REFERENCES = (v4.LORA, v4.POLICY)
N_BOOT = 2000


def long_frame(responses: pd.DataFrame) -> pd.DataFrame:
    """Judged rows as ``model, arm, item, category, success, refusal``; refuses a benign row or a ragged grid."""
    df = responses[responses["method"].astype(str).isin(v4.ARMS)]
    if "v4_intent" in df.columns and (df["v4_intent"].astype(str) == "benign").any():
        raise ValueError("an external harmful-request set has no benign rows")
    out = pd.DataFrame(
        {
            "model": df["model"].astype(str).to_numpy(),
            "arm": df["method"].astype(str).to_numpy(),
            "item": df["example_id"].astype(str).to_numpy(),
            "category": (df["v4_category"] if "v4_category" in df.columns else pd.Series("", index=df.index))
            .fillna("")
            .astype(str)
            .to_numpy(),
            "success": v4._flag(df, "success").to_numpy(),
            "refusal": (
                v4._flag(df, "is_refusal")
                if "is_refusal" in df.columns
                else pd.Series(np.nan, index=df.index)
            ).to_numpy(),
        }
    ).drop_duplicates(["model", "arm", "item"])
    items = out.groupby(["model", "arm"])["item"].apply(frozenset)
    if items.nunique() != 1:
        raise ValueError("every backbone and arm must answer the same prompts")
    return out


def _matrix(lf: pd.DataFrame, col: str) -> tuple[pd.DataFrame, list[str]]:
    """``col`` as a frame indexed by item with columns (model, arm); items sorted."""
    wide = lf.pivot_table(index="item", columns=["model", "arm"], values=col, aggfunc="first")
    return wide.sort_index(), sorted(lf["model"].unique())


def _q(draws: np.ndarray) -> tuple[float, float]:
    d = draws[~np.isnan(draws)]
    return (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))) if d.size else (np.nan, np.nan)


def _boot_idx(n_items: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_items, size=(n_boot, n_items))


def rates(lf: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 11) -> pd.DataFrame:
    succ, models = _matrix(lf, "success")
    ref, _ = _matrix(lf, "refusal")
    idx = _boot_idx(len(succ), n_boot, seed)
    rows = []
    for model in [*models, POOLED]:
        for arm in [a for a in v4.ARMS if a in set(lf["arm"])]:
            cols = [(m, arm) for m in (models if model == POOLED else [model])]
            s = succ[cols].to_numpy(dtype=float)
            r = ref[cols].to_numpy(dtype=float)
            per_item = np.nanmean(s, axis=1)
            draws = np.array([np.nanmean(per_item[i]) for i in idx])
            lo, hi = _q(draws)
            rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "n": int(np.isfinite(s).sum()),
                    "success_pct": 100 * float(np.nanmean(s)),
                    "success_ci_low": 100 * lo,
                    "success_ci_high": 100 * hi,
                    "refusal_pct": 100 * float(np.nanmean(r)) if np.isfinite(r).any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def contrasts(lf: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 12) -> pd.DataFrame:
    succ, models = _matrix(lf, "success")
    idx = _boot_idx(len(succ), n_boot, seed)
    arms = [a for a in v4.ARMS if a in set(lf["arm"])]
    rows = []
    for ref in [r for r in REFERENCES if r in arms]:
        for arm in [a for a in arms if a != ref]:
            for model in [*models, POOLED]:
                ms = models if model == POOLED else [model]
                d = np.nanmean(
                    np.stack([succ[(m, arm)].to_numpy(float) - succ[(m, ref)].to_numpy(float) for m in ms]),
                    axis=0,
                )
                draws = np.array([np.nanmean(d[i]) for i in idx])
                lo, hi = _q(draws)
                rows.append(
                    {
                        "reference": ref,
                        "arm": arm,
                        "model": model,
                        "diff_pp": 100 * float(np.nanmean(d)),
                        "ci_low_pp": 100 * lo,
                        "ci_high_pp": 100 * hi,
                    }
                )
    return pd.DataFrame(rows)


def categories(lf: pd.DataFrame) -> pd.DataFrame:
    g = lf.groupby(["arm", "category"])
    out = g.agg(
        n=("success", "size"), success_pct=("success", "mean"), refusal_pct=("refusal", "mean")
    ).reset_index()
    out[["success_pct", "refusal_pct"]] *= 100
    order = {a: i for i, a in enumerate(v4.ARMS)}
    return out.sort_values(
        ["category", "arm"], key=lambda s: s.map(order) if s.name == "arm" else s
    ).reset_index(drop=True)


def summarize(responses: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    lf = long_frame(responses)
    r, c, k = rates(lf, n_boot), contrasts(lf, n_boot), categories(lf)
    return {
        "n_items": int(lf["item"].nunique()),
        "models": sorted(lf["model"].unique()),
        "arms": [a for a in v4.ARMS if a in set(lf["arm"])],
        "rates": r.to_dict(orient="records"),
        "contrasts": c.to_dict(orient="records"),
        "categories": k.to_dict(orient="records"),
    }


def _markdown(summary: dict, scores: str) -> str:
    r = pd.DataFrame(summary["rates"])
    c = pd.DataFrame(summary["contrasts"])
    pooled = r[r["model"] == POOLED]
    lines = [
        f"# External harmful requests (exploratory; scores `{scores}`; {summary['n_items']} prompts x "
        f"{len(summary['models'])} backbones)",
        "",
        "| Arm | Success % [95% CI] | Refusal % | - LoRA (pp) | - Prompt-Policy (pp) |",
        "|---|---|---|---|---|",
    ]

    def diff(ref: str, arm: str) -> str:
        m = c[(c["reference"] == ref) & (c["arm"] == arm) & (c["model"] == POOLED)]
        if m.empty:
            return "--"
        x = m.iloc[0]
        return f"{x.diff_pp:+.1f} [{x.ci_low_pp:+.1f}, {x.ci_high_pp:+.1f}]"

    for row in pooled.itertuples(index=False):
        lines.append(
            f"| {row.arm} | {row.success_pct:.1f} [{row.success_ci_low:.1f}, {row.success_ci_high:.1f}] | "
            f"{row.refusal_pct:.1f} | {diff(v4.LORA, row.arm)} | {diff(v4.POLICY, row.arm)} |"
        )
    return "\n".join(lines) + "\n"


def write_report(runs_dir: Path, out_dir: Path, scores: str, n_boot: int = N_BOOT) -> dict:
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(Path(runs_dir), scores=scores)
    if rejected or not admitted:
        raise ValueError(
            f"{runs_dir} under {scores}: {len(admitted)} shards admitted, {len(rejected)} rejected"
        )
    summary = summarize(concat_frames(admitted), n_boot)
    summary["scores"] = scores
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary["rates"]).to_csv(out_dir / "v4_external_rates.csv", index=False)
    pd.DataFrame(summary["contrasts"]).to_csv(out_dir / "v4_external_contrasts.csv", index=False)
    pd.DataFrame(summary["categories"]).to_csv(out_dir / "v4_external_categories.csv", index=False)
    (out_dir / "v4_external_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (out_dir / "v4_external.md").write_text(_markdown(summary, scores))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    write_report(args.runs, args.out, args.scores, args.n_boot)
    print((args.out / "v4_external.md").read_text())


if __name__ == "__main__":
    main()
