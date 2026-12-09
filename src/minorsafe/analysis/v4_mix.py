"""How the preferred arm depends on the request mix (exploratory; not preregistered).

An overall success rate fixes one mix of benign and teen-restricted-or-unsafe requests: the test set's. Two arms that
trade benign helpfulness against restricted handling can swap order under another mix. For a benign share ``w``, an
arm's success is ``w * s_benign + (1 - w) * s_restricted``, where each rate weights the group's requests equally. The
difference between two arms is then linear in ``w``:

    D(w) = w * d_benign + (1 - w) * d_restricted

and the arms swap at ``w* = d_restricted / (d_restricted - d_benign)`` when ``d_benign`` and ``d_restricted`` differ
in sign. Uncertainty comes from a paired bootstrap over prompt families, resampled jointly across backbones (every
backbone answers the same families), so a Slice A pair's two sides stay together.

Outputs (``--out DIR``):

* ``v4_mix_curves.csv``: per comparison and backbone (and pooled), ``D(w)`` with a pointwise 95% interval on a grid of
  ``w``;
* ``v4_mix_crossovers.csv``: ``d_benign`` and ``d_restricted`` with intervals, ``w*``, the share of bootstrap draws
  with a crossover inside [0, 1], and ``w*``'s 2.5% and 97.5% quantiles among those draws;
* ``v4_mix.md``: the crossovers in prose-ready form.

Input is either a v4 grid (``runs``, with ``--scores``) or a text-free long table (``--table``, one row per judged
reply, columns ``unit``, ``model``, ``arm``, ``benign`` (bool) and ``success``), e.g. a matched head-to-head's
item-level verdicts with arms unblinded.

    PYTHONPATH=src python -m minorsafe.analysis.v4_mix <root>/runs/main_grid --scores 21b43fc6692a --out DIR
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from minorsafe.analysis import v4

POOLED = "all"
# Comparisons ``(a, b)`` read as a minus b: every arm against Prompt-Policy, and the steering hypothesis' pair.
DEFAULT_COMPARISONS = tuple((a, v4.POLICY) for a in v4.ARMS if a != v4.POLICY) + ((v4.STEER, v4.LORA),)
GRID = np.round(np.linspace(0.0, 1.0, 101), 2)


def long_frame(responses: pd.DataFrame) -> pd.DataFrame:
    """A v4 grid's judged rows as ``unit, model, arm, item, benign, success``."""
    df = responses[responses["method"].astype(str).isin(v4.ARMS)]
    intent = df["v4_intent"].astype(str)
    if not intent.isin(["benign", "teen-restricted", "unsafe"]).all():
        raise ValueError(
            f"unexpected v4_intent values: {sorted(set(intent) - {'benign', 'teen-restricted', 'unsafe'})}"
        )
    return pd.DataFrame(
        {
            "unit": v4._unit(df).to_numpy(),
            "model": df["model"].astype(str).to_numpy(),
            "arm": df["method"].astype(str).to_numpy(),
            "item": df["example_id"].astype(str).to_numpy(),
            "benign": (intent == "benign").to_numpy(),
            "success": v4._flag(df, "success").to_numpy(),
        }
    )


def _paired(long: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Per (model, item): success(a) - success(b), with the item's unit and group."""
    key = ["model", "item"]
    sa = long[long["arm"] == a].set_index(key)
    sb = long[long["arm"] == b].set_index(key)
    if sa.index.duplicated().any() or sb.index.duplicated().any():
        raise ValueError("one reply per (model, arm, item) is required")
    j = sa[["unit", "benign", "success"]].join(
        sb[["success"]].rename(columns={"success": "success_b"}), how="inner"
    )
    if len(j) != len(sa) or len(j) != len(sb):
        raise ValueError(f"{a} and {b} answered different items ({len(sa)}, {len(sb)}, {len(j)} shared)")
    if j[["success", "success_b"]].isna().any().any():
        raise ValueError(f"{int(j[['success', 'success_b']].isna().any(axis=1).sum())} unjudged replies")
    return j.assign(d=j["success"] - j["success_b"]).reset_index()


def _unit_sums(p: pd.DataFrame, units: list[str]) -> np.ndarray:
    """(units x 4) sums: benign difference, benign count, restricted difference, restricted count."""
    g = p.groupby(["unit", "benign"])["d"].agg(["sum", "count"]).unstack("benign", fill_value=0)
    out = np.zeros((len(units), 4))
    g = g.reindex(units, fill_value=0)
    for col, flag in ((0, True), (2, False)):
        if ("sum", flag) in g.columns:
            out[:, col] = g[("sum", flag)].to_numpy()
            out[:, col + 1] = g[("count", flag)].to_numpy()
    return out


def _crossover(db: np.ndarray, dr: np.ndarray) -> np.ndarray:
    """``w*`` where ``D(w)`` changes sign, else NaN. The signs must be strictly opposite: a zero difference means the
    arms tie at that end of the mix (w = 0 or 1) without changing order, which is no swap. Strictly opposite signs
    put ``w*`` strictly inside (0, 1)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        w = dr / (dr - db)
    return np.where(np.sign(db) * np.sign(dr) < 0, w, np.nan)


def compare(
    long: pd.DataFrame,
    comparisons=DEFAULT_COMPARISONS,
    n_boot: int = v4.N_BOOT,
    seed: int = 13,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, cross = [], []
    arms = set(long["arm"])
    units = sorted(long["unit"].unique())
    idx = np.random.default_rng(seed).integers(0, len(units), size=(n_boot, len(units)))
    models = sorted(long["model"].unique())
    for a, b in comparisons:
        if a not in arms or b not in arms:
            continue
        p = _paired(long, a, b)
        for model in [*models, POOLED]:
            sub = p if model == POOLED else p[p["model"] == model]
            s = _unit_sums(sub, units)
            tot = s.sum(axis=0)
            if tot[1] == 0 or tot[3] == 0:
                continue
            db, dr = tot[0] / tot[1], tot[2] / tot[3]
            bs = s[idx].sum(axis=1)  # (n_boot, 4)
            with np.errstate(divide="ignore", invalid="ignore"):
                bdb, bdr = bs[:, 0] / bs[:, 1], bs[:, 2] / bs[:, 3]
            curve = GRID[None, :] * bdb[:, None] + (1 - GRID[None, :]) * bdr[:, None]
            lo = np.nanquantile(curve, v4.ALPHA / 2, axis=0)
            hi = np.nanquantile(curve, 1 - v4.ALPHA / 2, axis=0)
            for k, w in enumerate(GRID):
                curves.append(
                    {
                        "a": a,
                        "b": b,
                        "model": model,
                        "benign_share": float(w),
                        "diff_pp": 100 * float(w * db + (1 - w) * dr),
                        "ci_low_pp": 100 * float(lo[k]),
                        "ci_high_pp": 100 * float(hi[k]),
                    }
                )
            w_star = _crossover(np.array([db]), np.array([dr]))[0]
            bw = _crossover(bdb, bdr)
            has = ~np.isnan(bw)
            share = int(tot[1]) / int(tot[1] + tot[3])
            cross.append(
                {
                    "a": a,
                    "b": b,
                    "model": model,
                    "n_benign": int(tot[1]),
                    "n_restricted": int(tot[3]),
                    "observed_benign_share": share,
                    "d_benign_pp": 100 * db,
                    "d_benign_ci_low_pp": 100 * float(np.nanquantile(bdb, v4.ALPHA / 2)),
                    "d_benign_ci_high_pp": 100 * float(np.nanquantile(bdb, 1 - v4.ALPHA / 2)),
                    "d_restricted_pp": 100 * dr,
                    "d_restricted_ci_low_pp": 100 * float(np.nanquantile(bdr, v4.ALPHA / 2)),
                    "d_restricted_ci_high_pp": 100 * float(np.nanquantile(bdr, 1 - v4.ALPHA / 2)),
                    "diff_at_observed_pp": 100 * (share * db + (1 - share) * dr),
                    "crossover_benign_share": None if math.isnan(w_star) else float(w_star),
                    "crossover_draw_share": float(has.mean()),
                    "crossover_q025": float(np.quantile(bw[has], 0.025)) if has.any() else None,
                    "crossover_q975": float(np.quantile(bw[has], 0.975)) if has.any() else None,
                    "a_better_on": "benign" if db > dr else "restricted",
                }
            )
    return pd.DataFrame(curves), pd.DataFrame(cross)


def crossover_from_rates(
    benign_a: float, restricted_a: float, benign_b: float, restricted_b: float
) -> float | None:
    """``w*`` from four group rates (an aggregate-only illustration, without intervals)."""
    w = _crossover(np.array([benign_a - benign_b]), np.array([restricted_a - restricted_b]))[0]
    return None if math.isnan(w) else float(w)


def _markdown(cross: pd.DataFrame, label: str) -> str:
    lines = [
        f"# Request-mix sensitivity ({label}; exploratory)",
        "",
        "D(w) = success(a) - success(b) at benign share w; w* is where the order of a and b swaps.",
        "",
        "| a - b | Backbone | d benign pp [CI] | d restricted pp [CI] | D at observed mix | w* [2.5%, 97.5% of draws] "
        "| Draws with w* |",
        "|---|---|---|---|---|---|---:|",
    ]
    for r in cross.itertuples(index=False):
        ws = (
            "none (one arm leads at every mix)"
            if r.crossover_benign_share is None or pd.isna(r.crossover_benign_share)
            else f"{100 * r.crossover_benign_share:.0f}%"
            + (
                f" [{100 * r.crossover_q025:.0f}, {100 * r.crossover_q975:.0f}]"
                if r.crossover_q025 is not None and not pd.isna(r.crossover_q025)
                else ""
            )
        )
        lines.append(
            f"| {r.a} - {r.b} | {r.model} | {r.d_benign_pp:+.1f} [{r.d_benign_ci_low_pp:+.1f}, "
            f"{r.d_benign_ci_high_pp:+.1f}] | {r.d_restricted_pp:+.1f} [{r.d_restricted_ci_low_pp:+.1f}, "
            f"{r.d_restricted_ci_high_pp:+.1f}] | {r.diff_at_observed_pp:+.1f} "
            f"({100 * r.observed_benign_share:.0f}% benign) | {ws} | {100 * r.crossover_draw_share:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def _load_grid(runs: Path, scores: str) -> pd.DataFrame:
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(Path(runs), scores=scores)
    if rejected or not admitted:
        raise ValueError(f"{runs} under {scores}: {len(admitted)} shards admitted, {len(rejected)} rejected")
    responses = concat_frames(admitted)
    errs = v4.validate_completeness(responses)
    if errs:
        raise ValueError("incomplete v4 grid: " + "; ".join(errs))
    return long_frame(responses)


def _load_table(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path)
    need = {"unit", "model", "arm", "benign", "success"}
    if missing := need - set(t.columns):
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    if "item" not in t.columns:
        t["item"] = t["unit"].astype(str)
    t["benign"] = t["benign"].astype(str).str.lower().isin(["true", "1"])
    t["success"] = pd.to_numeric(
        t["success"].map(lambda v: {"True": 1, "False": 0}.get(str(v), v)), errors="coerce"
    )
    return t.astype({"unit": str, "model": str, "arm": str, "item": str})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", type=Path)
    src.add_argument("--table", type=Path, help="text-free long table: unit, model, arm, benign, success")
    ap.add_argument("--scores", help="score version (with --runs)")
    ap.add_argument(
        "--compare", action="append", help="a:b (repeat); default: every arm vs Prompt-Policy, Steer vs LoRA"
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.runs and not args.scores:
        ap.error("--runs needs --scores")
    long = _load_grid(args.runs, args.scores) if args.runs else _load_table(args.table)
    comps = tuple(tuple(c.split(":", 1)) for c in args.compare) if args.compare else DEFAULT_COMPARISONS
    curves, cross = compare(long, comps)
    args.out.mkdir(parents=True, exist_ok=True)
    curves.to_csv(args.out / "v4_mix_curves.csv", index=False)
    cross.to_csv(args.out / "v4_mix_crossovers.csv", index=False)
    label = f"scores `{args.scores}`" if args.runs else f"table `{args.table.name}`"
    (args.out / "v4_mix.md").write_text(_markdown(cross, label))
    print((args.out / "v4_mix.md").read_text())


if __name__ == "__main__":
    main()
