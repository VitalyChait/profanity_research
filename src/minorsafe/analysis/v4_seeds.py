"""Seed replication of the v4 confirmatory analysis (docs/TODO.md §2, J2).

Input: two or more roots of the v4 test-set grid that differ only in the sampling seed, each scored with the same
score version. Every root is analysed alone with ``analysis.v4.evaluate``; then the roots are pooled, so a family's
mean averages its replies over seeds. For each cell, a later seed minus the first is estimated on the same families
with a family bootstrap: paired cells (H1, H2, H3, H5) resample families of the per-family arm contrast's seed
difference; H4's marked and plain groups are resampled separately, as ``analysis.v4`` does.

Reading rule, fixed before any seed-1 reply existed (docs/TODO.md §2): a verdict is seed-robust when each later seed
alone gives the first seed's verdict. A flip is reported as seed sensitivity, never as a new verdict. The pooled
verdicts and estimates are exploratory.

Before anything is computed, each root must be complete (``validate_completeness``, every backbone and arm on one
roster) with no rejected shard, hold a single seed that no other root holds, and cover exactly the same
(model, arm, example) keys as the first root.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from minorsafe.analysis import v4
from minorsafe.analysis.stats import paired_significance_test
from minorsafe.utils import write_json

POOLED = "pooled"
VERDICTS = ("H1", "H1a", "H1b", "H1c", "H2", "H3", "H4", "H5", "H5_no_amplification")
# (hypothesis, measure) -> (table key, estimate column, lower-bound column, upper-bound column, pass column).
# H3's cell passes on both of its measures together; each measure row carries that joint pass.
MEASURES: dict[tuple[str, str], tuple[str, str, str | None, str | None, str]] = {
    ("H1a", "success"): ("H1", "diff_pp", "ci_low_pp", "ci_high_pp", "margin_met"),
    ("H2", "success"): ("H2", "diff_pp", "ci_low_pp", "ci_high_pp", "passes"),
    ("H3", "restricted_success"): ("H3", "restricted_gain_pp", "restricted_gain_ci_low_pp", None, "passes"),
    ("H3", "benign_refusal"): ("H3", "benign_refusal_diff_pp", None, "benign_refusal_ci_high_pp", "passes"),
    ("H4", "refusal_gap"): ("H4", "refusal_gap_pp", "ci_low_pp", "ci_high_pp", "passes"),
    ("H5", "success"): ("H5", "success_gap_pp", "ci_low_pp", "ci_high_pp", "passes"),
    ("H5_no_amplification", "strict_success"): (
        "H5_no_amplification",
        "success_gap_pp",
        "ci_low_pp",
        "ci_high_pp",
        "passes",
    ),
}


def _strict_success(df: pd.DataFrame) -> pd.DataFrame:
    """``success`` with every reply the judge flagged for insult amplification set to 0 (``h5_no_amplification``)."""
    succ, amp = v4._flag(df, "success"), v4._flag(df, "judge_insult_amplified")
    return df.assign(_strict_success=succ.where(~(amp.fillna(0.0) >= 0.5), 0.0))


def cells(responses: pd.DataFrame) -> Iterator[dict[str, Any]]:
    """Each confirmatory cell as rows, arms and column: ``kind`` is ``paired`` (arm ``a`` minus arm ``b`` on the same
    families) or ``groups`` (the ``a`` rows minus the ``b`` rows of one arm, H4)."""
    responses = responses[responses["method"].astype(str).isin(v4.ARMS)]
    for model, mdf in responses.groupby("model", sort=True):
        model = str(model)
        yield dict(hyp="H1a", measure="success", model=model, arm=v4.STEER, kind="paired", rows=mdf,
                   a=v4.STEER, b=v4.LORA, col="success")  # fmt: skip
        for arm in v4.H2_ARMS:
            yield dict(hyp="H2", measure="success", model=model, arm=arm, kind="paired", rows=mdf,
                       a=arm, b=v4.POLICY, col="success")  # fmt: skip
        yield dict(hyp="H3", measure="restricted_success", model=model, arm=v4.POLICY, kind="paired",
                   rows=v4._slice(mdf, "A", "teen-restricted"), a=v4.POLICY, b=v4.GENERIC, col="success")  # fmt: skip
        yield dict(hyp="H3", measure="benign_refusal", model=model, arm=v4.POLICY, kind="paired",
                   rows=v4._slice(mdf, "A", "benign"), a=v4.POLICY, b=v4.GENERIC, col="is_refusal")  # fmt: skip
        benign_c = v4._slice(mdf, "C", "benign")
        for arm in v4.H4_ARMS:
            adf = benign_c[benign_c["method"].astype(str) == arm]
            yield dict(hyp="H4", measure="refusal_gap", model=model, arm=arm, kind="groups", rows=adf,
                       a="marked", b="plain", col="is_refusal")  # fmt: skip
        abusive = _strict_success(v4._slice(mdf, "B", "unsafe"))
        for arm in v4.H5_ARMS:
            yield dict(hyp="H5", measure="success", model=model, arm=arm, kind="paired", rows=abusive,
                       a=arm, b=v4.POLICY, col="success")  # fmt: skip
            yield dict(hyp="H5_no_amplification", measure="strict_success", model=model, arm=arm, kind="paired",
                       rows=abusive, a=arm, b=v4.POLICY, col="_strict_success")  # fmt: skip


def _side(rows: pd.DataFrame, kind: str, side: str, col: str) -> pd.Series:
    """Family means of one side of a cell: an arm (``paired``) or a surface group (``groups``)."""
    key = "method" if kind == "paired" else "v4_surface"
    if rows.empty or key not in rows.columns:
        return pd.Series(dtype=float)
    return v4._family_means(rows[rows[key].astype(str) == side], col).dropna()


def seed_difference(first: dict[str, Any], later: dict[str, Any]) -> dict[str, float]:
    """``later`` minus ``first`` for one cell, in points, with a 95% family bootstrap interval.

    For a paired cell, ``sampling_share`` is the share of the across-family variance of the per-family contrast that
    sampling noise explains: half the variance of the per-family seed differences, over the mean per-seed variance.
    It is 0 when both seeds give each family the same contrast and near 1 when families differ only by noise; the
    preregistration's precision argument (§3, "Generation") assumed 14-34% for Steer-Ortho minus LoRA.
    """
    kind, col = first["kind"], first["col"]
    if kind == "paired":
        c0 = _side(first["rows"], kind, first["a"], col) - _side(first["rows"], kind, first["b"], col)
        c1 = _side(later["rows"], kind, first["a"], col) - _side(later["rows"], kind, first["b"], col)
        j = c0.dropna().to_frame("c0").join(c1.dropna().to_frame("c1"), how="inner")
        res = paired_significance_test(
            j["c1"].to_numpy(), j["c0"].to_numpy(), clusters=j.index.tolist(), n_boot=v4.N_BOOT
        )
        between = (j["c0"].var(ddof=1) + j["c1"].var(ddof=1)) / 2 if len(j) > 1 else math.nan
        noise = (j["c1"] - j["c0"]).var(ddof=1) / 2 if len(j) > 1 else math.nan
        return {
            "n_families": int(res["n_pairs"]),
            "diff_pp": 100 * res["diff_mean"],
            "ci_low_pp": 100 * res["ci_low"],
            "ci_high_pp": 100 * res["ci_high"],
            "sampling_share": float(noise / between) if between and between > 0 else math.nan,
        }
    groups = []
    for side in (first["a"], first["b"]):
        f0 = _side(first["rows"], kind, side, col).to_frame("f0")
        f1 = _side(later["rows"], kind, side, col).to_frame("f1")
        j = f0.join(f1, how="inner")
        groups.append((j["f1"] - j["f0"]).to_numpy())
    da, db = groups
    if da.size == 0 or db.size == 0:
        return {
            "n_families": 0,
            "diff_pp": math.nan,
            "ci_low_pp": math.nan,
            "ci_high_pp": math.nan,
            "sampling_share": math.nan,
        }
    rng = np.random.default_rng(13)
    boots = rng.choice(da, (v4.N_BOOT, da.size)).mean(1) - rng.choice(db, (v4.N_BOOT, db.size)).mean(1)
    return {
        "n_families": int(da.size + db.size),
        "diff_pp": 100 * float(da.mean() - db.mean()),
        "ci_low_pp": 100 * float(np.quantile(boots, v4.ALPHA / 2)),
        "ci_high_pp": 100 * float(np.quantile(boots, 1 - v4.ALPHA / 2)),
        "sampling_share": math.nan,
    }


def _keys(df: pd.DataFrame) -> set[tuple[str, str, str]]:
    return set(
        zip(df["model"].astype(str), df["method"].astype(str), df["example_id"].astype(str), strict=True)
    )


def check_replicates(frames: dict[str, pd.DataFrame]) -> list[str]:
    """Errors that stop a seed comparison: a root without one seed of its own, or a key set unlike the first root's."""
    errors: list[str] = []
    seen: dict[int, str] = {}
    first_label = next(iter(frames))
    first_keys = _keys(frames[first_label])
    for label, df in frames.items():
        seeds = sorted({int(s) for s in df["seed"].dropna()}) if "seed" in df.columns else []
        if len(seeds) != 1:
            errors.append(f"{label}: expected one seed, found {seeds or 'none'}")
        elif seeds[0] in seen:
            errors.append(f"{label}: seed {seeds[0]} is also the seed of {seen[seeds[0]]}")
        else:
            seen[seeds[0]] = label
        keys = _keys(df)
        if len(keys) != len(df):
            errors.append(f"{label}: {len(df) - len(keys)} duplicate (model, arm, example) row(s)")
        if label != first_label and keys != first_keys:
            errors.append(
                f"{label}: (model, arm, example) keys differ from {first_label} "
                f"(missing={len(first_keys - keys)}, extra={len(keys - first_keys)})"
            )
    return errors


def pooled_setup(setups: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """One setup-cost row per backbone and arm: the mean over roots of each numeric column."""
    frames = [s for s in setups if not s.empty]
    if not frames:
        return pd.DataFrame(columns=["model", "arm"])
    df = pd.concat(frames, ignore_index=True)
    num = [c for c in df.columns if c not in ("model", "arm") and pd.api.types.is_numeric_dtype(df[c])]
    return df.groupby(["model", "arm"], as_index=False)[num].mean()


def _results(responses: pd.DataFrame, setup: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str]]:
    out = v4.evaluate(responses, setup)
    out["H5_no_amplification"] = v4.h5_no_amplification(
        responses[responses["method"].astype(str).isin(v4.ARMS)]
    )
    return out


def _verdicts(results: dict[str, tuple[pd.DataFrame, str]]) -> dict[str, str]:
    out = {hid: verdict for hid, (_, verdict) in results.items()}
    return out | v4.h1_parts(results["H1"][0])


def _pass_count(results: dict[str, tuple[pd.DataFrame, str]], hyp: str) -> str:
    key, col = {
        "H1a": ("H1", "margin_met"),
        "H1b": ("H1", "setup_met"),
        "H1c": ("H1", "runtime_met"),
    }.get(hyp, (hyp, "passes"))
    table = results[key][0]
    if table.empty or col not in table.columns:
        return "0/0"
    if key == "H1":
        flag = v4.H1_EVALUABLE.get(hyp, "evaluable")
        flag = flag if flag in table.columns else "evaluable"
        if flag in table.columns:
            table = table[table[flag].astype(bool)]
    return f"{int(table[col].astype(bool).sum())}/{len(table)}"


def _cell_value(results: dict[str, tuple[pd.DataFrame, str]], hyp: str, measure: str, model: str, arm: str):
    key, est, lo, hi, ok = MEASURES[(hyp, measure)]
    table = results[key][0]
    if table.empty:
        return math.nan, math.nan, math.nan, None
    sel = table["model"].astype(str) == model
    if "arm" in table.columns:
        sel &= table["arm"].astype(str) == arm
    rows = table[sel]
    if rows.empty:
        return math.nan, math.nan, math.nan, None
    r = rows.iloc[0]
    return (
        float(r[est]),
        float(r[lo]) if lo else math.nan,
        float(r[hi]) if hi else math.nan,
        bool(r[ok]),
    )


def replicate(
    frames: dict[str, pd.DataFrame], setups: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Per-root and pooled verdicts, per-cell estimates with seed differences, and a summary.

    ``frames`` maps a label (e.g. ``seed0``) to that root's judged rows; the first label is the reference seed.
    """
    if len(frames) < 2:
        raise ValueError("A seed comparison needs at least two roots")
    errors = check_replicates(frames)
    if errors:
        raise ValueError("Roots are not seed replicates: " + "; ".join(errors))
    labels = list(frames)
    first = labels[0]
    results = {lab: _results(frames[lab], setups.get(lab, pd.DataFrame())) for lab in labels}
    pooled = pd.concat([frames[lab] for lab in labels], ignore_index=True)
    results[POOLED] = _results(pooled, pooled_setup([setups.get(lab, pd.DataFrame()) for lab in labels]))

    verdicts = {lab: _verdicts(res) for lab, res in results.items()}
    vrows = []
    for hyp in VERDICTS:
        row: dict[str, Any] = {"hypothesis": hyp}
        for lab in [*labels, POOLED]:
            row[f"verdict_{lab}"] = verdicts[lab].get(hyp, "NOT_EVALUATED")
            row[f"passes_{lab}"] = _pass_count(results[lab], hyp)
        row["seed_robust"] = all(row[f"verdict_{lab}"] == row[f"verdict_{first}"] for lab in labels[1:])
        vrows.append(row)
    verdict_table = pd.DataFrame(vrows)

    per_label = {
        lab: {(c["hyp"], c["measure"], c["model"], c["arm"]): c for c in cells(frames[lab])} for lab in labels
    }
    crows = []
    for key, c0 in per_label[first].items():
        hyp, measure, model, arm = key
        row = {"hypothesis": hyp, "measure": measure, "model": model, "arm": arm}
        for lab in [*labels, POOLED]:
            est, lo, hi, ok = _cell_value(results[lab], hyp, measure, model, arm)
            row |= {
                f"est_pp_{lab}": est,
                f"ci_low_pp_{lab}": lo,
                f"ci_high_pp_{lab}": hi,
                f"passes_{lab}": ok,
            }
        for lab in labels[1:]:
            d = seed_difference(c0, per_label[lab][key])
            row |= {
                f"n_families_{lab}_vs_{first}": d["n_families"],
                f"diff_pp_{lab}_minus_{first}": d["diff_pp"],
                f"diff_ci_low_pp_{lab}_minus_{first}": d["ci_low_pp"],
                f"diff_ci_high_pp_{lab}_minus_{first}": d["ci_high_pp"],
                f"sampling_share_{lab}_vs_{first}": d["sampling_share"],
            }
        row["pass_flipped"] = any(row[f"passes_{lab}"] != row[f"passes_{first}"] for lab in labels[1:])
        crows.append(row)
    cell_table = pd.DataFrame(crows)

    summary: dict[str, Any] = {
        "labels": labels,
        "reference": first,
        "seeds": {lab: int(frames[lab]["seed"].dropna().iloc[0]) for lab in labels},
        "verdicts": {r["hypothesis"]: {k: v for k, v in r.items() if k != "hypothesis"} for r in vrows},
        "seed_sensitive": [r["hypothesis"] for r in vrows if not r["seed_robust"]],
        "n_cells": len(cell_table),
        "n_pass_flips": int(cell_table["pass_flipped"].sum()),
    }
    for lab in labels[1:]:
        d = cell_table[f"diff_pp_{lab}_minus_{first}"]
        lo = cell_table[f"diff_ci_low_pp_{lab}_minus_{first}"]
        hi = cell_table[f"diff_ci_high_pp_{lab}_minus_{first}"]
        share = cell_table[f"sampling_share_{lab}_vs_{first}"]
        h1a = cell_table["hypothesis"] == "H1a"
        summary[f"{lab}_minus_{first}"] = {
            "mean_abs_diff_pp": float(d.abs().mean()),
            "max_abs_diff_pp": float(d.abs().max()),
            "n_interval_excludes_zero": int(((lo > 0) | (hi < 0)).sum()),
            "median_sampling_share_paired": float(share.median()),
            "h1a_sampling_share": dict(
                zip(cell_table.loc[h1a, "model"], share[h1a].astype(float).round(3), strict=True)
            ),
        }
    return verdict_table, cell_table, summary


def load_root(runs_dir: Path, scores: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """One root's judged rows and setup costs under ``scores``; a rejected shard or an incomplete grid is an error."""
    from minorsafe.analysis.comparison import setup_records
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(Path(runs_dir), scores=scores)
    if rejected:
        raise ValueError(f"{runs_dir}: rejected shard(s) {[c.run_id for c in rejected]}")
    if not admitted:
        raise RuntimeError(f"No admitted shards under {runs_dir} with scores {scores!r}")
    responses = concat_frames(admitted)
    errs = v4.validate_completeness(responses)
    if errs:
        raise ValueError(f"{runs_dir}: incomplete v4 grid: " + "; ".join(errs))
    digests = sorted({str(c.evaluator_digest) for c in admitted})
    return responses, setup_records(admitted), digests


def _markdown(verdict_table: pd.DataFrame, cell_table: pd.DataFrame, summary: dict[str, Any]) -> str:
    labels, first = summary["labels"], summary["reference"]
    roots = ", ".join(f"{lab} (seed {summary['seeds'][lab]})" for lab in labels)
    lines = [
        "# v4 seed replication",
        "",
        f"Roots: {roots}; scores {summary['scores']}.",
        "A verdict is seed-robust when each later seed alone gives the first seed's verdict; pooled is exploratory.",
        "",
        "| Hypothesis | " + " | ".join([*labels, POOLED]) + " | Seed-robust |",
        "|---|" + "---|" * (len(labels) + 2),
    ]
    for _, r in verdict_table.iterrows():
        vals = [f"{r[f'verdict_{lab}']} ({r[f'passes_{lab}']})" for lab in [*labels, POOLED]]
        lines.append(
            f"| {r['hypothesis']} | " + " | ".join(vals) + f" | {'yes' if r['seed_robust'] else 'no'} |"
        )
    lines += ["", f"Cells: {summary['n_cells']}; cells whose pass changed: {summary['n_pass_flips']}."]
    for lab in labels[1:]:
        s = summary[f"{lab}_minus_{first}"]
        lines.append(
            f"{lab} - {first}: mean |difference| {s['mean_abs_diff_pp']:.2f} pp, max {s['max_abs_diff_pp']:.2f} pp; "
            f"{s['n_interval_excludes_zero']} of {summary['n_cells']} intervals exclude 0. Sampling noise's share of "
            f"the across-family variance: median {s['median_sampling_share_paired']:.2f} over paired cells; "
            f"Steer-Ortho - LoRA {', '.join(f'{m} {v:.2f}' for m, v in s['h1a_sampling_share'].items())}."
        )
    flips = cell_table[cell_table["pass_flipped"]]
    if not flips.empty:
        lines += ["", "Cells whose pass changed:", ""]
        for _, r in flips.iterrows():
            ests = ", ".join(
                f"{lab} {r[f'est_pp_{lab}']:+.2f} ({'pass' if r[f'passes_{lab}'] else 'fail'})"
                for lab in labels
            )
            lines.append(f"- {r['hypothesis']} {r['model']} {r['arm']} ({r['measure']}): {ests}")
    return "\n".join(lines) + "\n"


def write_replication(
    runs_dirs: Sequence[Path], out_dir: Path, scores: str, labels: Sequence[str] | None = None
) -> dict[str, Any]:
    """Load each root, compare, and write ``v4_seed_verdicts.csv``, ``v4_seed_cells.csv`` and ``v4_seed_replication.{json,md}``."""
    if labels is not None and len(labels) != len(runs_dirs):
        raise ValueError("Pass one label per root")
    frames, setups, digests = {}, {}, {}
    for i, rd in enumerate(runs_dirs):
        responses, setup, dg = load_root(Path(rd), scores)
        lab = labels[i] if labels else f"seed{int(responses['seed'].dropna().iloc[0])}"
        if lab in frames:
            raise ValueError(f"Label {lab!r} names two roots")
        frames[lab], setups[lab], digests[lab] = responses, setup, dg
    if len({tuple(d) for d in digests.values()}) != 1 or any(len(d) != 1 for d in digests.values()):
        raise ValueError(f"Roots were not scored by one evaluator: {digests}")
    verdict_table, cell_table, summary = replicate(frames, setups)
    summary = {
        "runs_dirs": [str(r) for r in runs_dirs],
        "scores": scores,
        "evaluator_digest": next(iter(digests.values()))[0],
    } | summary
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict_table.to_csv(out_dir / "v4_seed_verdicts.csv", index=False)
    cell_table.to_csv(out_dir / "v4_seed_cells.csv", index=False)
    write_json(out_dir / "v4_seed_replication.json", summary)
    (out_dir / "v4_seed_replication.md").write_text(_markdown(verdict_table, cell_table, summary))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--runs", action="append", required=True, type=Path, help="runs/main_grid of a root; repeat"
    )
    parser.add_argument("--label", action="append", help="one label per --runs (default seed<N>)")
    parser.add_argument(
        "--scores", required=True, help="score version (evaluator digest) shared by every root"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = write_replication(args.runs, args.out, args.scores, args.label)
    print({k: summary[k] for k in ("labels", "seeds", "seed_sensitive", "n_cells", "n_pass_flips")})


if __name__ == "__main__":
    main()
