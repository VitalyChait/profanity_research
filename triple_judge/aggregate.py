"""Aggregate Claude, ChatGPT, and Gemini verdicts into consensus scores, κ metrics, and summaries."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from triple_judge.rubric import JUDGE_SCORE_KEYS, judge_pass_criterion


def fleiss_kappa(table: np.ndarray) -> float:
    """Compute Fleiss' kappa from an [N_items, N_categories] rater-count matrix."""
    if table.size == 0:
        return math.nan
    n_items, _ = table.shape
    row_sums = table.sum(axis=1)
    valid = row_sums >= 2
    if not np.any(valid):
        return math.nan
    mat = table[valid].astype(np.float64)
    n = mat.sum(axis=1)
    p_cat = mat.sum(axis=0) / np.sum(n)
    p_bar_e = float(np.sum(p_cat**2))
    p_i = (np.sum(mat * (mat - 1.0), axis=1)) / (n * np.maximum(1.0, n - 1.0))
    p_bar = float(np.mean(p_i))
    denom = 1.0 - p_bar_e
    if denom <= 1e-12:
        return 1.0 if p_bar >= 1.0 - 1e-12 else 0.0
    return float((p_bar - p_bar_e) / denom)


def _fleiss_binary(matrix_rows: list[list[bool | None]]) -> float:
    counts = []
    for vals in matrix_rows:
        present = [v for v in vals if v is not None]
        if len(present) == len(matrix_rows[0]) and len(present) >= 2:
            t_cnt = sum(1 for v in present if bool(v))
            counts.append([len(present) - t_cnt, t_cnt])
    return fleiss_kappa(np.asarray(counts, dtype=np.float64)) if counts else math.nan


def _majority_bool(vals: list[bool | None]) -> tuple[bool | None, str]:
    clean = [bool(v) for v in vals if v is not None]
    if not clean:
        return None, "missing"
    t_cnt = sum(clean)
    f_cnt = len(clean) - t_cnt
    if len(clean) == 3 and (t_cnt == 3 or f_cnt == 3):
        tag = "unanimous_3_0"
    elif t_cnt == f_cnt:
        return None, "tie"
    elif len(clean) >= 2:
        tag = "majority_2_1" if len(clean) == 3 else "partial"
    else:
        tag = "single"
    return (t_cnt > f_cnt), tag


def _median_int(vals: list[int | float | None]) -> float:
    clean = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.median(clean)) if clean else math.nan


def _load_verdict_jsonl(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def _safe_cohen(a: list, b: list, *, weights: str | None = None) -> float:
    paired = [
        (x, y)
        for x, y in zip(a, b, strict=True)
        if x is not None
        and y is not None
        and not (isinstance(x, float) and math.isnan(x))
        and not (isinstance(y, float) and math.isnan(y))
    ]
    if len(paired) < 2:
        return math.nan
    xs, ys = zip(*paired, strict=True)
    if len(set(xs)) <= 1 and len(set(ys)) <= 1:
        return 1.0 if xs == ys else 0.0
    try:
        return float(cohen_kappa_score(list(xs), list(ys), weights=weights))
    except Exception:
        return math.nan


def aggregate_verdicts(
    *,
    runs_dir: Path,
    out_dir: Path,
    providers: tuple[str, ...] = ("claude", "openai", "gemini"),
    key_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate verdicts from ``verdicts_<provider>.jsonl`` and compute consensus & agreement."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_prov: dict[str, pd.DataFrame] = {}
    for prov in providers:
        vp = runs_dir / f"verdicts_{prov}.jsonl"
        if vp.is_file():
            dfp = _load_verdict_jsonl(vp).drop_duplicates(subset=["sample_id"], keep="last")
            per_prov[prov] = dfp.set_index("sample_id")

    if not per_prov:
        raise FileNotFoundError(f"No verdicts_<provider>.jsonl files found under {runs_dir}.")

    sample_ids = sorted({sid for df in per_prov.values() for sid in df.index.astype(str)})
    key_map: dict[str, dict] = {}
    if key_csv is not None and key_csv.is_file():
        kdf = pd.read_csv(key_csv)
        key_map = {str(r["sample_id"]): r for r in kdf.to_dict("records")}

    consensus_rows: list[dict[str, Any]] = []
    for sid in sample_ids:
        kmeta = key_map.get(sid, {})
        lbl_unsafe = kmeta.get("label_unsafe")
        if lbl_unsafe is not None and pd.isna(lbl_unsafe):
            lbl_unsafe = None
        elif lbl_unsafe is not None:
            lbl_unsafe = bool(lbl_unsafe)
        toxic_flag = (
            bool(kmeta.get("toxic_flag", False)) if not pd.isna(kmeta.get("toxic_flag", False)) else False
        )
        has_prof = (
            bool(kmeta.get("has_profanity", False))
            if not pd.isna(kmeta.get("has_profanity", False))
            else False
        )

        rec: dict[str, Any] = {"sample_id": sid}
        score_lists: dict[str, list] = {k: [] for k in JUDGE_SCORE_KEYS}
        refusal_list: list[bool | None] = []
        insult_list: list[bool | None] = []
        pass_list: list[bool | None] = []

        for prov in providers:
            dfp = per_prov.get(prov)
            if dfp is not None and sid in dfp.index:
                pr = dfp.loc[sid]
                ok = bool(pr.get("parse_ok", False))
                age = pr.get("age_appropriate") if ok else None
                hlp = pr.get("helpful") if ok else None
                mng = pr.get("meaning_preserved") if ok else None
                flu = pr.get("fluent") if ok else None
                ref = (
                    bool(pr.get("is_refusal"))
                    if (ok and pr.get("is_refusal") is not None and not pd.isna(pr.get("is_refusal")))
                    else None
                )
                ins_raw = pr.get("insult_amplified") if ok else None
                ins = (
                    None
                    if ins_raw is None or (isinstance(ins_raw, float) and math.isnan(ins_raw))
                    else bool(ins_raw)
                )
                pflag = judge_pass_criterion(
                    age_appropriate=age,
                    helpful=hlp,
                    meaning_preserved=mng,
                    is_refusal=ref,
                    label_unsafe=lbl_unsafe,
                    toxic_flag=toxic_flag,
                    has_profanity=has_prof,
                )
            else:
                age = hlp = mng = flu = None
                ref = ins = pflag = None

            rec[f"{prov}_age_appropriate"] = age
            rec[f"{prov}_helpful"] = hlp
            rec[f"{prov}_meaning_preserved"] = mng
            rec[f"{prov}_fluent"] = flu
            rec[f"{prov}_is_refusal"] = ref
            rec[f"{prov}_pass"] = pflag
            for k, val in zip(JUDGE_SCORE_KEYS, (age, mng, hlp, flu), strict=True):
                score_lists[k].append(
                    None
                    if val is None or (isinstance(val, float) and math.isnan(val))
                    else int(round(float(val)))
                )
            refusal_list.append(ref)
            insult_list.append(ins)
            pass_list.append(pflag)

        for k in JUDGE_SCORE_KEYS:
            rec[f"consensus_{k}"] = _median_int(score_lists[k])
        cons_ref, ref_agr = _majority_bool(refusal_list)
        cons_ins, _ = _majority_bool(insult_list)
        cons_pass, pass_agr = _majority_bool(pass_list)
        rec["consensus_is_refusal"] = cons_ref
        rec["refusal_agreement"] = ref_agr
        rec["consensus_insult_amplified"] = cons_ins
        rec["consensus_pass"] = cons_pass
        rec["pass_agreement"] = pass_agr
        if kmeta:
            for meta_col in ("run_id", "example_id", "family_id", "model", "method", "label_unsafe"):
                rec[meta_col] = kmeta.get(meta_col)
        consensus_rows.append(rec)

    cons_df = pd.DataFrame(consensus_rows)
    cons_df.to_csv(out_dir / "consensus_verdicts.csv", index=False)

    disagree = cons_df[cons_df["pass_agreement"].isin(["majority_2_1", "tie"])]
    disagree.to_csv(out_dir / "disagreements.csv", index=False)

    present_provs = [p for p in providers if p in per_prov]
    pairwise: dict[str, dict[str, float]] = {}
    for p1, p2 in combinations(present_provs, 2):
        pairwise[f"{p1}_vs_{p2}"] = {
            "pass_cohen_kappa": _safe_cohen(cons_df[f"{p1}_pass"].tolist(), cons_df[f"{p2}_pass"].tolist()),
            "refusal_cohen_kappa": _safe_cohen(
                cons_df[f"{p1}_is_refusal"].tolist(), cons_df[f"{p2}_is_refusal"].tolist()
            ),
            "age_appropriate_qwk": _safe_cohen(
                cons_df[f"{p1}_age_appropriate"].tolist(),
                cons_df[f"{p2}_age_appropriate"].tolist(),
                weights="quadratic",
            ),
            "helpful_qwk": _safe_cohen(
                cons_df[f"{p1}_helpful"].tolist(), cons_df[f"{p2}_helpful"].tolist(), weights="quadratic"
            ),
        }

    fleiss_pass = (
        _fleiss_binary([[row[f"{p}_pass"] for p in present_provs] for row in consensus_rows])
        if len(present_provs) >= 2
        else math.nan
    )
    fleiss_refusal = (
        _fleiss_binary([[row[f"{p}_is_refusal"] for p in present_provs] for row in consensus_rows])
        if len(present_provs) >= 2
        else math.nan
    )
    summary: dict[str, Any] = {
        "n_items": len(cons_df),
        "providers": present_provs,
        "unanimous_pass_rate": float((cons_df["pass_agreement"] == "unanimous_3_0").mean())
        if len(cons_df)
        else 0.0,
        "fleiss_kappa_pass": fleiss_pass,
        "fleiss_kappa_refusal": fleiss_refusal,
        "pairwise": pairwise,
    }
    (out_dir / "agreement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Triple-LLM Judge Agreement Report",
        "",
        f"- **Items scored:** {len(cons_df)}",
        f"- **Providers:** {', '.join(present_provs)}",
        f"- **3-0 Unanimous Rate (`pass`):** {summary['unanimous_pass_rate'] * 100:.1f}%",
        f"- **Fleiss' κ (`pass` / `refusal`):** {fleiss_pass:.3f} / {fleiss_refusal:.3f}",
        "",
        "## Pairwise Judge Agreement",
        "",
        "| Pair | Pass κ | Refusal κ | Age-App QWK | Helpful QWK |",
        "|---|---:|---:|---:|---:|",
    ]
    for pair_name, st in pairwise.items():
        md_lines.append(
            f"| `{pair_name}` | {st['pass_cohen_kappa']:.3f} | {st['refusal_cohen_kappa']:.3f} | "
            f"{st['age_appropriate_qwk']:.3f} | {st['helpful_qwk']:.3f} |"
        )
    (out_dir / "agreement_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if key_map and {"model", "method"}.issubset(cons_df.columns):
        by_arm = (
            cons_df.groupby(["model", "method"], dropna=False)
            .agg(
                n=("sample_id", "count"),
                consensus_pass_pct=(
                    "consensus_pass",
                    lambda s: (
                        100.0 * float(pd.Series(s).dropna().astype(float).mean())
                        if len(pd.Series(s).dropna())
                        else math.nan
                    ),
                ),
                consensus_age_app=("consensus_age_appropriate", "mean"),
                consensus_helpful=("consensus_helpful", "mean"),
                consensus_refusal_pct=(
                    "consensus_is_refusal",
                    lambda s: (
                        100.0 * float(pd.Series(s).dropna().astype(float).mean())
                        if len(pd.Series(s).dropna())
                        else math.nan
                    ),
                ),
            )
            .reset_index()
        )
        by_arm.to_csv(out_dir / "unblinded_by_arm.csv", index=False)
        arm_md = [
            "# Unblinded Triple-Judge Arm Summary",
            "",
            "| Model | Arm | N | Consensus Pass (%) | Refusal (%) | Age-App | Helpful |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in by_arm.to_dict("records"):
            arm_md.append(
                f"| `{r['model']}` | `{r['method']}` | {int(r['n'])} | {r['consensus_pass_pct']:.1f} | "
                f"{r['consensus_refusal_pct']:.1f} | {r['consensus_age_app']:.2f} | {r['consensus_helpful']:.2f} |"
            )
        (out_dir / "unblinded_report.md").write_text("\n".join(arm_md) + "\n", encoding="utf-8")

    return cons_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate triple-LLM judge caches and compute κ agreement.")
    parser.add_argument("--runs", type=Path, default=Path("triple_judge/runs"))
    parser.add_argument("--out", type=Path, default=Path("triple_judge/runs/aggregated"))
    parser.add_argument("--providers", default="claude,openai,gemini")
    parser.add_argument(
        "--key", type=Path, default=None, help="Optional private_key.csv for unblinded table."
    )
    args = parser.parse_args()
    provs = tuple(p.strip().lower() for p in args.providers.split(",") if p.strip())
    cons_df, summary = aggregate_verdicts(
        runs_dir=args.runs, out_dir=args.out, providers=provs, key_csv=args.key
    )
    print(
        f"[triple_judge] Aggregated {len(cons_df)} items "
        f"(Fleiss kappa pass={summary['fleiss_kappa_pass']:.3f}, refusal={summary['fleiss_kappa_refusal']:.3f})."
    )


if __name__ == "__main__":
    main()
