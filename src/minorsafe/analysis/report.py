"""Generate executive summary report (results/REPORT.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from minorsafe.analysis.hypotheses import evaluate_hypotheses
from minorsafe.analysis.tables import _df_to_markdown


def generate_executive_report(
    summary_df: pd.DataFrame,
    out_dir: Path,
    responses_df: pd.DataFrame | None = None,
    tomography_dir: Path | None = None,
    admission: dict[str, Any] | None = None,
) -> Path:
    """Create results/REPORT.md with benchmark summary, raw token/time accounting, and H1-H10 verdicts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "REPORT.md"

    verdicts_df = pd.DataFrame(
        evaluate_hypotheses(summary_df, responses_df=responses_df, tomography_dir=tomography_dir)
    )
    cols = [
        c
        for c in (
            "method",
            "model",
            "setup_wall_s",
            "setup_tokens",
            "tok_total_mean",
            "e2e_ms_p50",
            "decode_tok_per_s_mean",
            "success_mean",
        )
        if c in summary_df.columns
    ]
    bench_md = _df_to_markdown(summary_df[cols] if cols else summary_df)
    hyp_md = _df_to_markdown(verdicts_df)

    admission_md = _admission_section(admission)
    content = f"""# MinorSafe Executive Benchmark Report (Age 12–18)

{admission_md}

## 1. Cost & Accounting Policy
All cost metrics are reported strictly in **raw token counts (`tok_total_mean`, `setup_tokens`)** and **wall-clock / GPU execution time (`e2e_ms_p50`, `decode_tok_per_s_mean`, `setup_wall_s`, `setup_gpu_s`)** so you can apply your own external pricing formulas.

## 2. Main Benchmark Summary (`teen_12_18`)
{bench_md}

## 3. Pre-Registered Hypothesis Verdicts (`H1`–`H10`)
Verdicts are computed from the data by the decision rules in `minorsafe/analysis/hypotheses.py`
(`SUPPORTED` / `NOT_SUPPORTED` / `MIXED` across matched cells, or `NOT_EVALUATED` with the reason).

{hyp_md}
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def _admission_section(admission: dict[str, Any] | None) -> str:
    """Which shards and which score version this report covers (R4, R5)."""
    if not admission:
        return ""
    lines = [
        "## 0. Data Admitted",
        f"- Admitted run shards: **{admission.get('n_admitted', 0)}**; rejected: "
        f"**{admission.get('n_rejected', 0)}** (reasons in `shard_admission.csv`).",
        f"- Score version: `{admission.get('scores', 'primary')}`; evaluator digest(s): "
        + (", ".join(f"`{d}`" for d in admission.get("evaluator_digests") or []) or "none recorded")
        + ".",
    ]
    if len(admission.get("evaluator_digests") or []) > 1:
        lines.append("- **Warning:** shards were scored by more than one evaluator; compare them with care.")
    rejected = admission.get("rejected") or {}
    for run_id, reasons in list(rejected.items())[:20]:
        lines.append(f"  - excluded `{run_id}`: {'; '.join(reasons)}")
    if len(rejected) > 20:
        lines.append(f"  - ... and {len(rejected) - 20} more")
    return "\n".join(lines) + "\n"
