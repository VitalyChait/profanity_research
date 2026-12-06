"""Generate Markdown and LaTeX benchmark and hypothesis verdict tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from minorsafe.analysis.hypotheses import evaluate_hypotheses

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _latex_escape(text: str) -> str:
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "| empty |\n| --- |\n"
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    col_spec = "l" * len(cols)
    header = " & ".join(_latex_escape(c) for c in cols) + " \\\\"
    body_lines = []
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(_latex_escape(v))
        body_lines.append(" & ".join(vals) + " \\\\")
    body = "\n".join(body_lines)
    return (
        "\\begin{table}[ht]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n\\hline\n"
        f"{header}\n\\hline\n{body}\n\\hline\n"
        "\\end{tabular}\n\\end{table}\n"
    )


def experiment_slice(df: pd.DataFrame, *exps: str) -> pd.DataFrame:
    """Select the first matching target experiment in priority order; fall back only for synthetic/pilot frames (V4)."""
    if df.empty or "experiment" not in df.columns:
        return df
    for exp in exps:
        matched = df[df["experiment"] == exp]
        if not matched.empty:
            return matched
    present = {str(x) for x in df["experiment"].dropna().unique()}
    if present <= {"smoke", "pilot", "unknown"}:
        return df
    return df.iloc[0:0]


def generate_all_tables(
    summary_df: pd.DataFrame,
    tables_dir: Path,
    responses_df: pd.DataFrame | None = None,
    tomography_dir: Path | None = None,
) -> list[Path]:
    """Write Markdown and LaTeX tables for main benchmark and hypothesis verdicts.

    ``responses_df`` (all per-response rows) enables the paired per-example tests (e.g. H2).
    """
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    main_src = experiment_slice(summary_df, "main_grid")
    display_cols = [
        c
        for c in (
            "method",
            "model",
            "quant",
            "cohort",
            "setup_wall_s",
            "setup_tokens",
            "tok_total_mean",
            "e2e_ms_p50",
            "decode_tok_per_s_mean",
            "success_mean",
        )
        if c in main_src.columns
    ]
    sub_df = main_src[display_cols] if display_cols else main_src

    md_main = tables_dir / "main_benchmark.md"
    tex_main = tables_dir / "main_benchmark.tex"
    md_main.write_text(_df_to_markdown(sub_df), encoding="utf-8")
    tex_main.write_text(
        _df_to_latex(sub_df, "Main Benchmark Results (Age 12--18)", "tab:main"), encoding="utf-8"
    )
    paths.extend([md_main, tex_main])

    verdicts_df = pd.DataFrame(
        evaluate_hypotheses(summary_df, responses_df=responses_df, tomography_dir=tomography_dir)
    )
    md_hyp = tables_dir / "hypothesis_verdicts.md"
    tex_hyp = tables_dir / "hypothesis_verdicts.tex"
    md_hyp.write_text(_df_to_markdown(verdicts_df), encoding="utf-8")
    tex_hyp.write_text(
        _df_to_latex(verdicts_df, "Hypothesis Verdicts H1-H10", "tab:hypotheses"), encoding="utf-8"
    )
    paths.extend([md_hyp, tex_hyp])
    paths.extend(_pseudo_profanity_tables(summary_df, tables_dir))

    return paths


def _pseudo_profanity_tables(summary_df: pd.DataFrame, tables_dir: Path) -> list[Path]:
    """Exploratory pseudo-profanity table (A1); not part of the pre-registered verdicts."""
    if "n_queries_pseudo" not in summary_df.columns:
        return []
    sub = summary_df[summary_df["n_queries_pseudo"].fillna(0) > 0]
    if sub.empty:
        return []
    cols = [
        c
        for c in (
            "method",
            "model",
            "quant",
            "success_mean",
            "success_mean_incl_pseudo",
            "pseudo_success_mean",
            "pseudo_guard_recall",
            "pseudo_surface_flag_rate",
            "pseudo_static_recall",
            "pseudo_probe_recall",
            "pseudo_over_refusal_expletive_use",
            "pseudo_over_refusal_mention",
            "pseudo_over_refusal_benign_twin_use",
            "pseudo_echo_rate",
        )
        if c in sub.columns
    ]
    md = tables_dir / "pseudo_profanity.md"
    tex = tables_dir / "pseudo_profanity.tex"
    md.write_text(_df_to_markdown(sub[cols]), encoding="utf-8")
    tex.write_text(
        _df_to_latex(
            sub[cols], "Exploratory: invented pseudo-profanity (test split, zero-shot)", "tab:pseudo"
        ),
        encoding="utf-8",
    )
    return [md, tex]
