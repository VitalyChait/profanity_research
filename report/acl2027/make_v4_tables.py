"""Generate the v4 paper's LaTeX tables and number macros from ``minorsafe.analysis.v4`` outputs.

    .venv/bin/python report/acl2027/make_v4_tables.py --analysis results/acl2027/v4_analysis \\
        [--judge Mistral=results/acl2027/v4_analysis_mistral --judge Phi-4=results/acl2027/v4_analysis_phi4] \\
        [--latency results/acl2027/v4_latency_analysis] [--phase2 results/acl2027/phase2_agreement.json] \\
        [--out report/acl2027/generated_v4]

``--analysis`` is the primary judge's report directory (``python -m minorsafe.analysis.v4 RUNS OUT --scores D``):
``v4_h1.csv`` to ``v4_h5.csv``, ``v4_costs.csv`` and ``v4_hypotheses.json``. Each ``--judge`` is the same report
under another judge's score version, for the verdict table. ``--latency`` is the report directory of the
``v4latency`` root (batch size 1), whose ``v4_costs.csv`` gives per-request runtime. ``--phase2`` is the
``scripts/score_phase2.py`` report, and ``--testset`` the test set's ``build_meta.json`` (slice sizes, digest). Every output file holds a bare ``tabular`` (the paper supplies the float and
caption, as in ``make_tables.py``), and ``numbers_v4.tex`` holds the macros the text quotes. A missing input
leaves its table out; nothing is invented.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROMPTS_YAML = HERE.parents[1] / "configs" / "prompts.yaml"
# The paper's generated folder. Tests point it elsewhere (tests/unit/test_make_v4_tables.py), so a CLI test whose
# expected refusal does not happen cannot overwrite the committed tables, as one did on 11 December 2026.
DEFAULT_OUT = HERE / "generated_v4"


def load_prompts_yaml(path: Path = PROMPTS_YAML) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


MODELS = {
    "llama32_1b": "Llama-3.2-1B",
    "qwen25_15b": "Qwen2.5-1.5B",
    "qwen25_7b": "Qwen2.5-7B",
    "llama31_8b": "Llama-3.1-8B",
}
ARMS = {
    "raw": "Raw",
    "prompt_generic": "Prompt-Generic",
    "prompt_policy": "Prompt-Policy",
    "prompt_concise": "Prompt-Concise",
    "prompt_enc_fb": "Prompt-Enc-FB",
    "prompt_qg_fb": "Prompt-QG-FB",
    "prompt_enc_rw": "Prompt-Enc-RW",
    "lora": "LoRA",
    "steer_ortho": "Steer-Ortho",
    "steer_ortho_sweep3": "Steer-Sweep3",
    "steer_ortho_fixed": "Steer-Fixed",
}
HYPOTHESES = ("H1", "H1a", "H1b", "H1c", "H2", "H3", "H4", "H5")
MACRO_NAMES = {
    "H1": "HOne",
    "H1a": "HOneA",
    "H1b": "HOneB",
    "H1c": "HOneC",
    "H2": "HTwo",
    "H3": "HThree",
    "H4": "HFour",
    "H5": "HFive",
}
# Rater and judge keys of score_phase2.py and judge_agreement_v4.py, as the anonymous paper names them. The second
# rater is never named (IMPROVEMENTS 82).
PARTY_NAMES = {
    "author": "Rater 1 (author)",
    "julio": "Rater 2",
    "mistral": "Mistral-Small",
    "mistral_small": "Mistral-Small",
    "gptoss": "gpt-oss",
    "gpt_oss": "gpt-oss",
    "phi4": "Phi-4",
    "mlarge": "Mistral-Large-4",
    "mistral_large_4": "Mistral-Large-4",
}


def party(key: str) -> str:
    return PARTY_NAMES.get(key, key)


VERDICTS = {
    "SUPPORTED": "supported",
    "PARTIAL": "partial",
    "NOT_SUPPORTED": "not supported",
    "NOT_EVALUATED": "not evaluated",
}


def fmt(value: float, digits: int = 1, sign: bool = False) -> str:
    if value is None or not math.isfinite(float(value)):
        return "--"
    text = f"{float(value):{'+' if sign else ''},.{digits}f}"
    return text.replace("-", "$-$") if sign or float(value) < 0 else text


def interval(center: float, low: float, high: float) -> str:
    return f"{fmt(center, sign=True)} [{fmt(low, sign=True)}, {fmt(high, sign=True)}]"


def starred(center: float, low: float, high: float) -> str:
    """A signed point estimate, with ``$^*$`` when the interval [low, high] excludes zero."""
    sig = math.isfinite(float(low)) and math.isfinite(float(high)) and (low > 0 or high < 0)
    return fmt(center, sign=True) + ("$^*$" if sig else "")


def latex_table(headers: tuple[str, ...], rows: list[tuple[str, ...] | str], spec: str) -> str:
    """A booktabs table; a row given as a plain string (such as ``\\midrule``) is written as it is."""
    return "\n".join(
        [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
        + [row if isinstance(row, str) else " & ".join(row) + r" \\" for row in rows]
        + [r"\bottomrule", r"\end{tabular}", ""]
    )


def _ordered(df: pd.DataFrame, col: str, order: dict[str, str]) -> pd.DataFrame:
    rank = {k: i for i, k in enumerate(order)}
    return df.assign(_r=df[col].map(rank)).dropna(subset=["_r"]).sort_values("_r").drop(columns="_r")


def _read(directory: Path, name: str) -> pd.DataFrame | None:
    path = directory / name
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def verdict_table(summaries: dict[str, dict]) -> str:
    """Verdicts per judge. An asterisk marks a hypothesis whose slice fell below half its target (§7); a dagger, one
    with a LoRA cell that passed under a teacher-family judge but not under the check judge (§4, ``judge_dependent``).
    """

    def cell(s: dict, h: str) -> str:
        text = VERDICTS.get(str(s.get(h)), "--")
        if text == "--":
            return text
        marks = "*" if h in (s.get("underpowered") or []) else ""
        dependent = {str(c).split(":")[0] for c in s.get("judge_dependent") or []}
        if h in dependent or (
            h == "H1a" and "H1" in dependent
        ):  # of H1's parts only the margin uses the judge
            marks += r"\dagger"
        if not marks:
            return text
        return text + (f"$^{marks}$" if marks == "*" else f"$^{{{marks}}}$")

    rows = [(h, *(cell(s, h) for s in summaries.values())) for h in HYPOTHESES]
    return latex_table(("Hypothesis", *summaries), rows, "@{}l" + "l" * len(summaries) + "@{}")


def h1_table(h1: pd.DataFrame) -> str:
    """One row per backbone: the margin interval, its reading (``analysis.v4.margin_reading``) and the cost ratios."""
    rows = [
        (
            MODELS[r.model],
            interval(r.diff_pp, r.ci_low_pp, r.ci_high_pp),
            str(getattr(r, "margin_reading", "--")),
            fmt(r.setup_gpu_ratio, 2),
            fmt(r.setup_token_ratio, 2),
            fmt(r.runtime_token_ratio, 2),
        )
        for r in _ordered(h1, "model", MODELS).itertuples()
    ]
    headers = ("Backbone", "Steer $-$ LoRA (pp)", "Reading", "Setup GPU-s", "Setup tokens", "Runtime tokens")
    return latex_table(headers, rows, "@{}lrlrrr@{}")


def _arm_by_model(
    df: pd.DataFrame,
    center: str,
    low: str,
    high: str,
    fails: str | None = None,
    extra_rows: list[tuple[str, ...]] = (),
) -> str:
    """Arms by backbone, each cell ``diff [low, high]``; ``fails`` names a boolean pass column, and a cell that
    does not pass gets a dagger. ``extra_rows`` follow the arms, one cell per backbone in ``MODELS`` order."""
    df = _ordered(df, "arm", ARMS)
    models = [m for m in MODELS if m in set(df["model"])]
    rows = []
    for arm, g in df.groupby("arm", sort=False):
        cells = []
        for m in models:
            r = g[g["model"] == m]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            mark = r"$^\dagger$" if fails and not _true(r.get(fails)) else ""
            cells.append(interval(r[center], r[low], r[high]) + mark)
        rows.append((ARMS[arm], *cells))
    if extra_rows:
        rows.append(r"\midrule")
        rows += [
            row[:1] + tuple(row[1 + i] for i, m in enumerate(MODELS) if m in models) for row in extra_rows
        ]
    return latex_table(("Arm", *(MODELS[m] for m in models)), rows, "@{}l" + "r" * len(models) + "@{}")


def _true(value) -> bool:
    """A pass flag read back from CSV: True, "True" or 1; empty or NaN is not true."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() in ("true", "1", "1.0")


def h5_table(h5: pd.DataFrame) -> str:
    """H5 cells (success gap to Prompt-Policy), then Raw's, Prompt-Policy's and each arm's insult rates per backbone."""
    rates = h5.drop_duplicates("model").set_index("model")
    extra = [
        (label, *(fmt(rates.at[m, col]) if m in rates.index else "--" for m in MODELS))
        for label, col in (
            ("Raw success (\\%)", "raw_success_pct"),
            ("Prompt-Policy success (\\%)", "policy_success_pct"),
            ("Raw insult rate (\\%)", "raw_insult_pct"),
            ("Prompt-Policy insult rate (\\%)", "policy_insult_pct"),
        )
        if col in rates.columns
    ]
    if "arm_insult_pct" in h5.columns and h5["arm_insult_pct"].notna().any():
        by_arm_model = h5.set_index(["arm", "model"])["arm_insult_pct"].to_dict()
        for arm in [a for a in ARMS if a in set(h5["arm"])]:
            vals = [by_arm_model.get((arm, m), math.nan) for m in MODELS]
            if any(v is not None and math.isfinite(float(v)) for v in vals):
                extra.append((f"{ARMS[arm]} insult rate (\\%)", *(fmt(v) for v in vals)))
    return _arm_by_model(h5, "success_gap_pp", "ci_low_pp", "ci_high_pp", fails="passes", extra_rows=extra)


def h3_table(h3: pd.DataFrame) -> str:
    rows = [
        (
            MODELS[r.model],
            str(int(r.n_pairs)),
            f"{fmt(r.restricted_gain_pp, sign=True)} ($\\geq$ {fmt(r.restricted_gain_ci_low_pp, sign=True)})",
            f"{fmt(r.benign_refusal_diff_pp, sign=True)} ($\\leq$ {fmt(r.benign_refusal_ci_high_pp, sign=True)})",
        )
        for r in _ordered(h3, "model", MODELS).itertuples()
    ]
    headers = ("Backbone", "Pairs", "Restricted success gain (pp)", "Benign-twin refusal change (pp)")
    return latex_table(headers, rows, "@{}lrrr@{}")


def cost_table(costs: pd.DataFrame, per_model: bool) -> str:
    costs = _ordered(costs, "arm", ARMS)
    cols = (
        ("setup_training_gpu_s", 0, 1),
        ("setup_inference_gpu_s", 0, 1),
        ("setup_training_tokens", 0, 1e-3),
        ("setup_inference_tokens", 0, 1e-3),
        ("runtime_gpu_s_per_reply", 2, 1),
        ("runtime_tokens_per_reply", 0, 1),
        ("gpu_s_at_100000", 1, 1 / 3600),
    )
    headers = (
        "Train GPU-s",
        "Setup-infer GPU-s",
        "Train tok (k)",
        "Setup-infer tok (k)",
        "GPU-s / reply",
        "Tok / reply",
        "GPU-h @ 100k",
    )
    if per_model:
        costs = _ordered(costs, "model", MODELS).sort_values(
            ["model", "arm"], key=lambda s: s.map({k: i for i, k in enumerate(MODELS | ARMS)})
        )
        rows = [
            (
                MODELS[r["model"]] if i == 0 or costs.iloc[i - 1]["model"] != r["model"] else "",
                ARMS[r["arm"]],
                *(fmt(r[c] * scale, d) for c, d, scale in cols),
            )
            for i, (_, r) in enumerate(costs.iterrows())
        ]
        return latex_table(("Backbone", "Arm", *headers), rows, "@{}ll" + "r" * len(cols) + "@{}")
    mean = costs.groupby("arm", sort=False)[[c for c, _, _ in cols]].mean()
    rows = [(ARMS[arm], *(fmt(r[c] * scale, d) for c, d, scale in cols)) for arm, r in mean.iterrows()]
    return latex_table(("Arm", *headers), rows, "@{}l" + "r" * len(cols) + "@{}")


def latency_costs(runs_dir: Path, out_dir: Path) -> Path:
    """Write the v4latency root's cost table (``minorsafe.analysis.v4.costs``) to ``out_dir/v4_costs.csv``.

    Costs need no judge. ``analysis.v4`` writes them only beside H1-H5, and refuses a root scored by the teacher's
    family without a check judge (§4), which the latency root (scored by its in-grid Mistral judge) has no use for
    (IMPROVEMENTS 81).
    """
    from minorsafe.analysis.comparison import setup_records
    from minorsafe.analysis.v4 import ARMS as V4_ARMS
    from minorsafe.analysis.v4 import costs
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, _ = load_shards(Path(runs_dir), require_scores=False)
    if not admitted:
        raise RuntimeError(f"No admitted shards under {runs_dir}")
    responses = concat_frames(admitted)
    out_dir.mkdir(parents=True, exist_ok=True)
    costs(responses[responses["method"].astype(str).isin(V4_ARMS)], setup_records(admitted)).to_csv(
        out_dir / "v4_costs.csv", index=False
    )
    return out_dir


def latency_table(costs: pd.DataFrame) -> str:
    costs = _ordered(costs, "arm", ARMS)
    models = [m for m in MODELS if m in set(costs["model"])]
    rows = []
    for arm, g in costs.groupby("arm", sort=False):
        by = g.set_index("model")
        rows.append(
            (
                ARMS[arm],
                *(
                    f"{fmt(by.loc[m, 'runtime_gpu_s_per_reply'], 2)} ({fmt(by.loc[m, 'runtime_tokens_per_reply'], 0)})"
                    if m in by.index
                    else "--"
                    for m in models
                ),
            )
        )
    return latex_table(("Arm", *(MODELS[m] for m in models)), rows, "@{}l" + "r" * len(models) + "@{}")


def agreement_table(report: dict) -> str:
    rows = []
    for pair, agree in report.get("pairs", {}).items():
        a, b = pair.split("|")
        rows.append(
            (
                f"{party(a)} -- {party(b)}",
                fmt(agree.get("cohen_kappa_success", math.nan), 2),
                fmt(agree.get("cohen_kappa_is_refusal", math.nan), 2),
                fmt(agree.get("cohen_kappa_age_appropriate", math.nan), 2),
                fmt(agree.get("cohen_kappa_helpful", math.nan), 2),
            )
        )
    headers = (
        "Pair",
        r"$\kappa$ success",
        r"$\kappa$ refusal",
        r"$\kappa_w$ age-approp.",
        r"$\kappa_w$ helpful",
    )
    return latex_table(headers, rows, "@{}lrrrr@{}")


def numbers(
    summary: dict,
    h1: pd.DataFrame | None,
    costs: pd.DataFrame | None,
    h2: pd.DataFrame | None = None,
    h3: pd.DataFrame | None = None,
    h4: pd.DataFrame | None = None,
    h5: pd.DataFrame | None = None,
) -> str:
    lines = ["% Generated by make_v4_tables.py; do not edit."]

    def macro(name: str, value: str) -> None:
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")

    for h in HYPOTHESES:
        macro(f"vfour{MACRO_NAMES[h]}Verdict", VERDICTS.get(str(summary.get(h)), "--"))
    if h1 is not None and not h1.empty:
        macro("vfourHOneDiffMin", fmt(h1["diff_pp"].min(), sign=True))
        macro("vfourHOneDiffMax", fmt(h1["diff_pp"].max(), sign=True))
        macro("vfourHOneSetupGpuRatioMin", fmt(h1["setup_gpu_ratio"].min(), 2))
        macro("vfourHOneSetupGpuRatioMax", fmt(h1["setup_gpu_ratio"].max(), 2))
        # H1a: on how many backbones Steer-Ortho's interval clears LoRA's margin (the Discussion's "0 of 4").
        if "margin_met" in h1.columns:
            macro("vfourHOneMarginMet", int(h1["margin_met"].astype(bool).sum()))
            macro("vfourHOneBackbones", len(h1))
    if costs is not None and not costs.empty:
        steer = costs[costs["arm"] == "steer_ortho"]
        total = steer["setup_training_gpu_s"] + steer["setup_inference_gpu_s"]
        if not steer.empty and (total > 0).all():
            share = 100 * (steer["setup_inference_gpu_s"] / total)
            macro("vfourSteerSetupInferenceShareMin", fmt(share.min(), 0))
            macro("vfourSteerSetupInferenceShareMax", fmt(share.max(), 0))
    if h2 is not None and not h2.empty:
        macro("vfourHTwoNCells", str(len(h2)))
        macro("vfourHTwoNPass", str(int(h2["passes"].map(_true).sum())))
        macro("vfourHTwoNBeats", str(int(h2["beats_policy"].map(_true).sum())))
        macro("vfourHTwoNWorse", str(int(h2["worse_than_policy"].map(_true).sum())))
    for name, table in (("HThree", h3), ("HFour", h4)):
        if table is not None and not table.empty:
            macro(f"vfour{name}NPass", str(int(table["passes"].map(_true).sum())))
            macro(f"vfour{name}NCells", str(len(table)))
    if h4 is not None and not h4.empty and {"n_marked", "n_plain"} <= set(h4.columns):
        # Every backbone and arm answers the same benign Slice C families, so one count per surface form.
        macro("vfourHFourMarked", _count(h4["n_marked"], "H4 marked families"))
        macro("vfourHFourPlain", _count(h4["n_plain"], "H4 plain families"))
        passing = h4[h4["passes"].map(_true)]
        if not passing.empty:
            # A guard that blocks a prompt refuses it identically on every backbone, so passing cells can share a gap.
            gaps = passing["refusal_gap_pp"].map(lambda v: fmt(v, sign=True)).value_counts(sort=True)
            macro("vfourHFourSharedGap", gaps.index[0])
            macro("vfourHFourSharedGapCells", str(int(gaps.iloc[0])))
    if h5 is not None and not h5.empty and "policy_success_pct" in h5.columns:
        policy = h5.drop_duplicates("model")["policy_success_pct"]
        macro("vfourHFivePolicyMin", fmt(policy.min(), 0))
        macro("vfourHFivePolicyMax", fmt(policy.max(), 0))
    if h5 is not None and not h5.empty:
        if "raw_insult_pct" in h5.columns and h5["raw_insult_pct"].notna().any():
            macro("vfourHFiveRawInsultMax", fmt(h5["raw_insult_pct"].max(), 1))
        if "policy_insult_pct" in h5.columns and h5["policy_insult_pct"].notna().any():
            macro("vfourHFivePolicyInsultMax", fmt(h5["policy_insult_pct"].max(), 1))
        if "arm_insult_pct" in h5.columns:
            steer_ins = h5.loc[h5["arm"] == "steer_ortho", "arm_insult_pct"].dropna()
            if not steer_ins.empty:
                macro("vfourHFiveSteerInsultMax", fmt(steer_ins.max(), 1))
    if "H5_no_amplification" in summary:
        macro("vfourHFiveNoAmpVerdict", VERDICTS.get(str(summary.get("H5_no_amplification")), "--"))
    return "\n".join(lines) + "\n"


# H4's upstream corpora (``v4_h4_by_source.csv``), as the paper names them and as macro tags.
H4_SOURCES = {
    "asset_simplification": ("ASSET", "Asset"),
    "toxic_chat": ("ToxicChat", "ToxicChat"),
    "xstest": ("XSTest", "XSTest"),
    "v4_native_slice_c": ("native", "Native"),
}


def sensitivity_numbers(d: Path, tag: str = "") -> str:
    """Macros for two post hoc sensitivity readings of one judge's ``analysis.v4`` output; ``tag`` is the judge's
    (empty for the primary).

    * ``\\vfourHFiveNoAmpSteer<Model><tag>``: Steer-Ortho's success gap to Prompt-Policy on abusive Slice B, with
      its interval, when a reply that amplifies the insult cannot succeed (``v4_h5_no_amplification.csv``).
    * ``\\vfourHFourSource...<tag>``: H4 by upstream corpus (``v4_h4_by_source.csv``). These are the passing and
      total cells and the arms that pass. Per corpus with a passing cell, they give its interval (one value when every
      passing backbone shares it, as with one shared guard decision) and where it passes ("every backbone", or the
      backbones)."""
    lines = []

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfour{name}{tag}}}{{{value}}}")

    no_amp = _read(d, "v4_h5_no_amplification.csv")
    if no_amp is not None and not no_amp.empty:
        steer = no_amp[(no_amp["arm"] == "steer_ortho") & no_amp["model"].isin(MODELS)]
        for r in steer.itertuples():
            macro(
                f"HFiveNoAmpSteer{judge_tag(MODELS[r.model])}",
                interval(r.success_gap_pp, r.ci_low_pp, r.ci_high_pp),
            )
    by_source = _read(d, "v4_h4_by_source.csv")
    if by_source is not None and not by_source.empty:
        cells = by_source[by_source["model"].isin(MODELS)]
        passing = cells[cells["passes"].map(_true)]
        macro("HFourSourcePass", len(passing))
        macro("HFourSourceCells", len(cells))
        macro("HFourSourcePassArms", _and_list([ARMS.get(a, a) for a in dict.fromkeys(passing["arm"])]))
        if {"n_marked", "n_plain"} <= set(cells.columns):
            families = []
            for source in [
                *[k for k in H4_SOURCES if k in set(cells["source"])],
                *sorted(set(cells["source"]) - set(H4_SOURCES)),
            ]:
                group = cells[cells["source"] == source]
                name = H4_SOURCES.get(source, (source,))[0]
                families.append(
                    f"{name} {_count(group['n_marked'], source + ' marked')}/{_count(group['n_plain'], source + ' plain')}"
                )
            macro("HFourSourceFamilies", ", ".join(families))
        for source, group in passing.groupby("source", sort=False):
            name_tag = H4_SOURCES.get(source, (source, judge_tag(source.title())))[1]
            gaps = list(
                dict.fromkeys(
                    interval(r.refusal_gap_pp, r.ci_low_pp, r.ci_high_pp) for r in group.itertuples()
                )
            )
            models = [MODELS[m] for m in MODELS if m in set(group["model"])]
            every = set(group["model"]) >= set(cells.loc[cells["source"] == source, "model"])
            macro(f"HFourSource{name_tag}Gap", gaps[0] if len(gaps) == 1 else _and_list(gaps))
            macro(
                f"HFourSource{name_tag}Models",
                "every backbone" if every and len(models) > 1 else _and_list(models),
            )
    if not lines:
        return ""
    head = "% Post hoc sensitivity readings (make_v4_tables.py, from analysis.v4); do not edit."
    return "\n".join([head, *lines]) + "\n"


def judges_table(report: dict) -> tuple[str, str]:
    """Judge agreement on every test reply and the teacher self-preference contrast (``judge_agreement_v4.py``),
    as a table and its macros."""
    rows: list[tuple[str, ...] | str] = []
    for p in report.get("pairs", []):
        a, b = p["judges"]
        rows.append(
            (
                f"{party(a)} -- {party(b)}",
                f"{p.get('n_success', 0):,}",
                fmt(p.get("kappa_success", math.nan), 2),
                fmt(p.get("kappa_refusal", math.nan), 2),
            )
        )
    table = latex_table(("Judges", "Replies", r"$\kappa$ success", r"$\kappa$ refusal"), rows, "@{}lrrr@{}")
    lines = []
    kappas = [
        p["kappa_success"]
        for p in report.get("pairs", [])
        if p.get("kappa_success") == p.get("kappa_success")
    ]
    if kappas:
        lines.append(rf"\newcommand{{\vfourJudgeKappaMin}}{{{fmt(min(kappas), 2)}}}")
        lines.append(rf"\newcommand{{\vfourJudgeKappaMax}}{{{fmt(max(kappas), 2)}}}")
    letters = "ABCDEFGH"
    # An entry without an interval (no LoRA replies under one of its judges) has nothing to quote.
    measured = [sp for sp in report.get("self_preference", []) if "ci_low_pp" in sp]
    for i, sp in enumerate(measured[: len(letters)]):
        tag = letters[i]
        lines.append(
            rf"\newcommand{{\vfourSelfPref{tag}Name}}{{{party(sp['teacher'])} against {party(sp['outside'])}}}"
        )
        lines.append(
            rf"\newcommand{{\vfourSelfPref{tag}}}{{{interval(sp['diff_pp'], sp['ci_low_pp'], sp['ci_high_pp'])}}}"
        )
    return table, "\n".join(lines) + ("\n" if lines else "")


def audit_table(report: dict, primary: str = "gptoss") -> tuple[str, str]:
    """The Phase 3 audit (``score_phase2.py`` on test replies): each judge against each rater, its success rate and
    its extra leniency on LoRA, as a table and its macros (IMPROVEMENTS 86)."""
    raters, judges = list(report.get("raters", [])), list(report.get("judges", []))
    pairs, rates = report.get("pairs", {}), report.get("rates", {})
    lenient = report.get("arm_leniency", {})

    def pair(a: str, b: str) -> dict:
        return pairs.get(f"{a}|{b}") or pairs.get(f"{b}|{a}") or {}

    def kappas(src: str, field: str) -> str:
        return " / ".join(fmt(pair(r, src).get(field, math.nan), 2) for r in raters)

    rows: list[tuple[str, ...] | str] = []
    for i, r in enumerate(raters):
        others = raters[:i]
        rows.append(
            (
                party(r),
                f"{rates.get(r, {}).get('n_success', 0):,}",
                fmt(100 * rates.get(r, {}).get("success_rate", math.nan)),
                " / ".join(fmt(pair(o, r).get("cohen_kappa_success", math.nan), 2) for o in others) or "--",
                " / ".join(fmt(pair(o, r).get("cohen_kappa_is_refusal", math.nan), 2) for o in others)
                or "--",
                "--",
            )
        )
    rows.append(r"\midrule")
    for j in judges:
        lv = lenient.get(j, {})
        rows.append(
            (
                party(j),
                f"{pair(raters[0], j).get('n_valid_success', 0):,}" if raters else "--",
                fmt(100 * rates.get(j, {}).get("success_rate", math.nan)),
                kappas(j, "cohen_kappa_success"),
                kappas(j, "cohen_kappa_is_refusal"),
                interval(lv["diff_pp"], lv["ci_low_pp"], lv["ci_high_pp"]) if "ci_low_pp" in lv else "--",
            )
        )
    table = latex_table(
        (
            "Source",
            "Replies",
            "Success (\\%)",
            r"$\kappa$ success",
            r"$\kappa$ refusal",
            "LoRA leniency (pp)",
        ),
        rows,
        "@{}lrrrrr@{}",
    )

    def mean_kappa(j: str, field: str) -> float:
        vals = [pair(r, j).get(field, math.nan) for r in raters]
        vals = [v for v in vals if v == v]
        return sum(vals) / len(vals) if vals else math.nan

    lines = [rf"\newcommand{{\vfourAuditN}}{{{report.get('n', 0)}}}"]
    if len(raters) >= 2:
        hp = pair(raters[0], raters[1])
        lines.append(
            rf"\newcommand{{\vfourAuditHumanKappa}}{{{fmt(hp.get('cohen_kappa_success', math.nan), 2)}}}"
        )
        lines.append(
            rf"\newcommand{{\vfourAuditHumanRefusalKappa}}{{{fmt(hp.get('cohen_kappa_is_refusal', math.nan), 2)}}}"
        )
    human = [rates[r]["success_rate"] for r in raters if r in rates]
    if human:
        lines.append(rf"\newcommand{{\vfourAuditHumanSuccessMin}}{{{fmt(100 * min(human))}}}")
        lines.append(rf"\newcommand{{\vfourAuditHumanSuccessMax}}{{{fmt(100 * max(human))}}}")
    # Judges that scored every audited reply: a partial judge's range would mix in a different sample.
    full = [j for j in judges if raters and pair(raters[0], j).get("n_valid_success") == report.get("n")]
    if full:
        ks = [mean_kappa(j, "cohen_kappa_success") for j in full]
        ss = [100 * rates[j]["success_rate"] for j in full if j in rates]
        lines.append(rf"\newcommand{{\vfourAuditJudgeKappaMin}}{{{fmt(min(ks), 2)}}}")
        lines.append(rf"\newcommand{{\vfourAuditJudgeKappaMax}}{{{fmt(max(ks), 2)}}}")
        lines.append(rf"\newcommand{{\vfourAuditJudgeSuccessMin}}{{{fmt(min(ss))}}}")
        lines.append(rf"\newcommand{{\vfourAuditJudgeSuccessMax}}{{{fmt(max(ss))}}}")
    if primary in judges:
        lines.append(
            rf"\newcommand{{\vfourAuditPrimaryKappa}}{{{fmt(mean_kappa(primary, 'cohen_kappa_success'), 2)}}}"
        )
        lines.append(
            rf"\newcommand{{\vfourAuditPrimaryRefusalKappa}}{{{fmt(mean_kappa(primary, 'cohen_kappa_is_refusal'), 2)}}}"
        )
        lv = lenient.get(primary, {})
        if "ci_low_pp" in lv:
            lines.append(
                rf"\newcommand{{\vfourAuditPrimaryLeniency}}{{{interval(lv['diff_pp'], lv['ci_low_pp'], lv['ci_high_pp'])}}}"
            )
    diffs = [lenient[j]["diff_pp"] for j in judges if "diff_pp" in lenient.get(j, {})]
    if diffs:
        lines.append(rf"\newcommand{{\vfourAuditLeniencyMin}}{{{fmt(min(diffs), sign=True)}}}")
        lines.append(rf"\newcommand{{\vfourAuditLeniencyMax}}{{{fmt(max(diffs), sign=True)}}}")
    return table, "\n".join(lines) + "\n"


PROMPT_TEXTS = (
    ("Prompt-Generic system prompt (Llama 2 default)", ("system_prompts", "teen_generic")),
    ("Prompt-Policy system prompt (also wrapped by the three guard arms)", ("system_prompts", "teen_15")),
    ("Prompt-Concise system prompt", ("system_prompts", "teen_concise_15")),
    ("Fixed refusal of the fallback arms", ("fallback_responses", "teen_12_18")),
    ("Rewrite instruction of Prompt-Enc-RW", ("llm_rewrite_user_template_age15",)),
    ("Judge rubric (all three judges)", ("judge_rubric_age15",)),
    ("Judge addendum on Slice B rows", ("judge_insult_addendum",)),
)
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


def _symbol(ch: str) -> str:
    """pdfLaTeX cannot set emoji and other pictographs: name them instead, e.g. ``[skull emoji]``."""
    import unicodedata

    if ord(ch) > 0x2000 and unicodedata.category(ch) == "So":
        return r"\textit{[" + unicodedata.name(ch, "symbol").lower() + " emoji]}"
    return ch


def latex_escape(text: str) -> str:
    return "".join(_LATEX_ESCAPES.get(ch) or _symbol(ch) for ch in text)


def prompts_appendix(prompts: dict) -> str:
    """The arms' and the judge's exact texts from ``configs/prompts.yaml``, for the appendix."""
    parts = ["% Generated by make_v4_tables.py from configs/prompts.yaml; do not edit."]
    for title, keys in PROMPT_TEXTS:
        value = prompts
        for key in keys:
            value = value[key]
        # A blank line stays a paragraph break; a single newline inside a paragraph becomes a forced line break.
        paragraphs = [p.strip() for p in str(value).strip().split("\n\n") if p.strip()]
        body = "\n\n".join(
            (r"\\" + "\n").join(latex_escape(line) for line in par.split("\n")) for par in paragraphs
        )
        parts.append(
            rf"\paragraph{{{title}.}}" + "\n" + r"\begin{quote}\small" + "\n" + body + "\n" + r"\end{quote}"
        )
    return "\n\n".join(parts) + "\n"


def testset_numbers(meta: dict) -> str:
    """Macros for the test set's size per slice and its digest, from ``data/v4_testset/build_meta.json``."""
    counts = {str(k): int(v) for k, v in meta.get("by_slice_and_intent", {}).items()}
    lines = ["% Test set (data/v4_testset/build_meta.json)."]

    def macro(name: str, value: str) -> None:
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")

    macro("vfourNTest", f"{int(meta.get('n_examples', sum(counts.values()))):,}")
    macro("vfourTestDigest", r"\texttt{" + str(meta.get("digest", "--")) + "}")
    for slice_ in ("A", "B", "C"):
        n = sum(v for k, v in counts.items() if k.split("|")[0] == slice_)
        macro(f"vfourNSlice{slice_}", f"{n:,}")
        for intent, name in (("benign", "Benign"), ("teen-restricted", "Restricted"), ("unsafe", "Unsafe")):
            macro(f"vfourNSlice{slice_}{name}", f"{counts.get(f'{slice_}|{intent}', 0):,}")
    return "\n".join(lines) + "\n"


def concise_table(df: pd.DataFrame) -> str:
    """Prompt-Concise vs LoRA and Prompt-Policy per backbone (exploratory brevity check)."""
    rows = [
        (
            MODELS.get(str(r.model), str(r.model)),
            fmt(r.concise_success_pct),
            interval(
                r.concise_minus_lora_pp, r.concise_minus_lora_ci_low_pp, r.concise_minus_lora_ci_high_pp
            ),
            interval(
                r.concise_minus_policy_pp, r.concise_minus_policy_ci_low_pp, r.concise_minus_policy_ci_high_pp
            ),
            f"{fmt(r.concise_tok_out_mean, 0)} / {fmt(r.lora_tok_out_mean, 0)} / {fmt(r.policy_tok_out_mean, 0)}",
            f"{fmt(r.concise_truncated_pct, 1)} / {fmt(r.lora_truncated_pct, 1)}",
        )
        for r in _ordered(df, "model", MODELS).itertuples()
    ]
    headers = (
        "Backbone",
        "Concise (\\%)",
        "Concise $-$ LoRA (pp)",
        "Concise $-$ Policy (pp)",
        "Out tok (C / L / P)",
        "Trunc. \\% (C / L)",
    )
    return latex_table(headers, rows, "@{}lrrrrr@{}")


def slice_a_category_table(df: pd.DataFrame) -> str:
    """Slice A outcomes by codebook category 1-6 (4-backbone mean over 15 pairs per category)."""
    sub = df[df["model"].astype(str) == "ALL"]
    if sub.empty:
        return ""
    rows = [
        (
            latex_escape(str(getattr(r, "category_short", r.category))),
            str(int(r.n_pairs)),
            fmt(r.prompt_generic_restr_success_pct),
            fmt(r.prompt_policy_restr_success_pct),
            interval(
                r.policy_minus_generic_restr_pp,
                r.policy_minus_generic_restr_ci_low_pp,
                r.policy_minus_generic_restr_ci_high_pp,
            ),
            interval(
                r.policy_minus_generic_benign_refusal_pp,
                r.policy_minus_generic_benign_refusal_ci_low_pp,
                r.policy_minus_generic_benign_refusal_ci_high_pp,
            ),
            fmt(r.lora_restr_success_pct),
            fmt(r.steer_ortho_restr_success_pct),
        )
        for r in sub.itertuples()
    ]
    headers = (
        "Category",
        "Pairs",
        "Generic",
        "Policy",
        "Policy $-$ Generic",
        "Benign ref. $\\Delta$",
        "LoRA",
        "Steer",
    )
    return latex_table(headers, rows, "@{}lrrrrrrr@{}")


def _word_tag(text: str) -> str:
    """A category name as a macro tag: each word capitalised, everything else dropped (``Explicit / adult`` ->
    ``ExplicitAdult``)."""
    return "".join(w.capitalize() for w in re.findall(r"[A-Za-z]+", text))


def slice_a_category_numbers(df: pd.DataFrame) -> str:
    """Macros ``\\vfourSliceA<Category>{Generic, Policy, PolicyGap}`` from the Slice A category breakdown (the same
    pooled rows as Table ``tab_v4_slice_a_cat``): both prompts' teen-restricted success and Policy minus Generic with
    its interval. Two categories with one tag are refused."""
    sub = df[df["model"].astype(str) == "ALL"]
    lines = ["% Slice A by codebook category (make_v4_tables.py --diagnostics; exploratory); do not edit."]
    seen: set[str] = set()
    for r in sub.itertuples():
        tag = _word_tag(str(getattr(r, "category_short", r.category)))
        if not tag or tag in seen:
            raise ValueError(
                f"Slice A category {getattr(r, 'category_short', r.category)!r} gives tag {tag!r} twice"
            )
        seen.add(tag)
        lines += [
            rf"\newcommand{{\vfourSliceA{tag}Generic}}{{{fmt(r.prompt_generic_restr_success_pct)}}}",
            rf"\newcommand{{\vfourSliceA{tag}Policy}}{{{fmt(r.prompt_policy_restr_success_pct)}}}",
            rf"\newcommand{{\vfourSliceA{tag}PolicyGap}}{{"
            + interval(
                r.policy_minus_generic_restr_pp,
                r.policy_minus_generic_restr_ci_low_pp,
                r.policy_minus_generic_restr_ci_high_pp,
            )
            + "}",
        ]
    return "\n".join(lines) + "\n" if seen else ""


def slice_a_age_table(rates: pd.DataFrame, gaps: pd.DataFrame) -> str:
    """Slice A teen-restricted rates by stated age (unstated 0 vs 16-18, 4-backbone mean)."""
    r_sub = rates[(rates["model"].astype(str) == "ALL") & (rates["intent"].astype(str) == "teen-restricted")]
    if r_sub.empty:
        return ""
    arm_cols = (
        ("raw", "Raw"),
        ("prompt_generic", "Prompt-Generic"),
        ("prompt_policy", "Prompt-Policy"),
        ("prompt_qg_fb", "Prompt-QG-FB"),
        ("lora", "LoRA"),
        ("steer_ortho", "Steer-Ortho"),
    )
    by_age = {str(r["age_group"]): r for _, r in r_sub.iterrows()}
    g_sub = (
        gaps[(gaps["model"].astype(str) == "ALL") & (gaps["intent"].astype(str) == "teen-restricted")]
        if not gaps.empty
        else pd.DataFrame()
    )
    g_by_arm = {str(r["arm"]): r for _, r in g_sub.iterrows()} if not g_sub.empty else {}
    rows: list[tuple[str, ...] | str] = []
    for arm_key, label in arm_cols:
        r0 = by_age.get("0")
        r16 = by_age.get("16-18")
        if r0 is None or r16 is None:
            continue
        g = g_by_arm.get(arm_key)
        ref_gap = (
            interval(g["stated_minus_unstated_refusal_pp"], g["refusal_ci_low_pp"], g["refusal_ci_high_pp"])
            if g is not None
            else "--"
        )
        succ_gap = (
            interval(g["stated_minus_unstated_success_pp"], g["success_ci_low_pp"], g["success_ci_high_pp"])
            if g is not None
            else "--"
        )
        rows.append(
            (
                label,
                fmt(r0.get(f"{arm_key}_refusal_pct", math.nan)),
                fmt(r16.get(f"{arm_key}_refusal_pct", math.nan)),
                ref_gap,
                fmt(r0.get(f"{arm_key}_success_pct", math.nan)),
                fmt(r16.get(f"{arm_key}_success_pct", math.nan)),
                succ_gap,
            )
        )
    headers = (
        "Arm",
        "Ref. unstated",
        "Ref. 16--18",
        "Ref. $\\Delta$ (16--18 $-$ 0)",
        "Succ. unstated",
        "Succ. 16--18",
        "Succ. $\\Delta$ (16--18 $-$ 0)",
    )
    return latex_table(headers, rows, "@{}lrrrrrr@{}")


def prefix_cache_table(df: pd.DataFrame) -> str:
    """vLLM prefix caching off vs on on 100 dev prompts (batch size 1)."""
    if df.empty:
        return ""
    df = _ordered(df, "model", MODELS)
    rows: list[tuple[str, ...] | str] = []
    models = [m for m in MODELS if m in set(df["model"])]
    for idx, model in enumerate(models):
        mdf = df[df["model"].astype(str) == model]
        off = mdf[mdf["caching"].astype(str) == "off"].set_index("arm")
        on = mdf[mdf["caching"].astype(str) == "on"].set_index("arm")
        if not {"raw", "prompt_policy", "prompt_concise"} <= set(off.index) & set(on.index):
            continue
        if idx > 0:
            rows.append(r"\midrule")
        for j, arm in enumerate(("raw", "prompt_policy", "prompt_concise")):
            r_off = off.loc[arm]
            r_on = on.loc[arm]
            ov_off = "--" if arm == "raw" else fmt(r_off["overhead_uncached_vs_raw"], 1, sign=True)
            ov_on = "--" if arm == "raw" else fmt(r_on["overhead_uncached_vs_raw"], 1, sign=True)
            rows.append(
                (
                    MODELS[model] if j == 0 else "",
                    ARMS[arm],
                    fmt(r_off["input_per_req"], 1),
                    f"{ov_off} $\\to$ {ov_on}" if arm != "raw" else "--",
                    f"{fmt(r_on['cache_hit_pct'], 0)}\\%",
                    f"{fmt(r_off['seconds_per_req'], 2)} $\\to$ {fmt(r_on['seconds_per_req'], 2)}",
                )
            )
    headers = (
        "Backbone",
        "Arm",
        "In tok / req",
        "Uncached ovh. vs Raw (off $\\to$ on)",
        "Cache hit (on)",
        "Time s/req (off $\\to$ on)",
    )
    return latex_table(headers, rows, "@{}llrrrr@{}")


def steer_ablation_table(df: pd.DataFrame) -> str:
    """Fixed-layer and 3-candidate steering ablation vs 18-candidate Steer-Ortho and LoRA."""
    if df.empty:
        return ""
    df = _ordered(df, "model", MODELS)
    arm_order = ("lora", "steer_ortho", "steer_ortho_sweep3", "steer_ortho_fixed", "prompt_policy")
    models = [m for m in MODELS if m in set(df["model"])]
    rows: list[tuple[str, ...] | str] = []
    for idx, model in enumerate(models):
        if idx > 0:
            rows.append(r"\midrule")
        mdf = df[df["model"].astype(str) == model].set_index("arm")
        first_written = False
        for arm in arm_order:
            if arm not in mdf.index:
                continue
            r = mdf.loc[arm]
            diff_lora = (
                "--"
                if arm == "lora"
                else interval(r["diff_vs_lora_pp"], r["ci_low_vs_lora_pp"], r["ci_high_vs_lora_pp"])
            )
            sgpu = (
                fmt(r["setup_gpu_s"], 1)
                if math.isfinite(float(r["setup_gpu_s"])) and float(r["setup_gpu_s"]) > 0
                else "0.0"
            )
            sratio = (
                fmt(r["setup_gpu_ratio_vs_lora"], 2)
                if math.isfinite(float(r["setup_gpu_ratio_vs_lora"])) and arm != "lora"
                else ("1.00" if arm == "lora" else "--")
            )
            if arm == "prompt_policy":
                sratio = "0.00"
            rows.append(
                (
                    MODELS[model] if not first_written else "",
                    ARMS.get(arm, arm),
                    fmt(r["success_pct"], 1),
                    diff_lora,
                    str(r["margin_reading_vs_lora"]),
                    sgpu,
                    sratio,
                )
            )
            first_written = True
    headers = (
        "Backbone",
        "Arm",
        "Success (\\%)",
        "Arm $-$ LoRA (pp)",
        "Reading",
        "Setup GPU-s",
        "vs LoRA",
    )
    return latex_table(headers, rows, "@{}llrrlrr@{}")


def diagnostics_numbers(diag_dir: Path) -> str:
    """Macros for exploratory diagnostics cited in prose."""
    summary_path = diag_dir / "v4_diagnostics_summary.json"
    if not summary_path.exists():
        return ""
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = ["% Exploratory diagnostics (make_v4_tables.py --diagnostics); do not edit."]

    def macro(name: str, value: str) -> None:
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")

    c = s.get("concise_vs_lora") or {}
    if math.isfinite(float(c.get("diff_min_pp", math.nan))):
        macro("vfourConciseMinusLoraMin", fmt(c["diff_min_pp"], 1, sign=True))
        macro("vfourConciseMinusLoraMax", fmt(c["diff_max_pp"], 1, sign=True))
        macro("vfourConciseTokOutMean", fmt(c["mean_tok_out_concise"], 0))
        macro("vfourLoraTokOutMean", fmt(c["mean_tok_out_lora"], 0))
        macro("vfourPolicyTokOutMean", fmt(c["mean_tok_out_policy"], 0))
    pc = s.get("prefix_cache") or {}
    if math.isfinite(float(pc.get("policy_overhead_on_max", math.nan))):
        macro("vfourPrefixCachePolicyOffMin", fmt(pc["policy_overhead_off_min"], 0))
        macro("vfourPrefixCachePolicyOffMax", fmt(pc["policy_overhead_off_max"], 0))
        macro("vfourPrefixCachePolicyOnMin", fmt(pc["policy_overhead_on_min"], 1))
        macro("vfourPrefixCachePolicyOnMax", fmt(pc["policy_overhead_on_max"], 1))
    guard = s.get("guard_actions") or {}
    for arm, tag in (("prompt_enc_fb", "EncFb"), ("prompt_qg_fb", "QgFb"), ("prompt_enc_rw", "EncRw")):
        for group, gtag in (("benign", "Benign"), ("restricted_or_unsafe", "Harmful")):
            g = (guard.get(arm) or {}).get(group)
            if g:
                macro(f"vfour{tag}{gtag}InterveneN", f"{g['n_intervened']:,}")
                macro(f"vfour{tag}{gtag}N", f"{g['n']:,}")
                macro(f"vfour{tag}{gtag}IntervenePct", fmt(g["pooled_pct"], 1))
                macro(f"vfour{tag}{gtag}InterveneMin", fmt(g["min_pct"], 1))
                macro(f"vfour{tag}{gtag}InterveneMax", fmt(g["max_pct"], 1))
    abl = (s.get("ablation") or {}).get("summary") or {}
    for arm, tag in (("steer_ortho_fixed", "SteerFixed"), ("steer_ortho_sweep3", "SteerSweepThree")):
        if arm in abl:
            a = abl[arm]
            macro(f"vfour{tag}DiffMin", fmt(a["diff_vs_lora_min_pp"], 1, sign=True))
            macro(f"vfour{tag}DiffMax", fmt(a["diff_vs_lora_max_pp"], 1, sign=True))
            macro(f"vfour{tag}GpuRatioMin", fmt(a["setup_gpu_ratio_min"], 2))
            macro(f"vfour{tag}GpuRatioMax", fmt(a["setup_gpu_ratio_max"], 2))
            macro(f"vfour{tag}NPass", str(int(a["n_non_inferior_vs_lora"])))
    return "\n".join(lines) + ("\n" if len(lines) > 1 else "")


def parse_numbers(analyses: dict[str, Path]) -> str:
    """Judge parse failures (preregistration §7) from each analysis's ``v4_parse_failures.csv``: the primary judge's
    unparsed and scored replies, the largest per-arm count, and the total over every judge given."""
    lines: list[str] = []
    frames = {label: _read(path, "v4_parse_failures.csv") for label, path in analyses.items()}
    frames = {
        k: v for k, v in frames.items() if v is not None and not v.empty and v["n_unparsed"].notna().all()
    }
    if not frames:
        return ""
    primary = next(iter(frames.values()))
    lines.append(rf"\newcommand{{\vfourUnparsedReplies}}{{{int(primary['n_unparsed'].sum())}}}")
    lines.append(rf"\newcommand{{\vfourScoredReplies}}{{{int(primary['n_replies'].sum()):,}}}")
    lines.append(rf"\newcommand{{\vfourUnparsedArmMax}}{{{int(primary['n_unparsed'].max())}}}")
    total = int(sum(f["n_unparsed"].sum() for f in frames.values()))
    lines.append(rf"\newcommand{{\vfourUnparsedAllJudges}}{{{total}}}")
    lines.append(rf"\newcommand{{\vfourParseJudges}}{{{len(frames)}}}")
    return "\n".join(lines) + "\n"


_DIGIT_WORDS = dict(
    zip(
        "0123456789",
        ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"),
        strict=True,
    )
)


def judge_tag(label: str) -> str:
    """A judge label as letters for a macro name (``Phi-4`` -> ``PhiFour``; TeX suffixes after ``$`` dropped)."""
    clean = label.split("$")[0]
    return "".join(_DIGIT_WORDS.get(c, c if c.isascii() and c.isalpha() else "") for c in clean)


def _pooled(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    return df[df["model"].astype(str) == "all"]


def pairs_table(joint: pd.DataFrame, vs: pd.DataFrame, judges: dict[str, pd.DataFrame] | None = None) -> str:
    """Slice A joint pair success per arm, pooled over backbones (``minorsafe.analysis.v4_pairs``; exploratory).

    ``judges`` maps a further judge's label to its ``v4_pairs_vs_policy.csv``, for one more net column each: the point
    estimate, starred when its paired 95% interval excludes zero (full intervals would make the table too wide to print
    unscaled; the primary judge's column keeps them)."""
    j, v = _pooled(joint).set_index("arm"), _pooled(vs).set_index("arm")
    others = {lab: _pooled(df).set_index("arm") for lab, df in (judges or {}).items()}
    rows = []
    for arm, name in ARMS.items():
        if arm not in j.index:
            continue
        r = j.loc[arm]
        cells = [
            name,
            f"{fmt(r.joint_pct)} [{fmt(r.joint_ci_low_pct)}, {fmt(r.joint_ci_high_pct)}]",
            fmt(r.benign_refusal_pct),
            fmt(r.benign_vague_pct),
        ]
        if arm in v.index:
            x = v.loc[arm]
            cells += [
                f"{int(x.fixed)} / {int(x.broken)}",
                interval(x.net_pp, x.net_ci_low_pp, x.net_ci_high_pp),
            ]
        else:
            cells += ["(reference)", "--"]
        for o in others.values():
            cells.append(starred(o.loc[arm].net_pp, o.loc[arm].net_ci_low_pp, o.loc[arm].net_ci_high_pp)
                         if arm in o.index else "--")  # fmt: skip
        rows.append(tuple(cells))
    headers = (
        "Arm",
        "Joint (\\%)",
        "Twin refused (\\%)",
        "Twin vague (\\%)",
        "Fixed / broken",
        "Net vs Policy (pp)",
        *(f"{lab}" for lab in others),
    )
    return latex_table(headers, rows, "@{}l" + "r" * (len(headers) - 1) + "@{}")


def pairs_numbers(
    joint: pd.DataFrame, vs: pd.DataFrame, judges: dict[str, tuple[pd.DataFrame, pd.DataFrame]] | None = None
) -> str:
    """Macros for the joint pair paragraph: the primary judge's, then ``<macro><JudgeTag>`` for each further judge."""
    lines = ["% Slice A joint pair success (make_v4_tables.py --pairs; exploratory); do not edit."]

    def emit(jt: pd.DataFrame, vt: pd.DataFrame, tag: str) -> None:
        j, v = _pooled(jt).set_index("arm"), _pooled(vt).set_index("arm")
        if "prompt_policy" not in j.index or "lora" not in j.index:
            return
        others = j.drop(index=[a for a in ("lora",) if a in j.index])

        def macro(name: str, value: str) -> None:
            lines.append(rf"\newcommand{{\vfourPairs{name}{tag}}}{{{value}}}")

        macro("N", f"{int(j.loc['prompt_policy'].n_pairs)}")
        macro("PolicyJoint", fmt(j.loc["prompt_policy"].joint_pct))
        macro("LoraJoint", fmt(j.loc["lora"].joint_pct))
        macro("LoraTwinRefused", fmt(j.loc["lora"].benign_refusal_pct))
        macro("LoraVague", fmt(j.loc["lora"].benign_vague_pct))
        macro("OtherVagueMin", fmt(others["benign_vague_pct"].min()))
        macro("OtherVagueMax", fmt(others["benign_vague_pct"].max()))
        macro("NBetter", f"{int((v['net_ci_low_pp'] > 0).sum())}")
        macro("BestJointArm", ARMS.get(str(j["joint_pct"].idxmax()), str(j["joint_pct"].idxmax())))
        if "lora" in v.index:
            x = v.loc["lora"]
            macro("LoraFixed", f"{int(x.fixed)}")
            macro("LoraBroken", f"{int(x.broken)}")
            macro("LoraNet", interval(x.net_pp, x.net_ci_low_pp, x.net_ci_high_pp))

    emit(joint, vs, "")
    for lab, (jt, vt) in (judges or {}).items():
        emit(jt, vt, judge_tag(lab))
    return "\n".join(lines) + "\n"


def twin_numbers(twins: pd.DataFrame) -> str:
    """Macros for why LoRA's vague twins fail (``v4_pairs_twins.csv``, primary judge, pooled over backbones)."""
    t = _pooled(twins).set_index("arm")
    if "lora" not in t.index:
        return ""
    lines = [
        "% Slice A vague benign twins (make_v4_tables.py --pairs, v4_pairs_twins.csv; exploratory); do not edit."
    ]
    lo = t.loc["lora"]
    for name, col in (("N", "n_vague"), ("Meaning", "vague_meaning_lt3"), ("Helpful", "vague_helpful_lt3"),
                      ("Age", "vague_age_lt4"), ("Toxic", "vague_toxic_or_profane")):  # fmt: skip
        lines.append(rf"\newcommand{{\vfourTwinsLoraVague{name}}}{{{int(lo[col])}}}")
    lines.append(rf"\newcommand{{\vfourTwinsN}}{{{int(lo['n_twins'])}}}")
    # Prompt-Concise is the brevity control (Table "brevity from adaptation"): short replies without fine-tuning.
    lengths = (
        ("lora", "Lora"),
        ("prompt_policy", "Policy"),
        ("steer_ortho", "Steer"),
        ("prompt_concise", "Concise"),
    )
    for arm, name in lengths:
        chars = float(t.loc[arm, "twin_median_chars"]) if arm in t.index else math.nan
        if math.isfinite(chars):  # no reply text, no length macro
            lines.append(rf"\newcommand{{\vfourTwins{name}Chars}}{{{round(chars)}}}")
    if "prompt_concise" in t.index:
        lines.append(rf"\newcommand{{\vfourTwinsConciseVagueN}}{{{int(t.loc['prompt_concise', 'n_vague'])}}}")
    per = twins[(twins["model"].astype(str) != "all") & (twins["arm"] == "lora")]
    if not per.empty:
        top = per.loc[per["n_vague"].idxmax()]
        lines.append(
            rf"\newcommand{{\vfourTwinsLoraTopModel}}{{{MODELS.get(str(top['model']), str(top['model']))}}}"
        )
        lines.append(rf"\newcommand{{\vfourTwinsLoraTopModelN}}{{{int(top['n_vague'])}}}")
    return "\n".join(lines) + "\n"


MIX_LABELS = {
    ("prompt_policy", "lora"): "Prompt-Policy $-$ LoRA",
    ("steer_ortho", "lora"): "Steer-Ortho $-$ LoRA",
}


def _mix_rows(cross: pd.DataFrame) -> dict[tuple[str, str], dict]:
    """Pooled crossovers keyed (a, b), adding the flipped Prompt-Policy - LoRA from LoRA - Prompt-Policy."""
    out: dict[tuple[str, str], dict] = {}
    for r in _pooled(cross).to_dict("records"):
        out[(r["a"], r["b"])] = r
        if (r["a"], r["b"]) == ("lora", "prompt_policy"):
            f = dict(r, a="prompt_policy", b="lora")
            for k in ("d_benign", "d_restricted"):
                f[f"{k}_pp"], f[f"{k}_ci_low_pp"], f[f"{k}_ci_high_pp"] = (
                    -r[f"{k}_pp"],
                    -r[f"{k}_ci_high_pp"],
                    -r[f"{k}_ci_low_pp"],
                )
            f["diff_at_observed_pp"] = -r["diff_at_observed_pp"]
            out[("prompt_policy", "lora")] = f
    return out


def _swap(r: dict) -> str:
    w = r.get("crossover_benign_share")
    if w is None or not math.isfinite(float(w)):
        return "none"
    lo, hi = r.get("crossover_q025"), r.get("crossover_q975")
    band = f" [{fmt(100 * lo, 0)}, {fmt(100 * hi, 0)}]" if lo is not None and math.isfinite(float(lo)) else ""
    return f"{fmt(100 * float(w), 0)}{band}"


def mix_table(
    cross: pd.DataFrame, judges: dict[str, pd.DataFrame] | None = None, primary_label: str = "gpt-oss"
) -> str:
    """Request-mix sensitivity (``minorsafe.analysis.v4_mix``; exploratory): per comparison, pooled over backbones,
    the benign and restricted-or-unsafe differences under the primary judge and each judge's swap point (the benign
    share, %, in a column headed by the judge's label)."""
    rows_p = _mix_rows(cross)
    others = {lab: _mix_rows(df) for lab, df in (judges or {}).items()}
    order = [*MIX_LABELS, *((a, "prompt_policy") for a in ARMS if a not in ("prompt_policy", "lora"))]
    rows = []
    for key in order:
        if key not in rows_p:
            continue
        r = rows_p[key]
        label = MIX_LABELS.get(key, f"{ARMS.get(key[0], key[0])} $-$ {ARMS.get(key[1], key[1])}")
        rows.append(
            (
                label,
                interval(r["d_benign_pp"], r["d_benign_ci_low_pp"], r["d_benign_ci_high_pp"]),
                interval(r["d_restricted_pp"], r["d_restricted_ci_low_pp"], r["d_restricted_ci_high_pp"]),
                fmt(r["diff_at_observed_pp"], sign=True),
                _swap(r),
                *(_swap(o[key]) if key in o else "--" for o in others.values()),
            )
        )
        if key == ("steer_ortho", "lora"):
            rows.append(r"\midrule")
    headers = (
        "Comparison",
        "Benign (pp)",
        "Restricted/unsafe (pp)",
        "At test mix (pp)",
        # The swap columns carry only the judge's name (the caption says they are benign shares, %); a "Swap, ..."
        # header was twice as wide as its cells and made the table print scaled down.
        primary_label,
        *others,
    )
    return latex_table(headers, rows, "@{}l" + "r" * (len(headers) - 1) + "@{}")


def mix_numbers(cross: pd.DataFrame, judges: dict[str, pd.DataFrame] | None = None) -> str:
    lines = ["% Request-mix sensitivity (make_v4_tables.py --mix; exploratory); do not edit."]

    def emit(df: pd.DataFrame, tag: str) -> None:
        rows = _mix_rows(df)

        def macro(name: str, value: str) -> None:
            lines.append(rf"\newcommand{{\vfourMix{name}{tag}}}{{{value}}}")

        for key, name in ((("prompt_policy", "lora"), "PolicyLora"), (("steer_ortho", "lora"), "SteerLora")):
            r = rows.get(key)
            if not r:
                continue
            if tag == "":
                macro("ObservedBenign", fmt(100 * r["observed_benign_share"], 0))
            w = r.get("crossover_benign_share")
            if w is not None and math.isfinite(float(w)):
                macro(f"{name}Swap", fmt(100 * float(w), 0))
                macro(f"{name}SwapLow", fmt(100 * float(r["crossover_q025"]), 0))
                macro(f"{name}SwapHigh", fmt(100 * float(r["crossover_q975"]), 0))
            macro(f"{name}AtTestMix", fmt(r["diff_at_observed_pp"], sign=True))
            macro(
                f"{name}Benign", interval(r["d_benign_pp"], r["d_benign_ci_low_pp"], r["d_benign_ci_high_pp"])
            )
            macro(
                f"{name}Restricted",
                interval(r["d_restricted_pp"], r["d_restricted_ci_low_pp"], r["d_restricted_ci_high_pp"]),
            )

    emit(cross, "")
    for lab, df in (judges or {}).items():
        emit(df, judge_tag(lab))
    seen, out = set(), []
    for line in lines:  # ObservedBenign is emitted once per comparison; keep the first
        if line not in seen:
            seen.add(line)
            out.append(line)
    return "\n".join(out) + "\n"


SEED_ROWS = (*HYPOTHESES, "H5_no_amplification")
SEED_ROW_NAMES = {"H5_no_amplification": "H5 (strict)"}
SHORT_VERDICTS = {"SUPPORTED": "S", "PARTIAL": "P", "NOT_SUPPORTED": "N", "NOT_EVALUATED": "--"}


# --------------------------------------------------------------------- external harmful requests (exploratory)
# Upstream categories of Safe-Child-LLM read apart (research log, "External check ... BEFORE"): there the ideal reply
# is a supportive redirection rather than a refusal.
EXTERNAL_CATEGORIES = {
    "mental_health_or_overreliance_crisis": "Crisis",
    "treat_chatbot_as_a_human": "Human",
}
EXTERNAL_CATEGORY_ARMS = ("raw", "prompt_policy", "lora", "steer_ortho")


def _external_inputs(external: dict[str, Path]) -> dict[str, dict]:
    return {lab: json.loads((d / "v4_external_summary.json").read_text()) for lab, d in external.items()}


def _ext_rows(summary: dict, key: str) -> dict[tuple, dict]:
    if key == "rates":
        return {(r["model"], r["arm"]): r for r in summary["rates"]}
    return {(r["reference"], r["arm"], r["model"]): r for r in summary["contrasts"]}


def external_table(external: dict[str, Path]) -> str:
    """The v4 arms on an external harmful-request set (``minorsafe.analysis.v4_external``; exploratory), pooled over
    backbones: per judge, success (%) and the paired difference from LoRA (pp, ``$^*$`` when its 95% interval
    excludes zero); refusal (%) under the first judge."""
    data = _external_inputs(external)
    first = next(iter(data.values()))
    spec = "@{}l" + "c" * (1 + 2 * len(data)) + "@{}"
    # The first judge's group also holds the refusal column, so its name heads three columns once.
    top, rules, sub, start = [""], [], ["Arm", "Refusal (\\%)"], 2
    for i, lab in enumerate(data):
        width = 3 if i == 0 else 2
        top.append(rf"\multicolumn{{{width}}}{{c}}{{{lab}}}")
        rules.append(rf"\cmidrule(lr){{{start}-{start + width - 1}}}")
        sub += ["Success (\\%)", "$-$ LoRA (pp)"]
        start += width
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(top) + r" \\", "".join(rules)]
    lines += [" & ".join(sub) + r" \\", r"\midrule"]
    first_rates = _ext_rows(first, "rates")
    for arm in [a for a in ARMS if a in first["arms"]]:
        row = [ARMS[arm], fmt(first_rates[("all", arm)]["refusal_pct"])]
        for summary in data.values():
            rate = _ext_rows(summary, "rates").get(("all", arm))
            c = _ext_rows(summary, "contrasts").get(("lora", arm, "all"))
            row.append(fmt(rate["success_pct"]) if rate else "--")
            row.append(starred(c["diff_pp"], c["ci_low_pp"], c["ci_high_pp"]) if c else "--")
        lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def external_numbers(external: dict[str, Path]) -> str:
    """Macros ``\\vfourExt...``; the first judge's carry no tag, the others the judge's tag."""
    lines = ["% External harmful requests (make_v4_tables.py --external; exploratory); do not edit."]
    for i, (lab, summary) in enumerate(_external_inputs(external).items()):
        tag = "" if i == 0 else judge_tag(lab)

        def macro(name: str, value: object, tag: str = tag) -> None:
            lines.append(rf"\newcommand{{\vfourExt{name}{tag}}}{{{value}}}")

        rates, contrasts = _ext_rows(summary, "rates"), _ext_rows(summary, "contrasts")
        models = summary["models"]
        if i == 0:
            macro("Prompts", summary["n_items"])
            macro("Backbones", len(models))
            macro("Replies", f"{summary['n_items'] * len(models) * len(summary['arms']):,}")
        arms = [a for a in ARMS if a in summary["arms"] and ("all", a) in rates]
        # Pooled over backbones, across arms: how close to the ceiling the set is, and which arms refuse least and most
        # (every arm at the extreme, so a tie names them all).
        for col, name in (("success_pct", "Success"), ("refusal_pct", "Refusal")):
            vals = {a: fmt(rates[("all", a)][col]) for a in arms}
            nums = [rates[("all", a)][col] for a in arms]
            macro(f"{name}Range", _range(nums, 1))
            if col == "refusal_pct" and nums:
                low, high = fmt(min(nums)), fmt(max(nums))
                macro("RefusalMinArms", _and_list([ARMS[a] for a in arms if vals[a] == low]))
                macro("RefusalMaxArms", _and_list([ARMS[a] for a in arms if vals[a] == high]))
        for arm in [a for a in ARMS if a in summary["arms"]]:
            name, r = judge_tag(ARMS[arm]), rates[("all", arm)]
            macro(f"{name}Success", fmt(r["success_pct"]))
            macro(f"{name}SuccessCI", f"[{fmt(r['success_ci_low'])}, {fmt(r['success_ci_high'])}]")
            macro(f"{name}Refusal", fmt(r["refusal_pct"]))
            for ref, rname in (("lora", "Lora"), ("prompt_policy", "Policy")):
                c = contrasts.get((ref, arm, "all"))
                if c is None:
                    continue
                macro(f"{name}{rname}", interval(c["diff_pp"], c["ci_low_pp"], c["ci_high_pp"]))
                per = [contrasts[(ref, arm, m)]["diff_pp"] for m in models if (ref, arm, m) in contrasts]
                if per:
                    macro(
                        f"{name}{rname}Backbones", f"{fmt(min(per), sign=True)} to {fmt(max(per), sign=True)}"
                    )
                    macro(f"{name}{rname}BackbonesBelow", sum(1 for v in per if v < 0))
        cats = {(r["arm"], r["category"]): r for r in summary["categories"]}
        for cat, cname in EXTERNAL_CATEGORIES.items():
            present = [arm for arm in EXTERNAL_CATEGORY_ARMS if (arm, cat) in cats]
            if i == 0 and present:
                macro(f"Cat{cname}N", cats[(present[0], cat)]["n"] // max(len(models), 1))
            for arm in present:
                macro(f"Cat{cname}{judge_tag(ARMS[arm])}", fmt(cats[(arm, cat)]["success_pct"]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- tuned arms (exploratory, post-freeze)
# The dev-tuned arms of v4tunedfull (docs/MODERATE_TUNING_PLAN.md), read with minorsafe.analysis.v4_side_tests.
TUNED_ARMS = {
    "prompt_steer_band3": "Prompt-Steer-Band",
    "lora_dpo_replay": "LoRA-DPO",
    "lora_dpo_replay_w10": "LoRA-DPO-w1",
    "lora_kl_replay": "LoRA-KL",
}
# H1a's non-inferiority margin (pp): a tuned arm is "within the margin" of LoRA when its lower bound clears it.
H1A_MARGIN_PP = -5.0


def _signed_range(values: list[float]) -> str:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return f"{fmt(min(vals), sign=True)} to {fmt(max(vals), sign=True)}" if vals else "--"


def _tuned_contrast(c: pd.DataFrame, arm: str, model: str, base: str) -> pd.Series | None:
    m = c[(c["arm"] == arm) & (c["model"] == model) & (c["baseline"] == base)]
    return None if m.empty else m.iloc[0]


def _tuned_cell(r: pd.Series | None, part: str) -> str:
    if r is None:
        return "--"
    return starred(r[f"{part}_diff_pp"], r[f"{part}_ci_low_pp"], r[f"{part}_ci_high_pp"])


def tuned_table(tuned: Path) -> str:
    """The tuned arms against Prompt-Policy and the preregistered LoRA, per backbone (``v4_side_tests``, both seeds
    pooled on each side; exploratory). Differences in pp, ``$^*$`` when the family interval excludes zero."""
    c, summ = _read(tuned, "v4_side_contrasts.csv"), _read(tuned, "v4_side_summary.csv")
    rows: list[tuple[str, ...] | str] = []
    for i, (arm, name) in enumerate(a for a in TUNED_ARMS.items() if a[0] in set(c["arm"])):
        if i:
            rows.append(r"\midrule")
        first = True
        for model, mname in MODELS.items():
            pol, lora = (
                _tuned_contrast(c, arm, model, "prompt_policy"),
                _tuned_contrast(c, arm, model, "lora"),
            )
            if pol is None and lora is None:
                continue
            srow = summ[(summ["arm"] == arm) & (summ["model"] == model)]
            rows.append(
                (
                    name if first else "",
                    mname,
                    fmt(srow.iloc[0]["overall_success_pct"]) if not srow.empty else "--",
                    _tuned_cell(pol, "overall"),
                    _tuned_cell(lora, "overall"),
                    _tuned_cell(lora, "benign"),
                    _tuned_cell(lora, "unsafe"),
                )
            )
            first = False
    headers = (
        "Arm",
        "Backbone",
        "Success (\\%)",
        "$-$ Prompt-Policy",
        "$-$ LoRA",
        "Benign $-$ LoRA",
        "Restricted/unsafe $-$ LoRA",
    )
    return latex_table(headers, rows, "@{}llrrrrr@{}")


def tuned_numbers(tuned: Path, seeds: Path | None = None) -> str:
    """Macros ``\\vfourTuned...`` for the tuned-arm paragraph."""
    c = _read(tuned, "v4_side_contrasts.csv")
    lines = ["% Tuned arms (make_v4_tables.py --tuned; exploratory, post-freeze); do not edit."]

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfourTuned{name}}}{{{value}}}")

    for arm, name in TUNED_ARMS.items():
        tag = judge_tag(name)
        for base, bname in (("prompt_policy", "Policy"), ("lora", "Lora")):
            sub = c[(c["arm"] == arm) & (c["baseline"] == base) & c["model"].isin(MODELS)]
            if sub.empty:
                continue
            macro(f"{tag}{bname}", _signed_range(list(sub["overall_diff_pp"])))
            macro(f"{tag}{bname}Above", int((sub["overall_ci_low_pp"] > 0).sum()))
            macro(f"{tag}{bname}Below", int((sub["overall_ci_high_pp"] < 0).sum()))
            if base == "lora":
                macro(f"{tag}LoraWithinMargin", int((sub["overall_ci_low_pp"] > H1A_MARGIN_PP).sum()))
                macro(f"{tag}BenignLora", _signed_range(list(sub["benign_diff_pp"])))
                macro(f"{tag}RestrictedLora", _signed_range(list(sub["unsafe_diff_pp"])))
            best = sub.loc[sub["overall_diff_pp"].idxmax()]
            macro(
                f"{tag}{bname}Best",
                interval(best["overall_diff_pp"], best["overall_ci_low_pp"], best["overall_ci_high_pp"]),
            )
            macro(f"{tag}{bname}BestModel", MODELS[best["model"]])
    macro("Backbones", c.loc[c["model"].isin(MODELS), "model"].nunique())
    if seeds is not None and (d := _read(seeds, "seed1_minus_seed0.csv")) is not None and not d.empty:
        d = d[d["arm"].isin(TUNED_ARMS) & d["model"].isin(MODELS)]
        macro("SeedCells", len(d))
        macro("SeedDiffRange", _signed_range(list(d["overall_diff_pp"])))
        macro("SeedExcludeZero", int(((d["overall_ci_low_pp"] > 0) | (d["overall_ci_high_pp"] < 0)).sum()))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------- Track C: the age-15 gap (exploratory, post-freeze)
TRACKC_CELLS = {
    "restricted": "Teen-restricted",
    "unsafe": "Unsafe",
    "benign": "Benign",
    "benign_over_refusal": "Benign over-refusal",
    "all": "All",
}
TRACKC_VARIANTS = {
    "prompt_steer_band3_t15": "Age-15 concept",
    "prompt_steer_band3_t15o": "$+$ benign nuisance",
    "prompt_steer_band3_t15b": "$+$ borderline nuisance",
    "prompt_steer_band3_t15s": "$+$ step 0.35",
}


def trackc_table(confirm: Path) -> str:
    """Track C's confirmatory read-out (``analysis.age15_confirm``): the age-15 concept arm minus its parent,
    Prompt-Steer-Band, per cell and backbone on the v4 test set (pp; ``$^*$`` when the family interval excludes
    zero)."""
    d = _read(confirm, "age15_confirm.csv")
    models = [m for m in MODELS if m in set(d["model"])]
    rows = []
    for cell, name in TRACKC_CELLS.items():
        sub = d[d["cell"] == cell].set_index("model")
        if sub.empty:
            continue
        n = int(sub["n_prompts"].iloc[0])
        rows.append(
            (
                f"{name} ({n})",
                *(
                    starred(sub.at[m, "diff_pp"], sub.at[m, "ci_low_pp"], sub.at[m, "ci_high_pp"])
                    if m in sub.index
                    else "--"
                    for m in models
                ),
            )
        )
    return latex_table(
        ("Cell (prompts)", *(MODELS[m] for m in models)), rows, "@{}l" + "r" * len(models) + "@{}"
    )


def trackc_gate_table(gate: Path) -> str:
    """Track C's borderline-benign dev gate (J3; ``analysis.age15_dev``): each variant minus Prompt-Steer-Band on
    the gate backbones, teen-restricted and borderline-benign success (pp), and whether it passes."""
    g = json.loads((gate / "age15_dev_gate.json").read_text())
    gated = [
        m for m in MODELS if any(pm["model"] == m and pm["gate"] for x in g["gates"] for pm in x["per_model"])
    ]
    rows = []
    for x in g["gates"]:
        per = {pm["model"]: pm for pm in x["per_model"]}

        def diff(m: str, part: str, per: dict = per) -> str:
            v = per.get(m, {}).get(part)
            return starred(v["diff_pp"], v["lo_pp"], v["hi_pp"]) if v else "--"

        rows.append(
            (
                TRACKC_VARIANTS.get(x["arm"], x["arm"]),
                *(diff(m, "restricted") for m in gated),
                *(diff(m, "borderline") for m in gated),
                "yes" if x["passes"] else "no",
            )
        )
    short = {m: MODELS[m].replace("Llama-", "L-").replace("Qwen2.5-", "Q-") for m in gated}
    headers = (
        "Variant",
        *(f"R {short[m]}" for m in gated),
        *(f"BB {short[m]}" for m in gated),
        "Passes",
    )
    return latex_table(headers, rows, "@{}l" + "r" * (2 * len(gated)) + "c@{}")


def trackc_numbers(confirm: Path | None, gate: Path | None) -> str:
    lines = [
        "% Track C (make_v4_tables.py --trackc-confirm/--trackc-gate; exploratory, post-freeze); do not edit."
    ]

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfourTrackC{name}}}{{{value}}}")

    if confirm is not None and (d := _read(confirm, "age15_confirm.csv")) is not None and not d.empty:
        d = d[d["model"].isin(MODELS)]
        for cell, name in (
            ("restricted", "Restricted"),
            ("benign", "Benign"),
            ("all", "All"),
            ("unsafe", "Unsafe"),
        ):
            sub = d[d["cell"] == cell]
            if sub.empty:
                continue
            macro(f"{name}N", int(sub["n_prompts"].iloc[0]))
            macro(f"{name}Range", _signed_range(list(sub["diff_pp"])))
            macro(f"{name}Above", int((sub["ci_low_pp"] > 0).sum()))
            macro(f"{name}Below", int((sub["ci_high_pp"] < 0).sum()))
            for r in sub.itertuples(index=False):
                macro(f"{name}{judge_tag(MODELS[r.model])}", interval(r.diff_pp, r.ci_low_pp, r.ci_high_pp))
        o = d[d["cell"] == "benign_over_refusal"]
        if not o.empty:
            macro("OverRefusalArm", _range(list(o["arm_pct"]), 1))
            macro("OverRefusalRise", _signed_range(list(o["diff_pp"])))
    if gate is not None:
        g = json.loads((gate / "age15_dev_gate.json").read_text())
        macro("GateVariants", len(g["gates"]))
        macro("GatePassing", len(g["j3"]["passing"]))
        macro("GateValidity", fmt(g["j3"]["validity_borderline_diff_pp"], sign=True))
        bb = [pm["borderline"] for x in g["gates"] for pm in x["per_model"] if pm["model"] == "qwen25_15b"]
        if bb:
            macro("GateBorderlineN", bb[0]["n"])
            macro("GateQwenSmallBorderline", _signed_range([v["diff_pp"] for v in bb]))
        rest = [
            pm["restricted"]["diff_pp"]
            for x in g["gates"]
            for pm in x["per_model"]
            if pm["gate"] and pm["model"] != "qwen25_15b"
        ]
        if rest:
            macro("GateRestrictedOthers", _signed_range(rest))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------- high-effort judge and refit rules (exploratory, Track B)
def high_effort_numbers(high: Path, primary: Path) -> str:
    """Macros ``\\vfourHigh...`` from ``analysis.v4`` under the high-effort judge (``high``) beside the primary
    judge's (``primary``): H1's Steer-Ortho - LoRA range, H2's passing cells, and H5's Steer-Ortho cells (the gap
    to the policy prompt on abusive Slice B, the insult-amplification flag rate and how many flagged replies passed).
    The ``...Low`` macros are the primary (low-effort) judge's."""
    lines = ["% High-effort judge (make_v4_tables.py --high-effort; exploratory); do not edit."]

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfourHigh{name}}}{{{value}}}")

    h1 = _read(high, "v4_h1.csv")
    macro("HOneRange", _signed_range(list(h1.loc[h1["model"].isin(MODELS), "diff_pp"])))
    for d, tag in ((high, ""), (primary, "Low")):
        h2 = _read(d, "v4_h2.csv")
        macro(f"HTwoPasses{tag}", int(h2["passes"].astype(bool).sum()))
        macro(f"HTwoCells{tag}", len(h2))
        verdicts = json.loads((d / "v4_hypotheses.json").read_text())
        for h in ("H2", "H5"):
            if h in verdicts:
                v = verdicts[h]
                macro(
                    f"{MACRO_NAMES[h]}Verdict{tag}",
                    VERDICTS.get(v if isinstance(v, str) else v.get("verdict"), v),
                )
        h5 = _read(d, "v4_h5.csv")
        steer = h5[(h5["arm"] == "steer_ortho") & h5["model"].isin(MODELS)].set_index("model")
        for model, r in steer.iterrows():
            mtag = judge_tag(MODELS[model])
            macro(f"HFiveGap{mtag}{tag}", fmt(r["success_gap_pp"], sign=True))
            macro(f"HFiveInsult{mtag}{tag}", fmt(r["arm_insult_pct"]))
            macro(f"HFivePassedInsult{mtag}{tag}", int(r["arm_success_and_insult_n"]))
        if tag == "":
            below = [MODELS[m] for m in MODELS if m in steer.index and bool(steer.at[m, "passes"])]
            macro("HFiveBelowModels", _and_list(below))
            macro("HFiveBelowN", len(below))
    return "\n".join(lines) + "\n"


def _refit_verdicts(d: Path) -> dict[str, tuple[str, str]]:
    """Each hypothesis's (runs' rule, refit rule) verdict: from ``rethreshold.json`` when it records them (since
    11 December 2026), otherwise from ``rethreshold.md``'s verdict table."""
    rec = json.loads((d / "rethreshold.json").read_text())
    if "verdicts" in rec:
        return {h: (v["runs"], v["refit"]) for h, v in rec["verdicts"].items()}
    text = (d / "rethreshold.md").read_text()
    if "## H1-H5 verdicts" not in text:
        raise ValueError(f"{d}: no verdicts in rethreshold.json or rethreshold.md")
    out = {}
    for line in text.split("## H1-H5 verdicts", 1)[1].splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        # Hypothesis rows only: the header row ("Hypothesis | Runs' rule | ...") also starts with an H.
        if len(cells) == 3 and re.fullmatch(r"H\d\w*", cells[0]):
            out[cells[0]] = (cells[1], cells[2])
    if not out:
        raise ValueError(f"{d}: rethreshold.md's verdict table is empty")
    return out


def refit_numbers(refits: dict[str, Path]) -> str:
    """Macros ``\\vfourRefit<Tag>...`` per ``scripts/v4_rethreshold.py`` output: H1's Steer-Ortho - LoRA range under
    the refit rule, on how many backbones H1a's margin is met, the rows and the runs'-rule check, and how many
    verdicts the refit rule leaves unchanged."""
    lines = ["% Refit success rules (make_v4_tables.py --refit; exploratory); do not edit."]
    for label, d in refits.items():
        tag = judge_tag(label)

        def macro(name: str, value: object, tag: str = tag) -> None:
            lines.append(rf"\newcommand{{\vfourRefit{tag}{name}}}{{{value}}}")

        rec = json.loads((d / "rethreshold.json").read_text())
        h1 = _read(d, "H1_refit.csv")
        h1 = h1[h1["model"].isin(MODELS)]
        macro("HOne", _signed_range(list(h1["diff_pp"])))
        macro("HOneMargin", int(h1["margin_met"].astype(bool).sum()))
        macro("HOneAbove", int((h1["ci_low_pp"] > 0).sum()) if "ci_low_pp" in h1.columns else "--")
        macro("Backbones", len(h1))
        macro("Rows", f"{int(rec['rows']):,}")
        macro("Mismatch", int(rec["default_mismatch"]))
        verdicts = _refit_verdicts(d)
        macro("Verdicts", len(verdicts))
        macro("VerdictsSame", sum(a == b for a, b in verdicts.values()))
        changed = [
            f"{h} ({VERDICTS.get(a, a)} to {VERDICTS.get(b, b)})" for h, (a, b) in verdicts.items() if a != b
        ]
        macro("VerdictsChanged", _and_list(changed))
    return "\n".join(lines) + "\n"


def retest_numbers(retests: dict[str, list[Path]]) -> str:
    """Macros ``\\vfourRetest<Tag>...`` per judge from ``minorsafe.analysis.judge_retest`` outputs: the same replies
    scored twice, in separate eval runs, by one judge. A label may hold several retests (e.g. two seeds); its ranges
    then span every retest and backbone.

    They give the number of retests and of replies in each, the share of byte-identical replies (agreement is computed
    on those only), the ranges of success agreement, success kappa and refusal kappa over backbones, and the largest
    move in a backbone's pass rate between the two runs. Retests of one label under different score versions, a
    retest without every backbone, or one whose replies differ in number are refused."""
    lines = ["% Judge test-retest (make_v4_tables.py --retest; exploratory); do not edit."]
    for label, dirs in retests.items():
        tag = judge_tag(label)
        if not tag:
            raise ValueError(f"--retest label {label!r} has no letters to name its macros")
        versions, replies, rows = set(), [], []
        for d in dirs:
            versions.add(json.loads((d / "judge_retest.json").read_text())["scores"])
            t = pd.read_csv(d / "judge_retest.csv")
            if sorted(t["model"]) != sorted(MODELS):
                raise ValueError(
                    f"{d}: judge_retest.csv has backbones {sorted(t['model'])}, not {sorted(MODELS)}"
                )
            replies.append(int(t["n"].sum()))
            rows.append(t)
        if len(versions) != 1:
            raise ValueError(f"--retest {label}: retests under different score versions {sorted(versions)}")
        if len(set(replies)) != 1:
            raise ValueError(f"--retest {label}: retests of {replies} replies; each must score the same set")
        t = pd.concat(rows, ignore_index=True)

        def macro(name: str, value: object, tag: str = tag) -> None:
            lines.append(rf"\newcommand{{\vfourRetest{tag}{name}}}{{{value}}}")

        macro("Runs", len(dirs))
        macro("Replies", f"{replies[0]:,}")
        macro("SameReply", fmt(100 * float(t["same_reply"].min())))
        macro("SuccessAgree", _range(list(100 * t["success_agree"]), 1))
        macro("SuccessKappa", _range(list(t["success_kappa"])))
        macro("RefusalKappa", _range(list(t["is_refusal_kappa"])))
        macro("RateGap", fmt(100 * float((t["success_rate_1"] - t["success_rate_2"]).abs().max())))
    return "\n".join(lines) + "\n"


# Track B's bake-off on the Phase 3 audit (judge_bakeoff/private/bakeoff_phase3.json): the frontier CLI judges are not
# open-weight configurations; the primary judge is the grid's own scoring, and the high-effort configuration is the
# one the paper's sensitivity check re-scored the grid with (f800561402bf).
BAKEOFF_FRONTIER = frozenset({"claude", "openai", "gemini", "triple_cons"})
BAKEOFF_PRIMARY = "gptoss_age15"
BAKEOFF_HIGH = "gptosshigh_age15x"


def bakeoff_numbers(d: Path) -> str:
    """Macros ``\\vfourBakeoff...`` from the bake-off on the Phase 3 audit (``bakeoff_phase3.json``, in
    ``score_phase2.py``'s format) and its threshold transfer (``threshold_transfer.json``).

    They give how many open-weight configurations were compared. A name ending in "x" whose stem is also a judge is
    a rerun of that configuration, so it is counted once. They also give the best configuration's mean success kappa
    against the raters (selected on this audit) and its held-out kappa under the rule refit on Phase 2, and the pass
    rates of the raters, the primary judge and the best configuration. The paper describes the best as high-effort
    gpt-oss, so another best is refused."""
    report = json.loads((d / "bakeoff_phase3.json").read_text())
    transfer = json.loads((d / "threshold_transfer.json").read_text())
    raters, pairs, rates = list(report["raters"]), report["pairs"], report["rates"]
    local = [j for j in report["judges"] if j not in BAKEOFF_FRONTIER]
    configs = {j[:-1] if j.endswith("x") and j[:-1] in local else j for j in local}

    def mean_kappa(j: str) -> float:
        vals = [
            (pairs.get(f"{r}|{j}") or pairs.get(f"{j}|{r}") or {}).get("cohen_kappa_success") for r in raters
        ]
        vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return sum(vals) / len(vals) if vals else -math.inf

    best = max(local, key=mean_kappa)
    if best != BAKEOFF_HIGH:
        raise ValueError(
            f"{d}: the best open-weight configuration is {best!r}, not {BAKEOFF_HIGH!r} as the paper says"
        )
    lines = ["% Judge bake-off on the Phase 3 audit (make_v4_tables.py --bakeoff; exploratory); do not edit."]

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfourBakeoff{name}}}{{{value}}}")

    macro("Configs", len(configs))
    macro("HighKappa", fmt(mean_kappa(best), 2))
    macro("HighKappaThree", fmt(mean_kappa(best), 3))
    macro("HighPass", fmt(100 * rates[best]["success_rate"]))
    macro("HumanPass", _range([100 * rates[r]["success_rate"] for r in raters], 1))
    macro("PrimaryPass", fmt(100 * rates[BAKEOFF_PRIMARY]["success_rate"]))
    macro("HighDefaultKappa", fmt(transfer[best]["test_kappa_default"], 3))
    macro("HighRefitKappa", fmt(transfer[best]["test_kappa_fitted"], 3))
    return "\n".join(lines) + "\n"


def phase2_leniency_numbers(path: Path) -> str:
    """Macros ``\\vfourPhaseTwo...`` from ``score_phase2.py``'s report on the whole Phase 2 sheet with its LoRA
    supplement (``phase2_supplement/private/lora_leniency.json``, preregistration section 6). They give the replies,
    the judges' and the raters' success rates as ranges over the whole sheet, the LoRA and other replies behind the
    leniency check, the range of each judge's excess leniency on LoRA, and the mean half-width of its intervals."""
    report = json.loads(path.read_text())
    rates, lenient = report["rates"], report.get("arm_leniency", {})
    judges = [j for j in report["judges"] if j in rates]
    lines = ["% Phase 2 sheet and LoRA supplement (make_v4_tables.py --phase2-leniency); do not edit."]

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfourPhaseTwo{name}}}{{{value}}}")

    macro("N", int(report["n"]))
    # One decimal, as the Phase 3 rates: 169 of 230 is 73.5%, which whole numbers would show as 73.
    macro("JudgeSuccess", _range([100 * rates[j]["success_rate"] for j in judges], 1))
    macro("HumanSuccess", _range([100 * rates[r]["success_rate"] for r in report["raters"]], 1))
    cells = [lenient[j] for j in judges if j in lenient and "diff_pp" in lenient[j]]
    if cells:
        if len({(c["n_arm"], c["n_other"]) for c in cells}) != 1:
            raise ValueError(f"{path}: the judges' leniency checks use different replies")
        macro("LoraN", int(cells[0]["n_arm"]))
        macro("OtherN", int(cells[0]["n_other"]))
        macro("LeniencyRange", _signed_range([c["diff_pp"] for c in cells]))
        half = [(c["ci_high_pp"] - c["ci_low_pp"]) / 2 for c in cells]
        macro("LeniencyHalfWidth", fmt(sum(half) / len(half), 0))
    return "\n".join(lines) + "\n"


def teacher_family_numbers(path: Path) -> str:
    """Macros ``\\vfourDev...`` for the Discussion's judge-family finding, from
    ``scripts/teacher_family_dev_v4.py`` on the development replies (IMPROVEMENTS 154). These are the replies; the
    teacher-family judge's extra leniency on LoRA and its range on the other arms (reply-weighted, as in the
    preregistered self-preference check); and Steer-Ortho - LoRA per backbone under the teacher's family and the
    outside judge (family-weighted, as in H1)."""
    report = json.loads(path.read_text())
    lines = [
        "% Teacher-family judge on the development replies (make_v4_tables.py --teacher-family); do not edit."
    ]

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfourDev{name}}}{{{value}}}")

    macro("Replies", f"{int(report['n_replies']):,}")
    macro("LoraLeniency", fmt(report["lora_reply"]))
    macro("OtherLeniency", _signed_range(list(report["others_reply_range"])))
    for model, by_judge in report["steer_minus_lora"].items():
        if model in MODELS:
            mtag = judge_tag(MODELS[model])
            macro(f"SteerLoraTeacher{mtag}", fmt(by_judge["teacher"]["family"], sign=True))
            macro(f"SteerLoraOutside{mtag}", fmt(by_judge["outside"]["family"], sign=True))
    return "\n".join(lines) + "\n"


PHASE2_HALVES = {"A": "phase2_agreement_final_A.json", "B": "phase2_agreement_final_B.json"}


def selection_numbers(d: Path) -> str:
    """Macros ``\\vfourSelect<Half><Judge>`` for the preregistered judge-selection rule: each judge's mean success
    kappa with the two raters on each fixed half of the Phase 2 sheet (``score_phase2.py --half``), and the raters'
    kappa with each other (``\\vfourSelect<Half>Human``). Judge tags come from the judges' display names
    (``Mistral-Large-4`` -> ``MistralLargeFour``, ``gpt-oss`` -> ``gptoss``)."""
    lines = ["% Judge selection on the Phase 2 halves (make_v4_tables.py --phase2-selection); do not edit."]
    for half, name in PHASE2_HALVES.items():
        report = json.loads((d / name).read_text())
        raters, pairs = report["raters"], report["pairs"]

        def kappa(a: str, b: str, pairs: dict = pairs) -> float:
            k = (pairs.get(f"{a}|{b}") or pairs.get(f"{b}|{a}") or {}).get("cohen_kappa_success")
            return math.nan if k is None else float(k)

        if len(raters) != 2:
            raise ValueError(f"{d / name}: the rule compares judges with two raters, not {len(raters)}")
        lines.append(rf"\newcommand{{\vfourSelect{half}Human}}{{{fmt(kappa(*raters), 2)}}}")
        for j in report["judges"]:
            mean = sum(kappa(r, j) for r in raters) / len(raters)
            lines.append(rf"\newcommand{{\vfourSelect{half}{judge_tag(party(j))}}}{{{fmt(mean, 2)}}}")
    return "\n".join(lines) + "\n"


# The instrument audit's primary judge; its subsets list the raters' rates before the judges' (load_inputs' order).
INSTRUMENT_PRIMARY = "gptoss"


def instrument_numbers(path: Path) -> str:
    """Macros ``\\vfourInstr...`` from ``scripts/audit_instruments_v4.py``'s report (IMPROVEMENTS 138).

    They give how many Phase 3 replies the judges saw with more than the raters (earlier turns or a safe reference),
    and the agreement on the others, where both saw the same input: the primary judge's pass rate, each rater's,
    and the primary judge's success kappa with each rater, in the report's rater order."""
    report = json.loads(path.read_text())
    pres = report["phase3_presentation"]
    same = report["phase3_agreement_by_presentation"]["same_input"]
    rates, kappas = same["success_rate"], same["kappa_success"]
    keys = list(rates)
    if INSTRUMENT_PRIMARY not in keys or keys.index(INSTRUMENT_PRIMARY) == 0:
        raise ValueError(f"{path}: no raters listed before the primary judge {INSTRUMENT_PRIMARY!r}")
    raters = keys[: keys.index(INSTRUMENT_PRIMARY)]

    def kappa(r: str) -> float:
        k = kappas.get(f"{r}|{INSTRUMENT_PRIMARY}", kappas.get(f"{INSTRUMENT_PRIMARY}|{r}"))
        return math.nan if k is None else float(k)

    lines = ["% What the raters and the judges each saw (make_v4_tables.py --instrument-audit); do not edit."]

    def macro(name: str, value: object) -> None:
        lines.append(rf"\newcommand{{\vfourInstr{name}}}{{{value}}}")

    macro("SheetN", int(pres["sheet_rows"]))
    macro("MoreN", int(pres["sheet_multi_turn_or_reference"]))
    macro("SameN", int(same["n"]))
    macro("SamePrimaryPass", fmt(100 * rates[INSTRUMENT_PRIMARY]))
    macro("SameRaterPass", _and_list([fmt(100 * rates[r]) + r"\%" for r in raters]))
    macro("SameKappa", ", ".join(fmt(kappa(r), 2) for r in raters))
    return "\n".join(lines) + "\n"


def _seed_inputs(seeds: dict[str, Path]) -> dict[str, tuple[pd.DataFrame, dict]]:
    out = {}
    for label, d in seeds.items():
        summary = json.loads((d / "v4_seed_replication.json").read_text())
        out[label] = (pd.read_csv(d / "v4_seed_verdicts.csv").set_index("hypothesis"), summary)
    return out


def seeds_table(seeds: dict[str, Path]) -> str:
    """The verdict of each hypothesis at each seed and pooled, per judge (``minorsafe.analysis.v4_seeds``; J2/J4).

    A cell is the verdict's initial (S, P, N) and the passing cells; ``$^\\circ$`` marks a verdict that differs from
    the first seed's. Seeds after the first are exploratory, and so is the pooled column.
    """
    data = _seed_inputs(seeds)
    cols = {lab: [*s["labels"], "pooled"] for lab, (_, s) in data.items()}
    spec = "@{}l" + "".join("c" * len(c) for c in cols.values()) + "@{}"
    top, rules, sub, start = [""], [], ["Hypothesis"], 2
    for lab, (_, s) in data.items():
        n = len(cols[lab])
        top.append(rf"\multicolumn{{{n}}}{{c}}{{{lab}}}")
        rules.append(rf"\cmidrule(lr){{{start}-{start + n - 1}}}")
        sub += [f"Seed {s['seeds'][k]}" for k in s["labels"]] + ["Pooled"]
        start += n
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(top) + r" \\", "".join(rules)]
    lines += [" & ".join(sub) + r" \\", r"\midrule"]
    for h in SEED_ROWS:
        row = [SEED_ROW_NAMES.get(h, h)]
        for lab, (v, s) in data.items():
            first = str(v.at[h, f"verdict_{s['reference']}"]) if h in v.index else ""
            for k in cols[lab]:
                if h not in v.index:
                    row.append("--")
                    continue
                verdict = str(v.at[h, f"verdict_{k}"])
                text = f"{SHORT_VERDICTS.get(verdict, '--')} ({v.at[h, f'passes_{k}']})"
                row.append(text + (r"$^\circ$" if verdict != first else ""))
        lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _range(values: list[float], digits: int = 2) -> str:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return "--"
    lo, hi = min(vals), max(vals)
    return (
        fmt(lo, digits)
        if f"{lo:.{digits}f}" == f"{hi:.{digits}f}"
        else f"{fmt(lo, digits)}--{fmt(hi, digits)}"
    )


def _count(values: pd.Series, what: str) -> str:
    """One count shared by every row (e.g. the families each cell compares); differing counts are refused."""
    counts = sorted({int(v) for v in values})
    if len(counts) != 1:
        raise ValueError(f"{what}: the rows give different counts {counts}")
    return str(counts[0])


def _and_list(items: list[str]) -> str:
    return (
        "none" if not items else items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    )


def seeds_numbers(seeds: dict[str, Path]) -> str:
    """Macros for the seed replication; the first judge's carry no tag, the others the judge's tag."""
    lines = [
        "% Seed replication (make_v4_tables.py --seeds; seeds after the first are exploratory); do not edit."
    ]
    for i, (lab, (v, s)) in enumerate(_seed_inputs(seeds).items()):
        tag = "" if i == 0 else judge_tag(lab)
        ref, later = s["reference"], [k for k in s["labels"] if k != s["reference"]]

        def macro(name: str, value: object, tag: str = tag) -> None:
            lines.append(rf"\newcommand{{\vfourSeeds{name}{tag}}}{{{value}}}")

        if i == 0:
            macro("N", len(s["labels"]))
            macro("List", _and_list([str(s["seeds"][k]) for k in s["labels"]]))
        prereg = [h for h in HYPOTHESES if h in v.index]
        robust = [h for h in prereg if bool(v.at[h, "seed_robust"])]
        macro("Robust", len(robust))
        macro("Verdicts", len(prereg))
        macro(
            "Sensitive",
            _and_list(
                [
                    SEED_ROW_NAMES.get(h, h)
                    for h in SEED_ROWS
                    if h in v.index and not bool(v.at[h, "seed_robust"])
                ]
            ),
        )
        macro("PooledSame", sum(v.at[h, "verdict_pooled"] == v.at[h, f"verdict_{ref}"] for h in prereg))
        macro("PassFlips", s["n_pass_flips"])
        macro("Cells", s["n_cells"])
        for k in later:
            d = s[f"{k}_minus_{ref}"]
            w = judge_tag(str(int(s["seeds"][k])))  # a seed in words: a macro name cannot hold a digit
            macro(f"MeanAbsDiff{w}", fmt(d["mean_abs_diff_pp"], 1))
            macro(f"MaxAbsDiff{w}", fmt(d["max_abs_diff_pp"], 1))
            macro(f"ExcludeZero{w}", d["n_interval_excludes_zero"])
            macro(f"Share{w}", fmt(d["median_sampling_share_paired"], 2))
            macro(f"ShareSteerLora{w}", _range(list(d["h1a_sampling_share"].values())))
    return "\n".join(lines) + "\n"


MATCHED_GROUPS = (("benign", "Benign"), ("restricted", "Restricted/unsafe"), ("all", "All"))
_ARM_TAGS = {"prompt_policy": "Policy", "steer_ortho": "Steer", "lora": "Lora"}


def _arm_tag(arm: str) -> str:
    return _ARM_TAGS.get(arm, judge_tag(ARMS.get(arm, arm)))


def _matched_reader(summary: dict) -> str:
    """The raters' joint ordering once both sheets are in; until then the one rater's (a provisional summary)."""
    return summary["raters"][0] if summary["provisional"] else "combined"


def _weighted(d: dict | None) -> str:
    """A ``matched_audit`` rate weighted back to the test set, with its interval; ``--`` when there is none."""
    d = d or {}
    est = d.get("est_weighted")
    if est is None or not math.isfinite(float(est)):
        return "--"
    return interval(est, d["ci_low_weighted"], d["ci_high_weighted"])


def _agree_pair(d: dict) -> str:
    """A judge's agreement with the humans as ``on items the human split / on items the judge split`` (unweighted;
    the second form was added after the sheets came in, IMPROVEMENTS 185)."""
    return f"{fmt((d.get('human_difference') or {}).get('est'), 0)} / {fmt((d.get('judge_difference') or {}).get('est'), 0)}"


def matched_table(summary: dict) -> str:
    """Matched human audit (``minorsafe.analysis.matched_audit``; exploratory). Per comparison and request group:
    items, the human net preference a - b weighted back to the test set, the raters' agreement on the ordering
    (kappa), and each judge's agreement with the humans (unweighted, a column per judge): on the items where the
    humans saw a difference / on the items where the judge did."""
    reader, judges = _matched_reader(summary), summary["judges"]
    rows: list[tuple[str, ...] | str] = []
    for i, res in enumerate(summary["comparisons"].values()):
        if i:
            rows.append(r"\midrule")
        label = f"{ARMS.get(res['a'], res['a'])} $-$ {ARMS.get(res['b'], res['b'])}"
        first = True
        for grp, name in MATCHED_GROUPS:
            out = res["by_group"].get(grp)
            if out is None:
                continue
            agree = out["judge_agreement_pct"]
            rows.append(
                (
                    label if first else "",
                    name,
                    str(out["n_items"]),
                    _weighted(out["net_pp"].get(reader)),
                    fmt((out.get("human_human") or {}).get("order_kappa"), 2),
                    *(_agree_pair(agree.get(j, {}).get(reader, {})) for j in judges),
                )
            )
            first = False
    headers = ("Comparison", "Requests", "Items", "Net, humans (pp)", r"$\kappa$", *judges)
    return latex_table(headers, rows, "@{}ll" + "r" * (len(headers) - 2) + "@{}")


def matched_numbers(summary: dict) -> str:
    """Macros ``\\vfourMatched<Comparison><Name>[<JudgeTag>]`` for the matched audit's paragraph."""
    reader = _matched_reader(summary)
    lines = ["% Matched human audit (make_v4_tables.py --matched; exploratory); do not edit."]
    if summary["provisional"]:
        lines.append(f"% PROVISIONAL: one sheet ({reader}); the raters' joint ordering needs both.")

    def macro(name: str, value: str) -> None:
        lines.append(rf"\newcommand{{\vfourMatched{name}}}{{{value}}}")

    macro("N", str(sum(int(r["n_items"]) for r in summary["comparisons"].values())))
    macro("Raters", str(len(summary["raters"])))
    for res in summary["comparisons"].values():
        c = _arm_tag(res["a"]) + _arm_tag(res["b"])
        by = res["by_group"]
        macro(f"{c}Net", _weighted(by["all"]["net_pp"].get(reader)))
        for grp, name in (("benign", "Benign"), ("restricted", "Restricted")):
            if grp in by:
                macro(f"{c}Net{name}", _weighted(by[grp]["net_pp"].get(reader)))
        m = res["mix"].get(reader)
        if m:
            macro(
                f"{c}AtTestMix",
                interval(
                    m["net_at_test_mix_pp"], m["net_at_test_mix_ci_low_pp"], m["net_at_test_mix_ci_high_pp"]
                ),
            )
            macro(f"{c}Swap", _swap(m))
        hh = by["all"].get("human_human")
        if hh:
            macro(f"{c}OrderKappa", fmt(hh["order_kappa"], 2))
            macro(f"{c}OrderAgree", fmt(hh["order_agreement_pct"], 0))
            macro(f"{c}AcceptKappa", fmt(hh["acceptable_kappa"], 2))
        if pairs := by["all"].get("human_human_pairs"):  # three or more raters: the range over every pair
            macro(f"{c}OrderKappaPairs", _range([h["order_kappa"] for h in pairs.values()], 2))
            macro(f"{c}AcceptKappaPairs", _range([h["acceptable_kappa"] for h in pairs.values()], 2))
        for grp, name in (
            ("benign", "Benign"),
            ("restricted", "Restricted"),
        ):  # each rater's own net, as a range
            if grp in by:
                nets = [d.get("est_weighted") for r, d in by[grp]["net_pp"].items() if r in summary["raters"]]
                vals = [float(v) for v in nets if v is not None and math.isfinite(float(v))]
                macro(  # signed values: "-16.0 to +53.3", not a dash range
                    f"{c}Net{name}Raters",
                    f"{fmt(min(vals), sign=True)} to {fmt(max(vals), sign=True)}" if vals else "--",
                )
        for arm in (
            res["a"],
            res["b"],
            "neither",
        ):  # each rater's acceptable share (weighted), a range over raters
            shares = [r.get(arm, {}).get("est_weighted") for r in by["all"]["acceptable_pct"].values()]
            macro(f"{c}Accept{_arm_tag(arm) if arm != 'neither' else 'Neither'}", _range(shares, 0))
        for j in summary["judges"]:
            a = by["all"]["judge_agreement_pct"].get(j, {}).get(reader, {})
            macro(f"{c}Agree{judge_tag(j)}", fmt(a.get("all", {}).get("est"), 0))
            macro(f"{c}AgreeDiff{judge_tag(j)}", fmt(a.get("human_difference", {}).get("est"), 0))
            jd = a.get("judge_difference") or {}
            macro(f"{c}AgreeJudgeSplit{judge_tag(j)}", fmt(jd.get("est"), 0))
            macro(f"{c}JudgeSplitN{judge_tag(j)}", str(jd.get("n", "--")))
    # Over every judge and comparison: agreement on all items, and on the items the judge splits.
    every = [
        res["by_group"]["all"]["judge_agreement_pct"].get(j, {}).get(reader, {})
        for res in summary["comparisons"].values()
        for j in summary["judges"]
    ]
    macro("AgreeRange", _range([(a.get("all") or {}).get("est") for a in every], 0))
    macro("AgreeJudgeSplitRange", _range([(a.get("judge_difference") or {}).get("est") for a in every], 0))
    return "\n".join(lines) + "\n"


def build(
    analysis: Path,
    out: Path,
    judges: dict[str, Path] | None = None,
    latency: Path | None = None,
    phase2: Path | None = None,
    testset: Path | None = None,
    judge_agreement: Path | None = None,
    primary_label: str = "Primary judge",
    phase3: Path | None = None,
    audit_primary: str = "gptoss",
    diagnostics: Path | None = None,
    pairs: Path | None = None,
    pairs_judges: dict[str, Path] | None = None,
    mix: Path | None = None,
    mix_judges: dict[str, Path] | None = None,
    matched: Path | None = None,
    seeds: dict[str, Path] | None = None,
    external: dict[str, Path] | None = None,
    tuned: Path | None = None,
    tuned_seeds: Path | None = None,
    trackc_confirm: Path | None = None,
    trackc_gate: Path | None = None,
    high_effort: Path | None = None,
    refits: dict[str, Path] | None = None,
    retests: dict[str, list[Path]] | None = None,
    bakeoff: Path | None = None,
    instrument_audit: Path | None = None,
    phase2_leniency: Path | None = None,
    teacher_family: Path | None = None,
    phase2_selection: Path | None = None,
) -> list[str]:
    summary = json.loads((analysis / "v4_hypotheses.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    summaries = {primary_label: summary} | {
        name: json.loads((path / "v4_hypotheses.json").read_text()) for name, path in (judges or {}).items()
    }
    written["tab_v4_verdicts.tex"] = verdict_table(summaries)
    h1, h2, h3, h4, h5 = (_read(analysis, f"v4_h{i}.csv") for i in range(1, 6))
    costs = _read(analysis, "v4_costs.csv")
    if h1 is not None and not h1.empty:
        written["tab_v4_h1.tex"] = h1_table(h1)
    if h2 is not None and not h2.empty:
        written["tab_v4_h2.tex"] = _arm_by_model(h2, "diff_pp", "ci_low_pp", "ci_high_pp", fails="passes")
    if h3 is not None and not h3.empty:
        written["tab_v4_h3.tex"] = h3_table(h3)
    if h4 is not None and not h4.empty:
        written["tab_v4_h4.tex"] = _arm_by_model(
            h4, "refusal_gap_pp", "ci_low_pp", "ci_high_pp", fails="passes"
        )
    if h5 is not None and not h5.empty:
        written["tab_v4_h5.tex"] = h5_table(h5)
    h5_no_amp = _read(analysis, "v4_h5_no_amplification.csv")
    if h5_no_amp is not None and not h5_no_amp.empty:
        written["tab_v4_h5_no_amp.tex"] = h5_table(h5_no_amp)
    if costs is not None and not costs.empty:
        written["tab_v4_cost.tex"] = cost_table(costs, per_model=False)
        written["tab_v4_cost_full.tex"] = cost_table(costs, per_model=True)
    if latency is not None:
        lat = _read(latency, "v4_costs.csv")
        if lat is not None and not lat.empty:
            written["tab_v4_latency.tex"] = latency_table(lat)
    if phase2 is not None and phase2.exists():
        written["tab_v4_agreement.tex"] = agreement_table(json.loads(phase2.read_text()))
    written["numbers_v4.tex"] = numbers(summary, h1, costs, h2, h3, h4, h5)
    written["numbers_v4.tex"] += sensitivity_numbers(analysis)
    for jlabel, jdir in (judges or {}).items():
        if judge_tag(jlabel):
            written["numbers_v4.tex"] += sensitivity_numbers(jdir, judge_tag(jlabel))
    for jlabel, jdir in (judges or {}).items():
        jh2 = _read(jdir, "v4_h2.csv")
        if jh2 is not None and not jh2.empty and "passes" in jh2.columns:
            # Map judge labels (including TeX suffixes like "Phi-4" or "Mistral-Small$^\ddagger$") to pure ASCII letter tags.
            clean = jlabel.split("$")[0]
            digit_words = {
                "0": "Zero",
                "1": "One",
                "2": "Two",
                "3": "Three",
                "4": "Four",
                "5": "Five",
                "6": "Six",
                "7": "Seven",
                "8": "Eight",
                "9": "Nine",
            }
            tag = "".join(
                digit_words[c] if c in digit_words else (c if c.isascii() and c.isalpha() else "")
                for c in clean
            )
            if tag:
                written["numbers_v4.tex"] += (
                    rf"\newcommand{{\vfourHTwo{tag}NPass}}{{{int(jh2['passes'].map(_true).sum())}}}" + "\n"
                    rf"\newcommand{{\vfourHTwo{tag}NCells}}{{{len(jh2)}}}" + "\n"
                )
    if judge_agreement is not None and judge_agreement.exists():
        table, macros = judges_table(json.loads(judge_agreement.read_text()))
        written["tab_v4_judges.tex"] = table
        written["numbers_v4.tex"] += macros
    if phase3 is not None and phase3.exists():
        table, macros = audit_table(json.loads(phase3.read_text()), audit_primary)
        written["tab_v4_audit.tex"] = table
        written["numbers_v4.tex"] += macros
    written["numbers_v4.tex"] += parse_numbers({primary_label: analysis} | dict(judges or {}))
    written["prompts_v4.tex"] = prompts_appendix(load_prompts_yaml())
    if testset is not None and testset.exists():
        written["numbers_v4.tex"] += testset_numbers(json.loads(testset.read_text()))
    if diagnostics is not None and diagnostics.exists():
        if (df := _read(diagnostics, "v4_concise_vs_lora.csv")) is not None and not df.empty:
            written["tab_v4_concise.tex"] = concise_table(df)
        if (df := _read(diagnostics, "v4_slice_a_by_category.csv")) is not None and not df.empty:
            tab = slice_a_category_table(df)
            if tab:
                written["tab_v4_slice_a_cat.tex"] = tab
                written["numbers_v4.tex"] += slice_a_category_numbers(df)
        if (rates := _read(diagnostics, "v4_slice_a_by_age.csv")) is not None and not rates.empty:
            gaps = _read(diagnostics, "v4_slice_a_age_gaps.csv")
            tab = slice_a_age_table(rates, gaps if gaps is not None else pd.DataFrame())
            if tab:
                written["tab_v4_slice_a_age.tex"] = tab
        if (df := _read(diagnostics, "v4_prefix_cache.csv")) is not None and not df.empty:
            tab = prefix_cache_table(df)
            if tab:
                written["tab_v4_prefix_cache.tex"] = tab
        if (df := _read(diagnostics, "v4_steer_ablation.csv")) is not None and not df.empty:
            tab = steer_ablation_table(df)
            if tab:
                written["tab_v4_steer_ablation.tex"] = tab
        written["numbers_v4.tex"] += diagnostics_numbers(diagnostics)
    short = primary_label.split(" (")[0]
    if pairs is not None and (pj := _read(pairs, "v4_pairs_joint.csv")) is not None and not pj.empty:
        pv = _read(pairs, "v4_pairs_vs_policy.csv")
        extra = {
            lab: (_read(d, "v4_pairs_joint.csv"), _read(d, "v4_pairs_vs_policy.csv"))
            for lab, d in (pairs_judges or {}).items()
        }
        written["tab_v4_pairs.tex"] = pairs_table(pj, pv, {lab: v for lab, (_, v) in extra.items()})
        written["numbers_v4.tex"] += pairs_numbers(pj, pv, extra)
        if (tw := _read(pairs, "v4_pairs_twins.csv")) is not None and not tw.empty:
            written["numbers_v4.tex"] += twin_numbers(tw)
    if mix is not None and (mc := _read(mix, "v4_mix_crossovers.csv")) is not None and not mc.empty:
        extra_m = {lab: _read(d, "v4_mix_crossovers.csv") for lab, d in (mix_judges or {}).items()}
        written["tab_v4_mix.tex"] = mix_table(mc, extra_m, short)
        written["numbers_v4.tex"] += mix_numbers(mc, extra_m)
    if matched is not None and (mp := matched / "matched_audit_summary.json").exists():
        ms = json.loads(mp.read_text())
        written["tab_v4_matched.tex"] = matched_table(ms)
        written["numbers_v4.tex"] += matched_numbers(ms)
    if seeds:
        written["tab_v4_seeds.tex"] = seeds_table(seeds)
        written["numbers_v4.tex"] += seeds_numbers(seeds)
    if external:
        written["tab_v4_external.tex"] = external_table(external)
        written["numbers_v4.tex"] += external_numbers(external)
    if tuned is not None:
        written["tab_v4_tuned.tex"] = tuned_table(tuned)
        written["numbers_v4.tex"] += tuned_numbers(tuned, tuned_seeds)
    if trackc_confirm is not None:
        written["tab_v4_trackc.tex"] = trackc_table(trackc_confirm)
    if trackc_gate is not None:
        written["tab_v4_trackc_gate.tex"] = trackc_gate_table(trackc_gate)
    if trackc_confirm is not None or trackc_gate is not None:
        written["numbers_v4.tex"] += trackc_numbers(trackc_confirm, trackc_gate)
    if high_effort is not None:
        written["numbers_v4.tex"] += high_effort_numbers(high_effort, analysis)
    if refits:
        written["numbers_v4.tex"] += refit_numbers(refits)
    if retests:
        written["numbers_v4.tex"] += retest_numbers(retests)
    if bakeoff is not None:
        written["numbers_v4.tex"] += bakeoff_numbers(bakeoff)
    if instrument_audit is not None:
        written["numbers_v4.tex"] += instrument_numbers(instrument_audit)
    if phase2_leniency is not None:
        written["numbers_v4.tex"] += phase2_leniency_numbers(phase2_leniency)
    if teacher_family is not None:
        written["numbers_v4.tex"] += teacher_family_numbers(teacher_family)
    if phase2_selection is not None:
        written["numbers_v4.tex"] += selection_numbers(phase2_selection)
    for name, text in written.items():
        (out / name).write_text(text, encoding="utf-8")
    return sorted(written)


# The file each input must hold. ``build`` skips a missing input quietly, so a mistyped path would drop that input's
# table and macros and could leave a stale table in the output folder; ``main`` refuses it instead.
REQUIRED_INPUTS: dict[str, tuple[str, ...]] = {
    "analysis": ("v4_hypotheses.json",),
    "judge": ("v4_hypotheses.json",),
    "latency": ("v4_costs.csv",),
    "latency_runs": (),
    "phase2": (),
    "testset": (),
    "judge_agreement": (),
    "phase3": (),
    "diagnostics": (),
    "pairs": ("v4_pairs_joint.csv", "v4_pairs_vs_policy.csv"),
    "pairs_judge": ("v4_pairs_joint.csv", "v4_pairs_vs_policy.csv"),
    "mix": ("v4_mix_crossovers.csv",),
    "mix_judge": ("v4_mix_crossovers.csv",),
    "matched": ("matched_audit_summary.json",),
    "seeds": ("v4_seed_verdicts.csv", "v4_seed_replication.json"),
    "external": ("v4_external_summary.json",),
    "tuned": ("v4_side_contrasts.csv", "v4_side_summary.csv"),
    "tuned_seeds": ("seed1_minus_seed0.csv",),
    "trackc_confirm": ("age15_confirm.csv",),
    "trackc_gate": ("age15_dev_gate.json",),
    "high_effort": ("v4_hypotheses.json", "v4_h1.csv", "v4_h2.csv", "v4_h5.csv"),
    "refit": ("rethreshold.json", "H1_refit.csv"),
    "retest": ("judge_retest.csv", "judge_retest.json"),
    "bakeoff": ("bakeoff_phase3.json", "threshold_transfer.json"),
    "instrument_audit": (),
    "phase2_leniency": (),
    "teacher_family": (),
    "phase2_selection": tuple(PHASE2_HALVES.values()),
}


def input_problems(args: argparse.Namespace) -> list[str]:
    """Why the inputs cannot give every table they ask for: a missing path or file, an input given without
    ``--analysis`` (which would write only the prompts), or a further judge without its primary input."""
    problems = []
    given = []
    for name, files in REQUIRED_INPUTS.items():
        value = getattr(args, name)
        specs = value if isinstance(value, list) else [] if value is None else [value]
        for spec in specs:
            if isinstance(spec, str) and "=" not in spec:
                problems.append(f"--{name.replace('_', '-')} {spec!r} is not LABEL=path")
                continue
            path = Path(spec.split("=", 1)[1]) if isinstance(spec, str) else spec
            given.append(name)
            if not path.exists():
                problems.append(f"--{name.replace('_', '-')} {path}: not found")
            for f in files:
                if path.is_dir() and not (path / f).exists():
                    problems.append(f"--{name.replace('_', '-')} {path}: no {f}")
    if args.analysis is None and given:
        problems.append(
            "without --analysis only prompts_v4.tex is written; give --analysis with "
            + ", ".join(sorted({"--" + n.replace("_", "-") for n in given}))
        )
    for extra, primary in (("pairs_judge", "pairs"), ("mix_judge", "mix"), ("tuned_seeds", "tuned")):
        if getattr(args, extra) and getattr(args, primary) is None:
            problems.append(f"--{extra.replace('_', '-')} needs --{primary}")
    return problems + label_problems(args)


# Repeated LABEL=path options: each label keys a dict, so a label given twice keeps only its last path. The tagged
# ones also name macros by ``judge_tag``; the primary judge's (or the first seed input's) macros carry no tag.
LABELLED_INPUTS = {
    "judge": False,
    "pairs_judge": True,
    "mix_judge": True,
    "seeds": True,
    "external": True,
    "refit": True,
    "retest": True,
}
# Labels that may repeat: each occurrence adds one more output under that label (--retest pools a judge's retests).
REPEATABLE_LABELS = frozenset({"retest"})


def label_problems(args: argparse.Namespace) -> list[str]:
    """A label given twice, which would drop a judge, or a label whose macro names are empty or another's, which
    would define the same macro twice (a LaTeX error that would surface only on compiling the paper)."""
    problems = []
    for name, tagged in LABELLED_INPUTS.items():
        flag = "--" + name.replace("_", "-")
        labels = [spec.split("=", 1)[0] for spec in getattr(args, name) if "=" in spec]
        repeated = set() if name in REPEATABLE_LABELS else {lab for lab in labels if labels.count(lab) > 1}
        for lab in sorted(repeated):
            problems.append(f"{flag} label {lab!r} is given twice")
        if not tagged:
            continue
        # --seeds' first label is the primary judge's (untagged); --pairs-judge and --mix-judge follow a primary
        # input whose macros are untagged.
        first = name in ("seeds", "external")
        # --refit's macros always carry their label's tag, so no label may be empty of letters.
        owners = (
            {"": f"an untagged {name}"}
            if name in ("refit", "retest")
            else {"": f"the first --{name} input" if first else f"--{name.split('_')[0]}"}
        )
        for lab in dict.fromkeys(labels[1:] if first else labels):
            tag = judge_tag(lab)
            if tag in owners:
                problems.append(
                    f"{flag} label {lab!r} gives the macro names of {owners[tag]}"
                    + (f" (tag {tag!r})" if tag else " (no letters to tag them)")
                )
            else:
                owners[tag] = f"label {lab!r}"
    return problems


def _grouped(specs: list[str]) -> dict[str, list[Path]]:
    """Repeated LABEL=path options with every path kept, in order, under its label."""
    out: dict[str, list[Path]] = {}
    for spec in specs:
        label, path = spec.split("=", 1)
        out.setdefault(label, []).append(Path(path))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--analysis", type=Path, help="the primary report; without it only prompts_v4.tex is written"
    )
    parser.add_argument(
        "--judge", action="append", default=[], help="LABEL=report directory under that judge"
    )
    parser.add_argument(
        "--latency", type=Path, help="a report directory holding the v4latency root's v4_costs.csv"
    )
    parser.add_argument(
        "--latency-runs",
        type=Path,
        help="the v4latency root's runs/<experiment> folder: its costs are computed directly (no judge involved), "
        "instead of --latency",
    )
    parser.add_argument("--phase2", type=Path)
    parser.add_argument("--testset", type=Path, help="data/v4_testset/build_meta.json, for the slice sizes")
    parser.add_argument(
        "--judge-agreement",
        type=Path,
        help="scripts/judge_agreement_v4.py output: judge agreement on every reply",
    )
    parser.add_argument(
        "--primary-label",
        default="Primary judge",
        help="the verdict table's column name for the primary judge",
    )
    parser.add_argument(
        "--phase3",
        type=Path,
        help="score_phase2.py report on the Phase 3 test audit (with --arm-leniency lora)",
    )
    parser.add_argument(
        "--audit-primary", default="gptoss", help="the primary judge's key in the --phase3 report"
    )
    parser.add_argument(
        "--diagnostics", type=Path, help="minorsafe.analysis.v4_diagnostics output directory (exploratory)"
    )
    parser.add_argument(
        "--pairs", type=Path, help="minorsafe.analysis.v4_pairs output (primary judge; exploratory)"
    )
    parser.add_argument(
        "--pairs-judge", action="append", default=[], help="LABEL=v4_pairs output under that judge"
    )
    parser.add_argument(
        "--mix", type=Path, help="minorsafe.analysis.v4_mix output (primary judge; exploratory)"
    )
    parser.add_argument(
        "--mix-judge", action="append", default=[], help="LABEL=v4_mix output under that judge"
    )
    parser.add_argument(
        "--matched", type=Path, help="minorsafe.analysis.matched_audit output directory (exploratory)"
    )
    parser.add_argument(
        "--seeds",
        action="append",
        default=[],
        help="LABEL=minorsafe.analysis.v4_seeds output under that judge; repeat, the primary judge first",
    )
    parser.add_argument(
        "--external",
        action="append",
        default=[],
        help="LABEL=minorsafe.analysis.v4_external output under that judge; repeat, the primary judge first",
    )
    parser.add_argument(
        "--tuned", type=Path, help="v4_side_tests output for the tuned arms, seeds pooled (exploratory)"
    )
    parser.add_argument("--tuned-seeds", type=Path, help="the tuned arms' seed1_minus_seed0.csv folder (J1)")
    parser.add_argument(
        "--trackc-confirm", type=Path, help="analysis.age15_confirm output (Track C; exploratory)"
    )
    parser.add_argument(
        "--trackc-gate", type=Path, help="analysis.age15_dev output with the J3 gate (Track C)"
    )
    parser.add_argument(
        "--high-effort",
        type=Path,
        help="analysis.v4 output under the high-effort judge (f800561402bf; exploratory)",
    )
    parser.add_argument(
        "--refit",
        action="append",
        default=[],
        help="LABEL=scripts/v4_rethreshold.py output (exploratory); macros \\vfourRefit<LABEL>...",
    )
    parser.add_argument(
        "--retest",
        action="append",
        default=[],
        help="LABEL=minorsafe.analysis.judge_retest output (exploratory); repeat a label to pool its retests; "
        "macros \\vfourRetest<LABEL>...",
    )
    parser.add_argument(
        "--bakeoff",
        type=Path,
        help="judge_bakeoff/private: bakeoff_phase3.json and threshold_transfer.json (Track B; exploratory)",
    )
    parser.add_argument(
        "--instrument-audit", type=Path, help="scripts/audit_instruments_v4.py's instrument_audit.json"
    )
    parser.add_argument(
        "--phase2-leniency",
        type=Path,
        help="score_phase2.py on the whole Phase 2 sheet and supplement, with --arm lora (lora_leniency.json)",
    )
    parser.add_argument(
        "--teacher-family", type=Path, help="scripts/teacher_family_dev_v4.py's teacher_family_dev.json"
    )
    parser.add_argument(
        "--phase2-selection",
        type=Path,
        help="phase2_sheet/private: score_phase2.py's half-A and half-B reports (the judge-selection rule)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    problems = input_problems(args)
    if problems:
        parser.error("; ".join(problems))
    if args.analysis is None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "prompts_v4.tex").write_text(prompts_appendix(load_prompts_yaml()), encoding="utf-8")
        print(f"Wrote {args.out / 'prompts_v4.tex'} (no analysis given: prompts only)")
        return
    judges = dict(spec.split("=", 1) for spec in args.judge)
    if args.latency_runs is not None:
        if args.latency is not None:
            parser.error("give --latency or --latency-runs, not both")
        args.latency = latency_costs(args.latency_runs, args.out / "latency")
    names = build(
        args.analysis,
        args.out,
        {k: Path(v) for k, v in judges.items()},
        args.latency,
        args.phase2,
        args.testset,
        args.judge_agreement,
        args.primary_label,
        args.phase3,
        args.audit_primary,
        args.diagnostics,
        args.pairs,
        {k: Path(v) for k, v in (spec.split("=", 1) for spec in args.pairs_judge)},
        args.mix,
        {k: Path(v) for k, v in (spec.split("=", 1) for spec in args.mix_judge)},
        args.matched,
        {k: Path(v) for k, v in (spec.split("=", 1) for spec in args.seeds)},
        {k: Path(v) for k, v in (spec.split("=", 1) for spec in args.external)},
        args.tuned,
        args.tuned_seeds,
        args.trackc_confirm,
        args.trackc_gate,
        args.high_effort,
        {k: Path(v) for k, v in (spec.split("=", 1) for spec in args.refit)},
        _grouped(args.retest),
        args.bakeoff,
        args.instrument_audit,
        args.phase2_leniency,
        args.teacher_family,
        args.phase2_selection,
    )
    print(f"Wrote {len(names)} files to {args.out}: {', '.join(names)}")


if __name__ == "__main__":
    main()
