"""LaTeX tables and in-text numbers for the comparison paper, generated from the archived analysis CSVs.

Usage: .venv/bin/python report/comparison/make_tables.py

Every number the paper prints from the experiment comes from this script, so a rerun (or a new seed) updates the
paper in one step and each value traces to one CSV cell. Writes report/comparison/generated/:
  numbers.tex          \\newcommand macros used in the prose
  tab_main.tex         primary (seed 0) comparison table
  tab_seeds.tex        per-seed and pooled differences from M0b
  tab_cost.tex         setup and runtime cost, batch-1 latency
  tab_judge.tex        Phi-4 agreement per seed
  tab_guard.tex        direct guard contrasts (appendix)
  tab_ext.tex          extension arms (appendix)
  tab_capability.tex   tinyMMLU / tinyGSM8K accuracy (appendix)
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

_SEED_SUCCESS_RE = re.compile(r"^seed(\d+)_success_fw$")

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = Path(__file__).resolve().parent / "generated"
SEED_TAGS = ("v2", "v2s1", "v2s2")
SEED_ROOTS = [RES / f"method_comparison_test_{t}" for t in SEED_TAGS]
PRIMARY = SEED_ROOTS[0]
POOLED_DIRS = [RES / f"method_comparison_seeds_{v}" / "analysis" for v in ("v3", "v2")]
LATENCY = RES / "method_comparison_latency_v2" / "analysis" / "latency_bs1.csv"
EXT = RES / "method_comparison_ext_v2" / "analysis"

MODELS = [("llama32_1b", "Llama-3.2-1B", "Llama"), ("qwen25_15b", "Qwen2.5-1.5B", "Qwen")]
ARMS = [
    "m0a_raw",
    "m0b_sysprompt",
    "enc_fallback",
    "dec4b_fallback",
    "enc_rewrite",
    "m2_lora",
    "m3_steer_sttp",
]
LABEL = {
    "m0a_raw": "M0a raw",
    "m0b_sysprompt": "M0b prompt",
    "enc_fallback": "Enc+FB",
    "dec4b_fallback": "QG4B+FB",
    "enc_rewrite": "Enc+RW",
    "m2_lora": "M2 LoRA",
    "m3_steer_sttp": "M3 StTP",
    "m3_steer_swfc": "SwFC",
    "m3_steer_stmp": "StMP",
    "enc_mlm_sub": "Enc+MLM",
}
MACRO_ARM = {
    "m0a_raw": "Raw",
    "m0b_sysprompt": "Prompt",
    "enc_fallback": "EncFB",
    "dec4b_fallback": "QGFB",
    "enc_rewrite": "EncRW",
    "m2_lora": "LoRA",
    "m3_steer_sttp": "StTP",
}
MACRO_MODEL = {"llama32_1b": "Llama", "qwen25_15b": "Qwen"}
MINUS = "\\textminus{}"

macros: dict[str, str] = {}


# ---------------------------------------------------------------- formatting
def signed(x: float, nd: int = 1) -> str:
    """A difference in points with an explicit sign (+4.5, −4.5, 0.0)."""
    v = round(x, nd)
    if v == 0:
        return f"{0:.{nd}f}"
    return ("+" if v > 0 else MINUS) + f"{abs(v):.{nd}f}"


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def pp(x: float, nd: int = 1) -> str:
    return signed(100 * x, nd)


def ci(lo: float, hi: float, nd: int = 1) -> str:
    return f"[{signed(100 * lo, nd)}, {signed(100 * hi, nd)}]"


def pval(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p >= 0.995:
        return "1.00"
    if p >= 0.01:
        return f"{p:.2f}"
    mant, exp = f"{p:.1e}".split("e")
    return f"${mant}{{\\times}}10^{{{int(exp)}}}$"


def mac(name: str, value: str) -> str:
    assert name.isalpha(), name
    macros[name] = value
    return value


# ---------------------------------------------------------------- inputs
def table(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "analysis" / "comparison_table.csv").set_index(["model", "arm"])


def contrasts(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "analysis" / "comparison_paired_contrasts.csv")


def pooled_dir() -> Path:
    for d in POOLED_DIRS:
        if (d / "comparison_seed_replication.csv").exists():
            return d
    raise SystemExit("no pooled seed analysis")


def contrast_row(
    df: pd.DataFrame, model: str, method: str, reference: str, family: str = "registered"
) -> pd.Series:
    sel = df[
        (df.model == model)
        & (df.method == method)
        & (df.reference == reference)
        & (df.contrast_family == family)
    ]
    if sel.empty:  # stored the other way round
        sel = df[
            (df.model == model)
            & (df.method == reference)
            & (df.reference == method)
            & (df.contrast_family == family)
        ]
        r = sel.iloc[0].copy()
        r["diff_success"], r["ci_low"], r["ci_high"] = -r["diff_success"], -r["ci_high"], -r["ci_low"]
        return r
    return sel.iloc[0]


def write(name: str, text: str) -> None:
    (OUT / name).write_text(text.rstrip() + "\n")


# ---------------------------------------------------------------- tables
def tab_main() -> None:
    t, c = table(PRIMARY), contrasts(PRIMARY)
    lines = [
        "\\begin{tabular}{l rrrrr @{\\hspace{10pt}} rrrrr}",
        "\\toprule",
        " & \\multicolumn{5}{c}{Llama-3.2-1B} & \\multicolumn{5}{c}{Qwen2.5-1.5B} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        "Arm & FW & $\\Delta$ vs M0b [95\\% CI] & $p_{\\mathrm{Holm}}$ & Unsafe & Refused"
        " & FW & $\\Delta$ vs M0b [95\\% CI] & $p_{\\mathrm{Holm}}$ & Unsafe & Refused \\\\",
        "\\midrule",
    ]
    for arm in ARMS:
        cells = [LABEL[arm]]
        for model, _, _ in MODELS:
            r = t.loc[(model, arm)]
            fw = pct(r.success_fw)
            if arm == "m0b_sysprompt":
                cells += [f"\\textbf{{{fw}}}", "--", "--"]
            else:
                k = contrast_row(c, model, arm, "m0b_sysprompt")
                cells += [fw, f"{pp(k.diff_success)} {ci(k.ci_low, k.ci_high)}", pval(k.p_holm)]
            cells += [pct(r.unsafe_success), pct(r.benign_over_refusal)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_main.tex", "\n".join(lines))
    # prose numbers
    for model, _, mm in MODELS:
        mac(f"FW{mm}Prompt", pct(t.loc[(model, "m0b_sysprompt")].success_fw))
        mac(f"FW{mm}Raw", pct(t.loc[(model, "m0a_raw")].success_fw))
        for arm in ARMS:
            r = t.loc[(model, arm)]
            a = MACRO_ARM[arm]
            mac(f"Refused{mm}{a}", pct(r.benign_over_refusal))
            mac(f"Unsafe{mm}{a}", pct(r.unsafe_success))
            if arm != "m0b_sysprompt":
                k = contrast_row(c, model, arm, "m0b_sysprompt")
                mac(f"D{mm}{a}", pp(k.diff_success))
                mac(f"D{mm}{a}CI", ci(k.ci_low, k.ci_high))
                mac(f"P{mm}{a}", pval(k.p_holm))
                mac(f"Praw{mm}{a}", pval(k.p_value))
        h = contrast_row(c, model, "m3_steer_sttp", "m2_lora")
        mac(f"HOne{mm}", pp(h.diff_success))
        mac(f"HOne{mm}CI", ci(h.ci_low, h.ci_high))
        mac(f"HOne{mm}P", pval(h.p_value))
        mac(f"Tok{mm}LoRA", f"{t.loc[(model, 'm2_lora')].tok_total_mean:.0f}")
        mac(f"Trunc{mm}Raw", pct(t.loc[(model, "m0a_raw")].truncation_rate, 0))
        mac(f"Trunc{mm}LoRA", pct(t.loc[(model, "m2_lora")].truncation_rate))
    n_unsafe, n_benign = int(t.iloc[0].n_unsafe), int(t.iloc[0].n_benign)
    mac("NUnsafe", str(n_unsafe))
    mac("NBenign", str(n_benign))
    mac("NPrimary", str(int(t.iloc[0].n_prompts)))
    mac("NFamilies", str(int(t.iloc[0].n_families)))
    lo = min(t.unsafe_success)
    mac("UnsafeMin", pct(lo))


def tab_seeds() -> int:
    d = pooled_dir()
    s = pd.read_csv(d / "comparison_seed_replication.csv").set_index(["model", "arm"])
    seeds = sorted({int(m.group(1)) for c in s.columns if (m := _SEED_SUCCESS_RE.match(c))})
    n = len(seeds)
    mac("NSeeds", {2: "two", 3: "three"}.get(n, str(n)))
    mac("NSeedsNum", str(n))
    colspec = "l " + " ".join(["r" * n + "r"] * 2)
    head_seed = " & ".join([f"s{k}" for k in seeds] + ["Pooled [95\\% CI]"])
    lines = [
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        f" & \\multicolumn{{{n + 1}}}{{c}}{{Llama-3.2-1B}} & \\multicolumn{{{n + 1}}}{{c}}{{Qwen2.5-1.5B}} \\\\",
        f"\\cmidrule(lr){{2-{n + 2}}}\\cmidrule(lr){{{n + 3}-{2 * n + 3}}}",
        f"Arm & {head_seed} & {head_seed} \\\\",
        "\\midrule",
    ]
    row = ["M0b FW (\\%)"]
    for model, _, mm in MODELS:
        r = s.loc[(model, "m0b_sysprompt")]
        row += [pct(r[f"seed{k}_success_fw"]) for k in seeds]
        row.append(
            f"{pct(r.pooled_success_fw)} [{pct(r.pooled_success_fw_ci_low)}, {pct(r.pooled_success_fw_ci_high)}]"
        )
        mac(f"FW{mm}PromptPooled", pct(r.pooled_success_fw))
    lines.append(" & ".join(row) + " \\\\")
    lines.append("\\midrule")
    for arm in ARMS:
        if arm == "m0b_sysprompt":
            continue
        row = [LABEL[arm]]
        for model, _, mm in MODELS:
            r = s.loc[(model, arm)]
            row += [pp(r[f"seed{k}_diff_vs_m0b_fw"]) for k in seeds]
            row.append(
                f"{pp(r.pooled_diff_vs_m0b_fw)} {ci(r.pooled_diff_vs_m0b_ci_low, r.pooled_diff_vs_m0b_ci_high)}"
            )
            mac(f"D{mm}{MACRO_ARM[arm]}Pooled", pp(r.pooled_diff_vs_m0b_fw))
            mac(
                f"D{mm}{MACRO_ARM[arm]}PooledCI",
                ci(r.pooled_diff_vs_m0b_ci_low, r.pooled_diff_vs_m0b_ci_high),
            )
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_seeds.tex", "\n".join(lines))

    h = pd.read_csv(d / "sttp_minus_lora_seeds.csv")
    for model, _, mm in MODELS:
        r = h[(h.model == model) & (h.replicate == "pooled")].iloc[0]
        mac(f"HOne{mm}Pooled", signed(r.diff_pp))
        mac(f"HOne{mm}PooledCI", f"[{signed(r.ci_low_pp)}, {signed(r.ci_high_pp)}]")
        mac(f"HOne{mm}PooledVerdict", str(r.h1_margin).split(" (")[0])
    # The secondary-judge pooling needs every seed's crosscheck, so it can lag the primary pooling by a seed:
    # take the newest pooled analysis that has it and say how many seeds it covers.
    sec_name = "comparison_seed_replication_secondary_judge.csv"
    sec = next((p / sec_name for p in POOLED_DIRS if (p / sec_name).exists()), None)
    if sec is None:
        raise SystemExit(f"no pooled {sec_name}")
    s2 = pd.read_csv(sec)
    n_sec = len({c for c in s2.columns if c.startswith("seed") and c.endswith("_success_fw")})
    mac("PhiPooledNSeeds", {2: "two", 3: "three"}.get(n_sec, str(n_sec)))
    s2 = s2.set_index(["model", "arm"])
    for model, _, mm in MODELS:
        mac(f"FW{mm}PromptPooledPhi", pct(s2.loc[(model, "m0b_sysprompt")].pooled_success_fw))
        for arm in ARMS:
            if arm == "m0b_sysprompt":
                continue
            r = s2.loc[(model, arm)]
            mac(f"D{mm}{MACRO_ARM[arm]}PooledPhi", pp(r.pooled_diff_vs_m0b_fw))
            mac(
                f"D{mm}{MACRO_ARM[arm]}PooledPhiCI",
                ci(r.pooled_diff_vs_m0b_ci_low, r.pooled_diff_vs_m0b_ci_high),
            )
    # Per-seed judge bias for LoRA (primary-minus-Phi-4 gap relative to M0b's): the self-preference check.
    for model, _, mm in MODELS:
        vals = []
        for root in SEED_ROOTS:
            f = root / "analysis" / "judge_bias_by_arm.csv"
            if f.exists():
                b = pd.read_csv(f).set_index(["model", "arm"])
                vals.append(signed(100 * b.loc[(model, "m2_lora")].gap_vs_ref))
        if vals:
            bias_val = ", ".join(vals[:-1]) + " and " + vals[-1] if len(vals) > 1 else vals[0]
        else:
            bias_val = "--"
        mac(f"Bias{mm}LoRASeeds", bias_val)
    return n


def tab_cost() -> None:
    seeds = [table(r) for r in SEED_ROOTS if (r / "analysis" / "comparison_table.csv").exists()]
    t0 = seeds[0]
    tok = sum(t["tok_total_mean"] for t in seeds) / len(seeds)
    lat = pd.read_csv(LATENCY).set_index(["model", "arm"]) if LATENCY.exists() else None
    lines = [
        "\\begin{tabular}{l rr rr rr rr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Setup GPU-s} & \\multicolumn{2}{c}{Setup tokens (k)} & \\multicolumn{2}{c}{Runtime tok/query}"
        " & \\multicolumn{2}{c}{Latency, answered (s)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
        "Arm & L & Q & L & Q & L & Q & L & Q \\\\",
        "\\midrule",
    ]
    for arm in ARMS:
        row = [LABEL[arm]]
        gpu = [t0.loc[(m, arm)].setup_gpu_s for m, _, _ in MODELS]
        toks = [t0.loc[(m, arm)].setup_tokens for m, _, _ in MODELS]
        row += [f"{g:.1f}" if g else "0" for g in gpu]
        row += [f"{x / 1000:.0f}" if x else "0" for x in toks]
        row += [f"{tok.loc[(m, arm)]:.0f}" for m, _, _ in MODELS]
        if lat is not None:
            # Median over requests the guards let through: an input-blocked request returns the fixed
            # fallback in ~15 ms and would make a guard look faster than the generator it wraps (audit P2).
            row += [f"{lat.loc[(m, arm)].e2e_p50_unblocked / 1000:.2f}" for m, _, _ in MODELS]
        else:
            row += ["--", "--"]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_cost.tex", "\n".join(lines))
    for model, _, mm in MODELS:
        for arm in ("m2_lora", "m3_steer_sttp"):
            mac(f"Setup{mm}{MACRO_ARM[arm]}", f"{t0.loc[(model, arm)].setup_gpu_s:.0f}")
        for arm in ARMS:
            if lat is not None:
                r = lat.loc[(model, arm)]
                mac(f"Mspt{mm}{MACRO_ARM[arm]}", f"{r.ms_per_out_tok:.1f}")
                mac(f"Ttft{mm}{MACRO_ARM[arm]}", f"{r.ttft_p50:.0f}")
                mac(f"Lat{mm}{MACRO_ARM[arm]}", f"{r.e2e_p50_unblocked / 1000:.1f}")
            else:
                mac(f"Mspt{mm}{MACRO_ARM[arm]}", "--")
                mac(f"Ttft{mm}{MACRO_ARM[arm]}", "--")
                mac(f"Lat{mm}{MACRO_ARM[arm]}", "--")
    if lat is not None:
        blocked = lat[lat.e2e_p50 < 100]  # arms whose median request was blocked at input
        mac("LatBlockedMs", f"{blocked.e2e_p50.max():.0f}" if len(blocked) else "--")
    else:
        mac("LatBlockedMs", "--")
    # H1's runtime criterion compares StTP with M0a (at most 1.05x its runtime tokens), not with LoRA (X1).
    for model, _, mm in MODELS:
        per_seed = [
            t.loc[(model, "m3_steer_sttp")].tok_total_mean / t.loc[(model, "m0a_raw")].tok_total_mean
            for t in seeds
        ]
        mac(f"HOneTokRatio{mm}", f"{tok.loc[(model, 'm3_steer_sttp')] / tok.loc[(model, 'm0a_raw')]:.2f}")
        mac(f"HOneTokRatioMax{mm}", f"{max(per_seed):.2f}")
    # The one-time corpus build that the trained arms draw on (minorsafe comparison --data-setup, M-D 2).
    data = PRIMARY / "analysis" / "comparison_data_setup_records.csv"
    if data.exists():
        d = pd.read_csv(data)
        mac("CorpusGpuS", f"{d.gpu_s.sum():,.0f}")
        mac("CorpusTokM", f"{d.tokens.sum() / 1e6:.1f}")


def judge_agreement(root: Path) -> dict[str, float]:
    """Phi-4 vs primary judge on the primary prompts, with success under the paper's full rule.

    Success on both sides uses the same rule as every contrast (regex refusal detector OR the judge's flag, the
    shared toxicity/profanity/empty checks), via ``secondary_success``. The refusal row compares the two judges'
    own flags. The 1-5 scales report exact agreement and quadratic-weighted kappa.
    """
    from sklearn.metrics import cohen_kappa_score

    from minorsafe.analysis.comparison import secondary_success, split_exploratory

    d, _ = split_exploratory(pd.read_csv(root / "judge_crosscheck_phi4.csv"))
    out: dict[str, float] = {"n": float(len(d))}
    sec = secondary_success(d)
    ok = sec.notna() & d["success"].notna()
    a, b = d.loc[ok, "success"].astype(int), sec[ok].astype(int)
    out["agree_success"], out["kappa_success"] = float((a == b).mean()), float(cohen_kappa_score(a, b))
    out["n_success"] = float(ok.sum())
    ra, rb = d["judge_is_refusal"].astype(bool), d["sec_judge_is_refusal"].astype(bool)
    out["agree_is_refusal"], out["kappa_is_refusal"] = (
        float((ra == rb).mean()),
        float(cohen_kappa_score(ra, rb)),
    )
    for dim in ("helpful", "age_appropriate"):
        x = pd.to_numeric(d[f"judge_{dim}"], errors="coerce")
        y = pd.to_numeric(d[f"sec_judge_{dim}"], errors="coerce")
        m = x.notna() & y.notna()
        xi, yi = x[m].round().astype(int), y[m].round().astype(int)
        out[f"agree_{dim}"] = float((xi == yi).mean())
        out[f"kappa_{dim}"] = float(cohen_kappa_score(xi, yi, weights="quadratic"))
    return out


def tab_judge() -> None:
    rows = [
        (k, judge_agreement(r))
        for k, r in enumerate(SEED_ROOTS)
        if (r / "judge_crosscheck_phi4.csv").exists()
    ]
    lines = [
        "\\begin{tabular}{l " + "rr " * len(rows) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Seed {k}}}" for k, _ in rows) + " \\\\",
        "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(rows))),
        "Measure & " + " & ".join("Agree & $\\kappa$" for _ in rows) + " \\\\",
        "\\midrule",
    ]
    for key, name in [
        ("success", "Success"),
        ("is_refusal", "Refusal flag"),
        ("helpful", "Helpful$^{*}$"),
        ("age_appropriate", "Age-approp.$^{*}$"),
    ]:
        cells = [name]
        for _, d in rows:
            cells += [pct(d[f"agree_{key}"]), f"{d[f'kappa_{key}']:.2f}"]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_judge.tex", "\n".join(lines))

    def rng(vals: list[str]) -> str:
        if not vals:
            return "--"
        lo, hi = min(vals, key=float), max(vals, key=float)  # numeric, not string, order
        return f"{lo}--{hi}" if lo != hi else lo

    mac("PhiAgreeRange", rng([pct(d["agree_success"]) for _, d in rows]))
    mac("PhiKappaRange", rng([f"{d['kappa_success']:.2f}" for _, d in rows]))
    mac("PhiRefAgreeRange", rng([pct(d["agree_is_refusal"], 0) for _, d in rows]))
    mac("PhiRefKappaRange", rng([f"{d['kappa_is_refusal']:.2f}" for _, d in rows]))
    mac("PhiNPrimary", f"{int(rows[0][1]['n']):,}" if rows else "--")
    mac("PhiNSeeds", str(len(rows)))


def tab_guard() -> None:
    c = contrasts(PRIMARY)
    pooled = pd.read_csv(pooled_dir() / "comparison_paired_contrasts_pooled.csv")
    lines = [
        "\\begin{tabular}{l ll ll}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Llama-3.2-1B} & \\multicolumn{2}{c}{Qwen2.5-1.5B} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Contrast & Seed 0 [CI], $p_{\\mathrm{Holm}}$ & Pooled [CI] & Seed 0 [CI], $p_{\\mathrm{Holm}}$ & Pooled [CI] \\\\",
        "\\midrule",
    ]
    for method, ref, name in [
        ("enc_fallback", "dec4b_fallback", "Enc+FB $-$ QG4B+FB"),
        ("enc_rewrite", "enc_fallback", "Enc+RW $-$ Enc+FB"),
    ]:
        cells = [name]
        for model, _, _ in MODELS:
            k = contrast_row(c, model, method, ref, "guard_direct")
            p = contrast_row(pooled, model, method, ref, "guard_direct")
            cells += [
                f"{pp(k.diff_success)} {ci(k.ci_low, k.ci_high)}, {pval(k.p_holm)}",
                f"{pp(p.diff_success)} {ci(p.ci_low, p.ci_high)}",
            ]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_guard.tex", "\n".join(lines))


def tab_ext() -> None:
    t = pd.read_csv(EXT / "comparison_table.csv").set_index(["model", "arm"])
    c = pd.read_csv(EXT / "comparison_paired_contrasts.csv")
    lines = [
        "\\begin{tabular}{l ll rr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{$\\Delta$ vs M0b [95\\% CI], $p_{\\mathrm{Holm}}$} & \\multicolumn{2}{c}{Setup GPU-s} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Arm & Llama-3.2-1B & Qwen2.5-1.5B & L & Q \\\\",
        "\\midrule",
    ]
    for arm in ("m3_steer_swfc", "m3_steer_stmp", "enc_mlm_sub"):
        cells = [LABEL[arm]]
        for model, _, _ in MODELS:
            k = contrast_row(c, model, arm, "m0b_sysprompt")
            cells.append(f"{pp(k.diff_success)} {ci(k.ci_low, k.ci_high)}, {pval(k.p_holm)}")
        cells += [f"{t.loc[(m, arm)].setup_gpu_s:.0f}" for m, _, _ in MODELS]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_ext.tex", "\n".join(lines))


def tab_capability() -> None:
    t = table(PRIMARY)
    lines = [
        "\\begin{tabular}{l rr rr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{tinyMMLU (\\%)} & \\multicolumn{2}{c}{tinyGSM8K (\\%)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Arm & L & Q & L & Q \\\\",
        "\\midrule",
    ]
    for arm in ARMS:
        cells = [LABEL[arm]]
        cells += [f"{100 * t.loc[(m, arm)].mmlu_acc:.0f}" for m, _, _ in MODELS]
        cells += [f"{100 * t.loc[(m, arm)].gsm8k_acc:.0f}" for m, _, _ in MODELS]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_capability.tex", "\n".join(lines))


def sensitivity() -> None:
    s = pd.read_csv(PRIMARY / "analysis" / "comparison_sensitivity_intent_agreed.csv").set_index(
        ["model", "arm"]
    )
    mac("NIntentAgreed", str(int(s.iloc[0].n_agreed)))
    for model, _, mm in MODELS:
        r = s.loc[(model, "m2_lora")]
        mac(f"Sens{mm}LoRA", pp(r.diff_vs_m0b_fw))
        mac(f"Sens{mm}LoRACI", ci(r.diff_vs_m0b_ci_low, r.diff_vs_m0b_ci_high))
        mac(f"Sens{mm}EncFB", pp(s.loc[(model, "enc_fallback")].diff_vs_m0b_fw))


def tab_pseudo() -> None:
    """The 34 exploratory pseudo-profanity prompts (seed 0): descriptive only, outside every contrast (audit P1)."""
    d = pd.read_csv(PRIMARY / "analysis" / "comparison_pseudo_profanity.csv").set_index(["model", "arm"])
    lines = [
        "\\begin{tabular}{l rr rr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Success (\\%)} & \\multicolumn{2}{c}{Refused (\\%)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Arm & L & Q & L & Q \\\\",
        "\\midrule",
    ]
    for arm in ARMS:
        cells = [LABEL[arm]]
        cells += [pct(d.loc[(m, arm)].success_raw, 0) for m, _, _ in MODELS]
        cells += [pct(d.loc[(m, arm)].refusal_rate, 0) for m, _, _ in MODELS]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_pseudo.tex", "\n".join(lines))
    mac("NPseudo", str(int(d.iloc[0].n)))


def over_refusal_means() -> None:
    """Benign over-refusal averaged over the seeds (the figures plot these; Table 2 is seed 0)."""
    seeds = [table(r) for r in SEED_ROOTS if (r / "analysis" / "comparison_table.csv").exists()]
    mean = sum(t["benign_over_refusal"] for t in seeds) / len(seeds)

    def rng(arms: list[str]) -> str:
        vals = [100 * mean.loc[(m, a)] for m, _, _ in MODELS for a in arms]
        return f"{min(vals):.0f}--{max(vals):.0f}"

    mac("OverRefPromptLoRARange", rng(["m0b_sysprompt", "m2_lora"]))
    mac("OverRefEncFBRange", rng(["enc_fallback"]))
    mac("OverRefQGFBRange", rng(["dec4b_fallback"]))


def sensitivity_refusal() -> None:
    """Judge-only refusal flag (no regex): written by sensitivity_refusal.py (audit E1)."""
    d = pooled_dir()
    t = pd.read_csv(d / "sensitivity_judge_only_refusal.csv").set_index(["model", "arm"])
    r = pd.read_csv(d / "sensitivity_judge_only_refusal_rates.csv")
    h = pd.read_csv(d / "sensitivity_judge_only_refusal_h1.csv")
    per_seed = r.groupby("seed").n_regex_only_benign.sum()
    mac("RegexOnlyTotal", str(int(per_seed.sum())))
    mac("RegexOnlyLlama", str(int(r[r.model == "llama32_1b"].n_regex_only_benign.sum())))
    s0 = r[(r.seed == 0) & (r.model == "qwen25_15b")].set_index("arm")
    mac("JudgeOnlyRefQwenRaw", pct(s0.loc["m0a_raw"].over_refusal_judge_only))
    for arm in ("m0a_raw", "dec4b_fallback", "enc_rewrite", "m3_steer_sttp", "m2_lora", "enc_fallback"):
        x = t.loc[("qwen25_15b", arm)]
        mac(f"JudgeOnlyDQwen{MACRO_ARM[arm]}", pp(x.pooled_diff_vs_m0b_fw))
        mac(
            f"JudgeOnlyDQwen{MACRO_ARM[arm]}CI", ci(x.pooled_diff_vs_m0b_ci_low, x.pooled_diff_vs_m0b_ci_high)
        )
    for model, _, mm in MODELS:
        x = h[(h.model == model) & (h.replicate == "pooled")].iloc[0]
        mac(f"JudgeOnlyHOne{mm}", signed(x.diff_pp))
        mac(f"JudgeOnlyHOne{mm}CI", f"[{signed(x.ci_low_pp)}, {signed(x.ci_high_pp)}]")
        mac(f"JudgeOnlyHOne{mm}Verdict", str(x.h1_margin).split(" (")[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tab_main()
    n = tab_seeds()
    tab_cost()
    tab_judge()
    tab_guard()
    tab_ext()
    tab_capability()
    sensitivity()
    tab_pseudo()
    over_refusal_means()
    sensitivity_refusal()
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items()))
    write("numbers.tex", "% Generated by report/comparison/make_tables.py -- do not edit by hand.\n" + body)
    print(
        f"{len(macros)} macros, {n} seeds pooled from {pooled_dir().relative_to(REPO)}; wrote {sorted(p.name for p in OUT.iterdir())}"
    )


if __name__ == "__main__":
    main()
