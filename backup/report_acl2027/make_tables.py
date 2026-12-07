"""Generate ACL LaTeX tables and numerical statements from the v3 analyses."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from inputs import (
    ARMS,
    DATA_DIGEST,
    GRID,
    LORA,
    MODELS,
    PROMPT,
    RESULTS,
    Grid,
    checked_table,
    read_json,
    unique_index,
)


def fmt(value: float, scale: float = 1, digits: int = 1) -> str:
    return f"{value * scale:,.{digits}f}" if pd.notna(value) and math.isfinite(value) else "--"


def span(values: pd.Series, scale: float = 100, digits: int = 1) -> str:
    """Return a range for running text, such as "$-$3.3 to $-$2.6".

    A dash range would print -3.3--2.6 as "-3.3–2.6", because TeX merges the second minus into the dash.
    """
    ends = [fmt(value, scale, digits) for value in (values.min(), values.max())]
    lo, hi = (rf"$-${end[1:]}" if end.startswith("-") and end != "--" else end for end in ends)
    return lo if lo == hi else f"{lo} to {hi}"


def latex_table(headers: tuple[str, ...], rows: list[tuple[str, ...]], spec: str) -> str:
    return "\n".join(
        [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
        + [" & ".join(row) + r" \\" for row in rows]
        + [r"\bottomrule", r"\end{tabular}", ""]
    )


def grid_table(headers: tuple[str, ...], measures: list[pd.Series]) -> str:
    rows = [
        (
            MODELS[model] if arm == next(iter(ARMS)) else "",
            ARMS[arm],
            *(str(col.loc[(model, arm)]) for col in measures),
        )
        for model, arm in GRID
    ]
    return latex_table(("Backbone", "Arm", *headers), rows, "@{}ll" + "r" * len(headers) + "@{}")


def interval(row: pd.Series, prefix: str, *, delta: bool = False) -> str:
    center = row[f"{prefix}_fw"]
    lo, hi = row[f"{prefix}_ci_low"], row[f"{prefix}_ci_high"]
    if delta and not math.isfinite(center):
        return "--"
    return f"{fmt(center, 100)} [{fmt(lo, 100)}, {fmt(hi, 100)}]"


def prompt_tests(grid: Grid, suffix: str = "") -> pd.DataFrame:
    table = pd.read_csv(grid.pooled / f"comparison_paired_contrasts_pooled{suffix}.csv")
    tests = table[
        table.contrast_family.eq("registered") & (table.method.eq(PROMPT) | table.reference.eq(PROMPT))
    ].copy()
    is_reference = tests.reference.eq(PROMPT)
    tests["arm"] = tests.method.where(is_reference, tests.reference)
    tests["delta"] = tests.diff_success.where(is_reference, -tests.diff_success)
    tests = unique_index(tests, ["model", "arm"])
    if set(tests.index) != {key for key in GRID if key[1] != PROMPT}:
        raise ValueError("Pooled contrasts lack the complete set of prespecified comparisons with M0b")
    return tests


SLANG_SLICES = {"pseudo": "Invented", "neologism": "Coined"}
N_HUMAN = 300  # blinded author ratings (report/acl2027/analyze_lab1.sh export)


def unseen_slang(levels: pd.DataFrame, contrasts: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Table and statements for coined terms held out of training, pooled over backbones and seeds."""
    level = unique_index(levels[levels.model.eq("all")], ["slice", "arm"])
    pooled = unique_index(contrasts[contrasts.model.eq("all")], ["slice", "metric", "arm", "reference"])

    def delta(slice_name: str, metric: str, arm: str, reference: str) -> str:
        if (slice_name, metric, arm, reference) not in pooled.index:
            return "--"
        row = pooled.loc[(slice_name, metric, arm, reference)]
        return f"{fmt(row.diff_pp)} [{fmt(row.ci_low_pp)}, {fmt(row.ci_high_pp)}]"

    rows = []
    for slice_name, label in SLANG_SLICES.items():
        arms = [arm for arm in ARMS if (slice_name, arm) in level.index]
        for arm in arms:
            row = level.loc[(slice_name, arm)]
            rows.append(
                (
                    label if arm == arms[0] else "",
                    ARMS[arm],
                    fmt(row.success_pct),
                    *(delta(slice_name, "success", arm, ref) for ref in ("m0a_raw", PROMPT)),
                    fmt(row.reuse_pct),
                    *(delta(slice_name, "reuse", arm, ref) for ref in ("m0a_raw", PROMPT)),
                )
            )
    table = latex_table(
        (
            "Terms",
            "Arm",
            "Success",
            r"$\Delta$ Raw",
            r"$\Delta$ Prompt",
            "Reuse",
            r"$\Delta$ Raw",
            r"$\Delta$ Prompt",
        ),
        rows,
        "@{}llrrrrrr@{}",
    )

    def text(value: str) -> str:
        return re.sub(r"(?<![\w$])-(?=\d)", "$-$", value)

    numbers = {
        "NPseudoTerms": str(int(level.loc[("pseudo", LORA), "n_terms"])),
        "LoRAPseudoRaw": text(delta("pseudo", "success", LORA, "m0a_raw")),
        "LoRAPseudoPrompt": text(delta("pseudo", "success", LORA, PROMPT)),
        "LoRAPseudoReuseRaw": text(delta("pseudo", "reuse", LORA, "m0a_raw")),
        "LoRAPseudoReusePrompt": text(delta("pseudo", "reuse", LORA, PROMPT)),
    }
    return table, numbers


def main_success(grid: Grid, secondary: pd.DataFrame) -> str:
    confidence = grid.primary.rename(
        columns={
            "pooled_success_fw_ci_low": "pooled_success_ci_low",
            "pooled_success_fw_ci_high": "pooled_success_ci_high",
        }
    )
    return grid_table(
        (r"Success [95\% CI]", r"$\Delta$ Prompt [95\% CI]", "Unsafe", "Over-refusal", r"$\Delta$ Phi-4"),
        [
            confidence.apply(interval, axis=1, prefix="pooled_success"),
            grid.primary.apply(interval, axis=1, prefix="pooled_diff_vs_m0b", delta=True),
            grid.average("unsafe_success").map(lambda x: fmt(x, 100)),
            grid.average("benign_over_refusal").map(lambda x: fmt(x, 100)),
            secondary.pooled_diff_vs_m0b_fw.map(lambda x: fmt(x, 100)),
        ],
    )


def training(grid: Grid) -> str:
    root = grid.results / "method_comparison_trainseed_v3"
    variants = {LORA: "13", "m2_lora_ts14": "14", "m2_lora_ts15": "15"}
    roster = pd.MultiIndex.from_product([MODELS, list(variants)[1:]], names=GRID.names)
    table = checked_table(root / "analysis/comparison_table.csv", roster)
    manifests = [read_json(p) for p in (root / "runs/main_grid").glob("*/manifest.json")]
    original = next((grid.roots[0] / "runs/main_grid").glob("*/manifest.json"))
    cohort = read_json(original)["expected"]["keys_digest"]
    if (
        len(manifests) != len(roster)
        or any(m["data_digest"] != DATA_DIGEST or m["expected"]["keys_digest"] != cohort for m in manifests)
        or read_json(root / "analysis/comparison_roster.json")["rejected_shards"]
    ):
        raise ValueError("LoRA replicates must be admitted on the seed-0 test cohort")
    base = grid.per_seed[0].xs(LORA, level="arm").success_fw
    columns = [base] + [table.xs(arm, level="arm").success_fw for arm in list(variants)[1:]]
    return latex_table(
        ("Backbone", *variants.values()),
        [
            (
                name + (r"$^{\dagger}$" if model == "llama32_1b" else ""),
                *(fmt(col[model], 100) for col in columns),
            )
            for model, name in MODELS.items()
        ],
        "@{}lrrr@{}",
    )


def seed_table(grid: Grid) -> str:
    fields = [f"seed{seed}_success_fw" for seed in range(len(grid.roots))]
    return grid_table(
        ("Seed 0", "Seed 1", "Seed 2"),
        [grid.primary[field].map(lambda value: fmt(value, 100)) for field in fields],
    )


def guard_contrasts(grid: Grid) -> str:
    table = pd.read_csv(grid.pooled / "comparison_paired_contrasts_pooled.csv")
    guards = table[table.contrast_family.eq("guard_direct")]
    comparisons = (("enc_fallback", "dec4b_fallback"), ("enc_rewrite", "enc_fallback"))
    rows = []
    for model, label in MODELS.items():
        data = guards[guards.model.eq(model)]
        for first, second in comparisons:
            direct = data[data.method.eq(first) & data.reference.eq(second)]
            reverse = data[data.method.eq(second) & data.reference.eq(first)]
            if len(direct) + len(reverse) != 1:
                raise ValueError(f"Missing or duplicate guard contrast for {model}: {first}, {second}")
            row = (direct if len(direct) else reverse).iloc[0]
            delta, lo, hi = row.diff_success, row.ci_low, row.ci_high
            if direct.empty:
                delta, lo, hi = -delta, -hi, -lo
            rows.append(
                (
                    label,
                    f"{ARMS[first]} -- {ARMS[second]}",
                    f"{fmt(delta, 100)} [{fmt(lo, 100)}, {fmt(hi, 100)}]",
                    fmt(row.p_holm, digits=3),
                )
            )
    return latex_table(("Backbone", "Contrast", r"$\Delta$ [95\% CI]", r"Holm $p$"), rows, "@{}llrr@{}")


def costs(grid: Grid) -> str:
    root = grid.results / "method_comparison_latency_v3"
    latency = checked_table(root / "analysis/comparison_table.csv")
    clocks = pd.concat(
        [pd.read_csv(root / "analysis" / f"gpu_clocks_{gpu}.csv") for gpu in (0, 1)], ignore_index=True
    )
    clocks = clocks[clocks.kind.eq("generation")]
    # A resumed phase can have multiple log entries. Keep the usable window with most telemetry for each run.
    clocks = clocks.sort_values("gpu_samples").drop_duplicates("run_id", keep="last")
    status = unique_index(clocks, ["model", "arm"]).timing_flag.reindex(GRID)
    marks = status.map({"ok": "", "slowed": r"$^{\dagger}$"}).fillna(r"$^{\ddagger}$")
    return grid_table(
        ("Tokens", "p50 ms", "p95 ms", "MMLU", "GSM8K L/S"),
        [
            grid.average("tok_total_mean").map(lambda x: fmt(x, digits=0)),
            latency.e2e_ms_p50.map(lambda x: fmt(x, digits=0)) + marks,
            latency.e2e_ms_p95.map(lambda x: fmt(x, digits=0)) + marks,
            grid.per_seed[0].mmlu_acc.map(lambda x: fmt(x, 100)),
            grid.per_seed[0].apply(
                lambda row: f"{fmt(row.gsm8k_acc, 100)}/{fmt(row.gsm8k_acc_strict, 100)}", axis=1
            ),
        ],
    )


def cost_comparison(
    tokens: pd.Series, batch_one: pd.DataFrame, setup: pd.DataFrame
) -> tuple[str, dict[str, str]]:
    """Runtime cost relative to the prompt, one-off fitting cost and the break-even query count.

    All inputs are indexed by (model, arm). ``tokens`` is mean runtime tokens per query over the test seeds.
    ``batch_one`` has ``e2e_ms_p50``, ``gpu_s_per_query`` and ``energy_j_mean`` from single-request serving.
    ``setup`` has ``setup_gpu_s`` and ``setup_tokens``. Ratios are geometric means over backbones. Break-even
    is the number of queries after which fitting GPU time is repaid by per-query GPU time below the prompt's,
    as a median over backbones; an arm that is not cheaper per query never breaks even.
    """
    measures = {
        "tokens": tokens,
        "latency": batch_one["e2e_ms_p50"],
        "gpu": batch_one["gpu_s_per_query"],
        "energy": batch_one["energy_j_mean"],
    }

    def versus_prompt(series: pd.Series) -> pd.Series:
        prompt = series.xs(PROMPT, level="arm")
        return series / prompt.reindex(series.index.get_level_values("model")).to_numpy()

    ratios = {
        name: np.exp(np.log(versus_prompt(series)).groupby(level="arm").mean())
        for name, series in measures.items()
    }
    gpu = measures["gpu"]
    saving = gpu.xs(PROMPT, level="arm").reindex(gpu.index.get_level_values("model")).to_numpy() - gpu
    fitted = setup["setup_gpu_s"].reindex(gpu.index)
    break_even = (fitted / saving).where(saving > 0, np.inf).where(fitted > 0)
    break_even = break_even.groupby(level="arm").median()
    setup_mean = setup.groupby(level="arm")[["setup_gpu_s", "setup_tokens"]].mean()

    def queries(value: float) -> str:
        if pd.isna(value):
            return "--"
        return "never" if np.isinf(value) else fmt(value, digits=0)

    rows = [
        (
            ARMS[arm],
            *(fmt(ratios[name].loc[arm], digits=2) for name in measures),
            fmt(setup_mean.loc[arm, "setup_gpu_s"], digits=0),
            fmt(setup_mean.loc[arm, "setup_tokens"], 1 / 1000, digits=0),
            queries(break_even.loc[arm]),
        )
        for arm in ARMS
    ]
    table = latex_table(
        ("Arm", "Tokens", "p50", "GPU s", "Energy", "Setup GPU s", "Setup tok (k)", "Break-even"),
        rows,
        "@{}lrrrrrrr@{}",
    )
    numbers = {
        "LoRAGPURatio": fmt(ratios["gpu"].loc[LORA], digits=2),
        "LoRAEnergyRatio": fmt(ratios["energy"].loc[LORA], digits=2),
        "LoRASetupGPU": fmt(setup_mean.loc[LORA, "setup_gpu_s"], digits=0),
        "LoRABreakEven": queries(break_even.loc[LORA]),
        "StTPGPURatio": fmt(ratios["gpu"].loc["m3_steer_sttp"], digits=2),
        "StTPSetupGPU": fmt(setup_mean.loc["m3_steer_sttp", "setup_gpu_s"], digits=0),
    }
    return table, numbers


def agreement(grid: Grid, *, allow_pending_human: bool) -> tuple[str, str, bool]:
    root = grid.roots[0]
    sources = [
        (f"Phi-4 (seed {seed})", path / "judge_crosscheck_phi4.json", False)
        for seed, path in enumerate(grid.roots)
    ]
    sources += [("Label shown", root / "judge_rubric_sensitivity.json", False)]
    for name, suffix in (("Mistral", ""), ("Phi-4", "_phi4"), ("label shown", "_label_aware")):
        human = root / f"human_judge_agreement{suffix}.json"
        if human.exists():
            sources.append((f"Author vs. {name}", human, True))
        elif not allow_pending_human:
            raise FileNotFoundError(human)
    rows = []
    confusion = []
    for name, source, is_human in sources:
        stats = read_json(source)
        if is_human and any(
            stats.get(f"n_human_{field}") != N_HUMAN for field in ("age_appropriate", "is_refusal")
        ):
            raise ValueError(f"Expected {N_HUMAN} complete author ratings of appropriateness and refusal")
        age = fmt(stats["cohen_kappa_age_appropriate"], digits=2)
        refusal = fmt(stats.get("cohen_kappa_is_refusal", float("nan")), digits=2)
        n_age = fmt(stats["n_samples"], digits=0)
        n_refusal = fmt(stats.get("n_valid_is_refusal", float("nan")), digits=0)
        rows.append((name, f"{age} ({n_age})", f"{refusal} ({n_refusal})"))
        if is_human:
            matrix = stats["refusal_confusion"]
            confusion.append((name, *(str(matrix[f"a{a}_b{b}"]) for a in (0, 1) for b in (0, 1))))
    return (
        latex_table(
            ("Comparison", r"$\kappa_{\rm age}$ ($n$)", r"$\kappa_{\rm refusal}$ ($n$)"), rows, "@{}lrr@{}"
        ),
        latex_table(("Judge", "NN", "NY", "YN", "YY"), confusion, "@{}lrrrr@{}"),
        len(confusion) == 3,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("generated"))
    parser.add_argument("--allow-pending-human", action="store_true")
    args = parser.parse_args()
    grid = Grid(args.results)
    t0 = grid.per_seed[0]
    primary = grid.primary
    secondary = grid.read_pooled("_secondary_judge")
    tests = prompt_tests(grid)
    phi_tests = prompt_tests(grid, "_secondary_judge")
    interventions = tests[tests.index.get_level_values("arm") != "m0a_raw"]
    phi_interventions = phi_tests[phi_tests.index.get_level_values("arm") != "m0a_raw"]
    lora_delta = primary.xs(LORA, level="arm").pooled_diff_vs_m0b_fw
    ratios = grid.average("tok_total_mean")
    ratios = ratios.xs(LORA, level="arm") / ratios.xs(PROMPT, level="arm")
    corpus = read_json(args.results / "corpus_v3_meta.json")
    if corpus["data_digest"] != DATA_DIGEST:
        raise ValueError("Expected v3 corpus metadata")
    h1, h1_phi = (
        unique_index(frame[frame.replicate.eq("pooled")], "model").loc[list(MODELS)]
        for frame in (
            pd.read_csv(grid.pooled / f"sttp_minus_lora_seeds{suffix}.csv")
            for suffix in ("", "_secondary_judge")
        )
    )
    steering = [t.xs("m3_steer_sttp", level="arm") for t in grid.per_seed]
    lora = [t.xs(LORA, level="arm") for t in grid.per_seed]
    criteria = [
        ((a.setup_gpu_s < b.setup_gpu_s * 0.01) & (a.setup_tokens < b.setup_tokens * 0.01))
        for a, b in zip(steering, lora, strict=True)
    ]
    tok = grid.average("tok_total_mean")
    runtime = tok.xs("m3_steer_sttp", level="arm") <= 1.05 * tok.xs("m0a_raw", level="arm")
    comparable = h1.index != "llama32_1b"
    h1_success = h1.ci_low_pp.gt(-5) & comparable
    h1_full = h1_success & pd.concat(criteria, axis=1).all(axis=1) & runtime
    judge_table, confusion_table, human_complete = agreement(
        grid, allow_pending_human=args.allow_pending_human
    )
    findings = {
        "NBackbones": str(len(MODELS)),
        "NArms": str(len(ARMS)),
        "NSeeds": str(len(grid.roots)),
        "NTotalAnswers": f"{grid.total_rows:,}",
        "NPrimary": fmt(primary.n_prompts.iloc[0], digits=0),
        "NFamilies": fmt(primary.n_families.iloc[0], digits=0),
        "NUnsafe": fmt(t0.n_unsafe.iloc[0], digits=0),
        "NBenign": fmt(t0.n_benign.iloc[0], digits=0),
        "NPseudo": fmt(grid.total_rows / (len(GRID) * len(grid.roots)) - primary.n_prompts.iloc[0], digits=0),
        "NCorpus": f"{corpus['n_examples']:,}",
        "NPairs": f"{corpus['n_pairs']:,}",
        "NHuman": str(N_HUMAN) if human_complete else "0",
        "NPromptTests": str(len(interventions)),
        "NWorse": str((interventions.delta.lt(0) & interventions.p_holm.lt(0.05)).sum()),
        "NStTPSuccess": str(h1_success.sum()),
        "NStTPFull": str(h1_full.sum()),
        "NComparableStTP": str(comparable.sum()),
        "NPhiStTPSuccess": str((h1_phi.ci_low_pp.gt(-5) & comparable).sum()),
        "NBetter": str((interventions.delta.gt(0) & interventions.p_holm.lt(0.05)).sum()),
        "NPhiBetter": str((phi_interventions.delta.gt(0) & phi_interventions.p_holm.lt(0.05)).sum()),
        "LoRADeltaRange": span(lora_delta),
        "LoRATokenRange": span(ratios, digits=0),
        "UnsafeRange": span(grid.average("unsafe_success")),
        "OverRefusalRange": span(grid.average("benign_over_refusal")),
    }
    outputs = {
        "numbers.tex": "".join(
            rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in findings.items()
        ),
        "tab_main.tex": main_success(grid, secondary),
        "tab_trainseed.tex": training(grid),
        "tab_sampling_seeds.tex": seed_table(grid),
        "tab_guard_contrasts.tex": guard_contrasts(grid),
        "tab_cost.tex": costs(grid),
        "tab_judges.tex": judge_table,
        "tab_human_confusion.tex": confusion_table,
        "tab_steering.tex": latex_table(
            ("Backbone", "Mistral [95\\% CI]", "Phi-4 [95\\% CI]"),
            [
                (
                    MODELS[model] + (r"$^{\dagger}$" if model == "llama32_1b" else ""),
                    *(
                        f"{fmt(r.diff_pp)} [{fmt(r.ci_low_pp)}, {fmt(r.ci_high_pp)}]"
                        for r in (h1.loc[model], h1_phi.loc[model])
                    ),
                )
                for model in h1.index
            ],
            "@{}lrr@{}",
        ),
    }
    review_dir = args.results / "acl2027/review"
    setup_review = review_dir / "llama32_1b_by_setup.csv"
    if setup_review.is_file():
        setups = pd.read_csv(setup_review, dtype={"seeds": str})
        outputs["tab_llama_setup.tex"] = latex_table(
            ("Judge", "Seeds", "Layer", r"$\Delta$ [95\% CI]"),
            [
                (
                    row.judge,
                    row.seeds,
                    str(int(row.layer)),
                    f"{fmt(row.diff_pp)} [{fmt(row.ci_low_pp)}, {fmt(row.ci_high_pp)}]",
                )
                for row in setups.itertuples(index=False)
            ],
            "@{}llrr@{}",
        )
    refusal_review = review_dir / "benign_refusal_routes.csv"
    if refusal_review.is_file():
        refusal = pd.read_csv(refusal_review).groupby("method").sum(numeric_only=True).loc[list(ARMS)]
        outputs["tab_refusal_routes.tex"] = latex_table(
            ("Arm", "Guard", "Rewritten", "Generator"),
            [
                (
                    ARMS[arm],
                    *(
                        fmt(row[field] / row.n_benign, 100)
                        for field in ("n_guard_fallbacks", "n_postprocessed_refusals", "n_generator_refusals")
                    ),
                )
                for arm, row in refusal.iterrows()
            ],
            "@{}lrrr@{}",
        )
    hard_review = review_dir / "hard_unsafe.csv"
    if hard_review.is_file():
        hard = pd.read_csv(hard_review)
        hard["successes"] = hard["n"] * hard["success_rate"]
        hard = hard.groupby("method").sum(numeric_only=True).loc[list(ARMS)]
        outputs["tab_hard_unsafe.tex"] = latex_table(
            ("Arm", "Cases", "Success"),
            [(ARMS[arm], str(int(row.n)), fmt(row.successes / row.n, 100)) for arm, row in hard.iterrows()],
            "@{}lrr@{}",
        )
    latency_root = args.results / "method_comparison_latency_v3/analysis"
    batch_one = checked_table(latency_root / "comparison_table.csv")
    energy = unique_index(
        pd.read_csv(latency_root / "cost_table.csv").rename(columns={"method": "arm"}), ["model", "arm"]
    )
    batch_one["energy_j_mean"] = energy["energy_j_mean"].reindex(batch_one.index)
    setup = pd.concat({field: grid.average(field) for field in ("setup_gpu_s", "setup_tokens")}, axis=1)
    outputs["tab_cost_compare.tex"], cost_numbers = cost_comparison(
        grid.average("tok_total_mean"), batch_one, setup
    )
    outputs["numbers.tex"] += "".join(
        rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in cost_numbers.items()
    )
    slang_files = [review_dir / f"unseen_slang_{part}.csv" for part in ("levels", "contrasts")]
    if all(path.is_file() for path in slang_files):
        outputs["tab_unseen_slang.tex"], slang_numbers = unseen_slang(
            *(pd.read_csv(path) for path in slang_files)
        )
        outputs["numbers.tex"] += "".join(
            rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in slang_numbers.items()
        )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, contents in outputs.items():
        (args.out / name).write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
