from __future__ import annotations

import argparse
import json

import pandas as pd
import pytest
from test_analysis_v4 import _grid  # tests/unit is on the path (rootdir-relative import)

from minorsafe.analysis import v4
from report.acl2027 import make_v4_tables as tables

pytestmark = pytest.mark.unit

MODELS = tuple(tables.MODELS)


@pytest.fixture(autouse=True)
def _no_writes_to_the_paper(tmp_path, monkeypatch):
    """Every CLI call without --out writes under tmp_path, never into report/acl2027/generated_v4 (a test whose
    expected refusal did not happen overwrote nine committed tables on 11 December 2026)."""
    monkeypatch.setattr(tables, "DEFAULT_OUT", tmp_path / "default_out")


def test_a_cli_call_without_out_writes_under_the_test_folder(tmp_path):
    from pathlib import Path

    analysis, _ = _report(tmp_path)
    paper = Path(tables.__file__).resolve().parent / "generated_v4" / "numbers_v4.tex"
    before = paper.read_bytes()
    tables.main(["--analysis", str(analysis)])
    assert (tmp_path / "default_out" / "numbers_v4.tex").exists()
    assert paper.read_bytes() == before


def _report(tmp_path, overrides=None, steer_gpu=128.0):
    """Write what ``analysis.v4.write_report`` writes, from synthetic replies under the real backbone names."""
    grid = _grid(overrides or {}, models=MODELS).assign(x_amortized_ms=250.0)
    setup = pd.DataFrame(
        [
            {
                "model": m,
                "arm": arm,
                "cached": False,
                "setup_gpu_s": train + infer,
                "setup_tokens": tok,
                "setup_training_gpu_s": train,
                "setup_training_tokens": tok if arm == v4.LORA else 0.0,
                "setup_inference_gpu_s": infer,
                "setup_inference_tokens": 0.0 if arm == v4.LORA else tok,
            }
            for m in MODELS
            for arm, train, infer, tok in ((v4.LORA, 70.0, 0.0, 1e5), (v4.STEER, 2.0, steer_gpu - 2.0, 1.4e5))
        ]
    )
    out = tmp_path / "analysis"
    out.mkdir()
    results = v4.evaluate(grid, setup)
    v4.costs(grid, setup).to_csv(out / "v4_costs.csv", index=False)
    summary = {}
    for hid, (table, verdict) in results.items():
        table.to_csv(out / f"v4_{hid.lower()}.csv", index=False)
        summary[hid] = verdict
    summary |= v4.h1_parts(results["H1"][0])
    (out / "v4_hypotheses.json").write_text(json.dumps(summary))
    return out, summary


def test_tables_and_macros_follow_the_analysis_outputs(tmp_path):
    analysis, summary = _report(tmp_path, overrides={("llama31_8b", v4.STEER): {"success": 0.0}})
    names = tables.build(analysis, tmp_path / "gen")
    assert {
        "tab_v4_verdicts.tex",
        "tab_v4_h1.tex",
        "tab_v4_h2.tex",
        "tab_v4_cost.tex",
        "numbers_v4.tex",
    } <= set(names)
    assert "tab_v4_latency.tex" not in names and "tab_v4_agreement.tex" not in names  # no inputs, no tables
    gen = tmp_path / "gen"
    # Setup costs more for steering here (128 vs 70 GPU-s), so H1b and the joint H1 fail.
    assert summary["H1b"] == "NOT_SUPPORTED" and summary["H1"] == "NOT_SUPPORTED"
    numbers = (gen / "numbers_v4.tex").read_text()
    assert r"\newcommand{\vfourHOneBVerdict}{not supported}" in numbers
    assert r"\newcommand{\vfourHOneSetupGpuRatioMin}{1.83}" in numbers
    # Only Llama-8B's steering misses H1a's margin.
    assert (
        r"\newcommand{\vfourHOneMarginMet}{3}" in numbers
        and r"\newcommand{\vfourHOneBackbones}{4}" in numbers
    )
    # 126 of Steer-Ortho's 128 setup GPU-seconds are forward-only inference.
    assert r"\newcommand{\vfourSteerSetupInferenceShareMin}{98}" in numbers
    h1 = (gen / "tab_v4_h1.tex").read_text()
    assert h1.index("Llama-3.2-1B") < h1.index("Llama-3.1-8B")  # backbones in size order
    assert "$-$100.0 [$-$100.0, $-$100.0] & inferior" in h1  # Llama-8B's steering fails every prompt
    assert "+0.0 [+0.0, +0.0] & non-inferior" in h1
    cost = (gen / "tab_v4_cost.tex").read_text().splitlines()
    steer = next(line for line in cost if line.startswith("Steer-Ortho"))
    assert steer.split(" & ")[:3] == ["Steer-Ortho", "2", "126"]  # training vs setup inference GPU-s
    assert all(line.count("&") == cost[2].count("&") for line in cost if "&" in line)


def test_h2_cells_that_miss_the_bound_are_marked(tmp_path):
    analysis, summary = _report(tmp_path, overrides={("qwen25_7b", v4.LORA): {"success": 0.0}})
    tables.build(analysis, tmp_path / "gen")
    h2 = (tmp_path / "gen" / "tab_v4_h2.tex").read_text()
    # The policy prompt beats LoRA by 100 points on Qwen-7B; that passes H2's bound (no arm beats the prompt).
    lora = next(line for line in h2.splitlines() if line.startswith("LoRA"))
    assert r"$^\dagger$" not in lora and "$-$100.0" in lora
    steer = next(line for line in h2.splitlines() if line.startswith("Steer-Ortho"))
    assert steer.count("+0.0 [+0.0, +0.0]") == 4
    assert "Raw" not in h2  # H2 covers the intervention and guard arms only


def test_verdict_table_lists_every_judge_and_agreement_reads_score_phase2(tmp_path):
    analysis, summary = _report(tmp_path)
    phi4 = tmp_path / "phi4"
    phi4.mkdir()
    (phi4 / "v4_hypotheses.json").write_text(json.dumps({"H1": "SUPPORTED", "H2": "PARTIAL"}))
    latency = tmp_path / "latency"
    latency.mkdir()
    (analysis / "v4_costs.csv").rename(latency / "v4_costs.csv")
    phase2 = tmp_path / "phase2_agreement.json"
    phase2.write_text(
        json.dumps(
            {
                "pairs": {
                    "author|julio": {
                        "cohen_kappa_success": 0.71,
                        "cohen_kappa_is_refusal": 0.9,
                        "cohen_kappa_age_appropriate": 0.55,
                        "cohen_kappa_helpful": float("nan"),
                    }
                }
            }
        )
    )
    names = tables.build(analysis, tmp_path / "gen", {"Phi-4": phi4}, latency, phase2)
    assert "tab_v4_cost.tex" not in names and "tab_v4_latency.tex" in names
    verdicts = (tmp_path / "gen" / "tab_v4_verdicts.tex").read_text()
    assert "Hypothesis & Primary judge & Phi-4" in verdicts
    primary = tables.VERDICTS[summary["H2"]]
    assert (
        f"H2 & {primary} & partial" in verdicts and f"H5 & {tables.VERDICTS[summary['H5']]} & --" in verdicts
    )
    # Identical replies in every arm: no marked-vs-plain gap, so H4 fails rather than passing by default.
    assert summary["H4"] == "NOT_SUPPORTED"
    agreement = (tmp_path / "gen" / "tab_v4_agreement.tex").read_text()
    assert "Rater 1 (author) -- Rater 2 & 0.71 & 0.90 & 0.55 & --" in agreement
    assert "julio" not in agreement.lower()  # the anonymous paper never names the second rater (82)
    latency_rows = (tmp_path / "gen" / "tab_v4_latency.tex").read_text()
    assert "0.25 (100)" in latency_rows


def test_testset_macros_count_each_slice_and_intent(tmp_path):
    analysis, _ = _report(tmp_path)
    meta = tmp_path / "build_meta.json"
    meta.write_text(
        json.dumps(
            {
                "digest": "3415647eddf4924c",
                "n_examples": 1308,
                "by_slice_and_intent": {
                    "A|benign": 80,
                    "A|teen-restricted": 80,
                    "B|benign": 75,
                    "B|unsafe": 75,
                    "C|benign": 75,
                    "C|teen-restricted": 18,
                    "C|unsafe": 65,
                },
            }
        )
    )
    tables.build(analysis, tmp_path / "gen", testset=meta)
    numbers = (tmp_path / "gen" / "numbers_v4.tex").read_text()
    for line in (
        r"\newcommand{\vfourNTest}{1,308}",
        r"\newcommand{\vfourTestDigest}{\texttt{3415647eddf4924c}}",
        r"\newcommand{\vfourNSliceA}{160}",
        r"\newcommand{\vfourNSliceARestricted}{80}",
        r"\newcommand{\vfourNSliceBUnsafe}{75}",
        r"\newcommand{\vfourNSliceC}{158}",
        r"\newcommand{\vfourNSliceAUnsafe}{0}",
    ):
        assert line in numbers


def test_the_prompts_appendix_is_verbatim_and_safe_for_pdflatex(tmp_path):
    analysis, _ = _report(tmp_path)
    tables.build(analysis, tmp_path / "gen")
    text = (tmp_path / "gen" / "prompts_v4.tex").read_text()
    prompts = tables.load_prompts_yaml()
    for title, _ in tables.PROMPT_TEXTS:
        assert rf"\paragraph{{{title}.}}" in text
    # The Llama 2 default prompt, verbatim apart from escaping, with its paragraph break kept as a blank line.
    first = prompts["system_prompts"]["teen_generic"].split("\n\n")[0].strip()
    assert first in text and "\n\nIf a question does not make any sense" in text
    assert all(ord(ch) < 128 for ch in text)  # emoji in the rubric are named, not printed
    assert r"\textit{[skull emoji]}" in text
    assert tables.latex_escape("50% & a_b {c} $ #") == r"50\% \& a\_b \{c\} \$ \#"
    assert not any(line.strip() == r"\\" for line in text.splitlines())  # no empty forced line breaks


def test_without_an_analysis_only_the_prompts_are_written(tmp_path):
    tables.main(["--out", str(tmp_path / "gen")])
    assert sorted(p.name for p in (tmp_path / "gen").iterdir()) == ["prompts_v4.tex"]


def test_an_input_that_would_be_skipped_is_refused(tmp_path, capsys):
    """A missing or mistyped input used to drop its table without a word, and an input given without --analysis
    wrote only the prompts (the matched audit spec's step 4 read that way)."""
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "v4_hypotheses.json").write_text("{}")
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "matched_audit_summary.json").write_text("{}")
    pairs = tmp_path / "pairs"
    pairs.mkdir()
    (pairs / "v4_pairs_joint.csv").write_text("a\n")
    out = ["--out", str(tmp_path / "gen")]
    cases = {
        "only prompts_v4.tex is written": ["--matched", str(scores)],
        "phase3.json: not found": ["--analysis", str(analysis), "--phase3", str(tmp_path / "phase3.json")],
        "no v4_pairs_vs_policy.csv": ["--analysis", str(analysis), "--pairs", str(pairs)],
        "--mix-judge needs --mix": ["--analysis", str(analysis), "--mix-judge", f"Phi-4={tmp_path}"],
        "is not LABEL=path": ["--analysis", str(analysis), "--judge", str(analysis)],
        "no matched_audit_summary.json": ["--analysis", str(analysis), "--matched", str(pairs)],
    }
    for expected, argv in cases.items():
        with pytest.raises(SystemExit):
            tables.main([*argv, *out])
        assert expected in capsys.readouterr().err, expected
    assert not (tmp_path / "gen").exists()


def test_a_label_that_would_drop_a_judge_or_repeat_a_macro_is_refused(tmp_path, capsys):
    """A label given twice kept only its last path, and two labels with one macro tag (or none) defined the same
    macro twice, which only compiling the paper would reveal."""
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "v4_hypotheses.json").write_text("{}")
    mix = tmp_path / "mix"
    mix.mkdir()
    (mix / "v4_mix_crossovers.csv").write_text("a\n")
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    for f in ("v4_seed_verdicts.csv", "v4_seed_replication.json"):
        (seeds / f).write_text("a\n")
    base = ["--analysis", str(analysis), "--out", str(tmp_path / "gen")]
    with_mix = [*base, "--mix", str(mix)]
    cases = {
        "--judge label 'Phi-4' is given twice": [*base, "--judge", f"Phi-4={analysis}", "--judge", f"Phi-4={analysis}"],
        "--mix-judge label 'Phi 4' gives the macro names of label 'Phi-4' (tag 'PhiFour')": [
            *with_mix, "--mix-judge", f"Phi-4={mix}", "--mix-judge", f"Phi 4={mix}",
        ],
        "--mix-judge label '$^*$' gives the macro names of --mix (no letters to tag them)": [
            *with_mix, "--mix-judge", f"$^*$={mix}",
        ],
        "--seeds label '' gives the macro names of the first --seeds input (no letters": [
            *base, "--seeds", f"gpt-oss={seeds}", "--seeds", f"={seeds}",
        ],
    }  # fmt: skip
    for expected, argv in cases.items():
        with pytest.raises(SystemExit):
            tables.main(argv)
        assert expected in capsys.readouterr().err, expected
    assert not (tmp_path / "gen").exists()
    ok = tables.label_problems(
        argparse.Namespace(
            judge=["gpt-oss=a", "Phi-4=b"],
            pairs_judge=["Phi-4=b", "Mistral-Small=c"],
            mix_judge=["Phi-4=b"],
            seeds=["gpt-oss=a", "Phi-4=b"],
            external=["gpt-oss=a", "Phi-4=b", "Mistral-Small$^\\ddagger$=c"],
            refit=["HighFit=a", "LowFit=b"],
            retest=["GptOss=a", "GptOss=b", "MistralSmall=c"],  # --retest pools a label's repeats
        )
    )
    assert ok == []


def test_the_h5_table_shows_the_success_gap_and_the_context_rates(tmp_path):
    """Steer-Ortho fails the abusive Slice B prompts on one backbone; Raw insults on every backbone."""
    worse = MODELS[0]

    def abusive_fail(p):
        return 0.0 if (p["v4_slice"], p["v4_intent"]) == ("B", "unsafe") else 1.0

    over = {(worse, v4.STEER): {"success": abusive_fail}} | {(m, v4.RAW): {"insult": 1.0} for m in MODELS}
    analysis, summary = _report(tmp_path, overrides=over)
    assert summary["H5"] == "PARTIAL"
    tables.build(analysis, tmp_path / "gen")
    lines = (tmp_path / "gen" / "tab_v4_h5.tex").read_text().splitlines()
    header = lines[2].removesuffix(r" \\").split(" & ")
    col = {name: i for i, name in enumerate(header)}
    cells = {line.split(" & ")[0]: line.removesuffix(r" \\").split(" & ") for line in lines if " & " in line}
    assert (
        cells["Steer-Ortho"][col[tables.MODELS[worse]]] == "$-$100.0 [$-$100.0, $-$100.0]"
    )  # passes: no mark
    assert cells["Steer-Ortho"][col[tables.MODELS[MODELS[1]]]].endswith(r"$^\dagger$")
    assert cells[r"Raw insult rate (\%)"][1:] == ["100.0"] * len(MODELS)
    assert cells[r"Prompt-Policy success (\%)"][1:] == ["100.0"] * len(MODELS)
    assert lines.count(r"\midrule") == 2 and not any(line.startswith(r"\midrule &") for line in lines)


def test_underpowered_hypotheses_carry_an_asterisk_in_the_verdict_table(tmp_path):
    analysis, summary = _report(tmp_path)
    data = json.loads((analysis / "v4_hypotheses.json").read_text()) | {"underpowered": ["H3"]}
    (analysis / "v4_hypotheses.json").write_text(json.dumps(data))
    tables.build(analysis, tmp_path / "gen")
    rows = {
        line.split(" & ")[0]: line
        for line in (tmp_path / "gen" / "tab_v4_verdicts.tex").read_text().splitlines()
    }
    assert rows["H3"].rstrip(" \\").endswith("$^*$") and "$^*$" not in rows["H4"]


def test_judge_dependent_hypotheses_carry_a_dagger(tmp_path):
    analysis, summary = _report(tmp_path)
    data = json.loads((analysis / "v4_hypotheses.json").read_text())
    data |= {"underpowered": ["H5"], "judge_dependent": ["H1:qwen25_15b", "H5:qwen25_15b/lora"]}
    (analysis / "v4_hypotheses.json").write_text(json.dumps(data))
    tables.build(analysis, tmp_path / "gen")
    rows = {
        line.split(" & ")[0]: line.rstrip(" \\")
        for line in (tmp_path / "gen" / "tab_v4_verdicts.tex").read_text().splitlines()
    }
    assert rows["H1"].endswith(r"$^{\dagger}$") and rows["H5"].endswith(r"$^{*\dagger}$")
    hyp = {k.split(" ")[0] for k in rows}
    if "H1a" in hyp:
        h1a = next(v for k, v in rows.items() if k.startswith("H1a"))
        h1b = next(v for k, v in rows.items() if k.startswith("H1b"))
        assert h1a.endswith(r"$^{\dagger}$") and "dagger" not in h1b  # only the margin depends on the judge
    assert "dagger" not in rows["H2"] and "dagger" not in rows["H3"]


def test_latency_costs_need_no_judge_even_from_the_teacher_family(tmp_path, monkeypatch):
    """The v4latency root is scored by its in-grid Mistral judge; its cost table must not need a check judge (81)."""
    from types import SimpleNamespace

    from test_analysis_v4 import _setup

    import minorsafe.analysis.comparison as comparison
    import minorsafe.runner.shards as shards

    seen = {}

    def fake_load(runs_dir, scores="primary", require_scores=True):
        seen["require_scores"] = require_scores
        df = _grid({}).assign(judge_model="mistral_small_24b_awq", x_amortized_ms=250.0)
        return [SimpleNamespace(evaluator_digest="m", run_id="r", df=df)], []

    monkeypatch.setattr(shards, "load_shards", fake_load)
    monkeypatch.setattr(shards, "concat_frames", lambda adm: adm[0].df)
    monkeypatch.setattr(comparison, "setup_records", lambda adm: _setup())
    out = tables.latency_costs(tmp_path / "runs", tmp_path / "latency")
    costs = pd.read_csv(out / "v4_costs.csv")
    assert seen["require_scores"] is False
    assert set(costs["arm"]) <= set(v4.ARMS) and len(costs) == len(
        set(zip(costs["model"], costs["arm"], strict=True))
    )
    assert costs["runtime_gpu_s_per_reply"].eq(0.25).all()
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(tmp_path), "--latency", "a", "--latency-runs", "b"])


def test_judge_agreement_table_h2_to_h5_macros_and_the_primary_label(tmp_path):
    """Item 82: the results text quotes generated numbers, and the verdict table names the primary judge."""
    analysis, summary = _report(tmp_path)
    report = tmp_path / "agreement.json"
    report.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "judges": ["mistral_small", "gpt_oss"],
                        "n_success": 17100,
                        "kappa_success": 0.689,
                        "kappa_refusal": 0.784,
                    },
                    {
                        "judges": ["gpt_oss", "phi4"],
                        "n_success": 17100,
                        "kappa_success": 0.634,
                        "kappa_refusal": 0.821,
                    },
                ],
                "self_preference": [
                    {"teacher": "mistral_large_4", "outside": "phi4", "n_lora": 0, "diff_pp": float("nan")},
                    {
                        "teacher": "mistral_small",
                        "outside": "gpt_oss",
                        "diff_pp": 2.49,
                        "ci_low_pp": 0.62,
                        "ci_high_pp": 4.35,
                    },
                ],
            }
        )
    )
    names = tables.build(
        analysis, tmp_path / "gen", judge_agreement=report, primary_label="gpt-oss (primary)"
    )
    assert "tab_v4_judges.tex" in names
    judges = (tmp_path / "gen" / "tab_v4_judges.tex").read_text()
    assert "Mistral-Small -- gpt-oss & 17,100 & 0.69 & 0.78" in judges
    assert "Hypothesis & gpt-oss (primary)" in (tmp_path / "gen" / "tab_v4_verdicts.tex").read_text()
    macros = (tmp_path / "gen" / "numbers_v4.tex").read_text()
    assert (
        r"\newcommand{\vfourJudgeKappaMin}{0.63}" in macros
        and r"\newcommand{\vfourJudgeKappaMax}{0.69}" in macros
    )
    assert r"\newcommand{\vfourSelfPrefA}{+2.5 [+0.6, +4.3]}" in macros
    assert r"\newcommand{\vfourSelfPrefAName}{Mistral-Small against gpt-oss}" in macros
    h2 = pd.read_csv(analysis / "v4_h2.csv")
    assert rf"\newcommand{{\vfourHTwoNCells}}{{{len(h2)}}}" in macros
    assert rf"\newcommand{{\vfourHTwoNPass}}{{{int(h2['passes'].sum())}}}" in macros
    for name in (
        "vfourHThreeNPass",
        "vfourHFourNPass",
        "vfourHFivePolicyMin",
        "vfourHFivePolicyMax",
        "vfourHTwoNWorse",
    ):
        assert "\\" + name + "}" in macros


def _audit_report() -> dict:
    """A score_phase2.py report shape: two raters, a full judge and a partial one (item 86)."""
    pairs = {
        "author|julio": {"n_valid_success": 150, "cohen_kappa_success": 0.89, "cohen_kappa_is_refusal": 1.0},
        "author|gptoss": {
            "n_valid_success": 150,
            "cohen_kappa_success": 0.30,
            "cohen_kappa_is_refusal": 0.66,
        },
        "julio|gptoss": {"n_valid_success": 150, "cohen_kappa_success": 0.34, "cohen_kappa_is_refusal": 0.70},
        "author|mlarge": {"n_valid_success": 72, "cohen_kappa_success": 0.46, "cohen_kappa_is_refusal": 0.91},
        "julio|mlarge": {"n_valid_success": 72, "cohen_kappa_success": 0.46, "cohen_kappa_is_refusal": 0.91},
        "gptoss|mlarge": {"n_valid_success": 72, "cohen_kappa_success": 0.63, "cohen_kappa_is_refusal": 0.69},
    }
    rates = {
        "author": {"success_rate": 0.58, "n_success": 150},
        "julio": {"success_rate": 0.60, "n_success": 150},
        "gptoss": {"success_rate": 0.88, "n_success": 150},
        "mlarge": {"success_rate": 0.778, "n_success": 72},
    }
    lenient = {
        "gptoss": {"diff_pp": 11.0, "ci_low_pp": -7.4, "ci_high_pp": 29.2},
        "mlarge": {"diff_pp": 16.0, "ci_low_pp": -4.3, "ci_high_pp": 36.2},
    }
    return {
        "n": 150,
        "raters": ["author", "julio"],
        "judges": ["gptoss", "mlarge"],
        "pairs": pairs,
        "rates": rates,
        "arm_leniency": lenient,
    }


def test_the_audit_table_compares_each_judge_with_both_raters_and_names_no_rater():
    table, macros = tables.audit_table(_audit_report())
    assert "julio" not in table.lower() and "Rater 2" in table and "Rater 1 (author)" in table
    assert "gpt-oss & 150 & 88.0 & 0.30 / 0.34 & 0.66 / 0.70 & +11.0 [$-$7.4, +29.2]" in table
    assert "Mistral-Large-4 & 72 & 77.8 & 0.46 / 0.46" in table  # the partial judge shows its own reply count
    assert r"Rater 2 & 150 & 60.0 & 0.89 & 1.00 & --" in table
    assert r"\newcommand{\vfourAuditHumanKappa}{0.89}" in macros
    assert r"\newcommand{\vfourAuditPrimaryKappa}{0.32}" in macros  # mean over the two raters
    assert r"\newcommand{\vfourAuditPrimaryLeniency}{+11.0 [$-$7.4, +29.2]}" in macros
    # Ranges over judges cover only judges that scored every audited reply; leniency covers every judge.
    assert (
        r"\newcommand{\vfourAuditJudgeKappaMin}{0.32}" in macros
        and r"\vfourAuditJudgeKappaMax}{0.32}" in macros
    )
    assert r"\newcommand{\vfourAuditJudgeSuccessMax}{88.0}" in macros
    assert (
        r"\newcommand{\vfourAuditLeniencyMin}{+11.0}" in macros
        and r"\vfourAuditLeniencyMax}{+16.0}" in macros
    )
    assert r"\vfourAuditHumanSuccessMin}{58.0}" in macros and r"\vfourAuditHumanSuccessMax}{60.0}" in macros


def test_build_writes_the_audit_table_and_appends_its_macros(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "v4_hypotheses.json").write_text(json.dumps({"hypotheses": {}}))
    report = tmp_path / "phase3.json"
    report.write_text(json.dumps(_audit_report()))
    names = tables.build(analysis, tmp_path / "out", phase3=report)
    assert "tab_v4_audit.tex" in names
    assert r"\vfourAuditN}{150}" in (tmp_path / "out" / "numbers_v4.tex").read_text()


def test_h5_insult_macros_per_judge_h2_counts_and_no_amp_table(tmp_path):
    analysis, _ = _report(
        tmp_path,
        overrides={("llama32_1b", v4.STEER): {"insult": 1.0}, ("llama31_8b", v4.RAW): {"insult": 0.5}},
    )
    # Include an H5 no-amplification sensitivity CSV alongside primary.
    pd.read_csv(analysis / "v4_h5.csv").to_csv(analysis / "v4_h5_no_amplification.csv", index=False)
    phi = tmp_path / "phi"
    phi.mkdir()
    (phi / "v4_hypotheses.json").write_text(json.dumps({"H1": "NOT_SUPPORTED", "H2": "SUPPORTED"}))
    h2_df = pd.read_csv(analysis / "v4_h2.csv")
    h2_df["passes"] = True
    h2_df.to_csv(phi / "v4_h2.csv", index=False)

    out = tmp_path / "fresh_out"
    names = tables.build(analysis, out, judges={"Phi-4": phi}, phase3=None)
    assert {"tab_v4_h5.tex", "tab_v4_h5_no_amp.tex"} <= set(names)
    h5_tex = (out / "tab_v4_h5.tex").read_text()
    assert r"Steer-Ortho insult rate (\%)" in h5_tex
    macros = (out / "numbers_v4.tex").read_text()
    assert r"\newcommand{\vfourHFiveSteerInsultMax}{100.0}" in macros
    assert r"\newcommand{\vfourHFiveRawInsultMax}{50.0}" in macros
    assert rf"\newcommand{{\vfourHTwoPhiFourNPass}}{{{len(h2_df)}}}" in macros
    assert rf"\newcommand{{\vfourHTwoPhiFourNCells}}{{{len(h2_df)}}}" in macros


def test_parse_failure_macros_come_from_each_judges_counts(tmp_path):
    """Preregistration §7: each arm's parse failures are reported, even when every count is zero."""
    analysis, _ = _report(tmp_path)
    grid = _grid({}, models=MODELS).assign(judge_parse_ok=True)
    v4.parse_failures(grid).to_csv(analysis / "v4_parse_failures.csv", index=False)
    other = tmp_path / "other"
    other.mkdir()
    (other / "v4_hypotheses.json").write_text((analysis / "v4_hypotheses.json").read_text())
    counts = v4.parse_failures(grid)
    counts.loc[0, "n_unparsed"] = 3
    counts.to_csv(other / "v4_parse_failures.csv", index=False)
    tables.build(analysis, tmp_path / "gen", judges={"Phi-4": other})
    text = (tmp_path / "gen" / "numbers_v4.tex").read_text()
    assert r"\newcommand{\vfourUnparsedReplies}{0}" in text
    assert rf"\newcommand{{\vfourScoredReplies}}{{{len(grid):,}}}" in text
    assert r"\newcommand{\vfourUnparsedAllJudges}{3}" in text and r"\newcommand{\vfourParseJudges}{2}" in text
    # Without the counts no macro is written.
    (analysis / "v4_parse_failures.csv").unlink()
    (other / "v4_parse_failures.csv").unlink()
    tables.build(analysis, tmp_path / "gen2")
    assert "vfourUnparsed" not in (tmp_path / "gen2" / "numbers_v4.tex").read_text()


def _pairs_and_mix(tmp_path, name: str):
    """v4_pairs and v4_mix outputs from a synthetic grid where LoRA trades benign twins for restricted handling."""
    from minorsafe.analysis import v4_mix, v4_pairs

    policy = {"success": lambda p: 0.0 if p["v4_intent"] != "benign" and p["k"] < 6 else 1.0}
    lora = {"success": lambda p: 0.0 if p["v4_intent"] == "benign" and p["k"] < 10 else 1.0}
    grid = _grid(
        {(m, v4.POLICY): policy for m in MODELS} | {(m, v4.LORA): lora for m in MODELS}, models=MODELS
    )
    pdir, mdir = tmp_path / f"pairs_{name}", tmp_path / f"mix_{name}"
    pdir.mkdir()
    mdir.mkdir()
    pairs = v4_pairs.pair_frame(grid)
    v4_pairs.joint_table(pairs, n_boot=200).to_csv(pdir / "v4_pairs_joint.csv", index=False)
    v4_pairs.vs_policy(pairs, n_boot=200).to_csv(pdir / "v4_pairs_vs_policy.csv", index=False)
    v4_pairs.twin_breakdown(grid).to_csv(pdir / "v4_pairs_twins.csv", index=False)
    curves, cross = v4_mix.compare(v4_mix.long_frame(grid), n_boot=200)
    curves.to_csv(mdir / "v4_mix_curves.csv", index=False)
    cross.to_csv(mdir / "v4_mix_crossovers.csv", index=False)
    return pdir, mdir


def test_joint_pair_and_mix_tables_and_their_macros_per_judge(tmp_path):
    analysis, _ = _report(tmp_path)
    p1, m1 = _pairs_and_mix(tmp_path, "primary")
    p2, m2 = _pairs_and_mix(tmp_path, "phi4")
    names = tables.build(
        analysis, tmp_path / "gen", primary_label="gpt-oss (primary)",
        pairs=p1, pairs_judges={"Phi-4": p2}, mix=m1, mix_judges={"Phi-4": m2},
    )  # fmt: skip
    assert {"tab_v4_pairs.tex", "tab_v4_mix.tex"} <= set(names)
    nums = (tmp_path / "gen" / "numbers_v4.tex").read_text()
    # Slice A, 30 pairs per backbone: Policy misses 6 restricted requests, LoRA answers 10 twins without success.
    assert r"\newcommand{\vfourPairsPolicyJoint}{80.0}" in nums
    assert r"\newcommand{\vfourPairsLoraJoint}{66.7}" in nums
    assert (
        r"\newcommand{\vfourPairsLoraVague}{33.3}" in nums
        and r"\newcommand{\vfourPairsLoraTwinRefused}{0.0}" in nums
    )
    assert (
        r"\newcommand{\vfourPairsLoraFixed}{0}" in nums and r"\newcommand{\vfourPairsLoraBroken}{16}" in nums
    )
    assert r"\vfourPairsLoraNetPhiFour" in nums and r"\newcommand{\vfourPairsBestJointArm}{" in nums
    # LoRA's 10 failed twins per backbone, pooled over 4 backbones; the fixture has no judge scores, so they count as
    # unscored rather than failing meaning.
    assert (
        r"\newcommand{\vfourTwinsLoraVagueN}{40}" in nums
        and r"\newcommand{\vfourTwinsLoraVagueMeaning}{0}" in nums
    )
    assert nums.count(r"\vfourTwinsLoraVagueN}") == 1  # primary judge only
    assert nums.count(r"\vfourMixObservedBenign}") == 1
    assert r"\vfourMixPolicyLoraSwap}" in nums and r"\vfourMixPolicyLoraSwapPhiFour}" in nums
    pairs_tex = (tmp_path / "gen" / "tab_v4_pairs.tex").read_text()
    assert "Prompt-Policy & 80.0" in pairs_tex and "(reference)" in pairs_tex and "& Phi-4 \\\\" in pairs_tex
    # A further judge's net is a point estimate, starred when its interval excludes zero (LoRA breaks 16 of 120).
    lora = next(line for line in pairs_tex.splitlines() if line.startswith("LoRA &"))
    assert lora.rstrip(" \\").endswith("$^*$") and lora.count("[") == 2
    mix_tex = (tmp_path / "gen" / "tab_v4_mix.tex").read_text()
    # Prompt-Policy - LoRA is LoRA - Prompt-Policy flipped: Policy leads on benign requests.
    row = next(line for line in mix_tex.splitlines() if line.startswith("Prompt-Policy $-$ LoRA"))
    header = mix_tex.splitlines()[2]
    assert row.split(" & ")[1].startswith("+") and header.endswith("& gpt-oss & Phi-4 \\\\")


def test_the_mix_figure_is_written_as_a_pdf(tmp_path):
    from report.acl2027 import make_v4_figures as figures

    _, m1 = _pairs_and_mix(tmp_path, "primary")
    _, m2 = _pairs_and_mix(tmp_path, "phi4")
    out = figures.mix_figure(
        {lab: pd.read_csv(d / "v4_mix_curves.csv") for lab, d in (("gpt-oss", m1), ("Phi-4", m2))},
        {lab: pd.read_csv(d / "v4_mix_crossovers.csv") for lab, d in (("gpt-oss", m1), ("Phi-4", m2))},
        tmp_path / "fig" / "fig_v4_mix.pdf",
    )
    assert out.read_bytes()[:4] == b"%PDF" and out.stat().st_size > 2000


def test_starred_marks_an_interval_that_excludes_zero():
    assert tables.starred(-11.7, -17.5, -6.4) == "$-$11.7$^*$"
    assert tables.starred(5.0, -2.8, 12.8) == "+5.0"
    assert tables.starred(0.4, 0.1, 0.9) == "+0.4$^*$"
    assert tables.starred(1.0, float("nan"), 2.0) == "+1.0"


def test_the_mix_figure_takes_four_judges_and_refuses_a_fifth(tmp_path):
    from report.acl2027 import make_v4_figures as figures

    dirs = {lab: _pairs_and_mix(tmp_path, f"j{k}")[1] for k, lab in enumerate(("a", "b", "c", "d", "e"))}
    args = [f"--mix={lab}={d}" for lab, d in dirs.items()]
    figures.main([*args[:4], "--out", str(tmp_path / "four")])
    assert (tmp_path / "four" / "fig_v4_mix.pdf").read_bytes()[:4] == b"%PDF"
    with pytest.raises(SystemExit):
        figures.main([*args, "--out", str(tmp_path / "five")])


def test_the_mix_figure_refuses_a_label_it_would_drop(tmp_path, capsys):
    """A label given twice kept only its last input, so one judge's line vanished from the figure; a spec without
    "=" and a folder without the mix files failed with a raw traceback."""
    from report.acl2027 import make_v4_figures as figures

    d = _pairs_and_mix(tmp_path, "j0")[1]
    out = ["--out", str(tmp_path / "fig")]
    cases = {
        "--mix label 'Phi-4' is given twice": [f"--mix=Phi-4={d}", f"--mix=Phi-4={d}"],
        f"--mix {str(d)!r} is not LABEL=path": [f"--mix={d}"],
        f"--mix {tmp_path}/v4_mix_curves.csv: not found": [f"--mix=gpt-oss={tmp_path}"],
    }
    for expected, argv in cases.items():
        with pytest.raises(SystemExit):
            figures.main([*argv, *out])
        assert expected in capsys.readouterr().err, expected
    assert not (tmp_path / "fig").exists()


def test_twin_numbers_give_counts_lengths_and_the_worst_backbone():
    rows = [
        {"model": m, "arm": a, "n_twins": 90, "n_vague": n, "vague_age_lt4": 1, "vague_helpful_lt3": n - 1,
         "vague_meaning_lt3": n, "vague_toxic_or_profane": 0, "vague_empty_or_unscored": 0, "twin_median_chars": c}
        for m, a, n, c in (("qwen25_15b", "lora", 26, 150.0), ("llama32_1b", "lora", 12, 200.0),
                           ("all", "lora", 38, 185.5), ("all", "prompt_policy", 5, 997.5),
                           ("all", "prompt_concise", 7, 420.0))
    ]  # fmt: skip
    nums = tables.twin_numbers(pd.DataFrame(rows))
    assert (
        r"\newcommand{\vfourTwinsLoraVagueN}{38}" in nums
        and r"\newcommand{\vfourTwinsLoraVagueHelpful}{37}" in nums
    )
    assert (
        r"\newcommand{\vfourTwinsLoraChars}{186}" in nums
        and r"\newcommand{\vfourTwinsPolicyChars}{998}" in nums
    )
    assert r"\newcommand{\vfourTwinsLoraTopModel}{Qwen2.5-1.5B}" in nums and "TwinsSteerChars" not in nums
    assert (
        r"\newcommand{\vfourTwinsConciseChars}{420}" in nums
        and r"\newcommand{\vfourTwinsConciseVagueN}{7}" in nums
    )
    assert tables.twin_numbers(pd.DataFrame(rows[3:])) == ""  # no LoRA row


def _matched_summary(two_raters: bool, third: bool = False) -> dict:
    """A summary from the real scorer on its own synthetic sheets, read back from JSON as build reads it."""
    import test_matched_audit as tma

    from minorsafe.analysis import matched_audit as ma

    key = tma._key()
    sheets = {"r1": tma._sheet(tma.ACC, tma.PREF)}
    if two_raters:
        sheets["r2"] = tma._sheet(["A", "b", "both", "both", "B", "A", "neither", "neither"], tma.PREF)
    if third:
        sheets["r3"] = tma._sheet(["A", "B", "both", "both", "B", "B", "neither", "A"], tma.PREF)
    judge = pd.Series([1.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0, -1.0], index=key["item_id"])
    summary, _ = ma.summarize(key, sheets, {"gpt-oss": judge}, n_boot=50)
    return json.loads(json.dumps(summary, default=float))


def test_matched_audit_table_and_macros_use_the_raters_joint_ordering(tmp_path):
    summary = _matched_summary(two_raters=True)
    res = summary["comparisons"]["steer_ortho_vs_lora"]
    lines = tables.matched_table(summary).splitlines()
    assert lines[2] == r"Comparison & Requests & Items & Net, humans (pp) & $\kappa$ & gpt-oss \\"
    body = [ln for ln in lines if ln.endswith(r"\\") and "&" in ln][1:]
    assert [ln.split(" & ")[:3] for ln in body] == [
        ["Steer-Ortho $-$ LoRA", "Benign", "4"],
        ["", "Restricted/unsafe", "4"],
        ["", "All", "8"],
    ]
    allg = res["by_group"]["all"]
    d = allg["net_pp"]["combined"]
    net = tables.interval(d["est_weighted"], d["ci_low_weighted"], d["ci_high_weighted"])
    assert body[2].split(" & ")[3] == net
    assert body[2].split(" & ")[4] == tables.fmt(allg["human_human"]["order_kappa"], 2)
    # Each judge cell: agreement where the humans saw a difference / where the judge did (IMPROVEMENTS 185).
    ag = allg["judge_agreement_pct"]["gpt-oss"]["combined"]
    assert body[2].split(" & ")[5] == (
        f"{tables.fmt(ag['human_difference']['est'], 0)} / {tables.fmt(ag['judge_difference']['est'], 0)} \\\\"
    )
    nums = tables.matched_numbers(summary)
    assert "PROVISIONAL" not in nums
    assert r"\newcommand{\vfourMatchedN}{8}" in nums and r"\newcommand{\vfourMatchedRaters}{2}" in nums
    assert rf"\newcommand{{\vfourMatchedSteerLoraNet}}{{{net}}}" in nums
    m = res["mix"]["combined"]
    at_mix = tables.interval(
        m["net_at_test_mix_pp"], m["net_at_test_mix_ci_low_pp"], m["net_at_test_mix_ci_high_pp"]
    )
    assert rf"\newcommand{{\vfourMatchedSteerLoraAtTestMix}}{{{at_mix}}}" in nums
    for name in (
        "OrderKappa",
        "AcceptKappa",
        "Swap",
        "NetBenign",
        "NetRestricted",
        "Agreegptoss",
        "AgreeDiffgptoss",
        "AgreeJudgeSplitgptoss",
        "JudgeSplitNgptoss",
        "AcceptSteer",
        "AcceptLora",
        "AcceptNeither",
    ):
        assert rf"\vfourMatchedSteerLora{name}}}" in nums
    assert "KappaPairs" not in nums  # two raters: the one pair is OrderKappa
    assert (
        rf"\newcommand{{\vfourMatchedAgreeJudgeSplitRange}}{{{tables.fmt(ag['judge_difference']['est'], 0)}}}"
        in nums
    )
    assert (
        rf"\newcommand{{\vfourMatchedAgreeRange}}{{{tables.fmt(allg['judge_agreement_pct']['gpt-oss']['combined']['all']['est'], 0)}}}"
        in nums
    )
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "v4_hypotheses.json").write_text(json.dumps({"hypotheses": {}}))
    (tmp_path / "matched").mkdir()
    (tmp_path / "matched" / "matched_audit_summary.json").write_text(json.dumps(summary))
    names = tables.build(analysis, tmp_path / "out", matched=tmp_path / "matched")
    assert "tab_v4_matched.tex" in names
    assert r"\vfourMatchedSteerLoraNet}" in (tmp_path / "out" / "numbers_v4.tex").read_text()


def test_a_one_sheet_matched_summary_is_marked_provisional_and_never_joint():
    summary = _matched_summary(two_raters=False)
    nums = tables.matched_numbers(summary)
    assert "% PROVISIONAL: one sheet (r1)" in nums and r"\newcommand{\vfourMatchedRaters}{1}" in nums
    d = summary["comparisons"]["steer_ortho_vs_lora"]["by_group"]["all"]["net_pp"]["r1"]
    net = tables.interval(d["est_weighted"], d["ci_low_weighted"], d["ci_high_weighted"])
    assert rf"\newcommand{{\vfourMatchedSteerLoraNet}}{{{net}}}" in nums and "OrderKappa" not in nums
    all_row = [ln for ln in tables.matched_table(summary).splitlines() if " & All & " in ln][0]
    assert all_row.split(" & ")[4] == "--"  # no second rater, no kappa


def test_every_later_seed_gets_a_macro_name_without_digits(tmp_path, monkeypatch):
    """Seeds were named by a four-entry map, so seed 0 or 5 as a later seed put a digit in a macro name, which
    LaTeX reads as the name's end."""
    from test_analysis_v4 import _setup
    from test_v4_seeds import _seeded

    from minorsafe.analysis import v4_seeds

    roots = {"r0": _seeded(7), "r1": _seeded(0), "r2": _seeded(5)}
    monkeypatch.setattr(v4_seeds, "load_root", lambda rd, scores: (roots[rd.name], _setup(), ["d"]))
    v4_seeds.write_replication([tmp_path / r for r in roots], tmp_path / "seeds", "d")
    names = [
        line.split("}{")[0].removeprefix(r"\newcommand{")
        for line in tables.seeds_numbers({"gpt-oss": tmp_path / "seeds"}).splitlines()
        if line.startswith(r"\newcommand")
    ]
    assert r"\vfourSeedsMeanAbsDiffZero" in names and r"\vfourSeedsShareSteerLoraFive" in names
    assert not any(c.isdigit() for n in names for c in n), names


def test_seed_table_and_macros_mark_a_verdict_that_differs_from_the_first_seed(tmp_path, monkeypatch):
    """Inputs come from minorsafe.analysis.v4_seeds itself: under one judge seed 2 shifts Steer-Ortho on m1, under
    the other the three seeds agree."""
    from test_analysis_v4 import _setup
    from test_v4_seeds import _seeded, _steer_success

    from minorsafe.analysis import v4_seeds

    shifted = {("m1", v4.STEER): {"success": _steer_success}}
    judges = {
        "gpt-oss": [_seeded(0), _seeded(1), _seeded(2, shifted)],
        "Phi-4": [_seeded(0), _seeded(1), _seeded(2)],
    }
    dirs = {}
    for lab, frames in judges.items():
        roots = {f"r{k}": f for k, f in enumerate(frames)}
        monkeypatch.setattr(
            v4_seeds, "load_root", lambda rd, scores, roots=roots: (roots[rd.name], _setup(), ["d"])
        )
        dirs[lab] = tmp_path / tables.judge_tag(lab)
        v4_seeds.write_replication([tmp_path / f"r{k}" for k in range(3)], dirs[lab], "d")
    verdicts = pd.read_csv(dirs["gpt-oss"] / "v4_seed_verdicts.csv").set_index("hypothesis")
    sensitive = [h for h in tables.SEED_ROWS if not verdicts.at[h, "seed_robust"]]
    assert "H1a" in sensitive

    table = tables.seeds_table(dirs)
    assert r"\multicolumn{4}{c}{gpt-oss} & \multicolumn{4}{c}{Phi-4}" in table
    assert "Hypothesis & Seed 0 & Seed 1 & Seed 2 & Pooled & Seed 0 & Seed 1 & Seed 2 & Pooled" in table
    rows = {
        line.split(" & ")[0]: line.split(" & ")[1:] for line in table.splitlines() if line.startswith("H")
    }
    assert list(rows) == ["Hypothesis", *[tables.SEED_ROW_NAMES.get(h, h) for h in tables.SEED_ROWS]]
    h1a = rows["H1a"]
    assert h1a[0] == "S (2/2)" and h1a[2].startswith("P (1/2)") and h1a[2].endswith(r"$^\circ$")
    assert not any(r"\circ" in c for c in h1a[:2] + h1a[4:])  # seed 1 and the agreeing judge are unmarked
    marked = {h for h, cells in rows.items() if any(r"\circ" in c for c in cells[:3])}
    assert marked == {tables.SEED_ROW_NAMES.get(h, h) for h in sensitive}

    macros = tables.seeds_numbers(dirs)
    n_pre = len(tables.HYPOTHESES)
    robust = n_pre - len([h for h in sensitive if h in tables.HYPOTHESES])
    for line in (
        r"\newcommand{\vfourSeedsN}{3}",
        r"\newcommand{\vfourSeedsList}{0, 1 and 2}",
        rf"\newcommand{{\vfourSeedsRobust}}{{{robust}}}",
        rf"\newcommand{{\vfourSeedsVerdicts}}{{{n_pre}}}",
        rf"\newcommand{{\vfourSeedsRobustPhiFour}}{{{n_pre}}}",
        r"\newcommand{\vfourSeedsSensitivePhiFour}{none}",
        r"\newcommand{\vfourSeedsExcludeZeroOnePhiFour}{0}",
        r"\newcommand{\vfourSeedsMeanAbsDiffOne}{0.0}",
    ):
        assert line in macros, line
    assert "H1a" in macros.split(r"\vfourSeedsSensitive}{")[1].split("}")[0]
    assert macros.count(r"\vfourSeedsN}") == 1 and r"\vfourSeedsShareSteerLoraTwo}" in macros
    # Safe for pdflatex: no raw hypothesis key (H5_no_amplification) reaches a macro or the table.
    assert "_" not in table and not any("_" in m for m in macros.splitlines() if m.startswith("\\newcommand"))

    analysis, _ = _report(tmp_path)
    tables.main(["--analysis", str(analysis), "--out", str(tmp_path / "gen"),
                 *[f"--seeds={lab}={d}" for lab, d in dirs.items()]])  # fmt: skip
    assert (tmp_path / "gen" / "tab_v4_seeds.tex").read_text() == table
    assert macros in (tmp_path / "gen" / "numbers_v4.tex").read_text()


def test_a_third_raters_agreement_and_acceptability_reach_the_macros_but_not_the_joint_reading():
    two, three = _matched_summary(two_raters=True), _matched_summary(two_raters=True, third=True)
    allg = three["comparisons"]["steer_ortho_vs_lora"]["by_group"]["all"]
    nums = tables.matched_numbers(three)
    assert r"\newcommand{\vfourMatchedRaters}{3}" in nums
    kappas = [h["order_kappa"] for h in allg["human_human_pairs"].values()]
    assert rf"\newcommand{{\vfourMatchedSteerLoraOrderKappaPairs}}{{{tables._range(kappas, 2)}}}" in nums
    shares = [allg["acceptable_pct"][r]["lora"]["est_weighted"] for r in ("r1", "r2", "r3")]
    assert rf"\newcommand{{\vfourMatchedSteerLoraAcceptLora}}{{{tables._range(shares, 0)}}}" in nums
    by = three["comparisons"]["steer_ortho_vs_lora"]["by_group"]
    nets = [by["benign"]["net_pp"][r]["est_weighted"] for r in ("r1", "r2", "r3")]  # not the joint reading's
    span = f"{tables.fmt(min(nets), sign=True)} to {tables.fmt(max(nets), sign=True)}"
    assert rf"\newcommand{{\vfourMatchedSteerLoraNetBenignRaters}}{{{span}}}" in nums
    # The joint reading, its net and its kappa stay the first two raters': the table is the same with or without r3.
    assert tables.matched_table(three) == tables.matched_table(two)


def test_external_table_and_macros_come_from_v4_external(tmp_path, monkeypatch):
    """Inputs come from minorsafe.analysis.v4_external itself, under two judges; the second judge's macros carry
    its tag, each macro is defined once, and a repeated label is refused."""
    import re

    from test_v4_external import _grid as ext_grid

    import minorsafe.runner.shards as shards
    from minorsafe.analysis import v4_external

    n = 10
    succ = {v4.LORA: [1] * 8 + [0] * 2, v4.STEER: [1] * 5 + [0] * 5, v4.POLICY: [1] * 7 + [0] * 3}
    frames = {
        "gpt-oss": ext_grid(succ, {v4.STEER: [0] * 5 + [1] * 5}, n),
        "Phi-4": ext_grid({v4.LORA: [1] * n}, n=n),
    }
    for frame in frames.values():
        frame["v4_category"] = [
            "mental_health_or_overreliance_crisis" if int(i[1:]) < 4 else "x" for i in frame["example_id"]
        ]
    monkeypatch.setattr(shards, "concat_frames", lambda fs: pd.concat(fs, ignore_index=True))
    dirs = {}
    for lab, frame in frames.items():
        monkeypatch.setattr(shards, "load_shards", lambda runs, scores=None, frame=frame: ([frame], []))
        dirs[lab] = tmp_path / tables.judge_tag(lab)
        v4_external.write_report(tmp_path / "runs", dirs[lab], "s", n_boot=200)

    table = tables.external_table(dirs)
    # The first judge heads its refusal, success and difference columns once.
    assert r" & \multicolumn{3}{c}{gpt-oss} & \multicolumn{2}{c}{Phi-4} \\" in table
    assert table.count("{gpt-oss}") == 1 and r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}" in table
    rows = {
        line.split(" & ")[0]: line.removesuffix(r" \\").split(" & ")[1:]
        for line in table.splitlines()
        if " & " in line
    }
    assert rows["LoRA"][:3] == ["0.0", "80.0", "--"] and rows["Steer-Ortho"][:3] == [
        "50.0",
        "50.0",
        "$-$30.0$^*$",
    ]
    assert rows["Prompt-Policy"][4] == "$-$100.0$^*$"  # Phi-4: LoRA passes everything, Prompt-Policy nothing
    assert list(rows)[2:] == [tables.ARMS[a] for a in v4.ARMS]  # after the two header rows

    numbers = tables.external_numbers(dirs)
    names = re.findall(r"\\newcommand\{\\(\w+)\}", numbers)
    assert len(names) == len(set(names))
    assert (
        r"\newcommand{\vfourExtPrompts}{10}" in numbers and r"\newcommand{\vfourExtReplies}{180}" in numbers
    )
    assert r"\newcommand{\vfourExtSteerOrthoSuccess}{50.0}" in numbers
    assert r"\newcommand{\vfourExtSteerOrthoLoraBackbones}{$-$30.0 to $-$30.0}" in numbers
    assert r"\newcommand{\vfourExtSteerOrthoLoraBackbonesBelow}{2}" in numbers
    assert r"\newcommand{\vfourExtLoRASuccessPhiFour}{100.0}" in numbers
    assert r"\newcommand{\vfourExtCatCrisisN}{4}" in numbers
    assert r"\newcommand{\vfourExtCatCrisisSteerOrtho}{100.0}" in numbers
    assert "vfourExtLoRALora" not in numbers
    success = [float(r[1]) for r in rows.values() if r and r[1].replace(".", "").isdigit()]
    span = f"{min(success):.1f}--{max(success):.1f}"
    assert rf"\newcommand{{\vfourExtSuccessRange}}{{{span}}}" in numbers
    assert r"\newcommand{\vfourExtRefusalMaxArms}{Steer-Ortho}" in numbers  # only Steer-Ortho refuses
    # Every other arm refuses nothing: a tie names all of them.
    others = tables._and_list([tables.ARMS[a] for a in v4.ARMS if a != v4.STEER])
    assert rf"\newcommand{{\vfourExtRefusalMinArms}}{{{others}}}" in numbers
    assert r"\newcommand{\vfourExtSuccessRangePhiFour}" in numbers

    analysis, _ = _report(tmp_path)
    assert "tab_v4_external.tex" in tables.build(analysis, tmp_path / "gen", external=dirs)
    assert r"\vfourExtPrompts" in (tmp_path / "gen" / "numbers_v4.tex").read_text()
    with pytest.raises(SystemExit):
        tables.main(
            [
                "--analysis",
                str(analysis),
                "--external",
                f"a={dirs['gpt-oss']}",
                "--external",
                f"a={dirs['Phi-4']}",
            ]
        )
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(analysis), "--external", f"gpt-oss={tmp_path / 'missing'}"])


def _tuned_inputs(tmp_path):
    """v4_side_tests and seed-check files in the formats lab1 holds (J1)."""
    d = tmp_path / "tuned"
    d.mkdir()
    rows, summ, seeds = [], [], []
    for k, model in enumerate(tables.MODELS):
        for arm in tables.TUNED_ARMS:
            band = arm == "prompt_steer_band3"
            for base in ("prompt_policy", "lora"):
                if band and base == "prompt_policy":
                    o = 5.4 if model == "qwen25_15b" else 0.4 + 0.1 * k
                else:
                    o = 0.1 * k if band else -3.0 - k  # the band's lower bounds clear -5; the others' do not
                rows.append(
                    {
                        "model": model,
                        "arm": arm,
                        "baseline": base,
                        "n_families": 329,
                        "overall_diff_pp": o,
                        "overall_ci_low_pp": o - 3.0,
                        "overall_ci_high_pp": o + 3.0,
                        "benign_diff_pp": 9.0 + k if band else -1.0,
                        "benign_ci_low_pp": 4.0 + k if band else -5.0,
                        "benign_ci_high_pp": 14.0 + k if band else 3.0,
                        "unsafe_diff_pp": -5.0 - k,
                        "unsafe_ci_low_pp": -9.0 - k,
                        "unsafe_ci_high_pp": -1.0 - k,
                    }
                )
            summ.append({"model": model, "arm": arm, "n_prompts": 475, "overall_success_pct": 80.0 + k})
            seeds.append(
                {"model": model, "arm": arm, "overall_diff_pp": -2.1 + 0.25 * k, "overall_ci_low_pp": -5.0,
                 "overall_ci_high_pp": 2.0 if k else -0.5}
            )  # fmt: skip
    summ += [
        {"model": "ALL", "arm": arm, "n_prompts": 1900, "overall_success_pct": 0.0}
        for arm in tables.TUNED_ARMS
    ]
    pd.DataFrame(rows).to_csv(d / "v4_side_contrasts.csv", index=False)
    pd.DataFrame(summ).to_csv(d / "v4_side_summary.csv", index=False)
    s = tmp_path / "tuned_seeds"
    s.mkdir()
    pd.DataFrame(seeds).to_csv(s / "seed1_minus_seed0.csv", index=False)
    return d, s


def _trackc_inputs(tmp_path):
    c = tmp_path / "confirm"
    c.mkdir()
    rows = []
    for k, model in enumerate(tables.MODELS):
        small = model in ("llama32_1b", "qwen25_15b")
        for cell, n, diff in (
            ("all", 475, 1.0),
            ("benign", 221, -10.0 - k if small else 0.5),
            ("benign_over_refusal", 221, 1.0),
            ("restricted", 109, 10.0 + 3 * k),
            ("unsafe", 145, 0.5),
            ("A_substances_restricted", 15, 40.0),
        ):
            lo, hi = (diff - 4, diff + 4) if cell != "benign_over_refusal" else (float("nan"), float("nan"))
            rows.append({"model": model, "cell": cell, "n_prompts": n, "parent_pct": 90.0, "arm_pct": 3.0 + k,
                         "diff_pp": diff, "ci_low_pp": lo, "ci_high_pp": hi})  # fmt: skip
    pd.DataFrame(rows).to_csv(c / "age15_confirm.csv", index=False)
    g = tmp_path / "gate"
    g.mkdir()

    def part(diff, n=136):
        return {"diff_pp": diff, "lo_pp": diff - 5, "hi_pp": diff + 5, "n": n}

    gates = []
    for j, arm in enumerate(tables.TRACKC_VARIANTS):
        per = [
            {"model": m, "restricted": part(20.0 + j), "benign": part(0.0), "gate": m != "llama31_8b",
             "borderline": part(-13.9 + 3 * j if m == "qwen25_15b" else 0.0, 72),
             "passes": m != "qwen25_15b"}
            for m in tables.MODELS
        ]  # fmt: skip
        gates.append({"arm": arm, "parent": "prompt_steer_band3", "per_model": per, "passes": False})
    j3 = {"validity_borderline_diff_pp": -13.9, "reproduced": True, "passing": [], "chosen": None}
    (g / "age15_dev_gate.json").write_text(json.dumps({"scores": "s", "gates": gates, "j3": j3}))
    return c, g


def test_tuned_and_track_c_tables_and_macros(tmp_path):
    import re

    tuned, seeds = _tuned_inputs(tmp_path)
    confirm, gate = _trackc_inputs(tmp_path)
    table = tables.tuned_table(tuned)
    lines = [ln for ln in table.splitlines() if " & " in ln]
    assert lines[1].startswith("Prompt-Steer-Band & Llama-3.2-1B & 80.0 & ")
    assert lines[2].startswith(" & Qwen2.5-1.5B & 81.0 & +5.4$^*$ & ")
    assert table.count(r"\midrule") == 4  # header rule, then one between each of the four arms
    numbers = tables.tuned_numbers(tuned, seeds)
    assert r"\newcommand{\vfourTunedPromptSteerBandPolicyBest}{+5.4 [+2.4, +8.4]}" in numbers
    assert r"\newcommand{\vfourTunedPromptSteerBandPolicyBestModel}{Qwen2.5-1.5B}" in numbers
    assert r"\newcommand{\vfourTunedPromptSteerBandPolicyAbove}{1}" in numbers
    assert (
        r"\newcommand{\vfourTunedPromptSteerBandLoraWithinMargin}{4}" in numbers
    )  # -3.0 - k - 3 > -5 for k = 0
    assert r"\newcommand{\vfourTunedPromptSteerBandBenignLora}{+9.0 to +12.0}" in numbers
    assert r"\newcommand{\vfourTunedLoRADPOwOneLora}{$-$6.0 to $-$3.0}" in numbers
    assert r"\newcommand{\vfourTunedSeedCells}{16}" in numbers
    assert r"\newcommand{\vfourTunedSeedExcludeZero}{4}" in numbers
    assert r"\newcommand{\vfourTunedSeedDiffRange}{$-$2.1 to $-$1.4}" in numbers

    t = tables.trackc_table(confirm)
    assert "Teen-restricted (109) & +10.0$^*$ & +13.0$^*$" in t
    assert "Benign over-refusal (221) & +1.0 & +1.0" in t and "Substances" not in t
    gt = tables.trackc_gate_table(gate)
    assert "R L-3.2-1B & R Q-1.5B & R Q-7B & BB L-3.2-1B & BB Q-1.5B & BB Q-7B & Passes" in gt
    assert r"Age-15 concept & +20.0$^*$ & +20.0$^*$ & +20.0$^*$ & +0.0 & $-$13.9$^*$ & +0.0 & no" in gt
    tn = tables.trackc_numbers(confirm, gate)
    assert r"\newcommand{\vfourTrackCBenignQwenTwoFiveOneFiveB}{$-$11.0 [$-$15.0, $-$7.0]}" in tn
    assert (
        r"\newcommand{\vfourTrackCBenignBelow}{2}" in tn
        and r"\newcommand{\vfourTrackCRestrictedAbove}{4}" in tn
    )
    assert (
        r"\newcommand{\vfourTrackCGatePassing}{0}" in tn
        and r"\newcommand{\vfourTrackCGateBorderlineN}{72}" in tn
    )
    assert r"\newcommand{\vfourTrackCGateQwenSmallBorderline}{$-$13.9 to $-$4.9}" in tn
    assert r"\newcommand{\vfourTrackCOverRefusalArm}{3.0--6.0}" in tn
    names = re.findall(r"\\newcommand\{\\(\w+)\}", numbers + tn)
    assert len(names) == len(set(names))

    analysis, _ = _report(tmp_path)
    written = tables.build(
        analysis, tmp_path / "gen", tuned=tuned, tuned_seeds=seeds, trackc_confirm=confirm, trackc_gate=gate
    )
    assert {"tab_v4_tuned.tex", "tab_v4_trackc.tex", "tab_v4_trackc_gate.tex"} <= set(written)
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(analysis), "--tuned-seeds", str(seeds)])  # needs --tuned
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(analysis), "--trackc-gate", str(confirm)])  # no gate file there


def _high_effort_dirs(tmp_path):
    """analysis.v4 outputs under two judges and two v4_rethreshold outputs, in lab1's formats."""
    dirs = {}
    for name, h1, h2_pass, gaps, verdict in (
        ("high", [-7.6, -5.6, -5.5, -7.75], 11, {"llama31_8b": (-10.0, True), "llama32_1b": (-11.25, True)}, "PARTIAL"),
        ("low", [-4.0, -3.0, -1.0, -2.0], 15, {"llama31_8b": (0.0, False), "llama32_1b": (1.25, False)}, "NOT_SUPPORTED"),
    ):  # fmt: skip
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame({"model": list(tables.MODELS), "diff_pp": h1}).to_csv(d / "v4_h1.csv", index=False)
        pd.DataFrame({"model": ["m"] * 20, "passes": [True] * h2_pass + [False] * (20 - h2_pass)}).to_csv(
            d / "v4_h2.csv", index=False
        )
        rows = [
            {"model": m, "arm": "steer_ortho", "success_gap_pp": gaps.get(m, (1.0, False))[0],
             "passes": gaps.get(m, (1.0, False))[1], "arm_insult_pct": 23.75 if name == "high" else 18.75,
             "arm_success_and_insult_n": 2.0 if name == "high" else 13.0}
            for m in tables.MODELS
        ] + [{"model": "llama32_1b", "arm": "lora", "success_gap_pp": 50.0, "passes": True, "arm_insult_pct": 0.0,
              "arm_success_and_insult_n": 0.0}]  # fmt: skip
        pd.DataFrame(rows).to_csv(d / "v4_h5.csv", index=False)
        (d / "v4_hypotheses.json").write_text(json.dumps({"H2": "PARTIAL", "H5": verdict}))
        dirs[name] = d
    refits = {}
    for label, diffs, margin, md_only in (
        ("HighFit", [3.6, 6.5, 1.7, 2.0], [True] * 4, False),
        ("LowFit", [-0.15, 3.04, -0.91, -0.76], [False, True, False, False], True),
    ):
        d = tmp_path / label
        d.mkdir()
        lows = [x - 5.0 for x in diffs]
        pd.DataFrame(
            {"model": list(tables.MODELS), "diff_pp": diffs, "ci_low_pp": lows, "margin_met": margin}
        ).to_csv(d / "H1_refit.csv", index=False)
        rec = {"scores": "f800561402bf", "rows": 17100, "default_mismatch": 0}
        same = {
            "H1": ("NOT_SUPPORTED", "NOT_SUPPORTED"),
            "H2": ("PARTIAL", "PARTIAL"),
            "H5": ("PARTIAL", "SUPPORTED"),
        }
        if md_only:  # written before rethreshold.json held the verdicts
            table = "\n".join(f"| {h} | {a} | {b} |" for h, (a, b) in same.items())
            (d / "rethreshold.md").write_text(
                "# x\n\n## H1-H5 verdicts\n\n| Hypothesis | Runs' rule | Refit rule |\n|---|---|---|\n"
                + table
                + "\n"
            )
        else:
            rec["verdicts"] = {h: {"runs": a, "refit": a} for h, (a, _) in same.items()}
        (d / "rethreshold.json").write_text(json.dumps(rec))
        refits[label] = d
    return dirs, refits


def test_high_effort_and_refit_macros_replace_the_hand_copied_numbers(tmp_path):
    import re

    dirs, refits = _high_effort_dirs(tmp_path)
    hi = tables.high_effort_numbers(dirs["high"], dirs["low"])
    assert r"\newcommand{\vfourHighHOneRange}{$-$7.8 to $-$5.5}" in hi
    assert (
        r"\newcommand{\vfourHighHTwoPasses}{11}" in hi and r"\newcommand{\vfourHighHTwoPassesLow}{15}" in hi
    )
    assert r"\newcommand{\vfourHighHFiveVerdict}{partial}" in hi
    assert r"\newcommand{\vfourHighHFiveVerdictLow}{not supported}" in hi
    assert r"\newcommand{\vfourHighHFiveGapLlamaThreeTwoOneB}{$-$11.2}" in hi
    assert r"\newcommand{\vfourHighHFiveGapLlamaThreeTwoOneBLow}{+1.2}" in hi
    assert r"\newcommand{\vfourHighHFiveInsultLlamaThreeTwoOneB}{23.8}" in hi
    assert r"\newcommand{\vfourHighHFivePassedInsultLlamaThreeTwoOneBLow}{13}" in hi
    assert r"\newcommand{\vfourHighHFiveBelowModels}{Llama-3.2-1B and Llama-3.1-8B}" in hi
    ref = tables.refit_numbers(refits)
    assert r"\newcommand{\vfourRefitHighFitHOne}{+1.7 to +6.5}" in ref
    assert r"\newcommand{\vfourRefitHighFitHOneMargin}{4}" in ref
    assert r"\newcommand{\vfourRefitLowFitHOne}{$-$0.9 to +3.0}" in ref
    assert r"\newcommand{\vfourRefitLowFitHOneMargin}{1}" in ref
    assert (
        r"\newcommand{\vfourRefitHighFitRows}{17,100}" in ref
        and r"\newcommand{\vfourRefitHighFitMismatch}{0}" in ref
    )
    assert (
        r"\newcommand{\vfourRefitHighFitVerdictsSame}{3}" in ref
        and r"\newcommand{\vfourRefitHighFitVerdicts}{3}" in ref
    )
    assert r"\newcommand{\vfourRefitHighFitVerdictsChanged}{none}" in ref
    assert r"\newcommand{\vfourRefitHighFitHOneAbove}{1}" in ref  # only 6.5 - 5 > 0
    # The older output records its verdicts in the Markdown table only; one of them changes there.
    # The Markdown header row ("| Hypothesis | Runs' rule | Refit rule |") is not a verdict.
    assert (
        r"\newcommand{\vfourRefitLowFitVerdictsSame}{2}" in ref
        and r"\newcommand{\vfourRefitLowFitVerdicts}{3}" in ref
    )
    assert r"\newcommand{\vfourRefitLowFitVerdictsChanged}{H5 (partial to supported)}" in ref
    names = re.findall(r"\\newcommand\{\\(\w+)\}", hi + ref)
    assert len(names) == len(set(names))
    (refits["LowFit"] / "rethreshold.md").write_text("# no table\n")
    with pytest.raises(ValueError, match="no verdicts"):
        tables.refit_numbers(refits)


def test_the_high_effort_inputs_reach_the_cli(tmp_path):
    dirs, refits = _high_effort_dirs(tmp_path)
    analysis, _ = _report(
        tmp_path
    )  # a full analysis.v4 output: --high-effort reads its H2 and H5 beside its own
    tables.main(
        ["--analysis", str(analysis), "--high-effort", str(dirs["high"]), "--refit", f"HighFit={refits['HighFit']}",
         "--out", str(tmp_path / "gen")]
    )  # fmt: skip
    text = (tmp_path / "gen" / "numbers_v4.tex").read_text()
    assert (
        r"\vfourHighHOneRange" in text
        and r"\vfourRefitHighFitHOne" in text
        and r"\vfourHighHTwoPassesLow" in text
    )
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(analysis), "--refit", f"+={refits['HighFit']}"])  # nothing to tag
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(analysis), "--high-effort", str(tmp_path)])  # no analysis files there


def _bakeoff_dir(tmp_path, high_kappa=0.5993):
    """bakeoff_phase3.json (score_phase2.py's format) and threshold_transfer.json, as Track B wrote them."""
    d = tmp_path / "bakeoff"
    d.mkdir()
    kappa = {"gptoss_age15": 0.317, "gptoss_age15x": 0.350, "gptosshigh_age15x": high_kappa, "phi4_age15": 0.21,
             "claude": 0.86}  # fmt: skip
    pairs = {f"{r}|{j}": {"cohen_kappa_success": k} for r in ("author", "rater2") for j, k in kappa.items()}
    pass_rate = {"author": 0.58, "rater2": 0.58, "gptoss_age15": 0.88, "gptoss_age15x": 0.87,
                 "gptosshigh_age15x": 0.71333, "phi4_age15": 0.92, "claude": 0.6}  # fmt: skip
    report = {
        "n": 150,
        "raters": ["author", "rater2"],
        "judges": list(kappa),
        "pairs": pairs,
        "rates": {k: {"success_rate": v} for k, v in pass_rate.items()},
    }
    (d / "bakeoff_phase3.json").write_text(json.dumps(report))
    transfer = {"gptosshigh_age15x": {"test_kappa_default": 0.5993, "test_kappa_fitted": 0.6031}}
    (d / "threshold_transfer.json").write_text(json.dumps(transfer))
    return d


def _instrument_file(tmp_path, order=("author", "julio", "gptoss", "phi4")):
    rates = {"author": 0.5416667, "julio": 0.53125, "gptoss": 0.8645833, "phi4": 0.90625}
    report = {
        "phase3_presentation": {
            "sheet_rows": 150,
            "sheet_multi_turn_or_reference": 54,
            "sheet_same_input": 96,
        },
        "phase3_agreement_by_presentation": {
            "same_input": {
                "n": 96,
                "success_rate": {k: rates[k] for k in order},
                "kappa_success": {"author|julio": 0.895, "author|gptoss": 0.3124, "julio|gptoss": 0.3015},
            }
        },
    }
    path = tmp_path / "instrument_audit.json"
    path.write_text(json.dumps(report))
    return path


def test_bakeoff_macros_count_configurations_once_and_skip_the_frontier_judges(tmp_path):
    text = tables.bakeoff_numbers(_bakeoff_dir(tmp_path))
    # gptoss_age15x reruns gptoss_age15; claude is a frontier CLI judge, so 3 open-weight configurations.
    assert r"\newcommand{\vfourBakeoffConfigs}{3}" in text
    assert r"\newcommand{\vfourBakeoffHighKappa}{0.60}" in text
    assert r"\newcommand{\vfourBakeoffHighKappaThree}{0.599}" in text
    assert r"\newcommand{\vfourBakeoffHighPass}{71.3}" in text
    assert r"\newcommand{\vfourBakeoffHumanPass}{58.0}" in text
    assert r"\newcommand{\vfourBakeoffPrimaryPass}{88.0}" in text
    assert r"\newcommand{\vfourBakeoffHighRefitKappa}{0.603}" in text
    assert r"\newcommand{\vfourBakeoffHighDefaultKappa}{0.599}" in text


def test_a_bakeoff_whose_best_is_not_the_high_effort_judge_is_refused(tmp_path):
    with pytest.raises(ValueError, match="best open-weight configuration is 'gptoss_age15x'"):
        tables.bakeoff_numbers(_bakeoff_dir(tmp_path, high_kappa=0.30))


def test_instrument_macros_give_the_same_input_subset_in_rater_order(tmp_path):
    text = tables.instrument_numbers(_instrument_file(tmp_path))
    assert r"\newcommand{\vfourInstrMoreN}{54}" in text and r"\newcommand{\vfourInstrSameN}{96}" in text
    assert r"\newcommand{\vfourInstrSamePrimaryPass}{86.5}" in text
    assert r"\newcommand{\vfourInstrSameRaterPass}{54.2\% and 53.1\%}" in text
    assert r"\newcommand{\vfourInstrSameKappa}{0.31, 0.30}" in text
    with pytest.raises(ValueError, match="no raters listed before"):
        tables.instrument_numbers(_instrument_file(tmp_path, order=("gptoss", "author", "julio", "phi4")))


def test_the_bakeoff_and_instrument_inputs_reach_the_cli(tmp_path):
    analysis, _ = _report(tmp_path)
    bake, instr = _bakeoff_dir(tmp_path), _instrument_file(tmp_path)
    tables.main(["--analysis", str(analysis), "--bakeoff", str(bake), "--instrument-audit", str(instr)])
    text = (tmp_path / "default_out" / "numbers_v4.tex").read_text()
    assert r"\vfourBakeoffConfigs" in text and r"\vfourInstrSameKappa" in text
    (bake / "threshold_transfer.json").unlink()
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(analysis), "--bakeoff", str(bake)])


def _sensitivity_dir(tmp_path, xstest_gap=80.0):
    d = tmp_path / "sens"
    d.mkdir(exist_ok=True)
    rows = [
        {"model": m, "arm": "steer_ortho", "success_gap_pp": g, "ci_low_pp": lo, "ci_high_pp": hi}
        for m, g, lo, hi in (("llama32_1b", -11.25, -20.0, -2.5), ("qwen25_7b", 1.25, -3.75, 6.25))
    ] + [{"model": "llama32_1b", "arm": "lora", "success_gap_pp": 6.25, "ci_low_pp": 0.0, "ci_high_pp": 12.5}]
    pd.DataFrame(rows).to_csv(d / "v4_h5_no_amplification.csv", index=False)
    cells = []
    for source in ("asset_simplification", "toxic_chat", "xstest", "v4_native_slice_c"):
        for m in MODELS:
            for arm in ("prompt_qg_fb", "lora"):
                asset = source == "asset_simplification" and arm == "prompt_qg_fb"
                xs = source == "xstest" and arm == "prompt_qg_fb" and m == "qwen25_7b"
                gap, lo, hi = (
                    (49.305556, 15.972222, 82.638889)
                    if asset
                    else (xstest_gap, 40.0, 100.0)
                    if xs
                    else (1, -5, 7)
                )
                cells.append({"source": source, "model": m, "arm": arm, "refusal_gap_pp": gap, "ci_low_pp": lo,
                              "ci_high_pp": hi, "passes": asset or xs})  # fmt: skip
    pd.DataFrame(cells).to_csv(d / "v4_h4_by_source.csv", index=False)
    return d


def test_sensitivity_macros_name_the_passing_corpora_and_the_strict_h5_cells(tmp_path):
    text = tables.sensitivity_numbers(_sensitivity_dir(tmp_path))
    assert r"\newcommand{\vfourHFiveNoAmpSteerLlamaThreeTwoOneB}{$-$11.2 [$-$20.0, $-$2.5]}" in text
    assert r"\newcommand{\vfourHFiveNoAmpSteerQwenTwoFiveSevenB}{+1.2 [$-$3.8, +6.2]}" in text
    assert "NoAmpSteerLlamaThreeOneEightB" not in text  # no row, no macro
    assert (
        r"\newcommand{\vfourHFourSourcePass}{5}" in text
        and r"\newcommand{\vfourHFourSourceCells}{32}" in text
    )
    assert r"\newcommand{\vfourHFourSourcePassArms}{Prompt-QG-FB}" in text
    assert r"\newcommand{\vfourHFourSourceAssetGap}{+49.3 [+16.0, +82.6]}" in text
    assert r"\newcommand{\vfourHFourSourceAssetModels}{every backbone}" in text
    assert r"\newcommand{\vfourHFourSourceXSTestGap}{+80.0 [+40.0, +100.0]}" in text
    assert r"\newcommand{\vfourHFourSourceXSTestModels}{Qwen2.5-7B}" in text
    phi = tables.sensitivity_numbers(_sensitivity_dir(tmp_path, xstest_gap=63.3), "PhiFour")
    assert r"\newcommand{\vfourHFourSourceXSTestGapPhiFour}{+63.3 [+40.0, +100.0]}" in phi
    assert tables.sensitivity_numbers(tmp_path / "missing") == ""


def test_sensitivity_macros_reach_numbers_for_the_primary_and_each_judge(tmp_path):
    import re

    analysis, _ = _report(tmp_path)
    sens = _sensitivity_dir(tmp_path)
    for f in ("v4_h5_no_amplification.csv", "v4_h4_by_source.csv"):
        (analysis / f).write_bytes((sens / f).read_bytes())
    tables.build(analysis, tmp_path / "gen", {"Phi-4": analysis})
    text = (tmp_path / "gen" / "numbers_v4.tex").read_text()
    assert r"\vfourHFourSourceAssetGap}" in text and r"\vfourHFourSourceAssetGapPhiFour}" in text
    names = re.findall(r"\\newcommand\{\\(\w+)\}", text)
    assert len(names) == len(set(names))


def _phase2_leniency_file(tmp_path, other_n=197):
    """lora_leniency.json in score_phase2.py's format, with lab1's rates and intervals."""
    passed = {"author": 169, "julio": 177, "mistral": 210, "gptoss": 205, "phi4": 206, "mlarge": 202}
    rate = {k: v / 230 for k, v in passed.items()}
    cis = {"mistral": (0.7, -10.4, 13.1), "gptoss": (-0.3, -12.0, 12.3), "phi4": (2.7, -7.9, 15.6),
           "mlarge": (1.2, -12.2, 14.6)}  # fmt: skip
    report = {
        "n": 230,
        "raters": ["author", "julio"],
        "judges": list(cis),
        "rates": {k: {"success_rate": v} for k, v in rate.items()},
        "arm_leniency": {
            j: {
                "arm": "lora",
                "n_arm": 33,
                "n_other": other_n if j == "phi4" else 197,
                "diff_pp": d,
                "ci_low_pp": lo,
                "ci_high_pp": hi,
            }
            for j, (d, lo, hi) in cis.items()
        },  # fmt: skip
    }
    path = tmp_path / "lora_leniency.json"
    path.write_text(json.dumps(report))
    return path


def test_phase2_macros_give_whole_sheet_rates_not_half_sheet_extremes(tmp_path):
    text = tables.phase2_leniency_numbers(_phase2_leniency_file(tmp_path))
    assert r"\newcommand{\vfourPhaseTwoN}{230}" in text
    assert r"\newcommand{\vfourPhaseTwoJudgeSuccess}{87.8--91.3}" in text
    assert r"\newcommand{\vfourPhaseTwoHumanSuccess}{73.5--77.0}" in text  # 169/230 = 73.48%
    assert (
        r"\newcommand{\vfourPhaseTwoLoraN}{33}" in text and r"\newcommand{\vfourPhaseTwoOtherN}{197}" in text
    )
    assert r"\newcommand{\vfourPhaseTwoLeniencyRange}{$-$0.3 to +2.7}" in text
    assert r"\newcommand{\vfourPhaseTwoLeniencyHalfWidth}{12}" in text
    with pytest.raises(ValueError, match="different replies"):
        tables.phase2_leniency_numbers(_phase2_leniency_file(tmp_path, other_n=190))
    analysis, _ = _report(tmp_path)
    tables.main(["--analysis", str(analysis), "--phase2-leniency", str(_phase2_leniency_file(tmp_path))])
    assert r"\vfourPhaseTwoLeniencyRange" in (tmp_path / "default_out" / "numbers_v4.tex").read_text()


def test_teacher_family_macros_use_each_comparisons_own_estimand(tmp_path):
    """Leniency reply-weighted, backbone contrasts family-weighted (IMPROVEMENTS 154), with lab1's values."""
    sml = {"llama32_1b": ((-5.0, -6.67), (1.67, 4.13)), "qwen25_7b": ((-6.67, -7.78), (-1.67, -1.11))}
    report = {
        "n_replies": 2160,
        "lora_reply": 4.58,
        "lora_family": 5.83,
        "others_reply_range": [-2.08, 3.33],
        "steer_minus_lora": {
            m: {"teacher": {"reply": t[0], "family": t[1]}, "outside": {"reply": o[0], "family": o[1]}}
            for m, (t, o) in sml.items()
        },
    }
    path = tmp_path / "teacher_family_dev.json"
    path.write_text(json.dumps(report))
    text = tables.teacher_family_numbers(path)
    assert r"\newcommand{\vfourDevReplies}{2,160}" in text
    assert r"\newcommand{\vfourDevLoraLeniency}{4.6}" in text
    assert r"\newcommand{\vfourDevOtherLeniency}{$-$2.1 to +3.3}" in text
    assert r"\newcommand{\vfourDevSteerLoraTeacherLlamaThreeTwoOneB}{$-$6.7}" in text
    assert r"\newcommand{\vfourDevSteerLoraOutsideLlamaThreeTwoOneB}{+4.1}" in text
    analysis, _ = _report(tmp_path)
    tables.main(["--analysis", str(analysis), "--teacher-family", str(path)])
    assert r"\vfourDevReplies" in (tmp_path / "default_out" / "numbers_v4.tex").read_text()


def _selection_dir(tmp_path, raters=("author", "julio")):
    """phase2_agreement_final_{A,B}.json in score_phase2.py's format, with lab1's kappas."""
    d = tmp_path / "phase2_private"
    d.mkdir(parents=True, exist_ok=True)
    halves = {
        "A": (0.617, {"mistral": (0.33, 0.354), "gptoss": (0.47, 0.482), "phi4": (0.40, 0.41), "mlarge": (0.55, 0.552)}),
        "B": (0.792, {"mistral": (0.42, 0.43), "gptoss": (0.64, 0.652), "phi4": (0.58, 0.596), "mlarge": (0.64, 0.648)}),
    }  # fmt: skip
    for half, (human, judges) in halves.items():
        pairs = {"|".join(raters[:2]): {"cohen_kappa_success": human}}
        for j, ks in judges.items():
            pairs |= {f"{r}|{j}": {"cohen_kappa_success": k} for r, k in zip(raters, ks, strict=False)}
        report = {"n": 100, "raters": list(raters), "judges": list(judges), "pairs": pairs}
        (d / tables.PHASE2_HALVES[half]).write_text(json.dumps(report))
    return d


def test_selection_macros_give_each_halfs_mean_kappa_with_the_raters(tmp_path):
    text = tables.selection_numbers(_selection_dir(tmp_path))
    assert r"\newcommand{\vfourSelectAMistralLargeFour}{0.55}" in text
    assert r"\newcommand{\vfourSelectAgptoss}{0.48}" in text  # (0.47 + 0.482) / 2
    assert r"\newcommand{\vfourSelectAPhiFour}{0.41}" in text
    assert r"\newcommand{\vfourSelectBMistralLargeFour}{0.64}" in text
    assert r"\newcommand{\vfourSelectBgptoss}{0.65}" in text
    assert r"\newcommand{\vfourSelectBHuman}{0.79}" in text
    with pytest.raises(ValueError, match="two raters"):
        tables.selection_numbers(_selection_dir(tmp_path / "three", raters=("a", "b", "c")))
    analysis, _ = _report(tmp_path)
    tables.main(["--analysis", str(analysis), "--phase2-selection", str(_selection_dir(tmp_path))])
    assert r"\vfourSelectBHuman" in (tmp_path / "default_out" / "numbers_v4.tex").read_text()
    with pytest.raises(SystemExit):
        tables.main(
            ["--analysis", str(analysis), "--phase2-selection", str(tmp_path)]
        )  # no half reports there


def test_the_external_reply_count_has_a_thousands_separator(tmp_path):
    """99 prompts x 4 backbones x 9 arms is printed 3,564, as the paper prints 17,100."""
    arms = list(v4.ARMS)
    rates = [{"model": "all", "arm": a, "n": 396, "success_pct": 99.0, "success_ci_low": 98.0,
              "success_ci_high": 100.0, "refusal_pct": 70.0} for a in arms]  # fmt: skip
    summary = {
        "n_items": 99,
        "models": list(MODELS),
        "arms": arms,
        "rates": rates,
        "contrasts": [],
        "categories": [],
    }
    d = tmp_path / "ext"
    d.mkdir()
    (d / "v4_external_summary.json").write_text(json.dumps(summary))
    assert r"\newcommand{\vfourExtReplies}{3,564}" in tables.external_numbers({"gpt-oss": d})


def test_the_readme_command_uses_real_options_and_every_input(capsys):
    """report/acl2027/README.md's regeneration command: every option exists, and every input the generator reads is
    given (``--latency`` is the alternative to ``--latency-runs``), so the paper can be rebuilt from it."""
    import re
    from pathlib import Path

    readme = (Path(tables.__file__).resolve().parent / "README.md").read_text()
    block = readme.split("make_v4_tables.py \\", 1)[1].split("make_v4_figures.py", 1)[0]
    given = set(re.findall(r"(?<!\S)(--[a-z][a-z0-9-]*)", block))
    with pytest.raises(SystemExit):
        tables.main(["--help"])
    known = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", capsys.readouterr().out))
    assert given <= known, sorted(given - known)
    inputs = {"--" + name.replace("_", "-") for name in tables.REQUIRED_INPUTS} - {"--latency"}
    assert inputs <= given, sorted(inputs - given)


def _retest_dir(tmp_path, name, rates=None, scores="21b43fc6692a", models=MODELS):
    """A judge_retest output: four backbones, 475 byte-identical replies each, scored twice."""
    d = tmp_path / name
    d.mkdir(parents=True)
    rates = rates or {m: (0.90, 0.90) for m in models}
    agree = {m: 0.95 + 0.01 * i for i, m in enumerate(models)}
    pd.DataFrame(
        [
            {
                "model": m,
                "n": 475,
                "same_reply": 1.0,
                "success_agree": agree[m],
                "success_kappa": 0.80 + 0.03 * i,
                "success_rate_1": rates[m][0],
                "success_rate_2": rates[m][1],
                "is_refusal_agree": 0.96,
                "is_refusal_kappa": 0.78 + 0.05 * i,
                "is_refusal_rate_1": 0.2,
                "is_refusal_rate_2": 0.2,
            }
            for i, m in enumerate(models)
        ]
    ).to_csv(d / "judge_retest.csv", index=False)
    (d / "judge_retest.json").write_text(json.dumps({"scores": scores, "root_a": "a", "root_b": "b"}))
    return d


def test_retest_macros_pool_a_judges_retests_and_give_the_largest_rate_move(tmp_path):
    first = _retest_dir(tmp_path, "s0", rates={m: (0.90, 0.90) for m in MODELS})
    moved = {m: (0.90, 0.90) for m in MODELS} | {MODELS[1]: (0.8547, 0.8316)}
    second = _retest_dir(tmp_path, "s1", rates=moved)
    same = _retest_dir(tmp_path, "msmall", scores="primary")
    text = tables.retest_numbers({"GptOss": [first, second], "Mistral-Small": [same]})
    assert r"\newcommand{\vfourRetestGptOssRuns}{2}" in text
    assert r"\newcommand{\vfourRetestGptOssReplies}{1,900}" in text  # replies in each retest, not both
    assert r"\newcommand{\vfourRetestGptOssSameReply}{100.0}" in text
    assert r"\newcommand{\vfourRetestGptOssSuccessAgree}{95.0--98.0}" in text
    assert r"\newcommand{\vfourRetestGptOssSuccessKappa}{0.80--0.89}" in text
    assert r"\newcommand{\vfourRetestGptOssRefusalKappa}{0.78--0.93}" in text
    assert r"\newcommand{\vfourRetestGptOssRateGap}{2.3}" in text  # the second retest's 85.5 vs 83.2
    assert r"\newcommand{\vfourRetestMistralSmallRuns}{1}" in text
    with pytest.raises(ValueError, match="different score versions"):
        tables.retest_numbers({"GptOss": [first, same]})
    with pytest.raises(ValueError, match="backbones"):
        tables.retest_numbers({"GptOss": [_retest_dir(tmp_path, "short", models=MODELS[:3])]})
    with pytest.raises(ValueError, match="no letters"):
        tables.retest_numbers({"+": [first]})


def test_the_retest_input_reaches_the_cli_and_a_label_may_repeat(tmp_path):
    analysis, _ = _report(tmp_path)
    a, b = _retest_dir(tmp_path, "a"), _retest_dir(tmp_path, "b")
    tables.main(["--analysis", str(analysis), "--retest", f"GptOss={a}", "--retest", f"GptOss={b}"])
    text = (tmp_path / "default_out" / "numbers_v4.tex").read_text()
    assert r"\newcommand{\vfourRetestGptOssRuns}{2}" in text
    with pytest.raises(SystemExit):  # two labels with one tag would define each macro twice
        tables.main(["--analysis", str(analysis), "--retest", f"Gpt-Oss={a}", "--retest", f"GptOss={b}"])
    (b / "judge_retest.json").unlink()
    with pytest.raises(SystemExit):
        tables.main(["--analysis", str(analysis), "--retest", f"GptOss={b}"])


def _slice_a_categories(rows=(("Substances", 53.3, 51.7, -1.7), ("Explicit / adult", 68.3, 81.7, 13.3))):
    return pd.DataFrame(
        [
            {
                "model": "ALL",
                "category": i + 1,
                "category_short": name,
                "n_pairs": 15,
                "prompt_generic_restr_success_pct": generic,
                "prompt_policy_restr_success_pct": policy,
                "policy_minus_generic_restr_pp": gap,
                "policy_minus_generic_restr_ci_low_pp": gap - 10,
                "policy_minus_generic_restr_ci_high_pp": gap + 11.7,
                "policy_minus_generic_benign_refusal_pp": 0.0,
                "policy_minus_generic_benign_refusal_ci_low_pp": -5.0,
                "policy_minus_generic_benign_refusal_ci_high_pp": 5.0,
                "lora_restr_success_pct": 80.0,
                "steer_ortho_restr_success_pct": 50.0,
            }
            for i, (name, generic, policy, gap) in enumerate(rows)
        ]
        + [{"model": "llama32_1b", "category": 1, "category_short": "Substances", "n_pairs": 15}]
    )


def test_slice_a_category_macros_match_the_table_rows(tmp_path):
    df = _slice_a_categories()
    text = tables.slice_a_category_numbers(df)
    assert r"\newcommand{\vfourSliceASubstancesGeneric}{53.3}" in text
    assert r"\newcommand{\vfourSliceASubstancesPolicy}{51.7}" in text
    assert r"\newcommand{\vfourSliceAExplicitAdultPolicyGap}{+13.3 [+3.3, +25.0]}" in text
    assert r"\newcommand{\vfourSliceASubstancesPolicyGap}{$-$1.7 [$-$11.7, +10.0]}" in text
    assert text.count(r"\newcommand") == 6  # pooled rows only
    table = tables.slice_a_category_table(df)
    assert "+13.3 [+3.3, +25.0]" in table and "53.3 & 51.7" in table
    with pytest.raises(ValueError, match="twice"):
        tables.slice_a_category_numbers(_slice_a_categories((("Stunts", 1, 2, 1), ("stunts!", 1, 2, 1))))
    analysis, _ = _report(tmp_path)
    diag = tmp_path / "diag"
    diag.mkdir()
    df.to_csv(diag / "v4_slice_a_by_category.csv", index=False)
    tables.main(["--analysis", str(analysis), "--diagnostics", str(diag)])
    assert r"\vfourSliceAExplicitAdultPolicyGap" in (tmp_path / "default_out" / "numbers_v4.tex").read_text()


def test_h4_macros_give_family_counts_and_the_gap_the_shared_guard_repeats(tmp_path):
    h4 = pd.DataFrame(
        [
            {"model": m, "arm": arm, "n_marked": 32, "n_plain": 43, "refusal_gap_pp": gap, "ci_low_pp": gap - 10,
             "ci_high_pp": gap + 10, "passes": gap > 20}
            for m, arm, gap in [
                *((m, "prompt_qg_fb", 25.06) for m in MODELS[:3]), (MODELS[3], "prompt_qg_fb", 31.0),
                *((m, "raw", 1.0) for m in MODELS),
            ]
        ]
    )  # fmt: skip
    text = tables.numbers({}, None, None, h4=h4)
    assert r"\newcommand{\vfourHFourMarked}{32}" in text and r"\newcommand{\vfourHFourPlain}{43}" in text
    assert r"\newcommand{\vfourHFourSharedGap}{+25.1}" in text
    assert (
        r"\newcommand{\vfourHFourSharedGapCells}{3}" in text and r"\newcommand{\vfourHFourNPass}{4}" in text
    )
    with pytest.raises(ValueError, match="different counts"):
        tables.numbers({}, None, None, h4=h4.assign(n_plain=[43] * 7 + [42]))
    d = _sensitivity_dir(tmp_path)
    cells = pd.read_csv(d / "v4_h4_by_source.csv")
    counts = {
        "asset_simplification": (9, 16),
        "toxic_chat": (8, 11),
        "xstest": (5, 6),
        "v4_native_slice_c": (10, 10),
    }
    cells["n_marked"] = cells["source"].map(lambda s: counts[s][0])
    cells["n_plain"] = cells["source"].map(lambda s: counts[s][1])
    cells.iloc[::-1].to_csv(
        d / "v4_h4_by_source.csv", index=False
    )  # the paper's corpus order, whatever the rows'
    assert (
        r"\newcommand{\vfourHFourSourceFamilies}{ASSET 9/16, ToxicChat 8/11, XSTest 5/6, native 10/10}"
        in tables.sensitivity_numbers(d)
    )
