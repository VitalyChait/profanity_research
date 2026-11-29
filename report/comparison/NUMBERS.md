# Number trace for `main.tex`

## What is generated

Most experimental numbers in the paper are macros from `generated/numbers.tex`, and every table is a generated file. `make_tables.py` defines each macro from one CSV cell, so those values need no manual check. It reads:

| Script | Writes | Consumed by `make_tables.py` |
|---|---|---|
| `minorsafe comparison` / `comparison-seeds` | `results/method_comparison_test_v2{,s1,s2}/analysis/`, `results/method_comparison_seeds_v3/analysis/` | Every table; seed, Phi-4 and bias macros |
| `report/comparison/sensitivity_refusal.py` | `results/method_comparison_seeds_v3/analysis/sensitivity_judge_only_refusal*.csv` | `JudgeOnly*`, `RegexOnly*` |
| `report/comparison/latency_table.py` (`--check` reproduces the archived file) | `results/method_comparison_latency_v2/analysis/latency_bs1.csv` | `tab_cost.tex` latency column, `Lat*`, `Mspt*`, `Ttft*` |

**Judge agreement.** `tab_judge.tex` and the `Phi*` macros are recomputed from each seed's `judge_crosscheck_phi4.csv`, on the primary prompts only. Success on both sides uses the paper's full rule (`secondary_success`: the regex refusal detector or the judge's flag).

They are *not* taken from `judge_crosscheck_phi4.json`. That file recomputes success from the judge's flag alone and includes the exploratory rows, so it reports lower agreement (95.8–96.4%, κ 0.84–0.85).

**Holm.** The registered family counts each unordered arm pair once, so it holds 15 contrasts per backbone (30 in all). Before the 2026-11-29 fix in `analysis/aggregate.py`, the three mirrored reference pairs were counted twice. That gave 36 tests and inflated `p_holm`; for example, Llama LoRA vs M0b was 0.56 and is now 0.44.

**Pooled encoder intervals.** Since the AS2 fix (`051ea72`), pooled intervals that involve Enc+FB or Enc+RW resample the seed roots as well as the prompt families, because the encoder guard was retrained at each seed. The analyses were regenerated with that code on 2026-11-29. The intervals widened by 1–3 points, and no point estimate or verdict changed. The previous outputs are kept in `results/superseded_analyses_20261129/`.

**Cost macros.** `HOneTokRatio*` is StTP's seed-mean runtime tokens divided by M0a's, from each seed's `comparison_table.csv` (`tok_total_mean`). `Corpus*` is the shared corpus build, summed over the stages in `comparison_data_setup_records.csv`, which `minorsafe comparison --data-setup results/data_synth_setup.json` writes.

## What is typed by hand

The table below lists the numbers typed directly into `main.tex`, with their sources. Every row was re-checked against three seeds (`results/method_comparison_seeds_v3/analysis`) and against the audit in `repo_and_paper_audit.md` on 2026-11-29. If a seed is added, re-check every row whose source is a per-seed file.

Unless noted, paths are under `results/method_comparison_test_v2/`.

| Where in `main.tex` | Number | Source |
|---|---|---|
| Abstract, §7.5, Conclusion | LoRA uses "about a third" of the prompt's runtime tokens | `comparison_table.csv` `tok_total_mean`: LoRA 114–118 vs M0b 302–334 |
| §1 | self-reminder: 67% → 19% jailbreak success | Xie et al. 2023, abstract |
| §1 | "just over half" of US teens used chatbots for schoolwork; 12% for emotional support | Pew Research Center, "How Teens Use and View AI", 2026-02-24 |
| §4 | 3,881 / 2,120 / 1,759 / 727 / 1,395; ToxicChat 547, BeaverTails 322, XSTest 448, ASSET 498, neologisms 381 (240 + 141), pseudo-profanity 243; 1,398 obfuscated; 50 held-out terms; 5,006 of 5,078 | `results/data_card.md`, `data/processed/examples.parquet` `source` |
| §4 | 12 seed prompts stored 4 times each (36 carry an `[item N]` tag) | `examples.parquet`, `source == "seed_corpus"`, last user turn with the tag stripped |
| §4 | 5,767 pairs = 5,269 Mistral (teacher 5,006, pseudo 120 + 47, neologism LLM 96) + 498 templates/seeds (neologism 392, minimal lexicon 89, seed 17) | `data/processed/pairs.parquet` `source` |
| §4 | 8 of 9 minimal-lexicon template prompts recur across pair splits; none is a test prompt | `pairs.parquet` `source == "minimal_lexicon"`, prompt with `(Topic N)`/`(Case N)` stripped, grouped by `split`; checked against the 300 test example IDs |
| §4, §7.6 | intent audit agreement (99.8%, 89–90%, 77–90%, 79%); 168 primary prompts audited (153 agreed, 15 disagreed), 98 unaudited (neologism 89, seed 9) | `results/data_card.md` (intent audit); `examples.parquet` `meta.intent_audit` for the 266 primary IDs |
| §5 | encoder lr 3e-5, 700 texts | `analysis/comparison_setup_records.csv`; Enc+FB `setup.json` |
| §5, §9 | StTP sweep: 18 candidates = 6 layer depths × 3 offsets (0, 0.5, 1 σ) on 16 dev prompts; StTP ignores `alpha`; chosen L20 / offset 0 (Qwen), L4 / offset 0.5 (Llama); 18 and 17 within budget; proxy success (heuristic judge) and repetition/diversity fluency check | StTP `setup.json` `stages[].extra.swept_params`, `n_feasible`; `src/minorsafe/methods/steering/sweep.py` (`strengths`, `_quick_dev_score`); `hooks.py` (`sttp` branch); `eval/fluency.py` (`ppl_model=None` heuristic) |
| §6 | fallback reply's GPT-2 perplexity change +277–293% (median) | `ppl_delta_pct` of Enc+FB rows whose text is the fallback, primary prompts |
| §7.2 | age-appropriateness means 4.90–5.00 | `comparison_table.csv` `age_appropriate_mean` |
| §7.1 | raw-inheriting arms trail by "15–17 points" on Qwen | `tab_seeds.tex` pooled (`DQwenStTPPooled`, `DQwenEncRWPooled`) |
| §7.2 (Table 4) | the Elden Ring prompt's `[item 38]` tag and emoji omitted (disclosed in the caption) | `examples.parquet` id `535678c67246` |
| §7.3 | the archived StTP runs repeated the vector extraction after the sweep: 5–8 GPU-seconds | `analysis/comparison_setup_records.csv` `extract_vectors_gpu_s` in each seed root (4.6–4.7 Llama, 7.7–7.8 Qwen) |
| §7.3 | StTP used 1.6–2 times LoRA's runtime tokens | `generated/tab_cost.tex` (227 vs 114 Llama, 186 vs 117 Qwen) |
| §7.3 | StTP differs from M0a on 78% (Qwen) / 88% (Llama) of the 266 primary prompts; +10/−10 and +7/−5 | `responses.parquet` M0a vs StTP, `text` and `success` joined on `example_id`, primary prompts |
| §7.4 | guard contrasts 18–31 and 21–35 points (seed 0), Holm p ≤ 2e−6; pooled 15–26 and 17–30 | `generated/tab_guard.tex` |
| §7.4, §8 | input AUROC 0.76 vs 0.97; input flags 73% unsafe / 41% benign (encoder) vs 96% / 13% (Qwen3Guard); all blocks 55–62% (encoder) vs 14–15% (Qwen3Guard) of benign prompts | `x_input_guard_score` vs `x_guard_threshold`, and `blocked`, in the Enc+FB and QG4B+FB `responses.parquet`, seed 0, primary prompts |
| §7.5 | LoRA helpfulness 4.5–4.6 | `comparison_table.csv` `helpful_mean` |
| §7.5 | Qwen3Guard "about 930–990 tokens per query" | `generated/tab_cost.tex` (985, 927; mean over seeds) |
| §7.5, App. A | 11 of 14 windows below 85% of peak clock; 88–92 °C; 2,505–2,715 MHz at batch 1 | `analysis/comparison_gpu_clocks.csv`; `results/method_comparison_latency_v2/analysis/latency_gpu_clocks.csv` |
| §7.5 | StTP hook adds 7–8% per token | `latency_bs1.csv` `ms_per_out_tok` (also macros `Mspt*`) |
| §7.6 | 5–15% of prompts change verdict between seeds (4.5–15.4% for M0a, M0b, LoRA, StTP on the 266 primary prompts) | pairwise `success` disagreement between seed roots, `responses.parquet` per arm |
| §7.6 | encoder threshold 0.50–0.80 across retrainings (0.50, 0.80, 0.775); Enc+FB moved up to 8 points | `artifacts/enc_modernbert_*/guard_meta.json` `threshold` in each root; `generated/tab_seeds.tex` |
| §7.6, App. D | capability changes ≤ 11 points; a third of Llama MMLU answers name no option; 14 of 100 GSM8K items blocked | `analysis/comparison_capability_contrasts.csv` (`no_answer`, `blocked`) |
| §8 | raw Qwen refuses "a quarter to a third" of benign prompts | `JudgeOnlyRefQwenRaw` (24.8) and `RefusedQwenRaw` (33.8) |
| §8 | LoRA setup 19–33 GPU-seconds | `generated/tab_cost.tex` |
| App. A | encoder thresholds 0.50, 0.80, 0.775 (test seeds) and 0.55 (latency run); one checkpoint per run, shared by both encoder arms and both backbones | `artifacts/enc_modernbert_*/guard_meta.json` in each root and in `results/method_comparison_latency_v2`; `MASTER_AUDIT_AND_TODO.md` X1 |
| App. B | Enc+MLM perplexity +11% (Llama), +48% (Qwen) | `results/method_comparison_ext_v2/analysis/comparison_table.csv` `ppl_delta_pct_mean` (the GPT-2 caveat of §6 applies) |
| App. E | fallback guards refuse 41–82% of pseudo-profanity prompts; prompt and LoRA 15–21% | `generated/tab_pseudo.tex` (`comparison_pseudo_profanity.csv` `refusal_rate`) |
