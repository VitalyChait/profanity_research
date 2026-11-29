# Number trace for `main.tex`

Most experimental numbers in the paper are macros from `generated/numbers.tex`, and every table is a generated file. `make_tables.py` defines each macro from one CSV cell, so those values need no manual check.

This file lists the numbers typed directly into `main.tex`, with their sources. All seed-dependent rows were re-checked against three seeds (`results/method_comparison_seeds_v3/analysis`) on 2026-11-29. If a seed is added, re-check every row whose source is a per-seed file.

**Judge agreement.** `tab_judge.tex` and the `Phi*` macros are recomputed from each seed's `judge_crosscheck_phi4.csv` on the primary prompts. Success on both sides uses the paper's full rule (`secondary_success`: regex refusal detector or the judge's flag). They are not taken from `judge_crosscheck_phi4.json`, which recomputes success from the judge flag alone and includes the exploratory rows (95.8–96.4%, κ 0.84–0.85 there, against 96.7–96.9%, κ 0.88–0.89 here).

Unless noted, paths are under `results/method_comparison_test_v2/`.

| Where in `main.tex` | Number | Source |
|---|---|---|
| Abstract | over-refusal "1–6%" (prompt, LoRA), "64–67%" (Enc+FB) | `analysis/comparison_table.csv` `benign_over_refusal`, seed 0 (also Table 2) |
| Abstract, §7.5, Conclusion | LoRA uses "about a third" of the prompt's runtime tokens | `comparison_table.csv` `tok_total_mean`: LoRA 114–118 vs M0b 302–332 |
| §1 | self-reminder: 67% → 19% jailbreak success | Xie et al. 2023, abstract |
| §1 | "just over half" of US teens used chatbots for schoolwork; 12% for emotional support | Pew Research Center, "How Teens Use and View AI", 2026-02-24 |
| §4 | corpus counts (3,881 / 2,120 / 1,759 / 727 / 1,395; sources; 1,398 variants; 50 held-out terms; 5,767 pairs; 5,006 of 5,078) | `results/data_card.md`, `results/data_synth_setup.json` |
| §4 | intent-audit agreement (99.8%, 89–90%, 77–90%, 79%) | `results/data_card.md` (intent audit section) |
| §5, §9 | encoder lr 3e-5, 700 texts; 18 sweep candidates on 16 dev prompts; 18 (Qwen) / 17 (Llama) within the 10% pseudo-PPL budget; layer 20 (Qwen), 4 (Llama), strength 3.0; proxy scoring (heuristic judge, `ppl_model=None`) | `analysis/comparison_setup_records.csv`; StTP `setup.json` `stages[].extra` (`swept_params`, `n_feasible`); `src/minorsafe/methods/steering/sweep.py` `_quick_dev_score` |
| §7.2 | age-appropriateness means 4.90–5.00 | `comparison_table.csv` `age_appropriate_mean` |
| §7.1 | raw-inheriting arms trail by "15–17 points" on Qwen | Table 2 (`DQwenStTP`, `DQwenEncRW`) |
| §7.3 | StTP differs from M0a on 80–89% of prompts; perplexity change +6.6% (Qwen), +19.7% (Llama); +12/−13 and +10/−5 prompts | Pairwise comparison of `responses.parquet` for M0a vs StTP; `comparison_table.csv` `ppl_delta_pct_mean` |
| §7.4 | guard contrasts "18–31" and "21–35" points; Holm p ≤ 2e−7 | `generated/tab_guard.tex` (seed 0 and pooled) |
| §7.4, §8 | encoder input AUROC 0.76 vs 0.97; flags 73% unsafe / 41% benign at threshold 0.50; Qwen3Guard blocks 96–97% unsafe, 14% benign | Guard score columns (`x_input_guard_score`, `blocked`) in the Enc+FB and QG4B+FB `responses.parquet`, seed 0 |
| §7.5 | LoRA helpfulness 4.5–4.6; LoRA perplexity +74% (Llama), +85% (Qwen) | `comparison_table.csv` `helpful_mean`, `ppl_delta_pct_mean` |
| §7.5 | Qwen3Guard "about 930–990 tokens per query" (3 seeds: 985, 927) | `generated/tab_cost.tex` (mean over seeds) |
| §7.5, App. A | 11 of 14 windows below 85% of peak clock; 88–92 °C; 2,505–2,715 MHz at batch 1 | `analysis/comparison_gpu_clocks.csv`; `results/method_comparison_latency_v2/analysis/latency_gpu_clocks.csv` |
| §7.5 | output-guarded latency 1–3.5 s; StTP hook adds 7–8% per token | `results/method_comparison_latency_v2/analysis/latency_bs1.csv` |
| §7.6 | 5–15% of prompts change verdict between seeds (3 seeds: 4.5–15.4% for M0a, M0b, LoRA, StTP on the 266 primary prompts) | pairwise `success` disagreement between seed roots, `responses.parquet` per arm |
| §7.6 | encoder threshold 0.50–0.80 across retrainings (0.50, 0.80, 0.775); Enc+FB moved up to 8 points | `artifacts/enc_modernbert_*/guard_meta.json` `threshold` in each root; `generated/tab_seeds.tex` |
| §7.6 | judge bias for LoRA per seed (`Bias*LoRASeeds`), Phi-4 pooled contrasts (`D*PooledPhi`, `FW*PromptPooledPhi`) | generated: `analysis/judge_bias_by_arm.csv` per root `gap_vs_ref`; `comparison_seed_replication_secondary_judge.csv` |
| §7.6, App. D | capability changes ≤ 11 points; a third of Llama MMLU answers name no option; 14 of 100 GSM8K items blocked | `analysis/comparison_capability_contrasts.csv` (`no_answer`, `blocked`) |
| §8 | raw Qwen refuses "a third" of benign prompts | Table 2 (`RefusedQwenRaw` = 33.8) |
| §8 | LoRA setup 19–33 GPU-seconds | `generated/tab_cost.tex` |
| §9 | Llama StTP test perplexity +19.7% vs 10% sweep budget | `comparison_table.csv` `ppl_delta_pct_mean`; `sweep.py` `max_ppl_delta_pct=10.0` |
| App. B | Enc+MLM perplexity +11% (Llama), +48% (Qwen) | `results/method_comparison_ext_v2/analysis/comparison_table.csv` `ppl_delta_pct_mean` |
