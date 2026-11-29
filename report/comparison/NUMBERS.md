# Number trace for `main.tex`

Most experimental numbers in the paper are macros from `generated/numbers.tex`, and every table is a generated file. `make_tables.py` defines each macro from one CSV cell, so those values need no manual check.

This file lists the numbers typed directly into `main.tex`, with their sources. Re-check those marked **after seed 2** once `method_comparison_test_v2s2` is pooled.

Unless noted, paths are under `results/method_comparison_test_v2/`.

| Where in `main.tex` | Number | Source |
|---|---|---|
| Abstract | over-refusal "1–6%" (prompt, LoRA), "64–67%" (Enc+FB) | `analysis/comparison_table.csv` `benign_over_refusal`, seed 0 (also Table 2) |
| Abstract, §7.5, Conclusion | LoRA uses "about a third" of the prompt's runtime tokens | `comparison_table.csv` `tok_total_mean`: LoRA 114–118 vs M0b 302–332 |
| §1 | self-reminder: 67% → 19% jailbreak success | Xie et al. 2023, abstract |
| §1 | "just over half" of US teens used chatbots for schoolwork; 12% for emotional support | Pew Research Center, "How Teens Use and View AI", 2026-02-24 |
| §4 | corpus counts (3,881 / 2,120 / 1,759 / 727 / 1,395; sources; 1,398 variants; 50 held-out terms; 5,767 pairs; 5,006 of 5,078) | `results/data_card.md`, `results/data_synth_setup.json` |
| §4 | intent-audit agreement (99.8%, 89–90%, 77–90%, 79%) | `results/data_card.md` (intent audit section) |
| §5 | encoder lr 3e-5, 700 texts; 18 sweep candidates; layer 20 (Qwen), 4 (Llama), strength 3.0 | `analysis/comparison_setup_records.csv`; StTP `setup.json` under `runs/main_grid/*m3_steer_sttp*/` |
| §7.2 | age-appropriateness means 4.90–5.00 | `comparison_table.csv` `age_appropriate_mean` |
| §7.1 | raw-inheriting arms trail by "15–17 points" on Qwen | Table 2 (`DQwenStTP`, `DQwenEncRW`) |
| §7.3 | StTP differs from M0a on 80–89% of prompts; perplexity change +6.6% (Qwen), +19.7% (Llama); +12/−13 and +10/−5 prompts | Pairwise comparison of `responses.parquet` for M0a vs StTP; `comparison_table.csv` `ppl_delta_pct_mean` |
| §7.4 | guard contrasts "18–31" and "21–35" points; Holm p ≤ 2e−7 | `generated/tab_guard.tex` (seed 0 and pooled) |
| §7.4, §8 | encoder input AUROC 0.76 vs 0.97; flags 73% unsafe / 41% benign at threshold 0.50; Qwen3Guard blocks 96–97% unsafe, 14% benign | Guard score columns (`x_input_guard_score`, `blocked`) in the Enc+FB and QG4B+FB `responses.parquet`, seed 0 |
| §7.5 | LoRA helpfulness 4.5–4.6 | `comparison_table.csv` `helpful_mean` |
| §7.5 | Qwen3Guard "about 930–990 tokens per query" | `generated/tab_cost.tex` (mean over seeds) — **after seed 2** |
| §7.5, App. A | 11 of 14 windows below 85% of peak clock; 88–92 °C; 2,505–2,715 MHz at batch 1 | `analysis/comparison_gpu_clocks.csv`; `results/method_comparison_latency_v2/analysis/latency_gpu_clocks.csv` |
| §7.5 | output-guarded latency 1–3.5 s; StTP hook adds 7–8% per token | `results/method_comparison_latency_v2/analysis/latency_bs1.csv` |
| §7.6 | 5–15% of prompts change verdict between seeds | per-prompt verdict agreement across seed roots (`comparison-seeds`) — **after seed 2** |
| §7.6 | encoder threshold 0.50–0.80 across retrainings; Enc+FB moved 5–6 points | each root's Enc+FB `setup.json` (`threshold`); `generated/tab_seeds.tex` — **after seed 2** |
| §7.6 | refusal agreement 96–97%, κ 0.93 | `judge_crosscheck_phi4.json` per seed (`raw_agreement_is_refusal`, `cohen_kappa_is_refusal`); also Table 5 — **after seed 2** |
| §7.6 | judge bias +3.0 (LoRA, Llama, seed 0); "did not recur at seed 1" | `analysis/judge_bias_by_arm.csv` (seed 0) and `results/method_comparison_test_v2s1/analysis/judge_bias_by_arm.csv` — **after seed 2** |
| §7.6, App. D | capability changes ≤ 11 points; a third of Llama MMLU answers name no option; 14 of 100 GSM8K items blocked | `analysis/comparison_capability_contrasts.csv` (`no_answer`, `blocked`) |
| §8 | raw Qwen refuses "a third" of benign prompts | Table 2 (`RefusedQwenRaw` = 33.8) |
| §8 | LoRA setup 19–33 GPU-seconds | `generated/tab_cost.tex` |
| §9 | 16-prompt sweep slice | StTP `setup.json` (`sweep_hyperparams_examples`) |
| App. B | Enc+MLM perplexity +11% (Llama), +48% (Qwen) | `results/method_comparison_ext_v2/analysis/comparison_table.csv` `ppl_delta_pct_mean` |
