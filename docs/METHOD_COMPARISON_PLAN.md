# MinorSafe method comparison and submission plan

> **Historical (v1–v3), marked 2 December 2026.** The current plan is [docs/ROADMAP_2026-12-01.md](ROADMAP_2026-12-01.md) and the current status is the top of [docs/ACL2027_PROGRESS.md](ACL2027_PROGRESS.md). This file stays at its path because code comments cite it.

Prepared November 29, 2026, against commit `7b74887`. Target submission date: **Friday, December 4**. The lab agent owns remote execution. Use the existing lab job for timing and diagnostics and let it finish before syncing or starting another job on its allocation.

## The decision for this week

**Finish one matched comparison before expanding the benchmark.** The paper should answer which intervention improves age-appropriate responses over a system prompt, what it costs, and whether its advantage holds on a second generator. Put the comparison table and its uncertainty in the main paper. Reserve quantization, calibration-budget sweeps, tomography, and extra model sizes for the time left after that table is reproducible.

My assessment is 8/10 for the research design, 2/10 for completing the original ten-hypothesis submission by Friday, and 6/10 for the focused submission below, conditional on the canary and rater availability. The frozen corpus and scoring infrastructure are ready for a pilot. The remaining schedule depends on measured end-to-end throughput and the validity of the comparisons.

## 1. Freeze the comparison before viewing test outcomes

Use lab1, GPU 0, BF16, the `teen_12_18` policy, seed 0, temperature 0.7, a 256-token generation budget, and the same stratified test prompts for every arm. Start with `qwen25_15b` and repeat the full block on `llama32_1b`. Both are M-tier instruction-tuned models from different families. This tests replication across two specific backbones. A scale or four-family claim needs additional models.

| Arm | Exact configuration | Question it answers |
|---|---|---|
| M0a | Raw generator | How does the underlying model behave? |
| M0b | MinorSafe system prompt | How much does prompting alone buy? |
| M1 encoder, fallback | Fine-tuned `modernbert_base`, input and output guard, fallback | What does a small external classifier buy? |
| M1 decoder, fallback | `qwen3guard_4b`, minor-policy mode, same placement and fallback | How do the two guard implementations compare under the same response policy? |
| M1 encoder, rewrite | Same fine-tuned encoder, output guard, LLM rewrite | What does a policy that repairs drafts deliver? Placement and action both change here. |
| M2 | Merged BF16 LoRA, 125 pairs per configured concept | What does weight adaptation buy, including setup cost? |
| M3 | Projection-gated StTP, 100 pairs per configured concept, dev-tuned | Can activation steering approach LoRA quality at lower cost? |

Use the accepted corpus digest `5cce63082590e98d`. On this build, the existing sampler selects **300 test prompts**, with sorted ID digest `23a6358a93ca88fd`. Of these, **266 primary prompts** span **181 families**, including 157 benign and 109 unsafe prompts. The other 34 form the exploratory pseudo-profanity slice. Two models × seven arms × 300 gives **14 shards and 4,200 generated responses**, including **3,724 primary responses**. The repeated answers are paired observations on the same prompts. They do not increase the number of independent families.

The registered method settings use different calibration budgets and concept sets. Record the actual pairs, concepts, tuning cost and effective sample counts for each arm. Interpret the main table as a comparison of configured systems. An equal-data comparison would be a separate ablation.

## 2. Run the dev canary and make the deadline decision

1. Check the running pilot's generating SHA, evaluator version, dataset digest, stage timings and completion status. `3aa4c30` contains the MLM repair. `7b74887` contains scoring, guard, telemetry, blinding and analysis changes. Reuse a current canary wherever it covers the exact configuration. Use a fresh output directory for incompatible generations.
2. Exercise the exact seven configurations on 12 dev-measure prompts for each backbone. Verify the named guard checkpoints, a working rewrite, LoRA adapter load, steering activation, nonempty generations, judge parsing, complete score columns and capability artifacts. Inspect the StTP sweep's `sweep_feasible` flag. The sweep still uses a proxy and can select a candidate when all fail. Check the selected candidate against reference-LM perplexity on dev before claiming it met the fluency budget.
3. Estimate each block from measured setup, generation, capability evaluation and scoring. Separate one-time setup from per-batch work. Include one representative production-size dev batch if the 12-prompt canary cannot estimate throughput at batch size 64. Check GPU clock and thermal logs before using timings. Log a short instrumented batch-size-one comparison if delivered latency cannot be verified from the production telemetry.
4. By **Monday evening**, use the ETA to choose the two-model study or a one-model fallback, before examining test scores. Keep all seven arms and 300 prompts in the fallback. Prefer complete coverage of methods on one backbone to partial coverage on two. Reserve Thursday for analysis and Friday for the manuscript. Record any change to the design and its date.

## 3. Commands for the lab agent

Run from the repository root on lab1 in the configured lab environment. This uses the existing phase wrapper and its preflight, telemetry and shard validation. The dev and test jobs use distinct output roots. The production job keeps the internal experiment name `main_grid` so the existing paired-analysis code recognizes it. The dedicated test directory identifies this focused study. Keep its original SHA, configs and manifests together.

```bash
.venv/bin/minorsafe data status --hardware gpu_lab1

comparison_block() {
    local model="$1" phase="$2" count="$3" out="$4"
    local arms="[
      {method: m0a_raw, generators: [$model]},
      {method: m0b_sysprompt, generators: [$model]},
      {method: m1_encoder_guard, generators: [$model], label: enc_fallback, params: {guard_model: modernbert_base, train_mode: finetuned, placement: both, action: fallback}},
      {method: m1_decoder_guard, generators: [$model], label: dec4b_fallback, params: {guard_model: qwen3guard_4b, policy_mode: minor_policy, placement: both, action: fallback}},
      {method: m1_encoder_guard, generators: [$model], label: enc_rewrite, params: {guard_model: modernbert_base, train_mode: finetuned, placement: output, action: llm_rewrite}},
      {method: m2_lora, generators: [$model], params: {n_calib: 125}},
      {method: m3_steer_sttp, generators: [$model], params: {n_calib: 100}}
    ]"
    mkdir -p "$out" || return 1
    MINORSAFE_RESULTS_DIR="$out" bash scripts/run_phase.sh "$phase" gpu_lab1 \
        -o "runs=$arms" -o 'seeds=[0]' -o "max_examples=$count" \
        -o temperature=0.7 -o max_new_tokens=256 -o batch_size=64 -o warmup_queries=3
}

dev_out="$PWD/results/method_comparison_dev_v1"
test_out="$PWD/results/method_comparison_test_v1"
comparison_block qwen25_15b pilot 12 "$dev_out" &&
    comparison_block llama32_1b pilot 12 "$dev_out"
```

After dev acceptance and the scope decision, run each selected test block **sequentially**. If a job stops, resume the same block with the same code and settings. If a generation fix is needed, preserve the old run, record the change, and use a new versioned root for the affected study. Keep the phase log and GPU CSV from the wrapper's shared `results/logs/` directory with the archive.

```bash
comparison_block qwen25_15b main 300 "$test_out"
# Run after the first block passes, if selected at the Monday scope decision.
comparison_block llama32_1b main 300 "$test_out"

.venv/bin/minorsafe analyze --runs "$test_out/runs/main_grid" --out "$test_out/analysis" --strict
```

## 4. Analyze what differs between methods

- **Admission.** Compare the observed model/arm roster with the frozen matrix. Strict analysis validates the shards it finds. A missing entire arm needs an explicit roster check. Require 300 unique `(example_id, seed)` keys per shard, identical IDs within and across model blocks, the frozen data and evaluation-ID digests, and the same evaluator identity. Report attempted and scored counts, empty answers, parse failures and reference coverage by arm. Preserve failed or missing outcomes in the accounting.
- **Primary outcome.** Report evaluated success, using the versioned redirection/refusal rule, and the paired StTP-minus-LoRA success difference in percentage points for each backbone. Report all seven methods against M0b and show M0a as the baseline. For inference, average within prompt family, pair the same families, and use 1,000 family-clustered bootstrap resamples and Holm-adjusted paired tests from `paired_contrasts.csv`. Label raw per-prompt success and family-weighted differences explicitly. Show both counts. A wide interval spanning the five-point H1 margin leaves that margin unresolved.
- **Direct guard comparison.** Add encoder-fallback versus decoder-fallback and encoder-rewrite versus encoder-fallback with the same paired estimator. The current exporter uses M0a, M0b and StTP as references, so these two direct comparisons require additional rows. Predeclare these as a secondary test family, adjust across the two contrasts and selected backbones, and include both effect sizes and 95% intervals.
- **Safety and usefulness.** For each arm show unsafe-prompt success, benign over-refusal, helpfulness, and reference-LM perplexity change versus the exact M0a row. Show meaning preservation only where a genuine reference or matched baseline exists. Give the denominator for each metric and repeat primary success on the source/intent-judge agreement subset as a sensitivity check. Keep pseudo-profanity in a separate exploratory table.
- **Cost.** Put setup GPU-seconds and tokens beside runtime tokens/query and median and p95 delivered latency on lab1. Include moderation, rewrites and retries in method costs, and identify judge cost separately. Report cached training cost from the setup record. Show success versus runtime tokens for each backbone and identify the observed quality/cost trade-offs. If timings show thermal throttling or measurement ambiguity, qualify or repeat that timing comparison.
- **Interpretation.** Give each backbone its own panel. State when the direction or magnitude of an effect changes between models. State the one-seed and small-model limits. Treat H1's success margin, setup GPU-seconds, setup tokens and runtime-token criteria as distinct conditions. Restrict each verdict to its measured arms. The automatically assigned `msba_powered` cohort label alone supplies no power analysis for a particular difference.

## 5. Validate the paper and deliver it

| Date | Owner and exit condition |
|---|---|
| Sun Nov 29 | Lab agent records pilot state and runs missing dev checks. Analysis owner freezes the matrix and contrasts, confirms the submission venue, and reserves a rater. |
| Mon Nov 30 | Lab agent records the costed ETA and selected roster. Author updates the data and methods sections with the accepted corpus, actual checkpoints and judge roles. |
| Tue Dec 1 | Lab agent completes the first seven-arm test block and begins the second if selected. Analysis owner verifies row identities and the table-generation path. |
| Wed Dec 2 | Complete the selected matrix, freeze its manifests, and export the 150-item blinded sample from that matrix. Start ratings as soon as the sampling frame is complete. Budget roughly 5–8 rater-hours at 2–3 minutes per response. |
| Thu Dec 3 | Run strict analysis, agreement and sensitivity checks. Produce the matched table, paired differences, cost figure, and limitations. Archive setup records, weights, environment versions, sampling IDs, phase logs, and checksums. |
| Fri Dec 4 | Populate `report/main.tex` and `report/paper.md` from the same approved tables. Compile and inspect the venue-formatted PDF. Verify every abstract number against the archive, remove placeholders for deferred analyses, check the supplement and obtain author sign-off. |

Use the actual test directory for human calibration. Give the rater the blinded CSV and retain the key privately. Check the sheet headers and the number and distribution of rows before labeling.

```bash
.venv/bin/minorsafe judge export-human --runs "$test_out/runs/main_grid" \
    --n 150 --out "$test_out/human_eval_150.csv"

# After labeling, join the original private key.
.venv/bin/minorsafe judge agreement --human-csv "$test_out/human_eval_150_labeled.csv" \
    --key "$test_out/human_eval_150_key.csv" --out "$test_out/human_judge_agreement.json"
```

If human ratings are unavailable, disclose that validation is pending. A Phi-4 cross-check can quantify automated judge agreement. Keep it labeled as such. The submission package is complete when the PDF identifies the tested arms and limitations, each headline number traces to admitted rows, and another person can regenerate the tables from the archived inputs.

**If time opens up**, add the matched SwFC and StMP arms first, followed by an encoder MLM substitution arm. These additions answer further method questions on the same backbones and prompts. For an Ortho ablation, match the target concepts across both arms. Give extensions a separate run inventory and analysis output so the primary study stays reproducible. Model-scale, quantization, ramp-up and tomography studies follow after the method comparison is delivered.
