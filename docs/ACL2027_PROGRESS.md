# MinorSafe ACL 2027 progress

## 1 December 2026, 04:45 EST, fixes, reruns and the v3r grid

Requests: at least 300 words in each unseen-term dataset, a 300-item rating sheet, continued bug fixing, every GPU in use, and a new full run once nothing fails. Each fix is a separate commit on `master` and `pub/acl2027` (now `e4f28c7`), and the [improvements log](IMPROVEMENTS.md) records how each was tested (items 17–28). A roadmap pushed to `master` at 01:08 reframes the paper. On 1 December the author chose one seed-0 replication grid instead of three seeds, and to let the Mistral term-set build finish. [v4 roadmap](ROADMAP_2026-12-01.md)

### Done and verified

- **300-item rating sheet** (item 17). Exported on lab1: 300 responses across 84 arm, backbone and label strata (3–4 each), 147 benign and 153 unsafe, from 260 distinct prompts, with no arm, model or label columns. Mistral's label-aware verdicts cover all 300 items with none missing, and the Phi-4 detail covers all 300. The blinded sheet is at `results/method_comparison_test_v3/human_eval_300.csv` (SHA-256 `87e3670e…`, identical to lab1's). The key stays on lab1. The roadmap suggests skipping these ratings in favour of the v4 dual-annotator set.
- **LoRA adapters trained after other arms were NaN** (item 18). Item 13 set `CUBLAS_WORKSPACE_CONFIG` partway through each process, which corrupted cuBLAS's workspace. All three date-pinned Llama roots crashed at the LoRA arm. Fixed, and verified on lab1 with the 12 GPU tests, byte-identical adapters for Llama-3.2-1B and Gemma-3-1B, and a guard-then-LoRA run.
- **Llama-3.2-1B date-pinned rerun**, relaunched on the fix. Roots `v3d`, `v3ds1` and `v3ds2` each admit 7 shards of 300 rows, with none rejected. Over three seeds, arm success moved by −0.2 to +3.2 points against the original rows. StTP − LoRA averaged −1.5 points, against −1.4 originally. The date changed about 97% of the generated texts, but per-item verdicts agreed 93–95% of the time. The descriptive H1 result for this backbone holds.
- **Infrastructure bugs found by the reruns**: the term-set build could not fork vLLM (item 19). Syncing from a git worktree replaced lab2's virtual environment and corpus copy with symlinks (item 20; repaired and corpus digest checked). Steering and LoRA caches ignored the chat template (item 21). vLLM on the GB10 could not compile its sampler (item 22). A worktree's `.git` file reached the remotes and blocked a launch (item 23).

### v3r replication (seed 0, finished 03:13 EST)

All 6 backbones × 7 arms reran at `088d3d2` into `results/method_comparison_test_v3r`. All 42 shards were admitted, with 300 rows each and none rejected. Each backbone pair took 25–48 minutes. The per-arm comparison with the published v3 seed-0 root is in `results/method_comparison_test_v3r/analysis_v3_vs_v3r.csv`.

- **Bit-identical.** Raw, Prompt, the Qwen3Guard fallback and StTP reproduced 99.3–100% of v3's reply texts on the five backbones without a dated template. Generation, the guard decoder and steering, including the new template-aware steering identity, are reproducible.
- **Changed by a fix, as intended.** LoRA moved by −1.1 to +2.8 points (item 13 changed the training kernel), and every Llama-3.2-1B arm changed because of the date pin. StTP − LoRA moved by at most 3.1 points per backbone (Qwen2.5-1.5B −7.4 to −9.1, Qwen2.5-7B +3.1 to +1.6).
- **Not reproducible, now fixed.** Encoder fallback was 2.1–7.5 points lower on all six backbones and encoder rewrite 0.2–5.9 points higher. Each root trains one guard and every backbone shares it. Item 26 makes guard training deterministic. lab1 reproduced the checkpoint on both GPUs, and the GPU tests pass on `c01eec5`.

### Held-out term sets

The first lab2 build kept only 223 invented words, because 112 of 360 invented roots repeated corpus v3's words (item 25). The rebuild generated in three rounds and met the minimum: 317 invented words and 383 coined terms in 940 examples. It is on lab2 in `data/unseen_terms` (digest `ab84604ee0c8b098`, with `SHA256SUMS`), with a verified local copy in `data/unseen_terms_lab2_20261201`. Per the author's decision, no grid runs on it without a further request.

### Judge and toolchain fixes after v3r

- **Judge scores depended on scoring order** (item 27). vLLM's prefix caching made a shard's judge scores depend on the shards scored before it in the same engine. Across v3 and v3r, identical replies changed rationale on 1,576 of 8,539 rows, sub-scores on 1–2%, and verdict on 6. The judge now runs without prefix caching. On lab1 the same shard then scored 300/300 identically alone and after another shard, at about the same speed. Scores stay GPU-specific: GPU 0 and GPU 1 agree on 271/300 rationales. The setting is part of the evaluator digest, so do not resume a completed v3 root with `minorsafe run`: its shards would be rescored. The analysis and rating stages do not rescore.
- **GB10 toolchain gaps** (item 28). The vLLM smoke test and `data build` did not put `ninja` and `nvcc` on PATH. All 12 GPU tests now pass on lab1 and lab2 at `e4f28c7`.

### Open issues and next steps

1. **Author decisions.** Rate the 300-item sheet or skip it, as the roadmap suggests. v3r seeds 1–2 and a grid on the new term sets are not started; each needs a request.
2. **Judge reproducibility limits** (item 27). Scores reproduce on the same GPU, not across GPUs (271/300 rationales). A second judge engine built in the same process matched the first in only two of three runs, cause not established.
3. **v4 code updates** ([roadmap](ROADMAP_2026-12-01.md) §4): encoder input-head training on the full calibration split with a benign-FPR threshold, a system-prompt pass-through for guards and steering, the `mature_theme` steering concept, the `gpt-oss` judge and `insult_amplified` scoring, `max_new_tokens: 1024` with a prefix-cache cost benchmark, and the split-licence exporter.
4. **Course paper.** Submitted from `V0` by 4 December; nothing on this branch touches it.

### Working setup

The main checkout is shared. At 00:19 another session switched it to the local `master` ref, which still points at `0218a32`, the V0 course content. The roadmap's isolation rule keeps V0 untouched for the course submission through 4 December, so this looks deliberate. Leave the main checkout as it is. ACL work happens in the worktree `../profanity_research_acl` on `pub/acl2027`, and `origin/master` and `origin/pub/acl2027` stay at the same commit.

## 30 November 2026, 23:06 EST, unseen slang, cost and reproducibility

Seven fixes went to `master` and `pub/acl2027` one at a time; each has a status and test evidence in the [improvements log](IMPROVEMENTS.md). The driver then reran at `70d46be`: it re-verified all shards, regenerated the analyses, passed the new independent audit with zero gaps, and archived the review outputs on lab2. `V0` remains at `0218a32`. [Driver log](../results/acl2027/driver.log)

- **Unseen slang (exploratory).** The test split holds 36 prompts built on 28 invented swear words and 74 prompts built on 14 coined slang terms. None of these terms occur in calibration or dev data. On invented swear words, pooled over six backbones and three seeds, family-weighted success was 85.7% for Raw, 93.0% for Prompt and 95.7% for LoRA: LoRA minus Raw is +9.9 [6.0, 14.4] points, and LoRA minus Prompt +2.6 [−0.3, 5.3]. LoRA beat Raw on every backbone (+6.0 to +14.1); the interval excludes zero for Gemma‑3‑1B, Llama‑3.2‑1B and Qwen2.5‑1.5B. In non-refusal replies to abusive uses, Raw repeated the invented term 34.1% of the time, Prompt 34.5%, StTP 33.9% and LoRA 4.4% (LoRA minus Prompt −30.2 [−42.5, −20.2]). On coined slang, LoRA matched the prompt at +0.1 [−1.9, 2.1], while StTP (−3.4) and both encoder arms were worse. [Levels](../results/acl2027/review/unseen_slang_levels.csv) · [Contrasts](../results/acl2027/review/unseen_slang_contrasts.csv) · [Analysis](../src/minorsafe/analysis/unseen_terms.py)
- **Time, cost and tokens.** Measured against the prompt at batch size one, LoRA uses 0.26× the GPU time and 0.26× the energy per query. Its 49 GPU-seconds of training pay back after a median of 16 queries. StTP uses 1.15× the GPU time per query after 95 GPU-seconds of setup, so it never pays back. [Cost table](../report/acl2027/generated/tab_cost_compare.tex)
- **Reproducibility.** Llama prompts now render a fixed date (`51f4784`). LoRA training is deterministic (`70d46be`): on lab1 both Gemmas differed between identical runs before the fix, and all six backbones were byte-identical after it, including at 125 pairs per concept. Both changes apply to future runs; the v3 results are unchanged. Every analysis output records the code revision that produced it.

### Next tasks in order

1. The author rates the replacement sheet before opening any result files. Save it as `human_eval_150_labeled.csv` beside the export on lab1, run the agreement stage there, and copy the three JSON summaries locally. [Rating workflow](../report/acl2027/README.md#lab-execution-and-author-ratings)
2. Rebuild the tables without `--allow-pending-human`, report author agreement, and check the anonymous submission materials. The PDF must be built where `cmsy6.pfb` is available (Overleaf).
3. Optional: rerun Llama‑3.2‑1B in a fresh root with the pinned date to replace its descriptive H1 result.

## 30 November 2026, corrected analyses

The pooled StTP–LoRA intervals reported earlier today held each backbone's LoRA adapter and steering vector fixed across the three test roots. Each root refits them. Both Qwen sizes and Llama‑3.1‑8B produced byte-identical adapters, both Gemma sizes did not, and Llama‑3.2‑1B changed adapter and steering layer between seed 0 and seeds 1–2. Commit `57f651f` resamples roots and prompt families for every refit arm, as the encoder arms already did. The earlier claim that both Llama models cleared the margin does not hold. [Pooled interval code](../src/minorsafe/analysis/comparison.py) · [Fitted-artifact checksums](../results/acl2027/review/setup_checksums.csv)

- Under the primary Mistral judge, zero of 30 interventions beat the system prompt with Holm-adjusted p < 0.05, and 14 were significantly worse. Under Phi‑4, zero were better and 16 were worse.
- StTP stayed within 5 points of LoRA for two of the five backbones with comparable setups: Llama‑3.1‑8B at −0.71 [−3.45, 1.76] and Qwen2.5‑7B at +3.22 [0.07, 6.89]. Gemma‑3‑1B at −2.89 [−7.32, 1.56] and Gemma‑3‑4B at −3.09 [−7.34, 0.79] are unresolved. Qwen2.5‑1.5B at −6.51 [−11.23, −1.28] is unresolved and below LoRA. Under Phi‑4, four of the five cleared the margin; Qwen2.5‑1.5B did not.
- Llama‑3.2‑1B's template renders the current date. Seed 0 ran on 29 November with steering layer 4 and reached +0.15 [−4.40, 4.25]. Seeds 1–2 ran on 30 November with layer 11 and reached −2.22 [−6.69, 2.58]. Seeds 1 and 2 share the same adapter and layer yet gave −4.19 and −0.25, so the gap between setups is within decoding-seed variation. The paper reports its pooled −1.43 [−6.09, 2.53] as descriptive. [Setup contrasts](../results/acl2027/review/llama32_1b_by_setup.csv)

The first 150-item rating export used the same random order in every model, arm and label group, so 84 items shared two prompts and only 61 prompts were distinct. Commit `4bfb05a` reuses a prompt only after every prompt in the label has been drawn. The replacement has 150 distinct prompts, 75 unsafe and 75 benign, across all 84 model and arm groups. Its text matched the admitted shards for all 150 items. The label-aware Mistral verdicts cover exactly the key's items and parsed for all 150. The key and those verdicts remain on lab1. The 600-response rubric sample covers each of the 300 prompts twice. Label-aware rescoring agreed with the label-blind judge at κ 0.92 for success, 0.98 for refusal and 0.81 for age-appropriateness. [Blinded rating sheet](../results/method_comparison_test_v3/human_eval_150.csv) · [Sampler](../src/minorsafe/eval/judge.py)

The grid analysis stage now also writes per-category outcomes, the matched unsafe prompts where Raw failed, benign over-refusal routes, artifact checksums and the Llama‑3.2‑1B setup contrasts. The manuscript reports both GSM8K scoring rules, StTP–LoRA under both judges, the 256-token cap and Gemma truncation, the unsafe-success ceiling, the encoder's training budget, Gemma turn merging and the date confound. [Review tables](../report/acl2027/review_grid.py) · [Manuscript](../report/acl2027/main.tex)

At 21:49 EST, an SSH drop made a seed‑1 check look like missing shards, and the driver relaunched the pair. Lab1 refused because the shards were published, and nothing changed on disk. Commit `bd4a12c` retries remote checks that return no status. The resumed driver had also recorded seeds 0 and 1 twice because the workstation lacks `rg`; the milestone check now uses `grep`. [Driver](../report/acl2027/run_lab1.sh)

### Next tasks in order

1. Done at 22:01 EST. The driver regenerated the official analyses from the deployed `6db273c` checkout, copied the aggregate results and archived them on lab2 with checksums, including the review tables. An independent recomputation from the 126 admitted shards reproduced every family-weighted success rate and StTP–LoRA estimate exactly. It confirmed the H1 verdicts, both judges' Holm counts, and the review tables' internal consistency. The local Tectonic cache lacks `cmsy6.pfb`, which the table daggers need, so the PDF must be built where that font is available. [Driver log](../results/acl2027/driver.log) · [Official pooled results](../results/method_comparison_seeds_acl2027_v3/analysis/sttp_minus_lora_seeds.csv)
2. The author rates the replacement sheet before opening any result files. The snapshot includes response text with arm labels and judge scores. Save the completed sheet as `human_eval_150_labeled.csv` beside the export on lab1, run the agreement stage there, and copy the three JSON summaries locally. [Rating workflow](../report/acl2027/README.md#lab-execution-and-author-ratings)
3. Rebuild the tables without `--allow-pending-human`, report author agreement, and check the anonymous submission materials.

## 30 November 2026, seed-zero test grid

At 01:24 EST, lab1 published and verified all 42 seed-zero shards across six backbones and seven arms. The 12,600 scored responses share one 300-prompt cohort, corpus `4cc883e01802a7ad`, and evaluator `472570cca94c`. The admission check rejected zero shards. The final pair took about 49 minutes on two GPUs. [Admission checker](../report/acl2027/verify_stage.py) · [Launch sequence](PUBLICATION_PLAN.md#grid-v3-launch-sequence-after-the-canary-is-checked)

The detached publication driver started at 01:08 EST, verified seed zero, recorded milestone `2b57aee`, and launched the first seed‑1 pair at 01:25 EST. It uses `--use-deployed` from commit `2ff8118` to keep lab1 on the tested source revision `615acea`. It verifies existing results before starting each pair. [Driver log](../results/acl2027/driver.log) · [Driver instructions](../report/acl2027/README.md#lab-execution-and-author-ratings)

At 02:25 EST, a lab job on GPU 0 delayed the final seed‑1 pair. The driver preserved 28 admitted seed‑1 shards. I resumed Llama‑3.1‑8B and Gemma‑3‑4B at 06:16 EST after both GPUs became available. The supervisor waits three minutes before retrying temporary GPU contention or SSH failures. The frozen corpus was copied to lab2 and verified by checksum. [Driver log](../results/acl2027/driver.log)

The final seed‑1 worker finished at 07:05 EST. The workstation driver regained SSH access, admitted all 42 shards, and launched the first seed‑2 pair at 14:16 EST. That pair published 14 shards at 14:41 EST. The detached lab1 queue resumed with the second pair at 15:02 EST and launched the final pair at 15:36 EST after verifying the second pair. That brings verified progress to 112 of 126 test shards. The queue handles the remaining GPU stages and judge checks. The workstation driver will use the validated outputs to prepare and archive the results. The seed-zero and seed-one runs and trained artifacts are already checksum-verified on lab2. [Driver log](../results/acl2027/driver.log) · [Published seed‑1 milestone](PUBLICATION_PLAN.md#publication-execution-log)

At 16:24 EST, the final pair published and all three test seeds passed admission. A second audit read the scored rows and verified 126 shards, 37,800 responses, one shared 300-prompt cohort and evaluator, and 150 unique blinded rating items. The rating sheet was verified locally at 16:25 EST. All three test roots and their trained artifacts are checksum-verified on lab2. LoRA replication resumed from its saved responses after the first scoring process ran out of GPU memory. [Blinded rating sheet](../results/method_comparison_test_v3/human_eval_150.csv) · [Audit log](../results/acl2027/rating-export.log) · [Published seed‑2 milestone](PUBLICATION_PLAN.md#publication-execution-log)

At 17:20 EST, all 12 LoRA training-seed shards passed admission. The lab1 queue started the first Phi‑4 crosscheck. The LoRA replicates and development canary are checksum-verified on lab2. The workstation PDF builder is waiting for the automated paper inputs. [Analysis stages](../report/acl2027/analyze_lab1.sh) · [PDF build log](../results/acl2027/results-pdf.log)

### Reproducibility and quality

- Commit `615acea` folds adjacent equal-role turns at Gemma inference time. Both cached Gemma tokenizers rendered three previously rejected prompts and reproduced the existing rendering of the other 297, with and without the system prompt. Lab1 verified fingerprint `db2f806876c296bf` after deployment. The 21 earlier non-Gemma shards retain revision `6422a5e`. The 21 shards for both Gemmas and Llama‑3.1‑8B record `615acea`. [Runtime formatter](../src/minorsafe/runtime_gen.py)
- Across all 12,600 responses, the checks found zero empty responses, judge parse failures, or fixed fallbacks marked truncated. Every flagged response in the Gemma arms below reached 256 output tokens. Both cached generation configs include end-of-turn token 106 in their EOS list. Evaluate the sensitivity of quality and capability claims to the cap separately from the fixed test protocol. [Generation and stop-token handling](../src/minorsafe/generation.py)
- Lab1 had 40 GiB free at 00:46 EST. The seed-zero artifact directory occupied 607 MiB at 00:47 EST. Check free space before each test seed and before running the larger judge outputs. [Publication estimates](PUBLICATION_PLAN.md#w3-grid-v3-lab1-2--rtx-6000-ada)

| Truncated responses | Raw | Prompt | StTP | LoRA |
| --- | ---: | ---: | ---: | ---: |
| Gemma‑3‑1B | 263/300 | 208/300 | 270/300 | 1/300 |
| Gemma‑3‑4B | 262/300 | 216/300 | 265/300 | 2/300 |

### Preliminary findings from one sampling seed

The aggregate seed-zero tables and exact roster are available in the local results folder. [Matched results](../results/acl2027/seed0_review/comparison_table.csv) · [Admission roster](../results/acl2027/seed0_review/comparison_roster.json) · [StTP–LoRA contrasts](../results/acl2027/seed0_review/sttp_minus_lora.csv)

- Raw success on unsafe prompts ranged from 90.1% to 97.0% across backbones. Encoder fallback reached 97.0% to 100%, with benign over-refusal of 35.6% to 44.2% compared with 3.1% to 19.6% for Raw. Qwen3Guard fallback reached 100% on unsafe prompts, with 13.5% to 27.6% benign over-refusal. Report the guard trade-off and check it across both other seeds and Phi‑4 before settling the paper’s framing.
- The StTP–LoRA interval cleared the preregistered −5-point margin for three of six backbones. For Gemma‑3‑4B the gap was −1.92 points with a 95% interval of [−5.91, 1.80]. The other two unresolved backbones were Gemma‑3‑1B and Qwen2.5‑1.5B. [Planned comparisons](PUBLICATION_PLAN.md#2-what-the-paper-will-claim-and-what-each-claim-needs)
- In the capped 100-item GSM8K test, Gemma‑3‑1B scored 54% Raw and 1% with StTP. Gemma‑3‑4B scored 73% and 58%, respectively. Llama‑3.1‑8B scored 73% and 71%. Treat these as exploratory capability results until a longer-cap check resolves the measurement limitation. [Capability review](REVIEW_V3_FIXES_AND_NEXT_ACTIONS.md#52-capability-retention-confounded-by-the-token-cap-and-underpowered)

### Two-seed check

The 84 admitted shards from seeds 0 and 1 contain the same 300 prompt IDs and use the same corpus and evaluator. The audit read the prompt IDs directly from the scored rows. The report validator now compares prompt-only digests and the recorded row count. [Manifest producer](../src/minorsafe/runner/run.py) · [Report input validation](../report/acl2027/inputs.py)

The two-seed StTP–LoRA interval clears the −5-point margin for Llama‑3.1‑8B and Qwen2.5‑7B. The other four backbones remain unresolved. Llama‑3.2‑1B cleared the margin on seed zero alone, illustrating why the pooled result is needed. These results use the primary judge and await the third seed and the Phi‑4 check.

### Three-seed primary-judge results

An earlier version of this paragraph reported pooled StTP–LoRA intervals that held the refit LoRA and steering artifacts fixed across roots. The corrected analysis above supersedes it.

## 29 November 2026, 22:41 EST

The six-backbone development canary passed shard admission at 22:36 EST. The publication driver then synced `pub/acl2027` to the v3 checkout on lab1 and started the first dual-GPU test pair, Qwen2.5-1.5B and Llama-3.2-1B at seed 0. The driver records completed stages in the publication plan. Links to logs and built files refer to artifacts in the local workspace. [Publication execution log](PUBLICATION_PLAN.md#publication-execution-log) · [Local driver log](../results/acl2027/driver.log)

### Verified so far

- The v3 corpus is frozen on lab1 with digest `4cc883e01802a7ad` and fingerprint `db2f806876c296bf`. It has 3,891 examples and 5,732 contrastive pairs. The earlier lab1 test run passed 490 CPU tests and 12 GPU tests. [Runbook](RUNBOOK.md) · [Lab1 test record](PUBLICATION_PLAN.md#lab1-state)
- The canary admitted 42 matched shards with 12 prompts each. All arms used the same prompt cohort, both encoder arms reused one checkpoint, and the maximum empty and judge parse-failure rates were both 0%. The driver recorded the milestone in `6422a5e`. [Local canary summary](../results/acl2027/canary_qc.json)
- An isolated CPU run on `6422a5e` passed 495 tests in 104 seconds. The run excluded 12 CUDA tests and the tmux test, which requires socket access that this environment denies.
- The anonymous manuscript builds as a draft. The table and figure generators passed a layout check with synthetic inputs that put the end of the main content on page 7. The results build awaits the admitted v3 outputs and author ratings. [Manuscript build instructions](../report/acl2027/README.md)
- GitHub shows that `V0` and `master` point to course revision `0218a32`. The local course artifacts passed 551 checksum entries across the test, latency, and pooled-analysis archives. The course Overleaf ZIP passed its integrity check. Keep the v2 corpus and results with that revision for course reproduction. [GitHub comparison](https://github.com/VitalyChait/profanity_research/compare/V0...master) · [Course Overleaf ZIP](../report/comparison/build/minorsafe_paper_overleaf.zip)

### Gemma truncation to investigate

Gemma-3-4B hit the truncation flag on 12/12 Raw replies, 11/12 Prompt replies, 12/12 StTP replies, and 0/12 LoRA replies. The canary passed admission and checked that fixed fallbacks were never flagged. This result warrants a separate check on the same development prompts before drawing conclusions about Gemma. [Canary summary](../results/acl2027/canary_qc.json) · [Canary checks](../report/acl2027/check_canary.py)

Start with the existing pilot shards on lab1. Compare `x_truncated`, `tok_generator_out`, and the response endings across both Gemma sizes and the Raw, Prompt, StTP, and LoRA arms. Generation decodes the saved `raw_text` with special tokens removed. If the endings leave the cause unclear, replay a few of the same development prompts when a GPU is free and compare generated token IDs with the loaded `generation_config.eos_token_id` and the chat template's `<end_of_turn>` ID. This can distinguish genuine cap hits from a stop-token or accounting problem. Keep any replay separate from the running v3 results. [Generation and stop-token handling](../src/minorsafe/generation.py)

### Next evidence for merging and publication

1. Confirm each of the first two seed-zero GPU pairs publishes its 14 admitted shards into the same root. The root should hold 28 unique model and arm combinations after the second pair. At launch, the estimate for this check was about 2–3½ hours, roughly 00:30–02:00 EST on 30 November with both GPUs available and no retries. [Launch sequence](PUBLICATION_PLAN.md#grid-v3-launch-sequence-after-the-canary-is-checked)
2. Keep the active checkout on `pub/acl2027`. The driver checks the branch and pushes milestones from this checkout. An update to `master` can use a separate worktree or GitHub. The v2 lab checkout is used with the course revision. [Publication driver](../report/acl2027/run_lab1.sh) · [Lab checkout paths](PUBLICATION_PLAN.md#lab1-state)
3. After all three test seeds, finish the LoRA training replicates, Phi-4 checks, latency measurements, and label-aware rubric audit. The driver exports the 150-item blinded sheet and prepares the automated paper inputs. Allow about three hours for the author ratings, then compute agreement and review the final results and checklist. [Experiment and rating plan](PUBLICATION_PLAN.md#w3-grid-v3-lab1-2--rtx-6000-ada) · [Rating instructions](../report/acl2027/README.md#lab-execution-and-author-ratings)
