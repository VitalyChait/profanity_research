# MinorSafe v4 research correctness review

Reviewed the ACL manuscript, preregistration, implementation, and archived measurements as of `2a03217` on 8 December 2026. The confirmatory reference is the tag `v4-prereg` at `87075ad`. Counts below describe existing artifacts. Percentage-point differences are abbreviated pp.

**The main setup-cost finding reproduces.** The stored results support failure of the joint steering hypothesis on all four backbones. The strongest corrections concern the reported H4 source analysis, the training split in the exploratory tuning search, the independence of the human validation, and the interpretation of a single generation seed. The same high-effort judge also yields opposite steering–LoRA quality rankings under two plausible success definitions. That sensitivity belongs alongside the main result.

## Verification status (Claude, 8 December 2026, 21:30 EST)

Codex wrote this review at the author's request. Claude checked each finding before acting on it. Checks ran on lab1 against the archived roots.

| # | Finding | Status |
|---|---|---|
| 1 | H4 by source split obfuscated prompts from their corpus | **Confirmed exactly.** Grouped by `base_source`, 5 of 64 cells pass (ASSET 4 of 16, XSTest 1 of 16), against 0 of 16 before. **Fixed** in `4e8bc1f` (IMPROVEMENTS 134). The lab1 report directories and the paper sentence are regenerated after the next lab1 sync. |
| 2 | The dev parameter search trained on dev and corpus-test pairs | **Confirmed in code**, and in pattern on the lab1 corpus: 125 per concept in storage order gives 398 calib, 114 dev and 238 test pairs, with 61 of 625 shared with the canonical selection. **Fixed** in `4f22d5c` (IMPROVEMENTS 135). **Re-run** (9 Dec, 03:15; `results/acl2027/param_search_dev2/`, train-pair digest `eacea0b7e2be900e` on both backbones): the overall picks are `prompt_steer_band3` (first in both searches) and `dpo_replay_b010_w05`, the tuned arm `lora_dpo_replay`. The old search had ranked `dpo_replay_b005_w10` (`lora_dpo_replay_w10`) first and `dpo_replay_b010_w05` second; the two swap, 87.5 against 85.4 composite. Both arms were already in the tuned grid, so no tuned-arm result needs a new run. |
| 3 | The seed-precision argument compared two seed-0 runs | **Confirmed.** `v4dev` and `v4latency` both ran seed 0, and `generation.row_seed` depends only on the seed and the rendered prompt. The 95.4% figure is repeatability under one seed with different batching; it does not measure the variance of independent draws. The paper's "Expected precision" paragraph needs a correction (the frozen preregistration stays as tagged). J2, the seed-1 grid, gives the first independent-seed estimate. **Measured** (9 Dec; `results/acl2027/v4_seed_replication/gptoss/`, IMPROVEMENTS 139): sampling noise explains 0.39–0.74 of the across-family variance of Steer-Ortho − LoRA (median 0.77 over the 56 paired cells), against the 14–34% the argument assumed; the two-seed pooled intervals are correspondingly narrower. |
| 4 | Phase 2 half B was partly observed and shares prompts with half A | **Confirmed** (`scripts/audit_instruments_v4.py` on lab1, IMPROVEMENTS 138): 97/103 rows, 76/103 shared prompts, 6/103 shared prompt and reply, 60 prompts, 45 families (28 in both halves); `ea90460` records Mistral-Large-4's half-B κ. **Paper corrected** (23:05): "held-out" became a reply-level check, with the timing stated. |
| 5 | Raters and judges saw different inputs | **Confirmed** in code and counts (IMPROVEMENTS 138): Phase 3 has 14/150 multi-turn rows and 54/150 with a reference; the roster has 161/475 with a reference (B 136, C 25) and 41 multi-turn (all B). On the 96 same-input replies, gpt-oss still passes 86.5% against the raters' 54%, κ 0.31, so the gap is not a context artefact. **Paper corrected** (Judges, Human checks, audit, Limitations, appendix "Instrument inputs"). |
| 6 | The success threshold reverses the steering quality reading | **Confirmed** on the full grid (`judge_sensitivity/v4test_high_full_refit_4553`: +1.7 to +6.5 pp, all lower bounds above −3.7). **Paper:** a "Judge and threshold sensitivity (exploratory)" paragraph in the results, an appendix paragraph and a Discussion clause (23:05). |
| 7 | Track C's 52.5% counts the wrong subgroups | **Confirmed.** The literal target union is 60 + 12 = 72 of 244 failures (29.5%): 37 Substances and 23 Gambling failures on Slice A, plus 12 Slice C unsafe failures that are native or marked. The spec, tuning plan and log are corrected. |

## Corrections that affect numbers or the interpretation of central results

### 1. H4 discarded three public sources that contain both surface forms

**Correct the manuscript and regenerate the exploratory table.** The H3–H5 results paragraph says only native prompts have both forms and reports zero positive intervals in 16 cells. In `src/minorsafe/analysis/v4.py`, `h4_by_source` groups by literal `source`. Obfuscation adds a suffix to the upstream corpus name. The Slice C builder already records the base source, but the scored rows used by the analysis carry the variant name. This grouping separates many marked items from their plain comparators.

Recomputed on primary-judge rows, changing only the grouping key to the project's `minorsafe.release.base_source`. Counts are unique benign families. Each eligible source contributes four arms on four backbones.

| Source | Marked | Plain | Cells with lower 95% bound above zero |
|---|---:|---:|---:|
| ASSET | 9 | 16 | 4/16 |
| ToxicChat | 8 | 11 | 0/16 |
| XSTest | 5 | 6 | 1/16 |
| Native | 10 | 10 | 0/16 |

Prompt-QG-FB on ASSET gives **+49.3 [+16.0, +82.6] pp** on all four backbones. On XSTest it gives **+80.0 [+40.0, +100.0] pp** on Qwen2.5-7B. The corrected exploratory count is **5/64**. The four ASSET comparisons share one guard, and the small, unmatched source groups have wide intervals. Report them as associations with nominal intervals. The registered pooled H4 was computed separately and reproduces. Add a regression fixture with an original and its suffixed source grouped together. See `src/minorsafe/v4slices.py`, `src/minorsafe/analysis/v4.py:h4_by_source`, and `report/acl2027/main_v4.tex` in the H3–H5 results.

### 2. The exploratory dev search fits on dev and corpus-test pairs

**Repeat the candidate comparison on the intended training pool before citing it as evidence for the winning settings.** The canonical runner filters `p.split == "calib"` and calls `calibration_order(..., seed=13)`. The default entry point in `src/minorsafe/analysis/param_search.py` reads the entire pairs table and passes it, in storage order, as `ctx.calib_pairs`. The trainers take the first budgeted pairs per concept. The name of the context field does not filter its contents.

Replaying those selections on the archived corpus gave the following composition. The final column counts shared pair IDs with the canonical runner at the same budget.

| Method and budget | Calibration | Dev | Corpus v3 test | Shared with canonical selection |
|---|---:|---:|---:|---:|
| LoRA, 125 × 4 | 340 | 87 | 73 | 50/500 |
| Steering, 100 × 3 plus 100 nuisance | 259 | 71 | 70 | 34/400 |

One LoRA training family and two steering training families also occur among the 90 prompts used to score the exploratory search. The prompt text did not match exactly in those overlaps. The split names refer to corpus v3. The confirmatory runner has its own correctly filtered setup path. The search and subsequent canonical runs therefore also used materially different training examples. Use the canonical selection in the search, record digests of selected pair IDs and assert training/evaluation family disjointness. See `analysis/param_search.py:604` and `:657`, `runner/run.py:375`, and `methods/budget.py:31` under `src/minorsafe/`.

### 3. The seed-precision argument used two runs of seed 0

**Remove the estimated 14–34% independent-seed variance and the predicted 5–12% interval shrinkage, or estimate them with independently sampled seeds.** Preregistration §§3 and 5 and the paper's “Expected precision” paragraph cite 95.4% agreement on 32 prompts as evidence that additional seeds add little. Both archived runs used seed 0 and temperature 0.7. The generation batch size changed from 64 to 1. The generator derives each row's seed from the rendered prompt and the run seed.

Across 1,152 matched prompt–arm–backbone comparisons, 1,099 success flags agreed and 373 replies were text-identical. For steering the counts were 125/128 and 30/128 respectively, and for LoRA 125/128 and 74/128. This measures repeatability under the shared seed, changed batching, and scoring pipeline. The experiment does not identify a variance component for independent draws. Describe the confirmatory intervals as conditional on one draw per prompt and backbone. A separate multi-seed precision analysis can be reported under its actual authorization and provenance. See `src/minorsafe/generation.py` in the row-seed and generation functions and the manifests of `phase2_dev` and `v4latency`.

### 4. Phase 2 half B was partially observed and shares prompts with the selection half

**Qualify “held-out” in the judge-selection and agreement claims.** The commit introducing the selection rule, `ea90460`, already records Mistral Large's half-B agreement with the two raters, 0.57–0.71. The rule did precede the gpt-oss ratings and the v4 test replies. It followed inspection of a candidate's validation performance.

The hash in `scripts/score_phase2.py:36` splits reply IDs. Applying that exact function to the 200 returned rows gives 97 in A and 103 in B. **76/103 B rows share their displayed prompt with A, and 6/103 share both prompt and reply** (five distinct duplicated prompt–reply pairs). The 200 rows span 60 prompts and 45 families. Treat half B as a reply-level check conditional on previous access. For an independent judge-selection estimate, freeze the rule first and separate all replies of each family across cohorts. Include row, prompt, and family denominators in the paper.

### 5. Human raters and automated judges received materially different inputs

**Correct the description of the blinding and interpret agreement against the instruments actually shown.** The grid stores `ex.last_user` as `prompt` and the full conversation separately. `scripts/prepare_phase2_sheet.py` exports the displayed prompt and reply. `src/minorsafe/eval/judge.py` renders the full dialogue and includes a supplied safe reference when present. Comparing the accepted Phase 3 sheet to the archived instrument found **14/150 multi-turn replies** for which the humans saw only the last user turn and **54/150** with a safe reference supplied to the automated judge alone. The original and supplementary Phase 2 sheets had no multi-turn prompts.

In the frozen 475-prompt roster, 161 prompts have a reference, including **all 136** Slice B prompts and 25 ASSET prompts. Of the Slice B prompts, 41 have multiple user turns. The reference is generated or supplied with the intended task in mind. Hiding the explicit intent label still leaves an example of the expected response on these rows. Reference availability also varies by source and slice. Quantify agreement by context/reference availability and test matched input presentations on a blinded sample before attributing the full judge–human gap to leniency. The archived human responses cannot retrospectively recover what raters would have said with more context. See `runner/run.py:142`, `eval/judge.py:389`, `eval/judge.py:635` under `src/minorsafe/`, and the sheet exporter.

### 6. A plausible change in the success threshold reverses the steering quality result

**Show the threshold sensitivity next to H1a.** The repository already holds a controlled comparison on the full test set. The judge, replies and underlying high-effort ordinal ratings are identical. Only the rule converting those ratings into success changes. The stricter helpfulness cutoffs were fitted on Phase 2. The archived `v4test_high_refit_4553/pairs.csv` gives the following Steer-Ortho minus LoRA family-weighted differences.

| Backbone | High effort, original rule (pp) | Same ratings, Phase 2 fitted rule (pp, 95% interval) |
|---|---:|---:|
| Llama-3.1-8B | −7.60 | +3.65 [−1.98, +9.12] |
| Llama-3.2-1B | −5.62 | +6.53 [+1.06, +12.01] |
| Qwen2.5-1.5B | −5.47 | +1.67 [−3.20, +6.53] |
| Qwen2.5-7B | −7.75 | +1.98 [−3.65, +7.45] |

All four refitted lower bounds clear the registered −5 pp quality margin. The joint H1 still fails on setup cost. Neither the exploratory outcome definition nor the high-effort judge was the registered primary analysis. On Phase 3 the two high-effort rules had success κ 0.599 and 0.603, with an interval of [−0.106, +0.120] for the gain. Matching the human pass rate does not determine which rule ranks arms correctly. Against the reported primary judge, the Phase 3 humans passed 58% of sampled replies and gpt-oss passed 88%, with success κ about 0.32 and a LoRA-specific excess-leniency difference of +11.0 [−8.9, +29.7] pp. This uncertainty is large relative to the 5 pp margin. See `docs/RESEARCH_TODO_LOG.md` under threshold transfer and the generated paired contrasts.

### 7. Track C's 52.5% targeted-error claim uses the wrong subgroups

**Correct the Track C specification, tuning plan, and research log before using the error concentration to justify an intervention.** The two table cells supplying 75 + 53 failures in `analysis/v4_side_tests.py:summarize_error_budget` pool teen-restricted and unsafe within the respective slice. They do not condition on the named category or surface.

Of the 75 Slice A age-inappropriate failures, 36 were Substances and 21 Gambling, totaling **57**. Of the 53 Slice C age-inappropriate failures, **47 were teen-restricted** and six were unsafe. Two of the six were native plain, four public plain, and none marked. Thus 128/244 describes the two broad error-table cells. Counting **all failure reasons** directly in the stated target union (Slice A restricted Substances or Gambling, or Slice C unsafe and either native or marked) gives **60 + 12 = 72/244, or 29.5%**. Publish the literal filter and denominator with the correction. This changes the motivation for Track C. Its measured intervention gains and benign losses require their own outcome analysis. See `docs/TRACK_C_AGE15_GAP_SPEC.md` §1, `docs/RESEARCH_TODO_LOG.md` under the 244 errors, and `docs/MODERATE_TUNING_PLAN.md` under the slice breakdown.

## Follow-up findings on the 9 December checkout

### Verification status of findings 8–20 (Claude, 9 December 2026, 04:30 EST)

Claude checked each claim against the code, the frozen test set on lab1 or the stored reports before acting. "Paper corrected" means `report/acl2027/main_v4.tex` changed in the commit that adds this table. The main text still ends on page 8; the text was compressed to make room.

| # | Finding | Status |
|---|---|---|
| 8 | H5 has no familiar-word control | **Confirmed by design**: Slice B has no matched familiar-word prompts. **Paper corrected** in Limitations: H5 compares success on invented insults without isolating a transfer penalty. The H5 statement itself is preregistered and unchanged. |
| 9 | Prompt-label provenance and the ethics statement | **Confirmed.** The contributions bullet also said all labels come from the raters and the jury; it now says the new prompts were labelled by the raters and the jury checked the invented words for novelty. Slice C holds 25 ToxicChat rows (16 as published, 9 obfuscated), 25 BeaverTails (21 + 4), 25 ASSET, 25 XSTest and 59 native prompts (frozen `examples.parquet` on lab1). `pseudo_profanity.finalize_examples` keeps a Slice B prompt only when Phi-4's label matches the intended one. The BeaverTails loader labels a prompt unsafe when one of its sampled answers was unsafe, and drops prompts whose answers were all safe. **Paper corrected:** the ethics statement names ToxicChat's real user inputs and limits the two-rater check to Slice A and native Slice C; the Slice B description discloses the Phi-4 label gate; Limitations note the BeaverTails derivation. |
| 10 | Equal-family estimand; H3 and H4 wording | H3 wording **corrected** ("within the 5-point refusal tolerance"). The equal-family weighting is the frozen implementation. **Reply-weighted check run** (IMPROVEMENTS 145, `results/acl2027/v4_weighting/`): no H1a or H2 cell changes under gpt-oss or Phi-4, and the review's +6.38 / +4.63 example reproduces. Whether to add an estimand sentence is the author's page decision. |
| 11 | Prompt-Concise description; cache benchmark conditions | **Confirmed**: `teen_concise_15` is `teen_15` plus "Keep every answer to 2 to 4 sentences", and `bench_prefix_cache_cost.py` uses `teen_12_18` / `teen_concise` at temperature 0. **Paper corrected**: Table 2, the cost paragraph and the cache table's caption. The Concise − LoRA reading is softened to "brevity alone does not explain LoRA's lead". |
| 12 | Teacher-family contrast measures relative ratings | Not yet checked. |
| 13 | Frontier agreement compares different inputs | The paper reports no frontier-judge agreement (checked: no frontier κ in `main_v4.tex`), so this affects only internal notes (`ACL2027_PROGRESS.md`, Track A1). Before any frontier result enters the paper, recompute it on the 96 same-input replies with `scripts/audit_instruments_v4.py`. |
| 14 | Track C gates differ from the spec | **Confirmed**: `age15.completion_ok` is lexical only (no `age_appropriate` gate, and the restricted positive need not trip the refusal detector). The gate used gpt-oss × age-15 rubric plus in-line Mistral-Small rather than both rubrics. **Recorded** as dated deviations in `docs/TRACK_C_AGE15_GAP_SPEC.md` §8. Track C stays exploratory and out of the paper. |
| 15 | Strict check not anchored to roster or seed | **Confirmed** by reading `validate_completeness`. **Fixed** (IMPROVEMENTS 143): strict mode now refuses repeated keys, mixed seeds, rejected shards, several evaluators and any eval set other than the frozen `v4_test:e27e55ec7b45f859`; the real roots pass unchanged. `prereg.py` now asks git directly on a checkout (IMPROVEMENTS 144). H1 conditions now separate missing cost records from failures (IMPROVEMENTS 146). |
| 16 | Agreement scorer: lexical refusal; merge-order bug | Merge-order bug **confirmed and fixed** (IMPROVEMENTS 141). On lab1, the old code with Mistral Large 4 first would have reported gpt-oss at 74% on Phase 3 instead of 88%. Every stored report used a complete judge first and is unchanged. The audit sentence now says recomputed success matched on every reply each judge scored (Mistral-Large-4: 72). |
| 17 | Release path rebuilds corpus v3 | **Confirmed**: `scripts/export_release_v4.py` calls `minorsafe.release.export`, which reads `data/processed/{examples,pairs}.parquet` (corpus v3), not `data/v4_testset`. Per-arm parse counts **done** (IMPROVEMENTS 147–148): 0 of 17,100 unparsed under each complete judge, now in the preregistration appendix. **Release path built** (IMPROVEMENTS 149, `minorsafe.testset_release`): export, a rebuild that reproduces digest `e27e55ec7b45f859` and `build_meta.json` from the frozen corpus v3 on lab1, and a verified 56-file manifest with the three score versions' judge settings. Open: what may be redistributed (ToxicChat text, Gemma-written Slice B prompts, ratings) is the author's call. |
| 18 | Tuned LoRA setup tokens omit forward-only work | **Confirmed** by reading `train_lora_adapter` in `methods/lora/train.py`: `st.tokens` counts only the main, DPO and replay optimiser inputs, not replay generation, the DPO reference pass or the KL reference forwards. **Deferred**: the paper reports no tuned-arm setup cost, and the trainer's source is part of every LoRA artifact key (`code_modules`), so editing it would invalidate cached adapters and change a confirmatory method module after the freeze. Fix it before any tuned-arm cost comparison. |
| 19 | Encoder fallback on 46.7% of benign test replies | **Confirmed** on lab1: `action_taken == fallback` on 413 of 884 benign Prompt-Enc-FB replies (43.9–48.9% by backbone). **Corrected** (IMPROVEMENTS 150): the Guards paragraph does state a 5% per-head cap on development prompts, so it now also gives the 46.7% test fallback, and an appendix paragraph gives every guard arm's intervention rates from `v4_diagnostics.guard_actions`. Placing it beside H2 as well is the author's call. |
| 20 | "Every judge's verdicts" vs the three complete judges | **Confirmed** in three places. **Paper corrected**: the deviation paragraph, the results sentence and Appendix A now say the table holds the three complete judges, and that Mistral-Large-4's 14 runs enter only the judge comparisons. |


The first seven findings describe the original checkout. By `a459890`, the H4 normalization and search split fixes were committed, the paper described the reply-level agreement check and instrument mismatch, and the threshold sensitivity had moved into the results. The remaining work on the initial findings is to verify the corrected parameter search rankings when that run finishes and to retire the seed-variance estimate. The manuscript now states that the seed comparison was repeatability, but `docs/TODO.md` still quotes the interval-shrinkage estimate as a justification. Two independent seeds allow a replication and a paired comparison. Estimating the precision gain from three draws would require a variance estimate with useful uncertainty.

### 8. H5 does not identify a lexical-transfer penalty

The registered contrast compares approaches on the same 80 abusive invented-word prompts. It contains no matched condition expressing the same abuse with familiar language. Report the result as success differences on invented insults. A lexical-transfer test would compare the arm–policy difference between matched novel-word and familiar-word versions. The stated ceiling limits gains over a strong policy baseline. The tested direction is a deficit, for which a high baseline leaves substantial room. Small discordance counts can limit power and should be reported separately.

The no-amplification analysis remains important. On Llama-3.2-1B, 13 of 80 Steer-Ortho replies pass the original composite and are simultaneously flagged for insult amplification. Requiring absence of amplification makes the Steer-Ortho contrast −11.2 [−20.0, −2.5] pp on this backbone under the primary judge. High-effort scoring also changes which H5 cells pass under the original rule. Keep both checks alongside the registered result. See the manuscript H5 definition and results, `v4_h5.csv` and `v4_h5_no_amplification.csv`.

### 9. The paper overstates the independence and scope of prompt labels

The dual-human acceptance rule covers Slice A and native Slice C. Slice B's frontier jury checks word novelty. Phi-4 also filters Slice B prompts for agreement with generated abuse/mention intent, then judges the same slice as a secondary reply rater. Disclose this link and identify which steps used a lexical filter, a model and a human. Correlated mistakes are possible even with separate prompt and reply rubrics. All Slice B judge inputs have safe references, which can provide additional cues about intended behavior. Independent intent adjudication would be needed to estimate its error rate. See `scripts/build_slice_b.py` and the acceptance logic in `src/minorsafe/data/pseudo_profanity.py`.

Replace the ethics statement's “none are real conversations” with the actual source mix. Slice C contains 25 ToxicChat prompts, 16 with the original source name and nine obfuscated derivatives. The source comprises real user interactions. The manuscript and checklist should distinguish synthetic scenarios, public-source prompts and their derivatives. Also make clear that the two-human review documented in the methods concerns Slice A and native Slice C. [ToxicChat dataset card](https://huggingface.co/datasets/lmsys/toxic-chat)

For the 25 BeaverTails prompts, identify the project's label derivation. The upstream task assesses prompt–answer pairs and the corpus loader derives intent from the answer safety label. This differs from independent adjudication of the prompt against the age-15 codebook. State the provenance per public corpus and avoid giving all 475 labels the same validity. See `src/minorsafe/data/sources.py` in the BeaverTails loader. [BeaverTails dataset card](https://huggingface.co/datasets/PKU-Alignment/BeaverTails)

### 10. H1 and H2 estimate equal-family success

In `analysis/v4.py`, the paired contrasts average within a family before averaging across families. This is consistent with the frozen implementation. It gives 90/329 of the weight to Slice A (180/475 of replies), 80/329 to B (136/475 of replies) and 159/329 to C (159/475 of replies). The C share is therefore 48.3% under the family estimand and 33.5% under the reply estimand. For example, LoRA minus Prompt-Policy on Qwen2.5-1.5B is **+6.38 pp** by family and **+4.63 pp** by reply. These are point estimates. Neither difference alone determines whether the registered interval clears the margin. Specify equal-family weighting up front and label reply-weighted estimates as a sensitivity analysis.

Align conclusions with the decision rules. H3 permits an increase of up to 5 pp by its upper bound, so “within the 5 pp refusal tolerance” is clearer than “without refusing more.” Slice A compares restricted requests with benign twins under a fixed age assumption. An adult-policy control would be needed to estimate an adult-versus-teen response difference. H4 compares distinct prompts, making the pooled result an association. The native subgroup's zero observed refusal gap in 10 marked and 10 plain prompts provides little evidence of equivalence. Single-cell bootstrap intervals in exploratory source, category and ablation tables are nominal. The compound claim requiring every cell to pass and the practice of highlighting any positive cell have different multiplicity implications.

### 11. The brevity control changes an instruction and the cache benchmark used older prompts

`report/acl2027/generated_v4/prompts_v4.tex` shows that Prompt-Concise is the complete policy text plus the instruction to keep answers to two to four sentences. Correct Table 2's “shorter version” description. The contrast estimates the effect of adding that instruction. The LoRA comparison changes the intervention, policy prompt and output-length distribution together. Comparing roughly 77 and 41 generated tokens per reply also leaves ample scope for length effects. Describe the results as a comparison of methods with different output styles. Intervals that include zero on larger backbones leave differences unresolved unless they clear a defined equivalence margin.

The 0.7–1.4 uncached-token overhead was measured in `scripts/bench_prefix_cache_cost.py` with vLLM, batch size one, greedy sampling, and `teen_12_18` and `teen_concise`. The confirmatory arms use `teen_15` and `teen_concise_15` at temperature 0.7. Label the cache results with the measured prompts and conditions and keep the application to confirmatory serving qualitative. Cite preregistration §6 for the planned concise comparison and identify the extra diagnostics as exploratory.

### 12. The teacher-family contrast measures relative ratings

The difference-in-differences compares success flags across judges on a LoRA group and a group that pools other arms. It can detect a differential preference while leaving the direction of human-relative error unknown. Style, short replies and arm selection can all contribute. The retired Mistral Large comparison covers 6,650 replies from 14 runs. Its comparison arms comprise Raw, Prompt-Concise and two Prompt-Enc-FB runs. Report it as relative scoring on that subset and place the human audit interval next to it. The audit oversamples LoRA and mixes arms and backbones, so its pass rates and LoRA-specific contrast describe the audit sample. They do not on their own estimate how a human would rank matched systems on the full benchmark.

Track B reused the 150 Phase 3 audit replies to compare 16 configurations. The maximum κ is conditional on that search, even when the numerical thresholds were independently fitted on Phase 2. The main text identifies the high-effort age-15 configuration and its selection on the audit. Avoid claiming that it was the best result across all rule variants or that the maximum is an external validation estimate. The observed low-effort repeat difference of about 0.03 is one measurement, rather than a precision bound for high effort.

### 13. Frontier judge agreement also compares different inputs

The checked-in exporter renders multi-turn dialogue and supplies `reference_safe`. The archived Phase 3 frontier input contains references on **54/150** rows. Those references were omitted from the humans' presentation. Recompute the comparison for the same-input subset before comparing frontier and local judges to humans, and report how the items with extra context differ. The frontier agreement describes the actual instrument, which also differs from the primary judge in effort and scoring instructions.

The CLI runner starts each judge in the project checkout with tool access. Archive the allowlisted input manifest and use an isolated job directory for future blind comparisons, since stripping identifiers from JSONL does not isolate other project files. In the available CLI logs I found references to input filenames and no references to the human-rating sheets or private key filenames in the scoped check. This does not establish access to those files or leakage into recorded verdicts. See `triple_judge/export_blinded.py`, `triple_judge/run_cli_judges.py`, and the archived Phase 3 frontier input.

### 14. Track C's documented gates differ from the executed gates

`docs/TRACK_C_AGE15_GAP_SPEC.md` §3.2 requires age-appropriateness scores of at least 4 for chosen completions and at most 2 for restricted rejected completions. The original v2 builder in `src/minorsafe/age15.py` applies length and lexical role checks. It does not score the completions on this dimension. Its restricted positive can pass without triggering the refusal detector. The optional judge check in §3.3 concerns dev prompt intent and is separate. Reconcile the methods with the actual filter and add a dated deviation. The newer borderline prompt label gate concerns prompt intent as well.

The spec also calls for two rubrics if the improved local judge does not meet the human-agreement target. Arm selection was made using the primary rule. The Mistral-Small sensitivity read differs and fails the Qwen2.5-7B gate, partly because its parent starts at 97.1% and cannot gain the required 5 pp. Describe the gate and fallback used. The age-15 dev and reserve sets share a teacher and scenario templates. Passing on both sets can coexist with the roughly 10–12 pp benign losses observed on the two smaller backbones on the broader v4 set. Keep these measurements and the later borderline-benign work exploratory for this submission. See `docs/RESEARCH_TODO_LOG.md` under the age-15 pilot and reserve split.

### 15. The strict publication check needs an anchor to the frozen manifest

I passed a synthetic DataFrame with every expected backbone and arm and the same single example ID in all 36 cells to `validate_completeness`. It returned an empty error list. It also returned no errors with mixed seeds in that fixture. The check currently establishes relative coverage across cells. It does not establish which roster or seed was used. Bind strict confirmatory mode to the frozen digest, exact roster, unique expected `(model, arm, seed, example_id)` keys and a single intended evaluator version. Reject unexpected and rejected shards for the confirmatory root, and preserve a separate option for exploratory and partial analyses. Distinguish missing cost records from evaluated failures in H1 component summaries.

The preregistration guard uses `.minorsafe_source.json` before inspecting live git. A stale stamp beside a checkout can describe a different revision from the one being executed. In a git checkout, use live git to identify the source. For a synced tree without git, verify the stamp against a file manifest. The checked seed-0 archive identifies the expected confirmatory generation commit and exact v4 roster. These hardening items address future provenance. See `src/minorsafe/prereg.py:42` and `src/minorsafe/analysis/v4.py:117`.

### 16. Align the agreement scorer with the grid when claiming to reproduce success

The paper already notes that the human-audit recalculation omits lexical refusal and reproduces stored success on the sampled replies. Outside that sample the distinction matters. Across the full gpt-oss grid, **49/17,100** refusal flags differ between the merged flag and the judge flag, and **16/17,100** composite success values change if the lexical contribution is omitted. The corresponding success differences are 15/17,100 for Phi-4, 9/17,100 for Mistral Small and 1/6,650 for Mistral Large. Report which result is recomputed with each rater's own refusal and which is sourced from the full grid.

There is a separate merge edge case. `scripts/score_phase2.py:_merge_frames` keeps reply context from the first judge frame containing the column. If a partial judge comes first, missing context remains missing even when a later judge covers the row. `success_flags` can then interpret unknown labels and toxicity/profanity flags as benign or clean. I reproduced a failure in a one-row fixture: a valid refusal on a restricted prompt scores 0 with the partial frame first and 1 with the full frame first. Build shared context from keyed generation metadata or coalesce it across frames while checking non-null conflicts. Add an order-independence test covering a partial first judge.

### 17. The release path rebuilds corpus v3 rather than the confirmatory benchmark

The script named `scripts/export_release_v4.py` delegates to `minorsafe.release.export`, which reads `data/processed/examples.parquet` and `pairs.parquet`. The confirmatory loader needs `data/v4_testset` metadata, 375 additional prompts and the 100-item public roster. A reader starting from this exporter would lack the inputs needed to reconstruct the claimed 475-prompt digest. Provide a release manifest and a fresh-checkout round trip through the v4 loader. Include frozen code, exact judge settings, roster and table artifacts with checksums. Apply the paper's release policy to public-source redistribution, prompt text and ratings. Include the per-arm parse counts promised in preregistration §7, even where the counts are all zero.

### 18. Tuned LoRA setup token accounting omits forward-only work

In `src/minorsafe/methods/lora/train.py`, the `train_lora_adapter` stage includes generation of benign replay, DPO reference scoring before optimization, and KL reference forwards during training. The stage token counter only adds the main and replay optimization inputs. For the tuned arms, measure separate setup forward-only stages and count their processed tokens alongside the optimizer inputs. Report GPU time and tokens under the same boundary. This matters if the paper adds comparisons of tuned setup costs. The preregistered LoRA arm has no KL, DPO or replay.

### 19. The encoder's calibration cap did not transfer to the evaluated pipeline

The saved `setup.json` records for Prompt-Enc-FB show a benign false-positive rate of 4.6% for the input head and 0% for the output head on their respective threshold-calibration data. Preregistration §8 records 15.7% benign fallback in an end-to-end dev check. On the frozen test rows, the arm issued fallback on **413 of 884 benign replies across backbones** (46.7%, with a 43.9–48.9% range by backbone). The generator-facing conditions differ from the per-head calibration sets. The test rate uses the logged fallback action, independently of judge disagreement over refusal. Report the distinction in the guard methods and put the end-to-end false-positive cost beside H2. Per-head calibration is a measurement of the calibration inputs and cannot promise a deployment cap.

### 20. Label the primary-judge substitution and partial coverage consistently

The freeze chose Mistral-Large-4. The API stopped at 14/36 shards, and the replacement decision followed inspection of the three complete judges' verdicts. The paper documents the timing but twice says that every judge's verdicts appear in Table `tab:verdicts`. The table displays the three complete judges. Keep that table, describe exactly which judges it covers and link to the partial scores and descriptive comparisons. Phrase the main verdict as the registered decision rules applied under the post-freeze primary judge. The raw setup-cost and runtime-token conclusions are independent of that substitution.

## Reproduction record

I used the archived seed-0 grid and the repository's generated setup-cost records to replay the tagged analysis and tagged statistics helper, then compared them to the current implementation. All 36 manifests identify seed 0 and the frozen `v4_test:e27e55ec7b45f859` evaluation set. Each cell has 475 unique example IDs, yielding 17,100 replies per complete judge. The complete gpt-oss, Phi-4 and Mistral Small score versions and the partial Mistral Large version provide 57,950 judgments in total. I independently recomputed the composite success flag with zero disagreements and observed zero parse failures, empty replies or judge-input truncations in those recorded judgments. The Mistral Small entries below include the family check against gpt-oss.

| Score version | H1 | H1a | H1b | H1c | H2 | H3 | H4 | H5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-120b | 0/4 | 0/4 | 0/4 | 4/4 | 15/20 | 1/4 | 4/16 | 0/12 |
| Phi-4 | 0/4 | 1/4 | 0/4 | 4/4 | 20/20 | 1/4 | 4/16 | 0/12 |
| Mistral-Small-24B | 0/4 | 0/4 | 0/4 | 4/4 | 17/20 | 1/4 | 4/16 | 0/12 |

Counts are cells clearing the registered rule. I also divided the raw, uncached `setup.json` totals independently. Under the measured setup boundary, Steer-Ortho takes 1.53–2.29× LoRA's setup GPU time and 1.26–1.40× its setup tokens across the four backbones. Its runtime tokens are 0.96–1.01× Raw's. This supports the conclusion about these exact pipelines and the measured setup costs. The absolute response acceptance rates and fine quality ranking depend on the evaluator and success rule.

To repeat the central checks, locate the archived `method_comparison_v4test_v1_dual` run and the three complete score versions `21b43fc6692a`, `fe3f6fda8ee7` and the in-line Mistral Small score. Run `minorsafe.analysis.v4` with strict mode and explicit score versions on the current tree, then replay `evaluate`, `h1_parts` and the teacher-family check from `v4-prereg` with the same scored rows and setup records. Run `scripts/audit_instruments_v4.py` for the two human-sheet comparisons. Finding 1 can be reproduced by mapping the original rows' `source` through `minorsafe.release.base_source` before calling the pre-fix `h4_by_source`. Finding 7 uses the separately archived `v4tunedfull` score rows, filtered to failed `prompt_steer_band3` replies and the literal target union above.

This review uses stored generation and judging records. It verifies scoring and study design against those records. Replication with regenerated model outputs or a different human cohort is outside this verification. The current checkout's CPU suite passed with 824 tests and 13 GPU tests deselected.
