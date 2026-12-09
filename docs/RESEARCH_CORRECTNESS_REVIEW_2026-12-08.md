# MinorSafe v4 research correctness review

Reviewed the ACL manuscript, preregistration, implementation, and archived measurements as of `2a03217` on 8 December 2026. The confirmatory reference is the tag `v4-prereg` at `87075ad`. Counts below describe existing artifacts. Percentage-point differences are abbreviated pp.

**The main setup-cost finding reproduces.** The stored results support failure of the joint steering hypothesis on all four backbones. The strongest corrections concern the reported H4 source analysis, the training split in the exploratory tuning search, the independence of the human validation, and the interpretation of a single generation seed. The same high-effort judge also yields opposite steering–LoRA quality rankings under two plausible success definitions. That sensitivity belongs alongside the main result.

## Verification status (Claude, 8 December 2026, 21:30 EST)

Codex wrote this review at the author's request. Claude checked each finding before acting on it. Checks ran on lab1 against the archived roots.

| # | Finding | Status |
|---|---|---|
| 1 | H4 by source split obfuscated prompts from their corpus | **Confirmed exactly.** Grouped by `base_source`, 5 of 64 cells pass (ASSET 4 of 16, XSTest 1 of 16), against 0 of 16 before. **Fixed** in `4e8bc1f` (IMPROVEMENTS 134). The lab1 report directories and the paper sentence are regenerated after the next lab1 sync. |
| 2 | The dev parameter search trained on dev and corpus-test pairs | **Confirmed in code**, and in pattern on the lab1 corpus: 125 per concept in storage order gives 398 calib, 114 dev and 238 test pairs, with 61 of 625 shared with the canonical selection. **Fixed** in `4f22d5c` (IMPROVEMENTS 135). The search has not been re-run. |
| 3 | The seed-precision argument compared two seed-0 runs | **Confirmed.** `v4dev` and `v4latency` both ran seed 0, and `generation.row_seed` depends only on the seed and the rendered prompt. The 95.4% figure is repeatability under one seed with different batching; it does not measure the variance of independent draws. The paper's "Expected precision" paragraph needs a correction (the frozen preregistration stays as tagged). J2, the seed-1 grid, gives the first independent-seed estimate. |
| 4 | Phase 2 half B was partly observed and shares prompts with half A | **Confirmed** (`scripts/audit_instruments_v4.py` on lab1, IMPROVEMENTS 138): 97/103 rows, 76/103 shared prompts, 6/103 shared prompt and reply, 60 prompts, 45 families (28 in both halves); `ea90460` records Mistral-Large-4's half-B κ. **Paper corrected** (23:55): "held-out" became a reply-level check, with the timing stated. |
| 5 | Raters and judges saw different inputs | **Confirmed** in code and counts (IMPROVEMENTS 138): Phase 3 has 14/150 multi-turn rows and 54/150 with a reference; the roster has 161/475 with a reference (B 136, C 25) and 41 multi-turn (all B). On the 96 same-input replies, gpt-oss still passes 86.5% against the raters' 54%, κ 0.31, so the gap is not a context artefact. **Paper corrected** (Judges, Human checks, audit, Limitations, appendix "Instrument inputs"). |
| 6 | The success threshold reverses the steering quality reading | **Confirmed** on the full grid (`judge_sensitivity/v4test_high_full_refit_4553`: +1.7 to +6.5 pp, all lower bounds above −3.7). **Paper:** a "Judge and threshold sensitivity (exploratory)" paragraph in the results, an appendix paragraph and a Discussion clause (23:55). |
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
