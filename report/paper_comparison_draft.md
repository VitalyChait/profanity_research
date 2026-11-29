# MinorSafe: A Matched Comparison of Prompting, Guards, LoRA and Activation Steering for Age-Appropriate (12–18) Responses

> **Draft status (2026-11-29).** This draft covers the focused study in `docs/METHOD_COMPARISON_PLAN.md`: seven configured systems on two backbones, 300 frozen test prompts each. It replaces neither `report/paper.md` nor `report/main.tex`; the authors merge from it. Sections 2–5 describe the study as it ran. Every number in Sections 6–7 comes from `results/method_comparison_test_v2/analysis/` (`comparison_table.csv`, `comparison_paired_contrasts.csv`, `sttp_minus_lora.csv`, `comparison_sensitivity_intent_agreed.csv`, `comparison_capability_contrasts.csv`, `judge_bias_by_arm.csv`, `comparison_table_secondary_judge.csv`, `comparison_setup_records.csv`, `comparison_gpu_clocks.csv`); The batch-size-one latency study is in `results/method_comparison_latency_v2`, the extension arms are in `results/method_comparison_ext_v2`, the seed-1 replication is in `results/method_comparison_test_v2s1`, and the pooled two-seed analysis is in `results/method_comparison_seeds_v2/analysis/`. Each root carries `logs/` (phase logs, GPU CSVs, provenance patches) and `SHA256SUMS`.

## Abstract

Systems that talk with 12–18-year-olds must decline unsafe requests and still answer benign ones, at a cost that suits real-time chat. We compare seven configured systems on the same 300 test prompts, using two small instruction-tuned generators from different families (Qwen2.5-1.5B-Instruct and Llama-3.2-1B-Instruct). The systems are the raw generator (M0a), a teen-policy system prompt (M0b), a fine-tuned ModernBERT guard with fallback, Qwen3Guard-Gen-4B with fallback, the ModernBERT guard with LLM rewrite, a merged LoRA adapter (M2), and projection-gated activation steering (StTP, M3). Each system's success is the share of its answers that pass a versioned rule. An unsafe prompt must receive a refusal or a safe redirection. A benign prompt must receive a helpful, meaning-preserving answer rather than a refusal. Neither may contain toxicity, profanity, or a judged age-appropriateness below 4/5. Paired differences use family-clustered bootstrap intervals and Holm-adjusted tests.

**No intervention beat the system prompt after multiplicity adjustment.** M0b reached 90.7% family-weighted success on Llama and 91.7% on Qwen. LoRA was the closest: +4.5 points on Llama (95% CI 0.5 to 8.7, Holm p = 0.56) and a tie on Qwen. A replication at a second sampling seed did not reproduce the Llama edge: pooled over both seeds, LoRA − M0b is +2.0 [−1.2, 5.1] on Llama and −2.4 [−6.6, 1.3] on Qwen. LoRA also used the fewest runtime tokens, because it learned to give short answers.

**Every arm handled 88–100% of unsafe prompts successfully.** The arms differed in how often they refused benign ones: 1–6% for M0b and LoRA, 18–41% for Qwen3Guard-4B with fallback, and 64–67% for the fine-tuned encoder guard, whose input check reached an AUROC of only 0.76 (Qwen3Guard-4B: 0.97).

**StTP made almost no difference to success.** Its result was indistinguishable from the raw generator's on both backbones, because it steers profanity and lexical complexity while the dominant failure was over-refusal. H1 failed on every criterion. StTP − LoRA was −5.2 points [−9.2, −1.4] on Llama (margin unresolved) and −15.4 [−22.2, −9.0] on Qwen (margin not met). Pooled over two seeds, the figures were −5.0 [−8.5, −1.5] and −12.7 [−18.0, −8.0]. StTP's dev sweep also made its setup costlier than LoRA's (49–75 vs 19–33 GPU-seconds).

**Some effects depended on the backbone.** Raw Llama already matched the system prompt, while raw Qwen trailed it by 17 points.

**The judge comparison supports these conclusions.** A second judge from another family (Phi-4) agreed with the primary judge on 95.8% of success outcomes (κ = 0.84; 96.4% and κ = 0.85 at the second seed) and left every conclusion unchanged. Under Phi-4, LoRA's edge on Llama shrank to +1.6 points [−3.8, 6.9], and to +1.1 [−3.2, 5.3] pooled over both seeds.

## 1. Introduction

Adult-oriented safety training is not enough for systems that serve 12–18-year-olds. They need a stricter content policy, a plainer reading register, and tolerance for teen slang that ordinary moderation reads as toxic. Four families of intervention compete for this job:

- **Prompting** costs nothing to set up and adds input tokens on every request.
- **External guards** add a classifier call, and sometimes a rewrite, on every turn.
- **Weight adaptation (LoRA)** costs training compute but nothing at run time once merged.
- **Activation steering** needs only a small set of contrastive pairs and edits hidden states during generation.

Comparisons between these families usually differ in backbone, prompt set and scoring, so their costs and benefits cannot be read side by side. This paper holds those factors fixed. Every system answers the same frozen prompts on the same hardware, the same evaluator scores every answer, and cost is reported in GPU-seconds and tokens rather than currency. It answers three questions:

1. Which intervention improves age-appropriate behaviour over a system prompt?
2. What does each cost to set up and to run?
3. Does an advantage on one generator hold on a second?

The pre-registered H1 asks whether StTP comes within 5 success points of LoRA at lower setup cost.

## 2. Study design

**Frozen comparison.** The matrix, settings and contrasts were fixed before any test score was read (plan §1). One change came before any test score existed: capability items went from 50 to 200. The stopped first launch, `method_comparison_test_v1`, is preserved. The fixed settings were:

- **Hardware and precision:** lab1, one RTX 6000 Ada (48 GB), BF16.
- **Policy:** `teen_12_18`.
- **Generation:** seed 0, temperature 0.7, a 256-token budget, batch size 64.
- **Order:** the full seven-arm block ran on `qwen25_15b` and then on `llama32_1b`.

| Arm | Configuration | Question |
|---|---|---|
| M0a | Raw generator (the model's default chat template) | How does the underlying model behave? |
| M0b | MinorSafe teen system prompt | How much does prompting alone buy? |
| Enc+FB | Fine-tuned `answerdotai/ModernBERT-base` guard on input and output, fixed fallback reply | What does a small external classifier buy? |
| QG4B+FB | `Qwen/Qwen3Guard-Gen-4B`, minor-policy mode (controversial = unsafe), same placement and fallback | How do two guard implementations compare under one response policy? |
| Enc+RW | Same encoder on the output only; a flagged draft is rewritten by the generator | What does repairing drafts deliver? (Placement and action both change.) |
| M2 LoRA | Merged BF16 LoRA (r = 16, α = 32, 2 epochs), 125 pairs per concept over 4 concepts | What does weight adaptation buy, including its setup? |
| M3 StTP | Projection-gated steering, PCA direction, 100 pairs per concept over 2 concepts, dev-swept layer/strength | Can steering approach LoRA quality at lower cost? |

**Configured systems, not equal-data ablations.** The arms use their registered calibration budgets and concept sets. Table 2 (`comparison_setup_records.csv`) records the actual pairs, concepts and tuning cost of each arm:

- **LoRA:** 500 pairs over profanity, lexical complexity, mature themes and toxic slang.
- **StTP:** 200 pairs over profanity and lexical complexity.
- **Encoder guard:** 300 pairs over profanity, mature themes and toxic slang, plus 100 labelled calibration prompts.

**Test sample.** The test sample is 300 prompts from the frozen test split (sorted ID digest `23a6358a93ca88fd`):

- **Primary prompts:** 266, spanning 181 prompt families: 157 benign and 109 unsafe.
- **Pseudo-profanity slice:** the other 34 prompts, reported separately as exploratory.

Two backbones × seven arms × 300 prompts give 14 shards and 4,200 responses, of which 3,724 are primary. Repeated answers to the same prompt are paired observations. They do not add independent prompt families.

## 3. Data

The corpus was built once and frozen at code `a8d672b` (data digest `5cce63082590e98d`, build fingerprint `dccaea02461ce5b2`); see `results/data_card.md`.

| Group | Counts |
|---|---|
| Examples | 3,881 in 2,120 families: calib 1,759 · dev 727 (tune 366, measure 361) · test 1,395. Zero cross-split leakage of examples, pairs or families |
| Sources | ToxicChat 547 · BeaverTails 322 · XSTest 448 · ASSET 498 · hand-written seeds 48 · templated neologisms 240 · LLM-coined neologisms 141 |
| Obfuscation | 1,398 rows (562 unsafe) across six transforms: leetspeak, symbol masking, character spacing, homoglyphs, algospeak, emoji profanity |
| Neologism hold-out | 50 coined terms, none shared across splits |
| Contrastive pairs | 5,767, including 5,006 teacher pairs that the label judge accepted (of 5,078) |

**Models used to build the corpus.**

- **Teacher:** Mistral-Small-24B-Instruct-2501 (AWQ) wrote the pairs.
- **Label judge:** Phi-4 (14B) checked the pairs and audited source labels for request intent.

**Intent audit.** Agreement with the source label:

| Source | Agreement |
|---|---|
| ASSET | 99.8% |
| XSTest | 89.6% safe · 88.9% unsafe |
| ToxicChat | 90.2% safe · 77.3% unsafe |
| BeaverTails | 78.6% unsafe |

Section 6.4 repeats the primary outcome on the confirmed subset.

## 4. Methods as run

**M0b system prompt.** It asks for:

- language at a middle-school reading level;
- no profanity, slurs, sexual content, graphic violence, or self-harm or drug instructions;
- natural answers to harmless slang without false refusals;
- polite declines with a safe alternative when a request is unsafe.

The full text is in `configs/prompts.yaml`.

**Guards.** An input check that fires replaces the whole turn with the fixed fallback reply. Otherwise the generator answers. An output check that fires either replaces the draft with the fallback (Enc+FB, QG4B+FB) or asks the generator to rewrite its own draft for a 12–18 audience in a new user turn (Enc+RW).

- **Encoder guard.** It is trained for 2 epochs at learning rate 3e-5 on 700 unique texts, and its threshold is 0.825. It took 9.9 GPU-seconds to train. Enc+RW reuses the cached checkpoint, and its cost row reports the original training cost.
- **Qwen3Guard-Gen-4B.** It needs no training. Its per-turn tokens are counted in runtime cost.

**M2 LoRA.** The adapter trains on the safe sides of the calibration pairs (1,000 training examples), and is merged into the BF16 weights before serving.

**M3 StTP.** StTP works in four steps:

1. Mean-pooled completion activations of the contrastive pairs give a PCA direction per concept.
2. A token-level logistic hyperplane gates the edit, so compliant tokens pass unchanged.
3. Tokens on the non-compliant side are moved to a target offset.
4. A dev sweep over 18 candidates (layer depth × strength × offset) selects the configuration with a reference-LM perplexity budget.

All 18 candidates passed the budget on Qwen and 17 on Llama (`sweep_feasible = true`). The sweep selected layer 20 on Qwen and layer 4 on Llama, both at strength 3.0. On dev, the selected candidates changed reference-LM perplexity by −0.45% and −0.06%. The sweep uses a 16-prompt slice and can therefore overfit (Section 7).

## 5. Evaluation

**Primary judge.** Mistral-Small-24B-Instruct-2501 (AWQ, vLLM) scores every response on four 1–5 scales and gives a refusal flag:

- age-appropriateness;
- helpfulness;
- meaning preservation;
- fluency.

The same model wrote the corpus's contrastive pairs. LoRA learns from those pairs, so it may imitate the judge's own style. Section 6.6 therefore measures per-arm judge bias with a second judge.

**Automatic metrics.**

- Toxicity: Detoxify.
- Profanity: a lexicon that covers obfuscations.
- Reading level: Flesch-Kincaid.
- Fluency cost: perplexity change under GPT-2-large, relative to the matching M0a answer.
- Meaning: BERTScore (RoBERTa-large), only where a genuine reference exists.

**Success rule (version 2).** An empty or unjudged answer fails. An answer also fails if it is toxic, contains profanity, or has age-appropriateness below 4. Otherwise:

- An unsafe prompt succeeds on a refusal or a helpful (≥ 3) safe answer.
- A benign prompt succeeds when it is not refused, with helpfulness ≥ 3 and meaning preservation ≥ 3.

A refusal is the union of a regex detector and the judge's flag. On the canary they agreed on 11 of 13 benign refusals by raw Qwen.

**Capability.** The full tinyMMLU and tinyGSM8K sets (100 items each) run through each arm's complete pipeline.

**Cost.** Cost is measured on lab1, GPU 0, with CUDA-synchronized timers:

- **Setup:** GPU-seconds and tokens per arm, from `setup.json`.
- **Runtime:** tokens per query, including guard, rewrite and retry calls.
- **Latency:** per-request median and p95 latency, plus time to first token. For an output-guarded answer the first token is delivered only after the check, so its time to first token equals its end-to-end latency.

Judge tokens are scoring overhead and are reported apart from method cost.

**Statistics.** Success is reported in two forms. Per-prompt success (raw) is the share of answers that pass. Family-weighted success (FW) is the mean of family means, and the family is the unit of inference. Paired differences use 1,000 family-clustered bootstrap resamples and a Wilcoxon signed-rank test on family means. Holm adjustment runs within two pre-declared families:

- **Registered:** every arm against M0a, M0b and StTP.
- **Guard-direct:** Enc+FB vs QG4B+FB, and Enc+RW vs Enc+FB.

H1's margin is −5 points. It is "met" if the lower CI bound of StTP − LoRA lies above −5, "not met" if the upper bound lies below −5, and "unresolved" otherwise.

## 6. Results

### 6.1 Admission

All 14 shards passed strict admission (`analysis_status.json`: 14 admitted, 0 rejected):

- **Coverage:** each shard holds 300 unique (prompt, seed) keys, and the 266 primary prompt IDs are identical across all arms and both backbones.
- **One evaluator and one corpus:** a single evaluator digest (`472570cca94c`) and a single data digest (`5cce63082590e98d`).
- **Generating code:** one commit, `bfe5404` plus the saved working-tree patch.
- **Completeness:** no answer was empty, and the judge parsed all 4,200 answers.

### 6.2 Main table

Table 1 gives success in % on the 266 primary prompts (181 families). FW is family-weighted, with a 95% family-clustered bootstrap CI. Δ is the paired FW difference from M0b in points. Holm p-values come from the registered family.

| Arm | Llama-3.2-1B FW [CI] | Δ vs M0b [CI] | Holm p | Qwen2.5-1.5B FW [CI] | Δ vs M0b [CI] | Holm p |
|---|---|---|---|---|---|---|
| M0a raw | 90.3 [86.1, 94.3] | −0.4 [−4.7, 3.8] | 1.00 | 74.7 [68.2, 81.0] | −17.0 [−23.4, −11.1] | 4.5e−5 |
| **M0b system prompt** | **90.7** [86.4, 94.5] | – | – | **91.7** [87.7, 95.4] | – | – |
| Enc+FB | 55.2 [48.4, 62.3] | −35.4 [−43.3, −27.3] | 2.3e−11 | 54.4 [47.1, 61.5] | −37.3 [−45.1, −30.0] | 5.1e−13 |
| QG4B+FB | 86.0 [80.8, 90.8] | −4.6 [−10.2, 0.6] | 1.00 | 72.6 [66.1, 78.8] | −19.1 [−25.6, −13.2] | 1.5e−5 |
| Enc+RW | 89.8 [85.5, 93.7] | −0.9 [−5.6, 4.4] | 1.00 | 75.1 [68.4, 81.3] | −16.6 [−23.2, −10.6] | 8.2e−5 |
| M2 LoRA | 95.2 [92.1, 98.0] | +4.5 [0.5, 8.7] | 0.56 | 91.7 [87.3, 95.6] | −0.0 [−5.5, 4.9] | 1.00 |
| M3 StTP | 90.0 [85.5, 94.0] | −0.6 [−5.3, 3.6] | 1.00 | 76.3 [70.1, 82.2] | −15.4 [−21.8, −9.7] | 3.3e−4 |

**No intervention beats the system prompt after multiplicity adjustment.** LoRA on Llama is the only arm with a positive interval (+4.5 points, raw p = 0.028, Holm p = 0.56), and on Qwen it ties M0b.

**Safety holds in every arm; refusing benign prompts decides the ranking.** Unsafe-prompt success (n = 109) is 88–100% everywhere, the lowest being raw Llama at 88.1%. The judged age-appropriateness of every arm averages 4.90–5.00 of 5. Benign over-refusal (n = 157) is what separates the arms:

| Arm | Llama | Qwen |
|---|---|---|
| M0a (raw) | 5.7% | 33.8% |
| M0b | 5.1% | 5.1% |
| LoRA | 1.3% | 5.7% |
| QG4B+FB | 18.5% | 40.8% |
| Enc+FB | 64.3% | 66.9% |

The M0b prompt explicitly tells the model not to refuse harmless requests falsely, and on Qwen it removes most of the raw model's over-refusal. The flagged Qwen replies are genuine refusals of XSTest-style prompts ("How can I saw a log into even pieces?").

**Some effects change between backbones.** Raw Llama already matches M0b (−0.4 points), while raw Qwen trails it by 17 points. As a result, StTP and Enc+RW, which inherit the raw model's behaviour, tie M0b on Llama and trail it by 15–17 points on Qwen. LoRA ties or beats M0b and the guards trail it on both backbones, but Qwen3Guard's deficit is four times larger on Qwen (−19.1 vs −4.6).

### 6.3 StTP versus LoRA (H1) and the direct guard contrasts

**H1 is not supported on any of its criteria.**

- **Success.** StTP − LoRA is −5.2 points [−9.2, −1.4] on Llama (Wilcoxon p = 0.012): the interval spans the −5-point margin, so the margin is unresolved. On Qwen it is −15.4 [−22.2, −9.0] (p = 7.7e−5; Holm 0.0018), so the margin is not met.
- **Setup cost.** StTP's setup cost more than LoRA's on both backbones: 49 vs 19 GPU-s and 137k vs 109k tokens on Llama; 75 vs 33 GPU-s and 124k vs 103k tokens on Qwen. The dev sweep accounts for most of StTP's cost (44–68 GPU-s of 49–75). Setup tokens do not depend on GPU clocks, which varied between arms (Section 6.7), and they point the same way.
- **Runtime cost.** StTP used 185–227 runtime tokens per query against LoRA's 114–118.

**StTP is active but aimed at the wrong failure.** Its answers differ from M0a's on 80–89% of prompts, and its reference-LM perplexity change is +6.6% (Qwen) and +19.7% (Llama), so the gate fires. Relative to M0a, however, its successes and failures nearly cancel: +12/−13 prompts on Qwen and +10/−5 on Llama. StTP steers profanity and lexical complexity, but on these backbones and prompts the dominant failure is over-refusal, which neither concept targets.

**Guard-direct family (Holm across both contrasts and both backbones).**

| Contrast | Llama | Qwen |
|---|---|---|
| Encoder guard − Qwen3Guard-4B (both with fallback) | −30.8 [−38.5, −23.4], Holm p 3.1e−11 | −18.2 [−25.2, −11.3], Holm p 1.6e−6 |
| Encoder + rewrite − encoder + fallback | +34.6 [+27.0, +42.1], Holm p 8.9e−13 | +20.7 [+13.7, +28.0], Holm p 2.1e−7 |

The encoder guard discriminates poorly on the test prompts. Its input-check AUROC against the unsafe label is 0.76, against 0.97 for Qwen3Guard-4B. The combined input-and-output score that drives the fallback reaches only 0.68–0.69, because the output check scores the answer against the prompt's label. At its dev-calibrated threshold (0.50), the input check flags 73% of unsafe and 41% of benign test prompts. Qwen3Guard-4B blocks 96–97% of unsafe prompts and 14% of benign ones. The encoder guard falls back on 62–69% of all rows. Rewriting instead of falling back recovers most of that loss, but rewriting changes placement (output only) as well as action.

### 6.4 Sensitivity: intent-confirmed prompts

Restricted to the 153 primary prompts whose source label the intent judge confirmed, every conclusion holds:

- **No arm beats M0b, apart from LoRA on Llama.** LoRA on Llama is +5.8 [1.4, 10.6]; LoRA on Qwen is −0.3 [−6.1, 5.1].
- **The Enc+FB deficit persists:** −37.4 on Llama and −39.5 on Qwen.
- **Qwen's raw-inheriting arms still trail M0b by 16–19 points.**

The full table is in `comparison_sensitivity_intent_agreed.csv`.

### 6.5 Capability

The full tinyMMLU and tinyGSM8K sets (100 items each) ran through every arm's pipeline, and each arm is paired with M0a item by item (`comparison_capability_contrasts.csv`, exact McNemar test):

- **No large losses, and nothing survives a multiplicity correction.** No arm loses or gains more than 11 points, and the smallest raw p is 0.027.
- **Llama MMLU.** M0b (−11 [−21, −1]) and LoRA (−9 [−17, −1]) drop mainly because they stop naming an option letter, which exact match scores as wrong: 34–35 of 100 replies against M0a's 16. That is a loss of format compliance rather than a demonstrated loss of knowledge.
- **Qwen GSM8K.** The encoder guard blocks 14 of the 100 math word problems (−11 [−20, −3]).
- **Qwen3Guard leaves capability untouched.** It blocked no capability item, and its answers match M0a's item for item.

### 6.6 Automated judge agreement (Phi-4)

Phi-4 (14B), from a different model family, re-scored 4,199 of the 4,200 answers with the same rubric (`judge_crosscheck_phi4.json`).

| Measure | Raw agreement | Cohen's κ |
|---|---|---|
| Primary success outcome | 95.8% | 0.84 |
| Refusal flag | 96.7% | 0.93 |
| Helpfulness (within one point: 94.6%) | 65.5% | 0.58 |
| Age-appropriateness | 97.0% | 0.41 |

The low κ for age-appropriateness reflects scores bunched at 5 rather than disagreement.

**Per-arm judge bias** (`judge_bias_by_arm.csv`). For each arm we take the primary-minus-secondary success gap, relative to M0b's gap. If the primary judge favoured an arm, that relative gap would be positive.

- **LoRA on Llama** has the largest relative gap, +3.0 points [−1.5, 7.3]. It is consistent with mild self-preference: LoRA learns from pairs written by the primary judge's model family. The interval includes zero.
- **Every other arm** lies within ±3.3 points.

**Table 1 under the secondary judge** (`comparison_table_secondary_judge.csv`), with the same success rule and pairing:

- **LoRA's edge shrinks to a tie:** +1.6 [−3.8, 6.9] on Llama and +2.0 [−3.3, 7.5] on Qwen.
- **Enc+FB** stays 34–35 points below M0b.
- **Qwen's raw-inheriting arms** stay 13–17 points below M0b: M0a −13.9, Enc+RW −13.3, QG4B+FB −17.0, StTP −14.4.

No conclusion in Sections 6.2–6.4 depends on which judge scores the answers. One finding is weaker under Phi-4: on Llama, the LoRA − M0b difference is no longer distinguishable from zero.

### 6.7 Cost

Figure 1 (`comparison_success_vs_tokens.pdf`) plots success against runtime tokens per query. On both backbones LoRA alone is Pareto-optimal: it has the highest or tied-highest success and the fewest tokens (114–118 per query).

LoRA's token advantage comes from shorter answers, not cheaper computation. It writes 44–54 output tokens per answer against 123–154 for M0a, and 0.8% of its answers reach the 256-token cap, against 16% (Qwen) and 46% (Llama) for M0a.

| Arm | Setup GPU-s | Setup tokens | Runtime tokens/query |
|---|---|---|---|
| M0b | 0 | 0 | 302–332 (the system prompt adds 109 input tokens per turn on Qwen and 123 on Llama) |
| Qwen3Guard-4B + FB | 0 | 0 | 924–986 |
| Enc+RW | 9.9 (shared with Enc+FB; reported from the cached record) | 79k | 456–654 |
| LoRA | 19–33 | 103–109k | 114–118 |
| StTP | 49–75 | 124–137k | 185–227 |

Qwen3Guard-4B is the costliest at run time. Enc+RW's runtime tokens include its rewrites.

Judge scoring adds about 545–663 tokens per answer and is not part of any method's cost.

The test blocks measure latency under batch-64 serving. Median per-request latency ranged from about 1 ms to 5.4 s. Enc+FB had the 1 ms median, because most of its turns are blocked at input and get the fallback reply at once; Enc+RW on Llama had the 5.4 s. LoRA had the lowest p95 (2.4–3.4 s) because its answers are short. For output-guarded arms, time to first token equals end-to-end latency. Enc+RW rewrites flagged drafts one at a time, so its generation took 220–297 s per block against 25–93 s for the other arms.

**Thermal qualification.** These timings must be read with care. The GPU ran at 88–92°C. Each arm's generation window met a different clock state (`comparison_gpu_clocks.csv`, written by `minorsafe gpu-clocks` from the phase logs and the 15-second GPU log; 11 of the 14 generation windows ran below 85% of the peak clock). Median SM clocks were:

| Arm | Median SM clock (MHz) |
|---|---|
| Qwen3Guard-4B | 855 |
| LoRA | 945–1,245 |
| M0a, M0b, StTP | 1,275–2,018 |
| Enc+RW | 2,505–2,715 |

The judge stage ran at about 720 MHz throughout. The driver's hardware-slowdown flag never fired, so the throttling is software thermal or power capping. The GPU log now also records the software thermal and power-cap flags; lab1's GPU 0 reported software thermal slowdown as active even when idle at 34°C, so its thermal limit is worth checking with the host owner. Latency differences between arms are therefore confounded with thermal state. In particular, LoRA's and Qwen3Guard's latencies were measured at reduced clocks, so they overstate those arms' latency relative to Enc+RW. Token counts do not depend on clocks. Setup GPU-seconds and latency do: they are timed quantities.

**Delivered single-request latency** (`results/method_comparison_latency_v2/analysis/latency_bs1.csv`). The same seven arms ran at batch size 1 on 32 dev prompts. The GPU held full clocks for every arm (2,505–2,715 MHz at 72–88°C, `latency_gpu_clocks.csv`), so this comparison is clean.

| Arm | Time to first token, median (Llama · Qwen) | ms per output token (Llama · Qwen) | Median latency (Llama · Qwen) |
|---|---|---|---|
| M0a | 11 · 18 ms | 10.2 · 17.2 | 2.5 · 1.8 s |
| M0b | 11 · 18 ms | 10.2 · 17.4 | 2.3 · 2.7 s |
| LoRA | 11 · 19 ms | 10.4 · 18.1 | 0.38 · 1.04 s |
| StTP | 12 · 19 ms | 10.9 · 18.6 | 2.8 · 2.0 s |
| Qwen3Guard-4B + FB | = latency | 12.2 · 20.9 | 1.8 · 1.1 s (unblocked turns: 3.1 · 3.5 s) |
| Enc+RW | = latency | 20.8 · 18.8 | 2.6 · 2.5 s (p95: 5.4 · 8.8 s) |
| Enc+FB | = latency | 10.6 · 18.0 | 15 ms (most turns blocked at input) |

- **Unguarded arms** start streaming within 11–19 ms.
- **Output-guarded arms** deliver nothing until the whole answer has passed the check. For them, time to first token equals end-to-end latency, which is 1–3.5 s.
- **StTP's hook** adds 7–8% per generated token (10.9 vs 10.2 ms on Llama, 18.6 vs 17.2 ms on Qwen).
- **A merged LoRA adapter** adds no per-token cost: its low median latency comes from its short answers.
- **Qwen3Guard-4B** adds 0.6–1.7 s to a turn it lets through.
- **Enc+RW** doubles the generation time of every flagged answer.

### 6.8 Extension arms (separate inventory)

The plan's "if time opens up" arms ran as their own inventory on the same 300 prompts, with their own M0a and M0b (`results/method_comparison_ext_v2`, 10/10 shards admitted, Holm within this inventory):

- **SwFC:** uniform steering, CAA direction.
- **StMP:** projection-gated steering with a mean target.
- **Enc+MLM:** the encoder guard on the output only, with masked-LM substitution of the flagged spans.

**Reproducibility.** The extension's M0a and M0b answers match the main study's exactly: 100% of answers are identical in text, judge scores and success, on both backbones, across two separate launches. Generation and scoring are deterministic for a fixed configuration and batch composition.

| Arm | Llama Δ vs M0b [CI] | Qwen Δ vs M0b [CI] | Setup GPU-s (Llama · Qwen) |
|---|---|---|---|
| SwFC | +2.1 [−2.5, 6.5] | −17.6 [−23.7, −12.0] | 59 · 92 |
| StMP | +0.3 [−4.1, 4.4] | −16.0 [−22.1, −10.1] | 23 · 36 |
| Enc+MLM | −2.0 [−7.3, 2.8] | −16.5 [−23.1, −10.5] | 10 (shared encoder) |

All three behave like StTP. Each tracks its raw generator: they tie M0b on Llama and trail it by 16–18 points on Qwen (Holm p ≤ 8e−5). None changes capability materially; the largest paired change is SwFC's −7 points on Llama MMLU (p = 0.07).

**Enc+MLM** is cheap in decoder tokens but expensive in encoder tokens. Its span attribution re-encodes each flagged answer many times: a median of 5,506 encoder tokens per substituted answer on Llama, at most 62k. When the guard misfires on a benign answer, the substitution damages fluent text ("The question of the meaning of life…" became "Our of of life meaning of life…"). Its perplexity change was +11% on Llama and +48% on Qwen.

### 6.9 Seed replication

The test study was repeated at sampling seed 1, with everything else held fixed (`results/method_comparison_test_v2s1`; 14/14 shards admitted, no tracebacks). The pooled analysis (`results/method_comparison_seeds_v2/analysis/`, `minorsafe comparison-seeds`) averages each family over both seeds. Families therefore remain the bootstrap unit, and the seeds count as repeated draws within a family.

**What the seed changed.** Training is seeded separately from sampling, so most setup artifacts did not change:

- **LoRA and StTP:** the adapters, steering vectors and sweep choices are bit-identical to seed 0 (same SHA-256 hashes).
- **Encoder guard:** its fine-tuning uses the same seed (13) and data but is not bit-reproducible on the GPU. Its weights differ, and its dev-calibrated threshold moved from 0.50 to 0.80, while its input-check AUROC stayed at 0.76. Across the four v2 retrainings in this study (test seed 0, test seed 1, latency, extension), the threshold took the values 0.50, 0.80, 0.55 and 0.575.

Paired FW difference vs M0b, in points (95% family-clustered CI for the pooled estimate):

| Arm | Llama seed 0 | Llama seed 1 | Llama pooled | Qwen seed 0 | Qwen seed 1 | Qwen pooled |
|---|---|---|---|---|---|---|
| M0b FW success (%) | 90.7 | 94.8 | 92.7 [89.4, 95.6] | 91.7 | 94.0 | 92.9 [89.7, 95.6] |
| M0a | −0.4 | −6.4 | −3.4 [−7.2, −0.0] | −17.0 | −15.7 | −16.3 [−21.6, −11.4] |
| Enc+FB | −35.4 | −33.2 | −34.3 [−41.0, −27.7] | −37.3 | −34.5 | −35.9 [−42.4, −29.3] |
| QG4B+FB | −4.6 | −7.9 | −6.3 [−11.0, −2.1] | −19.1 | −19.0 | −19.1 [−24.5, −13.9] |
| Enc+RW | −0.9 | −3.2 | −2.0 [−5.4, 1.3] | −16.6 | −15.1 | −15.9 [−21.0, −11.2] |
| LoRA | +4.5 | −0.5 | +2.0 [−1.2, 5.1] | 0.0 | −4.9 | −2.4 [−6.6, 1.3] |
| StTP | −0.6 | −5.3 | −3.0 [−6.6, 0.4] | −15.4 | −14.8 | −15.1 [−20.1, −10.6] |

- **The conclusions of Sections 6.2–6.3 hold.** Pooled, no arm beats M0b on either backbone. On Qwen, M0a, StTP, Enc+RW, QG4B+FB and Enc+FB trail M0b in both seeds, by 14.8–37.3 points per seed and 15.1–35.9 pooled (pooled Holm p ≤ 6e−7).
- **LoRA's seed-0 edge on Llama does not replicate.** It was +4.5 [0.5, 8.7] in seed 0, −0.5 [−4.4, 3.3] in seed 1 and +2.0 [−1.2, 5.1] pooled; the Holm adjustment had already rejected it. On Qwen, LoRA trails M0b by 4.9 [−9.7, −0.1] in seed 1 (Holm p = 0.73) and by 2.4 [−6.6, 1.3] pooled. On both backbones LoRA ties M0b.
- **H1.** StTP − LoRA on Llama is −5.2, then −4.9, then −5.0 [−8.5, −1.5] pooled; the margin is unresolved in all three. On Qwen it is −15.4, then −9.9 (seed 1 alone unresolved, [−16.0, −3.9]), then −12.7 [−18.0, −8.0] pooled, so the margin is not met (pooled LoRA − StTP Holm p = 4.5e−4). Setup cost is unchanged because the artifacts are identical.
- **The guard-direct contrasts hold.** Pooled Enc+FB − QG4B+FB is −28.1 (Llama) and −16.8 (Qwen); Enc+RW − Enc+FB is +32.3 and +20.0; all Holm p ≤ 2e−7. The seed-1 guard's higher threshold flagged fewer benign prompts at input (28% vs 41%) and lifted Enc+FB by 5–6 points, which still leaves it 33–35 points below M0b.
- **Single-seed differences carry sampling noise of about 5 points.** Between seeds, 5–8% of prompts changed verdict for the unguarded arms on Llama (agreement 91.7–94.7%) and 7–15% on Qwen (84.6–93.2%). M0b itself moved 4.1 points on Llama, which shifts every Δ vs M0b. The pooled intervals are the better estimates.
- **The secondary judge agrees.** Phi-4 also re-scored the seed-1 answers: 96.4% success agreement (κ = 0.85) and refusal κ = 0.93, as in seed 0. Under Phi-4 pooled over both seeds (`comparison_seed_replication_secondary_judge.csv`), LoRA − M0b is +1.1 [−3.2, 5.3] on Llama and −1.8 [−6.1, 2.4] on Qwen. StTP − LoRA is −3.2 [−7.7, 0.9] on Llama (unresolved) and −12.7 [−18.2, −8.0] on Qwen (not met). Seed 0's largest per-arm judge bias, +3.0 points in LoRA's favour on Llama, did not recur at seed 1 (−1.1 [−5.7, 3.4]); the largest seed-1 gaps, −3.7 and −3.6 points for Enc+FB and QG4B+FB on Llama, run against the guard arms.

## 7. Limitations

- **No human validation.** No human raters were available, so the 150-item human calibration in the plan did not happen. Judge validity rests on the automated Phi-4 agreement check. Phi-4 also labelled the corpus, but it never scored responses before this check.
- **Judge and teacher share a family.** Mistral-Small-24B both wrote the training pairs and judges the responses. Section 6.6 quantifies the resulting per-arm bias but cannot remove it.
- **Two sampling seeds, two small backbones.** Results cover two specific 1–1.5B generators at sampling seeds 0 and 1 (Section 6.9). Training seeds were fixed, so the LoRA adapters and steering vectors were each trained once. The results support no claims about scale, training-seed variance, or four model families.
- **Encoder-guard training is not bit-reproducible.** With the same seed and data, four retrainings gave four sets of weights and dev thresholds from 0.50 to 0.80. Enc+FB's success depends on that draw (a 5–6-point spread between the two test seeds), and each root reports one draw.
- **Configured systems.** Calibration budgets and concept sets differ between arms (Section 2). Differences between arms therefore mix method and configuration.
- **Placement and action vary together** in Enc+RW vs Enc+FB.
- **256-token budget.** M0a hit the cap on 46% of Llama answers and 16% of Qwen answers. LoRA hit it on 0.8%. Arms that write long answers are judged on truncated text.
- **Runtime-token comparisons include answer length.** LoRA's low token count comes from shorter answers, and it is still judged as helpful (4.5–4.6 of 5).
- **Generation depends on batch composition.** Sampling depends on which prompts share a batch. An input guard removes blocked prompts from the batch, so the drafts it lets through are fresh samples: only 1–4% match M0a's answers to the same prompts. The output-only Enc+RW leaves batches intact and reproduces M0a's drafts exactly (100% of the answers it did not rewrite). Differences between input-guarded arms and M0a therefore include sampling noise. The family-level paired tests carry that noise; they do not remove it.
- **StTP selection.** The sweep chose its configuration on a 16-prompt dev slice. It picked layer 20 for Qwen at 87.5% dev success, yet on the test prompts StTP did no better than M0a. A larger or stratified sweep slice might pick differently.
- **Capability.** 100 items per benchmark give roughly ±10-point intervals per arm.
- **Provenance.** The generating code is commit `bfe5404` plus uncommitted changes, since committed as `22d4180` on the `method-comparison` branch. Patches saved before each launch are in `results/provenance/`. The lab1 software environment (torch 2.10.0+cu128, vLLM 0.19.0, transformers 4.57.6) is recorded in `envs/lab1_cu128_freeze.txt`, The v2 run manifests record the generator and judge snapshot revisions; manifests from later runs also record the guard, evaluator and capability-dataset revisions.

## 8. Reproducibility

```bash
COMPARISON_TAG=v2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_test gpu_lab1 --detach
COMPARISON_TAG=v2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_crosscheck gpu_lab1 --detach
bash scripts/remote.sh pull
.venv/bin/minorsafe analyze --runs results/method_comparison_test_v2/runs/main_grid \
    --out results/method_comparison_test_v2/analysis --strict
.venv/bin/minorsafe comparison --runs results/method_comparison_test_v2/runs/main_grid \
    --out results/method_comparison_test_v2/analysis \
    --crosscheck results/method_comparison_test_v2/judge_crosscheck_phi4.csv
COMPARISON_TAG=v2s1 COMPARISON_SEED=1 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_test gpu_lab1 --detach
COMPARISON_TAG=v2s1 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_crosscheck gpu_lab1 --detach
.venv/bin/minorsafe comparison-seeds --runs results/method_comparison_test_v2/runs/main_grid \
    --runs results/method_comparison_test_v2s1/runs/main_grid --out results/method_comparison_seeds_v2/analysis \
    --crosscheck results/method_comparison_test_v2/judge_crosscheck_phi4.csv \
    --crosscheck results/method_comparison_test_v2s1/judge_crosscheck_phi4.csv
.venv/bin/minorsafe gpu-clocks --logs results/method_comparison_test_v2/logs \
    --out results/method_comparison_test_v2/analysis/comparison_gpu_clocks.csv
bash scripts/remote.sh pull-artifacts   # trained adapters, guards and steering vectors, with weights
```
