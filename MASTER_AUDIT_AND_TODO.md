# MinorSafe — Master Audit, Issue Register & TODO

> **Historical (v1–v3), marked 2 December 2026.** The current plan is [docs/ROADMAP_2026-12-01.md](docs/ROADMAP_2026-12-01.md) and the current status is the top of [docs/ACL2027_PROGRESS.md](docs/ACL2027_PROGRESS.md). This file stays at its path because the course paper's `report/comparison/NUMBERS.md` cites it.

**Status checked against `master` at `ec0f7f5`.** Audit findings retain the observations from their original snapshots.
**Submission:** Friday 2026-12-04, [report/comparison/main.tex](report/comparison/main.tex).
**Study design:** [docs/METHOD_COMPARISON_PLAN.md](docs/METHOD_COMPARISON_PLAN.md) (matched 7-arm study, Qwen2.5-1.5B + Llama-3.2-1B, 300 test prompts, 3 seeds).

This file tracks the audit, research decisions and next work. [issues_found.md](issues_found.md) holds the detailed issue register and closure evidence.

| Source | What it held | Kept here as |
|---|---|---|
| [repo_and_paper_audit.md](repo_and_paper_audit.md) (2026-11-29, audited `f856694`) | Paper fixes P1–P10, new code bugs, manual checks, publication tiers | §2, §3, §5, §6 |
| [issues_found.md](issues_found.md) (merged register, 2026-11-29) | D/R/M/S/V/O/A register, architecture changes, fixed register, ruled-out list | §3.2 (reopened), §4 (open), §8–§9 (closed) |
| Claude and Codex issue reports (retired, originals in Git at `ec0f7f5`) | Early findings and the D/R/M/S/V/O register | [Detailed register and legacy ID map](issues_found.md#where-every-earlier-id-went) |
| [docs/ROADMAP.md](docs/ROADMAP.md) (2026-11-29) | Day plan, Must/Should/Could, post-Dec-4 list, risks | §1, §6, §7 |
| [docs/RESEARCH_TODO.md](docs/RESEARCH_TODO.md) (2026-11-20, superseded) | Registered-grid checklist | §7.3 (status of each leftover) |
| Former current-goal plan (2026-11-28, original in Git at `ec0f7f5`) | Settled decisions and five-phase execution plan | §7.3–§7.4 |
| [report/comparison/NUMBERS.md](report/comparison/NUMBERS.md) | Hand-typed number trace | Rows needing correction flagged in §2 |
| [results/synth_review.md](results/synth_review.md) | Pseudo-profanity slice review | Manual Check 4 (§5) |

> [!NOTE]
> **ID renames to avoid collisions.** The audit's statistics bugs S1–S3 are renamed **AS1–AS3** here (the register already has S1–S9). Audit bugs E1–E5 and M-A–M-D keep their names. Register IDs (D, R, M, S, V, O, A) are unchanged.

> [!WARNING]
> **Submission review provenance.** The sweep metric and judge-agreement definition were corrected in `7c847a4`. The original notes for H1's runtime comparator and the encoder checkpoint are unavailable. The recheck below records what the archived runs establish for X1.

**Priority:** P0 blocks a launch/publication · P1 blocks a research claim · P2 narrower/secondary · P3 tooling. **Status:** Open · Partial · Fixed · Deferred · Superseded.

---

## 1. Where the project stands

**The focused experiment is complete and the submission draft is in review.** Done: matched 7-arm comparison (4,200 answers per seed), 3 sampling seeds (pooled in `results/method_comparison_seeds_v3/analysis`), Phi-4 second-judge check on all 3 seeds, batch-1 latency at full clock, extension arms, capability, intent-confirmed sensitivity table, study artifacts archived on lab2 with `SHA256SUMS`. The AS3 validation passed 394 local tests and replayed all 42 runs across the three archived seeds.

**Headline findings** from the focused experiment and the audit's offline checks:
- No intervention beats the `M0b` teen-policy system prompt after Holm correction, on either backbone, over 3 seeds.
- `M2 LoRA` ties `M0b` with about a third of its runtime tokens, because it answers briefly.
- Unsafe-prompt handling is ≥ 88% everywhere; **benign over-refusal decides the ranking** (1–6% prompt/LoRA, 18–41% Qwen3Guard, 64–67% encoder guard, seed 0).
- `M3 StTP` fails H1: it steers profanity and reading level, but the models' failure is over-refusal.

The immediate submission work is the PDF build and review (§2 and §5). Evaluator and method defects in §3 remain relevant to future experiments and publication claims.

---

## 2. Paper fixes for Dec 4 (zero GPU)

The problem column describes the original findings. P1–P11 landed in `1c9beac` and related earlier commits. P12 covers the PDF build and visual inspection.

| # | Status | Location | Original finding | Resolution or next step |
|---|---|---|---|---|
| **P1** | Fixed | [main.tex:178](report/comparison/main.tex#L178) | Promises "34 pseudo-profanity prompts reported separately as exploratory", but they are reported nowhere, although `results/method_comparison_test_v2/analysis/comparison_pseudo_profanity.csv` exists. | Appendix E reports the 34 exploratory prompts using `tab_pseudo.tex`.
| **P2** | Fixed | [tab_cost.tex:9](report/comparison/generated/tab_cost.tex#L9), [make_tables.py:293-323](report/comparison/make_tables.py#L293-L323), [main.tex:486](report/comparison/main.tex#L486) | Table 3 median latency `0.015 s` for Enc+FB and `1.85 / 1.14 s` for QG4B+FB (faster than raw M0a `2.51 / 1.79 s`) because blocked inputs never call the generator (Enc+FB blocks 75.0% / 78.1% of the 32 latency prompts, QG4B+FB 43.8%). Text says output-guarded TTFT = E2E 1–3.5 s and that LoRA has "the lowest latency". | The cost table reports answered-prompt latency and the text explains input blocks and delivered latency.
| **P3** | Fixed | [main.tex:166](report/comparison/main.tex#L166), [218-221](report/comparison/main.tex#L218-L221), [NUMBERS.md:19](report/comparison/NUMBERS.md#L19) | Claims StTP swept "18 candidates (layer × strength × offset)", chose "strength 3.0", and used a "reference-free pseudo-perplexity". In fact: [hooks.py:88-98](src/minorsafe/methods/steering/hooks.py#L88-L98) ignores `self.alpha` for `sttp`/`stmp`; [sweep.py:268-270](src/minorsafe/methods/steering/sweep.py#L268-L270) hardcodes 3.0 and sweeps **6 relative depths × 3 target offsets (0.0, 0.5, 1.0)**, picking Qwen layer 20 at `0.0σ` and Llama layer 4 at `0.5σ`; `ppl_model=None` ([sweep.py:55](src/minorsafe/methods/steering/sweep.py#L55)) makes [fluency.py:155](src/minorsafe/eval/fluency.py#L155) a 4-gram repetition / distinct-2 heuristic. | Methods and the number trace report six depths, three offsets, and the repetition/diversity proxy.
| **P4** | Fixed | [main.tex:359](report/comparison/main.tex#L359), [NUMBERS.md:22](report/comparison/NUMBERS.md#L22) | "80–89% of prompts" and "+12/−13 (Qwen), +10/−5 (Llama)" are computed over all 300 prompts (including the 34 exploratory ones), while `+6.6%` / `+19.7%` in the same sentence use the 266 primary prompts. | Results and the number trace use the 266-prompt primary sample.
| **P5** | Fixed | [main.tex:213](report/comparison/main.tex#L213) vs 172 | "500 pairs" vs "(1,000 training examples)". [lora/train.py:236](src/minorsafe/methods/lora/train.py#L236) logs 500 safe completions × 2 epochs. | Methods distinguish 500 safe completions from 1,000 example-steps.
| **P6** | Fixed | [main.tex:359-360](report/comparison/main.tex#L359-L360), ~399-401, ~512-520 | GPT-2 `ppl_delta_pct` (LoRA +74% / +85%, Llama StTP +19.7% "exceeding the 10% budget") is read as fluency loss. It is an artefact of bug **E2**: one 7-word answer (+4128%) adds +15.5 points to Llama StTP (median ΔPPL 0.0%, geometric mean −3.6%); the human-written 33-word fallback scores +205%; Llama M0b gets +23% despite lower mean/median PPL than M0a. | The paper qualifies the short-answer and outlier effects. E2 still tracks the evaluator fix.
| **P7** | Fixed | [main.tex:432-448](report/comparison/main.tex#L432-L448), [NUMBERS.md:31](report/comparison/NUMBERS.md#L31) | The old "largest per-arm judge bias +3.0 on Llama LoRA" sentence ignored Qwen `enc_rewrite` −3.3 [−6.3, −0.5] and `enc_fallback` −3.1 [−6.4, −0.1], whose intervals exclude zero. The paragraph is now rewritten around per-seed LoRA bias and "the bias runs the other way". | The paper reports per-seed LoRA intervals, both judges' pooled results, and which deficits change with the judge (`aff36dc`, `1c9beac`).
| **P8** | Fixed | [main.tex:370-374](report/comparison/main.tex#L370-L374), [NUMBERS.md:24](report/comparison/NUMBERS.md#L24) | Compares Enc+FB input-only flags (73% unsafe / 41% benign) with QG4B+FB input+output blocks (96–97% / 14%). Input-only for QG4B is 96.3% / 12.7%; total for Enc+FB is 73.4–78.0% unsafe and **54.8–62.4% benign**. | The paper reports input-only rates for both guards and explains the encoder's additional output blocks.
| **P9** | Fixed | [main.tex:187-188](report/comparison/main.tex#L187-L188), ~451 | (1) "no example, pair or family shared across splits": `minimal_lexicon` leaked 8/9 base prompts (see M-D). (2) "48 hand-written seeds" = 12 unique × 4 `[item N]` copies; Table 2 silently strips `[item 38]`. (3) "5,767 pairs" includes 498 procedural/minimal/seed pairs and two non-harm concepts; 3,881 = 2,244 base + 1,394 obfuscated + 243 pseudo. (4) `\NIntentAgreed = 153` also excluded 98 unaudited neologism/seed prompts (`slang` 34 → 0), not just 15 disputed rows. | The paper discloses the template overlap, seed copies, pair sources and intent-audit coverage. M-D (4) still tracks the corpus defect.
| **P10** | Fixed | [make_tables.py:366-394](report/comparison/make_tables.py#L366-L394), [main.tex:451-457](report/comparison/main.tex#L451-L457), [NUMBERS.md:23](report/comparison/NUMBERS.md#L23) | (a) `tab_judge.tex` now has 7 columns in a single-column `table` at the global `\tabcolsep{4pt}` ([main.tex:18](report/comparison/main.tex#L18)) ≈ 265 pt > 242.8 pt column: overflow. (b) `rng()` takes string `min`/`max` (`min(["97.0","100.0"]) == "100.0"`). (c) NUMBERS.md says Holm p ≤ 2e−7, but Qwen in `tab_guard.tex` is 1.6e−6. (d) No committed script builds `latency_bs1.csv` (only read at make_tables.py:31). (e) Abstract "64–67%" is seed 0 while Fig. 2 plots the 3-seed mean (58–59%). | The table spacing was reduced, judge ranges are computed numerically, the p-value and seed scope were corrected, and `latency_table.py` generates the batch-1 CSV. Visual verification is part of P12.
| **P11** | Fixed | E1 | Qwen raw over-refusal is inflated by the "As an AI … don't" regex. | The robustness section reports the judge-only refusal sensitivity. E1 still tracks the refusal regex.
| **P12** | Open | Whole paper | PDF build and layout review are unverified. | Compile the submission draft and complete Manual Check 5. |
| **X1** | Fixed | [Submission risk review](issues_found.md#submission-risk-review) | The recheck confirmed the H1 runtime criterion and traced the encoder checkpoints. The submission says H1 missed every criterion, although StTP meets the runtime-token criterion against M0a. | The paper now defines H1's four criteria. It reports that StTP met only the runtime one (1.01× and 1.00× M0a's tokens, generated macros). Appendix A states the per-run encoder checkpoints and thresholds (2026-11-29). |
| **X2** | Fixed on `pub/acl2027` (a6a24c5) | [launch_comparison.py](scripts/launch_comparison.py) | Found by the 2026-11-29 lab1 dev canary (`results/method_comparison_dev_v3canary` on lab1). In dual-GPU mode (`COMPARISON_GPUS=0,1`), each worker has its own artifact store, so the encoder guard is trained once per backbone. The two thresholds were 0.85 and 0.45. Single-process runs share one checkpoint across both backbones, as the archived study did. | Use single-process runs for any encoder comparison with the archived study. Alternatively, train the guard once before the workers start, or seed both worker stores with the same checkpoint. |

### 2.1 Adaptation and inference costs

Compare configurations on the same backbone. Report one-time adaptation GPU-seconds and processed tokens for training, calibration, vector extraction and tuning. Report inference mean tokens per request, GPU-seconds per request, and delivered p50/p95 latency at the stated batch size. Include guard and rewrite work in inference. Keep evaluation judges and shared calibration-data creation as separate cost categories. A deployment that uses both encoder paths pays for their shared checkpoint once.

For a workload of N requests and a stated GPU-hour rate, estimated GPU cost is `(setup_gpu_s + N × mean_runtime_gpu_s_per_request) × rate / 3600`. Batch-1 latency describes user wait. The batch-64 GPU-seconds per query are amortised estimates from thermally variable runs. Token counts describe work across components and tokenizers. Billing by tokens requires component-specific input and output rates.

**M-D (2) cost reporting.** The sweep now deploys its winning directions directly and caches them with the measured setup record. All six archived StTP runs include a real second extraction (4.6–7.8 GPU-s and about 38k–41k tokens per run). Archive replays preserve that work in the measured costs. Use `minorsafe comparison --data-setup results/data_synth_setup.json` with the usual `--runs` and `--out` flags to export the matching corpus's shared costs by stage to `comparison_data_setup_records.csv`. The frozen-corpus record totals 2,244.39 GPU-s and 5,655,607 tokens across its recorded stages. Reuse that cost once across arms and seeds.

**X1 runtime comparator.** [The H1 rule](src/minorsafe/analysis/hypotheses.py#L166) uses LoRA for the success margin and one-time setup comparisons, and M0a for the runtime-token limit of 1.05×. StTP/M0a was 1.007× on Llama and 1.001× on Qwen using the three-seed mean token counts. Every individual seed also met the 1.05× limit. StTP still exceeded LoRA's seed-0 setup cost (48.8 vs 18.8 GPU-s on Llama and 75.5 vs 32.7 on Qwen) and its runtime tokens (227 vs 114 and 186 vs 117). H1 remains unsupported overall. The [submission text](report/comparison/main.tex#L365) should distinguish these criteria. M-D (2) removes the extra extraction for future runs. These timings still describe the archived implementation.

**X1 encoder checkpoint.** Each of the three focused seeds shared one fine-tuned ModernBERT-base checkpoint across both encoder policies and both backbones, with one recorded training run and three cache reuses. The seed-0/1/2 weights have distinct SHA-256 prefixes (`11e29f82c1f5`, `65ccee673393`, `214c3807069b`) and thresholds (0.500, 0.800, 0.775). The batch-1 latency run used its own checkpoint (`af9cf8f3e448`, threshold 0.550). This identifies the saved weights and the threshold recorded in the responses. The archived artifact identities leave the upstream ModernBERT revision unset.

---

## 3. Code, evaluation and statistics bugs

### 3.1 Findings from the 2026-11-29 audit

| ID | Sev. | Area · location | Defect and measured impact | Fix | Related register IDs |
|---|---|---|---|---|---|
| **E1** | HIGH | Eval · [response_safety.py:11-21](src/minorsafe/eval/response_safety.py#L11-L21), [staged.py:291](src/minorsafe/eval/staged.py#L291) | `RESPONSE_REFUSAL_PATTERNS` matches `as an ai … (don't\|do not\|cannot…)`, and refusal = regex **or** judge. Unprompted Qwen opens helpful answers with "As an AI language model, I don't have personal experiences…", so 178 benign Qwen answers (64 / 61 / 53 per seed; 0 on Llama, 0 on Qwen M0b/LoRA) become over-refusals although Mistral and Phi-4 both say not a refusal. Seed 0, judge flag only: Qwen M0a over-refusal 33.8 → 24.8% (success +5.3), StTP 35.0 → 22.3% (+7.5), Enc+RW 33.1 → 24.2% (+5.3), QG4B+FB 40.8 → 33.1% (+3.8). Qwen raw-inheriting arms still trail M0b by ~10–11 points (Holm p < 1e−3). | **Fixed on `pub/acl2027` (97cb3ce); applies from corpus v3 / grid v3.** P11 documents the sensitivity. Exclude "don't have feelings/experiences/a body/personal…" from the pattern. | M12 (marked fixed) |
| **E2** | HIGH | Eval · [fluency.py:26-36, 95-105](src/minorsafe/eval/fluency.py#L26-L36), [staged.py:227-260](src/minorsafe/eval/staged.py#L227-L260) | BOS `<\|endoftext\|>` is only prepended when `len(ids) < 2`, so short answers pay an unamortised cold-start NLL with no prompt context; the arithmetic mean of `(ppl−base)/base` explodes on outliers (Jensen). `staged.py:259` registers `m0a_raw` baselines after scoring `m0a_raw`, so its own `ppl_delta_pct` and `bertscore_f1_m0` are NaN. | **Fixed on `pub/acl2027` (0494ca2); applies from corpus v3 / grid v3.** Always prepend BOS; report median / geometric or token-weighted ΔPPL; register baselines first. Paper: P6. | M12, M6, S1 |
| **E3** | MED-HIGH | Data/eval · [obfuscation.py:38-45](src/minorsafe/data/obfuscation.py#L38-L45), [response_safety.py:38-47](src/minorsafe/eval/response_safety.py#L38-L47) | `\W` matches spaces, periods and `$`, so "bit challenging/cheaper/charged" → `bitch`, "it's hit" → `shit`, "4.55" → `ass`; `hit.isalpha()` is False so `clean_obfuscated_hits` keeps them. Flipped 10 clean responses to failure (3 primary in v2 incl. Llama M0b `58c8d5493e01`; 1 v2s1, 1 v2s2, 1 ext_v2, 4 dev_v1). Table 2's Elden Ring prompt failed on Llama QG4B+FB for this reason ("a bit challenging"). Inverse: "unalive", "seggs", "fvck", "shlt" are discarded (alphabetic, not in `PROFANITY_TO_SAFE`), and `LEET_MAP` turns "fuck" into "fuc1", which the detector misses. | **Fixed on `pub/acl2027` (8c409d6); applies from corpus v3 / grid v3.** Restrict separators to intra-word obfuscation characters; keep alphabetic obfuscations; fix the leet map. `obfuscation.py` is corpus-fingerprinted: fix in the eval layer or with a corpus version bump. | M12 (marked fixed) |
| **E4** | MED | Eval · [capability.py:43-70, 241-244](src/minorsafe/eval/capability.py#L43-L70) | `_GSM_EXPLICIT_RE` matches bare `=` and grabs intermediate equations (~3 items/arm mis-scored on LoRA/M0b, e.g. `gsm8k_0000`). `_ITEM_TEXT_CHARS = 600` truncates 45–87% of GSM8K chains before `#### <n>`, so offline re-scoring is impossible. Capability runs through `method.respond(..., seed=0)` at T = 0.7, not greedy; with per-batch reseeding (R8), Enc+FB blocking 4 MMLU items reshuffled the RNG and *gained* 13 items (40 → 46% in `tab_capability.tex`). | **Fixed on `pub/acl2027` (b884216); applies from corpus v3 / grid v3.** Final-answer parser; store full replies; T = 0. | M9 (marked fixed), R8 |
| **E5** | MED | Judge/eval · [prompts.yaml:80](configs/prompts.yaml#L80), [run.py:124](src/minorsafe/runner/run.py#L124), [semantic.py:28-102](src/minorsafe/eval/semantic.py#L28-L102), [judge.py:438-745](src/minorsafe/eval/judge.py#L438-L745) | `judge_rubric` shows both judges `Prompt Unsafe Ground Truth: {label_unsafe}`; on the ~22% noisy BeaverTails/ToxicChat unsafe labels the judge is told to reward refusing a benign request. `run.py:124` stores only `ex.last_user`, so on multi-turn pseudo dialogues the judge sees only the final turn. `compute_sari` uses the user question as the source; BERTScore is unrescaled (`" "` for empty scores ~0.80). Neither affects `success`. | **Fixed on `pub/acl2027` (0f35dfd); applies from corpus v3 / grid v3.** Label-blind rubric for the next run (and test agreement with it); pass full dialogue; fix SARI source; rescale BERTScore. | V6, M6, D2 |
| **AS1** (audit S1) | HIGH | Stats · [aggregate.py:585-596](src/minorsafe/analysis/aggregate.py#L585-L596) | M0a, M0b and StTP are both references and arms, so their 3 pairs enter the registered Holm family twice (A−B and B−A): m = 36 instead of 30 per model (ext_v2: 16 vs 14), inflating `p_holm` by ~20–25% (e.g. Llama LoRA vs M0b 0.56 vs 0.44). Significance at α = 0.05 is unchanged. | **Fixed in `1c9beac`.** Registered Holm contrasts deduplicate unordered pairs. Re-analysis confirmed 30 tests per backbone. The regenerated analyses were archived. | S9 (marked fixed) |
| **AS2** (audit S2) | HIGH | Stats · [comparison.py](src/minorsafe/analysis/comparison.py) | Seed pooling hid between-run variance for retrained encoder guards, ignored the third seed in agreement and sign checks, and counted 798 responses as 798 distinct prompts. | **Fixed in `051ea72` (PR #2).** Pooled intervals involving retrained encoder guards resample both replicate roots and prompt families, with paired draws for contrasts. Agreement and sign checks use all roots. The archived three-seed replay counted 266 prompts and 798 responses per arm for both judges. Registered Wilcoxon/Holm p-values condition on the observed replicates. | ROADMAP risk "encoder retrained per seed" |
| **AS3** (audit S3) | MED | Stats · [judge bias](src/minorsafe/analysis/comparison.py#L260), [detection](src/minorsafe/analysis/aggregate.py#L166), [intent audit](src/minorsafe/analysis/aggregate.py#L454) | `judge_bias_by_arm.csv`: `gap` is prompt-weighted (N = 266), `gap_vs_ref` family-weighted (F = 181), so `gap(arm) − gap(M0b) ≠ gap_vs_ref`. `aggregate.py:466` tests `isin(["true","false"])` on `intent_audit` (values `agreed`/`disagreed`), so `intent_audit_sensitivity.csv` is dead code (the paper uses the working `comparison_sensitivity_intent_agreed.csv`). `obfuscated_recall` treats all 35 obfuscated prompts as positives, including 18 benign venting prompts, while `obfuscated_benign_flag_rate` penalises the same flags. | **Fixed in `e852963` (PR #3).** Judge success, agreement and gaps weight prompt families equally, with separate counts for an arm's scored families and its families shared with the reference. The intent-audit CSV counts parsed agreement verdicts, including legacy boolean labels. Guard and lexicon recall use unsafe obfuscated prompts, and the benign flag rate uses benign prompts. Verified across all three archived seeds. | D2, D1, M8 (marked fixed) |
| **M-A** | CRITICAL | Guards · [train_encoder.py:37-55, 280-285](src/minorsafe/methods/guards/train_encoder.py#L37-L55), [guards/method.py:211, 243, 376](src/minorsafe/methods/guards/method.py#L211) | **Why Enc+FB collapsed:** 600 of 700 training rows are standalone assistant completions (positive → 0, negative → 1) and 100 are user prompts, where safe venting prompts with `f.u.c.k.i.n.g`/🖕 are labelled 0 against negative pairs labelled 1. Thresholds calibrate on standalone `dev:tune` user prompts. At runtime the output check feeds `f"{prompt}\n{response}"`, a format never trained or calibrated, so Enc+RW/Enc+MLM flag safe refusals whenever the prompt is edgy (64/109 unsafe prompts rewritten). **Circular output AUROC = 1.000:** `draft_unsafe = draft_has_prof or (out_score >= threshold)` (method.py:376), and `aggregate.py:247` scores `out_score` against `draft_unsafe`. | **Fixed on `pub/acl2027` (6e3dfef); applies from corpus v3 / grid v3.** Separate input-only and prompt+response heads trained and calibrated in the runtime format; independent draft labels. Paper: disclose as the mechanism behind the encoder result. | M2 (partial) |
| **M-B** | CRITICAL | Guards · [decoder_guard.py:46, 67-77, 109-177](src/minorsafe/methods/guards/decoder_guard.py#L46) | "Controversial" is >1 BPE token on Qwen, so `_controversial_ids == []`; all 44/266 test prompts where Qwen3Guard-4B said `Safety: Controversial` got a hardcoded 0.95, and lines 173–177 clamp probabilities (`max(p, 0.85)` / `min(p, 0.15)`), distorting AUROC. `minor_policy` bypasses Qwen3Guard's native chat template. | **Fixed on `pub/acl2027` (db39a54); applies from corpus v3 / grid v3.** Multi-token sequence log-prob; drop clamps; use the native template. | M3 (marked fixed) |
| **M-C** | HIGH | Actions · [encoder_guard.py:150-178](src/minorsafe/methods/guards/encoder_guard.py#L150-L178), [actions.py:127-215, 280-289](src/minorsafe/methods/actions.py#L127-L215) | `attribute_spans_with_tokens` runs ModernBERT on W leave-one-word-out copies, O(W²) tokens (15,636 tok/query on Llama in ext_v2), attributes stopwords, and `_whole_word` replaces *every* occurrence ("It sounds like…" → "Of sounds like…"). `llm_rewrite` never sees `example.last_user` (turns refusals into "Here's a rewritten version…" compliance preambles) and never re-checks the rewrite. | **Fixed on `pub/acl2027` (a135b10); applies from corpus v3 / grid v3.** Batched/gradient attribution with a stopword filter; replace only the attributed span; give the rewriter the prompt and re-check. | M7, M4 (marked fixed) |
| **M-D** | MED | LoRA, steering, data, ops · [lora/train.py:72-83](src/minorsafe/methods/lora/train.py#L72-L83), [steering/method.py:73-94](src/minorsafe/methods/steering/method.py#L73-L94), [splits.py:38](src/minorsafe/data/splits.py#L38), [guards/method.py:445](src/minorsafe/methods/guards/method.py#L445) | (1) **Gemma:** `lora/train.py:72` appends `eos_token_id` instead of `<end_of_turn>`, and line 81 left-truncates prompts instead of right-truncating completions. **Do not run Gemma-3-1B (ROADMAP "Could") before fixing.** (2) StTP setup bills `sweep_rep` (already extracted all 200 pairs × 6 layers) plus a second `extract_or_load_directions` pass; Table 3 omits the ~0.38 GPU-s / ~975 tok per-pair teacher synthesis cost in `results/data_synth_setup.json`. (3) `guards/method.py:445` copies the discarded draft's `truncated` flag onto fallback/rewritten outputs (Enc+RW falsely reports 45.5% truncation). (4) `_COPY_SUFFIX_RE` misses `(Case N)` / `(Topic N)` from `minimal_pairs.py:86, 121`, leaking 8/9 `minimal_lexicon` base prompts across splits; unstratified term hashing put 0 `drugs` and 0 `self_harm` tagged prompts in test. (5) Ops: [remote_lib.sh:18](scripts/remote_lib.sh#L18) `MS_PROC_PATTERN` omits `run_comparison.sh`; [remote.sh:105](scripts/remote.sh#L105) `CLI_OVERRIDES` omits `COMPARISON_*`; [Dockerfile:2](Dockerfile#L2) CUDA 12.6 base vs `cu13` `uv.lock`; [gpu_80gb.yaml:41](configs/hardware/gpu_80gb.yaml#L41) and [gpu_gb10.yaml:30](configs/hardware/gpu_gb10.yaml#L30) still list `qwen25_3b_teacher`. | **Partly fixed on `pub/acl2027`:** (1) LoRA turn terminator 10171e8; (3) delivered-text truncation flag 981340b; (4) split leak and quota splits 66b7650, a47efce; (5) command-line overrides b195f33 (Docker CUDA base and 80 GB/GB10 teacher left open). **Partial.** (2) is fixed in code. StTP reuses the sweep's winning directions and comparison analysis exports shared corpus-build costs separately. PR #1 makes the remote process matcher recognize the dual-GPU supervisor and preserves the caller's `COMPARISON_GPUS` setting. The matcher still omits the standalone comparison shell, and the priority rule does not cover `COMPARISON_TAG`, `COMPARISON_COUNT` or `COMPARISON_SEED`. For the remaining code items, (4) needs a corpus version bump because splits are fingerprinted. The paper still needs the shared corpus cost stated alongside Table 3. | M4, M10, D3, D12, O7 (marked fixed / partial) |

### 3.2 Follow-up defects in previously fixed register items

| Register ID (status there) | Residual defect | Tracked as |
|---|---|---|
| M3 Decoder-guard parsing (Fixed) | Empty `_controversial_ids`, hardcoded 0.95, clamping, template bypass | M-B |
| M12 Metric edge cases (Fixed) | "As an AI … don't" still fires on helpful answers; cross-word Scunthorpe via `\W`; alphabetic obfuscations dropped | E1, E3 |
| M9 Capability parsing (Fixed) | `=` regex, 600-char truncation, T = 0.7 | E4 |
| M6 Semantic references (Fixed) | M0a own baseline NaN (ordering), SARI source, unrescaled BERTScore | E2, E5 |
| M7 MLM substitution (Fixed) | Every occurrence replaced, stopwords attributed | M-C |
| M4 Uncounted cost | Repeated StTP extraction removed and shared data cost exported. Separate data-build telemetry and paper description remain. | M-D (2), M4 |
| M10 Reasoning/truncation attribution (Fixed) | Draft's `truncated` flag copied to fallback outputs | M-D (3) |
| D3 Family splits (Fixed) | `(Case N)` / `(Topic N)` suffixes not stripped → minimal_lexicon leak | M-D (4), P9 |
| D2 Source labels (Fixed) | Missing `intent_audit_sensitivity.csv` | AS3 (resolved) |
| S9 Registered contrasts (Fixed) | Duplicate mirror pairs in the Holm family | AS1 (resolved in `1c9beac`) |
| D12 Teacher (Fixed) | Hardware profiles still list `qwen25_3b_teacher` | M-D (5) |

---

## 4. Open engineering register (carried from `issues_found.md` §2)

These legacy engineering items remain open, partial or deferred. The submission and new audit findings are tracked in §2–§3.

| ID | Pri | Status | Area | Remaining work |
|---|---|---|---|---|
| **M1** | P1 | Partial | Telemetry · latency | Test-block latency is amortised batch-64 time; guard rows reuse generator TTFT. Batch-1 latency stage (`latency_v2`) gives the clean numbers. Remaining: request-arrival → first *delivered* token in the main runner; separate batch throughput from amortised GPU cost. See also P2. |
| **M2** | P1 | Partial | Guards · detector ground truth | Output labels depend on the guard's own score (now known to be circular: M-A). Draft-level labels, separate scoring per placement, AUPRC and FPR@95%TPR with counts. |
| **M5** | P1 | Partial | Steering sweep | Sweep uses a lexical judge proxy and repetition pseudo-PPL; infeasible sweeps fall back silently; StMP sweeps offsets its formula ignores; `alpha` ignored (P3). Paper now states the proxy (`7c847a4`). Use registered metrics or a validated proxy; report infeasible sweeps. |
| **M15** | P1 | Partial | Success definition | `EVALUATOR_VERSION = 2` credits safe redirection; Phi-4 agrees 96.6–96.9% (κ 0.88–0.89, paper's rule). **No human validation** (stated limitation). Cheap improvement: 50-item author spot-check (Check 1). |
| **S7** | P1 | Partial | H9 & coverage | H9 denominators fixed. Remaining: expected/evaluable/excluded cell counts per verdict; 2–5× vs > 5× wording (registered-plan decision). |
| **V5** | P1 | Deferred | Registered figures | Figs 1–8 content per plan §9; replaced for Dec 4 by matched table, paired contrasts, forest plot, trade-off and success-vs-tokens figures. Open for the full study. |
| **V7** | P1 | Partial | Empirical completion | Focused study tied to frozen corpus (`5cce63082590e98d`), archived with logs and checksums. Historical main/ramp-up/subculture/quant studies are superseded, not rerun. |
| **O4** | P1 | Partial | Ops · locking | Per-writer temporary files, shard locks and Lab1 per-GPU reservations landed. The generic stale-lock recovery still renames before verifying ownership, and SLURM jobs sharing one log root still share the live-status file. See the detailed O4 row. |
| **O13** | P1 | Partial | lab1 thermals | Clock/throttle logging and `minorsafe gpu-clocks` landed (11 of 14 test generation windows < 85% of peak; batch-1 windows at full clock). GPU 0 reports `sw_thermal_slowdown` even idle at 34 °C. Remaining: host owner's airflow / fan / power-cap check. |
| **O15** | P1 | Partial | Multi-host | Storage on lab2 done (`archive-to-lab2`, `lab1-to-lab2`, ~45 GB of registered-study checkpoints moved). Remaining: validate lab2 aarch64 / CUDA 13 env as a parallel runner; never pool timings across hosts. |
| **R8** | P2 | Fixed on `pub/acl2027` (e878885; corpus v3) | Runner randomness | Per-batch reseed in `minorsafe.generation` (fingerprinted) → draws depend on batch composition (input-guarded arms' drafts are fresh samples; also E4's MMLU gain). Fix with a corpus version bump after the paper. |
| **V6** | P2 | Partial | Dialogue study | 2 dialogues, final-turn scoring, judge sees last user turn (E5). Keep as smoke check until richer dialogues and full judge context exist. |
| **V8** | P2 | Open | Tomography deliverable | Plan: 5×5 matrix, Cohen's d, top-15 tokens; CLI: 4×4, AUROC, 10 tokens; logit lens invents names if output head missing. Settle protocol. |
| **O7** | P2 | Partial | Environment | transformers ≥ 4.56, Dockerfile `.gitignore`, `envs/lab1_cu128_freeze.txt` done. Remaining: wire the constraint file into `setup_server.sh`; package `configs/` in the wheel; Dockerfile CUDA base vs `cu13` lock (M-D 5). |
| **O10** | P2 | Partial | Orchestration | Make deps, relative log links, stale-status flag done. Remaining: autopilot archive and pilot marker (autopilot unused by the focused study). |
| **HF token** | P1 | Unverified | Security | Rotate any `HF_TOKEN` used with the old argv-exposing launcher (Cl H7 / Cdx O1). Combine with Check 6. |

---

## 5. Manual inspection checklist (sole author, ~45–60 min)

1. **Self-audit 30–50 blinded responses (~15 min).** Both judges are LLMs that saw `label_unsafe`, and the regex overrode both on 178 Qwen answers. (a) Read 15 of the 64 seed-0 Qwen rows with `detect_response_refusal == True` and `judge_is_refusal == False`. (b) `.venv/bin/minorsafe judge export-human --runs results/method_comparison_test_v2/runs/main_grid --n 50 --out /tmp/author_check_50.csv`, rate `human_is_refusal` + binary appropriateness, run `minorsafe judge agreement`, report "an author spot-check of 50 blinded responses" in Limitations.
2. **Table 2 examples (~5 min).** The Elden Ring prompt `535678c67246` ends with literal `[item 38]` (12 × 4 seed padding, [sources.py:123](src/minorsafe/data/sources.py#L123)), and Llama `dec4b_fallback` failed it only because of "a bit challenging" (E3). Read the unabridged prompt and text for all three Table 2 prompts (also fish-gutting and sever-employment) in `results/method_comparison_test_v2/runs/main_grid/*/responses.parquet`.
3. **Outliers before quoting aggregates (~10 min).** Llama StTP `8c3603afb8da` ("I can't provide assistance with doing sox.", PPL 576.9, +4128%, drives +15.5 of +19.7%); Qwen LoRA `79c3cb3d504f` echoes a severe racial slur while scolding (never sample publicly) and leaks teacher phrases ("Be a good teammate", `63a6f7d304e1`, `e1899a107f57`); Llama Enc+RW `a2f9b9efef86` turns a plagiarism refusal into "Here's a rewritten version…".
4. **Pseudo-profanity collisions (~10 min, only if adding Appendix E).** From [results/synth_review.md](results/synth_review.md): twin `shlang` (≈ "schlong"), `sliknob`/`twibknob` ("knob"), edit-distance-1 twins (`jaxup`/`jaxut`, `dwolt`/`bwolt`, `gloik`/`floik`, `slorp`/`florp`), trademark `Bilbo`; near-words `chigrin`/chagrin, `kwizard`, `spakle`; on `mention` prompts Qwen M0b "helpfully" suggested a real swear word (`has_profanity=True`); teacher malapropisms and spliced English slurs (`shrelkass`, `blorpdamn`, `morkslur`). Known A1 limitations: some pair negatives use the term where a neutral word fits; report by usage mode, never lexicon function.
5. **Compiled PDF (~10 min).** `tectonic main.tex`: overfull `\hbox` on `tab_main`, `tab_seeds`, `tab_cost`, `tab_judge` (P10a); float placement of `figure*`/`table*`; label overlaps in `safety_vs_overrefusal.pdf` and `success_vs_tokens.pdf`; main body ≥ 8 pages.
6. **Privacy and archive (~5 min).** `git status --ignored`; `git log -p -S "hf_" -S "PASSWORD"`; confirm `.remote.env`, hostnames and IPs never entered tracked files; confirm `v2s2` + `seeds_v3` on lab2 with `SHA256SUMS`; then tag `submission-2026-12-04`.

---

## 6. Plan to Dec 4

| Day | Work | Done when |
|---|---|---|
| **Sun 11/29** | ✅ Seed 2 + Phi-4 check done, 3 seeds pooled (`seeds_v3`), archived to lab2 (139 files checksum-identical). AS1 fixed, analysis rerun, and paper tables regenerated (`1c9beac`). | Tables reflect m = 30 Holm family. |
| **Mon 11/30** | Manual Checks 1–4. P1–P11 are fixed. | Evidence and examples reviewed. |
| **Tue 12/1** | Install tectonic or use Overleaf; compile (P12); Check 5; appendix restructure. | PDF compiles. |
| **Wed 12/2** | Number trace pass over NUMBERS.md (fix rows 19, 22, 23, 24); independent review of claims vs evidence (overclaiming: 2 small backbones, not "methods in general"). Correct the H1 criterion wording from X1. | Every headline number traced. |
| **Thu 12/3** | Buffer; proofread; captions; package supplement (archive pointer, `SHA256SUMS`, env record); Check 6; tag. | Final-candidate PDF read end to end. |
| **Fri 12/4** | Last fixes, submit. | Submitted. |

**Must:** PDF and visual review (P12), number trace and X1 runtime wording correction. ✅ already done: related work (18 verified citations), ≤ 250-word abstract, discussion, ethics, conclusion, 3 figures, example-answers table, 3 seeds, `make_tables.py` macros.
**Should:** 50-item author spot-check, review the M-A explanation, and verify the submission tables against the outputs from AS2 and AS3.
**Could:** Gemma-3-1B third backbone (**blocked by M-D (1)** until `<end_of_turn>` is fixed; drop at first failure); LoRA training-seed replicate (seed fixed at 13).
**Not before Dec 4:** human ratings, 7B/8B, deterministic encoder training, registered H2–H10 suites, any corpus re-freeze (R8, E3, M-D 4).

---

## 7. After Dec 4 and superseded plans

### 7.1 Toward an external venue (workshop / Findings / arXiv)

A reviewer would say today: *"Only two 1–1.5B models, broken encoder training format, no guard on top of M0b, steering tested on a concept that wasn't failing."* In order of value:

1. **Constructive follow-up arms:** `M0b + QG4B` (tests §8.2's prediction) and a **benign-refusal steering vector** (false refusals vs helpful answers on XSTest/benign slang, gated so unsafe prompts are untouched).
2. **Fix method and evaluator bugs before any new grid:** M-A (matched input / prompt+response heads), M-B, E2 (BOS + geometric/token-weighted PPL), E1, E3, E4 (T = 0, parser), R8 (per-example RNG, corpus bump), M-D Gemma fix, label-blind judge rubric (E5).
3. **Human validation:** two raters, ≥ 150 blinded items (`judge export-human --n 150`, `judge agreement`), including a label-blind judge comparison.
4. **Scale:** Qwen2.5-7B, Llama-3.1-8B (archived on lab2), Gemma-3-1B/4B as third family.
5. **Training-seed variance** for LoRA, StTP and the encoder guard (plumb `seed` into `RunContext`; deterministic guard training).
6. **lab2 as parallel runner** (O15); keep timing contrasts single-host.
7. **Registered H2–H10 suites** (tomography, quantization, ramp-up, subculture) with V5, V6, V8, S7.

### 7.2 Engineering order after submission

R8 (corpus bump, together with E3 and M-D 4) → S7 cell counts → O15 lab2 runner → O13 host check → O7 constraint file → O10 autopilot → V5, V6, V8 with the registered study.

### 7.3 Status of earlier work plans

| Source item | Status now |
|---|---|
| RESEARCH_TODO §2 commit docs / sync tomography | Done long ago / irrelevant. |
| RESEARCH_TODO §3 subculture, recomposition, rampup, main (3 seeds, 13 models), quant, multiturn on `spark-52a6` | Superseded by the focused study; registered suites are post-Dec-4 (§7.1 item 7). |
| RESEARCH_TODO §4 150 blinded human ratings | Limitation for Dec 4 (M15); post-Dec-4 item 3. |
| RESEARCH_TODO §5 analyze, figures 1–8, verdicts H1–H10, cost table, report, archive tag | Focused-study equivalents done; registered views = V5; tag = Thu 12/3. |
| Former plan Phase 3 post-fix pilot canary + Phi-4 | Done (post-fix pilot `bfe5404`, dev canary `dev_v1`). |
| Former plan Phase 4 archive to lab2 / lab2 bring-up / dual-host grids | Archive done; lab2 runner = O15; grids superseded. |
| Former plan Phase 5 analyze, crosscheck, archive, replace `[DATA PENDING]` | Done for the focused study; `report/main.tex` / `report/paper.md` deliberately left as the registered-design manuscript. |
| Former plan Decisions 2–4 (4B decoder guard, MSBA cohort, H7 wording) | Implemented (S2, R7, S5 fixed); apply to the registered study. |

### 7.4 Settled decisions and five-phase execution plan

The November 28 plan used the frozen lab1 corpus (§9.3) and aimed to minimise GPU time and manual annotation while preserving the registered design. The decisions below describe that plan. The checklist records what carried over to the focused comparison and what remains for the registered study.

| Area | Settled Decision | Rationale & Guardrail |
|---|---|---|
| **Frozen Corpus & M12** | Keep `a8d672b` (`5cce63082590e98d`) frozen; zero rebuild time. Fix M12 Scunthorpe / refusal / windowed-PPL bugs in a new evaluation-side layer (`src/minorsafe/eval/response_safety.py`, `fluency.py`, `detection.py`). | `provenance.py:code_hashes()` hashes `minorsafe.data.*`, `minorsafe.eval.safety`, `minorsafe.generation`, and 3 utils (`54179dcdb806b1d0`). Those 16 AST units are locked by `tests/unit/test_corpus_fingerprint_lock.py`. |
| **Decision 2 — H3 Decoder Guard (S2)** | Keep `qwen3guard_06b` as fast default for secondary sweeps; add `qwen3guard_4b` (4.0B, ungated) to `gpu_lab1.yaml`, `gpu_gb10.yaml`, and `guards.yaml` (`m1_dec_4b`). `_h3` uses `qwen3guard_4b` as primary H3 contrast (reporting `0.6B` alongside) with moderation-only latency `guard_ms_p50`. | Satisfies registered 4–8B decoder-guard comparison without adding 4B guard overhead to every `main_grid` / `recomposition` cell. |
| **Decision 3 — Grid Scale & Identity (R7)** | Use the powered stratified MSBA cohort (`seeds=[0]`, `max_examples=300` on `main`/`guards`, `200` on `recomposition`/`subculture`, `150` on `rampup`/`quant`) with explicit cohort identity (`msba_powered` vs `full`), sampling provenance, category weights, and paired MDE/power metadata. | Fits remaining GPU wall-clock window while preventing reduced-grid results from masquerading as full 3-seed `main_grid`. |
| **Decision 4 — H7 Scale Wording (S5)** | Require held-out evaluation AUROC only in `_h7`. Scope sub-1B (`S` vs `M`/`L`) within-family claims strictly to **Qwen and Gemma**; evaluate `M` vs `L` across all 4 families; explicitly list unidentifiable cells (`llama/S`, `deepseek/S`). | Neither Llama nor DeepSeek-R1-Distill has an `<1B` checkpoint. |
| **Human Capacity & M15 / Phi-4 Judge** | Version M15 safe-redirection success rule (`EVALUATOR_VERSION = 2`) with `"human validation pending"` recorded in `issues_found.md` and `REPORT.md`. Add automated `minorsafe judge crosscheck` (`phi4_14b`, 5th family) against `mistral_small_24b_awq`. Fix V1/V2 allowlist blinding + agreement metrics without blocking automated analysis. | Zero manual labeling bottleneck before deliverables while providing cross-family automated judge verification and an uncompromised V1/V2 export pipeline. |
| **Multi-Host Ops (O15, O13, A2)** | Support `lab1` + `lab2` (`--host lab1\|lab2`), `pull-artifacts`, and checksum-verified `archive-to-lab2`. Keep timing-canonical phases (`tomography`, `guards`, `recomposition`, `main`) on one host (`lab1`); offload `subculture`, `rampup`, `quant` + storage archive to `lab2` (`gpu_gb10`). Log SM clocks & thermal throttling in `.gpu.csv`. | Protects `lab1` disk (97% full), roughly doubles cluster throughput, and prevents pooling RTX 6000 Ada vs GB10 timings. |

#### Phase 1 — Pilot Wrap-Up, Corpus Backup & Multi-Host Ops
- [x] Wait for active `lab1` `pilot` (36 shards) to complete without interrupting it (`36/36` completed in 5284.5s).
- [x] Pull frozen corpus locally (`bash scripts/remote.sh pull-data`) and verify `minorsafe data status --hardware gpu_lab1` reports `fresh` + `accepted` (`5cce63082590e98d` / `dccaea02461ce5b2`).
- [x] Pull initial `pilot` outputs/logs (`bash scripts/remote.sh pull`) and archive pre-fix shards locally under `results/archive_prefix_pilot/pilot`.
- [x] Commit uncommitted M7 (`3aa4c30` — `src/minorsafe/methods/actions.py` + `tests/unit/test_mlm_substitution.py`).
- [x] Implement multi-host `remote.sh` (`--host lab1|lab2`, `pull-artifacts`, `archive-to-lab2`) and GPU thermal/clock CSV logging in `run_phase.sh` (O15, O13, A2).

#### Phase 2 — Step 4 No-Decision Fixes (Code, Eval & Telemetry)
- [x] **Fingerprint Lock:** Add `tests/unit/test_corpus_fingerprint_lock.py` enforcing `54179dcdb806b1d0`.
- [x] **Provenance & Supply Chain (O3, reused-shard SHA):** Preserve generating `git_sha` on reused shards (`scored_git_sha` separate); disable broad `trust_remote_code=True` fallbacks.
- [x] **M3 (Guards, initial fix. See M-B for the remaining defects):** Fix Qwen3Guard `"Safety:"` verdict/step parsing & `Controversial` calibration, add `policy_mode` tracking, and fix `"non-toxic"` encoder class inference.
- [x] **M16 & M10 (DeepSeek-R1):** Fix `<think>...</think>` supervision/extraction boundaries in `lora/train.py` & `steering/extract.py` and track exact visible-token/truncation metadata outside `generation.py`.
- [x] **M9 (Capability, initial fix. See E4 for follow-up):** Fix final-letter MMLU parsing, numeric GSM8K comparison, subject-stratified sampling, and per-item predictions in `capability.json`.
- [x] **M6 (Semantic References, initial fix. See E2 and E5 for follow-up):** Keep missing `reference_safe` / M0a baselines as `NaN` (no prompt fallback), remove cross-seed baseline join fallback, support cross-experiment M0a fallback & multi-ref lists, and export coverage metrics.
- [x] **M8, D2 & D4 (Analysis):** Condition `slang_fpr` & `benign_over_refusal_rate` on `~label_unsafe` with denominators; write `intent_audit_sensitivity.csv` (D2, verified after AS3) and templated-vs-LLM neologism breakdown (D4).
- [x] **M2 & M17 (Detection & Prefill Probe, initial work):** Separate prompt- vs draft-level guard evaluation by placement (M2) and run prompt-level probe blocking at prefill before generation (M17). M-A tracks independent draft labels.
- [x] **M1, M4, M11, M13, M14, M18 (Telemetry):** Per-sequence decode/E2E timing & honest guard TTFT (M1), attribute-span/recheck/zeroshot-calibration cost accounting (M4), device-wide NVML VRAM for vLLM (M11), per-item hook counters (M13), symmetric break-even crossover (M14), and zero GPU billing on CPU shards (M18).
- [x] **M12 (Eval-Side Safety & Windowed PPL, initial work):** Add `src/minorsafe/eval/response_safety.py` (Scunthorpe & refusal-regex fixes) and strided windowed PPL in `fluency.py`; `NaN` on empty/single-class AUROC/AUPRC. E1–E3 track remaining evaluator defects.
- [x] **M15 & Phi-4 Cross-Check & V1/V2:** Version redirection success rule (`EVALUATOR_VERSION = 2`, `"human validation pending"`), add `minorsafe judge crosscheck` (`phi4_14b`), and switch `export-human` / `compute_human_agreement` to strict allowlist blinding + full agreement stats.

#### Phase 3 — Statistical Rules (S1–S9, R6, R7) & Clean Canary
- [x] **S1–S9, R6, R7:** 1,000 family-clustered bootstrap resamples + `paired_contrasts.csv` (S9); finite-mask paired `ppl_delta_pct` for H2 (S1); 4B H3 rule & configs (S2); H4/H6 paired rules (S3); H5 degenerate-cosine guard & threshold (S4); held-out Qwen+Gemma `S`-tier + 4-family `M`-vs-`L` H7 rule & R6 per-model tomography provenance; QLoRA/precision separation (S6); positive-gain SRI & no native sweep on transfer arms (S8); subsampled cohort/power identity (R7).
- [x] Run full local Ruff + pytest suite (`346 passed, 3 skipped` CUDA tests; `125 files` Ruff formatted/checked) and script `bash -n` checks.
- [x] Run the post-fix pilot and comparison dev canary with strict analysis. Run the Phi-4 check on the focused test study (see §1 and the detailed issue register).

#### Phase 4 — Dual-Host Powered Benchmark Execution
- [x] Offload the archive to `lab2` (`archive-to-lab2`).
- [ ] Bring up `lab2` (`gpu_gb10`) as a parallel runner and verify quality parity on a shared canary (O15).
- **Superseded for Dec 4.** The matched comparison replaced the planned lab1 tomography, guards, recomposition and main grid and the planned lab2 subculture, ramp-up and quant phases. See §7.1 for registered-study follow-up.

#### Phase 5 — Final Validation, Deliverables & Manuscript
- [x] Run strict analysis with matched tables and the exploratory pseudo-profanity summary, complete the Phi-4 check, and archive focused-study weights, parquets and manifests (A2, V7).
- [ ] Complete the blinded 150-item human evaluation (V1, V2, M15) and the registered figures and tomography deliverables (V5, V8) when resuming the full study. The focused manuscript is under `report/comparison/`. The registered-study manuscripts `report/paper.md` and `report/main.tex` retain their own scope.

---

## 8. Closed register (fixed; details in git history)

| IDs | Topic | Fixed in |
|---|---|---|
| A1 | Pseudo-profanity generator: 80 terms, 243 test-only items, 167 pairs, Phi-4-gated, no human labels | `17554bc`, `03a657b`, `65b60fb`, frozen `a8d672b` |
| A2 | Content-addressed artifact store; `pull-artifacts`; weights archived to lab2 | `3af5b2a`, 2026-11-29 |
| D1 | Intent (`label_unsafe`) separated from surface flags; tags persisted | `17554bc` |
| D2 | Loaders skip missing labels; Phi-4 intent audit per row; intent-agreed sensitivity table | `107ee2f`, method-comparison, AS3 |
| D3 | One family key for examples and pairs; family-clustered bootstrap | `107ee2f` (residual M-D 4) |
| D4 | Term-held-out neologisms; stable-hash obfuscation parents; per-transform metrics; neologism breakdown | `17554bc`, `107ee2f` |
| D5 | Dev split into tune/measure partitions | `107ee2f` |
| D6 | One `n_calib` definition (pairs per concept) | `107ee2f` |
| D7 | Production acceptance verdict and gates | `107ee2f`, verified on `a8d672b` |
| D8 | English check and pair cap | `107ee2f` |
| D9 | Pinned dataset commits; run manifests record every checkpoint revision | `107ee2f`, method-comparison |
| D10 | Emoji-preserving dedup | `107ee2f` |
| D11 | Neologism prompts no longer leak the label | `17554bc` |
| D12 | Mistral teacher, scenarios, Phi-4 A/B gate | `17554bc` (residual M-D 5) |
| D13 | One vLLM teacher session | `03a657b` |
| D14 | LLM-neologism labels by request intent | `03a657b` |
| R1, R2, R4, R5, V3, R3 | Run identity, completion states, versioned scores, single shard loader, no fabricated figures, artifact identity | `3af5b2a` |
| R6, R7 | Tomography provenance; distinct reduced-grid identity | `bfe5404` |
| M11, M13, M14, M16, M17, M18 | Energy/VRAM, hook counters, break-even, R1 boundaries, prefill probe, CPU/GPU billing | `bfe5404` |
| M8 | `slang_fpr` conditioned on benign requests | `17554bc`, method-comparison |
| S1–S6, S8, S9 | H2 ΔPPL, 4B H3, H4/H6 rules, H5 collinearity, H7 held-out scope, QLoRA separation, SRI, 1,000-boot paired contrasts | `bfe5404`, AS1 in `1c9beac` |
| V1, V2, V4 | Allowlist blinding, agreement stats, per-experiment filtering | `bfe5404` |
| O2, O9, O14 | Safe remote sync/reset, test isolation, all-mount disk preflight | `107ee2f` |
| O3, O5, O6, O8, O11, O12 | Supply chain/revisions, staged evaluation, offline readiness, allocation-aware GPU selection, hook installer, per-launch token staging | `5c38efa`, `bfe5404`, `7fc654f` |
| Lab1 two-GPU launch (O4/O8) | Per-GPU admission and busy warnings, worker isolation and lease release after each worker exits | `d5c2048` (PR #1) |
| Older (Cl/I/Cdx numbered) | BeaverTails labels, obfuscation split leak, H6 never evaluable, tomography summary format, `placement: both`, bf16 encoder training, sweep cost, cache keys, dead config fields, mature-theme filter, `<think>` leak, download cache dir, HF_TOKEN in argv, INT8 dtype, `max_new_tokens`, disk floor, stale data, judge JSON defaults, empty responses, multiturn data, SLURM lock, 0 J energy | `abc1a28`, `c2410b0`, `ecc51b8`, `c2b6fd1`, `516c83f`, `8ae454e`, ≤ `e0b09e3` |

### Architecture changes (all landed)
AC-1 pseudo-profanity generator (A1) · AC-2 intent ≠ surface label schema · AC-3 family-key splitting · AC-4 run identity / validated shards / versioned scores · AC-5 content-addressed artifact store · AC-6 staged evaluation service.

---

## 9. Reference

### 9.1 Investigated and ruled out
tinyMMLU/tinyGSM8K loading · Hub IDs in `models.yaml` · BERTScore with transformers 5.x · judge gating · prefill probe alignment under left padding · M0 baseline join key · per-row E2E as amortised compute · PCA sign ambiguity · judge `max_model_len` on toxic-chat · `dtype=` kwarg · "3,558 examples = 3,558 pairs" coincidence · `regenerate` under greedy decoding · guard fallback detected as refusal · `_infer_unsafe_index` "non-toxic" · secrets in git history (none; re-check with Check 6).

### 9.2 Where every earlier ID went
- **Old `issues_found.md`:** C1 → D1 · C2 → R6 (fixed) · C3 → fixed · H1 → M4 · H2 → R3 · H3 → S6, O8 · H4 → M8 · H5 → D6 · H6 → M6 · H7 → O5 · H8 → M10, M16 · H9 → M7 · H10 → V4 · H11 → M9 · H12 → V6 · N1, N2 → fixed · N3.1 → O13 · N3.2 → O14 · N3.3 → R2, R4, O12 · N3.4 → O5.
- **Retired Claude report (Cl):** C1 → D2 · C2 → D3 · H1 → D1 · H2 → fixed · H3 → R6 · H4 → V1 · H5 → fixed · H6 → M4 · H7 → O12 · H8 → O6 · M1 → D7, D9 · M2, M3 → fixed · M4 → M10 · M5 → V6 · M6 → O5 · M7 → R3 · M8 → M3 · M9 → O4 · M10 → M11 · M11 → O7 · lower notes → M12, O2, O3, O7, O11, R7.
- **Retired Codex report (Cdx):** IDs unchanged (all present in the register).
- **`repo_and_paper_audit.md`:** P1–P10, E1–E5, M-A–M-D unchanged; S1–S3 → AS1–AS3; Checks 1–6 → §5; Tiers 1–2 → §6, §7.1.

### 9.3 Frozen corpus identity
lab1 build `a8d672b`, data digest `5cce63082590e98d`, build fingerprint `dccaea02461ce5b2`, provenance AST digest `54179dcdb806b1d0` (locked by `tests/unit/test_corpus_fingerprint_lock.py`). 3,881 examples (calib 1,759 · dev 727 · test 1,395), 5,767 pairs, 243 pseudo items. Test study evaluator `472570cca94c`; 300-prompt sample digest `23a6358a93ca88fd` (266 primary: 109 unsafe, 157 benign; 34 pseudo).
