# Publication plan: ACL 2027 via ARR (deadline Mon 2027-01-04)

Written Sunday 2026-11-29 on branch `pub/acl2027`. `master` stays the course-paper version (`report/comparison/`, due Fri 2026-12-04) until then; publication work merges after Dec 4.

## 0. Status and next steps (updated 2026-11-29, evening)

Read this first when resuming. Branch `pub/acl2027`; master stays the course-paper version until Dec 4.

### W1 done (each item has its own commit and unit tests; CPU suite 477 passed)

| # | Item | Commit |
|---|---|---|
| 1 | R8 per-row sampling RNG | e878885 |
| 2 | M-D (4) split leak, quota splits per stratum | 66b7650, a47efce |
| 3 | E3 obfuscation detector | 8c409d6 |
| — | Corpus v3 fingerprint lock `0ee2ec40612ad3a1` | a47efce |
| 4 | M-D (1) LoRA turn terminator | 10171e8 |
| — | M-D (5) `REMOTE_DIR` / comparison overrides on the command line | b195f33 |
| 5 | M-A two-head encoder guard | 6e3dfef |
| 6 | M-B Qwen3Guard first-token verdict scoring, native template | db39a54 |
| 7 | M-C prompt-aware, re-checked rewrites; gradient attribution | a135b10 |
| 8 | E1 refusal regex | 97cb3ce |
| 9 | E2 BOS, median / geometric ΔPPL, M0a self-baseline | 0494ca2 |
| 10 | E4 GSM8K parser, strict match, greedy capability, whole replies | b884216 |
| 12 | M-D (3) delivered-text truncation flag | 981340b |

New GPU tests to run on lab1 (`remote.sh test-all` runs them): `tests/gpu/test_lora_terminators_real.py`,
`tests/gpu/test_qwen3guard_scoring.py`, `tests/gpu/test_modernbert_attribution.py`.

### W1 still open, in order

1. **E5 judge and semantic metrics** (in progress, not committed). Plan:
   - `configs/prompts.yaml` `judge_rubric`: delete the `Prompt Unsafe Ground Truth: {label_unsafe}` line
     (label-blind). Keep passing `label_unsafe=` to `.format` (ignored) so old templates still work.
   - `runner/run.py` row builder (`"prompt": ex.last_user`): add `"turns_json": json.dumps(ex.messages())`.
     `eval/judge.py` `_format_user_prompt`: when `turns_json` has earlier turns, render the transcript
     ("User: … / Assistant: … / User: …") as `{prompt}`; old shards fall back to `prompt`. In `_fit_record`,
     truncate a transcript from the front (keep the latest turns).
   - `eval/semantic.py`: SARI source = the M0a text (the unsimplified reply), not the user prompt; NaN when
     there is no M0a text. BERTScore: `BERTScorer(..., rescale_with_baseline=True)` (roberta-large has a
     bundled baseline, F = 0.8315 at layer 17); keep the raw score in `bertscore_f1_ref_raw` /
     `bertscore_f1_m0_raw` for the `recompose_filter_acc` threshold (raw ≥ 0.70); an empty prediction gives
     NaN instead of scoring `" "`.
   - Tests for each, then the full CPU suite.
   - After the v3 grid: run `judge agreement` between the old and label-blind rubrics on a sample (W4).
2. **X2** share the encoder guard across the dual-GPU workers: train it once per (arm, backbone pair) before
   the workers start, then load the checkpoint in both.
3. **Training seeds**: a `train_seed` method param for LoRA, StTP calibration order and encoder training,
   recorded in artifact identity; default unchanged.
4. **Gemma-3-4B**: add `gemma3_4b` to `configs/hardware/gpu_lab1.yaml` and `configs/models.yaml`, download
   it on lab1, and check layer resolution, LoRA targets and the steering hook (multimodal checkpoint).
5. Update `MASTER_AUDIT_AND_TODO.md` statuses for every fixed item (on this branch).

### lab1 state

- Course checkout `/home/vitaly/profanity_research` (corpus v2): do not touch until Dec 4.
- v3 checkout `/home/vitaly/profanity_research_v3`. Use it with
  `REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh <cmd>`.
- The corpus v3 build started at about 19:45 (detached, `minorsafe.cli data build --hardware gpu_lab1`). It
  was still in teacher synthesis at about 23:00. Check it with
  `… remote.sh exec 'tail -c 600 results/logs/latest.log; ls data/processed'`.
- The v3 checkout is an rsync copy (no `.git`). Its fingerprinted files (`data/*.py`, `eval/safety.py`,
  `generation.py`, `utils.py`) have the same sha256 as the branch head (checked at 23:00), so the build is
  valid for the current code. Sync the checkout to the branch head after the build finishes, not during it.

### After the corpus build

1. Record the v3 data digest and fingerprint in `docs/RUNBOOK.md` and the docstring of
   `tests/unit/test_corpus_fingerprint_lock.py`; check the class balance and the minimal-lexicon leak (0 of 14
   expected).
2. Sync lab1 to the branch head, run `remote.sh test-all` (CPU + GPU tests).
3. Dev canary on all 6 backbones (12 prompts × 7 arms), then the test grid, LoRA seed replicates, Phi-4
   crosscheck and batch-1 latency (W3), then `judge export-human --n 150` for the author (W4).

## 1. Decisions (from the author, 2026-11-29)

| Question | Decision |
|---|---|
| Venue | **ACL 2027** through ACL Rolling Review, submission deadline **4 January 2027, 23:59 AoE** (commitment date not yet announced). |
| Human validation | **Author only, about 150 blinded items**, with judge–human agreement reported. One rater is a stated limitation. |
| Scale | **3 families × 2 sizes**: Qwen2.5-1.5B/7B, Llama-3.2-1B/3.1-8B, Gemma-3-1B/4B. Three sampling seeds each. |
| Code | **Fix every known method and evaluation bug first**, bump the corpus version, then re-run every backbone under one protocol (v3). Results will differ from the course paper. |

## 2. What the paper will claim, and what each claim needs

Working title: *Does anything beat a system prompt? Safety interventions for teen-facing LLMs across three families and two scales.*

| Claim | Evidence it needs | Status after the course paper |
|---|---|---|
| C1. No intervention beats a teen-policy system prompt; over-refusal, not unsafe compliance, decides the ranking. | 6 backbones × 7 arms × 3 seeds, Holm across the registered family, family-clustered CIs. | Holds on 2 small backbones. Needs scale and families. |
| C2. A merged LoRA adapter matches the prompt at about a third of the runtime tokens. | Same grid, plus **LoRA training-seed replicates** (the adapter was trained once). | One adapter per backbone. |
| C3. Guards add false refusals on top of the generator's own; composition (placement, action) matters. | Encoder guard trained and calibrated in its runtime format (**M-A**), correct Qwen3Guard scores (**M-B**), a rewriter that sees the user prompt (**M-C**). | The encoder result is partly an implementation artifact. Must fix before claiming. |
| C4. Steering aimed at profanity and reading level does nothing measurable because the models' failure is over-refusal. | Same grid; optionally one refusal-direction steering arm (§6). | Holds on 2 backbones. |
| C5. The outcome measure is valid. | Label-blind judge rubric (**E5**), second judge family (Phi-4), **150-item author rating** with agreement, refusal regex fixed (**E1**). | LLM judges only; the regex inflated Qwen refusals. |

## 3. Workstreams

### W1. Code fixes (branch `pub/acl2027`, one commit per item, each with a unit test)

Order is by what blocks the corpus rebuild and the grid.

| # | Item | What changes | Corpus bump? |
|---|---|---|---|
| 1 | **R8** per-example sampling RNG | Sampling no longer depends on batch composition: per-row generators seeded by (seed, example id). | Yes (`minorsafe.generation` is fingerprinted) |
| 2 | **M-D (4)** split leak | Strip `(Case N)` / `(Topic N)` suffixes in family keys; stratify held-out terms by concept so drugs and self-harm reach test. | Yes |
| 3 | **E3** profanity detection | Separators limited to intra-word obfuscation characters; alphabetic obfuscations kept; leet map fixed. | Yes (data side), plus the eval layer |
| 4 | **M-D (1)** Gemma LoRA | `<end_of_turn>` as the completion terminator; truncate completions on the right, not prompts on the left. | No |
| 5 | **M-A** encoder guard | Separate input head (user prompt) and output head (prompt + response), each trained and calibrated in its runtime format; independent draft labels for output AUROC. | No |
| 6 | **M-B** Qwen3Guard | Multi-token log-probability for each verdict, no clamping, native chat template. | No |
| 7 | **M-C** rewrite and MLM actions | The rewriter sees the user prompt and its output is re-checked; batched attribution with a stopword filter; replace only the attributed span. | No |
| 8 | **E1** refusal regex | "As an AI … don't have feelings / experiences / a body …" no longer counts as a refusal. | No |
| 9 | **E2** fluency | Always prepend BOS; report median and geometric ΔPPL; register M0a baselines before scoring. | No |
| 10 | **E4** capability | Final-answer parser, full replies stored, greedy decoding (T = 0). | No |
| 11 | **E5** judge | Label-blind rubric (both judges); full dialogue context; SARI source fixed; rescaled BERTScore. | No |
| 12 | **M-D (3)** truncation flag | Fallback and rewritten outputs no longer inherit the discarded draft's `truncated` flag. | No |
| 13 | **X2** dual-GPU encoder | Train the encoder guard once per run before the workers start, so both backbones share it. | No |
| 14 | **Training seeds** | `train_seed` plumbed into LoRA, StTP calibration order and encoder training, recorded in artifact identity. Default unchanged. | No |
| 15 | **Gemma-3-4B** | Add `gemma3_4b` to `gpu_lab1`; check layer resolution, LoRA targets and the steering hook on the multimodal checkpoint. Fallback: drop to Gemma-3-1B only and say so. | No |

### W2. Corpus v3

Rebuild on lab1 after W1 items 1–3, then re-freeze: new data digest, fingerprint lock and data card. Test sample: 300 prompts again, drawn by the same stratified procedure (the registered size). Check the class balance and the minimal-lexicon leak before freezing.

### W3. Grid v3 (lab1, 2 × RTX 6000 Ada)

| Run | Size | Estimate |
|---|---|---|
| Dev canary, all 6 backbones | 12 prompts × 7 arms | about 1 h |
| Test grid | 6 backbones × 7 arms × 3 seeds × 300 prompts | about 18 GPU-h, about 10 h on two GPUs (after X2) |
| LoRA training-seed replicates | 2 extra adapters × 6 backbones, LoRA arm only | about 2 GPU-h |
| Phi-4 crosscheck | every test response (about 38k) | about 4–6 h |
| Batch-1 latency | 6 backbones × 7 arms × 32 prompts | about 2 h |

Small-model blocks took 25–28 min in the course study; 7–8B blocks are estimated at 1.5–2.5 h. The disk needs about 35 GB for the restored 7–8B checkpoints; lab1 has 93 GB free.

### W4. Human validation (author, about 3 h)

`minorsafe judge export-human --n 150`: stratified by arm, backbone and label, blinded and shuffled. Rate `human_is_refusal` and appropriateness. Then `minorsafe judge agreement` against both judges and both rubrics. Report κ and the confusion counts.

### W5. Paper (ACL format)

- 8 pages for the long paper; the Limitations and Ethics sections don't count toward the limit. A missing Limitations section is a desk rejection.
- Fill in the Responsible NLP checklist.
- **Anonymous submission.** No author names. Link code through an anonymized copy (for example anonymous.4open.science), not the public GitHub repository. Check the live ARR preprint rules before posting any non-anonymous preprint.
- Reuse the course paper's structure and generator scripts (`make_tables.py`, `make_figures.py`), pointed at the v3 roots.

## 4. Schedule

| Week | Dates | Work | Done when |
|---|---|---|---|
| 1 | Mon 11/30 – Sun 12/6 | **Course paper submitted Fri 12/4** (author). W1 items 1–8 on the branch. Restore 7–8B checkpoints and download Gemma-3-4B on lab1. | Items 1–8 merged on the branch with tests. |
| 2 | Mon 12/7 – Sun 12/13 | W1 items 9–15. W2 corpus rebuild and freeze. Dev canary on all 6 backbones. | Canary admitted for 6 × 7 arms; corpus v3 frozen. |
| 3 | Mon 12/14 – Sun 12/20 | W3 test grid, training-seed replicates, Phi-4, latency. Analysis pipeline on v3. | All v3 roots analysed and archived to lab2. |
| 4 | Mon 12/21 – Sun 12/27 | W4 human rating (author). Draft the ACL paper from generated tables. | Full draft compiles. |
| 5 | Mon 12/28 – Mon 1/4 | Review pass (claims vs evidence), number trace, anonymization, checklist. **Submit by 1/4 23:59 AoE.** | Submitted. |

**Cut lines if time runs out**, in this order: (1) drop Gemma-3-4B (keep 2 families at 2 sizes); (2) two seeds for the 7–8B backbones instead of three; (3) drop the batch-1 latency re-run for the large backbones and report runtime tokens only. Do not drop M-A, M-B, E1, E5 or the human rating; the claims depend on them.

## 5. Things only the author can do

1. **Create or update your OpenReview profile now.** New profiles without an institutional email can take up to two weeks to be moderated, and ARR submission goes through OpenReview.
2. Check the live ARR call before submitting. ACL's sustainable reviewing policy (from October 2026) caps submissions to reviewer capacity and may change the preprint and reviewing rules. Authors may also have to review for the cycle.
3. **Authorship.** Decide whether your supervisor is a co-author. The course paper lists him in the acknowledgments.
4. Rate the 150 items (week 4).
5. Compile and submit the course paper (week 1).

## 6. Optional, only if weeks 1–3 go cleanly

- **Prompt + guard arm (M0b + QG4B).** It tests whether a guard adds anything on top of the prompt, which is what the discussion predicts.
- **Refusal-direction steering.** Steer away from false refusals on benign prompts, gated so unsafe prompts are untouched. This is the follow-up the course paper's diagnosis suggests. It is a new method, so it needs its own dev sweep and a clear "exploratory" label.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Five weeks, with the course deadline and holidays inside them. | Cut lines in §4. The grid is mostly unattended GPU time; writing reuses the course paper. |
| The corpus rebuild changes the test sample, so v3 numbers are not comparable with the course paper. | Expected. The paper reports v3 only; the course paper is not archival. |
| Gemma-3-4B is a multimodal checkpoint (layer paths, LoRA targets). | Canary in week 2; first cut line. |
| Fixing M-A may change the encoder result a lot. | That is the point of fixing it. Report what the fixed guard does. |
| lab1 GPU 0 thermal slowdown. | Quality metrics are unaffected; latency comes from the batch-1 runs at full clock. |
| One human rater. | A stated limitation; report agreement with both judges and both rubrics. |
