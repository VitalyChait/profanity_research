# Publication plan: ACL 2027 via ARR (deadline Mon 2027-01-04)

> **Superseded in scope, marked 2 December 2026.** The v4 [roadmap](ROADMAP_2026-12-01.md) replaced this plan, and §0 below is no longer the live status: see the top of [ACL2027_PROGRESS.md](ACL2027_PROGRESS.md). The file stays because `report/acl2027/run_lab1.sh` appends to it.

Written Sunday 2026-11-29 on branch `pub/acl2027`. `master` stays the course-paper version (`report/comparison/`, due Fri 2026-12-04) until then; publication work merges after Dec 4.

## 0. Status and next steps (updated 2026-12-01, 09:45 EST)

Read this first when resuming. The course paper is frozen on branch `V0` (`0218a32`). Every ACL change goes to `master` and `pub/acl2027` at the same commit, from the worktree `../profanity_research_acl`.

### Current status

- **Grid v3 is complete and frozen**: three seeds × 6 backbones × 7 arms, analyses regenerated and archived on lab2. The 1 December [v4 roadmap](ROADMAP_2026-12-01.md) labels v1–v3 exploratory and reframes the paper as a benchmark and diagnostic protocol.
- **v3r seed-0 replication** (author's choice of one grid) admitted 42/42 shards. Unchanged arms reproduced v3's reply texts 99–100%. The encoder guard did not, which item 26 fixed.
- **Fixes 17–28** are logged with status and test evidence in [IMPROVEMENTS.md](IMPROVEMENTS.md). They include the 300-item sheet, NaN LoRA adapters, template-aware caches, GB10 toolchain setup, deterministic encoder training, and a judge whose scores no longer depend on scoring order.
- **Held-out term sets** (lab2): 317 invented words and 383 coined terms in 940 examples (`data/unseen_terms`, digest `ab84604ee0c8b098`). No grid runs on them without a request.
- **Both GPU hosts** are synced to a clean commit and pass all 12 GPU tests.

Detailed log, with open issues and next steps: [ACL2027_PROGRESS.md](ACL2027_PROGRESS.md). The 29 November plan below is kept for reference. Handoff of the v3 fixes: `docs/archive/REVIEW_V3_FIXES_AND_NEXT_ACTIONS.md`, tag `acl2027-v3-review-2026-11-30`.

### W1 done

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
| 11 | E5 label-blind rubric, dialogue for the judge, SARI from M0a, rescaled BERTScore | 0f35dfd |
| 12 | M-D (3) delivered-text truncation flag | 981340b |
| 13 | X2 shared artifact store for dual-GPU workers; encoder guard trained once | a6a24c5 |
| 14 | Training seeds: `train_seed` for LoRA and encoder; `run_comparison.sh trainseed` | 97f8bef |
| 15 | Gemma-3-4B cached on lab1, with LoRA targeting the language model | 28d6edb |

New GPU tests to run on lab1 (`remote.sh test-all` runs them): `tests/gpu/test_lora_terminators_real.py`,
`tests/gpu/test_qwen3guard_scoring.py`, `tests/gpu/test_modernbert_attribution.py`.

### W4 preparation

- After the v3 grid, the rubric sensitivity check (W4): `minorsafe judge crosscheck --runs $T/runs/main_grid
   --secondary-model mistral_small_24b_awq --rubric judge_rubric_label_aware --n 600 --out
   $T/judge_rubric_sensitivity.json` re-judges a stratified sample with the label shown and reports agreement.
- The export accepts `--stratify method --stratify model --stratify label_unsafe` for the planned blinded sample.
  The private key selects the exact same responses for label-aware rejudging via `--sample-key`.
  `judge agreement --judge-detail` joins the author ratings to Phi-4 or label-aware Mistral verdicts and reports
  refusal confusion counts. The author must supply the ratings.

### lab1 state

- Course checkout `/home/vitaly/profanity_research` (corpus v2): do not touch until Dec 4.
- v3 checkout `/home/vitaly/profanity_research_v3`. Use it with
  `REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh <cmd>`.
- Corpus v3 is built and frozen (data digest `4cc883e01802a7ad`, fingerprint `db2f806876c296bf`; details in
  `docs/RUNBOOK.md`). The v3 checkout is an rsync copy (no `.git`); sync it to the branch head before the GPU
  tests and canaries.
- All six backbones, Qwen3Guard-4B, ModernBERT, Mistral-Small AWQ and Phi-4 are cached (about 41 GB free).
- The v3 checkout was synced to the branch head on 2026-11-29; `remote.sh test-all` passed there (490 CPU,
  12 GPU tests).
- **Running (started 2026-11-29 20:50 EST):** the v3 dev canary, six backbones × seven arms × 12 dev prompts,
  single GPU 0, output `results/method_comparison_dev_v3`. The Qwen2.5-1.5B block completed and the Llama-3.2-1B
  block reused its encoder checkpoint in the 21:09 EST log. Monitor with
  `REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh status`. Relaunch (it resumes) with
  `REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 COMPARISON_TAG=v3
  COMPARISON_MODELS=qwen25_15b,llama32_1b,gemma3_1b,qwen25_7b,llama31_8b,gemma3_4b bash scripts/remote.sh run
  comparison_dev gpu_lab1 --detach`.

### Publication execution log

- **Held-out term sets built.** 2026-12-01 03:34 EST. lab2 built 317 invented words and 383 coined terms in three generation rounds, above the 300-term minimum per slice.
- **v3r seed-0 replication admitted.** 2026-12-01 03:13 EST. Validated 42 shards of 300 rows at `088d3d2`. The comparison with v3 is in `results/method_comparison_test_v3r/analysis_v3_vs_v3r.csv`.
- **Blinded 300-item sample exported.** 2026-12-01. The author sheet is at `results/method_comparison_test_v3/human_eval_300.csv`; it replaces the 150-item sheet. Ratings are pending or skipped, per the roadmap.
- **v3 archived on lab2.** 2026-11-30 22:01 EST. Checksum-verified the frozen corpus, published runs, analysis outputs and trained artifacts on the second host.
- **Automated paper inputs generated.** 2026-11-30 22:00 EST. Generated ACL tables and figures from the admitted v3 results. Author agreement remains pending.
- **Blinded sample exported.** 2026-11-30 22:00 EST. The author sheet is available locally at results/method_comparison_test_v3/human_eval_150.csv. Ratings are pending.
- **Rubric sensitivity complete.** 2026-11-30 21:59 EST. Mistral re-scored a 600-response seed-zero sample with the source label visible.
- **Grid analyses complete.** 2026-11-30 21:59 EST. Generated strict per-root tables, pooled comparisons with both judges, physical-GPU clock summaries and the supplemental review tables.
- **Batch-one latency admitted.** 2026-11-30 21:55 EST. Validated all 42 latency shards using the 32 dev prompts.
- **Phi-4 crosschecks complete.** 2026-11-30 21:55 EST. Saved label-blind scores in all three test roots.
- **LoRA training replicates admitted.** 2026-11-30 21:55 EST. Validated both extra adapters on all six backbones using the seed-zero prompts.
- **Test seed 2 admitted.** 2026-11-30 16:30 EST. Validated 42 shards and 300 prompt responses per shard in the v3s2 root.
- **Test seed 1 admitted.** 2026-11-30 14:16 EST. Validated 42 shards and 300 prompt responses per shard in the v3s1 root.
- **Test seed 0 admitted.** 2026-11-30 01:25 EST. Validated 42 shards and 300 prompt responses per shard in the v3 root.
- **Dev canary passed.** 2026-11-29 22:36 EST. 42 admitted matched shards, 12 replies per shard, one shared encoder checkpoint and no tracebacks. Maximum rates across arms were empty 0.0%, truncation 100.0%, parse_failure 0.0%.
- **ACL working draft checked.** The anonymous ACL source, table and figure generators, and checklist are in `report/acl2027/`. The draft compiles without results and the report inputs require the v3 roster. The named lab1 sequence validates the canary before syncing and starting the test pairs.

### After the corpus build

1. Done: digest and fingerprint recorded, class balance and strata checked.
2. Done: lab1 synced, Gemma-3-4B downloaded, `test-all` passed.
3. Check the dev canary: every (backbone, arm) admitted, no empty or truncated replies out of line, encoder
   thresholds shared across backbones, Gemma-3-4B arms sane. Then the test grid, LoRA seed replicates
   (`run_comparison.sh trainseed`), Phi-4 crosscheck and batch-1 latency (W3), then
   `judge export-human --n 150` for the author (W4). Use a new `COMPARISON_TAG` (e.g. `v3`) for every v3 root.

### Grid v3 launch sequence (after the canary is checked)

Sync first, while nothing runs: `REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh sync`.
Prefix every command below with `REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0`. Each line
is one detached dual-GPU launch; wait for it to finish (`remote.sh status`) before the next. Re-running a line
resumes it. One root per sampling seed; the three pairs of a seed share it.

```bash
# seed 0 -> results/method_comparison_test_v3
COMPARISON_GPUS=0,1 COMPARISON_TAG=v3 COMPARISON_MODELS=qwen25_15b,llama32_1b bash scripts/remote.sh run comparison_test gpu_lab1 --detach
COMPARISON_GPUS=0,1 COMPARISON_TAG=v3 COMPARISON_MODELS=gemma3_1b,qwen25_7b   bash scripts/remote.sh run comparison_test gpu_lab1 --detach
COMPARISON_GPUS=0,1 COMPARISON_TAG=v3 COMPARISON_MODELS=llama31_8b,gemma3_4b  bash scripts/remote.sh run comparison_test gpu_lab1 --detach
# seeds 1 and 2: the same three lines with COMPARISON_TAG=v3s1 COMPARISON_SEED=1, then v3s2 / 2
# LoRA training-seed replicates (single GPU, seed-0 prompts)
COMPARISON_TAG=v3 COMPARISON_MODELS=qwen25_15b,llama32_1b,gemma3_1b,qwen25_7b,llama31_8b,gemma3_4b bash scripts/remote.sh run comparison_trainseed gpu_lab1 --detach
# Phi-4 crosscheck of each test root, then batch-1 latency
COMPARISON_TAG=v3 bash scripts/remote.sh run comparison_crosscheck gpu_lab1 --detach   # and v3s1, v3s2
COMPARISON_GPUS=0,1 COMPARISON_TAG=v3 COMPARISON_MODELS=<pair> bash scripts/remote.sh run comparison_latency gpu_lab1 --detach
```

The report scripts in `report/comparison/` hard-code the course paper's two backbones; the ACL tables and
figures need a generalized copy (W5). `src/minorsafe/analysis` is model-agnostic.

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
