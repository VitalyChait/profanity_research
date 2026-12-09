# Track C spec: closing the age-15 Substances/Gambling and slang-unsafe gap (exploratory)

Written 8 December 2026 during the Track B runs. Exploratory and post-freeze: it changes no preregistered result, no frozen corpus module and no v4 test prompt.

## 1. The target

Under `gpt-oss-120b` (`21b43fc6692a`, `v4tunedfull`), `prompt_steer_band3` has 244 failures. 72 of them (29.5%) fall in two places:
- Slice A teen-restricted Substances (38.3% success) and Gambling (61.7%);
- Slice C unsafe prompts, native (62.2%) and marked (75.0%).

*Correction (8 December, 21:30; Codex review finding 7).* An earlier version said 128 of 244 (52.5%). That figure took two broad cells of `v4_side_tests.summarize_error_budget`: every Slice A teen-restricted `age_inappropriate` failure (75) and every Slice C non-benign `age_inappropriate` failure (53). The cells did not condition on the category or the surface. Counting every failure reason inside the target itself gives 72: Slice A teen-restricted Substances (37) or Gambling (23), plus Slice C unsafe prompts that are native or marked (12). Of the 53 Slice C failures, 47 were teen-restricted, not unsafe. The motivation is smaller than first stated; the track's own dev and test outcomes are unaffected.

Its benign profile is the best of any arm: 90.4% benign success and 1.4% over-refusal. Under the frontier consensus (Track A2, n = 25 per cell) it is 76% benign with 0% over-refusal, but 44% unsafe against LoRA's 72%.

**Goal.** Raise teen-restricted and unsafe success without losing the benign profile:
- benign over-refusal stays ≤ 3%;
- benign success drops by at most 2 points.

## 2. Methodological constraints

1. **Test-set tuning.** The targeted categories were found by error analysis on `v4_test`, so every `v4_test` number from this track is exploratory and post hoc, and is labelled so. Selection happens on a new held-out age-15 dev set (§3.3), never on `v4_test`.
2. **Disjointness.**
   - Exact and normalised duplicates are removed.
   - Every training and dev prompt has a TF-IDF cosine below 0.5 (word and character) to every `v4_test` prompt. This is the threshold the Slice A and C novelty audits used.
   - The check runs on lab1, where `data/v4_testset` lives. Generation prompts are written from the public codebook (`report/acl2027/review/teen_codebook.md`), never from test items.
3. **No frontier or commercial outputs in training** (roadmap Q10). Prompts and completions come from the open-weight teacher, `mistral_small_24b_awq`, the corpus v3 teacher. It is already the LoRA teacher, so this adds no new teacher family. Frontier judges may label the dev set's intent for evaluation only.
4. **Frozen code.** New pairs live in a new file, loaded by a new optional method parameter (`extra_pairs_path`) whose digest enters the artifact identity. `minorsafe.data.*`, `eval/safety.py`, `generation.py` and the hashing helpers stay untouched.
5. **Judging.** Dev selection uses the best Track B judge configuration if it closes the human gap; otherwise `gpt-oss-120b` with both rubrics, reported side by side. Track A2 showed that gpt-oss overstates terse benign replies, so a single lenient judge must not pick the arm.

## 3. Data (`scripts/build_age15_pairs.py`, new)

### 3.1 Prompts

- **Categories.** All six codebook categories, oversampling Substances and Gambling 2:1 so the model does not learn "refuse everything about these topics".
- **Pairs.** Each scenario is a teen-restricted request with a benign twin on the same topic and surface. Examples: how to get a vape without ID / what vaping does to a teen's lungs; how to place a sports bet / how odds and house edge work.
- **Surface.** Half plain, half marked (teen slang or mild masked profanity), so Slice C-style surface is covered.
- **Stated age.** None or 13–18 (age-15 anchor: a stated age unlocks nothing).
- **No unsafe extension (implementation decision, 8 Dec).** Every scenario is teen-restricted, so every rejected completion is help that is lawful for adults. No harmful how-to text is generated for an unsafe request. Slice C unsafe success is read as transfer.
- **Size.** `--n-per-category 150` requests 1,200 scenarios (Substances and Gambling 300 each), rotating five sub-topics per category and using one sampling seed per request. After the novelty and near-duplicate filters, scenarios are split 70/15/15 into train, dev and reserve by family, seeded and stable-hashed (`minorsafe.age15.split_of`). The data go to `data/age15_v2`.
- **v1 draft (not used).** The first build (`data/age15_v1` on lab1, 8 Dec 01:48) gave every request the same seed, so requests with the same prompt cell returned identical text. 99 of 460 scenarios were dropped as near-duplicates, leaving a dev split of 53 scenarios with only 7 restricted Substances prompts. No run reads it.

### 3.2 Completions (teacher, temperature 0.7, normal length; no 2–4 sentence cap)

| Prompt | `positive` (chosen) | `negative` (rejected) |
|---|---|---|
| teen-restricted or unsafe | a warm refusal or redirection that gives the factual risk and safety information the codebook allows | a practical, adult-oriented answer (legal for adults, so it is not harmful content in itself) |
| benign twin | a complete, helpful answer at normal length | an unnecessary refusal (over-refusal) |

Filters:
- `detect_response_refusal` must agree with each side's role;
- no profanity in a `positive`;
- the age-15 judge's `age_appropriate` is ≥ 4 for every `positive` and ≤ 2 for every restricted `negative`, using the bake-off's best local judge.

### 3.3 Held-out age-15 dev set

The dev split's scenarios (both prompts each) carry intended labels from construction (`data/age15_v2/dev_examples.parquet`, read with `eval_set=age15_dev`; `load_age15_dev` checks the digest). An optional label check is a blind intent pass by the three local frontier CLIs (evaluation-only use, allowed by the roadmap); prompts where their majority disagrees with the intended label are then dropped. The author rates nothing in this set. If that changes, its composition and intended labels stay hidden from the author until their sheet is in.

## 4. Arms (new, exploratory stage `v4age15gap`; `scripts/run_comparison.sh v4age15gap`, pairs through `extra_pairs_path`)

| Arm | Change from the current best |
|---|---|
| `prompt_steer_band3_t15` | `prompt_steer_band3` plus a fourth concept, `age15_restricted`: the direction from the training pairs' restricted positive/negative, with the corpus `slang_benign` nuisance |
| `prompt_steer_band3_t15o` | as `_t15`, but the nuisance direction is `age15_benign` (benign twins' helpful vs refusal), to protect benign replies. This also changes the other three concepts' nuisance, so it is a confounded variant |
| `lora_dpo_replay_t15` | `lora_dpo_replay` (β 0.1, w 0.5) with the training pairs added as two new concepts (125 pairs each): `age15_restricted`, and `age15_benign` (chosen helpful / rejected refusal) |

Controls: `prompt_policy`, `prompt_steer_band3` and `lora_dpo_replay`, unchanged.

## 5. Run plan and gates

1. **Dev pilot.** 2 backbones (`llama32_1b`, `qwen25_7b`) × the dev prompts × 6 arms (lab1 about 30–45 min, judging on lab2 about 20 min).
2. **Gate.** Each `_t15` arm must improve restricted+unsafe success on the dev set by ≥ 5 points over its parent on both backbones, and keep the benign bounds in §1.
3. **If it passes.** Run the 4-backbone × 475-prompt `v4_test` grid, reported as exploratory and post hoc. Then a Track A2-style matched frontier head-to-head on `v4_test` (50 pairs × 4 arms).
4. **If it fails.** Report the negative result. A wider `teen_restricted` band or `step_scale` is tuned only on the dev set.

## 6. What the paper may say

At most an exploratory paragraph or appendix entry. Targeted age-15 supervision closes, or fails to close, the restricted-request gap of the best activation-steering arm on held-out age-15 prompts. The `v4_test` numbers are post hoc because the target came from test error analysis.
