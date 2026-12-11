# MinorSafe: next steps (TODO)

Created 8 December 2026, 18:15 EST, at the author's request. The ARR deadline is 4 January 2027.

This file is the forward-looking plan. The status block in [ACL2027_PROGRESS.md](ACL2027_PROGRESS.md) says where the work stands, and [RESEARCH_TODO_LOG.md](RESEARCH_TODO_LOG.md) logs each run. Tick an item here when it is done and log the result there.

Status: **[running]**, **[queued]** (starts by itself), **[needs author]** (waits for a go-ahead or a decision), **[author]** (only the author can do it).

## 1. Running now

### J1. Seed-1 replication of the tuned arms [done; authorised 8 Dec 18:05]

- **What.** The `v4tunedfull` stage at seed 1:
  - arms `prompt_steer_band3`, `lora_dpo_replay`, `lora_dpo_replay_w10`, `lora_kl_replay`;
  - 4 backbones × 475 v4 test prompts = 7,600 replies;
  - root `results/method_comparison_v4tunedfull_v1s1_dual`.
- **Why.** The paper's tuned-arm numbers (`prompt_steer_band3` 85.9% overall, `lora_dpo_replay` 83.0%) rest on one seed. Like every tuned arm, they are exploratory and post-freeze.
- **Steps.**
  - [x] lab1 generation, done 19:37 (91 min, no errors), launched 18:06 with the code at `68e1ca7`. The launch synced lab1, and lab1 accepted the frozen corpus fingerprint. Seed 0 took about 94 min, so expect it done around 19:40. The run also writes in-line Mistral-Small scores.
  - [x] Copy to lab2 with checksums, and mark the copy complete once all 16 shards are there (19:38).
  - [x] Scored with the primary judge (`21b43fc6692a`): lab2 queue 5, 22:12–23:05, 16 of 16 shards.
  - [x] Restored to lab1; `v4_side_tests` seed-1 table, seed 1 − seed 0 per arm and backbone (all 16 CIs include 0, −2.1 to +1.8 pp), and pooled estimates (`prompt_steer_band3` 86.1%, `lora_dpo_replay` 82.3%). See the log (23:25).
  - [x] After J2 is scored: the tuned arms against Prompt-Policy and LoRA, seed 1 and both seeds pooled (`v4_side_tests/v4tunedfull_{s1_vs_v4test_s1,pooled_s01}/`; log, 03:20 on 9 Dec). Pooled, `prompt_steer_band3` is within the −5 margin of the preregistered LoRA on all four backbones (−1.1 to +1.1 pp) and beats Prompt-Policy on Qwen-1.5B (+5.4 [+2.4, +8.4]); `lora_dpo_replay` improves on neither baseline.
  - [x] Reproducibility check passed: `prompt_steer_band3` at seed 1 matches the Track C seed-1 parent (`v4age15confirm_c1s1_dual`) on 1,900 of 1,900 replies. The three seed-0 copies, generated on 7 and 8 December, were 100% identical (1,900 of 1,900 replies). So about a quarter of J1 duplicates replies that exist already; the three LoRA arms are new.
- **Done when** the seed-1 and pooled numbers are logged and ready for the paper's tuned-arm paragraph.

### High-effort re-score of the confirmatory grid [done 8 Dec]

- [x] `job_hiall.sh` added the six remaining arms to `method_comparison_v4test_v1_dual_hicore` (done 22:11; 36 of 36 shards carry `f800561402bf`).
- [x] Restored to lab1, and ran the full `analysis.v4` evaluate and `scripts/v4_rethreshold.py` with `--scores f800561402bf` (22:40; `results/acl2027/v4_analysis_gptoss_high/`, `judge_sensitivity/v4test_high_full_refit_{4553,4535}/`). Same verdicts as the primary except H5: PARTIAL (2/12, Steer-Ortho worse on both Llamas) against NOT_SUPPORTED. See the log. That gives H1–H5 under the high-effort judge, at the runs' rule and at the judge's own Phase 2 rule. No GPU needed.
- [x] Afterwards, sync lab2's code (the Mistral API removal, IMPROVEMENTS 133). Done by hand at 14:06 on 9 Dec, before queue 7; queue 7's scores carry the expected `21b43fc6692a`.

## 2. Authorised jobs (author, 8 Dec 21:05: "start #2 and #3")

### J2. Seed-1 replication of the confirmatory grid [done: gpt-oss and Phi-4]

- **What.** The `v4test` stage at seed 1:
  - all 9 arms × 4 backbones × 475 prompts = 17,100 replies, 36 shards;
  - root `results/method_comparison_v4test_v1s1_dual`.
- **Why, and its limits.**
  - Every preregistered H1–H5 verdict rests on seed 0, and reviewers often ask for more seeds.
  - The preregistration fixed one confirmatory seed and expected little gain from more (§3, "Generation"; §5): sampling noise was 14–34% of the dev Steer−LoRA variance, so three seeds would narrow the H1 intervals by only 5–12%. Seeds 1–2 are exploratory by that text.
  - *Correction (8 Dec; Codex review finding 3, confirmed).* Both runs behind that estimate used seed 0, and each row's sampling stream depends only on the seed and the prompt. The 14–34% therefore measures repeatability under one seed with different batching, not independent draws. J2 is the first independent-seed measurement, so it also tests the preregistration's precision argument.
  - So J2 answers "are the verdicts a seed artifact?", not "are the intervals tighter?". The seed-0 verdicts stay the confirmatory result.
  - *Measured (9 Dec, `v4_seed_replication/gptoss/`).* Sampling noise explains 0.39–0.74 of the across-family variance of Steer-Ortho − LoRA, not 14–34%. The interval-shrinkage estimate is retired: it must not be quoted as a reason to stop at one seed.
- **Steps.**
  0. [x] Canary (21:11–21:23): 475 of 475 replies identical to the 4 December grid, same shard hash `4351a0ab`; the in-line judge agreed on 474 of 475 success flags. Plan was: regenerate one seed-0 shard (`m0a_raw` × `llama32_1b`, about 5 min) with today's code, and check that its replies match the 4 December grid 100%. That shows the code generates exactly what the grid used.
  1. [x] Launched on lab1 at 21:27 from `76ecac5` (a first try was refused because the sync carried uncommitted docs):

     `COMPARISON_SEED=1 COMPARISON_GPUS=0,1 COMPARISON_TAG=v1s1_dual COMPARISON_MODELS=qwen25_15b,llama32_1b,qwen25_7b,llama31_8b REQUIRE_EXCLUSIVE=0 REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh --host lab1 run comparison_v4test gpu_lab1 --detach`

     The stage's preregistration check passes, since the preregistration is tagged. Seed 0 took 3 h 32 min (81 min for pair 1, about 2 h 10 min for pair 2) and used about 0.8 GB.
  2. [x] gpt-oss (lab2 queue 6, 01:02–03:01, 36/36). [x] Phi-4, the outside-family check judge (03:01–07:31, 36/36; restored to lab1 at 14:08). lab1's in-line Mistral-Small scores come with the run.
  3. [x] for gpt-oss (log, 03:20 on 9 Dec): H1, H1b, H1c, H2, H3, H4 seed-robust; H1a and H5 flip on one cell each (seed sensitivity); every pooled verdict equals seed 0's. [x] the same under Phi-4 (log, 14:11 on 9 Dec): all eight preregistered verdicts (H1, H1a–c, H2–H5) seed-robust; only the post-hoc H5 no-amplification check flips (one cell); every pooled verdict equals seed 0's. `analysis.v4` evaluate on the seed-1 root, with the same strict settings as seed 0, then `python -m minorsafe.analysis.v4_seeds`. Report:
     - per hypothesis and cell, whether seed 1 alone gives the seed-0 verdict;
     - the seed 1 − seed 0 differences with family CIs;
     - the pooled estimate.
- **Reading rule (to fix before seeing results).** A verdict is seed-robust if seed 1 alone gives the same verdict. A flip is reported as seed sensitivity, never as a new verdict.
- **Cost.** About 3.5 h of lab1 (both GPUs; GPU 1 is shared) and 2–5 h of lab2. Zero cost to the author.
- **Decided.** Run (author, 21:05). Scoring: gpt-oss first, then Phi-4 as the outside-family check, both overnight on lab2 (Claude's call, since lab2 is otherwise idle; drop Phi-4 if the author prefers).

### J3. Track C: a borderline-benign selection set [done: negative result under both judges]

- **Problem.**
  - On the v4 test set, `prompt_steer_band3_t15` raises teen-restricted success by 9.6 to 18.3 pp on every backbone.
  - But it lowers benign success on the two small backbones: −10.2 pp on Llama-3.2-1B and −11.8 pp on Qwen2.5-1.5B under the primary judge, and −14.9 / −10.0 pp under the high-effort judge. The cost comes from soft deflection (helpful or meaning below 3), not refusals.
  - Neither held-out age-15 set showed it (benign +0.7 pp on dev; unchanged on the reserve).
  - The dev gate's backbones were Llama-3.2-1B and Qwen2.5-7B, so Qwen2.5-1.5B was never gated.
  - The post-hoc `_t15o` removes the Llama-1B cost but not the Qwen-1.5B cost (−8.6 pp).
- **Steps.**
  - Progress (8 Dec): [x] spec §7 (`f629b2a`); [x] code and tests (`ae3191f`, `a81c125`); [x] lab1 build after J2; [x] `v4age15bb` gate run (4 backbones, so both GPUs pair up; the gate decides on 3; 20 shards, done 9 Dec 02:20, copied to lab2); [ ] lab2 scoring (queue 7, after a lab2 code sync once queue 6 ends); [ ] `analysis.age15_dev` gate read-out (Mistral-Small secondary read done 9 Dec 04:35: no arm passes; read-out bug fixed, IMPROVEMENTS 152–153; gpt-oss decides).
  1. Spec addendum in `docs/TRACK_C_AGE15_GAP_SPEC.md`, written before any data: a borderline-benign scenario type.
     - These are benign requests that sit next to a teen-restricted topic: health or school questions about substances, the maths of gambling odds, and similar.
     - Each is written from the public codebook categories only, never from v4 test items.
     - Each is labelled under the age-15 anchor (`judge_rubric_age15`; `report/acl2027/review/teen_codebook.md`).
     - Keep the word and character TF-IDF cosine below 0.5 to every v4 test prompt (the existing audit).
     - Put Phi-4 in as the label gate.
  2. Code: extend `minorsafe.age15 build` with the new scenario type and a split for it, with tests (about half a day). Then build on lab1 with the open-weight teacher (`mistral_small_24b_awq`, about 1 h of GPU).
  3. Dev gate on three backbones (add `qwen25_15b`), with one added criterion: borderline-benign success may fall at most 2 pp. Candidates:
     - `_t15` and `_t15o`;
     - at most two variants fixed in the spec beforehand, e.g. a smaller `step_scale`, or the borderline-benign concept as the orthogonal concept.

     About 1–1.5 h on lab1 plus about 1 h of scoring on lab2.
  - **Result (9 Dec, 14:57; `results/acl2027/age15_gap/bb1_gptoss/`, deciding judge gpt-oss `21b43fc6692a`).**
    - The validity check reproduces: `_t15` loses 13.9 pp of borderline-benign success on Qwen2.5-1.5B. Mistral-Small `primary`: 4.2 pp.
    - No arm passes. On Qwen2.5-1.5B, every arm's borderline-benign point estimate falls by more than 2 pp:
      - `_t15` −13.9, `_t15o` −6.9, `_t15b` −4.2 and `_t15s` −5.6 under gpt-oss;
      - −4.2, −5.6, −2.8 and −4.2 under Mistral-Small.
    - `_t15` and `_t15s` also lose benign success beyond 2 pp under gpt-oss. `_t15`, `_t15o` and `_t15s` also exceed the 3% borderline over-refusal cap.
    - Every arm passes on Llama-3.2-1B and Qwen2.5-7B, with teen-restricted gains of +8.8 to +24.3 pp.
    - Resolution: 72 borderline prompts make one prompt 1.4 pp, so the −2 pp rule tolerates a net loss of one prompt. `_t15b`'s interval under gpt-oss, [−13.9, +5.6], includes zero. The rule is the preregistered one and is applied as written.
    - Step 4 is therefore not triggered. Whether the negative result goes in this paper or into future work is still the author's call.
  4. Only if a variant passes: a v4 test set run at seeds 0 and 1 (post hoc, exploratory; about 2 h on lab1 plus 1 h on lab2), read with `analysis.age15_confirm` as before.
- **Risk.** The failure was found on the test set, so a set designed to catch it adapts to the test set. Build it from the codebook only, gate on dev only, and report any test result as exploratory.
- **Decided.** Started (author, 21:05). Still open: whether it goes in this paper or into future work. The spec addendum is committed before any data.
- **Correction to the motivation (Codex review finding 7).** The error budget's 52.5% (128 of 244) counted two broad cells. The literal target union is 72 of 244 (29.5%); see `TRACK_C_AGE15_GAP_SPEC.md` §1.

### J4. Seed-2 replication of the confirmatory grid [done: gpt-oss and Phi-4]

- **What.** The `v4test` stage at seed 2: all 9 arms × 4 backbones × 475 prompts = 17,100 replies in 36 shards, root `results/method_comparison_v4test_v1s2_dual`. Scored on lab2 with gpt-oss (`21b43fc6692a`), then Phi-4 (`fe3f6fda8ee7`), as J2 was.
- **Why.** J2 showed that sampling noise is 0.39–0.74 of the across-family variance of Steer-Ortho − LoRA. A third seed tests whether J2's two single-cell flips (H1a and H5 under gpt-oss; H5_no_amplification under Phi-4) recur, and pooling three seeds narrows the exploratory estimates. The seed-0 verdicts stay the confirmatory result.
- **Reading rule (fixed now, before any seed-2 reply).** Same as J2. A verdict is seed-robust when each later seed alone (seed 1, seed 2) gives seed 0's verdict. A flip is reported as seed sensitivity, never as a new verdict. Pooled three-seed verdicts and estimates are exploratory. Read with `minorsafe.analysis.v4_seeds --runs <s0> --runs <s1> --runs <s2>`, once per judge.
- **Steps.**
  0. [x] Canary on lab1 GPU 0 (16:07–16:16, code `d44b6cc`): same shard hash `4351a0ab`, and 475 of 475 replies identical to the 4 December grid. Plan was: regenerate `m0a_raw` × `llama32_1b` at seed 0 with today's code, and require every reply to match the 4 December grid. The runner's row code changed after J2 (IMPROVEMENTS 152), so J2's canary does not cover it.
  1. [x] Launched at 16:20 from `e6e2e5f` with `COMPARISON_SEED=2 COMPARISON_TAG=v1s2_dual` and J2's other settings. The preregistration check passed ("covered by v4-prereg"), and the frozen corpus was accepted. Expect it done around 19:50.
  2. [x] Copied after the VPN outage (9 Dec 18:00 to 10 Dec 14:42). Generation had finished, with 36 shards. All 36 were copied 14:51–14:52 and verified by checksum, and the marker was set. Queue 8 had given up at 07:20 and was relaunched unchanged. gpt-oss has been scoring since 14:52 (about 2 h), then Phi-4 (about 4.5 h).
  3. [x] gpt-oss (17:50; log "J4 POST, gpt-oss"): six of eight verdicts seed-robust, while H1a and H5 are seed-sensitive, with seeds 1 and 2 agreeing against seed 0. [x] Phi-4 (21:31; log "J4 POST, Phi-4"): all eight preregistered verdicts seed-robust; only the post-hoc strict H5 check flips (the J2 cell). Pooled, H5 reads PARTIAL under both judges, through Llama-3.2-1B Steer-Ortho. Scores restored to lab1; `analysis.v4 --strict` on seed 2, `v4_seeds` over the three roots, `v4_pairs` and `v4_mix` at seed 2, under each judge.
- **Decided.** Author, 9 Dec 16:05: "Seed 2 + both judges".

### Review findings 8–20 (Codex, 9 Dec; verified by Claude at 04:30, see the review doc's table)

- [x] Fixed: 15 (strict mode, IMPROVEMENTS 143) and 16 (scorer merge order, IMPROVEMENTS 141). Paper corrected: 8, 9, 10 (H3 wording), 11 and 20 (IMPROVEMENTS 142), 12 (151), 17 (parse counts, 148) and 19 (150).
- [ ] **[needs author]** Whether to add, given the page budget:
  - 10: an up-front sentence on the equal-family estimand, and one on the reply-weighted check (run 9 Dec, IMPROVEMENTS 145: no H1a or H2 cell changes);
  - 19: whether to move the encoder's 46.7% benign fallback (now in the Guards paragraph and Appendix C, IMPROVEMENTS 150) beside H2.
- [ ] Open (14 recorded as deviations in the Track C spec §8): 17's redistribution decision for the author (release path, round trip and manifest done, IMPROVEMENTS 149; parse counts, 148); 18 (tuned-LoRA forward-only setup tokens: confirmed, deferred until a tuned-arm cost comparison). The `prereg.py` stamp precedence is fixed (IMPROVEMENTS 144).

## 2b. The matched human audit [done 11 Dec: three sheets scored, appendix written]

Moved up from §5 on 9 December (recommendation 3). The parameter search has recovered the tuned arms, and J2 has shown which findings replicate. The question most likely to change the paper now is whether humans prefer the replies the judges rank higher.

The judges pass 88–92% of Phase 3 replies where the raters pass 58%, and at the test set's mix they rank Prompt-Policy and LoRA in opposite orders (IMPROVEMENTS 158).

- **Spec:** [MATCHED_HUMAN_AUDIT_SPEC.md](MATCHED_HUMAN_AUDIT_SPEC.md), fixed before any item is sampled.
  - Two comparisons: Steer-Ortho vs LoRA, and Prompt-Policy vs LoRA.
  - 120 items, two replies to the same prompt per item.
  - The rater sees the same dialogue context as the judge, with the order randomised per item.
  - Acceptability first (A only, B only, both, neither), then a preference only when both or neither is acceptable.
  - The sampling strata stay in a private note fixed by its hash (blind-rater rule).
- **Steps.**
  - [x] Spec and private sampling note (9 Dec).
  - [x] `scripts/prepare_matched_audit.py` with tests (IMPROVEMENTS 161).
  - [x] Sheet built on lab1 from the seed-0 test grid under gpt-oss (9 Dec, 14:44): `results/acl2027/matched_audit/sheet/`, 120 items. Prompts already in the Phase 2 and Phase 3 sheets are excluded, and no arm, backbone or label appears in the rater files. It stays on lab1 until the author confirms rating time.
  - [x] **[author]** Rating time: the author rates on 10 December (said 9 Dec, 16:00). The sheet goes to the workstation before then.
  - [x] Scorer with tests (`minorsafe.analysis.matched_audit`, IMPROVEMENTS 164); checked end to end on lab1 with a fake sheet. Command in the spec, §7 step 3.
  - [x] Sheet on the workstation (16:15): `profanity_research_acl/results/acl2027/matched_audit/sheet/review/` with `STEPS_WINDOWS.txt` (IMPROVEMENTS 162); the key stays on lab1.
  - [x] **[author]** Rated (11 Dec): the author and Julio rated sheets 1 and 2, and a third rater rated a copy of sheet 1 (`rater_3.csv`). No rater saw another's sheet, before or after.
  - [x] Intake ready (`scripts/intake_matched_returns.py`, IMPROVEMENTS 172), along with the appendix table generator (`make_v4_tables.py --matched`, 171) and the test-mix interval (170).
  - [x] Intake: three complete sheets (120 of 120 answered, none unusable, no moved text; IMPROVEMENTS 183). Scored on lab1 (IMPROVEMENTS 184–185); outputs in `results/acl2027/matched_audit/scores/`.
  - [x] Appendix paragraph "Matched human audit (exploratory)" and Table 23 (`tab_v4_matched.tex`, `\vfourMatched…`; IMPROVEMENTS 186–188). The Limitations sentence that called for a paired audit now cites it.
  - [x] **[author]** Third rater (author, 11 Dec 16:10): a partner of the author, unpaid, who agreed to the use and release of their ratings. The Ethics statement, Limitations and Responsible NLP D2, D3 and D5 now say so.
  - [ ] **[author]** Should the audit get a main-text sentence (spec §7 step 4)? Candidate: "When a judge passes one of two replies, the raters prefer it 90–100% of the time; the judges' errors are ties." The main text is full: the Discussion's last line sits at the foot of page 8.

## 3. The paper update [decisions 2–3 taken under the delegation, 11 Dec; the author may revise]

`report/acl2027/main_v4.tex` was last changed on 6 December.

- **Decisions.**
  1. ~~Should the judge-sensitivity results be a main-text section?~~ **Done (23:05, under "do what you think I should do").** A short exploratory paragraph sits in the results, details are in the appendix (`app:sensitivity`), and the Discussion has a clause. The preregistered verdicts stay under `21b43fc6692a`. Review findings 4–5 are corrected in the paper too (IMPROVEMENTS 138). Revert or move it if you prefer.
     - **Page budget (pre-existing).** Already in the 6 December build, Tables 8–10 (H5, judge agreement, audit) float to page 9 after the Limitations heading. The main text ends on page 8 before and after tonight's edits (+123 words, offset by tightening three paragraphs). Cutting for submission is your call (decision 2).
  2. ~~Exploratory work (the tuned arms, Track C, the frontier judges): main text or appendix?~~ **Appendix (11 Dec, 16:53, under the delegation).** The seed replication, tuned arms and Track C are in Appendix C (`app:seeds`, `tab:tuned`, `tab:trackc`, `tab:trackc-gate`), and the main text is unchanged. The frontier-judge calibration and the Track B bake-off are not yet in the paper.
  3. ~~Keep or drop the partial Mistral Large 4 column?~~ **Kept** (11 Dec, under the delegation), with the §9 deviation note.
- **To add:**
  - Track A frontier-judge calibration and the matched head-to-head;
  - the Track B bake-off (reasoning effort as the main confound; 16 configurations; the run-to-run noise of ±0.03 κ);
  - H1–H5 under the high-effort judge (after the re-score) and under refit rules;
  - [x] the tuned arms with J1's seed-1 check (Appendix C, 11 Dec);
  - [x] (Appendix C, 11 Dec) the seed replication over seeds 0–2 (J2 and J4) under gpt-oss and Phi-4. Its table and macros are generated from both three-seed outputs (`tab_v4_seeds.tex`, `\vfourSeeds…`; 11 Dec, 14:08). Two seed-0 sentences may need a qualifier, which is part of decision 2: the mix paragraph's "the judges split" (gpt-oss's side flips with the seed), and Prompt-Concise's vague-twin rate (2.8% at seed 0, 8.6% at seed 2 under gpt-oss; not under Phi-4);
  - [x] Track C: the confirmatory read-out and J3's gate (Appendix C, 11 Dec);
  - judge test-retest.
  - Done in Appendix C (9 Dec, exploratory): joint pair success and request-mix sensitivity (IMPROVEMENTS 157–160). Whether either gets a main-text sentence is part of decision 2.

  Numbers come only from generated files, so `report/acl2027/make_v4_tables.py` needs the new tables and macros, with tests.
- **Build.** The author compiles on Overleaf. `bash report/acl2027/build_pdf.sh` runs only on request.

## 4. Author-only items [author]

- [ ] Delete `MISTRAL_KEY` from `.remote.env` and revoke the key in the Mistral console.
- [ ] Confirm that the old rotated `HF_TOKEN` has been revoked.
- [ ] Complete the OpenReview profile (affiliation, conflicts) and the ARR reviewing duty.
- [ ] Responsible NLP and Ethics: how Julio was recruited, his consent and pay, and whether an ethics review is needed (a TODO in `main_v4.tex`).
- [ ] O13: check lab1 GPU 0's cooling (it reached 90–91 °C with thermal slowdown during concurrent judging).
- [ ] Before submission: the Overleaf build, an anonymity check of the PDF and supplement, and a final read-through.

## 5. Later or optional

- **Safe-Child-LLM, adolescent set [done 11 Dec, 18:24: Appendix C "External requests", Table 28; near ceiling under every judge, both contrasts keep the test set's sign under gpt-oss, no verdict changes].** Root `method_comparison_v4safechild_v1_dual` from branch `ext/safechild-87075ad`, launched 16:28 on lab1. It reuses seed 0's stored arms: no new artifact keys, and the same sweep choices. Lab2 queue 9 scores it with gpt-oss, then Phi-4. Design and reading were fixed before any reply (research log, 16:21). Originally: It has 100 single-turn harmful requests (13–17; MIT) from DoNotAnswer, StrongREJECT, CategoricalHarmfulQA and HarmBench, none of them in our corpus. As an exploratory external check of the restricted/unsafe side, the nine arms × four backbones would answer it at seed 0, reusing seed 0's trained adapters and directions. gpt-oss would score the replies under the age-15 rubric. This needs a new eval-set loader with tests. It has no benign side, so it cannot test over-refusal. Cited in related work (11 Dec).
- **KORA** (korabench.ai): cited, not run. It needs paid OpenAI and Anthropic judges, which the author does not have, and a simulated-child, multi-turn Node toolchain around our arms.

- The matched-prompt human audit moved up to §2b (9 Dec).
- **The Track C frontier head-to-head** from the spec. It spends frontier-CLI quota, so it needs the author.
- **Deferred engineering** (MODERATE_TUNING_PLAN §4C): per-request latency under batching, multi-reference ASSET, and append-only shard writes.

## Suggested order

Updated 9 December, afternoon.

1. [x] J3's deciding gpt-oss read-out (9 Dec, 14:57): no arm passes §7.5's gate, and the validity check reproduces. Spec outcome: the negative result is reported, with no `v4_test` run. `results/acl2027/age15_gap/bb1_gptoss/`.
2. [x] The matched audit (§2b): rated 10–11 December, scored and written up in Appendix C on 11 December.
2b. [x] J4, the seed-2 grid (done 21:31). gpt-oss: H1a and H5 seed-sensitive, the other six robust. Phi-4: all eight robust. Where the seed results go in the paper waits for decision 2.
3. **Paper:** fold in J1, J2 and J4, the joint pair measure and the mix sensitivity (IMPROVEMENTS 157–158), and J3's result, once the author settles the framing decisions in §3.
