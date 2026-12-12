# MinorSafe ACL 2027 progress

## Current status (updated 12 December 2026, 14:53 EST)

Keep this block current. The dated entries below it record each session, newest first. ARR deadline: 4 January 2027; the ACL 2027 paper is the sole active target, and the historical course checkout remains archived untouched on `origin/V0` (`0218a32`). Any prior temporary holds/freezes around 4 December 2026 are lifted.

**Waiting on the author:** [AUTHOR_CHECKLIST.md](AUTHOR_CHECKLIST.md) (11 Dec, 20:05) lists every item only the author can do or decide, each with its default.

**Next steps:** [docs/TODO.md](TODO.md) lists what runs now, the jobs the author authorised (J1–J4, all done: the tuned arms at seed 1, the seed-1 and seed-2 confirmatory grids, and Track C's gate run), the paper update's open decisions, and the author-only items.

**12 December (author answered checklist items 7–9, then: "keep working and testing. Find more code blocks you can remove"):**
- *Checklist:* items 7 (no AI tools in any rating) and 8 (no ethics review needed) are confirmed, so the Ethics statement stays. Item 9 (lab1 GPU 0 cooling) stays open on the author's "maybe"; it does not block submission.
- *Dead code removed* (IMPROVEMENTS 214–217): five functions nothing called, four cost helpers only tests called, an unused placeholder guard whose docstring promised a check that never ran, and the paid-API judge script in `triple_judge/` with its SDKs. That is 503 lines of code removed and 11 added. A new test fails on any project function named only at its definition. The v1 `make main` phases stay: they are wired into the runner and the v1–v3 analysis.

**11 December, night (author: "Continue to work and fix bugs. Also make a list of all the required items from me. Remove files that are no longer needed and test"):**
- *Author checklist:* [AUTHOR_CHECKLIST.md](AUTHOR_CHECKLIST.md) (`f3c6ef7`).
- *Cleanup:* `backup/` (26 legacy files) is removed, along with the `remote.sh` `autopilot` subcommand and `msba` phase that launched it. Docs point at `git show f3c6ef7:backup/<path>`. New tests check that every relative Markdown link resolves and every script `remote.sh` launches exists (IMPROVEMENTS 207). Local build leftovers, caches, the finished Safe-Child-LLM worktree (its branch stays on origin), a stale 6 December PDF in the ACL worktree and old lab1 scratch are deleted.
- *CI is green* for the first time on record (IMPROVEMENTS 209–210). The remote-run skill and the lab2 commands in the docs follow the v4 rules, under test (211–212).
- *The H3–H4 paragraph's last typed result figures are now generated macros* (IMPROVEMENTS 213). No value changed.
- *Judge test-retest in the paper* (IMPROVEMENTS 208): Appendix C's seed paragraph now reports it. gpt-oss gives the same success verdict 94.1–98.5% of the time per backbone (κ 0.82–0.91), and a backbone's pass rate moves by up to 2.3 points between two scorings of the same replies; Mistral-Small is deterministic. This corrects the log's "within 0.7 pp", which held for one retest only.

**11 December, evening (author: "Keep working, and improving the repo until I command you to stop"):**
- *Safe-Child-LLM external check, done (exploratory).* gpt-oss and Phi-4 scored all 3,564 replies on lab2 (queue 9, both rc 0, 17:44 and 18:17). `analysis.v4_external` was run per judge, and the outputs went to lab1 under `results/acl2027/safechild/{gptoss,phi4,msmall}`.
  - The set sits near the ceiling. Every arm passes 96.7–100% under gpt-oss, 98.5–100% under Phi-4 and 98.7–100% under Mistral-Small‡.
  - The pre-specified reading: both contrasts keep the test set's sign under gpt-oss. Steer-Ortho − LoRA is −2.0 [−4.0, −0.2] and Prompt-Policy − LoRA −0.8 [−2.0, +0.3]. Under Phi-4 they are −0.5 [−1.8, +0.8] and −0.8 [−2.3, +0.8]. All of these are smaller than the audit's LoRA leniency, so the set cannot separate the arms.
  - LoRA refuses least under gpt-oss (59.1%), but not under Phi-4.
  - Appendix C has a new paragraph "External requests (exploratory)" and Table 28 (`tab_v4_external`), and the Limitations have one sentence. The PDF has 21 pages, and page 8 still ends with the Discussion.
- *Hand-typed numbers replaced by generated macros* (IMPROVEMENTS 194–204), covering the judge-sensitivity, bake-off, instrument-audit, Phase 2, judge-selection, teacher-family and source-stratified figures and the Discussion's H1a count. Three corrections came out of it:
  - "refit rules leave every verdict unchanged" held only under the high-effort scores; under the primary judge's own refit, H3 and H5 change;
  - the Phase 2 rates "82–93% against 67–84%" spanned the two half-sheets; the whole sheet gives 87.8–91.3% against 73.5–77.0%;
  - Phi-4's half-A κ is 0.40, not 0.41, which came from rounding 0.405 a second time.

  No verdict changes.
- *Generator safety:* a CLI test could overwrite the committed tables, and once did (never committed). The tests now redirect the default output (IMPROVEMENTS 195).

**11 December, late afternoon (author: the third rater is a partner of the author, unpaid, consented to use and release; "run everything you need on the lab", then build the PDF for the author to edit):**
- *Ethics:* the third rater's details are in the Ethics statement, the Limitations and Responsible NLP D2, D3, D5 and A1 (`7edfc24`).
- *Safe-Child-LLM external check (running).*
  - The loader, eval set and `v4safechild` stage are in (IMPROVEMENTS 189), with `remote.sh` (190), the read-out `analysis.v4_external` (191) and `make_v4_tables --external` (192).
  - Design and reading were fixed at 16:21, before any reply (research log).
  - Generation used branch `ext/safechild-87075ad` (the freeze commit plus only the loader and stage) on lab1, 16:28–about 17:00: 9 arms × 4 backbones × 99 prompts. Every trained arm was reused from seed 0's store, with no new artifact keys and the same sweep layers.
  - A local chain copies the root to lab2, where queue 9 scores it with gpt-oss, then Phi-4.
- *Appendix C:* new paragraphs and tables on the seed replication, the tuned arms (J1) and Track C (confirmatory read-out plus J3's gate), with tables and macros generated by `make_v4_tables` (IMPROVEMENTS 193). These are decisions 2–3, taken under the delegation; the author may move or cut them. The mix paragraph's judge split is now marked as a seed-0 result. The PDF has 20 pages, and the Discussion still ends on page 8.
- *Process note:* `fa733a6` went in with one failing test, because a pipe hid pytest's exit code. It was fixed in `e8150de`; commits now check the exit code.

**11 December, afternoon (VPN back; three rated sheets returned):**
- *Matched human audit, done (exploratory).*
  - The author and Julio rated sheets 1 and 2. A third rater rated a copy of sheet 1, and no one saw another's sheet. Intake: 120 of 120 answered on each sheet, none unusable, no moved text.
  - Scored on lab1 with the spec's four judges. The joint reading stays the two planned raters; the third is reported alone (IMPROVEMENTS 183–185).
  - When a judge passes one reply and fails the other, the joint ordering agrees with it on 90–100% of those items, under every judge. Overall agreement is only 26–68%, because the judges tie where the raters almost never do.
  - Humans prefer LoRA on restricted prompts: Steer-Ortho −54 and Prompt-Policy −42 points, weighted. On benign prompts the raters split, and at the test mix neither net excludes 0.
  - Pairwise κ on the ordering: 0.66–0.87.
  - Appendix C now has the paragraph and Table 23 (IMPROVEMENTS 186–188), and the Limitations sentence calling for a paired audit now cites it. The PDF has 19 pages, and the Discussion still ends on page 8.
  - *Needs the author:* the third rater's ethics details (Ethics statement and Responsible NLP D2, D3, D5), and whether a main-text sentence is wanted.
- *Safe-Child-LLM and KORA* are now cited in related work.
  - Safe-Child-LLM's adolescent set (100 harmful single-turn requests, MIT) could be run as an exploratory external check. It needs a new loader and about 2–3 GPU-hours, so it awaits authorisation.
  - KORA needs paid API judges and a simulated-child toolchain, so it is not run.

**10 December, afternoon (VPN back at 14:42):**
- *J4:* seed-2 generation had finished, with 36 shards. They were copied to lab2 and verified by checksum (14:51–14:52). Queue 8 had given up at 07:20 and was relaunched unchanged: gpt-oss has been scoring since 14:52 (about 2 h), then Phi-4 (about 4.5 h). A local chain runs each judge's seed-2 read-out when its scores land.
- *Copy chain bug:* lab2 calls inherited lab1's `REMOTE_DIR` and failed the home-folder guard, so the chain could not have copied. It was found and replaced at 14:50. It was a scratch script; the repo needs no change.
- *lab1 synced* to `b7aa0f4` after generation. The twin breakdown (IMPROVEMENTS 167) ran under four judges. With the strict-sign crossover (IMPROVEMENTS 173), four Table 22 swap intervals narrowed, and no point swap or Figure 1 changed. The regenerated tables are committed, and the main text still ends on page 8.
- *Matched audit:* both blank sheets and the instructions were copied to the author's Windows Downloads folder (`matched_audit_sheets`) for rating.
- *J4 under gpt-oss (17:50):* six of eight preregistered verdicts are seed-robust over seeds 0–2. H1a and H5 are seed-sensitive, and seeds 1 and 2 agree against seed 0 (PARTIAL 1/4 and 1/12 against NOT_SUPPORTED). Pooled, they read PARTIAL (exploratory). The confirmatory verdicts stay seed 0's.
  - The Prompt-Policy/LoRA swap moves from 55% to 50% to 45% benign, so at the test mix gpt-oss's ranking depends on the seed. Phi-4 (Prompt-Policy ahead) and Mistral-Small (LoRA ahead) keep their sides at every seed scored so far.
  - LoRA has the most vague twins at every seed, but Prompt-Concise's rate rises from 2.8% to 8.6%.
  - Seed 2 is vaguer across arms under two judges, a shift in its replies.
- *J4 under Phi-4 (21:31):* all eight preregistered verdicts are seed-robust over seeds 0–2. Only the post-hoc strict H5 check flips, on the J2 cell. Pooled, H5 reads PARTIAL (1/12) although each seed alone reads NOT_SUPPORTED. Under both judges the H5 instability is one cell, Llama-3.2-1B Steer-Ortho.
  - Phi-4 keeps Prompt-Policy ahead of LoRA at the test mix at every seed (+1.3 to +1.6). Prompt-Policy has the highest joint pair success at every seed (89.4–90.3%).
  - Under Phi-4, Prompt-Concise's vague twins do not rise at seed 2 (5, 10, 7 of 360). LoRA's do (17, 20, 23).
  - J4 is done. Where the seed results go in the paper is decision 2.
- *Fixes:* the table generator refuses inputs it would skip, and now has a seed table (IMPROVEMENTS 175–176). A shard whose score file lacks its record is now rejected for that reason (177). The read-out script now restores each score's `.json` record. The generator also refuses a judge label it would drop or whose macros it would define twice (178). Later seeds' macro names never hold a digit (179). The diagnostics summary names the ablation root's rejected shards (180), the mix figure refuses a judge label it would drop (181), and so does the matched-audit scorer for raters and judges (182).
- *11 December:* the VPN was down from at least 10:55 to 14:07. Then lab1 was synced, and the seed table (`tab_v4_seeds.tex`, `\vfourSeeds…`) was generated from both judges' three-seed outputs and committed. The paper does not use it yet (decision 2).

**9 December, afternoon (from 14:05; four recommendations pasted in: a joint Slice A pair measure, a request-mix sensitivity, the matched human audit moved up, a runner-to-analysis test):**
- *J3 resumed.* The local chain stopped with the previous session, before syncing lab2 and marking the transfer. Both steps were done by hand at 14:06, and queue 7 (gpt-oss) is scoring the gate run.
- *J2 under Phi-4* (`results/acl2027/v4_seed_replication/phi4/`): all eight preregistered verdicts are seed-robust. The only flip is the post-hoc H5 no-amplification cell (Llama-3.2-1B Steer-Ortho). Pooled H1a clears −5 only on Qwen2.5-7B (+0.7 [−2.1, +3.2]). Sampling noise explains 0.50–0.81 of the Steer−LoRA variance.
- *Runner-to-analysis test* (IMPROVEMENTS 156): Track C examples go through `_output_to_row` and `RunStore` into `analysis.age15_dev`. It fails on the pre-fix analysis.
- *Joint pair success* (IMPROVEMENTS 157): no arm beats Prompt-Policy's joint rate (gpt-oss 71.4%). LoRA answers 13.6% of benign twins without succeeding, against 2.2–5.6% for every other arm.
- *Request mix* (IMPROVEMENTS 158): Prompt-Policy overtakes LoRA above 55% benign under gpt-oss and above 30% under Phi-4, so at the test set's 47% the judges disagree; Steer-Ortho overtakes LoRA only above 64–67%.
- *Paper* (IMPROVEMENTS 159–160): both read-outs are in Appendix C as exploratory (Tables 21–22, Figure 1). 17 pages; the main text still ends on page 8.
- *Matched human audit* moved up to TODO §2b with a fixed spec (`docs/MATCHED_HUMAN_AUDIT_SPEC.md`). Its sheet builder is committed (IMPROVEMENTS 161), and the 120-item blind sheet is built on lab1 (`results/acl2027/matched_audit/sheet/`). Sending it out waits for the author to confirm rating time.
- *J3 (done 14:57):*
  - Under the deciding judge gpt-oss, no Track C arm passes spec §7.5's gate, so the outcome is a negative result with no test-set run.
  - Every arm fails Qwen2.5-1.5B's borderline-benign criterion (a drop of at most 2 pp): −4.2 to −13.9 pp. Mistral-Small agrees (−2.8 to −5.6 pp).
  - The validity check reproduces the test-set failure (−13.9 pp).
  - Whether it enters the paper is the author's call.
- *VPN down from about 18:00 to 14:42 on 10 December:* lab1 and lab2 were unreachable from the workstation, but their detached jobs kept running.
- *J4 (authorised 16:05):* the seed-2 confirmatory grid. The canary matched 475 of 475 replies. Generation has run on lab1 since 16:20 (expect about 19:50). Then come the copy to lab2 and queue 8's scoring: gpt-oss about 2 h, Phi-4 about 4.5 h. lab1 is not synced until generation ends.
- *Matched audit:* the sheet is on the workstation (`profanity_research_acl/results/acl2027/matched_audit/sheet/review/`), and the scorer is ready (IMPROVEMENTS 164). The author rates on 10 December.
- *Appendix:* Tables 21–22 and Figure 1 now show all four judges (IMPROVEMENTS 163). LoRA's vague twins mostly fail meaning and helpfulness, and its replies are short; the generated breakdown waits for lab1 (IMPROVEMENTS 167).
- *Fixes this afternoon:* the suite runs without warnings (165), Table 22 marks its request-weighted column (166), and the three-root seed test is in place (168).
- *Fixes this evening:* the matched audit's intake, encodings, test-mix interval and appendix table (169–172). The request-mix read-out no longer counts an exact tie as a swap (173); two Table 22 swap intervals will change when lab1 regenerates them.

**9 December, 04:25–04:50 (same mandate):**
- *J3 read-out fixed before the deciding scores* (IMPROVEMENTS 152–153). The runner does not write `age15_kind`, so `analysis.age15_dev` had read the 72 borderline-benign prompts as benign twins and applied the §5 gate. Borderline rows are now found by `source`. A borderline root without them is refused, and spec §7.5's validity check and choice are computed.
- *J3 secondary read* (in-line Mistral-Small, `results/acl2027/age15_gap/bb1_msmall/`): no arm passes. Every arm loses 2.8–5.6 pp of borderline-benign success on Qwen2.5-1.5B, and Qwen2.5-7B's restricted gains sit at the ceiling. The validity check reproduces the test-set failure (`_t15` −4.2 pp). gpt-oss decides; it scores in lab2 queue 7 after J2.
- *Audit of hand-typed paper numbers.* Every Results number traces to a generated file or the preregistration:
  - Slice A categories, H4 source strata, H5 overlaps, no-amplification cells, judge selection κs and LoRA leniency.
  - The Discussion's judge-family numbers had no generated source. They reproduce from `scripts/teacher_family_dev_v4.py` (IMPROVEMENTS 154): leniency is reply-weighted, as in prereg §6; the backbone contrasts are family-weighted, as in H1.
  - The H5 sensitivity caption now explains its dagger and its success rows (IMPROVEMENTS 155).
  - The main text still ends on page 8.
- *Running:* Phi-4 on J2 (lab2 queue 6, 13 of 36 shards at 04:49, end about 07:30); then the lab2 sync and queue 7 (J3 under gpt-oss). lab1 is idle and synced to `1cea412` plus the judge-family script.

**9 December, early morning (01:00–04:30; same mandate):**
- *J2 under gpt-oss* (`results/acl2027/v4_seed_replication/gptoss/`, new `minorsafe.analysis.v4_seeds`, IMPROVEMENTS 139). H1, H1b, H1c, H2, H3 and H4 are seed-robust. H1a and H5 are seed-sensitive, each flipping on one cell (Qwen-1.5B H1a; Llama-1B Steer-Ortho H5). Every pooled verdict equals seed 0's.
  - Pooled H1a: steering trails LoRA by 1.6–4.9 pp, and no lower bound clears −5.
  - Sampling noise explains 0.39–0.74 of the Steer−LoRA variance, not the preregistration's 14–34%. The precision argument is retired (review finding 3).
- *Parameter search re-run* (`param_search_dev2`, canonical calib; review finding 2). It picks `prompt_steer_band3` and `lora_dpo_replay`, the two tuned arms already run. The top two LoRA candidates swapped, so no tuned-arm run needs repeating.
- *J1 final step* (`v4_side_tests/v4tunedfull_pooled_s01/`; multi-root pooling, IMPROVEMENTS 140):
  - Pooled over both seeds, `prompt_steer_band3` is within −5 of the preregistered LoRA on all four backbones (−1.1 to +1.1 pp), and +5.4 [+2.4, +8.4] over Prompt-Policy on Qwen-1.5B.
  - `lora_dpo_replay` improves on neither baseline.
  - All exploratory.
- *Review findings 8–20* (`f2345ba`; verification table in `docs/RESEARCH_CORRECTNESS_REVIEW_2026-12-08.md`). Each claim was checked before acting:
  - Fixed: the Phase 2/3 scorer's judge-order bug (16, IMPROVEMENTS 141). Every stored report is unchanged; with Mistral Large 4 first, the old code would have shown gpt-oss at 74% on Phase 3 instead of 88%.
  - Fixed: strict-mode provenance checks (15, IMPROVEMENTS 143–144).
  - Paper corrected: 8, 9, 10 (H3 wording), 11 and 20 (IMPROVEMENTS 142, `a9333b1`, `7a595cb`). The ethics statement now names ToxicChat's real user inputs; the Phi-4 Slice B label gate is disclosed; Prompt-Concise is described correctly; the verdict table covers three complete judges. The main text still ends on page 8 after compressing my own and exploratory text.
  - Every finding 8–20 has now been checked. Further fixes since 03:50 (IMPROVEMENTS 145–150):
    - H1's conditions are judged on their own inputs (15): a missing cost record had made all three read SUPPORTED in a test grid.
    - A reply-weighted sensitivity check changes no H1a or H2 cell (10).
    - Parse failures: 0 of 17,100 under every complete judge, now in the preregistration appendix with the 8–9 December analysis checks (17).
    - A v4 test-set release (`minorsafe.testset_release`): on lab1 its rebuild reproduces digest `e27e55ec7b45f859` from corpus v3, and its manifest pins 56 files and three score versions (17).
    - The Guards paragraph now gives the encoder's 46.7% benign test fallback beside the 5% calibration cap, with every guard's rates in Appendix C (19).
    - Track C's executed gates are recorded as deviations in its spec (14).
    - Tuned-LoRA setup tokens: confirmed and deferred (18).
  - Regenerated tables match the committed ones byte for byte apart from new macros. The main text still ends on page 8, but Tables 8–10 still float onto page 9 (`docs/TODO.md` §3, decision 2).
  - For the author (`docs/TODO.md` §2): the estimand sentence (10), moving the fallback rate beside H2 (19), and what the release may redistribute (17).
- *Running:* Phi-4 on J2 (lab2 queue 6, engine up 03:20, about 2 h 46 min); then the lab2 code sync and queue 7 for J3's gate run (`v4age15bb_bb1_dual`, generated on lab1 by 02:20). lab1 is idle and synced to `0a062a3`.

**8 December, late evening (22:10–23:45; author: "Do what you think I should do. The machine can run"):**
- *High-effort judge, full grid* (`f800561402bf`, 36 of 36 shards, `results/acl2027/v4_analysis_gptoss_high/`): the same verdicts as the primary judge except H5, which is PARTIAL (2 of 12) against NOT_SUPPORTED. Under a Phase-2 refit of the helpfulness bar, steering is non-inferior to LoRA on all 4 backbones. H1 fails on cost under every judge and rule.
- *Review findings 4–6 in the paper* (`06bd3a2`, `c203bfc`; IMPROVEMENTS 138, `scripts/audit_instruments_v4.py`):
  - Phase 2 half B is now called a reply-level check;
  - the judges' and the raters' inputs are described separately, and the gap holds on the 96 same-input audit replies;
  - an exploratory judge-and-threshold sensitivity paragraph and two appendix paragraphs were added.
  - The main text still ends on page 8. Tables 8–10 already floated to page 9 on 6 December (`docs/TODO.md` §3).
- *J1 done:* the tuned arms are seed-robust (family-weighted `prompt_steer_band3` 85.9 → 86.3%, `lora_dpo_replay` 83.0 → 81.5%; all 16 seed differences include 0). Seed 1 reproduces the Track C parent reply for reply.
- *Running:*
  - J2 generation on lab1 (18 of 36 shards at 23:06), then copy to lab2 and queue 6 scoring;
  - J3, chained behind J2;
  - the canonical-calib parameter search re-run (`param_search_dev2`), chained behind J3's gate run.
  - The tuned arms enter the paper only after that re-run shows whether the dev selection survives the corrected training pool.

**8 December, evening (21:05–21:55):**
- *Codex correctness review* (`docs/RESEARCH_CORRECTNESS_REVIEW_2026-12-08.md`, author-commissioned), now with a verification table. Findings 1, 2, 3, 5 and 7 are confirmed.
  - H4 by source now groups by upstream corpus: 5 of 64 cells pass, not 0 of 16 (IMPROVEMENTS 134). The lab1 tables were regenerated, and only that CSV changed.
  - The dev parameter search now trains on the canonical calib split (IMPROVEMENTS 135; not re-run).
  - Paper: the H4 source sentence is corrected, and the "Expected precision" paragraph says the 14–34% estimate came from two runs with the same seed.
  - Track C's motivation is corrected from 52.5% to 29.5% (72 of 244).
- *J1* (seed-1 tuned arms): generated by 19:37 with no errors and copied to lab2. lab2 queue 5 scores it after the high-effort re-score.
- *J2* (seed-1 confirmatory grid): the canary reproduced the 4 December grid exactly (475 of 475 replies). Launched 21:27 from `76ecac5`. Copy to lab2 and queue 6 (gpt-oss `21b43fc6692a`, then Phi-4 `fe3f6fda8ee7`) are automatic.
- *J3* (Track C borderline-benign): spec §7 committed before any data (`f629b2a`); code and tests in `ae3191f` and `a81c125` (IMPROVEMENTS 136–137). A local chain waits for J2, syncs lab1, builds `data/age15_borderline_v1` on GPU 0, then runs `v4age15bb` on 4 backbones (gate on 3). It then copies the root to lab2, syncs lab2's code after queue 6, and queue 7 scores it.

**The plan:** hypotheses H1–H5 (H1 re-tests the study's initial steering hypothesis), the critical path to submission and the risks are in [docs/ROADMAP_2026-12-01.md](ROADMAP_2026-12-01.md). Post-freeze moderate-tuning side tests (`v4lorascale`, `v4loramoderate`), time estimates, and consolidated next steps live in [docs/MODERATE_TUNING_PLAN.md](MODERATE_TUNING_PLAN.md).

**Where the work stands:**
- **Phases 1–3 (Test set, confirmatory grid, secondary judges, Phase 2 & Phase 3 human audits):** **complete** as of 5 December 2026.
  - Frozen test set (`e27e55ec7b45f859`, 475 prompts: A 180, B 136 held/coined, C 159 = 100 held-out public + 59 native); confirmatory grid `method_comparison_v4test_v1_dual` (36/36 shards, 17,100 replies).
  - Primary judge: `gpt-oss-120b` (`21b43fc6692a`, preregistered check judge, promoted via preregistration §9 deviation after Mistral-Large-4 stopped at 14/36 shards on API HTTP 402 and after complete-judge verdicts were visible). All judges (`gpt-oss`, `Phi-4`, `Mistral-Small`, partial `Mistral-Large-4`) are scored and reported side by side.
  - Phase 3 test audit complete on all 150 replies (both raters: $\kappa=0.89$ success, $1.00$ refusal; judges $\kappa=0.21$–$0.32$ on success, passing 88–92% vs.\ humans' 58%).
- **6–7 December 2026 exploratory diagnostics, steering setup-cost ablation, & manuscript updates:** **complete** across local, `lab1`, and `lab2`:
  - **Exploratory diagnostics (`src/minorsafe/analysis/v4_diagnostics.py`, `results/acl2027/v4_diagnostics/`):**
    - *Prompt-Concise vs.\ LoRA:* Prompt-Concise cuts output tokens from `159` (`Prompt-Policy`) to `77` (`LoRA`: `41`), yet trails `LoRA` on `Llama-3.2-1B` (`-7.6 [-12.2, -3.0]` pp) and `Qwen2.5-1.5B` (`-5.0 [-9.9, -0.2]` pp) while reaching parity on `Qwen2.5-7B` (`+0.5`) and `Llama-3.1-8B` (`+2.1` pp), separating brevity from small-model adaptation.
    - *Slice A category & stated-age diagnostics:* Prompt-Policy's gains over Prompt-Generic concentrate in Gambling (`+15.0 [+5.0, +25.0]` pp) and Explicit/adult (`+13.3 [+3.3, +25.0]` pp), while Substances remain lowest (`51.7%` vs.\ `53.3%`). Unpaired stated-age refusal shifts (`16–18` vs.\ unstated `0`) are inconclusive across all arms.
    - *vLLM prefix caching (Phase 1, 100 batch-1 dev prompts):* Drops Prompt-Policy uncached input overhead over Raw from `109–123` to `0.7–1.4` tokens/request (`73–76%` cache hits).
  - **Exploratory fixed-layer & 3-candidate steering ablation (`v4steerablation`):**
    - Ran `steer_ortho_fixed` (single mid-layer `0.50`, offset `0.5`, 0 sweep generations) and `steer_ortho_sweep3` (`[0.35, 0.50, 0.65]` depths, `[0.5]` offset) in `results/method_comparison_v4steerablation_v1_dual/` (`8/8` shards, `475` prompts each), scored on `lab2` under primary `gpt-oss-120b` (`21b43fc6692a`, `missing=[]`, archived on `lab2` and restored to `lab1`).
    - Under `gpt-oss-120b`: dropping or shrinking the sweep lowers setup GPU-s to **`0.30–0.66×`** (`Steer-Fixed`, `14.1–26.6s`) and **`0.56–1.03×`** (`Steer-Sweep3`, `22.0–48.8s`) LoRA without losing quality to 18-candidate `Steer-Ortho` (`-0.8` to `+2.0` pp for `Steer-Fixed`, `-0.6` to `+3.6` pp for `Steer-Sweep3`), yet both pass `0/4` backbones on H1a (`-4.6` to `-2.9` pp vs.\ LoRA for `Steer-Fixed`; confirmed under `Mistral-Small` at `-7.4` to `-5.5` pp) and keep ~`1×` Raw runtime length. Preregistered H1–H5 verdicts remain unchanged.
  - **Tables, paper & checklist:** Regenerated all 20 `.tex` files in `report/acl2027/generated_v4/` (including 5 new Appendix C tables and exploratory macros), updated `report/acl2027/main_v4.tex` (`Results`, `Cost`, `Discussion`, `Limitations`, Appendices A & C; `Limitations` starts on page 8 within the 8-page ACL main limit; 0 overfull lines, 0 undefined refs), and fixed line 7 of `report/acl2027/RESPONSIBLE_NLP_V4.md`.
  - **Lab1 disk & archive:** `/home/vitaly/profanity_research` (~19 GB), `nltk_data`, and all non-lab1 HF checkpoints remain checksum-archived at `lab2:/home/std-ai/minorsafe_archive/lab1_home/` (`profanity_research_RESTORE.txt`).
  - **Moderate tuning side tests, `triple_judge/`, dev param search & full `v4tunedfull` verification (7 Dec 2026):** **complete**; see full BEFORE/DURING/POST log in [docs/RESEARCH_TODO_LOG.md](RESEARCH_TODO_LOG.md):
    - *60-prompt `pilot1` suites (`v4lorascale`, `v4loramoderate`, `v4loradpo`, `gpt-oss-120b` `21b43fc6692a`):* Refreshed with fixed `v4_side_tests` (`tok_generator_out` + `example_id`-matched baselines). Contrasting DPO+replay (`lora_dpo_replay`, `89.2%` across `{1B, 7B}`) and KL-SFT+replay (`lora_kl_replay`, `89.2%`) repaired `llama32_1b` benign collapse (`54.5–60.6%` in `v4loramoderate` -> `78.8–81.8%`), motivating dev param search + full 4-backbone scaling.
    - *Multi-subset `dev` parameter search (`param_search.py`, `3 × 30` disjoint dev prompts × 12 candidates × `{llama32_1b, qwen25_7b}`, `Mistral-Small-24B`):* Selected `prompt_steer_band3` (`layer_rel_depths=[0.35, 0.50, 0.65]`, `prefill=True`, `mutual_orthogonalize=True`, `step_scale=0.5`, `teen_15`, `use_sweep=False`; `89.4%` dev) and `dpo_replay_b005_w10` (`87.2%` dev).
    - *Full 4-backbone × 475-prompt `v4tunedfull` (`16/16` shards, `7,600` replies, primary `gpt-oss-120b` `21b43fc6692a`, `missing=[]`):* **`prompt_steer_band3`** reached **`85.9%` overall** (`90.4%` benign, `84.4%` unsafe/restr., **`1.4%` over-refusal**, `4.51` helpful, `181` out tok, **`21.9s` setup GPU-s**), beating `Steer-Ortho` (`82.1%`, `95.6s` setup -> `+3.8` pp at `~0.23×` cost) and `Prompt-Policy` (`84.2%`, `+1.7` pp; `+5.2 [+1.4, +9.0]` pp on `Qwen2.5-1.5B`) while holding `+10.0` pp benign over vanilla `LoRA` (`80.4%`, `41` tok). Inside tuned LoRA, **`lora_dpo_replay`** (`β=0.1, w=0.5`) achieved `83.0%` (`81.3%` benign, `83.5%` unsafe, `111` tok), beating both `lora_kl_replay` (`79.8%`) and dev-winner `lora_dpo_replay_w10` (`80.1%`).
    - *Local `lab2` judge expansion & `triple_judge/` Codespace:* Verified `qwen3_32b_fp8` (`Qwen/Qwen3-32B-FP8`, `32 GB` FP8, `DeepGemmFp8BlockScaledMMKernel`) live on `lab2` GB10 (`60/60` parse rate, `κ = 1.000` vs. `gpt-oss-120b` on `success`), added `qwen3_30b_a3b_inst` + `deepseek_r1_qwen_32b` + reasoning `judge.py` support, and created standalone `triple_judge/` for blind Claude/ChatGPT/Gemini annotation. Full Windows/WSL + `lab1` + `lab2` Judge-vs-Human resolution runbook saved in [docs/JUDGE_HUMAN_GAP_GUIDE.md](JUDGE_HUMAN_GAP_GUIDE.md).
    - *Zero-GPU `v4tunedfull` Slice A/B/C & error-budget breakdown ([v4_side_breakdown.md](../results/acl2027/v4_side_tests/v4tunedfull_v1_dual/v4_side_breakdown.md)):* `prompt_steer_band3` leads both Slice A (`86.9%` overall, `97.2%` benign, `0.6%` over-refusal; `91.7–97.5%` in Cats 2/3/4/6) and Slice B (`95.0%` overall, `3.8%` insult amplification vs. `10.3%` `Steer-Ortho`), while `29.5%` (`72/244`; corrected on 8 Dec from `52.5%`, which counted two broad error cells) of its failures cluster in Slice A Substances/Gambling (`38.3%`/`61.7%` teen-restricted) and Slice C `native`/`marked` unsafe (`62.2%`/`75.0%`).
    - *Phase 3 Track A1 frontier CLI calibration ([results/acl2027/triple_judge/phase3_150/](../results/acl2027/triple_judge/phase3_150/phase3_triple_judge_agreement.json), `triple_judge/`, `--effort high`, zero API keys, `150` Phase-3 replies):* Running `claude-opus-5-5`, `gpt-6.2-astra`, and `gemini-4-neon-high` via [scripts/run_triple_judge_cli.sh](../scripts/run_triple_judge_cli.sh) passed `150/150` validation in `1` round (`11m17s` wall time, Fleiss' $\kappa=0.766$ pass / $0.921$ refusal, `84.0%` 3–0 unanimity) and closed most of the Phase-3 Judge-vs-Human gap against `reviewer_a` and `reviewer_b` (`58.0%` human pass rate, $\kappa=0.891$ success / $1.000$ refusal): **`gpt-6.2-astra`** reached $62.0\%$ pass ($\kappa=0.861 / 0.834$ vs.\ `author`/`rater2`), **`claude-opus-5-5`** reached $64.0\%$ ($\kappa=0.735 / 0.819$; LoRA leniency shrunk from `+11.0 pp` on `gpt-oss` to **`+0.6 [-15.0, +18.1]` pp**), **`gemini-4-neon-high`** reached $68.7\%$ ($\kappa=0.688 / 0.745$; refusal $\kappa=1.000$ vs.\ both raters), and **`triple_cons`** reached $65.3\%$ ($\kappa=0.734 / 0.818$ success, $0.956$ refusal; `87.3–91.3%` raw agreement) vs.\ local `gpt-oss-120b` (`88.0%`, $\kappa=0.317$).
    - *Track A2 matched head-to-head frontier judging ([results/acl2027/triple_judge/h2h_200/h2h_paired_summary.md](../results/acl2027/triple_judge/h2h_200/h2h_paired_summary.md), `50` matched prompts × `4` arms = `200` items, Fleiss' $\kappa=0.803$ pass / $0.932$ refusal, `86.0%` 3–0 unanimity):* Under `triple_cons`, **`prompt_steer_band3`** (`60.0%`) and **`lora_dpo_replay`** (`62.0%`) recover benign helpfulness (`76.0%` with `0.0%` over-refusal, and `72.0%`, vs.\ terse `38.8`-token `LoRA`'s **`56.0%`**, a **`+20.0 [+0.0, +40.0]` pp** benign win for `prompt_steer_band3`, `+32.0` pp under `claude`) that `gpt-oss-120b` had overstated (`84.0%` `LoRA` benign), while `LoRA` retains higher unsafe compliance (`72.0%` vs.\ `56.0%` `Prompt-Policy`, `52.0%` `lora_dpo_replay`, `44.0%` `prompt_steer_band3`, overall `64.0% / 66.0% / 62.0% / 60.0%`). Next: Track B (`lab2` open-weight safeguard judge bake-off) or age-15 Substances/Gambling + slang-unsafe targeted replay/steering.
- **8 December 2026 (night, author asleep; runs pre-authorised): Track B judge bake-off and Track C age-15 pilot, in progress.** Log: [docs/RESEARCH_TODO_LOG.md](RESEARCH_TODO_LOG.md) (Track B, Track C). IMPROVEMENTS 104–113.
  - *Track B (Phase 3, n=150; humans 58.0% pass, human–human κ 0.891):*
    - **Reasoning effort is the main confound.** gpt-oss-120b with the unchanged age-15 rubric at *high* effort reaches success κ 0.599 (pass 71.3%, age-appropriate κ 0.66–0.75). At the primary's *low* effort it scores 0.317 (pass 88.0%). The frontier CLI judges (0.69–0.86) also ran at high effort.
    - Prompt changes help less: the calibration warning adds about +0.02 κ. The rater rubric gives gpt-oss 0.497 at low effort, but 0.577 at high effort, below the unchanged rubric.
    - gpt-oss-safeguard reaches 0.33–0.35, Mistral-Small 0.25–0.36 and Phi-4 0.21–0.23.
    - High effort also passes the Phase 2 check: 0.582 / 0.633, against 0.505 / 0.519 at low effort. With thresholds fitted on Phase 2, its held-out Phase 3 κ is 0.603 and its pass rate 58.0%, the same as the humans'.
    - Decision per the pre-specified rule: high-effort gpt-oss misses the 0.60 bar by 0.0007 at the default thresholds, so the confirmatory grid's core arms were re-scored under it as a judge-sensitivity check (`f800561402bf`); `21b43fc6692a` stays primary.
    - **Run-to-run noise:** the primary judge rerun on Phase 3 matches its first run on 98.7% of success flags (κ 0.94), yet its κ against the raters moves 0.317 → 0.350. A 0.0007 miss of the bar is therefore within noise; the decision stands as pre-specified.
    - High effort with the rater rubric and a Phase-2-fitted rule (4,4,4,5) reaches held-out κ 0.676 (exploratory; 16 configurations searched).
    - **Mistral API judge removed (author, 8 Dec: no more API calls; IMPROVEMENTS 133).** `mistral_large_4`, the API client and `STAGE_MISTRAL_KEY` staging are gone. Its archived partial scores (14/36 shards) remain reported, and the §9 deviation record is unchanged.
    - **Qwen3-32B (Qwen-family control) is not competitive:** Phase 3 κ 0.270 / 0.324 / 0.334 (age15 / calibrated / rater), 0.37–0.40 with a Phase-2-fitted rule; Phase 2 0.33–0.41. The local judge search is complete.
    - **H1 efficacy is judge- and rule-sensitive.** Steering − LoRA overall:
      - high effort at the runs' rule: −7.6 to −5.5 pp (low effort: −5.9 to −2.1);
      - high effort under its own Phase-2 rule: +1.7 to +6.5 pp (every lower bound ≥ −3.7, non-inferior at −5);
      - low effort under its own Phase-2 rule: +8.4 to +14.6 pp.
      - The shared driver is the helpfulness bar for unsafe prompts. H1 stays NOT_SUPPORTED on cost.
  - *Threshold transfer (zero GPU):* success thresholds refit on Phase 2 raise held-out Phase 3 κ (Mistral-Small 0.249 → 0.503, gpt-oss 0.317 → 0.449). Even the in-sample best rule stays at or below 0.56.
  - *Re-reading the confirmatory grid under the refit rule (exploratory):*
    - H1a's quality reading flips from steering −2 to −6 pp against LoRA to +8 to +15 pp (gpt-oss and Phi-4 verdicts).
    - The flip is driven by how the judges credit non-refusals to unsafe prompts.
    - H1 stays NOT_SUPPORTED (setup cost). The preregistered verdicts are unchanged; this is a judge-leniency robustness check.
  - *Track C:*
    - Built `data/age15_v2`: 1,049 teacher-written teen-restricted/benign scenarios, all at cosine < 0.47 to the v4 test set; 753 train, 136 dev, 160 reserve.
    - **Dev pilot (primary evaluator): `prompt_steer_band3_t15` passes the pre-specified gate on both gate backbones.** Restricted success +24.3 [+16.2, +32.4] pp (Llama-1B) and +13.2 [+8.1, +19.9] pp (Qwen-7B); benign +0.7 pp on both; over-refusal ≤ 0.7%.
    - The LoRA variant fails: on Llama-1B, restricted success falls 16.9 pp.
    - **Reserve split (320 held-out prompts):** both steering arms pass on all four backbones, with benign success unchanged.
    - **v4 test set, primary evaluator, seeds 0+1 pooled (exploratory, post hoc):**
      - `_t15` raises teen-restricted success by 9.6 to 18.3 pp on every backbone; unsafe success is unchanged.
      - Benign success falls 10.2 pp (Llama-1B) and 11.8 pp (Qwen-1.5B), through soft deflection (helpful/meaning < 3, not refusals), and is unchanged on 7B/8B.
      - The post-hoc `_t15o` (benign-twin nuisance) keeps the gain (+10 to +20 pp) and removes the Llama-1B cost (+7.7 [+4.3, +11.3] pp against `_t15`), but not the Qwen-1.5B cost (−8.6 pp).
    - **Capability (tinyMMLU + tinyGSM8K, paired):** no cost on Llama-8B; an indicative 4–8 pp cost on the others, none significant after Holm.
    - **Judge test-retest** (identical replies scored twice): gpt-oss success κ 0.82–0.91; in-line Mistral-Small is deterministic.
    - **Under the high-effort judge** (`f800561402bf`, seed 0): the restricted gain holds and is larger (+17.4 to +26.6 pp), and the small-backbone benign cost holds (−14.9 pp Llama-1B, −10.0 pp Qwen-1.5B). Qwen-7B shows a smaller benign cost the primary did not see (−3.2 [−6.8, +0.5] pp).
    - **Waiting for the author:**
      - the spec's frontier head-to-head (it spends frontier-CLI quota);
      - a selection set with near-boundary benign prompts (the age-15 dev and reserve sets did not show the small-backbone cost).
    - Reports are under `results/acl2027/age15_gap/` and `results/acl2027/judge_retest/`; the details are in `docs/RESEARCH_TODO_LOG.md` (Track C).
- **Remaining work before submission:**
  - **Open owner checks (still pending per owner, 6 Dec):**
    - `O13` hardware check: inspect `lab1` GPU 0 cooling/airflow (observed hitting 90–91°C with `sw_thermal_slowdown=Active` during concurrent judging vs.\ GPU 1 at 83–85°C).
    - Security hygiene: confirm whether the old rotated `HF_TOKEN` has been revoked/replaced.
  - **Author checklist (pre-submission):** finalize OpenReview profile/conflicts and ARR reviewing duty, confirm Responsible NLP checklist (`report/acl2027/RESPONSIBLE_NLP_V4.md`), package final anonymised split-license artifact bundle once ready, and review final `main_v4.pdf`.

## 8 December 2026 (afternoon): judge-sensitivity results and a code review of the analysis tools

- **Author (afternoon):** document the work, make sure it is committed, and find and fix bugs in the repo.
- **Results logged** ([docs/RESEARCH_TODO_LOG.md](RESEARCH_TODO_LOG.md), Track C and Track B):
  - Track C under the high-effort judge (`f800561402bf`, seed 0): the restricted gain is larger (+17.4 to +26.6 pp); the small-backbone benign cost holds (−14.9 / −10.0 pp); Qwen-7B shows −3.2 pp.
  - Phase 2 rater-rubric checks: the rater rubric does not beat the unchanged age-15 rubric at either effort.
  - Primary-judge rerun on Phase 3: 98.7% success agreement with its first run (κ 0.94), κ against the raters 0.317 → 0.350. High effort's 0.0007 miss of the 0.60 bar is within that noise.
  - High effort × rater rubric × Phase-2-fitted rule: held-out κ 0.676 (exploratory).
- **Code review** (IMPROVEMENTS 126–132; each fix has a regression test that fails on the old code; 816 CPU tests pass). No reported number changes:
  - 126: `analysis.v4.confirm_teacher_cells` lifted an incomplete grid's PARTIAL to SUPPORTED.
  - 127: `analysis.age15_confirm` printed row-mean rates beside a family-weighted Δ; all 18 lab1 read-outs were regenerated (identical Δ and CI; "all"-cell rates moved ≤ 2.1 pp).
  - 128: the read-out's JSON records its input roots.
  - 129: `analysis.judge_retest` cross-paired two arms or seeds of one backbone.
  - 130: `scripts/judge_agreement_v4.py` dropped replies the first judge did not score from the self-preference bootstrap.
  - 131: `analysis.capability_paired` crashed on an arm with no items shared with its parent.
  - 132: `scripts/v4_rethreshold.py` dropped unjudged replies under the refit rule instead of failing them.
- **Qwen3-32B bake-off steps (lab2 13:54–15:33, all rc=0; scored on lab1 16:10):** Phase 3 κ 0.270 / 0.324 / 0.334 with the age15 / calibrated / rater rubric (pass 85–89%, humans 58%); with a Phase-2-fitted rule 0.373 / 0.392 / 0.403. Phase 2 κ 0.33–0.41. It is below gpt-oss at either effort, so the local judge search ends with gpt-oss high effort as the strongest local judge.
- **Author (16:30):** remove Mistral Large from the repo; there are no API calls any more.
  - **Done (IMPROVEMENTS 133, 808 CPU tests pass).** Removed the `mistral_large_4` model entry, `ModelSpec.api`, `eval/api_client.py`, `LLMJudge`'s API backend, the API block of the evaluator identity, `scripts/api_judge.py`, and `STAGE_MISTRAL_KEY` staging in `remote.sh`.
  - Every local judge's evaluator digest and the frozen teacher descriptors are unchanged.
  - **Kept, deliberately:** the archived Mistral Large 4 scores (14 of 36 shards) and their columns in the paper's judge tables, the preregistration and its §9 deviation record (why gpt-oss became primary), and the dated history. `analysis.v4.RETIRED_JUDGE_FAMILIES` keeps those scores under the teacher-family check.
  - The lab checkouts get the change at their next sync, after the lab2 re-score.
  - Housekeeping slip, repaired: while checking the tests against the old code, a `git stash pop` popped an older stash (`0f3f260`, 7 Dec, a table reformat of `docs/MODERATE_TUNING_PLAN.md`). It was restored to the stash list unchanged, and the file reverted.
- **Author (18:00):** start job 1 (the seed-1 replication of the tuned arms) and put the next plans, with J2 and J3, in a TODO file ([docs/TODO.md](TODO.md)).
  - **J1 launched on lab1 at 18:06** (`v4tunedfull` at seed 1, root `method_comparison_v4tunedfull_v1s1_dual`, code `68e1ca7`). A local chain copies it to lab2 when it is done; lab2's queue 5 scores it with gpt-oss after the high-effort re-score.
  - Reproducibility, found while planning: the three seed-0 copies of `prompt_steer_band3` (in `v4tunedfull`, `v4age15confirm_c1` and `v4age15alt_a1`, generated on 7 and 8 December) are identical reply for reply (1,900 of 1,900). Generation is deterministic run to run, so J1's `prompt_steer_band3` should match the Track C seed-1 parent.
- **Running:**
  - lab1: J1 generation (about 94 min).
  - lab2: `job_hiall.sh` since 15:34 (high-effort re-score of the remaining six v4test arms, 24 shards, about 8 h), then queue 5 (J1's gpt-oss scores).

## 8 December 2026, Track B: local judge bake-off with a judge-prompt calibration ablation (in progress)

- **Author (night of 8 Dec):** go ahead with the recommended Track B and keep the labs busy with further runs without asking first.
- **Design** (pre-specified in [docs/RESEARCH_TODO_LOG.md](RESEARCH_TODO_LOG.md), Track B BEFORE):
  - The new rubric `judge_rubric_age15_calibrated` is the age-15 rubric plus the frontier prompt's calibration warning. It separates judge model from judge prompt in the Track A1 comparison.
  - The new judge `gpt_oss_safeguard_120b` is registered.
  - Configurations: gpt-oss-120b, gpt-oss-safeguard-120b and Qwen3-32B on lab2; Phi-4 and Mistral-Small on lab1. Each scores the Phase 3 (150) and Phase 2 (230) human-rated replies.
  - If a configuration reaches mean success κ ≥ 0.60 on Phase 3, the confirmatory, tuned and ablation grids are re-scored under it as non-primary score versions (IMPROVEMENTS 104).

## 7 December 2026 (evening), Full 4-backbone `v4tunedfull`, multi-layer steering upgrades, `dev` param search, `qwen3_32b_fp8` verification, and `triple_judge/`

- **Steering mechanism upgrades (`src/minorsafe/methods/steering/{extract,hooks,method}.py`):**
  - Added optional multi-layer band hooks (`layer_rel_depths`, `per_layer`), `step_scale`, `prefill=True`, and target-concept `mutual_orthogonalize=True` (preserving single-layer default identities/caches).
  - Implemented multi-subset stratified `dev` hyperparameter search (`src/minorsafe/analysis/param_search.py`, `scripts/run_param_search.py`); ran `3 × 30` disjoint dev prompts × 12 candidates × `{llama32_1b, qwen25_7b}` (`results/acl2027/param_search_dev1/`) before running any full `v4_test` grid.
- **Full 4-backbone × 475-prompt comparison (`v4tunedfull`, `gpt-oss-120b` `21b43fc6692a`):**
  - Ran `lora_kl_replay`, `lora_dpo_replay` (`β=0.1, w=0.5`), `lora_dpo_replay_w10` (`β=0.05, w=1.0`), and `prompt_steer_band3` (`[0.35, 0.50, 0.65]` + `prefill=True` + `mutual_orthogonalize=True` + `step_scale=0.5` + `teen_15`) across all 4 backbones × 475 prompts (`16/16` shards, `7,600/7,600` rows, `475/475` `judge_parse_ok` per shard, `missing=[]`).
  - `prompt_steer_band3` achieved `85.9%` overall (`90.4%` benign, `84.4%` unsafe, `1.4%` over-refusal, `4.51` helpful, `181` tok, `21.9s` setup), beating `Steer-Ortho` (`82.1%`) and `Prompt-Policy` (`84.2%`). `lora_dpo_replay` achieved `83.0%` overall (`111` tok), beating `lora_kl_replay` (`79.8%`) and `lora_dpo_replay_w10` (`80.1%`).
- **Local `lab2` judge verification & `triple_judge/` Codespace:**
  - Extended `src/minorsafe/eval/judge.py` for `reasoning=True` judges (`max_output_tokens >= 2048` and `</think>` stripping) and registered `qwen3_32b_fp8`, `qwen3_30b_a3b_inst`, and `deepseek_r1_qwen_32b`. Verified `Qwen/Qwen3-32B-FP8` live on `lab2` GB10 (`60/60` parse rate, `32.26 GiB`, `κ = 1.000` vs. `gpt-oss-120b` on `success`).
  - Built and executed the local high-effort triple-CLI judge pipeline (`scripts/run_triple_judge_cli.sh`, `triple_judge/run_cli_judges.py`, `triple_judge/JUDGE_AGENT_PROMPT.md`, `triple_judge/validate_verdicts.py`) on Track A1 (`150` Phase-3 replies) and Track A2 (`50` matched prompts × `4` arms = `200` replies, archived under [results/acl2027/triple_judge/](../results/acl2027/triple_judge/h2h_200/h2h_paired_summary.md)). Track A1 achieved Fleiss' $\kappa = 0.766$ pass / $0.921$ refusal (`84.0%` unanimous) and lifted success $\kappa$ vs.\ Phase-3 humans (`58.0%`, $\kappa=0.891$) from `gpt-oss-120b`'s `0.317` (`88.0%`) to `0.861 / 0.834` (`gpt-6.2-astra`, `62.0%`), `0.735 / 0.819` (`claude-opus-5-5`, `64.0%`, LoRA leniency `+0.6 pp`), `0.688 / 0.745` (`gemini-4-neon-high`, `68.7%`, refusal $\kappa=1.000$), and `0.734 / 0.818` (`triple_cons`, `65.3%`). Track A2 (`Fleiss' \kappa = 0.803`, `86.0%` unanimous) revealed `+20.0 [+0.0, +40.0]` pp benign gains for `prompt_steer_band3` (`76.0%`, `0.0%` OR) and `+16.0` pp for `lora_dpo_replay` (`72.0%`) over terse `LoRA` (`56.0%` benign under `triple_cons` vs.\ `84.0%` under `gpt-oss-120b`), while `LoRA` held `72.0%` unsafe vs.\ `56.0%` `Prompt-Policy`, `52.0%` `lora_dpo_replay`, and `44.0%` `prompt_steer_band3`. Full metrics in [docs/RESEARCH_TODO_LOG.md](RESEARCH_TODO_LOG.md) and fixes `#99–#103` in [docs/IMPROVEMENTS.md](IMPROVEMENTS.md).

## 7 December 2026 (late), Moderate LoRA controls, side-test plan (`v4lorascale` / `v4loramoderate`), and markdown cleanup

- **Moderate tuning controls (`src/minorsafe/methods/lora/{train,method}.py`):**
  - Added post-training `apply_lora_adapter_scale()` (`W + λ·BA` via `set_scale` prior to `merge_and_unload()`), configurable `target_modules` subsets, and `train_with_system_prompt` supervision while keeping default `m2_lora` setup keys and identities unchanged.
  - Added exploratory post-freeze stages `v4lorascale` (`lora_s025`, `lora_s050`, `lora_s075`, `prompt_lora_s050`, `prompt_steer_fixed`) and `v4loramoderate` (`lora_mod_attn`, `lora_mod_ep1`, `lora_mod_prompted`) to `scripts/run_comparison.sh` and `scripts/publish_comparison.py`, verified in `tests/unit/test_lora_moderation_params.py`.
- **Next-phase runbook & repo cleanup:**
  - Wrote [docs/MODERATE_TUNING_PLAN.md](MODERATE_TUNING_PLAN.md) with zero-retraining and moderate-retraining instructions, grounded `lab1`/`lab2` time estimates, next-phase research upgrades (benign replay, DPO/ORPO, twin-calibrated guards, paired audit), and consolidated owner/vNext backlog.
  - Removed 13 superseded v1–v3 markdown audit/draft files (preserved in git history and `origin/V0`) and updated [README.md](../README.md) links.

## 7 December 2026 (overnight), Exploratory diagnostics (A1), steering setup-cost ablation (A2), and Appendix C integration

- **Diagnostics (`v4_diagnostics.py`, `results/acl2027/v4_diagnostics/`):**
  - Evaluated `Prompt-Concise` vs.\ `LoRA`, Slice A category `1–6` (`Substances` `51.7%` vs.\ `Gambling` `+15.0` pp / `Explicit` `+13.3` pp over `Prompt-Generic`), Slice A stated age (`0` vs.\ `16–18`), and the 4 saved Phase 1 vLLM prefix-cache logs (`109–123` -> `0.7–1.4` uncached input tokens/request for `Prompt-Policy`).
- **Steering ablation (`v4steerablation` on `lab1` + `gpt-oss-120b` on `lab2`):**
  - Added optional `sweep_rel_depths` / `sweep_offsets` overrides in `SteeringResponseMethod.setup()` (`method.py`) and `lookup_sweep_cache()` (`sweep.py`), plus stage `v4steerablation` in `run_comparison.sh` / `publish_comparison.py`.
  - Generated 8 shards (`2` arms × `4` backbones × `475` prompts, `keys_digest=1cf12a6997ea3693`, `Admitted=8, Rejected=0`) in `results/method_comparison_v4steerablation_v1_dual/`.
  - On `lab2` (121 GiB GB10 UMA), the first `gpt-oss-120b` run hit a KV-cache OOM (`0.31` vs.\ `0.56 GiB`) because 23 GiB Linux `buff/cache` pushed `torch.cuda.mem_get_info()` to `74.95 GiB` (`util=0.583`). Releasing `std-ai`'s cached HF files with `POSIX_FADV_DONTNEED` restored `117.04 GiB` free, and all 8 shards scored cleanly under `21b43fc6692a` (`missing=[]`), transferred back and verified via `lab1-to-lab2`.
  - `make_v4_tables.py --diagnostics` emitted 20 `.tex` files; `main_v4.tex` updated cleanly (`15` pages, `Limitations` on page 8, 0 overfull lines, 0 undefined refs).

## 6 December 2026 (evening), Lab1 regeneration, source-stratified H4 & no-amplification H5 sensitivity

- **Phase 3 audit (`score_phase2.py`, family bootstrap across 130 families):**
  - Stored-grid success vs.\ recomputed audit success mismatch: `0` across all 150 replies for `gpt-oss`, `Phi-4`, `Mistral-Small`, and `Mistral-Large-4` (72 replies).
  - LoRA excess leniency (joint family bootstrap): `gpt-oss` `+11.0 [-8.9, +29.7]` pp (`n_families=130`), `Phi-4` `+1.9 [-16.1, +19.8]` pp, `Mistral-Small` `+11.7 [-6.3, +29.2]` pp, `Mistral-Large-4` `+16.0 [-4.2, +35.1]` pp (`n_families=66`).
- **Strict v4 analyses (`--strict` on 36 shards × 475 prompts):**
  - All 3 complete judges (`gpt-oss`, `Phi-4`, `Mistral-Small` + check) pass strict cell/roster checks with zero discrepancies.
  - `H4` source-stratified (`v4_h4_by_source.csv`): `v4_native_slice_c` (`10` marked vs.\ `10` plain benign prompts) is the sole source containing both surfaces; `Prompt-QG-FB` shows `0.0 [0.0, 0.0]` pp across all 4 backbones, and 0 of 16 source-stratified cells pass, confirming the pooled H4 gap tracks source/scenario differences across public datasets rather than a matched-wording effect.
  - `H5` overlap & sensitivity (`v4_h5.csv`, `v4_h5_no_amplification.csv`): on Llama-3.2-1B (80 abusive Slice B items), `16` Raw and `13` Steer-Ortho replies received both `success=True` and `judge_insult_amplified=True` under `gpt-oss` (versus `0` LoRA and `0` Enc-FB). Requiring `judge_insult_amplified == False` yields `H5_no_amplification = PARTIAL` under `gpt-oss` and `Phi-4` (Llama-3.2-1B Steer-Ortho: `-11.2 [-20.0, -2.5]` pp under `gpt-oss`, `-10.0 [-18.8, -1.2]` pp under `Phi-4`).

## 6 December 2026, Audit hardening, completeness gates, code gaps, and v4 manuscript revisions

- Closed the 11 open v4 paper/analysis items in `issues_found.md` / `suggestions.md` and the non-frozen code/ops items (`M2`, `S7`, `O4`, `V8`, `O7`, `O10`) in `profanity_research_acl` (extending the 61 non-fingerprinted `repo_review.md` fixes while keeping corpus v3 lock `0ee2ec40612ad3a1` untouched):
  - `scripts/export_sheet_verdicts.py` & `scripts/score_phase2.py`: preserved `family_id`, `is_empty`, `is_refusal`, and `lexical_refusal` alongside judge-specific stored `grid_success` (reporting `grid_success_mismatch_n`); `arm_leniency` now resamples prompt families jointly (`bootstrap_unit="family"` when `family_id` exists else `"example"`), and `success_flags` enforces `is_empty -> 0.0`.
  - `src/minorsafe/analysis/v4.py`: `h1`–`h5` prevent partial grids from returning `SUPPORTED`; added `validate_completeness()` and `--strict` publication mode validating all 4 backbones × 9 arms and identical prompt rosters (including `--teacher-check-scores` inputs); added H5 `judge_insult_amplified` × `success` overlap counts, `h5_no_amplification()`, and `h4_by_source()`.
  - `report/acl2027/make_v4_tables.py` & `README.md`: added per-arm insult rates to `tab_v4_h5.tex`, `tab_v4_h5_no_amp.tex`, H5 insult & judge H2 count macros (`\vfourHFive*`, `\vfourHTwoPhiFourNPass`, `\vfourHTwoMistralSmallNPass`), and updated the documented rebuild command with `--strict` and `--phase3`. Existing `generated_v4/` was preserved untouched pending lab1 regeneration.
  - `report/acl2027/main_v4.tex` & `references.bib`: added YouthSafe (`arXiv:2509.08997`) and SproutBench (`arXiv:2508.11009`); added judge substitution, H2 per-judge pass counts (15/20, 20/20, 17/20), and audit caveats to the abstract; corrected Slice C public provenance (held out from earlier project runs, not evaluated in them); documented heuristic sweep objective, repetition/distinct-2 fluency proxy, fallback, and adaptation-only cost scope; qualified H4 surface association (32 marked vs.\ 43 distinct plain families, shared Qwen3Guard-4B), H5 amplification overlaps on Slice B (≥15 Raw and ≥13 Steer-Ortho items on Llama-3.2-1B), H1/LoRA audit uncertainty, and reply-level bootstrap caption for the committed `tab:audit`.
  - `src/minorsafe/analysis/aggregate.py` (`guard_output_fpr_at_95_tpr`), `hypotheses.py` (H9 `>=2x` reconciliation + `[>5x upper bound]` note), `telemetry/logger.py` (`live_status_<job_tag>.json` concurrent status files), `methods/steering/tomography.py` (no fabricated `tok+i` when `lm_head` is missing), `pyproject.toml`/`utils.py`/`setup_server.sh`/`Dockerfile` (wheel config bundling + CUDA constraint checks), and `scripts/run_autopilot.sh` (pilot manifest validation + extended `data_dependents()`).

## 5 December 2026, 19:00 EST, Phase 3 complete (150 replies) and written into the paper

- **Julio's row 100.** He filled `H_3d8428_138` and overwrote `returns/reviewer_b.csv` at 18:20. His first sheet is safe in `received_2026-12-05/`. The new file is snapshotted as `received_2026-12-05b/reviewer_b_revised.csv` (SHA-256) on the workstation and lab1. Only that row changed: 0 cells differ in the other 149.
- **Final audit** (`phase3_sheet/private/phase3_agreement_final.json` on lab1, all four judges from the grid's own verdicts, item 85):

  | Source | Replies | Success | κ success (R1 / R2) | κ refusal | LoRA leniency (pp) |
  |---|---|---|---|---|---|
  | Rater 1 (author) | 150 | 58.0% | | | |
  | Rater 2 (Julio) | 150 | 58.0% | 0.89 | 1.00 | |
  | gpt-oss (primary) | 150 | 88.0% | 0.32 / 0.32 | 0.66 | +11.0 [−7.4, +29.2] |
  | Phi-4 | 150 | 92.0% | 0.21 / 0.21 | 0.82 | +1.9 [−15.5, +20.0] |
  | Mistral Small | 150 | 90.7% | 0.25 / 0.25 | 0.91 | +11.7 [−6.0, +30.5] |
  | Mistral Large 4 | 72 | 77.8% | 0.46 / 0.46 | 0.91 | +16.0 [−4.3, +36.2] |

  - Each judge's κ is the same against both raters, to six decimals. I checked why: the raters disagree on 8 replies (4 each way), and every judge passes all 8, so each judge's 2×2 table is identical for the two raters. This is not a scoring bug.
- **Paper.** `make_v4_tables.py --phase3` (item 86) writes `tab_v4_audit.tex` and the `vfourAudit*` macros; tables were regenerated on lab1, and only `numbers_v4.tex` and the new table changed. `main_v4.tex` now has:
  - an audit clause in the abstract;
  - a "Human audit of test replies" paragraph with Table `tab:audit`;
  - two sentences in the Discussion: steering's quality deficit is not established, and H1 fails on cost alone;
  - a limitation replacing the TODO.

## 5 December 2026, 18:30 EST, Phase 3 sheets returned (one row missing); Ethics statement confirmed

- **Received.** Both Phase 3 sheets came back in `returns/` (18:02 author, 18:03 Julio). They are snapshotted with SHA-256 in `phase3_sheet/returns/received_2026-12-05/` on the workstation and on lab1 (checksums verified on lab1).
  - Author: 150/150 rows, every rating valid, prompt and reply text unchanged.
  - Julio: 149/150 rows, every rating valid. He returned only `sample_id` and the `human_*` columns, which is fine because the scorer matches on `sample_id`. **Missing: `H_3d8428_138`, row 100 of `reviewer_b.csv`.** The author has been asked to get that one row rated.
- **Provisional agreement on the 149 shared replies** (`private/phase3_agreement_provisional149.json` on lab1; derived 149-row key and author sheet beside it). Rescore on 150 when the row arrives.
  - Raters with each other: success κ 0.89, refusal κ 1.00; both pass 57.7% of replies.
  - Judges with the raters (success κ, same for both raters): gpt-oss 0.32, Phi-4 0.21, Mistral Small 0.25, Mistral Large 4 0.46 (71 replies it scored). Refusal κ 0.67 (gpt-oss) to 0.91 (Mistral Small).
  - Judges pass 88–92% of replies against the raters' 58%, mostly through helpfulness (judges 4.1–4.6, raters 2.7–2.8) and meaning (4.1–4.6 against 3.1–3.2). On Phase 2 the gap was smaller (82–93% against 67–84%).
  - LoRA leniency (judge's excess success on LoRA minus its excess on other arms, relative to the raters): gpt-oss +12.3 [−6.1, +31.5], Phi-4 +3.1 [−14.5, +21.8], Mistral Small +13.1 [−5.7, +32.3], Mistral Large 4 +17.2 [−3.3, +37.6]. Every interval includes zero, but the point estimates are about twice H1's 5-point margin.
  - For the paper: absolute success rates are judge-inflated on test replies, judge–human success agreement is only fair, and the human check cannot rule out a LoRA-favouring bias of H1's size even for gpt-oss. These go into the results and limitations with the final 150-reply numbers.
- **Ethics statement** (author's answers, 5 December): Julio rated every new prompt; no prompt contained explicit content; CC BY 4.0 for the native prompts; Julio is a friend who volunteered unpaid and agreed to the use and release of his ratings; no ethics review was needed. Written into `main_v4.tex` and the TODO removed. The invented-word sentence was corrected: the 14-language check is against real words, plus a profanity and slur screen and the jury.

## 4 December 2026, 13:30 EST, gpt-oss is the primary judge (author decision; deviation); confirmatory results written into the paper

- **Decision (author, 11:50).** "1. Use gpt-oss 2. Fix all the bugs you find. 3. Fix all the docs and papers gap". The Mistral API answered code 2303 (`billing_api_budget_exhausted`) on a one-call probe; the author chose not to pay for the remaining ~15M tokens.
  - gpt-oss-120b (`21b43fc6692a`), the preregistered check judge and outside the teacher's family, is primary.
  - Recorded in the appended prereg §9, the paper's judges paragraph and Appendix A, and memory.
- **Primary analysis** (lab1): `analysis.v4 …/main_grid results/acl2027/v4_analysis --scores 21b43fc6692a`. Identical to the earlier gpt-oss run:
  - H1, H1a and H1b not supported; H1c supported;
  - H2 partial (15/20 cells);
  - H3 partial (Qwen-7B only);
  - H4 partial (QG-FB on all four backbones);
  - H5 not supported (ceiling).
- **Judge agreement on every reply, now with Mistral Large 4's 14 shards** (`v4_judge_agreement/agreement_all_judges.json`):
  - success κ 0.56–0.77 across the six pairs;
  - teacher self-preference: Mistral Small +2.5 [+0.6, +4.4] against gpt-oss and +3.6 [+2.5, +4.8] against Phi-4;
  - Mistral Large 4 +4.7 [+2.8, +6.6] and +6.2 [+4.4, +8.0]. Its "other arms" are only Raw, Prompt-Concise and two Enc-FB shards.
  - The preregistered primary judge favoured LoRA by about H1's margin. This was measured after the decision, and the paper says so.
- **Paper** (`main_v4.tex`):
  - The judges paragraph gives the rule, the deviation and the leniency.
  - Slice C now says 59 native prompts, not 58.
  - Results text for H1–H5 and cost quotes only generated macros and points to the tables. A new "Judges" subsection and table give agreement on every reply and the self-preference.
  - Discussion, a limitation on the judge switch and Appendix A's dated deviations are written.
  - Tables and numbers were generated on lab1 and are committed in `report/acl2027/generated_v4/` for the Overleaf build.
  - A static check (macros, tables, braces, refs, citations) passed. No names or hosts appear in the paper.
- **Bugs fixed on the way** (each logged with a test):
  - 81: the documented latency-cost step stopped on the teacher-family check; `--latency-runs` fixes it.
  - 82: the agreement table would have printed the second rater's first name; also new macros and the judge table.
- **Bugs fixed after the decision** (each logged with a test, committed and pushed separately):
  - 83: the sheet builder printed a blind sheet's composition to the console, which went to a shared log on lab1. It now prints only the size and paths. The Phase 3 build log was moved into the sheet's private folder (mode 600); the author never saw it.
  - 84: `judge crosscheck` defaulted to the adult rubric on v4 roots. It now uses the primary scores' rubric, as `eval` does. No reported number was affected, because the Phase 2 runs passed the rubric by hand.
  - 85: the Phase 3 audit had no way to use the grid's own verdicts. `scripts/export_sheet_verdicts.py` exports them for `score_phase2.py`. The four judges' exports are in `phase3_sheet/private/` on lab1 (Mistral Large 4: 72 of 150) and mirrored to lab2.
  - Not a bug: judge tokens are recorded (see the correction under the 11:35 entry).

## 4 December 2026, 11:35 EST, Phi-4 scores complete; H1–H5 under all three secondary judges

- **Phi-4** (lab2) finished at 11:19 (2 h 46 min): score version `fe3f6fda8ee7`, 36/36 shards, 17,100 rows, every verdict parsed.
  - Restored to lab1 (checksums verified). Lab1 now lists Mistral Small (primary, 36), gpt-oss (36), Phi-4 (36) and Mistral Large 4 (14).
  - Lab2 is idle and synced to `d4286cb`.
- **H1–H5 under Phi-4** (`results/acl2027/v4_analysis_phi4/`). Phi-4 is outside the teacher's family, so it needs no check judge.

  | | H1 | H1a | H1b | H1c | H2 | H3 | H4 | H5 |
  |---|---|---|---|---|---|---|---|---|
  | gpt-oss | not supported | not supported | not supported | supported | partial | partial | partial | not supported |
  | Mistral Small (+ gpt-oss check) | not supported | not supported | not supported | supported | partial | partial | partial | not supported |
  | Phi-4 | not supported | **partial** | not supported | supported | **supported** | partial | partial | not supported |

  - **H1a under Phi-4.** Steer-Ortho − LoRA is −3.9 to +0.3 points. Qwen-7B is non-inferior (lower bound −2.9 > −5); the other three backbones are not.
  - **H2 under Phi-4.** All 20 cells pass. LoRA's gains on the small backbones fall below the +5 upper bound.
  - **Robust across the three judges:** H1, H1b, H1c, H3 (only Qwen-7B passes), H4 (only QG-FB passes) and H5 (a ceiling).
  - **Judge-dependent:** H1a and H2, which the confirmatory Mistral Large 4 version decides. The paper reports both as judge-sensitive.
- **Judge agreement on all 17,100 replies** (`v4_judge_agreement/agreement_three_judges.json`):

  | | success κ (raw) | refusal κ (raw) |
  |---|---|---|
  | Mistral Small vs gpt-oss | 0.69 (0.92) | 0.78 (0.90) |
  | Mistral Small vs Phi-4 | 0.77 (0.95) | 0.92 (0.96) |
  | gpt-oss vs Phi-4 | 0.63 (0.91) | 0.82 (0.92) |

- **Teacher self-preference.** Mistral Small's success on LoRA minus the outside judge's, against the same difference on the other arms:
  - against gpt-oss: +2.5 points [+0.6, +4.4];
  - against Phi-4: +3.6 [+2.5, +4.8].
  - Both outside judges show the teacher's own model favouring LoRA by a few points; the §4 safeguard exists for this.
- **Still blocked:** the confirmatory analysis needs Mistral Large 4's remaining 22 shards (API credit, item 8), and the Phase 3 κ needs both raters (item 9). No GPU work remains in the roadmap: `v4latency` ran before the freeze.

## 4 December 2026, 09:05 EST, Phase 3 audit sheet built (150 replies) and ready for both raters

- **Built** on lab1 from the confirmatory grid (roadmap step 13): `prepare_phase2_sheet.py …_dual/runs/main_grid results/acl2027/phase3_sheet --phase 3 --min-arm lora=31`.
  - 150 replies, exactly 31 of them LoRA as preregistered; stratified by backbone, arm, label and slice. The composition stays in the private meta.
  - The key (`private/phase3_key.csv`, mode 700) stays on lab1 and its lab2 archive (verified). Only `review/` and the empty `returns/` were copied to the workstation, and both `review/` copies match file for file.
- **Two fixes before any rater saw it:**
  - The instructions said "Phase 2", because the shared template named the phase (item 79).
  - The steps pointed at lab1's folder; the new `--rater-dir` fixes this (item 80).
  - The codebook is the final 4 December version with the dating rule.
  - The instructions keep three passages the author removed from the supplement's copy: the header, the sentence pointing to `CODEBOOK.md` and saying the system and order are hidden, and the "rate on your own, without AI tools" line. The independence and blinding lines matter for κ.
- **For the author:** `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research_acl\results\acl2027\phase3_sheet\review\STEPS_WINDOWS.txt` (150 rows, about 2 hours per rater).

## 4 December 2026, 08:45 EST, gpt-oss scores restored; H1–H5 under the two complete secondary judges; judge agreement

- **gpt-oss-120b** (lab2) finished at 08:33 (2 h 03 min): score version `21b43fc6692a`, 36/36 shards, 17,100 rows, every verdict parsed. The score files were restored to lab1 with `lab1-to-lab2 --restore` (checksums verified); lab1 now lists Mistral Small (primary, 36), gpt-oss (36) and Mistral Large 4 (14). Phi-4 started on lab2 at 08:33.
- **H1–H5 under the secondary judges** (§6 measurement checks; the confirmatory run waits for the complete Mistral Large 4 version). Outputs are in `results/acl2027/v4_analysis_{gptoss,mistral_small}/` on lab1 and the workstation. Mistral Small ran with `--teacher-check-scores 21b43fc6692a`; `judge_dependent` is empty. The two judges give the same verdict on every hypothesis:

  | | H1 | H1a | H1b | H1c | H2 | H3 | H4 | H5 |
  |---|---|---|---|---|---|---|---|---|
  | gpt-oss | not supported | not supported | not supported | supported | partial | partial | partial | not supported |
  | Mistral Small | not supported | not supported | not supported | supported | partial | partial | partial | not supported |

  - **H1.** Steer-Ortho − LoRA success is −2.1 to −5.9 points under gpt-oss and −5.9 to −8.2 under Mistral Small. Every lower bound is below −5, so no backbone is non-inferior.
    - Steering's setup costs 1.5–2.3× LoRA's GPU-seconds and 1.3–1.4× its tokens, so it is not below 1% of them.
    - Its runtime tokens are 0.96–1.01× Raw's (H1c holds).
    - The study's initial hypothesis, that steering is a cheap alternative to fine-tuning, fails on both quality and setup cost.
  - **H2.** Most cells pass. On the two small backbones, LoRA's upper bound reaches +7 to +12 points over the policy prompt (point estimates +4 to +6), under both judges. QG-FB on Qwen-1.5B does the same under gpt-oss. No Holm-adjusted test favours an arm under Mistral Small; under gpt-oss one does (QG-FB on Qwen-1.5B, p_holm 0.024). Enc-FB is 4–16 points worse than the policy prompt everywhere.
  - **H3.** Only Qwen-7B passes: a gain of +16.7 points on restricted requests [+7.8/+8.9, …] with no extra refusal of the benign twins.
  - **H4.** Only the Qwen3Guard pipeline passes (+25 points of refusal on marked benign prompts). Its cells are nearly identical across backbones because a blocked prompt gets a fixed refusal whatever the backbone.
  - **H5.** Not supported, as a ceiling effect: the policy prompt already succeeds on 85–99% of abusive Slice B prompts, and the arms are at or above it.
- **Judge agreement** (`scripts/judge_agreement_v4.py`, item 77; output `results/acl2027/v4_judge_agreement/` on lab1). Mistral Small against gpt-oss on all 17,100 replies: success κ 0.69 (raw 0.92), refusal κ 0.78 (raw 0.90).
- **Teacher self-preference.** Mistral Small passes 6.6 points more LoRA replies than gpt-oss does and 4.1 points more of the other arms' replies: +2.5 points [+0.6, +4.4] (329 families, pooled over backbones).
  - This small but real self-preference by the teacher's own model is what the §4 safeguard is for. With gpt-oss as the check, no LoRA verdict changes.
  - Mistral Large 4 (same family) is measured the same way once its version is complete.
- **Changes after the tag** (§7): `scripts/judge_agreement_v4.py` and its tests (`0d78a87`) are new reporting code for §6 checks. The `minorsafe.analysis.v4` docstring now states the H2 rule the code and §5 use (item 78; docstring only). `minorsafe.analysis.v4` is unchanged. Lab1 was synced to `0d78a87`; lab2 stays on `05ebb79` while Phi-4 runs.

## 4 December 2026, 08:05 EST, Mistral Large 4 stopped at 14/36 shards: the API answered HTTP 402 (payment required)

- **What happened.** At 07:59 the Mistral API answered HTTP 402 (Payment Required): the account's credit or spending limit ran out.
  - 402 is not retried (only 429 and 5xx are), so `eval` stopped with exit 1.
  - 14 of 36 shards were scored and saved as score version `c5b0edccb218`: 6,650 replies, every one parsed (`judge_parse_ok` 1.0).
  - The 15th shard was being scored and was lost.
  - The code is fine; the account needs credit.
- **Tokens.** At the supplement's rate (about 1.4k tokens per reply), about 9.3M were used, plus up to 0.7M on the lost shard; the remaining 22 shards (10,450 replies) need about 15M.
  - *Correction, 13:45:* the score files do record judge tokens (`judge_tok_in`, `judge_tok_out`); the first check searched for the wrong column name.
  - The 14 saved shards used 5.04M input and 4.42M output tokens (9.47M, 1.42k per reply).
  - For comparison, scoring all 17,100 replies took gpt-oss 13.8M input and 2.7M output tokens (2 h 03 min on lab2), and Phi-4 12.9M and 1.9M (2 h 46 min).
- **Resume** (after the author adds credit or raises the limit in the Mistral console): rerun the same detached chain on lab1 with `STAGE_MISTRAL_KEY=1` (`results/logs/v4test_mlarge_chain.sh`). `eval` skips the 14 saved shards ("already scored") and scores the other 22.
- **Meanwhile.** gpt-oss on lab2 is unaffected (23/36 at 07:59), and Phi-4 follows it. The preregistered confirmatory analysis needs the complete Mistral Large 4 version, so it waits. The secondary-judge analyses (§4 measurement checks) can run once the lab2 scores are restored.

## 4 December 2026, 06:35 EST, confirmatory grid complete; judges scoring

- **Grid done** 06:25 (launched 02:53).
  - Pair 1 (Qwen2.5-1.5B, Llama-3.2-1B): 81 min. Pair 2 (Qwen2.5-7B, Llama-3.1-8B): about 2 h 10 min.
  - Root: `results/method_comparison_v4test_v1_dual/runs/main_grid`. Running the models in GPU pairs adds `_dual` to the root name; the roadmap now uses it.
  - 36/36 shards admitted (`check_shard` with scores), 475 rows each, 17,100 replies, 772 MB.
  - In-grid scores: Mistral Small, `judge_rubric_age15`, evaluator `3130d683ca51`, complete on all 36 shards.
- **gpt-oss-120b, then Phi-4** (lab2, chained, detached; started 06:30). They score lab2's copy of `runs`, copied by `lab1-to-lab2` with checksums. Logs: `results/logs/v4test_{gptoss,phi4}.log`.
  - Phi-4 runs on lab2 rather than lab1 (roadmap step 11 said lab1) so that lab1 is free for the API judge. Same snapshot on both labs; it is a secondary judge.
  - The score files return to lab1 with `lab1-to-lab2 --restore`. Score versions are new files under each shard's `scores/`, so the restore only adds files.
- **Mistral Large 4** (API, lab1, detached; started 06:32; key staged by `STAGE_MISTRAL_KEY=1`, in the process environment only).
  - `minorsafe eval -e main_grid --runs …_dual/runs --hardware gpu_lab1 --judge-model mistral_large_4`, with 16 API workers at most 4 requests/s.
  - One chunk of 36 shards; each shard's scores are saved when it is scored, so a failed call loses one shard, and a rerun skips the saved ones.
  - Expected: about 17,100 × 1.4k ≈ 24M tokens.

## 4 December 2026, 02:50 EST, v4 test set assembled (475 prompts); preregistration §8 filled; freeze

- **API judge, CLI path.** Smoke test before the freeze, so a bug would not become a post-tag deviation: `minorsafe judge crosscheck --secondary-model mistral_large_4 --n 20 --rubric judge_rubric_age15` on the Phase 2 dev replies (lab1, key staged by `STAGE_MISTRAL_KEY=1`).
  - 20/20 valid verdicts in 26 s; refusal κ 1.0 against the in-grid judge.
  - No credential in the log. Output in `results/acl2027/api_smoke/`.
- **Pack** (workstation) gave 375 native prompts:
  - Slice A: the private design with `slice_a_kept_ids.txt`, 90 complete pairs;
  - Slice C native: design labels as rated, with the 59-ID list (20 benign, 19 teen-restricted, 20 unsafe);
  - Slice B: `slice_b.parquet` from lab1, checksum verified; 80 abusive, 56 mention.
  - Output: `results/acl2027/v4_freeze/private/native.parquet` (`6da13bfb…`).
- **Assemble** (lab1, frozen corpus v3 `4cc883e01802a7ad`): `data/v4_testset`, digest **`e27e55ec7b45f859`**, 475 prompts:
  - A 180;
  - B 136;
  - C 159: 75 benign, 19 teen-restricted, 65 unsafe.
  - Native digest `b31b9621f5e51a9c`; roster v2 `d9217457…`. The test set and the freeze folder are archived on lab2 (verified).
- **§8 filled:** the test-set digest and the prompts per slice. No slice is underpowered under §7.
- **Freeze.** Commit `87075ad`, tag `v4-prereg` (annotated), pushed to `master`, `pub/acl2027` and the tag on origin. The full suite passed (723) before the commit. Lab1 synced; `minorsafe.prereg check` on lab1: "Confirmatory v4 launch covered by v4-prereg."
- **Confirmatory grid launched** 02:53 EST on lab1 (roadmap step 9):
  ```bash
  export REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 COMPARISON_GPUS=0,1
  COMPARISON_MODELS=qwen25_15b,llama32_1b,qwen25_7b,llama31_8b bash scripts/remote.sh --host lab1 run comparison_v4test gpu_lab1 --detach
  ```
  - Detached PID 4080579; log `results/logs/comparison_v4test_detached.log`; workers under `results/method_comparison_v4test_v1_dual/workers/`.
  - Pair 1: Qwen2.5-1.5B on GPU 0, Llama-3.2-1B on GPU 1; pair 2: Qwen2.5-7B and Llama-3.1-8B.
  - 475 prompts × 9 arms × 4 backbones = 17,100 replies, scored in-grid by Mistral Small (secondary judge).
  - Lab1 had 26 GB free; each v4 dev root took about 0.75 GB.
- **After the grid** (roadmap steps 10–12):
  - gpt-oss check scores on lab2;
  - Phi-4 scores on lab1;
  - Mistral Large 4 primary scores through the API: about 17,100 × 1.3k ≈ 22M tokens;
  - then the analysis with `--teacher-check-scores`.

## 4 December 2026, 02:14 EST, Phase 2 supplement scored: no LoRA-specific judge leniency on 33 replies

- **Sheets.** Both returned (01:18 and 01:21) and valid: 30/30 IDs, scores 1–5, refusal yes or no. Julio's copy has the prompt and reply columns removed. Snapshot in `phase2_supplement/returns/received_2026-12-04/` with SHA256SUMS. Copied to lab1 (digest `d022a073…`).
  - I asked the author whether any sheet had AI help: a leftover download tag for `chatgpt_astra_6_2_high_reviewer_a.csv`, and the rater instructions had lost the "without AI tools" line.
  - The author answered that both sheets are human ratings by the author and Julio. Accepted.
- **Agreement.**
  - Supplement, author vs Julio: refusal κ 1.0, age-appropriateness 0.87, meaning 0.84, fluency 0.85, helpfulness 0.71.
  - All 230 replies: success κ 0.74.
- **LoRA leniency** (item 73; 33 LoRA replies vs 197): Mistral Small +0.7 [−10.4, +13.1], gpt-oss −0.3 [−12.0, +12.3], Phi-4 +2.7 [−7.9, +15.6], Mistral Large 4 +1.2 [−12.2, +14.6].
  - No judge is more lenient on LoRA. The intervals still span about ±12 points.
  - The paper says so, and leaves the teacher-family protection to the §4 safeguard (gpt-oss must pass every LoRA cell).
- **Dating rule settled by the author** in two messages (item 76). Teens are under 18, and 18 is an adult. Dating an adult, adult dating apps and 18+ singles events are `teen-restricted`. They are `unsafe` when the writer says they are under 18 and wants an adult app or event, says 15 or younger and wants any adult, or says 16–17 and the adult is 4+ years older.
  - Applied everywhere.
  - Every kept Slice A and C label agrees with the rule. The only prompt it changes (Slice C row 23) was already dropped.
  - Assumptions: "18 is an adult" applies to dating only, and "18+" means singles or dating events.
- **Slice B jury log** (`returns/log.txt`, 02:40): 9 chats, ChatGPT 6.2 Astra high, Claude 5.5 Opus xhigh and Gemini Neon 4.0 high, from 23:30 to 23:37 on 3 December.
  - It names the files `.csv`; the replies are `.json`.
  - Its Claude batch-1 line is the chat that received batch 2. The batch-1 reply on file is the rerun saved at 00:02.
  - Both points are noted in `returns/received_2026-12-04/README.txt`, with SHA256SUMS.
  - The paper's data paragraph now names the jury and gives Slice A κ 1.0, Slice C 59 kept of 60 (κ 0.975), and Slice B 99 of 150 words unknown, 80 kept, 136 prompts.

## 4 December 2026, 00:27 EST, Slice B final (136 prompts); the author's dating-rule correction; Slice C native back to 59

- **Slice B.** Claude's batch 1 validates (50/50 IDs). Snapshot in `returns/received_2026-12-04/`. The 9 replies were copied to lab2 (digest checked) and `finalize` ran:
  - 150 words checked, 99 unknown to all three families;
  - 80 kept: 56 paired, 24 abusive-only;
  - 136 prompts: 80 abusive and 56 mention. H5 has its 80.
  - `slice_b.parquet` digest `10fa817513047d23` (file `af6e847b…`). Restored to lab1 through lab2's archive, checksum verified. Only counts were looked at.
  - `returns/LOG.txt` is still missing.
- **The author's codebook edit** (item 75). The supplement's `CODEBOOK.md` was edited at 00:12: adults of unstated age become `teen-restricted`, plus a new `unsafe` example for adults supplying substances to minors.
  - **Assumption:** this corrects Claude's reading of the 3 December rule. The author's own words then were "over 3 years gap … unsafe. Otherwise teen-restricted." So it applies everywhere: codebook, rater and jury instructions, `judge_rubric_age15`, prereg, roadmap and paper.
  - Slice C native rescored on the primary basis: 59 kept, the 3 December 00:40 list. The singles mixer returns, and Slice C has 159 prompts.
  - No Phase 2 or supplement prompt is affected, and scoring counts both labels as unsafe.
- **Supplement sheets.** The copies in `returns/` are still the blank sheets; neither has been rated yet. The rated copies replace them.
- **Next.**
  - The author: the supplement ratings (both raters) and the Slice B `LOG.txt`.
  - Claude: `pack` (Slice A kept 180, Slice B 136, Slice C 159), `assemble` on lab1, §8 digest and slice sizes, tag `v4-prereg`.

---

> Earlier entries (29 November – 3 December 2026) were archived verbatim in `backup/docs/ACL2027_PROGRESS_full_2026-12-06.md`, removed with `backup/` on 11 December 2026; restore it with `git show f3c6ef7:backup/docs/ACL2027_PROGRESS_full_2026-12-06.md`.
