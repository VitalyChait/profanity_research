# Can the ACL 2027 work be done in one week? (estimate of 2026-11-30)

Written by Claude on 2026-11-30, 01:05 EST, in answer to the author's question: "What is the likelihood of getting this project done in a week?" A week means by about Sun 2026-12-06 or Mon 2026-12-07. The submission deadline is still Mon 2027-01-04, 23:59 AoE. This is a dated estimate, not a plan. The plan is `docs/PUBLICATION_PLAN.md`, and the handoff is `docs/REVIEW_V3_FIXES_AND_NEXT_ACTIONS.md` (§6 holds the ordered next actions).

## Short answer

Finishing all the experiments in a week is very likely. A complete draft with real numbers is a little better than even. A submission-quality paper is unlikely. Compute is no longer the bottleneck. The bottlenecks are writing, the author's own tasks, and review quality.

## Measured compute speed

The figures come from the worker log timestamps under `results/method_comparison_test_v3/workers/*/logs/` on lab1 and from `results/acl2027/driver.log`. All times are EST.

| Test seed 0, 300 prompts × 7 arms per backbone | Start → end | Duration |
|---|---|---|
| Pair 1: Qwen2.5-1.5B, Llama-3.2-1B | 2026-11-29 22:36:53 → 23:01:56 (published 23:02) | 20–25 min |
| Pair 2: Qwen2.5-7B | 23:02:34 → 23:36:16 | 34 min |
| Pair 2: Gemma-3-1B (relaunched after the Gemma chat-template fix `615acea`) | 23:43:33 → 2026-11-30 00:14:03 | 31 min |
| Pair 3: Llama-3.1-8B, Gemma-3-4B | started 00:35:36; still evaluating at 01:03 | ≥ 28 min, not yet published |

- A full seed of the test grid takes about 1.5–2 hours of lab time, much faster than the plan's estimate of about 10 hours for the whole grid.
- Seed 0 took about 2.5 hours of wall time, including the failed Gemma launch and its fix.
- At 01:03 the seed-0 root held 28 of 42 shards.

Remaining GPU work, estimated at 15–22 hours of lab time (1–2 days if an agent launches each step as the previous one ends):

| Step | Estimate |
|---|---|
| Seeds 1 and 2 (`v3s1`, `v3s2`) | 3–4 h |
| LoRA training-seed replicates | 1–2 h |
| Phi-4 cross-check of every test response | 4–6 h |
| Batch-1 latency | about 2 h |
| Label-aware rubric check | about 1 h |
| Capability re-run at a longer cap (decision D1; needs about half a day of coding first) | 3–6 h |
| StTP α sensitivity on Gemma-3-1B (decision D2) | about 1 h |

## Likelihood by milestone (done by about 2026-12-07)

| Milestone | Estimate | What decides it |
|---|---|---|
| Test grid, all 3 seeds | ~90% | About 4 h of compute left. Main risks: another backbone-specific crash like Gemma's, or lab users taking GPU 1. |
| Plus training-seed replicates, Phi-4 cross-check, latency, rubric check | ~80% | A chain of jobs that each need launching and checking. |
| Plus capability re-run and α sensitivity (D1, D2) | ~70% | Needs new code, the author's approval, and must wait for the grid to finish (rule R3 in the handoff). |
| Author's 150-item rating and agreement | ~65% | About 3 h of the author's time, in the week the course paper is due (Fri 2026-12-04). |
| Full ACL draft with real numbers that compiles | ~60% | The skeleton and table generators exist (`report/acl2027/`). Results, discussion and the reframed headline still have to be written: benign-side cost at equal safety, not safety gains (handoff §5.4). |
| Submission-quality paper | ~25–30% | Checking every number, reviewing claims against evidence, anonymization, the Responsible NLP checklist, and the author's own read-through. |
| Actually submitted | < 20% | Also needs an OpenReview profile (moderation can take up to two weeks). Submitting early gains nothing, because the deadline is 2027-01-04. |

## Risks

1. **The author's time this week:** course paper due Fri 2026-12-04, the 150-item rating, and decisions D1–D3.
2. **Agent usage limits:** Claude hit its usage cap once on 2026-11-29.
3. **Another backbone-specific crash** like the Gemma chat-template error at 23:36 on 2026-11-29.
4. **GPU 1 on lab1 is shared** with other lab users.

## Recommendation

Aim for all experiments and a complete draft by about 2026-12-07. That is roughly a 60% bet, and two weeks ahead of the plan's schedule, which put the grid in week 3. Use the remaining four weeks for review and polish, which decides acceptance. If the OpenReview profile doesn't exist yet, create it now; it's the one dependency a week can't speed up.
