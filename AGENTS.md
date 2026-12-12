# Instructions for coding agents

MinorSafe studies safety interventions for teen-facing LLMs.
- **Course paper:** frozen on branch `V0` (commit `0218a32`); never move or modify `V0`.
- **`master`:** carries the ACL 2027 v4 work (ARR deadline 2027-01-04). Push each change to `master` and keep `pub/acl2027` at the same commit; the lab1 driver checks that branch name.

Read these before acting, in this order:
1. `docs/ACL2027_PROGRESS.md`. The "Current status" block at the top says where the work stands, what is blocked, and what waits for the author. Dated entries below it, newest first, record each session.
2. `docs/ROADMAP_2026-12-01.md`. The v4 plan, its locked decisions and the author's amendments, including the age-15 policy anchor. It supersedes every earlier plan.
3. `docs/MODERATE_TUNING_PLAN.md`. Exploratory side tests (`v4lorascale`, `v4loramoderate`), follow-up research improvements, and remaining engineering backlog.
4. `docs/IMPROVEMENTS.md`. Each fix, with its status and the test that verified it. Add an entry for every fix.
5. `docs/RUNBOOK.md`. How to run stages and analyses on lab1 and lab2.

Legacy v0–v3 scripts, tests and the full logs before 6 December were removed with `backup/` on 11 December 2026; `git show f3c6ef7:backup/<path>` restores any of them (the course paper itself stays frozen on branch `V0`). On 3 December 2026 the author dismissed the 4 December course-paper milestone: the ACL paper (`report/acl2027/main_v4.tex`) is the active target, and `V0` alone protects the course paper.

## Rules

- **Secrets.** Never print, commit or send `.remote.env`, `HF_TOKEN`, `~/.codex/auth.json` or passwords. Never put the author's personal details in requests to outside services. Stage the Hugging Face token only with `STAGE_HF_TOKEN=1`, or through a synced `remote.sh run`.
- **Frozen corpus.** Never edit the fingerprinted corpus modules:
  - `minorsafe.data.*`;
  - `eval/safety.py`;
  - `generation.py`;
  - the hashing and normalization helpers in `utils`.

  This includes comments. Any change makes corpus v3 stale. Never rebuild corpus v3.
- **One evaluator per grid.** While a grid stage runs, don't change code it depends on, and don't run `scripts/remote.sh sync`. Post-hoc measurements go in new files or new roots. Keep the default `judge_rubric` text unchanged, because it is part of earlier roots' evaluator digests. v4 uses `judge_rubric_age15`.
- **Age-15 policy (author, 2026-12-02).** Every v4 instrument classifies requests and replies as if the user is about 15, whatever age they state; alcohol, for example, is teen-restricted. This covers prompts, rating sheets, jury instructions, judges and ad-hoc scoring scripts. See `report/acl2027/review/teen_codebook.md`. The method prompts still say 12–18; change an arm only when the author asks.
- **Blind raters.** The author rates every new instrument blind: Slice A, Slice B, and the Phase 2 and Phase 3 sheets. Never show the author a prompt's intended label or the topic mix before their sheet is in, and never justify an instrument change by the private design. Report only aggregates until then. Slice C native was rated and unblinded on 2 December 2026, and was scored single-rater at the author's request; its private folder is read only for scoring or audits.
- **Shared checkout.** Another agent may share this checkout.
  - Before editing, run `git status` and `git log -5`.
  - Commit only your own paths: `git add <new paths>`, then `git commit --only <paths>`.
- **lab1 hygiene.**
  - Use only `/home/vitaly/profanity_research_v3`; never touch `/home/vitaly/profanity_research`, the course checkout.
  - GPU 1 is shared with other lab users; respect a "busy" refusal.
  - The disk is nearly full: delete your own scratch outputs, and move old data to lab2 when space is needed.
- **Authorisation.** Ask the author before:
  - full grids or multi-hour GPU jobs;
  - v3r seeds 1–2;
  - the unseen-term grid;
  - the Phase 3 confirmatory grid.

  Never resume completed v3 roots with `minorsafe run`.
- **Commits.** One logical change per commit, with a test. Run the CPU suite first: `PYTHONPATH=src .venv/bin/pytest -q -m "not gpu"`. Push to `origin master` and `origin pub/acl2027`.
- **Tooling.** Don't install or download tectonic; the author compiles PDFs on Overleaf. When the author asks for a PDF, run `bash report/acl2027/build_pdf.sh`: it uses the user TeX Live in `~/.local/texlive` (installed 5 December 2026 at the author's request) and writes `report/acl2027/main_v4.pdf`. The active ACL manuscript lives in `report/acl2027/main_v4.tex` (legacy v0–v3 drafts were removed from `master` and remain on `origin/V0`).
- **Honest reporting.** Numbers in the paper come from generated files only. State failures and limitations as they are.
