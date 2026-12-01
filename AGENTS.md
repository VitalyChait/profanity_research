# Instructions for coding agents

MinorSafe studies safety interventions for teen-facing (12–18) LLMs. The course paper is frozen on branch `V0` (commit `0218a32`); never move or modify `V0`. Since 2026-11-30, `master` carries the ACL 2027 publication work and is no longer frozen. Push each change to `master` and keep `pub/acl2027` at the same commit, because the publication driver checks that branch name and pushes its milestones there. [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md) records each fix with its status and the test that verified it.

Read these before acting, in this order:
1. `docs/REVIEW_V3_FIXES_AND_NEXT_ACTIONS.md`: project goals, repository map, lab1 access, the 2026-11-30 review of the v3 fixes, the ordered next actions, and the rules. It is self-contained and tagged `acl2027-v3-review-2026-11-30`.
2. `docs/PUBLICATION_PLAN.md` §0: live experiment status and launch commands. Trust it over the handoff for run state.
3. `docs/RUNBOOK.md`: how to run stages and analyses.

Rules that must never be broken (full list in the handoff, §7):
- Never print, commit or send `.remote.env`, tokens or passwords.
- Never edit the fingerprinted corpus modules (`minorsafe.data.*`, `eval/safety.py`, `generation.py`, the hashing and normalization helpers in `utils`), and never rebuild corpus v3.
- While a grid stage runs, don't change the code it depends on and don't run `scripts/remote.sh sync`.
- On lab1, use only `/home/vitaly/profanity_research_v3`, never the course checkout `/home/vitaly/profanity_research`.
- Another agent may share this checkout. Check `git status`, `git log -5` and `pgrep -af run_lab1` first. Commit only your own paths with `git commit --only`.
- Run `.venv/bin/pytest -q -m "not gpu"` before committing code. Use one logical change per commit, with a test.
