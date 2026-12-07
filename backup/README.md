# Legacy v0–v3 Backup Archive

This directory holds legacy v0–v3 scripts, driver/publication tooling, full historical logs, and their unit tests that are no longer part of the active v4+ research workflow (`pytest` tests only `tests/`). The frozen Dec 4 course paper remains intact on branch `origin/V0` (`0218a32`).

- [`report_acl2027/`](report_acl2027/): Superseded v3 ACL table/figure builders, canary/grid verification scripts, and lab1 queue drivers (`make_tables.py`, `make_figures.py`, `inputs.py`, `run_lab1.sh`, `analyze_lab1.sh`, `run_comparison.sh`, `check_canary.py`, `verify_stage.py`, `review_grid.py`, `audit_findings.py`).
- [`scripts/`](scripts/): Legacy v1–v2 MSBA/autopilot launchers, SLURM batch template, and one-off determinism/corpus review scripts (`run_msba.sh`, `run_autopilot.sh`, `restart_remote.sh`, `slurm/run_grid.sbatch`, `check_encoder_determinism.py`, `check_lora_determinism.py`, `synth_review.py`).
- [`docs/`](docs/): Archived `PUBLICATION_PLAN.md` plus full pre-condensation snapshots (`ACL2027_PROGRESS_full_2026-12-06.md`, `IMPROVEMENTS_full_2026-12-06.md`).
- [`tests/`](tests/): Legacy v3 publication and autopilot unit tests (`test_publication_driver.py`, `test_publication_audit.py`, `test_publication_input_grid.py`, `test_publication_review.py`, `test_legacy_autopilot.py`).
