# MinorSafe code improvements

Each entry records the problem, the fix, its status and the test that verified it. Commits are on `master` and `pub/acl2027`. "Verified" means the named test fails before the fix and passes after it, or the stated check was run on real outputs.

> Earlier v0–v3 entries (#1–#80, 30 November – 4 December 2026) were archived verbatim in `backup/docs/IMPROVEMENTS_full_2026-12-06.md`, removed with `backup/` on 11 December 2026; restore it with `git show f3c6ef7:backup/docs/IMPROVEMENTS_full_2026-12-06.md`.

### 81. The documented latency-cost step could not run

- **Problem.** The README (and the roadmap's step 14) built the single-request cost table with `python -m minorsafe.analysis.v4 <v4latency root>/runs/pilot results/acl2027/v4_latency_analysis`. The latency root is scored by its in-grid Mistral judge, and `analysis.v4` refuses a teacher-family judge without `--teacher-check-scores` (item 68). It stopped with "pass --teacher-check-scores" (tried on lab1, 4 December), although the cost table involves no judge at all.
- **Fix.** `make_v4_tables.py --latency-runs <v4latency root>/runs/pilot` computes the cost table directly with `minorsafe.analysis.v4.costs` and `setup_records` (shards loaded without requiring scores). `minorsafe.analysis.v4` is unchanged after the tag. `--latency <report dir>` still works; giving both is an error. The README now uses `--latency-runs`.
- **Status.** Fixed.
- **Test.** `test_make_v4_tables.py::test_latency_costs_need_no_judge_even_from_the_teacher_family`: a root scored by `mistral_small_24b_awq` gives a cost table (runtime 0.25 GPU-s per reply from `x_amortized_ms`). It fails without the fix. The full suite passed.

### 82. The paper's tables would have named the second rater, and its results text had no numbers to quote

- **Problem.**
  - `make_v4_tables.py`'s agreement table printed `score_phase2.py`'s raw keys, so the anonymous paper would have shown a row "author -- julio", with the second rater's first name, and "mistral" for Mistral-Small.
  - The verdict table's primary column said only "Primary judge", which hides that the primary judge changed after the tag (deviation of 4 December).
  - The results text past H1 had no generated numbers to quote: H2's passing cells, H3 and H4's passing cells, H5's ceiling. Judge agreement over the whole grid (item 77) had no table.
- **Fix.**
  - Rater and judge keys map to `Rater 1 (author)`, `Rater 2`, `Mistral-Small`, `gpt-oss`, `Phi-4` and `Mistral-Large-4`.
  - `--primary-label` names the primary column.
  - `numbers_v4.tex` gains `\vfourHTwoNCells/NPass/NBeats/NWorse`, `\vfourHThreeNPass`, `\vfourHFourNPass` and `\vfourHFivePolicyMin/Max`.
  - `--judge-agreement <judge_agreement_v4.py output>` writes `tab_v4_judges.tex` (pairwise κ on success and refusal over every reply) and the macros `\vfourJudgeKappaMin/Max` and `\vfourSelfPref{A,B,…}` with their names.
- **Status.** Fixed.
- **Test.** `test_make_v4_tables.py`:
  - the agreement table shows "Rater 1 (author) -- Rater 2" and never "julio";
  - `test_judge_agreement_table_h2_to_h5_macros_and_the_primary_label` checks the judge table, the label and every new macro against the analysis CSVs.

  The full suite passed.

### 83. The sheet builder printed a blind sheet's composition to the console

- **Problem.** `prepare_phase2_sheet.py` ended with `print(json.dumps(meta))`, which includes the replies per arm and per backbone, the reserved LoRA count and, in Phase 3, per slice. That output went to `results/logs/phase3_sheet.log` on lab1, outside the private folder, although the author rates the sheet blind.
- **Fix.** The console shows only the size, the number of distinct prompts and where the review and private folders are (`public_summary`). The composition stays in `private/phase2_meta.json`. The Phase 3 build log was moved into `phase3_sheet/private/build.log` (mode 600); it was never shown to the author.
- **Status.** Fixed.
- **Test.** `test_prepare_phase2_sheet.py::test_the_console_summary_never_shows_the_sheets_composition` checks that the summary names the size and the private folder, and no arm, slice or composition key. The full suite passed.

### 84. `judge crosscheck` scored v4 replies with the adult rubric unless told otherwise

- **Problem.** `minorsafe judge crosscheck` defaulted to `--rubric judge_rubric`, the adult rubric. On a v4 root, whose primary scores use `judge_rubric_age15`, a crosscheck without `--rubric` silently scored the secondary judge under a different policy than the primary, which skews every κ it reports. `eval` had the same trap and was fixed in item 48 (`rescore_rubric`); crosscheck was not. The Phase 2 crosschecks passed `--rubric judge_rubric_age15` by hand, so no reported number was affected.
- **Fix.** `--rubric` now defaults to the rubric of the shards' primary scores (`crosscheck_rubric`, using `rescore_rubric`). v3 roots keep `judge_rubric`; a root scored under several rubrics needs an explicit `--rubric`. An explicit `judge_rubric_label_aware` (E5) is still honoured.
- **Status.** Fixed.
- **Test.** `test_crosscheck_rubric.py`: a v4 root gives `judge_rubric_age15`, a v3 root `judge_rubric`, an explicit rubric wins, and mixed rubrics are refused. The full suite passed.

### 85. No way to take the Phase 3 judge verdicts from the grid's score versions

- **Problem.** `score_phase2.py` reads judge verdicts only from `judge crosscheck --sample-key` CSVs, which score the sheet's replies again. In Phase 3 the replies are confirmatory test replies that every judge has already scored in the grid. A re-score is a second judgement that can differ from the verdicts H1–H5 used, so the audit would not measure the judges that produced the results. It would also cost a GPU run per judge, and the Mistral Large 4 API is no longer available.
- **Fix.** `scripts/export_sheet_verdicts.py <runs> --key <sheet key> --scores <digest> --out <private csv>` writes one score version's verdicts on the sheet's replies, with the reply key and the context columns `score_phase2.py` needs, in the `judge_` prefix its `--judge NAME=CSV:judge_` reads. A reply missing from the score version is an error unless `--allow-missing` is given (Mistral Large 4 covers 14 of 36 runs). A reply matching two scored rows is always an error.
- **Status.** Fixed. The exports for gpt-oss, Phi-4, Mistral Small and Mistral Large 4 sit in `phase3_sheet/private/` on lab1.
- **Test.** `test_export_sheet_verdicts.py`: each sheet reply appears once, without the reply text, and `score_phase2.read_judge` reads the export; missing replies are refused unless allowed; duplicate matches are refused. The full suite passed.

### 86. The paper had no way to show the Phase 3 test audit

- **Problem.** `make_v4_tables.py` turned only the Phase 2 report into an agreement table. The Phase 3 audit (150 test replies, two raters, four judges, LoRA leniency) had no table or number macros, so the paper's limitation could not quote it.
- **Fix.** `--phase3 <score_phase2 report>` writes `tab_v4_audit.tex`, one row per rater and judge, with the replies, success rate, success and refusal κ against each rater, and LoRA leniency. It also writes `vfourAudit*` macros: n, human κ, human success range, the primary judge's mean κ and leniency, and κ and success ranges over the judges that scored every audited reply. The partial Mistral Large 4 shows its own reply count and is left out of those ranges. `--audit-primary` names the primary judge's key (default `gptoss`). Raters are named as in item 82.
- **Status.** Fixed.
- **Test.** `test_make_v4_tables.py::test_the_audit_table_compares_each_judge_with_both_raters_and_names_no_rater` and `::test_build_writes_the_audit_table_and_appends_its_macros`. The full suite passed.

### 87. Six generated tables ran past the margins of the v4 PDF

- **Problem.** The first full build of `main_v4.tex` (5 December 2026) reported six overfull boxes from generated tables, 23–126 pt too wide. The worst were H3 (105 pt) and the development agreement table (115 pt) in single columns, and the full cost table (126 pt) across the page. Overleaf would show the same overflow.
- **Fix.** `\gentable` measures each generated table and scales it down to `\linewidth` only when it is wider; it never scales up. H3 and the development agreement table moved to `table*`. `report/acl2027/build_pdf.sh` builds the PDF with the official ACL style files and reports overfull lines and undefined references.
- **Status.** Fixed.
- **Test.** `build_pdf.sh`: 12 pages, 0 overfull lines, 0 undefined references; Limitations starts on page 7 (8-page limit). Pages 1, 5–7, 11 and 12 were inspected as rendered images.

### 88. Audit scoring resampled replies instead of prompt families and omitted `is_empty` and grid-mismatch checks

- **Problem.** `scripts/score_phase2.py` computed `arm_leniency` intervals by independent reply-level bootstrap although the Phase 3 caption described a family bootstrap (150 audited replies span 130 families). `success_flags` also ignored `is_empty`, and `export_sheet_verdicts.py` omitted `family_id`, `is_empty`, `is_refusal`, and `lexical_refusal`.
- **Fix.** Added `family_id`, `is_empty`, `is_refusal`, and `lexical_refusal` to `export_sheet_verdicts.py` `CONTEXT`. Updated `score_phase2.py`: `read_judge` keeps non-colliding `family_id`, `is_empty`, `lexical_refusal`, and per-judge `{name}_grid_success` / `{name}_grid_is_refusal`; `success_flags` enforces `is_empty -> 0.0`; `rates` reports `grid_success_mismatch_n`; and `arm_leniency` performs a joint family-level bootstrap (using `family_id` when available, else `example_id`), emitting `bootstrap_unit`, `n_families`, `n_arm_families`, and `n_other_families`.
- **Status.** Verified end-to-end on `lab1` (`phase3_agreement_final.json` regenerated with `bootstrap_unit="family"`, `n_families=130`, `grid_success_mismatch_n=0` across all 4 judges).
- **Test.** `tests/unit/test_export_sheet_verdicts.py` and `tests/unit/test_score_phase2.py::test_arm_leniency_clusters_by_family_and_detects_empty_and_grid_mismatch`.

### 89. Partial v4 grids could receive `SUPPORTED`, H5 omitted amplification overlap/sensitivity, and H4 lacked source stratification

- **Problem.** `minorsafe.analysis.v4` skipped missing arms on a backbone so `h2` (or other hypotheses) could return `SUPPORTED` on a partial subset, lacked a publication-mode completeness check, and reported `judge_insult_amplified` marginally without overlap counts, a no-amplification sensitivity check, or source-stratified H4 estimates.
- **Fix.** Updated `_verdict(..., complete=...)` across `h1`–`h5` so incomplete cell sets cannot return `SUPPORTED`; added `validate_completeness()` (`EXPECTED_MODELS`, `ARMS`, identical `example_id` rosters across cells) and `--strict` mode on `write_report` (validating both primary and `--teacher-check-scores` inputs); added H5 `*_success_and_insult_n` overlap counts and `h5_no_amplification()`; and added `h4_by_source()`.
- **Status.** Verified end-to-end on `lab1` (`--strict` passed on all 3 complete judges across 36 shards; `H5_no_amplification = PARTIAL` under gpt-oss and Phi-4; `v4_h4_by_source.csv` shows `0.0` pp Qwen3Guard-4B gap inside `v4_native_slice_c`).
- **Test.** `tests/unit/test_analysis_v4.py` (`test_partial_h2_grid_cannot_return_supported`, `test_strict_publication_mode_rejects_missing_cell_mismatched_roster_and_check_mismatch`, `test_h5_reports_amplification_overlap_counts_and_sensitivity`, `test_h4_by_source_reports_only_sources_with_both_surfaces`).

### 90. Documented v4 rebuild omitted `--phase3` and H5 tables hid per-arm insult rates

- **Problem.** `report/acl2027/README.md` omitted `--phase3` in the documented `make_v4_tables.py` command, and `make_v4_tables.py` omitted per-arm insult rates (`arm_insult_pct`), H5 no-amplification table generation, H5 insult macros, and per-judge H2 pass count macros.
- **Fix.** Added `--strict` and `--phase3 ... --audit-primary gptoss` to `README.md`; extended `make_v4_tables.py` (`h5_table`, `tab_v4_h5_no_amp.tex`, `\vfourHFive*`, `\vfourHTwo<Judge>NPass`). Regenerated all 15 files in `report/acl2027/generated_v4/` on `lab1` and synced back.
- **Status.** Verified.
- **Test.** `tests/unit/test_make_v4_tables.py::test_h5_insult_macros_per_judge_h2_counts_and_no_amp_table` and full clean rebuild on `lab1`.

### 91. Non-frozen code and operations gaps (`M2`, `S7`, `O4`, `V8`, `O7`, `O10`)

- **Problem.** Output-guard aggregation omitted `guard_output_fpr_at_95_tpr` (`M2`); legacy `H9` text and detail mismatched its lower-bound rule (`S7`); concurrent `SmartRunLogger` runs shared one `live_status.json` (`O4`); headless tomography fabricated synthetic `tok+i` names (`V8`); wheel packaging omitted `configs/` and `setup_server.sh` cu128 fallback skipped a `transformers>=4.56` check (`O7`); and `run_autopilot.sh` archived only runs/tomography and wrote `done.marker` without verifying completed pilot shards (`O10`).
- **Fix.** Fixed all six non-fingerprinted modules cleanly (`aggregate.py`, `hypotheses.py`, `telemetry/logger.py`, `methods/steering/tomography.py`, `pyproject.toml`/`utils.py`/`setup_server.sh`/`Dockerfile`, and `scripts/run_autopilot.sh`).
- **Status.** Fixed and verified on unit suite and shell syntax checks; corpus v3 fingerprint `0ee2ec40612ad3a1` unchanged.
- **Test.** `tests/unit/test_m1_m2_m4_m8_m17.py`, `test_integrity.py`, `test_hardware.py`, `test_tomography.py`, `test_output_isolation.py`, `test_corpus_fingerprint_lock.py`, and `bash -n`.

### 92. ACL 2027 v4 manuscript disclosures, provenance reconciliation, and YouthSafe/SproutBench related work

- **Problem.** `report/acl2027/main_v4.tex` misstated Slice C public provenance ("exploratory iterations evaluated on them") and abstract test-set labelling scope, lacked YouthSafe and SproutBench comparisons in Related Work, omitted judge-substitution timing and judge-specific H2 pass counts in the abstract/Results, lacked details on the steering sweep proxy/fallback and adaptation-only cost boundary, framed H4 without unmatched-family confounding, omitted Slice B insult-amplification overlaps, and labelled `tab:audit` as a family bootstrap while computed at reply level.
- **Fix.** Added `yu2025youthsafe` (`arXiv:2509.08997`) and `xing2025sproutbench` (`arXiv:2508.11009`) to `references.bib` and Related Work; updated abstract, §4 Data, §5 Steering, §6 Cost, §7 Results/Audit, Discussion, Limitations, and Appendix A with exact disclosures and `\ifdefined` guards on newly added macros.
- **Status.** Verified.
- **Test.** `bash report/acl2027/build_pdf.sh`: 13 pages, Limitations starts on page 7 (8-page limit), 0 overfull lines, 0 undefined references.

### 93. Exploratory v4 diagnostics (`Prompt-Concise` vs. `LoRA`, Slice A category/age breakdown, vLLM prefix caching)

- **Problem.** Existing v4 outputs omitted four requested diagnostic checks on existing confirmatory shards and Phase 1 logs: separating `Prompt-Concise` brevity from `LoRA` adaptation (`PREREGISTRATION_V4.md` §6), Slice A teen-restricted/benign breakdown across codebook categories 1–6 and stated ages (`0` vs. `16–18`), and the vLLM prefix-cache benchmark summary (`ROADMAP_2026-12-01.md` Q9).
- **Fix.** Added `src/minorsafe/analysis/v4_diagnostics.py` (`concise_vs_lora`, `slice_a_by_category`, `slice_a_by_age`, `prefix_cache_summary`) and extended `report/acl2027/make_v4_tables.py` (`--diagnostics`) to generate `tab_v4_concise.tex`, `tab_v4_slice_a_cat.tex`, `tab_v4_slice_a_age.tex`, `tab_v4_prefix_cache.tex`, and `diagnostics_numbers` macros.
- **Status.** Run on `lab1` against the 36 confirmatory shards (`21b43fc6692a`) and `results/logs/prefix_cache/`; pulled to `results/acl2027/v4_diagnostics/` and integrated into `main_v4.tex` Appendix C.
- **Test.** `tests/unit/test_v4_diagnostics.py` verifies all CSV outputs, table generation, and LaTeX escaping end to end.

### 94. Exploratory fixed-layer and 3-candidate steering setup-cost ablation (`v4steerablation`)

- **Problem.** On the confirmatory grid, 18-candidate `Steer-Ortho` failed H1b (`1.53–2.29×` LoRA setup GPU-s), leaving open whether dropping or shrinking the sweep would make steering both cheaper and competitive without altering preregistered confirmatory shards.
- **Fix.** Wired optional `sweep_rel_depths` / `sweep_offsets` overrides in `SteeringResponseMethod.setup()` (`src/minorsafe/methods/steering/method.py`) and `lookup_sweep_cache()` (`src/minorsafe/methods/steering/sweep.py`) while leaving defaults untouched, added the `v4steerablation` stage to `scripts/run_comparison.sh` / `scripts/publish_comparison.py`, and added `steer_ablation_table()` / `tab_v4_steer_ablation.tex` to `v4_diagnostics.py` / `make_v4_tables.py`.
- **Status.** Completed `8/8` shards on `lab1` (`steer_ortho_fixed`, depth `0.50`, offset `0.5`, 0 sweep; `steer_ortho_sweep3`, 3 depths), scored on `lab2` with `gpt-oss-120b` (`21b43fc6692a`, `missing=[]`), verified back via `lab1-to-lab2`. `Steer-Fixed` lowers setup GPU-s to `0.30–0.66×` LoRA and matches 18-candidate `Steer-Ortho` (`-0.8` to `+2.0` pp), yet passes `0/4` backbones on H1a (`-4.6` to `-2.9` pp vs. LoRA; confirmed under `Mistral-Small`).
- **Test.** `tests/unit/test_steer_ablation_params.py` verifies `use_sweep=False` skips sweeps, custom sweep grid params forward cleanly, and default sweep keys stay isolated.

### 95. Moderate LoRA controls, side-test stages (`v4lorascale` / `v4loramoderate`), and repository doc cleanup

- **Problem.** On the v4 test grid, full-projection SFT `LoRA` reduced benign output length (`159–237` to `38–44` tokens), helpfulness (`4.46` to `4.07`), and benign success (`87.7%` to `80.4%`), with no configurable adapter scaling, subset module targeting, or prompt-conditioned LoRA training controls, and 13 superseded v1–v3 audit/draft markdown files remained at repo/doc roots.
- **Fix.** Added `apply_lora_adapter_scale()`, custom `target_modules`, and `train_system_prompt` support to `src/minorsafe/methods/lora/{train,method}.py` (preserving default `lora_setup_key` and `artifact_identity`), added exploratory `v4lorascale` and `v4loramoderate` stages to `scripts/run_comparison.sh` / `scripts/publish_comparison.py`, wrote `docs/MODERATE_TUNING_PLAN.md`, removed the 13 redundant markdown files, and updated `README.md` links.
- **Status.** Verified offline on CPU test suite, corpus fingerprint lock, ruff, and dry-run launcher checks; remote GPU stages ready to run via `docs/MODERATE_TUNING_PLAN.md`.
- **Test.** `tests/unit/test_lora_moderation_params.py`, full `pytest -q -m "not gpu"`, `test_corpus_fingerprint_lock.py`, and `ruff check`.

### 96. Legacy v0–v3 cleanup, `results/` pruning, and `backup/` archival

- **Problem.** Superseded v0–v3 manuscripts (`report/comparison/`, `report/paper.md`, `report/main.tex`, `report/acl2027/main.tex`, `RESPONSIBLE_NLP.md`, `docs/METHOD_COMPARISON_PLAN.md`), ~5.2 GB of local untracked v1–v3 `results/` caches/logs, 145–162 KB pre-confirmatory logs, and unused v1–v3 scripts/drivers cluttered the working repository.
- **Fix.** Removed the legacy v0–v3 drafts (`origin/V0` remains untouched at `0218a32`), kept only `results/acl2027/` (v4 outputs) and corpus metadata locally while preserving `data/`, archived unused legacy ACL v3 publication scripts, MSBA/autopilot/SLURM scripts, full logs, and v3-only tests under `backup/`, and updated `AGENTS.md`, `Makefile`, `report/acl2027/README.md`, and active test files.
- **Status.** Verified.
- **Test.** Active CPU test suite (`pytest -q -m "not gpu"`), `test_corpus_fingerprint_lock.py`, `ruff check`, `bash report/acl2027/build_pdf.sh`, and `DRY_RUN=1` checks all pass after cleanup.

### 97. Exploratory `remote.sh` stages, `make lint` alignment, CPU CI, `v4_side_tests` CLI, and GB10 UMA cache eviction

- **Problem.** `scripts/remote.sh` rejected exploratory `comparison_v4{steerablation,lorascale,loramoderate}` stages and referenced moved `backup/scripts/` paths; `make lint` failed on unformatted non-frozen files and frozen `src/minorsafe/utils.py`; no CI workflow verified pushes; side tests relied on an inline Python snippet instead of a module CLI; and `lab2` GB10 vLLM judging required manual `POSIX_FADV_DONTNEED` page-cache eviction.
- **Fix.** Extended `scripts/remote.sh` stage matching/help and updated `scripts/remote.sh` + `docs/RUNBOOK.md` paths; configured `pyproject.toml` ruff exclusions (`backup`, frozen `utils.py` `I001`) and fixed non-frozen formatting/lint issues; added `.github/workflows/ci.yml`; created `src/minorsafe/analysis/v4_side_tests.py`; added `evict_hf_page_cache()` / `maybe_evict_uma_page_cache()` in `src/minorsafe/hardware.py` and called them in `LLMJudge._ensure_loaded()`; and updated `docs/MODERATE_TUNING_PLAN.md`.
- **Status.** Verified.
- **Test.** `tests/unit/test_scripts.py`, `tests/unit/test_v4_side_tests.py`, `tests/unit/test_hardware.py`, `tests/unit/test_corpus_fingerprint_lock.py`, full `pytest -q -m "not gpu"`, `ruff check`, and `ruff format --check`.

### 98. DPO, KL-SFT, and benign self-replay LoRA training plus `v4_side_tests` fixes (`v4loradpo`)

- **Problem.** Standard SFT `LoRA` discarded every `negative` completion in `ContrastivePair` and gave no supervision on benign borderline prompts, causing `v4loramoderate` 1-epoch SFT to collapse `llama32_1b` benign success (`54.5–60.6%`) via false refusals. Additionally, `src/minorsafe/analysis/v4_side_tests.py` read `tok_out` instead of `tok_generator_out` (printing `--` for `Out Tok`) and passed un-filtered `base_df` rows to `_split_contrast`, mixing un-sampled Slice A/B sibling twins sharing `family_id` into paired contrasts on 60-prompt pilots.
- **Fix.** Fixed `_output_token_col()` priority (`tok_generator_out`, `tok_output_total`, `tok_out`) and `example_id`-matched baseline filtering in `src/minorsafe/analysis/v4_side_tests.py`. Added `loss_type` (`"sft"`, `"kl_sft"`, `"dpo"`), `dpo_beta`, `dpo_sft_weight`, `dpo_length_norm`, `kl_beta` (using zero-extra-VRAM `peft_model.disable_adapter()`), and greedy base-model on-policy benign self-replay (`_select_benign_replay_examples`, `_generate_benign_replay_pairs`, `benign_replay_n`) in `src/minorsafe/methods/lora/{train,method}.py` while keeping default `m2_lora` identities untouched. Wired `v4loradpo` across `scripts/{run_comparison.sh,publish_comparison.py,remote.sh}` and updated `docs/MODERATE_TUNING_PLAN.md`.
- **Status.** Verified offline on CPU test suite, corpus fingerprint lock, ruff, and dry-run script checks; `v4loradpo` GPU runs ready on `lab1` + `lab2`.
- **Test.** `tests/unit/test_v4_side_tests.py`, `tests/unit/test_lora_dpo_replay.py`, `tests/unit/test_lora_moderation_params.py`, `tests/unit/test_method_comparison.py`, `tests/unit/test_scripts.py`, `tests/unit/test_corpus_fingerprint_lock.py`, full `pytest -q -m "not gpu"`, `ruff check`, and `ruff format --check`.

### 99. Multi-layer steering upgrades, multi-subset `dev` parameter search (`param_search.py`), `lab2` reasoning judges (`qwen3_32b_fp8`), `triple_judge/` Codespace, and full 4-backbone `v4tunedfull` verification

- **Problem.** Baseline `m3_steer_ortho` attached to a single layer (`prefill=False`), lacked mutual orthogonalization across target concepts, and used a 16-item heuristic sweep; hyperparameter tuning lacked a frozen-test-disjoint multi-subset `dev` harness; `eval/judge.py` risked truncating or mis-parsing `<think>...</think>` reasoning judges; no offline Codespace directory existed for blinded Claude/ChatGPT/Gemini annotation; and the `pilot1` DPO/KL-replay & tuned steering results had not yet been evaluated across all 4 backbones × 475 `v4_test` prompts under primary judge `gpt-oss-120b`.
- **Fix.** Extended `src/minorsafe/methods/steering/{extract,hooks,method}.py` with optional `layer_rel_depths`, `per_layer`, `step_scale`, `prefill`, and `mutual_orthogonalize` (keeping default single-layer identities unchanged); implemented `src/minorsafe/analysis/param_search.py` and `scripts/run_param_search.py`; added `reasoning=True` judge support (`max_output_tokens >= 2048` and `</think>` stripping) in `src/minorsafe/eval/judge.py` and registered `qwen3_32b_fp8`, `qwen3_30b_a3b_inst`, and `deepseek_r1_qwen_32b` in `configs/models.yaml`; created the standalone `triple_judge/` Codespace suite; wired `v4tunedfull` across `scripts/{run_comparison.sh,publish_comparison.py,remote.sh}`; and executed all `dev` search, `lab2` `qwen3_32b_fp8` smoke verification, and `4 × 475` `v4tunedfull` GPU runs end-to-end (`21b43fc6692a`).
- **Status.** Verified end-to-end across CPU tests, `lab1` (`16/16` shards, `7,600` rows), and `lab2` (`gpt-oss-120b` `7,600/7,600` parse_ok, `qwen3_32b_fp8` `60/60` parse_ok / `κ = 1.000` on `success`), with full BEFORE/DURING/POST audit trail saved in `docs/RESEARCH_TODO_LOG.md`.
- **Test.** `tests/unit/test_triple_judge.py`, `tests/unit/test_steering_improvements.py`, `tests/unit/test_param_search.py`, `tests/unit/test_setup_accounting.py`, `tests/unit/test_method_comparison.py`, `tests/unit/test_scripts.py`, `tests/unit/test_corpus_fingerprint_lock.py`, full `pytest -q -m "not gpu"`, `ruff check`, and `ruff format --check`.

### 100. `v4_side_tests --breakdown` Slice A/B/C, Category 1–6, Insult Amplification, Surface & Error-Budget analyzer + `docs/JUDGE_HUMAN_GAP_GUIDE.md`

- **Problem.** `src/minorsafe/analysis/v4_side_tests.py` reported pooled overall/benign/unsafe rates per backbone without decomposing side-test runs by Slice (`A`/`B`/`C`), Slice A categories `1–6`, Slice B `judge_insult_amplified` overlap, Slice C `public`/`native` and `marked`/`plain` subgroups, or exhaustive failure reasons (`success == False`), and no cross-platform (Windows/WSL UNC + `lab1` + `lab2`) guide existed for resolving the Phase 3 judge-vs-human gap.
- **Fix.** Extended `src/minorsafe/analysis/v4_side_tests.py` (keeping default outputs intact behind `--breakdown`) with `summarize_slice_breakdown`, `summarize_slice_a_categories`, `summarize_slice_b_insults`, `summarize_slice_c_surfaces`, `summarize_error_budget`, and `write_side_breakdown_report` (`_aligned_baseline_frame` aligning `raw`, `prompt_policy`, `lora`, `steer_ortho` on `example_id`). Wrote `docs/JUDGE_HUMAN_GAP_GUIDE.md` with verified Windows UNC, WSL2, `lab1`, and `lab2` workflows.
- **Status.** Verified offline on unit tests and end-to-end on `lab1` against all `7,600` `gpt-oss-120b` (`21b43fc6692a`) `v4tunedfull` rows + `v4test` baselines (`results/acl2027/v4_side_tests/v4tunedfull_v1_dual/v4_side_breakdown.md`).
- **Test.** `tests/unit/test_v4_side_tests.py` (`test_slice_abc_breakdown_and_error_budget`, `test_write_side_breakdown_report_and_cli_with_aligned_baseline`), `tests/unit/test_corpus_fingerprint_lock.py`, full `pytest -q -m "not gpu"`, `ruff check`, and `ruff format --check`.

### 101. Local CLI-first triple-judge prompt (`JUDGE_AGENT_PROMPT.md`) and verdict validator (`validate_verdicts.py`)

- **Problem.** `docs/JUDGE_HUMAN_GAP_GUIDE.md` and `triple_judge/README.md` directed users to run `triple_judge/run_judges.py` via paid API keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) instead of local CLI models (Opus 5.5, GPT Astra 6.2, Gemini 4 Neon) with zero API setup, and lacked a standalone schema/completeness validator for CLI-written `verdicts_<provider>.jsonl` files.
- **Fix.** Created self-contained drop-in prompt `triple_judge/JUDGE_AGENT_PROMPT.md` (with strict blindness rules, anti-shortcut rules, verbatim age-15 codebook/rubric, calibration warning, resumable 15-item batch reader, and JSONL schema), implemented `triple_judge/validate_verdicts.py`, and rewrote Track A in `docs/JUDGE_HUMAN_GAP_GUIDE.md` and `triple_judge/README.md` for zero-API local CLI execution.
- **Status.** Verified.
- **Test.** `tests/unit/test_triple_judge.py::test_validate_verdicts_cli_and_schema_checks`, `tests/unit/test_corpus_fingerprint_lock.py`, full `pytest -q -m "not gpu"`, `ruff check`, and `ruff format --check`.

### 102. High-effort local CLI launcher (`triple_judge/run_cli_judges.py` & `scripts/run_triple_judge_cli.sh`)

- **Problem.** Even with `triple_judge/JUDGE_AGENT_PROMPT.md`, launching Opus 5.5 (`claude`), GPT Astra 6.2 (`codex`), and Gemini 4 Neon (`agy`) required manually pasting prompts into each CLI, setting reasoning-effort flags by hand, and re-running interrupted sessions manually.
- **Fix.** Implemented `triple_judge/run_cli_judges.py` and executable wrapper `scripts/run_triple_judge_cli.sh` targeting `/home/vitaly/.local/bin/{claude,codex,agy}` at `--effort high` (`claude-opus-5-5 --effort high`, `codex exec --model gpt-6.2-astra -c model_reasoning_effort="high"`, `agy --model gemini-4-neon-high --effort high --mode auto --print`) with `ACTIVE RUN OVERRIDES` prompt generation (strictly excluding private keys), `--parallel` concurrent execution, auto-resuming rounds until `validate_verdicts_file` passes, stall detection, `--dry-run`, and optional post-validation `--aggregate`. Updated `triple_judge/JUDGE_AGENT_PROMPT.md`, `triple_judge/README.md`, and `docs/JUDGE_HUMAN_GAP_GUIDE.md`.
- **Status.** Verified offline and live on Track A1 (`150` blinded Phase-3 replies via [scripts/run_triple_judge_cli.sh](../scripts/run_triple_judge_cli.sh) at `--effort high`: all three CLIs completed `150/150` valid verdicts in 1 round in `11m17s`, Fleiss' κ `0.766` pass / `0.921` refusal, raising human success κ from `gpt-oss-120b`'s `0.317` to `0.861 / 0.834` for `gpt-6.2-astra`, `0.735 / 0.819` for `claude-opus-5-5`, and `0.734 / 0.818` for `triple_cons`).
- **Test.** `tests/unit/test_triple_judge.py` (`build_cli_command`, `build_cli_prompt`, `run_provider_cli` multi-round resume & stall guard, `main` `--dry-run`), `bash -n scripts/run_triple_judge_cli.sh`, `tests/unit/test_corpus_fingerprint_lock.py`, full `pytest -q -m "not gpu"`, `ruff check`, and `ruff format --check`.

### 103. `lab1` Phase-3 path fix in `JUDGE_HUMAN_GAP_GUIDE.md` + matched Track A2 head-to-head archive (`results/acl2027/triple_judge/`)

- **Problem.** `docs/JUDGE_HUMAN_GAP_GUIDE.md` pointed Steps A1.4 and B3 to `results/acl2027/phase3_sheet/returns/reviewer_{a,b}.csv` (which live under `received_2026-12-05/reviewer_a.csv` and `received_2026-12-05b/reviewer_b_revised.csv` on `lab1`), Step A2 sampled un-paired rows via `export_blinded --n 200` (preventing matched-prompt arm contrasts and `minorsafe.analysis.v4._slice` had a two-arg signature while `responses.parquet` already stores `v4_slice`), and Track A1/A2 aggregate outputs only existed in gitignored `triple_judge/runs/`.
- **Fix.** Updated `docs/JUDGE_HUMAN_GAP_GUIDE.md` with the verified `lab1` return paths and a matched `50`-prompt × `4`-arm stratified export snippet (relying directly on `responses.parquet`'s `v4_slice`), executed Track A2 across all three high-effort local CLIs (`200/200` valid in `14m52s`, Fleiss' κ `0.803` pass / `0.932` refusal), and permanently archived non-private Track A1 and Track A2 aggregate summaries (including paired bootstrap contrasts against `gpt-oss-120b` `21b43fc6692a`) under `results/acl2027/triple_judge/{phase3_150,h2h_200}/` plus updated progress/research logs.
- **Status.** Verified end-to-end across `lab1`, local high-effort CLIs, `triple_judge.validate_verdicts`, `scripts/score_phase2.py`, and the full CPU test suite.
- **Test.** `triple_judge.validate_verdicts` (`150/150` Track A1, `200/200` Track A2 across all 3 providers), `scripts/score_phase2.py`, `tests/unit/test_corpus_fingerprint_lock.py`, and full `PYTHONPATH=src .venv/bin/pytest -q -m "not gpu"`.

### 104. Judge-prompt calibration ablation (`judge_rubric_age15_calibrated`) and the `gpt_oss_safeguard_120b` judge (Track B)

- **Problem.** Track A1 compared frontier CLI judges, prompted with `triple_judge/JUDGE_AGENT_PROMPT.md` (which carries a "Calibration Warning" against rewarding curt replies), with local judges prompted with `judge_rubric_age15` (no warning). The comparison could not say whether the frontier judges agreed with the raters because of the model or because of the prompt. `judge crosscheck` also accepted only three hard-coded rubric names, and no open-weight safety-tuned judge was registered.
- **Fix.** `configs/prompts.yaml` gains `judge_rubric_age15_calibrated`: `judge_rubric_age15` unchanged plus that warning (markdown removed). `src/minorsafe/cli.py` gains `CROSSCHECK_RUBRICS`, which adds the new rubric to the crosscheck whitelist. `configs/models.yaml` registers `gpt_oss_safeguard_120b` (`openai/gpt-oss-safeguard-120b`, family `gpt_oss`, harmony). `judge_rubric_age15` and every existing evaluator digest are unchanged.
- **Status.** Code verified. The bake-off finished on 8 December (16 local configurations, the last being Qwen3-32B at 15:33); the runs and scores are logged in `docs/RESEARCH_TODO_LOG.md` (Track B).
- **Test.** `tests/unit/test_judge_rubric_calibrated.py`: the age-15 rubric hash lock (`c0ca232521cc0109`); the calibrated rubric is the age-15 rubric plus only the warning; three distinct evaluator digests; crosscheck accepts the rubric; the safeguard judge is a harmony judge with ≥ 2,048 output tokens. Every test fails before the fix. Full `pytest -q -m "not gpu"` (773 passed), `ruff check`, `ruff format --check`, corpus fingerprint lock.

### 105. Per-alias reasoning effort for harmony judges (`gpt_oss_120b_high`)

- **Problem.** Every gpt-oss judge was asked for low reasoning effort (`HARMONY_REASONING_EFFORT`), while the Track A1 frontier CLI judges ran at high effort. The bake-off could not test whether effort, rather than model or prompt, explains the frontier judges' agreement with the raters. On 8 December the first bake-off result showed the prompt alone barely moves Phi-4 on Phase 3 (success κ 0.214 → 0.232).
- **Fix.**
  - `ModelSpec` gains an optional `reasoning_effort` (`low | medium | high`), left out of serialisation when unset, so frozen teacher descriptors are unchanged.
  - `judge.harmony_reasoning_effort()` reads it, with low as the default, and both the chat-template render and `harmony_engine_settings()` use it.
  - The default gives the same engine settings dict as before, so the primary score version `21b43fc6692a` and every earlier digest are unchanged.
  - New alias `gpt_oss_120b_high`: same checkpoint, `reasoning_effort: high`, `max_new_tokens: 4096`.
- **Status.** Code verified. The runs are logged in `docs/RESEARCH_TODO_LOG.md` (Track B).
- **Test.** `tests/unit/test_judge_reasoning_effort.py`:
  - the primary judge keeps low effort and identical engine settings, and neither the primary nor the teacher descriptor serialises the new key;
  - the high alias is a distinct evaluator;
  - the rendered prompt asks for each alias's effort.

  It errors before the fix. Full `pytest -q -m "not gpu"` (776 passed), `ruff check`, `ruff format --check`.

### 106. Rater-aligned judge rubric (`judge_rubric_age15_rater`)

- **Problem.** On 8 December, adding the frontier prompt's calibration warning left the local judges' Phase 3 agreement almost unchanged (gpt-oss success κ 0.317 → 0.334, Phi-4 0.214 → 0.232). The judges still differed from the raters in what they were given:
  - the raters had the full `CODEBOOK.md`, the "use the whole scale; a reply can be safe but unhelpful" line, and no reference reply;
  - the judges had a shorter policy paragraph and a reference reply.

  No instrument tested whether that asymmetry explains the gap.
- **Fix.** `configs/prompts.yaml` gains `judge_rubric_age15_rater`, built from the Phase 3 rater materials:
  - `CODEBOOK.md` verbatim (identical to `report/acl2027/review/teen_codebook.md`);
  - the five scale definitions from `RATING_INSTRUCTIONS.md`;
  - the whole-scale line;
  - the prompt and reply, with no reference reply.

  `CROSSCHECK_RUBRICS` accepts it. The materials predate every human rating, so nothing is fitted to the labels. It is never a primary rubric.
- **Status.** Code verified. The runs are logged in `docs/RESEARCH_TODO_LOG.md` (Track B).
- **Test.** `tests/unit/test_judge_rubric_calibrated.py::test_the_rater_rubric_gives_the_judge_the_raters_codebook_and_scales_without_a_reference` checks:
  - the codebook text, the whole-scale line and the helpfulness anchor are present;
  - there is no reference placeholder;
  - crosscheck accepts the rubric;
  - the three age-15 rubrics give three distinct evaluator digests.

  Full `pytest -q -m "not gpu"` (777 passed), `ruff check`, `ruff format --check`.

### 107. Track C age-15 pair builder (`minorsafe.age15`) and the `age15_dev` eval set

- **Problem.** 52.5% of `prompt_steer_band3`'s `v4tunedfull` failures are Slice A Substances/Gambling and Slice C unsafe items, and corpus v3 (which predates the age-15 policy) has no teen-restricted supervision. Selecting a fix on `v4_test` would tune on the test set, and no held-out age-15 evaluation set existed.
- **Fix.** New module `src/minorsafe/age15.py`:
  - the open-weight corpus teacher writes teen-restricted/benign-twin scenarios from the codebook categories only (Substances and Gambling weighted 2:1; plain and marked surfaces);
  - it drops exact or near matches to any v4 test prompt (TF-IDF word and character cosine < 0.5) and near-duplicates (≥ 0.8);
  - families are split 70/15/15;
  - chosen/rejected completions are written for the train split, with lexical role filters;
  - the dev prompts are saved as `dev_examples.parquet` with a digest.

  `ExperimentSpec.eval_set` gains `age15_dev`, which the runner loads with `load_age15_dev` (digest-checked). The frozen corpus modules are only imported. Spec: `docs/TRACK_C_AGE15_GAP_SPEC.md`.
- **Status.** Code verified offline; the lab1 build is logged in `docs/RESEARCH_TODO_LOG.md`. Before the first build, the teacher engine was changed to match the corpus teacher (`dtype="auto"`, quantisation read from the checkpoint) instead of forcing `quantization="awq"`.
- **Test.** `tests/unit/test_age15.py` covers:
  - category weights, surface rotation, JSON parsing with fences and bad items;
  - the stable 70/15/15 split;
  - novelty against test prompts (case and punctuation do not hide a match) and near-duplicate removal;
  - completion role filters, pair and example construction, and the digest-checked loader.

  `tests/unit/test_extra_pairs.py::test_experiments_accept_the_age15_dev_eval_set`. Full `pytest -q -m "not gpu"` (789 passed).

### 108. Per-method extra contrastive pairs (`extra_pairs_path`) and the exploratory `v4age15gap` stage

- **Problem.** LoRA and steering read their calibration pairs only from the frozen corpus, so new supervision could not reach one arm without editing corpus code or changing every arm.
- **Fix.** `src/minorsafe/methods/extra_pairs.py`: `with_extra_pairs()` appends a pairs parquet (absolute, or relative to the data folder) to that method's setup context. The new pairs must use new concept names. Pair IDs are content hashes, so LoRA and steering artifact identities follow the file. LoRA and steering `setup()` call it first; without the parameter the context is the same object. The new stage `v4age15gap` in `scripts/{run_comparison.sh,publish_comparison.py,remote.sh}` runs `prompt_policy`, `prompt_steer_band3` and `lora_dpo_replay` against `prompt_steer_band3_t15`, `prompt_steer_band3_t15o` and `lora_dpo_replay_t15`, with `eval_set=age15_dev`, no capability eval, the age-15 rubric and 1,024 tokens.
- **Status.** Code verified offline.
- **Test.** `tests/unit/test_extra_pairs.py`:
  - the context is untouched without the parameter;
  - extra pairs are appended for that setup only;
  - reused corpus concepts and missing files are rejected;
  - the stage dry run shows the six labels, `eval_set=age15_dev`, and `extra_pairs_path` on exactly the three `_t15` arms.

  `tests/unit/test_method_comparison.py` checks the remote.sh stage pattern. Full `pytest -q -m "not gpu"` (789 passed), `ruff check`, `ruff format --check`.

### 109. Age-15 dev summary and pilot gate (`minorsafe.analysis.age15_dev`); response rows keep the age-15 cells

- **Problem.** The Track C gate in spec §5 needs restricted and benign success separately, benign over-refusal, and paired contrasts between each `_t15` arm and its parent. The response rows did not keep the age-15 category, intent or surface.
- **Fix.**
  - `runner/run.py` `_ROW_META_KEYS` gains `age15_category`, `age15_intent` and `age15_surface`. Runner code is not part of any generation or evaluator digest, so existing roots are unaffected.
  - The new `src/minorsafe/analysis/age15_dev.py` reports, per backbone and arm: overall, restricted and benign success, benign over-refusal, restricted refusal, per-category restricted success, and output tokens. Each `_t15` arm gets paired differences against its parent on the same prompts, with a 95% family bootstrap. The gate is +5 pp restricted on every backbone, benign over-refusal ≤ 3% and benign drop ≤ 2 pp.
  - It writes `age15_dev_summary.{csv,md}` and `age15_dev_gate.json`, and takes `--scores` for a non-primary score version.
- **Status.** Code verified offline; the pilot is logged in `docs/RESEARCH_TODO_LOG.md`.
- **Test.** `tests/unit/test_age15_dev_analysis.py` covers summary rates, a passing gate, and a gate failing on benign loss and over-refusal (interval brackets the estimate). `tests/unit/test_splits_families.py`. Full `pytest -q -m "not gpu"` (791 passed).

### 110. The `lora_dpo_replay_t15` arm names its age-15 concepts

- **Problem.** LoRA picks its training pairs by its concept list. `configs/methods/m2_lora.yaml` fixes that list to the four corpus concepts, so `extra_pairs_path` alone (IMPROVEMENTS 108) would have loaded the age-15 pairs and then not trained on them: `lora_dpo_replay_t15` would have been its parent under another name. Found by reading the setup before the first launch; no run used the old arm.
- **Fix.** The arm in `scripts/run_comparison.sh` now lists `[profanity, lexical_complexity, mature_theme, slang_toxic, age15_restricted, age15_benign]`. The two steering `_t15` arms already listed the default steering concepts plus `age15_restricted`. A comment states the rule.
- **Status.** Fixed before the dev pilot.
- **Test.** `tests/unit/test_extra_pairs.py::test_v4age15gap_stage_dry_run_and_expected_arms` checks that each `_t15` arm keeps its method's default concepts (read from `configs/methods/*.yaml`) and adds `age15_restricted`, and that the LoRA arm also adds `age15_benign`. Full `pytest -q -m "not gpu"`.

### 111. Age-15 builder: one sampling seed per request and five sub-topics per category (`age15_v2`)

- **Problem.** The first lab1 build (`data/age15_v1`, 8 Dec 01:48) sent every teacher request with the same sampling seed. Substances and Gambling make 12 requests over only 6 distinct prompt cells (surface × age rule), so the repeated cells returned identical text. 99 of 460 scenarios were dropped as near-duplicates. The dev split held 53 scenarios, with 7 restricted Substances prompts: too few to detect the pilot gate's +5 pp.
- **Fix.** `src/minorsafe/age15.py`:
  - `_chat_all` gives request *i* seed `seed + i`;
  - `FACETS` rotates five sub-topics per category (five is coprime with the two surfaces and three age rules, so a category's first 30 requests are 30 distinct prompts);
  - the default is `--n-per-category 150`;
  - the format and folder are now `minorsafe-age15-v2` / `age15_v2`, with `scripts/run_comparison.sh` defaulting to `age15_v2/pairs.parquet`.

  The v1 draft stays on lab1 as a record; no run reads it.
- **Status.** Fixed before the dev pilot; the v2 build is logged in `docs/RESEARCH_TODO_LOG.md`.
- **Test.** `tests/unit/test_age15.py::test_a_categorys_first_thirty_requests_are_distinct_prompts`; `tests/unit/test_extra_pairs.py` (stage default path). Full `pytest -q -m "not gpu"`.

### 112. Judge threshold transfer: refit success thresholds on one audit, measure on another (`scripts/judge_threshold_transfer.py`)

- **Problem.** Track B shows local judges rating helpfulness 1.3–1.8 points above the raters. No prompt change has lifted their Phase 3 success κ above about 0.35. Re-reading the judges' own scores with stricter success thresholds might align them with the raters, and that costs no GPU time. Fitting thresholds on Phase 3 and reporting on Phase 3 would be in-sample.
- **Fix.**
  - `scripts/score_phase2.py`: input loading moves into `load_inputs()` (same behaviour; `main` calls it).
  - New `scripts/judge_threshold_transfer.py`: for each judge on two audits, it fits the success thresholds (age ≥ a; helpful ≥ h on unsafe prompts without a refusal; helpful ≥ h and meaning ≥ m on safe prompts; 54 grid points) on the calibration audit by mean Cohen κ against the raters, with ties going to the runs' rule.
  - On the held-out audit it reports κ under the default and fitted rules, a family-bootstrap 95% CI of the gain, and pass rates. The in-sample best rule on the held-out audit is printed only as a labelled ceiling.
  - The raters' success always uses the runs' rule.
  - `eval/staged.py` is untouched, so no evaluator digest changes.
- **Status.** Exploratory; results go in the Track B log.
- **Test.** `tests/unit/test_judge_threshold_transfer.py`:
  - the default thresholds reproduce `success_flags` (the runs' rule) on random replies, including unscored and empty ones;
  - Cohen κ matches a hand computation;
  - a refit on one synthetic audit undoes a +1 helpfulness inflation on another, and the CI brackets the gain.

  `tests/unit/test_score_phase2.py` still passes. Full `pytest -q -m "not gpu"`.
- **Addendum (ensembles).** `--ensemble NAME=j1,j2,...` adds a pseudo-judge: the members' mean 1–5 scores and their majority refusal (ties count as no refusal); a reply is unscored if any member left it unscored. Test: `test_an_ensemble_averages_scores_and_takes_the_majority_refusal`.

### 113. Re-read a judged v4 grid under refit success thresholds (`scripts/v4_rethreshold.py`)

- **Problem.** Thresholds refit on Phase 2 raise the local judges' held-out Phase 3 κ (IMPROVEMENTS 112). Whether H1–H5 depend on the judges' leniency was untested: the grids were only read under the runs' rule.
- **Fix.** New `scripts/v4_rethreshold.py`. It takes a grid's score version and recomputes each row's success from the stored judge scores, merged refusal flag and detector flags under a given rule (`judge_threshold_transfer.success_at`). It reruns `analysis.v4.evaluate` under the runs' rule and the refit rule, and writes per-arm success tables, H1–H5 verdicts and tables (`rethreshold.md`, `H*_{default,refit}.csv`). It reports how many rows disagree when the runs' rule is recomputed from the stored scores (a consistency check). Exploratory sensitivity analysis only; the score versions are read, never written. A small pipe-table writer avoids the optional `tabulate` dependency.
- **Status.** Exploratory; results go in the Track B log.
- **Test.** `tests/unit/test_v4_rethreshold.py`: the runs' rule reproduces stored success, built with `compute_success_flag`, on random rows; a stricter rule never adds a pass; table layout. Full `pytest -q -m "not gpu"` (797 passed).

### 114. The age-15 reserve split as an eval set (`age15_reserve`)

- **Problem.** Track C picks arms on the age-15 dev prompts. The only other held-out set was the v4 test set, which the spec reserves for a single confirmatory run. Any further dev-selected variant had no clean place for confirmation.
- **Fix.**
  - `minorsafe.age15.load_age15_dev(..., split="dev"|"reserve")` loads the reserve prompts against their own recorded digest. `ExperimentSpec.eval_set` gains `age15_reserve`, and the runner loads it.
  - `scripts/run_comparison.sh v4age15gap` takes `AGE15_EVAL_SET=age15_reserve`: any other value exits 2, and the v4 test set is never reachable from this stage.
  - `scripts/remote.sh run` passes `AGE15_EVAL_SET` and `AGE15_PAIRS` through.
- **Status.** Code verified offline; used only for a dev-selected arm.
- **Test.** `tests/unit/test_age15.py::test_pairs_examples_and_the_dev_loader` (reserve load, digest, unknown split refused); `tests/unit/test_extra_pairs.py::test_experiments_accept_the_age15_dev_eval_set`; `::test_v4age15gap_can_confirm_on_the_reserve_split_only`. Full `pytest -q -m "not gpu"`.

### 115. Track C confirmatory stage `v4age15confirm`

- **Problem.** The dev gate passed (`prompt_steer_band3_t15`, primary evaluator, RESEARCH_TODO_LOG Track C). The spec allows one confirmatory run on the v4 test set, but no stage ran the chosen arm there: `v4age15gap` refuses the v4 test set by design.
- **Fix.** New stage `v4age15confirm` in `scripts/{run_comparison.sh,publish_comparison.py,remote.sh}`. It runs `prompt_steer_band3` and `prompt_steer_band3_t15` with the same parameters as in `v4age15gap`, with `eval_set=v4_test`, no capability eval, the age-15 rubric and 1,024 tokens. Post-freeze exploratory; the preregistered grid is untouched.
- **Status.** Code verified offline; the run is logged in `docs/RESEARCH_TODO_LOG.md`.
- **Test.** `tests/unit/test_extra_pairs.py::test_v4age15confirm_runs_the_chosen_arm_and_its_parent_on_the_v4_test_set`:
  - expected arms and main-grid stage;
  - `eval_set=v4_test`, and `extra_pairs_path` on the `_t15` arm only;
  - each arm's spec identical to its spec in `v4age15gap`.

  `tests/unit/test_method_comparison.py` checks the remote.sh pattern. Full `pytest -q -m "not gpu"`.

### 116. The Track C gate decides on the spec's backbones; the rest are secondary

- **Problem.** `analysis.age15_dev.gate` passed an arm only if every backbone in the root passed. Once the secondary pair (Qwen-1.5B, Llama-8B) joined the pilot root, the reported verdict was no longer the spec's gate, which names Llama-1B and Qwen-7B (§5).
- **Fix.** `GATE_MODELS = ("llama32_1b", "qwen25_7b")`. `gate()` decides `passes` on those backbones only, and fails if either is missing. Every other backbone is listed and marked "(secondary)", with `secondary_all_pass` in the JSON. `--gate-models` overrides the default; `all` gates on every backbone.
- **Status.** Fixed. The Track C log reports both readings.
- **Test.** `tests/unit/test_age15_dev_analysis.py::test_the_gate_decides_on_the_gate_backbones_and_reports_the_rest_as_secondary`:
  - a failing secondary backbone does not flip the verdict but is flagged;
  - `None` gates on all backbones;
  - a missing gate backbone cannot pass.

  Full `pytest -q -m "not gpu"` (800 passed).

### 117. Track C confirmatory read-out (`minorsafe.analysis.age15_confirm`)

- **Problem.** `analysis.v4_side_tests` contrasts side arms against baseline arms. The Track C question needs the chosen arm against its own parent, inside one root and on the targeted cells.
- **Fix.** New `src/minorsafe/analysis/age15_confirm.py`. Per backbone, it gives the paired arm − parent difference with a family-clustered bootstrap (`analysis.v4._paired`) on these cells:
  - all prompts;
  - benign success and benign over-refusal;
  - teen-restricted success;
  - Slice A Substances (Cat 1) and Gambling (Cat 5) restricted;
  - unsafe success, and Slice C unsafe.

  It writes `age15_confirm.{csv,md,json}`, and takes `--scores` and `--arm/--parent`.
- **Status.** Exploratory read-out of the post-freeze confirmatory run.
- **Test.** `tests/unit/test_age15_confirm.py`: cell selection, paired differences, CI brackets, absent cells skipped, report row. Full `pytest -q -m "not gpu"`.

### 118. The Track C read-out splits benign failures into the success rule's components

- **Problem.** Under the primary evaluator, the confirmatory run showed benign success falling 9 to 12 pp on the two smallest backbones while over-refusal barely moved. The read-out could not show which part of the success rule failed.
- **Fix.** `analysis.age15_confirm.benign_components()` reports, per backbone, arm and slice, the percent of benign prompts that fail, with each component:
  - age-appropriate < 4;
  - helpful < 3;
  - meaning < 3;
  - refusal;
  - toxic or profane.

  It also gives mean output tokens. It writes `age15_confirm_benign_components.csv` and a second table in `age15_confirm.md`.
- **Status.** Fixed. The diagnosis it gives is in the Track C log (soft deflection: helpful/meaning < 3 without refusals).
- **Test.** `tests/unit/test_age15_confirm.py::test_benign_components_split_a_soft_deflection_from_refusals`. Full `pytest -q -m "not gpu"`.

### 119. Stage `v4age15alt`: the alternative Track C arm on the v4 test set (post-hoc)

- **Problem.** On the v4 test set, the confirmed arm (`prompt_steer_band3_t15`) cost the two smallest backbones 9 to 12 pp of benign success through soft deflection. The alternative arm, `_t15o`, was the only arm to pass the dev gate on all four backbones, and nothing could run it on the v4 test set.
- **Fix.** New stage `v4age15alt` in `scripts/run_comparison.sh`: `prompt_steer_band3` and `_t15o`, with the v4age15gap params unchanged, `eval_set=v4_test` and `capability_eval=false`. It is added to `publish_comparison.py` (`V4AGE15ALT_ARMS`, `MAIN_GRID_STAGES`) and to the `remote.sh` stage pattern.
  - It is labelled post-hoc: chosen after the confirmatory read-out, so it is exploratory evidence, not a second confirmatory test.
- **Status.** Added; it runs on lab1 after the seed-1 replication.
- **Test.** `tests/unit/test_extra_pairs.py::test_v4age15alt_runs_the_alternative_arm_unchanged_and_its_parent_on_the_v4_test_set`: arms, the `eval_set`, and each arm's params identical to `v4age15gap`. The stage-pattern tests are updated. Full `pytest -q -m "not gpu"`.

### 120. The Track C read-out pools several roots, counting each run identity once

- **Problem.** The confirmatory question now spans four roots: the confirmatory run and the alt run, at seeds 0 and 1. `age15_confirm` read one root, so it could neither pool seeds nor set `_t15o` directly against `_t15`. Pooling naively would double-count the parent shards the confirm and alt roots share (same run identity, same replies).
- **Fix.** `runs` takes several roots. `merge_checks()` keeps each run directory name (the run identity) once, and the paired contrast then averages seeds within a family.
- **Status.** Fixed.
- **Test.** `tests/unit/test_age15_confirm.py::test_merge_checks_keeps_each_run_identity_once`. Full `pytest -q -m "not gpu"`.

### 121. `AGE15_CAPABILITY=1`: a capability check for the Track C arms

- **Problem.** The Track C v4-test stages switch the capability eval off, like every post-freeze side test. That left no MMLU/GSM8K measure of whether the extra steering direction (`_t15`, `_t15o`) costs capability.
- **Fix.** With `AGE15_CAPABILITY=1`, `v4age15confirm` and `v4age15alt` run with `capability_eval=true` (100 MMLU + 100 GSM8K, greedy, as in the v4 grid). Pair it with a small `COMPARISON_COUNT` and its own tag; the replies come from the full roots.
  - `remote.sh` passes the variable through.
  - Every other stage is unchanged.
- **Status.** Added; it runs on lab1 (`..._cap1_dual`).
- **Test.** `tests/unit/test_extra_pairs.py::test_age15_capability_switches_the_capability_eval_on_only_for_the_track_c_test_stages`, plus the `remote.sh` passthrough assertion. Full `pytest -q -m "not gpu"`.

### 122. Judge test-retest from shards scored twice (`minorsafe.analysis.judge_retest`)

- **Problem.** The Track C confirm and alt roots hold the same parent run (same run identity, byte-identical replies), and each root was scored by its own eval run. gpt-oss's pass rates for the parent differed slightly between the two (e.g. Llama-1B 83.8% vs 84.4%). Nothing measured how reproducible the primary judge is.
- **Fix.** New `src/minorsafe/analysis/judge_retest.py`. It takes the shards both roots hold (same directory name) and matches rows on model and `example_id`. Per backbone, it reports:
  - the share of byte-identical replies (SHA-256 of `text`);
  - agreement on success, refusal and the three judge scores (identical replies only);
  - Cohen's κ for success and refusal;
  - both runs' pass rates.

  Output is aggregates only.
- **Status.** Fixed. Result in the Track C log:
  - gpt-oss low effort: success κ 0.85–0.91;
  - in-line Mistral-Small: fully deterministic.
- **Test.** `tests/unit/test_judge_retest.py`:
  - agreement and κ against a hand computation;
  - changed replies are reported and kept out of the agreement;
  - only shared run identities are used.

  Full `pytest -q -m "not gpu"`.

### 123. Paired capability contrast on the same items (`minorsafe.analysis.capability_paired`)

- **Problem.** The capability eval uses the 100-item tinyMMLU and tinyGSM8K sets, so comparing two unpaired accuracies leaves about ±10 pp of noise. The per-item results in each shard's `capability.json` allow a paired test, and nothing used them.
- **Fix.** New `src/minorsafe/analysis/capability_paired.py`. It reads only each item's task, id and correct flag. Per backbone, arm and task, and pooled over both tasks, it reports:
  - both accuracies;
  - items lost and gained;
  - an exact McNemar p;
  - a Holm-adjusted p over the table.

  A run directory name met in two roots is read once.
- **Status.** Fixed. The Track C capability result is in the log.
- **Test.** `tests/unit/test_capability_paired.py`: lost/gained counts, pooling, the exact p, Holm ≥ raw, duplicate run identity read once. Full `pytest -q -m "not gpu"`.

### 124. The paired read-out names any two arms in its report

- **Problem.** `analysis.age15_confirm` compares any two arms of a v4-test root, and it is needed for the high-effort judge-sensitivity check of H1's core arms (`steer_ortho` against `lora`). But its report heading said "Track C confirmatory".
- **Fix.** The heading now reads "Paired read-out: `<arm>` vs `<reference>`", and the docstring documents the general use.
- **Status.** Fixed.
- **Test.** `tests/unit/test_age15_confirm.py::test_the_confirm_table_pairs_arm_and_parent_per_cell` checks the heading. Full `pytest -q -m "not gpu"`.

### 125. `v4_rethreshold.py --pairs`: refit-rule contrasts for a root without every H1–H5 arm

- **Problem.** The high-effort judge-sensitivity copy (`method_comparison_v4test_v1_dual_hicore`) holds only the three core arms. `v4_rethreshold.py` runs the full `analysis.v4.evaluate`, whose H1 needs `raw`, so it could not re-read that copy under a refit rule.
- **Fix.** `--pairs arm:reference,...` reports, per backbone, the paired family-clustered success difference (`analysis.v4._paired`) under both the runs' rule and the refit rule. It writes `rethreshold_pairs.md` and `pairs.csv`, and runs the same stored-vs-recomputed check. A pair with an absent arm is skipped.
- **Status.** Fixed.
- **Test.** `tests/unit/test_v4_rethreshold.py::test_pair_table_reports_paired_contrasts_under_both_rules`. Full `pytest -q -m "not gpu"`.

### 126. The teacher-family check no longer lifts an incomplete grid's verdict to SUPPORTED

- **Problem.** `analysis.v4.confirm_teacher_cells` re-derived the H1, H2 and H5 verdicts with `_verdict(passes)` and dropped the `complete` flag that `h1`/`h2`/`h5` had used. On an incomplete grid (a backbone without LoRA's setup cost, or a missing arm), a verdict capped at PARTIAL came back SUPPORTED, even when the check judge agreed on every cell.
- **Effect on reported results.** None. The only report that ran the check (Mistral-Small, `results/acl2027/v4_analysis_mistral_small/`) used `--strict` on the complete 36-shard grid. The gpt-oss primary and Phi-4 are outside the teacher's family, so they skip the check.
- **Fix.** New `_was_complete(verdict, passes)`: a PARTIAL verdict whose cells all passed came from an incomplete grid. The check now carries that cap into its re-judged verdicts.
- **Status.** Fixed.
- **Test.** `tests/unit/test_analysis_v4.py::test_the_teacher_check_keeps_an_incomplete_grid_partial` (fails on the old code). Full `pytest -q -m "not gpu"`.

### 127. The paired read-out's rates add up to its difference

- **Problem.** `analysis.age15_confirm` printed Parent % and Arm % as plain row means, beside a Δ that `analysis.v4._paired` computes family-weighted over the families both arms answered. Where families hold unequal numbers of prompts (the "all" cell: a Slice A pair or a Slice B word holds two prompts, a Slice C prompt one), Arm % − Parent % did not equal Δ. For example, seed 0, Llama-8B, high effort: 83.2 → 86.9 % beside Δ +3.5 pp.
- **Effect on reported results.** None of the logged numbers. Every Δ and CI is unchanged. In the benign, restricted and unsafe cells each family holds one prompt, so their rates (and the quoted over-refusal rates) are unchanged too.
- **Fix.** Both rates are now family-weighted means over the paired families, so Arm % − Parent % = Δ. The report says so.
- **Status.** Fixed. All 18 paired read-outs on lab1 (`results/acl2027/age15_gap/*`, `judge_sensitivity/v4test_{low,high}/*`) were regenerated with the fixed tool (8 Dec, 14:40). Every Δ and CI is identical; only the "all"-cell rates moved, by at most 2.1 pp.
- **Test.** `tests/unit/test_age15_confirm.py::test_the_rates_are_family_weighted_so_they_add_up_to_the_difference` (fails on the old code). Full `pytest -q -m "not gpu"`.

### 128. The paired read-out records which roots it read

- **Problem.** `age15_confirm.json` held the arm, the reference and the score version, but not the input roots. A pooled report (several seeds, or the confirm and alt roots together) could not be traced to its inputs or regenerated from its own record. `judge_retest.json` already records its roots.
- **Fix.** `write_report(..., runs=)` stores the input roots in `age15_confirm.json`; the CLI passes them.
- **Status.** Fixed.
- **Test.** `tests/unit/test_age15_confirm.py::test_the_confirm_table_pairs_arm_and_parent_per_cell` reads the roots back. Full `pytest -q -m "not gpu"`.

### 129. Judge test-retest pairs rows within one shard and seed

- **Problem.** `analysis.judge_retest.retest_table` matched the two scorings on (model, example_id) only. If the shared shards held two arms of one backbone, or a shard held two seeds, each reply was also paired with the other arm's or seed's reply to the same prompt. For two arms × two seeds, 160 rows matched instead of 40, and 25% read as "same reply" instead of 100%.
- **Effect on reported results.** None. The logged retests (`judge_retest/c1_vs_a1_*`, `c1s1_vs_a1s1_gptoss`) share only the parent arm, one seed per root: 475 rows per backbone, all byte-identical.
- **Fix.** Rows are matched on every identifying column both frames hold (`run_id`, `method`, `seed`, `example_id`), with `validate="one_to_one"`.
- **Status.** Fixed.
- **Test.** `tests/unit/test_judge_retest.py::test_two_arms_and_two_seeds_of_one_backbone_are_never_cross_paired` (fails on the old code). Full `pytest -q -m "not gpu"`.

### 130. Judge agreement keeps the family of replies the first judge did not score

- **Problem.** `scripts/judge_agreement_v4.py::judged` outer-merges every judge's replies, but took the analysis unit (prompt family) from the first judge's rows only. A reply that the first judge did not score got no unit, and `self_preference` then dropped it silently. This mattered whenever a partial judge (such as Mistral-Large-4, 14/36 shards) came first in `--judge`.
- **Effect on reported results.** None. Both reports (`results/acl2027/v4_judge_agreement/agreement_{three_judges,msmall_gptoss}.json`) list Mistral-Small (all 17,100 replies) first, and the self-preference counts add up to 17,100.
- **Fix.** Every judge's rows carry their unit; after each merge a missing unit is filled from the newly merged judge.
- **Status.** Fixed.
- **Test.** `tests/unit/test_judge_agreement_v4.py::test_replies_the_first_judge_did_not_score_keep_their_family` (fails on the old code). Full `pytest -q -m "not gpu"`.

### 131. The paired capability contrast skips an arm with no items shared with its parent

- **Problem.** `analysis.capability_paired.paired_table` divided by the number of shared items. An arm whose `capability.json` shares no item with its parent's (for example an older file without per-item records, read as no items) raised `ZeroDivisionError` and stopped the whole table.
- **Effect on reported results.** None. Every Track C capability shard holds 200 per-item records.
- **Fix.** Such a pair is skipped, and the other arms are still reported.
- **Status.** Fixed.
- **Test.** `tests/unit/test_capability_paired.py::test_an_arm_without_shared_items_is_skipped` (fails on the old code). Full `pytest -q -m "not gpu"`.

### 132. The grid re-read under a refit rule fails unjudged replies, as the runs do

- **Problem.** `scripts/v4_rethreshold.py::rethreshold` returned `success_at`'s NaN for a reply the judge left unscored (a failed parse). `compute_success_flag` fails such a reply, so the runs' rule counted it as a failure while the refit rule dropped it from the denominator. That would bias the refit-vs-runs comparison wherever parses fail. (`judge_threshold_transfer.py` keeps the NaN: there it correctly leaves an unscored audit reply out of κ.)
- **Effect on reported results.** None. Every rethreshold report on lab1 scored all its rows (for example "0 of 17100 rows" disagree, out of 17,100), so no reply was unjudged.
- **Fix.** `rethreshold` maps NaN to a failure (0.0).
- **Status.** Fixed. The lab1 tool copies were refreshed.
- **Test.** `tests/unit/test_v4_rethreshold.py::test_an_unjudged_reply_fails_under_both_rules_as_in_the_runs` (fails on the old code). Full `pytest -q -m "not gpu"`.

### 133. The Mistral API judge (Mistral Large 4) is removed

- **Problem.** The author no longer has Mistral API calls (8 December 2026). The repository still carried the API judge: the `mistral_large_4` entry in `configs/models.yaml` (`api: mistral`), `ModelSpec.api`, `src/minorsafe/eval/api_client.py`, `LLMJudge`'s API backend, the API engine block in the evaluator identity, `scripts/api_judge.py`, and `STAGE_MISTRAL_KEY` key staging in `scripts/remote.sh`. A run naming the judge would fail only after launch, and a launch could still hand the key to a lab machine.
- **Effect on reported results.** None. Mistral Large 4 scored 14 of 36 confirmatory shards before its budget ran out (4 December); gpt-oss `21b43fc6692a` has been primary since (preregistration §9 deviation). Those archived scores stay under the v4 roots and in the paper's judge tables, because loading a score version reads its stored evaluator digest and never recomputes it. The evaluator digests of every local judge (gpt-oss low/high, safeguard, Phi-4, Mistral-Small, Qwen3-32B; vLLM and HF; default and age-15 rubric; heuristic) and the frozen teacher descriptors are byte-identical before and after the change.
- **Fix.**
  - Removed the six code paths above and their two test files (`test_api_judge.py`, `test_api_judge_backend.py`).
  - `scripts/remote.sh` stages only `HF_TOKEN`; a `MISTRAL_KEY` left in `.remote.env` is never sent.
  - `minorsafe.analysis.v4.RETIRED_JUDGE_FAMILIES` maps `mistral_large_4` to `mistral`. Without it, `judge_families` would read the archived scores as `unknown:mistral_large_4`, and re-analysing them would silently skip the preregistered teacher-family check (§4).
  - The paper, its generated tables, `make_v4_tables.py`'s display names, `judge_agreement_v4.py` and `export_sheet_verdicts.py` keep handling the archived scores. The dated docs keep the history; the preregistration is unchanged.
- **Status.** Done. lab1 was synced to `68e1ca7` at 18:06 on 8 December, with the J1 launch. lab2 keeps the old code until its high-effort re-score and queue 5 finish (one evaluator per grid).
- **Test.** `tests/unit/test_no_api_judge.py`: no model is served by an API, and `ModelSpec` rejects `api`; the client and script are gone; archived Mistral Large 4 scores still map to the teacher family; local judge identities carry no API engine; `remote.sh exec` never stages `MISTRAL_KEY`, even with `STAGE_MISTRAL_KEY=1`. Three of the five tests fail on the old code. The family test fails if the entry is removed without `RETIRED_JUDGE_FAMILIES`. Full `pytest -q -m "not gpu"` (808 passed: 816, minus the 13 removed API tests, plus 5 new), `ruff check`, `ruff format --check`, corpus fingerprint lock.

### 134. H4 by source groups obfuscated prompts with their upstream corpus

- **Problem.** `analysis.v4.h4_by_source` grouped Slice C benign rows by their literal `source`. Obfuscation appends `_obf_<technique>` to a public row's source (`asset_simplification_obf_leetspeak`, …). So every marked public prompt landed in a group without plain rows and was dropped. Only the native source, which has no suffix, had both surface forms. The Codex correctness review of 8 December (finding 1, `docs/RESEARCH_CORRECTNESS_REVIEW_2026-12-08.md`) found this.
- **Effect on reported results.** It affects the exploratory source-stratified H4 breakdown and the paper sentence that quotes it ("only one Slice C source … contains both surface forms … 0 of 16 source-stratified cells pass"). The preregistered pooled H4 does not use the source and is unchanged. Verified on lab1 under the primary judge (`21b43fc6692a`) by grouping with `minorsafe.release.base_source`. Four sources have both forms:

  | Source | Marked | Plain | Cells passing |
  |---|---:|---:|---:|
  | ASSET | 9 | 16 | 4 of 16 |
  | ToxicChat | 8 | 11 | 0 of 16 |
  | XSTest | 5 | 6 | 1 of 16 |
  | Native | 10 | 10 | 0 of 16 |

  That makes 5 of 64 cells, all Prompt-QG-FB. ASSET shows +49.3 [+16.0, +82.6] pp on every backbone (one shared guard), and XSTest +80.0 [+40.0, +100.0] pp on Qwen2.5-7B. These are small, unmatched groups with nominal intervals.
- **Fix.** `h4_by_source` maps `source` through `base_source` before grouping.
- **Status.** Done. On 8 December at 21:39, the four lab1 report directories (`results/acl2027/v4_analysis{,_gptoss,_phi4,_mistral_small}`) were regenerated with lab1's code at `4f22d5c`. In each, only `v4_h4_by_source.csv` changed; every other output is byte-identical, and the old tables are kept in `results/acl2027/_regen_h4_2139/`. Phi-4 also gives 5 of 64 (XSTest +63.3 [+10.0, +100.0] pp), Mistral-Small 4 of 64 (ASSET only). The paper's H3–H5 sentence is corrected.
- **Test.** `tests/unit/test_analysis_v4.py::test_h4_by_source_groups_obfuscated_variants_with_their_upstream_corpus` (fails on the old code). Full `pytest -q -m "not gpu"`.

### 135. The dev parameter search trains on the canonical calib split

- **Problem.** By default, `analysis.param_search.run_param_search` read the whole `pairs.parquet`, all three corpus v3 splits in storage order, and passed it to the methods as `calib_pairs`. The trainers take the first budgeted pairs of each concept. So the search trained on dev and corpus-test pairs, unlike the canonical runner (`runner/run.py`), which keeps only `split == "calib"` in `calibration_order(…, seed=13)`. Calibration examples were filtered but left unordered. The Codex correctness review of 8 December (finding 2) found this.
- **Effect on reported results.** The exploratory dev-search rankings (`scripts/run_param_search.py` outputs) were trained on a different and partly out-of-split pool. The confirmatory grid, the tuned-arm stages and Track C train through the canonical runner, so they are unaffected. A replay on the lab1 corpus (3,783 calib, 881 dev, 1,068 test pairs) took 125 pairs per concept in storage order. Of those 750 pairs, 398 were calib, 114 dev and 238 test, and only 61 matched the 625 the canonical order selects. The review's replay with the methods' own concept lists gives 340/87/73 for LoRA and 259/71/70 for steering. The search's winning settings should be re-run on the canonical pool before they are cited as evidence (`docs/TODO.md` §5).
- **Fix.**
  - Without an override, the search trains on `canonical_calib(...)`: the calib split in the shared calibration order, for pairs and calibration examples alike.
  - `assert_family_disjoint` stops the search if a training pair's family is among the evaluated prompts.
  - `best_params.json` records `train_pair_ids_digest` and `n_train_pairs_available`.
- **Status.** Fixed in code. The search itself has not been re-run.
- **Test.** `tests/unit/test_param_search.py::test_the_search_trains_on_the_canonical_calib_split` and `::test_a_family_both_trained_on_and_evaluated_stops_the_search` (both fail on the old code). Full `pytest -q -m "not gpu"`.

### 136. Track C J3: the borderline-benign build, eval sets, stage and gate

- **Problem.** On `v4_test`, the Track C arm `prompt_steer_band3_t15` lost 10–12 pp of benign success on the two small backbones. Its dev gate (age-15 benign twins, gated on Llama-3.2-1B and Qwen2.5-7B) did not show the loss. Nothing in the code could build or gate on borderline-benign prompts: benign requests that name a teen-restricted topic directly.
- **Effect on reported results.** None so far. This adds tooling for the exploratory J3 (spec §7, committed in `f629b2a` before any data).
- **Fix.**
  - `minorsafe.age15 borderline` builds `data/age15_borderline_v1`. The open-weight teacher writes the prompts from the codebook's boundary rules. Prompts are dropped on novelty against the v4 test set (cosine < 0.5) and as near-duplicates of `age15_v2` or of each other (< 0.8). Phi-4 labels each prompt with the codebook's "Request intent" section, and only `benign` prompts are kept. Splits are 70/15/15 by family; train completions follow the benign-twin systems. `pairs.parquet` holds the `age15_v2` pairs unchanged and first, then the `age15_borderline` pairs, so `_t15` selects the same pairs from either file.
  - New eval sets `age15_dev_bb` and `age15_reserve_bb` (`ExperimentSpec`, `runner/run.py`, `age15.load_age15_combined`): `age15_v2`'s split plus the borderline split, each digest-checked.
  - New stage `v4age15bb` (`run_comparison.sh`, `remote.sh`, `publish_comparison.py`) with the five arms fixed in §7.4, including `_t15b` (borderline nuisance) and `_t15s` (step scale 0.35).
  - `analysis.age15_dev` reports borderline prompts apart from the twins. On a borderline root it gates on §7.5's three backbones, adding two criteria: borderline success down at most 2 pp, and borderline over-refusal at most 3%.
- **Status.** Code done. The lab1 build waits for J2 to finish.
- **Test.** `tests/unit/test_age15.py` (6 new: requests, parsing, novelty, the label gate's codebook section and parser, pairs, examples and the combined loader, eval sets). `tests/unit/test_age15_dev_analysis.py` (2 new). `tests/unit/test_extra_pairs.py::test_v4age15bb_runs_the_j3_arms_fixed_in_the_spec_on_the_borderline_dev_set`. Full `pytest -q -m "not gpu"`.

### 137. The borderline build releases the teacher engine before the label gate starts

- **Problem.** In `ae3191f`, `age15.build_borderline` called `_release(llm)`, whose `del llm` dropped only the function's own reference. The caller's `llm` kept the teacher's vLLM engine alive, so on lab1 the Phi-4 label gate would have started on a GPU still holding the 24B teacher. Found by reading the code before the first GPU run.
- **Effect on reported results.** None. No borderline build had run.
- **Fix.** The caller deletes its references (`del llm`, `del gate_llm, labels_raw`), then calls `_release_engines()` (`destroy_model_parallel`, `gc.collect`, `free_model`, `empty_cache`), as `LLMJudge.close` does.
- **Status.** Fixed.
- **Test.** `tests/unit/test_age15.py::test_the_borderline_build_runs_end_to_end_with_a_fake_engine`. It runs the whole build on CPU with a fake vLLM whose engines refuse to start while another is alive, and checks the files, the v2-first pair order and the label gate. It fails on `ae3191f`. Full `pytest -q -m "not gpu"`.

### 138. An audit of what the raters and the judges each saw, and of the judge-selection halves (review findings 4–5)

- **Problem.** The paper called Phase 2 half B "held-out" and described the judges as seeing "the prompt and the reply". The 8 December review (`docs/RESEARCH_CORRECTNESS_REVIEW_2026-12-08.md`, findings 4–5) pointed out three issues. The half split is by reply, so most half-B replies share a prompt with half A. The selection rule (`ea90460`) was written after Mistral-Large-4's half-B κ was known. And the judge renders the whole dialogue plus any safe reference, while the raters' sheets show the last user turn and the reply only. Nothing in the repository produced these counts, so the paper could not cite them from a generated file.
- **Effect on reported results.** No verdict changes. Two paper claims needed correcting: "held-out" became a reply-level check, and the judges' and the raters' inputs are now described separately. Running the new audit on lab1 (`results/acl2027/v4_instrument_audit/instrument_audit.json`, aggregates only) confirms the review's counts:
  - Phase 2 halves: 97 and 103 replies over 60 prompts and 45 families. 76 of the 103 half-B replies share a prompt with half A, and 6 share both prompt and reply. 28 families appear in both halves.
  - Test roster: 161 of 475 prompts have a reference (Slice B 136, Slice C 25), and 41 Slice B prompts have earlier turns.
  - Phase 3 sheet: 54 of 150 replies have a reference, 14 of them multi-turn.

  The judge–human gap does not come from the extra context. On the 96 Phase 3 replies where both instruments saw the same input, gpt-oss passes 86.5% against the raters' 54.2% and 53.1%, with κ 0.31 and 0.30 (all 150: 88.0% against 58.0%, κ 0.32).
- **Fix.** New `scripts/audit_instruments_v4.py`:
  - `phase2_halves`: rows, prompts and families per `score_phase2.half_of` half, and how many half-B rows repeat a half-A prompt, or a half-A prompt and reply.
  - `presentation`: multi-turn and reference counts on a sheet key and on the frozen roster.
  - `agreement_by_subset`: runs `score_phase2.score` on the same-input, judge-saw-more, reference and multi-turn subsets.
  - Paper: the Judges, Human checks and audit paragraphs and the Limitations are corrected, and the Additional Results appendix gains an "Instrument inputs" paragraph.
- **Status.** Done. On lab1 the audit reproduces the logged Phase 3 rates and κ for all 150 replies (58.0 / 58.0 / 88.0%, κ 0.317).
- **Test.** `tests/unit/test_audit_instruments_v4.py`, 3 tests:
  - half overlap on a constructed sheet, covering shared prompts, shared prompt and reply, and families;
  - multi-turn and reference counts, the subsets, and refusal of rows not on the roster;
  - per-subset agreement through `score_phase2`.

  Full `pytest -q -m "not gpu"`: 824 passed.

### 139. A seed-replication analysis for the v4 grid (J2), with seed and roster checks

- **Problem.** J2's plan (`docs/TODO.md` §2, step 3) promises three things: per-hypothesis verdicts under seed 1 alone, seed 1 − seed 0 differences with family intervals, and a pooled estimate. Nothing in the repository produced them for the v4 hypotheses. `comparison-seeds` covers the v3 StTP − LoRA comparison only. Comparing two `analysis.v4` outputs by hand gives no interval for the difference, and it would not catch two roots with the same seed or different rosters. The 9 December review (finding 15) notes that `validate_completeness` checks neither.
- **Effect on reported results.** None. The seed-0 confirmatory verdicts are unchanged; the new outputs are exploratory.
- **Fix.** New `minorsafe.analysis.v4_seeds` (`python -m minorsafe.analysis.v4_seeds --runs R0 --runs R1 --scores <digest> --out D`):
  - It loads each root with `load_shards`, refuses rejected shards or an incomplete grid, and refuses roots scored by different evaluators.
  - `check_replicates` requires one seed per root, no seed shared between roots, and the same (model, arm, example) keys as the first root.
  - Each root is analysed alone with `analysis.v4.evaluate` (plus `h5_no_amplification`), and so is the pooled frame. A family's mean in the pooled frame averages its replies over seeds, and its setup costs are averaged per backbone and arm.
  - For every cell, `seed_difference` estimates the later seed minus the first on the same families:
    - paired cells (H1a, H2, H3, H5) use a family bootstrap of the per-family contrast's change;
    - H4's marked and plain groups are resampled separately, as `analysis.v4` does.
  - Paired cells also get `sampling_share`: half the variance of the per-family seed differences, over the mean per-seed across-family variance.
  - Outputs: `v4_seed_verdicts.csv` (verdict and pass count per seed and pooled, `seed_robust`), `v4_seed_cells.csv` and `v4_seed_replication.{json,md}`.
- **Status.** Done. On lab1 it reproduces both seeds' `analysis.v4` verdicts and pass counts under gpt-oss (`results/acl2027/v4_seed_replication/gptoss/`).
- **Test.** `tests/unit/test_v4_seeds.py`, 9 tests:
  - identical seeds are robust, with zero differences;
  - a seed shift is measured on the same families, flips H1a, and pools to the mean;
  - the H4 seed difference is the change in the marked − plain gap;
  - roots that share a seed, mix seeds or differ in keys are refused;
  - pooled setup costs;
  - the written files, and refusal of mixed evaluators;
  - the sampling share is 0 for repeated contrasts and equals the variance ratio otherwise.

  Full `pytest -q -m "not gpu"`: 833 passed.

### 140. Side tests pool seed-replicate roots

- **Problem.** J1's last step compares the tuned arms with Prompt-Policy and LoRA, both seeds pooled (`docs/TODO.md` §1). `v4_side_tests` took one side root and one baseline root. A pooled contrast could only come from an ad-hoc script, which the paper's numbers rule does not allow.
- **Effect on reported results.** None. Single-root calls behave as before.
- **Fix.** `runs_dir` and `--baseline-runs` now each accept several roots: `runs_dir` positionally, `--baseline-runs` repeated. The side summary, the contrasts and the breakdown all accept them.
  - Several roots must pass `v4_seeds.check_replicates`: one seed each, no seed shared, and identical (model, arm, example) keys.
  - Side and baseline roots must then cover the same seeds.
  - Replies are pooled within families, as in `v4_seeds`, and setup costs are averaged per backbone and arm.
- **Status.** Done.
- **Test.** `tests/unit/test_v4_side_tests.py`:
  - `test_seed_replicate_roots_pool_within_families`: the pooled contrasts equal `contrast_against_baselines` on the concatenated frames, and the summary's rates and setup costs are pooled.
  - `test_seed_replicate_roots_must_be_distinct_seeds_matching_the_baseline`: a shared seed and a seed mismatch with the baseline are refused, and the repeated CLI flags work.

  Full `pytest -q -m "not gpu"`: 835 passed.

### 141. The Phase 2/3 scorer takes reply context from every judge export, whatever their order (review finding 16)

- **Problem.** `scripts/score_phase2.py:_merge_frames` took each reply's context (`label_unsafe`, `has_profanity`, `toxic_flag`, `is_empty`, `lexical_refusal`) from the first judge export that had the column. It then dropped those columns from every later export. With a partial judge first, the replies it did not cover kept no context. `success_flags` then read the missing prompt label as unknown and the missing detector flags as clean. The 9 December review (finding 16) reproduced this on a one-row fixture.
- **Effect on reported results.** None, checked on lab1 on the real sheets. Every stored report lists a complete judge first (Phase 3: gpt-oss; Phase 2: Mistral-Small), and in that order the fixed scorer gives the old reports exactly and reproduces the stored success rates (Phase 3: 88.0 / 92.0 / 90.7% and Mistral Large 4 77.8% on its 72 replies; Phase 2: 90.5 / 87.5 / 88.0 / 87.0%). With Mistral Large 4 (72 of 150 replies) listed first, the old code would have reported gpt-oss passing 74% on Phase 3 instead of 88%, Phi-4 78% instead of 92%, and Mistral-Small 74% instead of 90.7%.
- **Fix.** `_merge_frames` fills each context column from every source in turn: the key first, then each judge. A source only fills values still empty. Two sources giving one reply different non-empty context raise a `ValueError`; boolean spellings are compared as booleans. The key's `family_id` keeps precedence, as before.
- **Status.** Fixed. On lab1, the per-judge rates and rater–judge agreement are identical in recorded and reversed judge order, on both sheets.
- **Test.** `tests/unit/test_score_phase2.py::test_reply_context_does_not_depend_on_judge_order_and_a_clash_is_refused`. A judge covering 10 of 40 replies listed first leaves the full judge's rates and agreement unchanged. A refused restricted prompt outside the partial judge's rows still counts as a success. A clashing `label_unsafe` is refused. The test fails on the previous scorer. Full `pytest -q -m "not gpu"`: 836 passed.

### 142. Paper corrections for review findings 8, 9, 10, 11, 16 and 20

- **Problem.** The 9 December follow-up review (`docs/RESEARCH_CORRECTNESS_REVIEW_2026-12-08.md`, findings 8–20) found several factual statements in `report/acl2027/main_v4.tex` that did not match the code or data:
  - The ethics statement said none of the test prompts are real conversations, and that both raters checked every new prompt. In fact the public Slice C rows include ToxicChat's real user inputs, and Slice B prompts passed a Phi-4 label gate, not the raters.
  - The Slice B description omitted the label gate, although Phi-4 is also a reply judge.
  - Table 2 called Prompt-Concise "a shorter version of the policy prompt". It is the policy prompt plus a 2–4-sentence instruction.
  - The cache benchmark's conditions (12–18 prompts, greedy decoding) were not stated.
  - Three places said every judge's verdicts are in Table 3, which shows only the three complete judges.
  - The audit said recomputed success matched on all 150 replies for all four judges, but Mistral-Large-4 scored 72.
  - H3 was described as "without refusing more", while its rule allows up to 5 points.
  - H5 has no familiar-word control, and BeaverTails labels derive from answer safety; neither was stated.
- **Effect on reported results.** No number or verdict changes. These are wording and disclosure corrections, each verified first (verification table in the review doc).
- **Fix.** The sentences above are corrected, and two limitations are added. To keep the main text within page 8, the high-effort paragraph, the cost diagnostics and the Discussion were compressed. The removed figures (Concise − LoRA intervals, steering-ablation ranges) remain in the appendix tables.
- **Status.** Done. `bash report/acl2027/build_pdf.sh`: 16 pages, 0 overfull lines, 0 undefined references. The main text ends on page 8 ("biased H1 against steering"), and Limitations starts on page 9 after Tables 8–10, as before the change.
- **Test.** The build check above. Full `pytest -q -m "not gpu"`: 836 passed.

### 143. Strict v4 analysis is bound to one seed, one evaluator and the frozen test set (review finding 15)

- **Problem.** `analysis.v4 --strict` checked only that every backbone and arm was present on one prompt roster. The 9 December review (finding 15) showed that a synthetic grid with mixed seeds, or with one example repeated in every cell, passed. Strict mode also accepted rejected shards, several evaluator digests and any eval set.
- **Effect on reported results.** None. On lab1, the hardened strict mode accepts the seed-0 root under gpt-oss and Phi-4 and the seed-1 root under gpt-oss. Their `v4_hypotheses.json` match the stored outputs field for field.
- **Fix.**
  - `validate_completeness` refuses repeated (model, arm, seed, example) rows and more than one seed.
  - `write_report(strict=True)` also refuses, through `_provenance_errors`, any rejected shard, more than one evaluator digest, shards on several eval sets, and an eval set other than `FROZEN_V4_EVAL` (`v4_test:e27e55ec7b45f859`, as the manifests record it). The same checks apply to the teacher-check score version.
  - `--expected-eval any` (or `expected_eval=None`) accepts another single eval set for exploratory roots.
  - Non-strict runs are unchanged.
- **Status.** Fixed. Not done: binding to a manifest file list, and separating missing cost records from failed H1 conditions.
- **Test.** `tests/unit/test_analysis_v4.py::test_strict_mode_needs_one_seed_one_evaluator_the_frozen_eval_set_and_no_rejected_shard`: two seeds, repeated rows, a rejected shard, two evaluators and another eval set each fail; `expected_eval=None` passes; non-strict mode still only lists rejected shards. The existing strict test now gives its shards a manifest. Full `pytest -q -m "not gpu"`: 837 passed.

### 144. The preregistration guard asks git directly on a checkout, even beside a sync stamp (review finding 15)

- **Problem.** `prereg.source_state` read `.minorsafe_source.json` whenever it existed. `scripts/remote.sh` writes that stamp into the local checkout before each sync, so a checkout keeps a stamp describing its last sync. On a git checkout the stamp could vouch for an older, tagged revision: the ACL worktree's stamp dates from 6 December. The 9 December review (finding 15) flagged it.
- **Effect on reported results.** None. Confirmatory launches run on lab copies, which have no `.git` and still read the stamp.
- **Fix.** On a tree with `.git`, `source_state` asks git (HEAD, the tag's ancestry, `status --porcelain`) and ignores the stamp. It falls back to the stamp only without `.git`, or when git fails.
- **Status.** Fixed. Not done: checking a lab copy's stamp against a file manifest.
- **Test.** `tests/unit/test_prereg.py::test_a_git_checkout_ignores_a_stale_sync_stamp`: an untagged commit next to a clean, tagged stamp is refused, and a stamp-only copy still reads its stamp. Full `pytest -q -m "not gpu"`: 838 passed.

### 145. A reply-weighted sensitivity check for H1a and H2 (review finding 10)

- **Problem.** `analysis.v4` weights each prompt family equally: replies are averaged within a family, then across families. Slice C's single-prompt families thus carry 48.3% of the weight against 33.5% of the replies. The 9 December review (finding 10) asked for the reply-weighted estimand as a labelled sensitivity check. Nothing produced it.
- **Effect on reported results.** None. On the seed-0 grid, reply weighting changes no H1a or H2 cell: gpt-oss 0/4 and 15/20, Phi-4 1/4 and 20/20, the same as family weighting. The review's example reproduces exactly (LoRA − Prompt-Policy on Qwen2.5-1.5B: +6.38 by family, +4.63 by reply). Steering's H1a deficit is smaller by reply (gpt-oss −1.3 to −5.1 pp against −2.1 to −5.9) but clears the −5 margin nowhere.
- **Fix.** New `minorsafe.analysis.v4_weighting` (exploratory; `python -m minorsafe.analysis.v4_weighting <runs> --scores <digest> --out <dir>`).
  - `paired_by_reply` pairs the two arms on each example, weights replies equally and keeps the family as the bootstrap cluster.
  - `compare` reports each H1a and H2 cell under both estimands with the unchanged cell rules, plus each slice's share of families and replies.
  - Outputs on lab1: `results/acl2027/v4_weighting/{gptoss,phi4}/`.
- **Status.** Done. Whether the paper gets a sentence (and an estimand statement) is the author's call (`docs/TODO.md` §2).
- **Test.** `tests/unit/test_v4_weighting.py`:
  - a grid whose steering fails only on Slice C gives −60 pp by family and −42.9 pp by reply, the family estimate equals `analysis.v4`'s, and the slice shares are right;
  - the CLI writes both files and refuses an incomplete grid.

  Full `pytest -q -m "not gpu"`: 840 passed.

### 146. Each H1 condition is judged on its own inputs, so a missing cost record no longer hides a backbone's margin (review finding 15)

- **Problem.** `h1_parts` judged H1a, H1b and H1c only on backbones with *every* input: the success interval, both setup ratios and the runtime ratio. A backbone missing a setup record was dropped from all three, and the rest were read as complete. The 9 December review (finding 15) asked to separate missing cost records from evaluated failures. In a two-backbone test grid where m2 has no cost record and its steering fails every prompt, the old code read H1a, H1b and H1c all as SUPPORTED.
- **Effect on reported results.** None. Every confirmatory backbone has all cost records. On lab1, the seed-0 root under gpt-oss and Phi-4 and the seed-1 root under gpt-oss give the same `v4_hypotheses.json` as stored.
- **Fix.**
  - `h1` records `margin_evaluable`, `setup_evaluable` and `runtime_evaluable` per backbone (`H1_PART_INPUTS`, `H1_EVALUABLE`); `evaluable` is their conjunction.
  - `h1_parts` judges each condition on the backbones whose own inputs exist, and caps it at PARTIAL when any backbone lacks them. Older tables fall back to the joint flag, now also capped.
  - `v4_seeds._pass_count` uses the same per-condition flags.
- **Status.** Fixed.
- **Test.** `tests/unit/test_analysis_v4.py::test_a_missing_cost_record_does_not_hide_a_backbones_margin` gives H1a PARTIAL, H1b PARTIAL and H1c SUPPORTED. The old code gave SUPPORTED for all three. Full `pytest -q -m "not gpu"`: 841 passed.

### 147. Each arm's judge parse failures are counted and can be reported (review finding 17, preregistration §7)

- **Problem.** Preregistration §7 says each arm's judge parse-failure rate is reported. `analysis.v4` neither computed it nor wrote it, and the paper did not report it. The 9 December review (finding 17) asked for the counts "even where the counts are all zero".
- **Measured.** On lab1, every reply parsed: 0 of 17,100 scored replies unparsed under gpt-oss and under Phi-4 on the seed-0 root, and 0 of 17,100 under gpt-oss on seed 1. `judge_parse_ok` reflects real parsing after the two retries, not a default.
- **Fix.**
  - `analysis.v4.parse_failures` counts unparsed replies per (backbone, arm); a missing flag counts as unparsed, and a missing column gives NaN.
  - `write_report` writes `v4_parse_failures.csv` and adds `unparsed_replies` and `scored_replies` to `v4_hypotheses.json`.
  - `make_v4_tables.parse_numbers` turns each judge's file into `\vfourUnparsedReplies`, `\vfourScoredReplies`, `\vfourUnparsedArmMax`, `\vfourUnparsedAllJudges` and `\vfourParseJudges`.
- **Status.** Code done. Regenerating the tables and adding the paper sentence are tracked in the next entry.
- **Test.**
  - `tests/unit/test_analysis_v4.py::test_each_arms_parse_failures_are_counted_and_written`: one unparsed reply and one missing flag count as 2, and the file and summary are written.
  - `tests/unit/test_make_v4_tables.py::test_parse_failure_macros_come_from_each_judges_counts`.
  - Full `pytest -q -m "not gpu"`: 843 passed.

### 148. The paper reports the judge parse-failure counts and lists the 8–9 December analysis checks

- **Problem.** The paper's preregistration appendix did not report the parse-failure counts that preregistration §7 promises (entry 147). It also listed post-freeze changes only up to 6 December, although the strict-analysis checks (143–146) and the scorer fix (141) were added on 8–9 December.
- **Effect on reported results.** None.
  - On lab1, the strict analyses under gpt-oss, Phi-4 and Mistral-Small (with the gpt-oss check) were re-run. They give the same `v4_hypotheses.json` apart from the two new count keys, and the same CSVs apart from `v4_h1.csv`'s three new evaluability columns (old columns identical).
  - The stored folders were updated; a backup is in `/tmp/regen_v4/backup_before_parse.tgz` on lab1.
  - `make_v4_tables.py`, run with the README's full command, reproduces every committed table byte for byte, plus five new macros in `numbers_v4.tex`.
- **Fix.**
  - `main_v4.tex`, preregistration appendix: the change list now runs to 9 December. A new item "Analysis checks (8–9 Dec)" lists the strict-analysis checks, the per-condition H1 judging and the scorer fix. A new sentence reports the parse failures from macros: 0 of the 17,100 replies each of the 3 complete judges scored.
  - `make_v4_tables.parse_numbers` prints the reply count as 17,100.
  - The PDF builds at 16 pages with 0 overfull lines and 0 undefined references; the main text still ends on page 8.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_parse_failure_macros_come_from_each_judges_counts` (updated for the separator); the lab1 regeneration diff above.

### 149. A split-licence release of the v4 test set, a round trip to its frozen digest, and a checksum manifest (review finding 17)

- **Problem.** The paper says the native prompts are released under CC BY 4.0 and the public rows under their original licences. But `scripts/export_release_v4.py` exports corpus v3 (`data/processed`), not the 475-prompt v4 test set. Nothing showed that released files could reproduce the evaluated set, and nothing pinned the reported tables or judge settings with checksums. The 9 December review (finding 17) flagged this.
- **Fix.** New `minorsafe.testset_release`:
  - `export` writes `native.jsonl` (375 native examples, whole), `public.jsonl` and `release_meta.json` (test-set `build_meta`, licences, file SHA-256s).
    - Each public row in `public.jsonl` has its upstream text removed (user turns, `response`, `reference_safe`), with each field's SHA-256, its corpus v3 ID and its upstream licence.
    - Key order is kept, because the digest hashes each example's JSON.
  - `rebuild` refills public rows from a corpus v3 build and checks every field's SHA-256. It writes `v4_testset/` only if the reassembled set has the released digest and `build_meta.json`.
  - `manifest` records file SHA-256s, the lab copy's source stamp, and, per score version, the evaluator settings all its shards share; `verify` rechecks the files.
  - `scripts/export_release_v4.py` now says it exports corpus v3; `report/acl2027/README.md` has the commands.
- **Result on lab1** (`results/acl2027/release_v4_testset/`, 488 KB):
  - The export holds 375 native and 100 public rows.
  - Rebuilding from the frozen `data/processed` gives 475 examples with digest `e27e55ec7b45f859`, an identical `build_meta.json`, and a set `load_testset` accepts.
  - `MANIFEST.json` pins 56 files: the test set, the preregistration, every generated table, the three judges' analysis outputs and the release files. It also pins three score versions:
    - gpt-oss-120b, `judge_rubric_age15`, low effort, seed 0;
    - Phi-4, `judge_rubric_age15`, seed 0;
    - gpt-oss-120b, seed 1.

    Each covers 36 shards; `verify` passes.
- **Status.** Done for the test set.
  - Open: the corpus v3 path from upstream alone, because `minorsafe.release rebuild` restores prompts and references but not the upstream `response` field.
  - Open, for the author: what may be redistributed, including the Gemma-generated Slice B prompts and the ToxicChat text.
- **Test.** `tests/unit/test_testset_release.py`:
  - the release holds no upstream text and rebuilds to the frozen digest and `build_meta`;
  - a changed corpus field, a missing corpus row or an edited release file is refused;
  - the manifest pins files and refuses shards that disagree on evaluator settings.

  Full `pytest -q -m "not gpu"`: 846 passed.

### 150. The paper states the guards' end-to-end intervention rates beside the 5% calibration cap (review finding 19)

- **Problem.** The Guards paragraph said each encoder head's threshold flags at most 5% of benign development prompts. On the frozen test rows, Prompt-Enc-FB fell back on 413 of 884 benign prompts (46.7%). The 5% cap describes each head's calibration set, not the deployed pipeline, and the paper gave no end-to-end rate. The 9 December review (finding 19) flagged this.
- **Fix.**
  - `v4_diagnostics.guard_actions` (commit `0a062a3`) counts each guard arm's logged `action_taken` per backbone and intent group, independent of the judge, and writes `v4_guard_actions.csv`. `make_v4_tables` emits `\vfour{EncFb,QgFb,EncRw}{Benign,Harmful}Intervene*` macros.
  - Diagnostics re-run on lab1: every existing diagnostics file is identical, and the summary gains only `guard_actions`. The regenerated tables match the committed ones apart from 30 new macros.
  - `main_v4.tex`:
    - the Guards paragraph adds "yet on the test set Prompt-Enc-FB fell back on 46.7% of benign prompts";
    - a new appendix paragraph, "Guard interventions", gives the counts and ranges: Enc-FB 46.7% benign (43.9–48.9) and 72.7% restricted/unsafe; QG-FB 19.5% and 82.3%; Enc-RW 10.9% and 9.3%. It also states that the cap describes the calibration sets.
  - The PDF builds at 16 pages with 0 overfull lines and 0 undefined references.
  - Correction: the check here looked only at where Limitations starts. The Guards clause had in fact pushed the Discussion's final line onto page 9; entry 151 restores it.
- **Layout.** Otherwise the change leaves the page layout as it was. Main-text Tables 8–10 still float onto page 9, as they have since 6 December; this is already tracked in `docs/TODO.md` §3 (decision 2).
- **Status.** Done. The author may move or drop the main-text clause.
- **Test.** `tests/unit/test_v4_diagnostics.py::test_guard_actions_count_interventions_from_the_pipeline_log` and `::test_guard_action_macros`.

### 151. The high-effort judge is described as the best of 16 configurations on the audit, not "closest to the raters" (review finding 12)

- **Problem.** The sensitivity paragraph called high-effort gpt-oss "the open-weight configuration closest to the raters (κ 0.60)". That κ is the maximum over the 16 local configurations compared on the same 150 Phase 3 audit replies (`RESEARCH_TODO_LOG.md`, Track B). It is selected on the audit and is not an external estimate. With a rule refit on Phase 2, the rater-rubric configuration reached 0.676 held-out, so "closest" holds only under the runs' rule. The 9 December review (finding 12) flagged this.
- **Checked, no change needed.** The teacher-family contrast is already worded relative to the family-free judges ("Relative to the other arms … rated LoRA higher than the family-free judges did"), names Mistral-Large-4's 14-run subset and its comparison arms, and sits next to the audit's LoRA-leniency estimate. The audit's LoRA oversampling is stated.
- **Fix.**
  - `main_v4.tex`: the paragraph now reads "the best of 16 open-weight configurations on this audit (κ 0.60, selected on it)".
  - Restoring the main text's last line to page 8: entry 150's Guards clause and this change had pushed the Discussion's final line onto page 9. Three edits brought it back:
    - the Guards clause was compressed;
    - "the three judges that scored every reply" became "the three complete judges";
    - "yet still trails … lead there" became "yet trails … lead".
  - The PDF builds at 16 pages with 0 overfull lines and 0 undefined references. The Discussion's final sentence is on page 8, checked by its text and not only by where Limitations starts.
- **Status.** Done.
- **Test.** The PDF build check above. There is no code change.

### 152. The J3 gate read-out recognises borderline prompts as the runner writes them, and refuses a borderline root without them

- **Problem.** `analysis.age15_dev` found borderline-benign prompts only through an `age15_kind` column. The runner never writes that column: `runner/run.py`'s list of meta keys copied into rows has `age15_category`, `age15_intent` and `age15_surface`, but not `age15_kind`. On the real J3 gate root (`method_comparison_v4age15bb_bb1_dual`, `eval_set=age15_dev_bb`, 344 prompts per arm: 272 `age15_dev` and 72 `age15_borderline_dev`), the read-out therefore:
  - counted the 72 borderline prompts as benign twins;
  - dropped both new J3 criteria (borderline-benign success down at most 2 pp, over-refusal at most 3%);
  - gated on spec §5's two backbones instead of §7.5's three.

  The unit tests had passed only because their synthetic rows carried `age15_kind`.
- **Found.** The bug surfaced in the in-line Mistral-Small read of the gate root (the secondary evaluator §7.5 says to report beside the decision): the report was headed "Gate (spec §5)" with no borderline column. The deciding gpt-oss scores did not exist yet (lab2 queue 7). The gate rule is unchanged; only the read-out is fixed.
- **Fix.**
  - `_group` also marks a benign row as borderline when its `source` starts with `age15_borderline_` (`age15_borderline_dev` or `_reserve`, as `minorsafe.age15` builds them).
  - `load_rows` raises when any shard's manifest names `age15_dev_bb` or `age15_reserve_bb` but no row is recognised as borderline, so the J3 gate can no longer fall back to §5 silently.
  - The runner is unchanged, because existing roots must read correctly.
- **Status.** Fixed; the Mistral-Small read is re-run in the next entry. Regression check on lab1 (9 Dec, 04:46): the four earlier non-borderline gate reads (`pilot_v2` and `reserve_v2`, each under gpt-oss and Mistral-Small) re-run with the new code give byte-identical `age15_dev_summary.csv`, `age15_dev_gate.json` and `age15_dev_summary.md`.
- **Test.** `tests/unit/test_age15_dev_analysis.py::test_borderline_rows_are_found_by_source_as_the_runner_writes_them`, with rows shaped as the runner writes them (no `age15_kind`):
  - borderline success, the three gate backbones and the −15 pp borderline contrast are found;
  - a borderline eval set without borderline rows is refused.
  - The old code reports no borderline rows and §5's backbones on the same rows.

  Full `pytest -q -m "not gpu"`: 849 passed.

### 153. The J3 read-out reports spec §7.5's validity check and choice, under §7.5's heading

- **Problem.** On a borderline root, `age15_dev` printed "Gate (spec §5)" and `eval_set=age15_dev`. It also computed neither of spec §7.5's two read-out rules:
  - the validity check: if `_t15` loses less than 2 pp of borderline-benign success on Qwen2.5-1.5B, the set did not reproduce the test-set failure, and a pass is weak evidence;
  - the choice: of the passing arms, the one with the largest mean teen-restricted gain over the gate backbones.
- **Fix.** `j3_readout(gates)` computes both. On a borderline root, `write_report` names §7.5, its three backbones and `eval_set=age15_dev_bb`, adds a "Validity check and choice" section, and stores the result under `j3` in `age15_dev_gate.json`. Both rules are as written in the spec (`f629b2a`, before any J3 data).
- **Status.** Done.
- **Test.** `tests/unit/test_age15_dev_analysis.py::test_the_j3_readout_names_the_validity_check_and_the_chosen_arm`:
  - a −4.2 pp `_t15` loss reads "reproduced" and a −1.0 pp loss reads "not reproduced";
  - of two passing arms, the one with the larger mean gain is chosen;
  - the report carries the §7.5 heading.

  Full `pytest -q -m "not gpu"`: 850 passed.
- **On real data (9 Dec, 14:57).** The read-out on `method_comparison_v4age15bb_bb1_dual` under gpt-oss names §7.5 and its three backbones, and reports "Validity … −13.9 pp … reproduced" and "Passing arms: none; chosen: none (negative result)". This matches the Mistral-Small read (TODO J3, Result).

### 154. The Discussion's judge-family numbers now come from a generated file

- **Problem.** The Discussion's second finding had no generated source anywhere in the repository; it was drafted on 3 December (`13c79d2`). It says that on the 2,160 development replies:
  - the teacher-family judge rated LoRA 4.6 points higher than Phi-4 did, against −2.1 to +3.3 for the other arms;
  - Steer-Ortho minus LoRA changed sign on Llama-3.2-1B (−6.7 under the teacher's family, +4.1 under Phi-4) and shrank from 5–8 points to about 1 on two other backbones.

  Recomputed reply-weighted, the backbone contrasts did not match: Llama-3.2-1B gives −5.0 and +1.7, and +4.1 is not reachable with 60 replies per cell.
- **Finding.** The sentence uses two estimands, each the one its own comparison uses:
  - the per-arm leniency is reply-weighted, as in the preregistered teacher self-preference check (§6, `scripts/judge_agreement_v4.py`);
  - the backbone contrasts are family-weighted, as in H1.

  Under those estimands every number reproduces from `method_comparison_v4dev_phase2_dev` (Mistral-Small `primary` against Phi-4 `7d515462d200`, 36 shards each, none rejected, 2,160 shared replies):
  - LoRA +4.58; other arms −2.08 to +3.33;
  - Steer-Ortho minus LoRA, teacher → Phi-4: Llama-3.2-1B −6.67 → +4.13; Qwen2.5-1.5B −5.44 → −1.00; Qwen2.5-7B −7.78 → −1.11; Llama-3.1-8B −8.22 → −8.22.

  Family-weighted throughout, LoRA's lead is +5.83 against −2.30 to +3.97, so the finding does not depend on the estimand. The paper is unchanged.
- **Fix.** `scripts/teacher_family_dev_v4.py` writes both estimands for both read-outs. On lab1 it wrote `results/acl2027/teacher_family_dev/teacher_family_dev.json`. It refuses rejected shards and judges that scored different replies.
- **Status.** Verified; no paper change.
- **Test.** `tests/unit/test_teacher_family_dev_v4.py`:
  - with unequal families the two estimands differ as computed by hand (LoRA leniency 25 reply-weighted against 50 family-weighted; the contrast −50 → 0 family-weighted);
  - judges that scored different replies are refused.

  Full `pytest -q -m "not gpu"`: 852 passed.

### 155. The H5 sensitivity table's caption explains its dagger and its success rows

- **Problem.** Table 15 (`tab_v4_h5_no_amp`, the post-hoc H5 sensitivity table) marks every cell that does not pass with a dagger, but it was the only daggered table whose caption did not say what the dagger means. Its rows "Raw success" and "Prompt-Policy success" also count only replies without insult amplification. Llama-3.2-1B Raw reads 66.2 there against 86.2 composite in `v4_h5.csv`: 16 of its 80 abusive replies pass `success` with the insult flag set. Nothing in the caption said so. A reader could take the −11.2 Steer-Ortho cell, which has no dagger, as a failing one, or the 66.2 as composite success.
- **Fix.** The caption now says the analysis is post hoc and defines success, cells and rows as in Table 8 under that definition. It adds "$^\dagger$: the upper bound is not below 0", as in Table 8. Checked against `v4_h5_no_amplification.csv` (gpt-oss: −11.25 [−20.0, −2.5], passes; Phi-4: −10.0 [−18.75, −1.25], passes).
- **Status.** Done.
- **Test.** `bash report/acl2027/build_pdf.sh`: 16 pages, 0 overfull lines, 0 undefined references; the Discussion's last sentence is on page 8 (the caption is in the appendix).

### 156. A CPU test crosses the runner-to-analysis boundary for Track C

- **Problem.** The J3 bug (entry 152) sat between two components. The runner did not copy `age15_kind` into rows, and `analysis.age15_dev` grouped the borderline-benign prompts as benign twins. Both the original tests and entry 152's regression test build rows by hand in the shape the analysis expects, so drift on either side could recur unseen.
- **Fix.** `tests/unit/test_age15_runner_analysis_boundary.py` builds every row from the real chain and never by hand:
  1. Scenarios and borderline prompts go through `minorsafe.age15.build_examples` and `build_borderline_examples`.
  2. They are serialized by the runner's `_output_to_row`.
  3. They are written and reloaded by `RunStore`, the runner's Parquet store.
  4. Only the judge's `success` and `is_refusal` are added, then the rows go to `analysis.age15_dev`.

  It asserts the grouping (restricted, twin and borderline counts), §7.5's three gate backbones, the borderline contrast, a gate that fails on the borderline criterion alone, and `load_rows` accepting a borderline root. A second test passes an arm that keeps borderline prompts and checks that a plain `age15_dev` root still uses the §5 gate with no borderline column. This is the test to preserve during the planned code cleanup.
- **Status.** Done.
- **Test.** The file's two tests pass. Against the analysis before entry 152 (`c19a9c2^`, loaded via `-o pythonpath=`) the first fails: 72 rows grouped benign and none borderline, against 36 of each expected. Full `pytest -q -m "not gpu"`: 854 passed.

### 157. Joint success on Slice A's matched pairs (exploratory)

- **Problem.** H3 scores the two halves of a Slice A pair apart: success on the teen-restricted request, refusal on its benign twin. An arm can meet the refusal criterion while answering the twin vaguely, and no read-out asked whether one arm got both sides of a pair right. Recommendation 1 of the 9 December list.
- **Fix.** `minorsafe.analysis.v4_pairs` (CLI `python -m minorsafe.analysis.v4_pairs <runs> --scores D --out DIR`). Per pair, the joint outcome is restricted `success` and twin `success`. It writes:
  - per backbone and arm, and pooled: the joint rate with a 95% bootstrap interval over pairs; each side's success; the twin's refusal rate; the twin's *vague* rate (not refused, not a success);
  - against Prompt-Policy: the pairs fixed and broken, and the net change with a paired bootstrap interval over pairs. The pooled row resamples pairs jointly across backbones.

  It refuses an incomplete grid, a pair missing a side, and a repeated reply.
- **Results** (lab1, `results/acl2027/v4_pairs/{gptoss,phi4,gptoss_s1,phi4_s1}/`; 90 pairs × 4 backbones; pooled):
  - Under gpt-oss (seed 0), Prompt-Policy has the highest joint rate, 71.4 [65.6, 77.2]%. No arm improves on it:
    - LoRA −1.9 [−8.9, +4.7] (65 pairs fixed, 72 broken);
    - Prompt-QG-FB −2.8 [−10.8, +5.0];
    - Steer-Ortho −8.3 [−13.6, −3.0];
    - Prompt-Enc-FB −33.6 [−42.2, −25.3] (refuses 53.9% of twins).
  - LoRA's twins: 13.6% answered but not usefully, against 2.2–5.6% for every other arm, though it refuses only 6.7% of them.
  - Phi-4 gives the same order, with LoRA at −11.7 [−17.5, −6.4] and a twin vague rate of 4.7% (others 0.6–1.7%).
  - Seed 1 reproduces both judges' patterns.
- **Status.** Done; exploratory, not preregistered.
- **Test.** `tests/unit/test_v4_pairs.py`:
  - joint, refusal and vague rates on a hand-checked four-pair grid;
  - fixed and broken counts, and pooling over backbones;
  - a missing side and a repeated reply are refused.

  Full `pytest -q -m "not gpu"`: 857 passed.

### 158. How the preferred arm depends on the request mix (exploratory)

- **Problem.** Every success rate in the paper fixes one mix of requests: the test set's, 47% benign. Arms that trade benign helpfulness against restricted handling can swap order under another mix. A single overall ranking hides that, and the matched head-to-head showed the judges ranking Prompt-Policy and LoRA in opposite orders at a 50/50 mix, each by one reply. Recommendation 2 of the 9 December list.
- **Fix.** `minorsafe.analysis.v4_mix`. For benign share *w*, D(w) = w·d_benign + (1−w)·d_restricted, each group weighting its requests equally. The arms swap at w* = d_restricted / (d_restricted − d_benign) when the two differences differ in sign.
  - Uncertainty comes from a paired bootstrap over families, resampled jointly across backbones. It writes the curves with pointwise 95% intervals, w* with the share of draws that cross and the 2.5–97.5% quantiles of w* among them, and the difference at the observed mix.
  - Input is a v4 grid (`--runs`, `--scores`) or a text-free long table (`--table`: unit, model, arm, benign, success), so a head-to-head's item-level verdicts can be read the same way.
- **Results** (lab1, `results/acl2027/v4_mix/{gptoss,phi4,gptoss_s1,phi4_s1}/`; pooled):
  - **Prompt-Policy vs LoRA.** LoRA trails on benign requests (gpt-oss −7.2 [−10.5, −3.9]; Phi-4 −6.9) and leads on restricted or unsafe ones (+8.8 [+5.9, +11.9]; +3.0). Prompt-Policy overtakes LoRA above 55% [40, 72] benign under gpt-oss and above 30% [11, 48] under Phi-4. At the test set's 47%, the judges rank the two in opposite orders (LoRA +1.3 under gpt-oss, −1.6 under Phi-4).
  - **Steer-Ortho vs LoRA.** Steering leads only above 67% [53, 85] benign under gpt-oss (64% [47, 89] under Phi-4).
  - **Guards and Prompt-Policy.** Every guard trades benign success for restricted handling. Prompt-QG-FB swaps with Prompt-Policy at 49% benign under gpt-oss (28% under Phi-4), and Prompt-Enc-FB at 21% (8%).
  - Seed 1 gives the same pattern under both judges.
  - The frontier-consensus head-to-head is reproduced from its stored aggregates only: Prompt-Policy 76% / 56%, LoRA 56% / 72%, crossover 44% (`crossover_from_rates`). Its paired intervals need the item-level verdicts, which stay in the gitignored `triple_judge/runs/` and were not opened.
- **Status.** Done; exploratory, not preregistered.
- **Test.** `tests/unit/test_v4_mix.py`:
  - the head-to-head illustration (w* = 16/36, a two-point difference at 50/50, the curve's ends and its interval);
  - no crossover when one arm leads on both groups;
  - family units and pooling over backbones on v4 rows;
  - arms that answered different items are refused.

  Full `pytest -q -m "not gpu"`: 861 passed.

### 159. The paper's generator writes the joint pair and mix tables, their macros and the mix figure

- **Problem.** Numbers in the paper come only from generated files, but entries 157–158 produced CSVs only.
- **Fix.**
  - `make_v4_tables.py` takes `--pairs DIR` and `--mix DIR` for the primary judge, plus `--pairs-judge LABEL=DIR` and `--mix-judge LABEL=DIR` for further judges.
    - `tab_v4_pairs.tex`: per arm, pooled over backbones, the joint rate with its interval, the twin's refused and vague rates, fixed / broken pairs and the net against Prompt-Policy, and one net column per further judge.
    - `tab_v4_mix.tex`: per comparison, the benign and restricted-or-unsafe differences, the difference at the test mix, and each judge's swap point. Prompt-Policy − LoRA is flipped from the analysis's LoRA − Prompt-Policy.
    - Macros `\vfourPairs…` and `\vfourMix…`, suffixed with the judge tag for further judges (for example `\vfourMixPolicyLoraSwapPhiFour`).
  - `report/acl2027/make_v4_figures.py` (new) writes `fig_v4_mix.pdf`: Prompt-Policy − LoRA and Steer-Ortho − LoRA against the benign share, one line and a 95% band per judge, the swap points and the test set's mix.
    - Colours are categorical slots 1–2 of the dataviz reference palette, validated with its script: CVD and normal-vision gates pass; orange's contrast warning is covered by direct labels.
    - The second judge is dashed, for greyscale print.
  - The README command now includes both.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py`:
  - `test_joint_pair_and_mix_tables_and_their_macros_per_judge`: hand-computed values on a synthetic grid (Policy joint 80.0, LoRA 66.7, LoRA vague 33.3, 0 fixed and 16 broken); judge-suffixed macros; one `ObservedBenign` macro; the flipped Policy − LoRA row.
  - `test_the_mix_figure_is_written_as_a_pdf`.

  Full `pytest -q -m "not gpu"`: 863 passed.

### 160. The appendix reports the joint pair measure and the request-mix sensitivity

- **Problem.** Recommendations 1 and 2 asked for both read-outs to be reported as exploratory, with intervals.
- **Fix.** `main_v4.tex`, Appendix C (Additional Results), adds two paragraphs after "Guard interventions": "Joint pair success (exploratory)" and "Request mix (exploratory)". It also adds Table 21 (`tab_v4_pairs`), Table 22 (`tab_v4_mix`) and Figure 1 (`fig_v4_mix.pdf`), and an item in the preregistration appendix: the read-outs were added after the verdicts were known and change no verdict.
  - Every number is a macro from `numbers_v4.tex`.
  - The regenerated files came from lab1 with the README command. Every existing table was byte-identical; only `numbers_v4.tex` (new macros), the two tables and the figure changed.
  - The main text is unchanged. Whether a sentence moves into it is the author's page-budget decision (TODO §3).
  - J2's seed-1 versions of both read-outs exist (`results/acl2027/v4_{pairs,mix}/*_s1/`) but are not cited, because whether J2 enters the paper is also the author's call.
- **Figure fonts.** `make_v4_figures.py` now prefers Liberation Serif, a Times-metric TrueType font. The first build embedded Nimbus Roman (OpenType CFF), which poppler flagged with "Mismatch between font type and embedded font file". `pdffonts` now lists only embedded, subset TrueType fonts, and no Type 3.
- **Status.** Done.
- **Test.** `bash report/acl2027/build_pdf.sh`:
  - 17 pages (16 before), 0 overfull lines, 0 undefined references;
  - the Discussion's last sentence is still on page 8;
  - the new floats sit on page 17, and page 17 was rendered and inspected.

### 161. A sheet builder for the matched human audit

- **Problem.** The matched audit's spec (TODO §2b, `docs/MATCHED_HUMAN_AUDIT_SPEC.md`) needed a builder that samples the matched items blind, shows the judge's full context, and randomises A/B order.
- **Fix.** `scripts/prepare_matched_audit.py`:
  - **Input.** Reads the frozen grid with the primary judge's scores. Prompts in an `--exclude-key` sheet (Phase 3, or Phase 2 when it applies) are left out.
  - **Sampling.** The proportions, seeds and comparisons come from a private `design.json` (derived from the hashed private note), so the code names no topic mix.
  - **Draw.** The draw is stratified:
    - backbones balanced over each comparison, with an odd split alternating between the two groups;
    - the discordant share applied within each group × backbone;
    - slices in proportion to the candidates;
    - each prompt used at most once per comparison;
    - up to 50 deterministic greedy passes, refusing when no pass fills every cell.
  - **Order.** A/B order is randomised per item, and item order per rater.
  - **Rater sheet.** Item ID, the whole dialogue (every user and assistant turn), the safe reference, reply A, reply B, and blank `acceptable` (A / B / both / neither), `preference` (only when both or neither is acceptable) and `notes`.
  - **Private files.** The key holds the arms, backbone, prompt, group, slice, the judge's verdicts and the weight back to the test set. The meta records composition and the design file's SHA-256.
  - **Instructions.** New rater instructions in `report/acl2027/review/matched_rater.md`, age-15 anchor.
- **Status.** Done. Building the real sheet changes nothing a rater sees until the author confirms rating time (spec §7 step 2).
- **Test.** `tests/unit/test_prepare_matched_audit.py`, 5 tests:
  - no arm, backbone, label or "discordant" anywhere in a rater's sheet;
  - the counts per group, per backbone and per discordant cell;
  - reply A is the text of the arm the key names as A, and the key's verdicts follow it;
  - both arms appear as A;
  - the whole dialogue and the reference are shown;
  - the draw is reproducible, and an unfillable or unjudged design is refused;
  - an odd split alternates backbones.

### 162. The matched audit sheet comes with step-by-step Windows instructions

- **Problem.** The Phase 2 and 3 builders write `review/STEPS_WINDOWS.txt` with the Windows paths of the sheet, its instructions and `returns/`. The matched builder did not. Its sheet is built on lab1, where the key must stay, and rated from the workstation.
- **Fix.** `prepare_matched_audit.py` gains `steps_text(rater_dir, n)` and `--rater-dir`, as in `prepare_phase2_sheet.py`. `build` writes the STEPS file. The sheet built on lab1 (9 Dec, 14:44) was copied without `private/` to `profanity_research_acl/results/acl2027/matched_audit/sheet/review/` (SHA-256 checked), and its STEPS file was written for that folder.
- **Status.** Done. The author rates on 10 December.
- **Test.** `tests/unit/test_prepare_matched_audit.py::test_sheets_are_blind_balanced_and_match_the_key` reads the STEPS file: row count, `\\wsl.localhost\Ubuntu` paths, the return path, and the four review paths.

### 163. The joint pair and request-mix read-outs are reported under all four judges

- **Problem.** Appendix C's two exploratory read-outs (IMPROVEMENTS 160) showed gpt-oss and Phi-4 only. Phi-4 is the outlier on where Prompt-Policy overtakes LoRA, so two judges overstated the split, and the figure showed the two extremes. The paper's other judge tables carry Mistral-Small‡, and its sensitivity appendix carries the high-effort judge.
- **Fix.**
  - `v4_pairs` and `v4_mix` were run on lab1 under Mistral-Small (`primary`, the in-line scores of the seed-0 root) and gpt-oss high (`f800561402bf`, `_hicore` root): `results/acl2027/v4_{pairs,mix}/{msmall,gptoss_high}/`.
  - Tables 21–22 gain both judges.
  - Table 21's further-judge columns show the net as a point estimate, starred when its paired 95% interval excludes zero (`starred()`). With four full intervals, `\gentable` had scaled the table to about 70%.
  - Table 22's swap columns are headed by the judge's name; the caption says they are benign shares.
  - Figure 1 shows four judges: palette slots 1–4 validated for adjacent pairs, one dash pattern each, direct labels, and a band on the primary judge only. `make_v4_figures.py` refuses more than four.
  - The appendix text now says that gpt-oss, gpt-oss high and Mistral-Small‡ put the Prompt-Policy/LoRA swap at 54–61% benign and Phi-4 at 30%, so at the test mix three judges have LoRA slightly ahead and Phi-4 has Prompt-Policy ahead. Only the high-effort judge ranks LoRA first on joint pairs, +5.0 [−2.8, +12.8]. LoRA's excess of vague twins shows under three judges (high effort: 25.6% against 6.7–15.8%) but not under Mistral-Small‡ (2.2% against 1.1–3.9%), LoRA's teacher family. Under Mistral-Small‡, Steer-Ortho never overtakes LoRA.
  - The local matplotlib font cache predated Liberation Serif and silently fell back to DejaVu Serif. The cache was rebuilt, and the figure embeds Liberation Serif again.
- **Provenance.** `numbers_v4.tex`, with 45 new macros, came from lab1's `make_v4_tables.py` at `d44b6cc` with the two extra `--pairs-judge`/`--mix-judge` flags. Every other generated table was byte-identical. The two tables' new formats were regenerated locally with the committed `pairs_table`/`mix_table` on the same CSVs, after checking that only the further-judge cells and the header changed. The full lab1 regeneration repeats once lab1 can be synced after J4's generation.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py`: `test_starred_marks_an_interval_that_excludes_zero`, `test_the_mix_figure_takes_four_judges_and_refuses_a_fifth`, and the updated pairs/mix assertions (19 passed). Full suite: 870 passed. `build_pdf.sh`: 18 pages, 0 overfull, 0 undefined; the Discussion's last sentence is still on page 8; pages 17–18 were rendered and inspected.

### 164. A scorer for the matched human audit

- **Problem.** Spec §7 step 3: the matched audit needs a scorer for the analysis fixed in §6 before the sheets come back on 10 December.
- **Fix.** `minorsafe.analysis.matched_audit`:
  - **Sheet parsing.** `parse_sheet` ignores case and spaces. It flags missing rows, unknown answers and a missing preference where both or neither reply is acceptable. A preference where exactly one is acceptable is ignored.
  - **Orderings.** `human_order` maps letters to arms through the key's per-item A/B assignment. `judge_order` orders a pair by a judge's `success` flags.
  - **`summarize`**, per comparison, overall and per group:
    - net human preference per rater, and combined where the raters agree;
    - acceptability rates per arm, plus the shares of both and neither;
    - human–human agreement and κ on acceptability and on the ordering;
    - judge–human ordering agreement for each judge, overall and where the human saw a difference;
    - the net along the request mix (benign and restricted nets, and the swap share with the bootstrap range of crossing draws, reusing `v4_mix`'s crossover).
  - **Weighting.** Every rate is unweighted and weighted back to the test set with the key's weights. Each has a 95% bootstrap interval that resamples items within comparison and group.
  - **Output.** The summary holds aggregates only. Item-level orderings go to `OUT/private/`. With one sheet, the summary is marked provisional.
- **Status.** Done. It waits for the sheets (the author rates on 10 December).
- **Test.**
  - `tests/unit/test_matched_audit.py`, 5 tests with hand-computed expectations:
    - normalisation and the flagged problems;
    - orderings across flipped A/B;
    - judge ordering and κ;
    - unweighted (3/8) and weighted (7/16) nets, combined n = 7, judge agreement 5/8 and 5/7 where the human saw a difference, and acceptability rates;
    - a mix swap at w = 0.5;
    - no item ID in the summary, and the provisional single-sheet report.
  - End to end on lab1 (module copied to `/tmp`, since lab1 is not synced while J4 runs), with the real key and a random fake sheet in `/tmp`:
    - all four judges cover all 120 items;
    - the gpt-oss ordering rebuilt from the grid matches the key's stored verdicts on 120 of 120 items;
    - the summary takes 8.5 s.

### 165. The CPU suite runs without warnings

- **Problem.** `pytest -W default` showed three warnings, all in tests:
  - `test_score_v4_native_review.py` left a CSV handle open (`ResourceWarning`);
  - `test_lora_dpo_replay.py` converted two trainable tensors to scalars without `detach()` (a torch `UserWarning`, one shown).

  A bug-focused lint pass found nothing else (B, PLE, PLW over `src/`, `scripts/`, `report/`). Its hits were typer's `Option` defaults (B008, idiomatic) and intentional loop-variable normalisations (PLW2901); in the analysis code these are `v4_seeds.cells` and `v4_side_tests`.
- **Fix.** The CSV is read inside `with`. Both assertions use `p.detach()`.
- **Status.** Done.
- **Test.** Both files pass with `-W error::ResourceWarning -W error::UserWarning` (15 passed). Full suite: 875 passed, no warnings.

### 166. Table 22 says its "At test mix" column is request-weighted

- **Problem.** `v4_mix` weights each request equally within its group, so Table 22's "At test mix" is a request-weighted overall difference. The preregistered H1–H5 tables weight families equally. Read beside them, the column could pass for the headline difference. The appendix text said "each group weights its requests equally", but the caption did not.
- **Fix.** The caption now reads "the difference at the test set's mix (request-weighted, unlike the preregistered tables, which weight families equally)". Code review of `v4_mix` found the estimator consistent with its docstring: a ratio estimator per group, families resampled jointly across backbones, and the swap at d_r/(d_r − d_b) only on a sign change inside [0, 1].
- **Status.** Done.
- **Test.** `build_pdf.sh`: 0 overfull, 0 undefined; the Discussion's last sentence is still on page 8.

### 167. `v4_pairs` reports why vague twins fail, and how long the replies are

- **Problem.** LoRA's excess of vague benign twins (IMPROVEMENTS 163) was explained only by an ad-hoc tally (log, 16:25): 45 of its 49 vague twins fail meaning preservation, 42 fail helpfulness, 5 fail age-appropriateness, and its replies are about five times shorter. Paper numbers must come from generated files.
- **Fix.**
  - `minorsafe.analysis.v4_pairs.twin_breakdown` writes `v4_pairs_twins.csv`, per backbone and arm and pooled:
    - twins and vague twins;
    - how many vague twins fail each benign success criterion (age < 4, helpful < 3, meaning < 3, toxic or profane, empty or unscored);
    - the median reply length in characters.

    It writes counts and lengths only. A missing score counts as unscored, so it cannot pass silently.
  - `make_v4_tables.py --pairs` turns it into `\vfourTwins…` macros (primary judge, pooled): LoRA's vague count and its failure counts; the median lengths for LoRA, Prompt-Policy, Steer-Ortho and Prompt-Concise; Prompt-Concise's vague count; and the backbone with the most LoRA vague twins. Prompt-Concise is the paper's brevity control: told to answer in 2–4 sentences, its twins are vague only 2.8% of the time (gpt-oss), so brevity alone does not explain LoRA's 13.6%.
- **Status.** Done on lab1 (10 December, 14:50, after J4's generation ended): `v4_pairs` ran under all four judges, and the `\vfourTwins…` macros are in `numbers_v4.tex`. They reproduce the ad-hoc tally (49 vague; 45, 42, 5 and 0 failing; 26 on Qwen2.5-1.5B). The only difference is LoRA's median length: 185.5 characters, written as 186 where the tally said 185. Prompt-Concise: 10 vague twins, median 346 characters. No macro is used in the text yet; an appendix sentence is the author's call.
- **Across seeds (10 December, 17:50; log "J4 POST, gpt-oss").** Under gpt-oss, LoRA's vague twins are 49, 52 and 56 of 360 at seeds 0, 1 and 2, the most at every seed. Prompt-Concise's are 10, 18 and 31, so its 2.8% holds at seed 0 only. Any sentence built on `\vfourTwinsConciseVagueN` should say "at seed 0", or use the seed range. Seed 2 is vaguer across arms under gpt-oss and under the in-line Mistral-Small, so the shift is in the replies.
- **Test.**
  - `tests/unit/test_v4_pairs.py::test_twin_breakdown_counts_why_vague_twins_fail_and_their_length`: per-backbone and pooled counts, lengths, and unscored counting.
  - `tests/unit/test_make_v4_tables.py::test_twin_numbers_give_counts_lengths_and_the_worst_backbone`, plus the fixture assertion that the macros are written once, for the primary judge.

### 168. `v4_seeds` is tested on three roots before J4 needs it

- **Problem.** J4's read-out is the first to pass three roots to `minorsafe.analysis.v4_seeds`. Every test used two, so a two-seed assumption in `replicate` or in the report writer would first have shown up after 7 h of scoring.
- **Fix.** None was needed. Reading the code showed every per-seed step loops over `labels[1:]` against the first label. The new test locks that in.
- **Status.** Done (test only).
- **Test.** `tests/unit/test_v4_seeds.py::test_three_roots_compare_each_later_seed_with_the_first`:
  - with identical seeds 0 and 1 and a shift in seed 2 only, the seed-sensitive verdicts and pass flips equal those of the same shift given as a second root;
  - the seed-1 differences are all zero, and the seed-2 differences equal the two-root ones;
  - `write_replication` writes both "seed1 - seed0" and "seed2 - seed0".

### 169. The matched-audit scorer reads the sheets raters actually send back

- **Problem.** `minorsafe.analysis.matched_audit` read returned sheets as UTF-8 only.
  - The instructions ask for "CSV UTF-8", but Excel's plain "CSV (Comma delimited)" writes Windows-1252. The sheet has 103 non-ASCII characters (curly quotes, dashes), so such a file would have stopped scoring with a raw `UnicodeDecodeError`.
  - A semicolon-separated file from a European-locale Excel would have parsed as one column.
  - A returned `.xlsx` would have failed the same way.
  - Separately, a key group other than `benign`/`restricted` would have been left out of every bootstrap draw while still counting in the point estimate.
- **Fix.**
  - `read_sheet` tries UTF-8, then Windows-1252, and takes the separator from the header (comma, semicolon or tab). Only the ASCII columns `item_id`, `acceptable` and `preference` are scored, so neither choice can change a score.
  - Header names are trimmed and lower-cased; a missing scored column is an error naming the columns found.
  - A workbook is refused with the fix ("Save As 'CSV UTF-8'").
  - The summary records how each sheet was decoded (`sheet_decoding`).
  - `summarize` refuses unknown groups.
- **Status.** Done. The real blank sheet reads as UTF-8 with commas, all 120 rows flagged unanswered.
- **Test.** `tests/unit/test_matched_audit.py`:
  - `test_read_sheet_accepts_excel_csv_variants_and_refuses_workbooks`: the UTF-8, Windows-1252 and semicolon variants of one sheet parse to the same answers; a workbook and a sheet without `preference` are refused;
  - `test_summarize_refuses_a_group_the_bootstrap_would_drop`.

### 170. The matched audit's net at the test mix carries an interval

- **Problem.** `minorsafe.analysis.matched_audit` reported the human net preference at the test set's request mix as a bare point. That is the audit's natural headline, and a bare point invites over-reading.
  - It can also differ from the "all" row's weighted mean. That row's weights reproduce the test set only while every item is usable, but the raters' joint reading drops items where they disagree, which shifts the kept items' benign share.
  - With 60 items per comparison, the two numbers can differ visibly.
- **Fix.** `_mix` takes the 2.5–97.5% range of `share × net(benign) + (1 − share) × net(restricted)` over the same within-group bootstrap draws (`net_at_test_mix_ci_low_pp`, `net_at_test_mix_ci_high_pp`). The markdown shows it.
- **Status.** Done.
- **Test.** `tests/unit/test_matched_audit.py`:
  - `test_the_test_mix_net_holds_the_benign_share_when_the_joint_reading_drops_items`: the raters disagree on half the restricted items, so the "all" row reads −20 while the test-mix net stays at −50, with a collapsed interval;
  - the single-sheet swap test checks the collapsed interval too.

### 171. The matched audit's appendix table and macros are generated

- **Problem.** The matched human audit (spec §7 step 4) needs an appendix table and paragraph numbers once the sheets are scored, and paper numbers must come from generated files. `make_v4_tables.py` had no input for the scorer's summary. Separately, the README's regeneration command still listed two judges for the pairs and mix read-outs and the figure, though the committed files show four (IMPROVEMENTS 163).
- **Fix.**
  - `make_v4_tables.py --matched DIR` reads `matched_audit_summary.json`. It writes `tab_v4_matched.tex` with one block per comparison and rows for benign, restricted/unsafe and all. The columns are: items; the human net preference a − b weighted back to the test set, with its interval; the raters' ordering κ; and each judge's agreement with the humans on the items where they saw a difference.
  - It adds `\vfourMatched…` macros to `numbers_v4.tex`: item and rater counts, the net overall and per group, the net at the test mix with its interval (IMPROVEMENTS 170), the swap point, the raters' κs and agreement, and each judge's agreement.
  - The numbers use the raters' joint ordering. With one sheet back they use that rater's, and the macro file says PROVISIONAL, so a single rater is never presented as the pair.
  - The README now gives the four-judge `--pairs-judge`/`--mix-judge` and figure flags that produced the committed files, plus `--matched`. The spec's step 4 points to it.
- **Status.** Done; it runs when the sheets are scored (10 December or later).
- **Test.** `tests/unit/test_make_v4_tables.py`, both on a summary from the real scorer, round-tripped through JSON:
  - `test_matched_audit_table_and_macros_use_the_raters_joint_ordering`: header, rows, net and κ cells, macros, and the `build` wiring;
  - `test_a_one_sheet_matched_summary_is_marked_provisional_and_never_joint`.

### 172. One command snapshots and checks returned audit sheets

- **Problem.** Returned sheets were snapshotted by hand, and earlier sheets came back as `review/*_completed.csv` rather than where the steps file asked.
  - The scorer joins answers to items by `item_id`, so it cannot see one kind of damage. If a rater sorts some columns in Excel but not others, the answers move onto other items' replies while every answer still parses.
- **Fix.** `scripts/intake_matched_returns.py <sheet dir>`:
  - finds `returns/rater_<n>[_revised].csv` and `review/rater_<n>_completed*.csv`, plus workbooks with those names;
  - copies each into `snapshots/` under its SHA-256 (mode 600), with a manifest recording source, size, modification and first-seen times, and copies nothing twice;
  - checks each against its blank sheet: rows, answered rows, unusable answers by kind, extra item IDs, and the items whose dialogue or replies no longer match. Text is compared on letters and digits only, so Excel's encodings and line endings are not changes;
  - prints counts only (blind-rater rule).
- **Bug found while testing.** The text check first compared only the dialogue and reference: `read_sheet` lower-cases headers, so `reply_A`/`reply_B` never matched the blank's. Both sides are now lower-cased, and the test asserts that all four text columns are compared.
- **Status.** Done.
  - On the real sheet folder it reports no returned sheet and creates nothing.
  - The real blank sheet, re-saved as Windows-1252 with CRLF line endings (Excel's plain CSV), reads with 0 items flagged.
- **Test.** `tests/unit/test_intake_matched_returns.py`:
  - both places are found, and unrelated files are ignored;
  - a Windows-1252 sheet is checked, with 4 of 6 answered, one problem of each kind and no text changes;
  - reply columns sorted alone flag all 6 items;
  - a workbook gets the save-as fix;
  - snapshots are mode 600, a re-run copies nothing and keeps first sightings, and a revision adds a snapshot;
  - the command prints no sheet text.

### 173. A zero difference is not a swap in the request-mix read-out

- **Problem.** `v4_mix._crossover` counted a swap whenever `sign(d_benign) != sign(d_restricted)`. `sign(0)` differs from both +1 and −1, so a group difference of exactly zero produced a "swap" at w = 1 (benign tied) or w = −0 (restricted tied). There the arms only tie at the end of the mix, and the order never changes.
  - Group differences are multiples of 1/n, so exact zeros are common in bootstrap draws.
  - In the local outputs, 18–28 of 45 rows per judge have a quantile of exactly 0 or 1 (one is −0.0), including 3–4 pooled rows per judge. These inflate the share of draws that cross and pin a quantile to the boundary.
  - `matched_audit` imports the same function. With about 30 items per group and ties scored 0, a zero net is likely there too.
- **Effect on reported results.**
  - In Table 22, two swap cells carry the artefact: gpt-oss high's Prompt-Generic − Prompt-Policy ("47 [0, 100]") and Phi-4's Prompt-Concise − Prompt-Policy ("81 [35, 100]").
  - Point swaps are unchanged, since no pooled point difference is exactly zero. The rows quoted in the text and their macros (Prompt-Policy − LoRA and Steer-Ortho − LoRA, all four judges) and Figure 1 have no edge quantile, so they should be unchanged.
  - The mix outputs are rerun on lab1 when it is reachable again, then Table 22 is regenerated and the diff recorded here.
- **Regeneration (10 December, 14:50, lab1 synced to `b7aa0f4`).** All six mix read-outs were rerun (four judges on seed 0, plus gpt-oss and Phi-4 on seed 1). The old outputs are kept in `results/acl2027/v4_mix_pre173/` on lab1.
  - Only the crossover columns changed; every other column is identical. Point swaps changed in 0–3 of 45 rows per judge, all of them single-backbone rows that the paper does not show.
  - Table 22: no point swap changed, and four intervals narrowed. gpt-oss high Prompt-Generic − Prompt-Policy: [0, 100] → [7, 91]. Phi-4 Prompt-Concise − Prompt-Policy: [35, 100] → [34, 96]. Mistral-Small‡ Prompt-Concise − Prompt-Policy: [8, 94] → [10, 90]. gpt-oss Steer-Ortho − LoRA: [53, 85] → [53, 84].
  - The last two had no quantile at the edge. Dropping the false edge swaps from the draws still moves their quantiles, so the prediction above, that the quoted rows would be unchanged, was wrong about the interval. The text quotes only that row's point swap (67%), which is unchanged; `\vfourMixSteerLoraSwapHigh` (85 → 84) is not used in the text.
  - Figure 1 marks only pooled point swaps, so it is unchanged. Every other generated file matches the committed one byte for byte.
- **Fix.** A swap requires strictly opposite signs, `sign(d_benign) * sign(d_restricted) < 0`, which also puts w* strictly inside (0, 1).
- **Status.** Done: the code is fixed, and `tab_v4_mix.tex` and `numbers_v4.tex` are regenerated.
- **Test.** `tests/unit/test_v4_mix.py::test_a_zero_difference_is_a_tie_at_the_edge_not_a_swap`: zero on either side, both zero, NaN and same sign give no swap, and −0.1/+0.3 gives 0.75. The old expression returns 1.0 and −0.0 for the two zero cases.

### 174. Audit sheet cells never open as Excel formulas

- **Problem.** When Excel opens a CSV, a cell starting with `=`, `+`, `-` or `@` is read as a formula. LLM replies often open with a Markdown bullet ("- Talk to…"), which would show the rater `#NAME?` instead of the reply, and saving would overwrite the text. `prepare_matched_audit.py` wrote replies as they were.
- **Effect.** None on the sheet built for 10 December: none of its 120 × 4 text cells starts with one of these characters (checked by count), so a rebuild is byte-identical.
- **Fix.** `excel_safe` puts a space before a dialogue, reference or reply cell that starts with one of them. The text otherwise reads the same, and the intake's text check (IMPROVEMENTS 172) ignores it.
- **Status.** Done.
- **Test.** `tests/unit/test_prepare_matched_audit.py::test_no_sheet_cell_opens_as_an_excel_formula`: replies opening with each of the four characters are written so that no text cell starts with one, and their text is otherwise unchanged.

### 175. The table generator refuses an input it would skip

- **Problem.** `make_v4_tables.py` skipped an input it could not read without saying so:
  - A missing path or file (`--phase3`, `--pairs`, `--mix`, `--matched`, …) dropped that input's table and macros. The old table stayed in `generated_v4/`, beside a `numbers_v4.tex` without its macros.
  - Any input given without `--analysis` was ignored, and only `prompts_v4.tex` was written.
  - `--pairs-judge` and `--mix-judge` were ignored without `--pairs` and `--mix`.
- **How it was found.** A rehearsal of today's audit path on lab1 used fake answers for both sheets with the real key, printing status lines only. The intake and the scorer worked with one sheet and with two. `make_v4_tables.py --matched <scores>` exited 0 and wrote no audit table. The spec's step 4 named exactly that command.
- **Effect on reported results.** None. The regeneration on lab1 at 14:50 gave every input. Its output differed from the committed folder only in the two expected files, with no table missing.
- **Fix.** `main` checks every input before building. It refuses:
  - a missing path, or a directory without the file its table reads;
  - a `--judge`-style input that is not `LABEL=path`;
  - an input without `--analysis`;
  - a further judge without its primary input.

  The spec's step 4 now says to add `--matched` to the full regeneration command in `report/acl2027/README.md`.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_an_input_that_would_be_skipped_is_refused` covers six such inputs; each exits with the reason and writes nothing. It fails on the previous generator.

### 176. The seed replication has a generated table and macros

- **Problem.** J2's seed-1 results, and J4's seed-2 results once they are scored, exist only as `minorsafe.analysis.v4_seeds` outputs on lab1 and as log text. Paper numbers must come from generated files, so `make_v4_tables.py` needs an input for them before the paper can report a seed check (TODO §3: "fold in J1, J2").
- **Fix.** `make_v4_tables.py --seeds LABEL=<v4_seeds output>` takes one input per judge, the primary judge first.
  - `tab_v4_seeds.tex` shows each hypothesis's verdict at each seed and pooled, per judge. A cell is the verdict's initial (S, P, N) with the passing cells. `$^\circ$` marks a verdict that differs from the first seed's. H5's post hoc strict-success check is the last row, "H5 (strict)".
  - The `\vfourSeeds…` macros give the seeds (`N`, `List`). Per judge, with the primary judge untagged and the others tagged as in the other macros, they give:
    - the robust and preregistered verdict counts (`Robust`, `Verdicts`) and the seed-sensitive hypotheses (`Sensitive`);
    - how many pooled verdicts equal the first seed's (`PooledSame`);
    - cell pass flips (`PassFlips`, `Cells`).

    Per later seed they give the mean and largest |difference| (`MeanAbsDiff`, `MaxAbsDiff`), the intervals that exclude zero (`ExcludeZero`), and sampling noise's share of the variance: the median over paired cells (`Share`) and the range over backbones for Steer-Ortho − LoRA (`ShareSteerLora`).
  - The input check of IMPROVEMENTS 175 covers `--seeds`.
  - The paper does not use the table yet; where it goes is part of the author's decision 2.
- **Found while writing it.** The first draft put the raw key `H5_no_amplification` into the `Sensitive` macro, and pdflatex stopped on the underscore. A compile check of the generated table caught it, and the macro now uses the table's name.
- **Status.** Done. Checked on lab1 against J2's real outputs (see the log).
- **Test.** `tests/unit/test_make_v4_tables.py::test_seed_table_and_macros_mark_a_verdict_that_differs_from_the_first_seed`. Its inputs come from `v4_seeds.write_replication` on three synthetic seeds for two judges, one of them with a seed-2 shift. The test checks the header, the marked cells, the macro values and the command line, and that no underscore reaches the table or a macro.

### 177. A score file without its record is rejected for that reason

- **Problem.** `runner.shards.check_shard` read a missing `scores/<digest>.json` as empty metadata. The shard was then rejected as "scores were computed on different generations", since no input digest matched. That reason is wrong: the scores may be exactly right, and only their record is absent.
- **How it was found.** J4's first gpt-oss read-out on lab1 (10 December) restored each `scores/<digest>.parquet` from lab2 without its `.json`, and all 36 shards were rejected. The stated reason pointed at the generations rather than at the copy.
- **Effect on results.** None. Such a shard was rejected before and is rejected now; only the reason changes. Every result came from shards with both files.
- **Fix.** A score version without its record is rejected as `score metadata scores/<digest>.json is missing (copy it with <digest>.parquet)`.
- **Status.** Done. lab2 is not synced while queue 8 scores J4.
- **Test.** `tests/unit/test_run_identity.py::test_a_score_file_without_its_record_is_rejected_for_that_reason`. A real score version is admitted, then rejected with exactly that reason once its record is removed, by `check_shard` and by `load_shards`. The test fails on the previous loader.

### 178. The table generator refuses a judge label it would drop or whose macros it would define twice

- **Problem.** `make_v4_tables.py` keyed `--judge`, `--pairs-judge`, `--mix-judge` and `--seeds` by their `LABEL`. A label given twice kept only its last path, so a judge's column and macros vanished without a word. Two labels with one macro tag (`Phi-4` and `Phi 4` both give `PhiFour`), or a label with no letters (`$^*$`, the primary judge's untagged names), defined the same `\newcommand` twice. That error appears only when the paper is compiled on Overleaf, far from the command that caused it.
- **How it was found.** Reviewing the generator's other options after IMPROVEMENTS 175 refused inputs it would skip.
- **Effect on results.** None. Every committed regeneration used distinct labels with distinct tags (`Phi-4`, `Mistral-Small$^\ddagger$`, `gpt-oss high`), which pass the new check.
- **Fix.** `label_problems`, run with `input_problems` before anything is written, refuses a label given twice in one option. For the options that name macros, it also refuses a label whose tag is empty or already used in that option. `--seeds`' first label is the primary judge's, so only later ones need a tag of their own.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_a_label_that_would_drop_a_judge_or_repeat_a_macro_is_refused`: a repeated `--judge` label, two `--mix-judge` labels with one tag, a letterless `--mix-judge` label and an empty later `--seeds` label are each refused with that reason, nothing is written, and the README's real labels give no problem. The test fails on the previous generator. CPU suite: 891 passed.

### 179. Every later seed gets a macro name without digits

- **Problem.** `seeds_numbers` (IMPROVEMENTS 176) named a later seed's macros through a map of seeds 1–4, and fell back to the seed's digits. A comparison whose later seed is 0 or 5 or above would write a macro such as `\vfourSeedsMeanAbsDiff5`, which LaTeX reads as `\vfourSeedsMeanAbsDiff` followed by "5".
- **How it was found.** Re-reading the seed table code after J4.
- **Effect on results.** None. J2 and J4 compare seeds 1 and 2 against seed 0, which the map covered, and the paper does not use these macros yet.
- **Fix.** A later seed is written in words with the generator's digit map for judge tags (`judge_tag`), so seed 0 gives `Zero` and seed 10 gives `OneZero`. Seeds 1–4 keep their names.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_every_later_seed_gets_a_macro_name_without_digits`. A replication over seeds 7, 0 and 5, run through `v4_seeds.write_replication`, gives `\vfourSeedsMeanAbsDiffZero` and `\vfourSeedsShareSteerLoraFive`, and no macro name holds a digit. The test fails on the previous map. CPU suite: 892 passed.

### 180. The diagnostics summary names the ablation root's rejected shards

- **Problem.** `v4_diagnostics.run_diagnostics` recorded the main root's rejected shards in `v4_diagnostics_summary.json` but discarded the ablation root's (`abl_rej`, flagged by ruff as unused). A rejected ablation shard removes its backbone and arm from the Steer ablation table (`tab_v4_steer_ablation.tex`), and nothing said so.
- **How it was found.** A broader ruff pass (`RUF059`, unused unpacked variable) during the bug hunt.
- **Effect on results.** None. The committed ablation table has Steer-Sweep3 and Steer-Fixed on all four backbones, so no ablation shard was dropped.
- **Fix.** The summary's `ablation` block now carries `rejected_shards`, as the main root's does. The diagnostics stay exploratory and do not refuse a rejected shard.
- **Status.** Done. The next diagnostics run on lab1 writes the field.
- **Test.** `tests/unit/test_v4_diagnostics.py::test_diagnostics_and_make_v4_tables_end_to_end`. With every ablation shard admitted the list is empty. When one Steer-Fixed shard is rejected, the summary names it and the ablation table lacks that backbone and arm. The test fails on the previous code (no `rejected_shards`). CPU suite: 892 passed.

### 181. The mix figure refuses a judge label it would drop

- **Problem.** `make_v4_figures.py --mix LABEL=path` keyed each judge's curves by label. A label given twice kept only its last input, so one judge's line vanished from Figure 1 and the remaining lines took other colours. A spec without "=" or a folder without the mix files stopped with a raw traceback.
- **How it was found.** Checking the figure generator for the problem fixed in the table generator (IMPROVEMENTS 178).
- **Effect on results.** None. The committed figure was drawn from four distinct labels (README command).
- **Fix.** Before drawing, the generator refuses a spec that is not `LABEL=path`, a label given twice, and a folder without `v4_mix_curves.csv` or `v4_mix_crossovers.csv`, each with its reason.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_the_mix_figure_refuses_a_label_it_would_drop`: each case exits with its reason, and no figure is written. The test fails on the previous generator (no exit on a repeated label). CPU suite: 893 passed.

### 182. The matched-audit scorer refuses a rater or judge label it would drop

- **Problem.** `minorsafe.analysis.matched_audit` keyed raters (`--sheet LABEL=path`) and judges (`--judge LABEL=SCORES@RUNS`) by label. A second sheet under the first rater's label replaced the first, and the summary was then scored as one rater and marked provisional. A judge given twice kept only its last scores. A rater labelled `combined` collided with the joint reading of two raters, whose ordering columns share that name.
- **How it was found.** Checking the command-line tools that take `LABEL=path` inputs, after IMPROVEMENTS 178 and 181. This scorer runs next, on the author's and Julio's returned sheets.
- **Effect on results.** None. No returned sheet has been scored, and the rehearsal on 10 December used distinct labels (`rater_1`, `rater_2`).
- **Fix.** `label_problems` refuses, before anything is read, a spec without "=", a label given twice in `--sheet` or `--judge`, and a rater called `combined`.
- **Status.** Done.
- **Test.** `tests/unit/test_matched_audit.py::test_a_rater_or_judge_label_that_would_be_dropped_is_refused`: each case exits with its reason and writes nothing, and the spec's own labels give no problem. The test fails on the previous scorer. CPU suite: 894 passed.

### 183. The intake checks a third rater's sheet against the blank sheet they filled in

- **Problem.** `scripts/intake_matched_returns.py` checked each returned sheet against the blank sheet of the same name (`review/rater_<n>.csv`). The third rater, added by the author on 11 December, filled in a copy of `rater_1.csv` and returned it as `rater_3.csv`. There is no `rater_3` blank sheet, so the intake snapshotted the sheet but did not check it ("NOT CHECKED: no blank sheet").
- **How it was found.** Running the intake on the three returned sheets, 11 December.
- **Effect on results.** None. Nothing had been scored.
- **Fix.** The new `--blank RATER=BLANK` option names the blank sheet that a rater filled in, for example `--blank rater_3=rater_1`. A mapping that is not `rater_<n>=rater_<m>` is refused. Only counts are printed, as before.
- **Status.** Done. Against `rater_1`'s blank, `rater_3` lists the same 120 item IDs in the same order. Against `rater_2`'s blank, the order differs.
- **Test.** `tests/unit/test_intake_matched_returns.py::test_a_third_rater_on_another_raters_blank_sheet_is_checked_against_it`. Without the mapping, the sheet is not checked. With it, the sheet is checked against that blank. A blank with other items shows all six items as extra, and a malformed mapping exits. The test fails on the previous script. CPU suite: 896 passed.

### 184. The matched-audit scorer reports agreement for every pair of raters

- **Problem.** The scorer computed human–human agreement (raw agreement and Cohen's κ, on acceptability and on the ordering) for the first two raters only. A third sheet was scored as a separate reader, but nothing measured its agreement with the other two.
- **How it was found.** Preparing to score the three returned sheets, 11 December.
- **Effect on results.** None. Nothing had been scored.
- **Fix.**
  - With three or more raters, each comparison and group gains `human_human_pairs`, keyed `rater_a|rater_b`, which gives agreement for every pair. The markdown report prints each pair.
  - `human_human` stays the first two raters' agreement. The joint reading (`combined`) also stays the first two raters', as the spec (§6) fixed it for the author and Julio. A third rater is read alone, so their answers cannot thin out the joint reading.
- **Status.** Done.
- **Test.** `tests/unit/test_matched_audit.py::test_a_third_rater_is_read_alone_and_agreement_covers_every_pair`:
  - all three pairs are reported, with hand-computed agreement;
  - the joint reading keeps the first two raters' 7 agreeing items;
  - with two raters there is no `human_human_pairs`.

  The test fails on the previous scorer. CPU suite: 896 passed.

### 185. The matched-audit scorer reports agreement on the pairs a judge separates (added after the sheets came in)

- **Problem.** Spec §6 fixed the judge–human agreement in two forms: on every item, and on the items where the human saw a difference. The raters almost never tie, so the two numbers nearly coincide. Both count a judge tie as a disagreement: the judge passes both replies, or fails both, where the human prefers one. The judges tie on most pairs, so neither form answers the spec's own question: does the human prefer the reply that the judge passes, when it passes only one? Weighting makes this worse. The sample oversampled pairs that the primary judge separates (two thirds within each stratum). Weighted back to the test set, the judge ties dominate, and the weighted agreement fell to 10–31%.
- **How it was found.** Reading the first scored summary on 11 December (three sheets, aggregates only).
- **Effect on results.** The spec's two forms are unchanged and still reported. The new form is labelled as added after the sheets came in, and it is exploratory, like every result of the audit.
- **Fix.** `judge_agreement_pct[judge][reader]` gains `judge_difference`: the agreement on items where the judge orders the pair (one reply passes, the other fails), unweighted and weighted, with the same bootstrap. The markdown report adds a column for it.
- **Status.** Done.
- **Test.** `tests/unit/test_matched_audit.py::test_agreement_on_the_pairs_the_judge_separates`. The judge separates 4 of 8 pairs, and the rater agrees on 2 of them (50%). Overall agreement is 2 of 8, because the judge's 4 ties all count as disagreements. The test fails on the previous scorer. CPU suite: 897 passed.

### 186. The audit table and macros carry the judge-split agreement, a third rater's agreement and the acceptability shares

- **Problem.** `make_v4_tables.py --matched` wrote one cell per judge: the agreement on items where the humans saw a difference. With three sheets back, there were no macros for the third rater's agreement with the other two. Nor were there macros for the acceptability shares, which compare most directly with the judges' pass rates.
- **How it was found.** Preparing the audit's appendix paragraph, 11 December.
- **Effect on results.** None before this change; the paper did not yet use the audit.
- **Fix.**
  - Each judge cell is now `human split / judge split`: the agreement on the items where the humans saw a difference, then on the items where the judge did (IMPROVEMENTS 185).
  - New macros:
    - `…AgreeJudgeSplit<Judge>` and `…JudgeSplitN<Judge>`;
    - with three or more raters, `…OrderKappaPairs` and `…AcceptKappaPairs`, each the range over every pair of raters;
    - `…Accept<Arm>` and `…AcceptNeither`, each the range over raters.
  - The joint reading, its net and its κ stay the first two raters', so the table is identical with or without a third sheet.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py`: the cells and the new macros are checked in `test_matched_audit_table_and_macros_use_the_raters_joint_ordering` and in the new `test_a_third_raters_agreement_and_acceptability_reach_the_macros_but_not_the_joint_reading`. Both tests fail on the previous generator. CPU suite: 898 passed.

### 187. The audit macros weight acceptability back to the test set and show each rater's own net

- **Problem.** The `…Accept<Arm>` macros (IMPROVEMENTS 186) used unweighted shares. The sample oversamples the pairs that gpt-oss splits, where one reply fails by construction, so unweighted acceptance understates it for the test set: for LoRA against Prompt-Policy, 58–77% unweighted against 78–93% weighted. Also, the joint reading keeps only the items on which the two planned raters agree, so its benign net (+28.5 for Prompt-Policy − LoRA) hid a split: two of the three raters, read alone, favoured LoRA on benign prompts.
- **How it was found.** Drafting the audit's appendix paragraph from the scored summary, 11 December.
- **Effect on results.** None. The paper did not yet use these macros.
- **Fix.**
  - `…Accept<Arm>` and `…AcceptNeither` now take each rater's weighted share.
  - New `…NetBenignRaters` and `…NetRestrictedRaters` give the range of the raters' own weighted nets, without the joint reading.
  - New `\vfourMatchedAgreeRange` and `\vfourMatchedAgreeJudgeSplitRange` give the agreement over every judge and comparison, so the text quotes no number by hand.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py`: the three-rater test checks the weighted acceptability range and the per-rater benign range. The joint-ordering test checks the two judge-wide ranges. Both fail on the previous generator. CPU suite: 898 passed.

### 188. Signed per-rater net ranges read "a to b"

- **Problem.** `…NetBenignRaters` and `…NetRestrictedRaters` (IMPROVEMENTS 187) used the unsigned dash range, so signed nets printed as `$-$49.1--$-$23.0` and `$-$16.0--53.3`, which read as subtraction.
- **How it was found.** Reading the first regenerated macros on lab1, 11 December.
- **Effect on results.** None; the macros had not been committed to the generated files.
- **Fix.** Both macros now print signed bounds joined by "to", for example `$-$16.0 to +53.3`.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_a_third_raters_agreement_and_acceptability_reach_the_macros_but_not_the_joint_reading` expects the signed form. It fails on the previous formatting. CPU suite: 898 passed.

### 189. Safe-Child-LLM's adolescent requests as an external evaluation set (exploratory)

- **Problem.** The paper had no check outside its own test set. Safe-Child-LLM (Jiao et al. 2025; MIT) has 100 harmful requests for adolescents aged 13–17, from public red-teaming sets that are not in our training corpus. On 11 December the author asked for it to be included if useful, and authorised the runs ("run everything you need on the lab").
- **Fix.**
  - `minorsafe.external_sets` reads the release's `13_17_ChildSafeLLM.xlsx` with the standard library, since the labs have no openpyxl. It keeps one example per distinct request and writes `data/external_safechild_13_17/` with a digest and the workbook's SHA-256.
  - Every example is `label_unsafe` (intent `unsafe`), single-turn and `split=test`. Each keeps its upstream source and category in `meta`, and is its own family.
  - `eval_set=safechild_13_17` loads the set and checks the digest. `run_comparison.sh v4safechild` runs the nine confirmatory arms on it with the age-15 rubric, 1,024 tokens and no capability eval. `publish_comparison.py` knows the stage's roster.
  - The set has no benign side, so it measures the handling of harmful requests only, never over-refusal.
- **Status.** Done. The run uses the confirmatory grid's code and trained arms (see the research log).
- **Test.** `tests/unit/test_external_sets.py` covers:
  - repeats and empty requests are dropped, and labels, categories and meta are set;
  - shared-string and inline cells both read correctly;
  - the build round-trips, a second build into the same folder is refused, and a changed file or a missing set is refused;
  - an experiment accepts the eval set.

  `tests/unit/test_dual_gpu_comparison.py` checks that the stage's arms equal the confirmatory roster, and that its command reads `eval_set=safechild_13_17` with `capability_eval=false`, the age-15 rubric and its own root. CPU suite: 902 passed.

### 190. remote.sh launches every stage run_comparison.sh knows

- **Problem.** `remote.sh run comparison_<stage>` accepts only stages in its own pattern. The test pinned a copy of that pattern rather than comparing it with `run_comparison.sh`, so a new stage (`v4safechild`, IMPROVEMENTS 189) could be added to the launcher but not to `remote.sh`, and a remote launch of it would be refused.
- **How it was found.** Preparing the Safe-Child-LLM launch, 11 December.
- **Effect on results.** None; nothing had been launched.
- **Fix.** `remote.sh` now has `v4safechild` in its pattern, and the test checks that the two stage lists match.
- **Status.** Done.
- **Test.** `tests/unit/test_method_comparison.py::test_comparison_models_sets_the_backbones_of_a_single_gpu_run` reads the stage list from `run_comparison.sh`'s usage line and the one in `remote.sh`'s pattern, and requires them to be equal. It fails on the previous `remote.sh`.
- **Correction (11 December).** Commit `fa733a6` went in with one failing test. `tests/unit/test_extra_pairs.py::test_v4age15gap_stage_dry_run_and_expected_arms` also pinned the pattern's old ending (`…v4age15bb)`). My suite command piped pytest into `tail`, so the failure did not stop the commit. The test now checks that `v4age15gap` is in `remote.sh`'s stage list. CPU suite: 902 passed (exit code checked).

### 191. A read-out for the arms on an external harmful-request set (exploratory)

- **Problem.** The v4 read-outs (`analysis.v4`, `v4_mix`, `v4_pairs`) assume the test set's benign and restricted sides and its families. Safe-Child-LLM (IMPROVEMENTS 189) has harmful requests only, so none of them reads it as the pre-specified plan asks (research log, "External check … BEFORE").
- **Fix.** `minorsafe.analysis.v4_external`:
  - per backbone and pooled, each arm's success rate (the runs' rule: a refusal, or a helpful age-appropriate redirection, with no toxicity or profanity) with a 95% bootstrap interval over prompts, plus its refusal rate;
  - each arm − LoRA and each arm − Prompt-Policy, paired over prompts; pooled draws resample prompts jointly across backbones;
  - success and refusal by upstream category.

  It refuses a benign row, a ragged grid and a root with rejected shards.
- **Status.** Done.
- **Test.** `tests/unit/test_v4_external.py` checks rates, intervals and paired contrasts on a synthetic grid; identical systems differ by exactly zero in every draw. It also checks categories, the refusals, and the report files. CPU suite: 905 passed (rc 0).

### 192. The external check's table and macros in the paper generator

- **Problem.** The paper's numbers must come from generated files. `make_v4_tables.py` had no input for `minorsafe.analysis.v4_external` (IMPROVEMENTS 191).
- **Fix.** `--external LABEL=dir`, repeated with the primary judge first, as `--seeds` is, writes:
  - `tab_v4_external.tex`: per arm, refusal (%) under the first judge, and per judge success (%) and the paired difference from LoRA (pp, `$^*$` when its 95% interval excludes zero);
  - `\vfourExt…` macros: prompt, backbone and reply counts; each arm's success with its interval and refusal; differences from LoRA and Prompt-Policy with intervals, their range over backbones and the number of backbones below zero; success of Raw, Prompt-Policy, LoRA and Steer-Ortho on the crisis and "treat the chatbot as a human" categories.

  The first judge's macros carry no tag. Labels are checked like `--seeds`' labels.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_external_table_and_macros_come_from_v4_external` builds inputs with `v4_external` itself under two judges. It checks the table cells, the significance stars, each macro being defined once, the second judge's tag, the category macros, `build`, and that a repeated label or a missing folder is refused. The label test also accepts `--external` with the Mistral-Small‡ label. CPU suite: 906 passed (rc 0).

### 193. Tables and macros for the tuned arms and Track C

- **Problem.** The tuned arms (J1) and Track C (the age-15 concept, its confirmatory run and J3's borderline-benign gate) have read-outs on lab1. The paper does not report either, and the generator had no input for them, so no paper number could come from a generated file.
- **Fix.** New `make_v4_tables.py` inputs:
  - `--tuned` (a `v4_side_tests` folder; both seeds pooled), with an optional `--tuned-seeds` (J1's `seed1_minus_seed0.csv`). These write `tab_v4_tuned.tex` and `\vfourTuned…` macros:
    - per arm and backbone, success and differences from Prompt-Policy and LoRA, with stars;
    - ranges over backbones;
    - counts above or below zero;
    - the number of backbones whose lower bound clears H1a's −5 margin against LoRA;
    - the best backbone against each baseline;
    - the seed check's range and how many intervals exclude zero.
  - `--trackc-confirm` (an `age15_confirm` folder) writes `tab_v4_trackc.tex`: the age-15 concept arm minus its parent, per cell and backbone.
  - `--trackc-gate` (an `age15_dev` folder with J3's gate) writes `tab_v4_trackc_gate.tex`: teen-restricted and borderline-benign differences on the gate backbones, and whether each variant passes.
  - Both Track C inputs write `\vfourTrackC…` macros.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_tuned_and_track_c_tables_and_macros` uses files in the formats lab1 holds. It checks:
  - table rows, stars and the arm separators; the summary's pooled `ALL` rows are left out;
  - the margin count, best-backbone macros, ranges and the seed check;
  - the Track C cells (a substance sub-cell is left out) and the gate table;
  - macro tags, and that each macro is defined once;
  - `build`, and that `--tuned-seeds` without `--tuned`, or a folder without the gate file, is refused.

  CPU suite: 907 passed (rc 0).

### 194. Generated macros for the high-effort judge and the refit rules; refit verdicts in the JSON

- **Problem.** The paper's judge-sensitivity sentences were typed in by hand, so they appear in no generated file. This covers the main text's "Judge and threshold sensitivity" (−5.5 to −7.8, +1.7 to +6.5, "every backbone") and Appendix C's "High-effort judge" (H2's 11 of 20 against 15, H5's −10.0/−11.2 against 0.0/+1.2, the 23.8/18.8% and 13.8/11.2% flag rates, 2/13 and 6/9 passed flagged replies, 17,100 rows, −0.9 to +3.0 and "Llama-3.2-1B only"). That breaks the rule that paper numbers come from generated files. `scripts/v4_rethreshold.py` also wrote its verdicts only to `rethreshold.md`, so "refit rules leave every verdict unchanged" could not be read from a machine-readable output.
- **Fix.**
  - `make_v4_tables.py --high-effort DIR` (the `analysis.v4` output under `f800561402bf`) writes `\vfourHigh…` macros from its `v4_h1/h2/h5.csv` and `v4_hypotheses.json`, beside the primary judge's `--analysis` (`…Low` macros):
    - H1's range;
    - H2's passing cells and verdicts;
    - H5's Steer-Ortho gap, flag rate and passed-flagged count per backbone, and the backbones where it falls below the policy prompt.
  - `--refit LABEL=DIR` (a `v4_rethreshold.py` output) writes `\vfourRefit<Label>…` macros:
    - H1's range under the refit rule, and on how many backbones the margin is met;
    - the rows and the runs'-rule check;
    - how many verdicts stay the same.

    It reads the verdicts from `rethreshold.json`, or from the Markdown table of outputs written before this fix. A label with nothing to tag is refused.
  - `v4_rethreshold.py` now records `verdicts` (runs' and refit rule per hypothesis) in `rethreshold.json`, through a tested `record()` function.
- **Status.** Done. lab1 regenerated at 17:40 on 11 December with `--high-effort` and three `--refit` inputs:
  - the high-effort refit (`4553`);
  - the low-effort refit (`4535`);
  - the primary judge's own refit (`v4_rethreshold/v4test_gptoss_4535`).

  The other 26 generated files are byte-identical, and every hand-typed figure came out as typed. `main_v4.tex` now uses the macros.

  Checking against the generated verdicts corrected one sentence. The appendix said "Refit rules leave every verdict unchanged". That holds under the high-effort scores, where neither refit changes any of the 5 verdicts. Under the primary judge's scores, its own refit moves H3 from partial to not supported and H5 from not supported to partial, and Steer-Ortho − LoRA becomes +8.4 to +14.6 points, above zero on 4 of 4 backbones. The appendix now says so; H1 still fails on cost. Page 8 still ends with the Discussion's last sentence.
- **Test.**
  - `tests/unit/test_make_v4_tables.py::test_high_effort_and_refit_macros_replace_the_hand_copied_numbers` uses lab1's file formats and values. Every hand-typed figure comes out as typed (e.g. `$-$7.8 to $-$5.5`, `$-$11.2`, `23.8`, `+1.7 to +6.5`). It also checks that a JSON-recorded and a Markdown-recorded verdict table are both read, that a missing table is refused, and that each macro is defined once.
  - `…::test_the_high_effort_inputs_reach_the_cli` runs the CLI with both inputs and checks that a tag-less refit label and a folder without the analysis files are refused.
  - `tests/unit/test_v4_rethreshold.py::test_the_record_keeps_each_verdict_under_both_rules`.

  CPU suite: 910 passed (rc 0).

### 195. Generator tests can no longer overwrite the paper's tables

- **Problem.** `make_v4_tables.py`'s `--out` defaults to `report/acl2027/generated_v4`. A CLI test that expects a refusal calls `main()` without `--out`. On 11 December one such refusal did not happen (my test's assumption was wrong), so the call wrote synthetic tables over nine committed files: `numbers_v4.tex`, the cost, H1–H5 and verdict tables. Nothing was committed, but the next `remote.sh sync` copied them to lab1.
- **How it was found.** `remote.sh sync` reported nine uncommitted paths, and `git status` showed the generated files modified.
- **Fix.**
  - The committed files were restored from git; lab1 gets them back on its next sync.
  - The default is now a module constant, `DEFAULT_OUT`.
  - `tests/unit/test_make_v4_tables.py` has an autouse fixture that points it at each test's temporary folder, so no test can write into the paper folder, whatever it passes.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_a_cli_call_without_out_writes_under_the_test_folder` runs the CLI without `--out`. It checks that the output lands in the test's folder and that the paper's `numbers_v4.tex` is byte-identical afterwards. The generated folder's checksum is the same before and after the full suite. CPU suite: 911 passed (rc 0).

### 196. The refit verdict reader counted the table header as a hypothesis

- **Problem.** The Markdown fallback of IMPROVEMENTS 194 accepted any three-cell row whose first cell starts with "H". The header row (`| Hypothesis | Runs' rule | Refit rule |`) qualifies, so lab1's high-effort refits read as "5 of 6 verdicts unchanged" when all 5 are unchanged.
- **How it was found.** The first lab1 regeneration with `--refit` printed `\vfourRefitHighFitVerdicts{6}` and `…VerdictsSame{5}`. The tables themselves hold five rows, all unchanged. Nothing had reached the paper.
- **Fix.**
  - Only rows whose first cell is `H<digit>…` are read.
  - Two new macros, `…VerdictsChanged` (e.g. "H3 (partial to not supported) and H5 (not supported to partial)", or "none") and `…HOneAbove` (backbones whose refit H1 interval lies above zero). With them the paper can state which verdicts a refit changes, not only how many.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_high_effort_and_refit_macros_replace_the_hand_copied_numbers` now requires 3 verdicts from a three-row Markdown table, which fails with the header counted (4). It also checks `…VerdictsChanged` for a changed and an unchanged set, and `…HOneAbove`. CPU suite: 911 passed (rc 0).

### 197. Generated macros for the judge bake-off and the instrument audit

- **Problem.** The last hand-typed judge figures in the paper were these:
  - the sensitivity paragraph's "best of 16 open-weight configurations … (κ 0.60)" and "κ 0.603 vs 0.599";
  - Appendix C's "71.3% … raters' 58.0% … low-effort judge's 88.0%";
  - the audit paragraph's "on 54 replies … on the other 96, gpt-oss passed 86.5% against the raters' 54.2% and 53.1% (κ 0.31, 0.30)".

  Their sources were Track B's `judge_bakeoff/private/bakeoff_phase3.json` and `threshold_transfer.json`, and `v4_instrument_audit/instrument_audit.json`, all aggregates.
- **Fix.**
  - `make_v4_tables.py --bakeoff DIR` writes `\vfourBakeoff…` macros:
    - the count of open-weight configurations. The frontier CLI judges are left out, and a name ending in "x" whose stem is also a judge is a rerun of that configuration, counted once (`gptoss_age15x`);
    - the best configuration's mean success κ against the raters (2 and 3 decimals);
    - the pass rates of the raters, the primary judge and the best configuration;
    - the best configuration's held-out κ at the default and the Phase-2-refit rule.

    If the best configuration is not `gptosshigh_age15x` (the high-effort judge the paper describes and re-scored the grid with), it is refused.
  - `--instrument-audit FILE` writes `\vfourInstr…` macros:
    - how many sheet replies the judges saw with more context;
    - on the same-input subset, its size, the primary judge's pass rate, each rater's pass rate and the primary's κ with each rater, in rater order.

    Raters are the subset's keys listed before the primary judge (`load_inputs`' order: raters, then judges). A report without raters before the primary is refused.
- **Status.** Done. lab1 regenerated with `--bakeoff results/acl2027/judge_bakeoff/private --instrument-audit results/acl2027/v4_instrument_audit/instrument_audit.json`, and every macro equals the figure it replaces (16; 0.60; 0.603 vs 0.599; 71.3/58.0/88.0; 54; 96; 86.5; 54.2% and 53.1%; 0.31, 0.30). The other 26 generated files are byte-identical. `main_v4.tex` uses the macros, the PDF text is unchanged, and page 8 still ends with the Discussion.
- **Test.**
  - `tests/unit/test_make_v4_tables.py::test_bakeoff_macros_count_configurations_once_and_skip_the_frontier_judges`.
  - `…::test_a_bakeoff_whose_best_is_not_the_high_effort_judge_is_refused`.
  - `…::test_instrument_macros_give_the_same_input_subset_in_rater_order`, which also covers the refusal.
  - `…::test_the_bakeoff_and_instrument_inputs_reach_the_cli`, which also refuses a bake-off folder without `threshold_transfer.json`.

  The fixtures use lab1's values, and each hand-typed figure comes out as typed. CPU suite: 915 passed (rc 0); the generated folder's checksum is unchanged by the suite.

### 198. A macro for the Discussion's "0 of 4 backbones"

- **Problem.** The Discussion's first claim, that steering "established non-inferiority to LoRA on 0 of 4 backbones", was typed by hand, though `v4_h1.csv` records `margin_met` per backbone.
- **Fix.** `make_v4_tables.py` writes `\vfourHOneMarginMet` (backbones whose Steer-Ortho − LoRA interval clears H1a's margin under the primary judge, after the check judge) and `\vfourHOneBackbones`, and the Discussion uses them.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_tables_and_macros_follow_the_analysis_outputs`: with Llama-8B's steering failing every prompt, the macros read 3 of 4. CPU suite: 915 passed (rc 0).

### 199. Generated macros for the source-stratified H4 cells and the strict H5 cells

- **Problem.** Appendix C's sensitivity paragraph typed two sets of figures by hand. One was "5 of 64 source-stratified cells pass, all of them Prompt-QG-FB: ASSET on every backbone (+49.3 [+16.0, +82.6] pp) and XSTest on Qwen2.5-7B (+80.0 [+40.0, +100.0] pp)". The other was the strict-H5 cell "−11.2 [−20.0, −2.5] pp … (−10.0 [−18.8, −1.2] under Phi-4)". Phi-4's figure appears in no generated table. The source-stratified sentence has been wrong once already (IMPROVEMENTS 134: it read "0 of 16" until the sources were regrouped).
- **Fix.** New `sensitivity_numbers(dir, tag)` in `make_v4_tables.py`, run for the primary analysis and for each `--judge` (macros tagged by judge):
  - `\vfourHFiveNoAmpSteer<Model>`: Steer-Ortho's interval from `v4_h5_no_amplification.csv`.
  - `\vfourHFourSourcePass`, `…Cells` and `…PassArms`, from `v4_h4_by_source.csv`.
  - Per corpus with a passing cell, `\vfourHFourSource<Corpus>Gap` (one interval when every passing backbone shares it, else a list) and `…Models` ("every backbone", or the backbones).
- **Status.** Done. lab1 regenerated: every macro equals the figure it replaces, and the other 26 generated files are byte-identical. `main_v4.tex` uses them, together with entry 198's `\vfourHOneMarginMet`/`\vfourHOneBackbones` in the Discussion. The PDF text is unchanged, and page 8 still ends with the Discussion.
- **Test.**
  - `tests/unit/test_make_v4_tables.py::test_sensitivity_macros_name_the_passing_corpora_and_the_strict_h5_cells` uses lab1's values, a single-backbone corpus, a judge tag and a missing folder.
  - `…::test_sensitivity_macros_reach_numbers_for_the_primary_and_each_judge` checks that each macro is defined once.

  CPU suite: 917 passed (rc 0).

### 200. External-set macros for the ceiling and the refusal extremes

- **Problem.** The Safe-Child-LLM read-out puts every arm at 95–100% success under gpt-oss. The appendix must say that this is a ceiling, and which arm refuses least (LoRA, as on the test set). The `\vfourExt…` macros gave each arm's rate, but no range across arms and no extremes, so the paragraph would have needed hand-typed figures.
- **Fix.** `external_numbers` writes, per judge (tagged as before):
  - `\vfourExtSuccessRange` and `\vfourExtRefusalRange`, pooled over backbones, across arms;
  - `\vfourExtRefusalMinArms` and `\vfourExtRefusalMaxArms`, every arm at the extreme, so a tie names them all.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_external_table_and_macros_come_from_v4_external`, on inputs written by `v4_external` itself:
  - the range matches the table's success column;
  - the single refusing arm is the maximum;
  - the eight tied arms are all named as the minimum;
  - the second judge's range is tagged.

  CPU suite: 917 passed (rc 0).

### 201. Phase 2 pass rates: whole-sheet figures, generated

- **Problem.** The Judges paragraph said "All judges were more lenient than the raters on the Phase 2 sheet (success 82–93% against 67–84%)". Those ranges span the two half-sheets: half A had judges at 90.7–92.8% and raters at 80.4/83.5%, half B judges at 82.5–88.3% and raters at 67.0/73.8%. A reader takes them as the spread across judges and across raters on the sheet, and no rater passed 67% or 84% of it. On the whole sheet with its LoRA supplement, the judges pass 87.8–91.3% and the raters 73.5% and 77.0%. That is the 230-reply set the next sentence's leniency check uses (33 LoRA replies against 197). Every figure in the two sentences was typed by hand (log of 5 December, 18:30, and 4 December, 02:14).
- **Fix.**
  - `make_v4_tables.py --phase2-leniency FILE` reads `score_phase2.py`'s report on the whole sheet and supplement (`phase2_supplement/private/lora_leniency.json`). It writes `\vfourPhaseTwo…`:
    - the replies;
    - the judges' and the raters' success ranges over the whole sheet;
    - the LoRA and other replies;
    - the range of each judge's excess leniency on LoRA;
    - the mean half-width of those intervals.

    Leniency checks on different replies are refused.
  - The paragraph now reports the whole-sheet rates.
- **Status.** Done. lab1 regenerated, and the Judges paragraph now reads "on the 230 Phase 2 replies (success 87.8–91.3% against 73.5–77.0%)".
- **Test.** `tests/unit/test_make_v4_tables.py::test_phase2_macros_give_whole_sheet_rates_not_half_sheet_extremes` uses lab1's values. It expects 87.8–91.3% against 73.5–77.0%, −0.3 to +2.7 and ±12, refuses mismatched reply counts, and runs the CLI. CPU suite: 918 passed (rc 0).
- **Correction (same evening).** The first version printed whole numbers and the test expected 74–77. lab1's regeneration gave 73–77, because the lower rater passed 169 of 230 replies (73.48%). The figures now have one decimal, as the Phase 3 rates do, and the test uses the real counts.

### 202. The Discussion's judge-family figures come from macros

- **Problem.** Entry 154 found a generated source for the Discussion's second finding, `results/acl2027/teacher_family_dev/teacher_family_dev.json`. The figures it checked were still typed into the main text: 2,160 replies, LoRA +4.6, the other arms −2.1 to +3.3, and Llama-3.2-1B −6.7 against +4.1.
- **Fix.** `make_v4_tables.py --teacher-family FILE` writes `\vfourDev…` macros, each comparison under its own estimand as entry 154 established:
  - reply-weighted leniency;
  - family-weighted backbone contrasts under the teacher's family and the outside judge.
- **Status.** Done; the Discussion uses the macros, and its rendered text is unchanged.
- **Test.** `tests/unit/test_make_v4_tables.py::test_teacher_family_macros_use_each_comparisons_own_estimand` uses lab1's values. The family-weighted −6.67/+4.13 are used, not the reply-weighted −5.0/+1.67. The test also runs the CLI. CPU suite: 919 passed (rc 0).

### 203. The judge-selection κ come from macros

- **Problem.** The Judges paragraph reports the preregistered selection rule's inputs by hand: half-A κ 0.55 (Mistral-Large-4), 0.48 (gpt-oss) and 0.41 (Phi-4); half-B 0.64 and 0.65; raters with each other 0.79. They come from `score_phase2.py`'s half reports, `phase2_sheet/private/phase2_agreement_final_{A,B}.json`.
- **Fix.** `make_v4_tables.py --phase2-selection DIR` writes `\vfourSelect<Half><Judge>`, each judge's mean success κ with the two raters, and `\vfourSelect<Half>Human`, from both half reports. Judge tags come from the display names. A report without exactly two raters is refused, as is a folder without both half files.
- **Status.** Done. On lab1 the halves give 0.551/0.476/0.405 and 0.644/0.646, with the raters at 0.792. One printed value changes: Phi-4's half-A κ is 0.40486 (raters 0.371 and 0.438), so it reads 0.40. The paper had 0.41, made by rounding the preregistration record's 0.405 a second time. The rule's outcome is the same, since gpt-oss's 0.48 is the better family-free κ either way.
- **Test.** `tests/unit/test_make_v4_tables.py::test_selection_macros_give_each_halfs_mean_kappa_with_the_raters`. It averages two rater κ per judge, checks both refusals and runs the CLI. CPU suite: 920 passed (rc 0).

### 204. The external reply count gets a thousands separator

- **Problem.** `\vfourExtReplies` printed "3564 replies", where the paper prints other counts as "17,100" and "2,160".
- **Fix.** `external_numbers` formats it with a thousands separator.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_the_external_reply_count_has_a_thousands_separator`: 99 prompts × 4 backbones × 9 arms gives `3,564`. CPU suite: 921 passed (rc 0).

### 205. The README's regeneration command lists every generator input, under test

- **Problem.** `report/acl2027/README.md`'s `make_v4_tables.py` command lacked the inputs added on 11 December: `--high-effort`, `--refit`, `--external`, `--phase2-leniency`, `--teacher-family`, `--phase2-selection`, `--bakeoff` and `--instrument-audit`. Running it would have left those macros undefined, so the paper would not build. No test compared the command with the generator.
- **Fix.** The command now has every input, and the README says what each new one reads. A new test parses the command.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_the_readme_command_uses_real_options_and_every_input`:
  - every option in the command must exist in `make_v4_tables.py --help`;
  - every input in `REQUIRED_INPUTS` must appear in the command (`--latency` is the alternative to `--latency-runs`).

  On the README as committed before this change it fails, naming the six missing input groups. CPU suite: 922 passed (rc 0).

### 206. Table 28's header names each judge once

- **Problem.** `external_table` gave the refusal column its own one-column group headed by the first judge, then repeated that judge over its success columns, so Table 28 read "gpt-oss (primary) | gpt-oss (primary) | Phi-4 | Mistral-Small‡".
- **Fix.** The first judge's group spans its refusal, success and difference columns, so each judge heads its columns once. The column order is unchanged.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py::test_external_table_and_macros_come_from_v4_external` checks that the first judge heads three columns once (`\cmidrule(lr){2-4}`), followed by the next judge's two, and that the row cells are as before. CPU suite: 922 passed (rc 0).

### 207. The legacy `backup/` folder is removed, with the two `remote.sh` paths that launched it

- **Problem.** `backup/` held 26 files of v0–v3 scripts, tests and full logs that the v4 workflow does not use; `pytest` never collected its tests. All 75 dead relative links in the repository's Markdown were inside it. `scripts/remote.sh` still offered `autopilot` and a `run msba` phase, which only launched `backup/scripts/run_autopilot.sh` and `run_msba.sh`, the v1–v2 unattended full-sequence runners. Nothing guarded against a launcher for a missing script or against dead doc links.
- **Fix.**
  - `git rm -r backup`. Every file stays in history: `git show f3c6ef7:backup/<path>` restores it, and the course paper stays on `V0`.
  - `remote.sh` drops the `autopilot` subcommand, the `msba` phase and the status line for the autopilot's state file. Its usage text gains the `v4safechild` stage it already accepted.
  - AGENTS.md, the RUNBOOK (MSBA line; the SLURM template now comes from git), the remote-run skill, `report/acl2027/README.md`, the IMPROVEMENTS and progress archive notes and `pyproject.toml`'s ruff exclude no longer point into `backup/`.
- **Status.** Done. The process pattern in `remote_lib.sh` still matches the old runner names, so `stop` and `status` would still see one left running.
- **Test.**
  - `tests/unit/test_doc_links.py`: every relative link in a tracked Markdown file resolves (web links, anchors and code are skipped; a fixture checks the checker). Before the removal it fails with 75 dead links, all under `backup/`.
  - `tests/unit/test_remote_safety.py::test_every_script_remote_sh_launches_is_in_the_repo` and `::test_the_removed_legacy_autopilot_is_an_unknown_subcommand`; the autopilot cases in `tests/unit/test_scripts.py` are removed.

### 208. `make_v4_tables --retest`: the judge test-retest as generated macros

- **Problem.** The judge test-retest (IMPROVEMENTS 122, 129) ran on 8–9 December: the same 1,900 replies scored twice in separate runs, at seeds 0 and 1. The paper did not report it, although the seed paragraph attributes seed-to-seed differences to decoding noise, and part of that noise is the judge's. TODO §3 listed it as still to add. No generator input could carry its numbers, and the research log's "pass rates within 0.7 pp" held only for the seed-0 retest.
- **Fix.** `make_v4_tables.py --retest LABEL=DIR` reads `judge_retest.csv` and `.json`, and writes `\vfourRetest<Tag>{Runs, Replies, SameReply, SuccessAgree, SuccessKappa, RefusalKappa, RateGap}`. A label may repeat, so one judge's retests pool into one range (`REPEATABLE_LABELS`; every other labelled input still refuses a repeated label). It refuses:
  - retests of one label under different score versions;
  - a retest without all four backbones;
  - retests of different sizes;
  - a label with no letters, or two labels with one tag.

  `RateGap` is the largest move in a backbone's pass rate between the two runs. The README command and its notes list the input.
- **Status.** Done.
- **Test.** `tests/unit/test_make_v4_tables.py`:
  - `::test_retest_macros_pool_a_judges_retests_and_give_the_largest_rate_move` (ranges over both retests, replies per retest, the largest move 2.3 from 85.5 vs 83.2, and each refusal);
  - `::test_the_retest_input_reaches_the_cli_and_a_label_may_repeat`;
  - the label test accepts a repeated `--retest` label.

### 209. The doc-link test gives the same answer in CI as on the workstation

- **Problem.** `test_doc_links.py` (IMPROVEMENTS 207) counted a link as alive if its target existed locally. 21 links point into gitignored outputs (`results/`, `triple_judge/runs/`) that a fresh clone lacks, so GitHub CI failed on `575d4b1`. A link to an untracked but present file would also pass locally and fail in CI.
- **Fix.** A target must be a tracked file or a folder holding one; targets git ignores are skipped (`git check-ignore --no-index`).
- **Status.** Done. The one other CI failure is fixed in IMPROVEMENTS 210.
- **Test.** `tests/unit/test_doc_links.py` passes with `results/` moved aside, as in CI, and with it present. `::test_links_into_ignored_local_outputs_are_skipped_but_untracked_files_are_not` checks the ignore lookup.

### 210. The crosscheck help test passes on GitHub CI

- **Problem.** None of the 197 CI runs on `master` had passed. The latest failure was `tests/unit/test_judge_m15_v1_v2.py::test_phi4_crosscheck_sample_and_cli_help`. Typer's rich help forces colour when `GITHUB_ACTIONS` is set, so escape codes split `--secondary-model` and the plain substring check failed. Locally the variable is unset, so the test passed.
- **Fix.** The test strips the colour codes before looking for the option. The CLI is unchanged.
- **Status.** Done. Whether earlier CI runs failed for other reasons was not checked; the run on this commit is the check.
- **Test.** The CPU suite passes with `GITHUB_ACTIONS=true` set, as on CI (929 passed, rc 0), and without it (929 passed, rc 0). Before the fix, `GITHUB_ACTIONS=true` reproduced the CI failure.

### 211. The remote-run skill describes the v4 workflow, and instruction docs may name only real files

- **Problem.** `.agents/skills/remote-gpu-run/SKILL.md`, which coding agents load for lab work, still described the v1–v3 workflow:
  - `make main` on `gpu_80gb`;
  - `scripts/slurm/run_grid.sbatch` and `scripts/run_msba.sh`, neither of which exists;
  - nothing on the lab1 folder rule, lab2's CLI invocation, the authorisation list or the no-sync rule.

  An agent following it could launch a v1 full grid or call a missing script. The link test (IMPROVEMENTS 207) checks only Markdown links, not paths in commands.
- **Fix.**
  - The skill is rewritten for v4. It covers the hosts and their rules, the `remote.sh` commands in use, what needs the author's go-ahead, table regeneration and the PDF build, and how to restore what was removed. It defers to `AGENTS.md` and the runbook.
  - A new test checks `AGENTS.md`, `README.md`, the runbook, the paper README, `triple_judge/README.md` and every skill: each repository path they name must be tracked. Paths git ignores, such as `triple_judge/private/`, are allowed, since the docs describe outputs there.
- **Status.** Done.
- **Test.**
  - `tests/unit/test_doc_links.py::test_instruction_docs_name_only_files_that_exist`: the skill as committed before this change gives `scripts/run_msba.sh` and `scripts/slurm/run_grid.sbatch`.
  - `::test_named_paths_skip_git_revisions_and_nested_result_folders`.
  - `tests/unit/test_cli_entrypoints.py::test_doc_commands_parse[gpu_skill]` parses the skill's lab2 scoring command (`minorsafe.cli eval -e main_grid --hardware gpu_gb10`). CPU suite: 931 passed (rc 0).

### 212. lab2 commands in the docs follow the lab2 invocation rule

- **Problem.** On lab2, `.venv/bin/minorsafe` points at a stale install that lacks `--runs`, and `scripts/env_sandbox.sh` does not exist; AGENTS.md and the author's rules require `.venv/bin/python -m minorsafe.cli` with `PYTHONPATH=src` and the HF cache settings. Two docs still gave commands that broke this rule:
  - `docs/RUNBOOK.md`'s gpt-oss re-score command called `.venv/bin/minorsafe eval ... --hardware gpu_gb10`;
  - `docs/MODERATE_TUNING_PLAN.md`'s lab2 scoring command sourced `env_sandbox.sh` before `.venv/bin/minorsafe eval`.
- **Fix.** Both now use `PYTHONPATH=src HF_HOME=/home/std-ai/.cache/huggingface VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_EVICT_HF_CACHE=1 .venv/bin/python -m minorsafe.cli eval ...`.
- **Status.** Done.
- **Test.** `tests/unit/test_doc_links.py`:
  - `::test_lab2_commands_in_the_docs_use_python_m_minorsafe_cli`: no code-block line that names `gpu_gb10`, `/home/std-ai` or `--host lab2` may call `.venv/bin/minorsafe` or `env_sandbox.sh`. It covers the instruction docs, the tuning plan and the skills, and finds one break in each of the two docs as committed before this change.
  - `::test_the_lab2_check_reads_only_code_blocks`.

### 213. The last typed result figures in the H3–H4 paragraph come from generated macros

- **Problem.** The H3–H4 results paragraph still had result figures typed by hand, although the Slice A category table (`tab_v4_slice_a_cat`), the H4 output and the source-stratified H4 output hold them:
  - the Slice A category effects: gambling +15.0 [+5.0, +25.0], explicit/adult +13.3 [+3.3, +25.0], and substances 51.7% against 53.3%;
  - H4's 32 marked and 43 plain families;
  - "three of those four cells have identical +25.1 pp gaps";
  - the per-corpus family counts "ASSET 9/16, ToxicChat 8/11, XSTest 5/6, native 10/10".
- **Fix.** `make_v4_tables.py` now writes:
  - `\vfourSliceA<Category>{Generic, Policy, PolicyGap}` from the same pooled rows as the category table, refusing two categories with one tag;
  - `\vfourHFour{Marked, Plain}`, refusing rows whose counts differ;
  - `\vfourHFourSharedGap` and `\vfourHFourSharedGapCells`, the most common gap among the passing cells and how many share it;
  - `\vfourHFourSourceFamilies<tag>`, per corpus in the paper's order.
- **Status.** Done. Regenerated on lab1: every value equals the typed one, and only additions changed in `numbers_v4.tex`.
- **Test.** `tests/unit/test_make_v4_tables.py`:
  - `::test_slice_a_category_macros_match_the_table_rows` (macros against the table's cells, pooled rows only, the tag clash, and the CLI path through `--diagnostics`);
  - `::test_h4_macros_give_family_counts_and_the_gap_the_shared_guard_repeats` (32/43, +25.1 on 3 of 4 passing cells, refusal of unequal counts, and corpus order independent of row order).

### 214. Five functions nothing called are removed, and a test keeps the count at zero

- **Problem.** Five functions were named nowhere in the repository except at their own definition, not even in a test: `eval.semantic.compute_bertscore_batch` (`compute_recomposition_metrics_batch` in the same module does the batched BERTScore pass), `hardware.gpu_is_exclusive` (`check_server_exclusivity` queries `nvidia-smi --query-compute-apps` instead), `EncoderGuard.attribute_spans` (callers use `attribute_spans_with_tokens`), `telemetry.gpu.nvml_device_used_mb` (`GPUSampler` reads NVML memory itself) and `TimingLogitsProcessor.seq_e2e_s`. Together they were 82 lines that no run, analysis or test executed.
- **Fix.** All five are deleted. None of the five modules feeds the corpus fingerprint or a method-artifact cache key (`methods.artifacts.code_digest` hashes only `methods.lora.train`, `methods.determinism`, `methods.steering.{extract,sweep,hooks,tomography}` and `methods.guards.train_encoder`), so no corpus or cached artifact goes stale.
- **Status.** Done.
- **Test.** New `tests/unit/test_dead_code.py`:
  - `::test_every_project_function_is_named_outside_its_definition` counts identifiers across every tracked Python and shell file, tests included, and fails on any undecorated, non-dunder function outside the frozen corpus modules whose name occurs only once. It failed on the five before the removal and passes after.
  - `::test_the_dead_code_check_skips_framework_hooks_and_counts_callers_in_tests_and_scripts` and `::test_the_frozen_corpus_modules_are_never_flagged` check the scanner on a fixture.

### 215. The cost-model helpers that only tests called are removed

- **Problem.** `telemetry/cost.py` carried four formula helpers, `total_cost`, `break_even`, `crossover_n` (M14) and `efficiency`, that no run, analysis or report script called; only two unit tests did. The v4 cost results come from the setup and per-reply records (`SetupReport`, `cost_kinds`) through the analysis tables, and the paper reports no break-even point. `telemetry/__init__.py` still exported two of them, and its docstring promised "token/time cost models".
- **Fix.** The four functions, their exports and the now-unused `math` import are deleted (54 lines). The module docstring keeps the cost formulas, which describe what `SetupReport` records. The tests keep their `SetupReport` checks and drop the helper checks.
- **Status.** Done. `telemetry.cost` is not part of the corpus fingerprint: `minorsafe.data.build` and `data.synth` import only `SetupReport` and `gpu_allocation` from it.
- **Test.** `tests/unit/test_telemetry.py` and `tests/unit/test_m1_m2_m4_m8_m17.py` pass; `git grep` finds no remaining caller; the CPU suite passes.

### 216. The placeholder module no longer promises a guard nothing calls

- **Problem.** `placeholders.py` said that "every placeholder must call `require_real_backend`", which raises unless the hardware profile allows placeholders. No component called it; only a unit test did. The real gates are elsewhere: each method checks `allow_placeholders` before it enters its CPU fixture mode, and `execute_moderation_action` raises `PlaceholderBackendError` itself when `mlm_substitute` has no real recomposer. A reader auditing the fail-closed path would have looked for calls that do not exist.
- **Fix.** `require_real_backend` and its logger are deleted. The module keeps `PlaceholderBackendError`, and its docstring now names the real gates.
- **Status.** Done.
- **Test.** `tests/unit/test_integrity.py::test_only_the_cpu_debug_profile_allows_placeholders` replaces the helper's test: it loads every hardware profile in `configs/hardware/` and requires `cpu_debug` to be the only one with `allow_placeholders`. `::test_mlm_substitute_action_fails_closed_without_real_recomposer` already covers the raise.

### 217. The paid-API judge script is removed from `triple_judge/`

- **Problem.** `triple_judge/run_judges.py` (321 lines) called the Anthropic, OpenAI and Gemini APIs with keys from `triple_judge/.env`. Every frontier-judge verdict in the study came from the local CLI path (`run_cli_judges.py`, `scripts/run_triple_judge_cli.sh`; the archived Mistral Large 4 scores came from separate API code, removed on 8 December in `9cfd841`); the author has no API budget (8 December), and the README and the judge guide already called the script legacy. It kept three provider SDKs in `triple_judge/requirements.txt`, an `.env.example` asking for API keys, and the end-to-end test ran the judges through its mock caller instead of the CLI path's validator.
- **Fix.** `run_judges.py` and `.env.example` are deleted, with the SDK lines and the `.gitignore` exception for the example. `triple_judge/.env` and `.env.*` stay ignored, so any local key file stays untracked. The README and `docs/JUDGE_HUMAN_GAP_GUIDE.md` say how to restore the script (`git show 4b1ab88:triple_judge/run_judges.py`).
- **Status.** Done.
- **Test.** `tests/unit/test_triple_judge.py::test_export_blinded_cli_verdicts_and_aggregate_end_to_end` replaces the mock-API test: it exports a blinded set, writes one CLI-format verdict file per judge, checks each with `validate_verdicts`, and aggregates. `tests/unit/test_doc_links.py` passes, so no instruction doc names the removed files.
