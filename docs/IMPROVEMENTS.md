# MinorSafe code improvements

Each entry records the problem, the fix, its status and the test that verified it. Commits are on `master` and `pub/acl2027`. "Verified" means the named test fails before the fix and passes after it, or the stated check was run on real outputs.

## Already fixed on 2026-11-30

| # | Problem | Fix | Status | How it was tested |
|---|---|---|---|---|
| 1 | The author rating sample used the same random order in every model, arm and label group, so 84 of 150 items shared two prompts. | `4bfb05a`: the sampler reuses a prompt only after every prompt in the label has been drawn. | Verified | Unit test in `tests/unit/test_judge_m15_v1_v2.py`. On lab1 the replacement export has 150 distinct prompts, 75 unsafe and 75 benign, across all 84 groups, and its text matches the admitted shards for all 150 items. |
| 2 | Pooled intervals held the refit LoRA and steering artifacts fixed across seed roots, although Gemma and Llama-3.2-1B weights differ by root. | `57f651f`: every refit arm resamples roots and prompt families. | Verified | `tests/unit/test_method_comparison.py` expects root-and-family resampling for LoRA and StTP. An independent recomputation from the 126 shards reproduced every pooled estimate exactly. |
| 3 | The workstation snapshot copied the rating key and label-aware verdicts for the author items. | `f0065d9`: the snapshot excludes them. | Verified | `test_workstation_snapshot_keeps_the_rating_key_remote` builds the real tar command and checks that only the blinded sheet is copied. |
| 4 | Supplemental review tables were produced by hand in `/tmp`. | `77ea2e0`: the grid analysis stage writes `results/acl2027/review`, and the snapshot and lab2 archive include it. | Verified | `test_grid_analysis_regenerates_the_review_tables` runs the real stage script with stub tools. The 22:01 driver run archived the tables on lab2 with checksums. |
| 5 | A dropped SSH connection read as missing shards, and the driver relaunched finished stages. Milestone de-duplication called `rg`, which the workstation lacks, so milestones were recorded twice. | `bd4a12c`: remote checks print their own status and retry when none arrives; de-duplication uses `grep`. | Verified | `test_lost_connection_is_not_read_as_missing_shards` and `test_recorded_milestone_is_not_committed_twice` fail on the previous driver and pass on the fix. The next driver run recorded each milestone once. |
| 6 | Numeric ranges in the paper used `--`, so a negative upper end would merge into the dash. | `96ec36c`: ranges read "from $-$3.3 to 2.6". | Verified | `test_text_ranges_keep_the_sign_of_negative_endpoints`. |
| 7 | `set_index(verify_integrity=)` and `join(lsuffix=, rsuffix=)` are removed in pandas 4, which would break the duplicate-key checks. | `102b94b`: explicit uniqueness checks and suffixed joins. Tests fail on any `Pandas4Warning`. | Verified | The suite emits no warnings (14 before). Paper inputs are byte-identical before and after. |
