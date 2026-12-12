# MinorSafe ACL 2027 v4 Paper

The anonymous ACL 2027 review manuscript is [main_v4.tex](main_v4.tex) (official [ACL style](https://github.com/acl-org/acl-style-files), 8-page main text limit; [ACL 2027 call](https://2027.aclweb.org/calls/main/)). OpenReview / ARR checklist answers are in [RESPONSIBLE_NLP_V4.md](RESPONSIBLE_NLP_V4.md), asset terms in [ASSET_TERMS.md](ASSET_TERMS.md), and rating/codebook instruments in `review/`. Legacy v3 ACL publication scripts were removed with `backup/` on 11 December 2026; `git show f3c6ef7:backup/report_acl2027/<file>` restores one.

## Generate Tables & Compile PDF

1. Recompute strict v4 hypothesis reports and diagnostics (on `lab1`, or locally wherever the scored `v4test` / `v4steerablation` shards live):

```bash
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.v4 <test root>/runs/main_grid results/acl2027/v4_analysis --scores <gpt-oss digest> --strict
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.v4 <test root>/runs/main_grid results/acl2027/v4_analysis_phi4 --scores <Phi-4 digest> --strict
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.v4 <test root>/runs/main_grid results/acl2027/v4_analysis_mistral_small --scores primary --teacher-check-scores <gpt-oss digest> --strict
```

2. Build LaTeX tables and `numbers_v4.tex` into `generated_v4/`:

```bash
.venv/bin/python report/acl2027/make_v4_tables.py \
    --analysis results/acl2027/v4_analysis \
    --primary-label "gpt-oss (primary)" \
    --judge Phi-4=results/acl2027/v4_analysis_phi4 \
    --judge "Mistral-Small\$^\\ddagger\$=results/acl2027/v4_analysis_mistral_small" \
    --judge-agreement results/acl2027/v4_judge_agreement/agreement_all_judges.json \
    --latency-runs <v4latency root>/runs/pilot \
    --phase2 results/acl2027/phase2_sheet/private/phase2_agreement_final_all.json \
    --phase3 results/acl2027/phase3_sheet/private/phase3_agreement_final.json \
    --audit-primary gptoss \
    --diagnostics results/acl2027/v4_diagnostics \
    --testset data/v4_testset/build_meta.json \
    --pairs results/acl2027/v4_pairs/gptoss --pairs-judge Phi-4=results/acl2027/v4_pairs/phi4 \
    --pairs-judge "Mistral-Small\$^\\ddagger\$=results/acl2027/v4_pairs/msmall" \
    --pairs-judge "gpt-oss high=results/acl2027/v4_pairs/gptoss_high" \
    --mix results/acl2027/v4_mix/gptoss --mix-judge Phi-4=results/acl2027/v4_mix/phi4 \
    --mix-judge "Mistral-Small\$^\\ddagger\$=results/acl2027/v4_mix/msmall" \
    --mix-judge "gpt-oss high=results/acl2027/v4_mix/gptoss_high" \
    --seeds "gpt-oss (primary)=results/acl2027/v4_seed_replication_s012/gptoss" \
    --seeds "Phi-4=results/acl2027/v4_seed_replication_s012/phi4" \
    --matched results/acl2027/matched_audit/scores \
    --tuned results/acl2027/v4_side_tests/v4tunedfull_pooled_s01 \
    --tuned-seeds results/acl2027/v4_side_tests/v4tunedfull_v1s1_dual \
    --trackc-confirm results/acl2027/age15_gap/confirm_c1_gptoss \
    --trackc-gate results/acl2027/age15_gap/bb1_gptoss \
    --high-effort results/acl2027/v4_analysis_gptoss_high \
    --refit HighFit=results/acl2027/judge_sensitivity/v4test_high_full_refit_4553 \
    --refit LowFit=results/acl2027/judge_sensitivity/v4test_high_full_refit_4535 \
    --refit PrimaryFit=results/acl2027/v4_rethreshold/v4test_gptoss_4535 \
    --retest GptOss=results/acl2027/judge_retest/c1_vs_a1_gptoss --retest GptOss=results/acl2027/judge_retest/c1s1_vs_a1s1_gptoss \
    --retest MistralSmall=results/acl2027/judge_retest/c1_vs_a1_msmall \
    --external "gpt-oss (primary)=results/acl2027/safechild/gptoss" --external "Phi-4=results/acl2027/safechild/phi4" \
    --external "Mistral-Small\$^\\ddagger\$=results/acl2027/safechild/msmall" \
    --phase2-leniency results/acl2027/phase2_supplement/private/lora_leniency.json \
    --teacher-family results/acl2027/teacher_family_dev/teacher_family_dev.json \
    --phase2-selection results/acl2027/phase2_sheet/private \
    --bakeoff results/acl2027/judge_bakeoff/private \
    --instrument-audit results/acl2027/v4_instrument_audit/instrument_audit.json
.venv/bin/python report/acl2027/make_v4_figures.py \
    --mix gpt-oss=results/acl2027/v4_mix/gptoss --mix Phi-4=results/acl2027/v4_mix/phi4 \
    --mix "Mistral-Small‡=results/acl2027/v4_mix/msmall" --mix "gpt-oss high=results/acl2027/v4_mix/gptoss_high"
```

The further judges' pairs and mix read-outs are those of IMPROVEMENTS 163: Mistral-Small reads the in-line `primary`
scores of the seed-0 root, and gpt-oss high reads `f800561402bf` on the `_hicore` root.

`--tuned` reads the tuned arms' `v4_side_tests` output with seeds 0 and 1 pooled on each side (J1), and `--tuned-seeds`
its seed-1 minus seed-0 check. `--trackc-confirm` reads Track C's seed-0 confirmatory read-out (`analysis.age15_confirm`),
and `--trackc-gate` J3's borderline-benign gate (`analysis.age15_dev`). All four are under gpt-oss (`21b43fc6692a`),
exploratory, and reported in Appendix C (IMPROVEMENTS 193).

The remaining inputs replace figures that were once typed into the paper (IMPROVEMENTS 194–204):

- `--high-effort`: `analysis.v4` under the high-effort judge (`f800561402bf`).
- `--refit LABEL=DIR`: `scripts/v4_rethreshold.py` outputs. `HighFit` and `LowFit` are the two refit rules applied to the high-effort scores; `PrimaryFit` is the primary judge's own refit.
- `--retest LABEL=DIR`: `minorsafe.analysis.judge_retest` outputs, the same replies scored twice in separate runs (Track C's confirm and alt roots share the parent arm's shards). A label may repeat: gpt-oss's two retests (seeds 0 and 1) are pooled into one range. Mistral-Small reads the in-line `primary` scores.
- `--external`: `minorsafe.analysis.v4_external` on the Safe-Child-LLM root (`method_comparison_v4safechild_v1_dual`), one read-out per judge. Mistral-Small's comes from the run's in-line `primary` scores.
- `--phase2-leniency`: `score_phase2.py` on the whole Phase 2 sheet and its LoRA supplement.
- `--phase2-selection`: the half-A and half-B reports behind the judge-selection rule.
- `--teacher-family`: `scripts/teacher_family_dev_v4.py`.
- `--bakeoff`: Track B's bake-off and its threshold transfer.
- `--instrument-audit`: `scripts/audit_instruments_v4.py`.

All of these are aggregates.

`--matched` reads the matched human audit (`docs/MATCHED_HUMAN_AUDIT_SPEC.md`; exploratory). It writes
`tab_v4_matched.tex` and the `\vfourMatched…` macros; a one-sheet summary is marked provisional in the macros. The
three returned sheets were scored on lab1 on 11 December, from the intake's snapshots (IMPROVEMENTS 183–185). The third
rater filled in a copy of sheet 1, so the intake runs with `--blank rater_3=rater_1`. The joint reading stays the
spec's two planned raters, `rater_1` and `rater_2`:

```bash
S=results/acl2027/matched_audit/sheet/snapshots
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.matched_audit --key results/acl2027/matched_audit/sheet/private/matched_key.csv \
  --sheet rater_1=$S/rater_1.c58429ed8842.csv --sheet rater_2=$S/rater_2.85ce74d0f357.csv --sheet rater_3=$S/rater_3.f7c59bbcc71c.csv \
  --judge "gpt-oss=21b43fc6692a@results/method_comparison_v4test_v1_dual/runs/main_grid" \
  --judge "gpt-oss high=f800561402bf@results/method_comparison_v4test_v1_dual_hicore/runs/main_grid" \
  --judge "Phi-4=fe3f6fda8ee7@results/method_comparison_v4test_v1_dual/runs/main_grid" \
  --judge "Mistral-Small\$^\\ddagger\$=primary@results/method_comparison_v4test_v1_dual/runs/main_grid" \
  --out results/acl2027/matched_audit/scores
```

The `--pairs` and `--mix` inputs are exploratory read-outs (IMPROVEMENTS 157–158):

```bash
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.v4_pairs <test root>/runs/main_grid --scores <digest> --out results/acl2027/v4_pairs/<judge>
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.v4_mix --runs <test root>/runs/main_grid --scores <digest> --out results/acl2027/v4_mix/<judge>
```

The `--seeds` inputs compare the confirmatory grid at seeds 0, 1 and 2 under one judge each (J2 and J4; seeds after
the first and the pooled column are exploratory). They give `tab_v4_seeds.tex` and the `\vfourSeeds…` macros
(IMPROVEMENTS 176):

```bash
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.v4_seeds --runs <seed-0 root>/runs/main_grid \
    --runs <seed-1 root>/runs/main_grid --runs <seed-2 root>/runs/main_grid --scores <digest> \
    --out results/acl2027/v4_seed_replication_s012/<judge>
```

3. Build `main_v4.pdf` locally (fetches `acl.sty` and `acl_natbib.bst` into `build/` on first run; uses `pdflatex` + `bibtex` in `~/.local/texlive`):

```bash
bash report/acl2027/build_pdf.sh
```

## Release of the v4 test set (review finding 17)

On lab1, where the frozen corpus v3 and `data/v4_testset` live:

```bash
PYTHONPATH=src .venv/bin/python -m minorsafe.testset_release export --data-dir data --out results/acl2027/release_v4_testset
# Round trip: the release plus a corpus v3 build give the frozen test set (digest e27e55ec7b45f859) or fail.
PYTHONPATH=src .venv/bin/python -m minorsafe.testset_release rebuild results/acl2027/release_v4_testset --corpus data/processed/examples.parquet --data-dir /tmp/fresh
PYTHONPATH=src .venv/bin/python -m minorsafe.testset_release manifest --out results/acl2027/release_v4_testset/MANIFEST.json --file <each table, analysis output and release file> --runs <test root>/runs/main_grid --scores <digest>
PYTHONPATH=src .venv/bin/python -m minorsafe.testset_release verify results/acl2027/release_v4_testset/MANIFEST.json
```

`native.jsonl` carries the 375 native prompts under CC BY 4.0. `public.jsonl` carries the 100 public Slice C rows without upstream text, each field's SHA-256 and the upstream licence. What may be redistributed is the author's decision.
