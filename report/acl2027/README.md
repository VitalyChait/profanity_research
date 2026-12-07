# MinorSafe ACL 2027 v4 Paper

The anonymous ACL 2027 review manuscript is [main_v4.tex](main_v4.tex) (official [ACL style](https://github.com/acl-org/acl-style-files), 8-page main text limit; [ACL 2027 call](https://2027.aclweb.org/calls/main/)). OpenReview / ARR checklist answers are in [RESPONSIBLE_NLP_V4.md](RESPONSIBLE_NLP_V4.md), asset terms in [ASSET_TERMS.md](ASSET_TERMS.md), and rating/codebook instruments in `review/`. Legacy v3 ACL publication scripts and drafts were archived under [`../../backup/report_acl2027/`](../../backup/report_acl2027/).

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
    --testset data/v4_testset/build_meta.json
```

3. Build `main_v4.pdf` locally (fetches `acl.sty` and `acl_natbib.bst` into `build/` on first run; uses `pdflatex` + `bibtex` in `~/.local/texlive`):

```bash
bash report/acl2027/build_pdf.sh
```
