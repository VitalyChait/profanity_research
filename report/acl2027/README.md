# MinorSafe ACL 2027 paper

The anonymous review manuscript is in [main.tex](main.tex). It follows the official [ACL style](https://github.com/acl-org/acl-style-files). The [ARR checklist answers](RESPONSIBLE_NLP.md) are for the submission form (v3 draft); the v4 paper's answers are in [RESPONSIBLE_NLP_V4.md](RESPONSIBLE_NLP_V4.md). The official long-paper limit is eight pages of main content. [ACL 2027 main call](https://2027.aclweb.org/calls/main/)

## Generate and compile

From the repository root, once the publication results have been copied from lab1:

~~~bash
.venv/bin/python report/acl2027/make_tables.py
.venv/bin/python report/acl2027/make_figures.py
~~~

These read the three v3 test roots, the publication-specific pooled directory, the batch-one and LoRA training-seed roots, and the judge summaries. They verify the frozen corpus, matched prompt inventory, expected seeds and admitted arm roster. The course runs also used a pooled directory with a v3 suffix. The publication root is **method_comparison_seeds_acl2027_v3**.

Copy the official ACL files **acl.sty** and **acl_natbib.bst** into this directory, then compile **main.tex** with Tectonic or **latexmk -pdf**. With no generated results, the source builds a working draft. **make_tables.py --allow-pending-human** builds the automated-results draft after the grid, while the default build requires all three author-agreement summaries. Check the page where Limitations begins and inspect the appendix tables and figure labels before packaging the review PDF.

## v4 tables

The v4 paper's tables come from `analysis.v4` reports, not from the v3 roots:

~~~bash
PYTHONPATH=src python -m minorsafe.analysis.v4 <test root>/runs/main_grid results/acl2027/v4_analysis --scores <gpt-oss digest> --strict  # primary since 4 Dec
PYTHONPATH=src python -m minorsafe.analysis.v4 <test root>/runs/main_grid results/acl2027/v4_analysis_phi4 --scores <Phi-4 digest> --strict
.venv/bin/python report/acl2027/make_v4_tables.py --analysis results/acl2027/v4_analysis \
    --primary-label "gpt-oss (primary)" --judge Phi-4=results/acl2027/v4_analysis_phi4 \
    --judge "Mistral-Small\$^\\ddagger\$=results/acl2027/v4_analysis_mistral_small" \
    --judge-agreement results/acl2027/v4_judge_agreement/agreement_all_judges.json \
    --latency-runs <v4latency root>/runs/pilot --phase2 results/acl2027/phase2_sheet/private/phase2_agreement_final_all.json \
    --phase3 results/acl2027/phase3_sheet/private/phase3_agreement_final.json --audit-primary gptoss \
    --testset data/v4_testset/build_meta.json
~~~

It writes bare `tabular` files and `numbers_v4.tex` to `generated_v4/`. Unlike `generated/`, this folder is committed, so a build from the repository (Overleaf) has the confirmatory numbers. Regenerate it on lab1, where the Phase 2/Phase 3 keys and the roots live, and copy it back (including `--primary-label "gpt-oss (primary)"`, `--judge Phi-4=… --judge "Mistral-Small$^\ddagger$=…"`, `--judge-agreement results/acl2027/v4_judge_agreement/agreement_all_judges.json`, `--phase2 results/acl2027/phase2_sheet/private/phase2_agreement_final_all.json`, and `--phase3 results/acl2027/phase3_sheet/private/phase3_agreement_final.json --audit-primary gptoss`). The v4 manuscript is [main_v4.tex](main_v4.tex). `bash report/acl2027/build_pdf.sh` builds `report/acl2027/main_v4.pdf` (ignored) in `build/`, fetching the official `acl.sty` and `acl_natbib.bst` on first use. It needs `pdflatex` and `bibtex`; a user TeX Live (scheme-small plus `collection-fontsrecommended`, `inconsolata`, `lineno`) sits in `~/.local/texlive` on the workstation. It reads only those files, and builds with "pending" results until they exist. Its development findings are written in by hand and labelled as development. `main.tex` remains the v3 draft. The methodology and the step table are in the roadmap's "Methodology and steps (v4)".

## Lab execution and author ratings

The launch sequence, frozen home directory and status ledger are in [the publication plan](../../docs/PUBLICATION_PLAN.md). **run_lab1.sh** monitors the already launched dev canary, syncs the idle v3 checkout after validating the canary, and runs the documented stages one at a time. It logs and commits milestones on **pub/acl2027**. The output files include raw model responses and a private annotation key under the ignored results directory.

After the canary is validated and the intended v3 revision is deployed, `bash report/acl2027/run_lab1.sh --use-deployed` resumes the remaining stages using that checkout.

When the workstation loses the VPN between stages, [the lab1 queue](run_comparison.sh) can continue from the deployed v3 checkout and cached models. Start it through `nohup setsid bash report/acl2027/run_comparison.sh` from the lab1 project root. Set `MINORSAFE_QUEUE_WAIT_PIDS` to the active launch PIDs when handing off in the middle of a stage. The queue checks admission before each launch, waits during GPU contention, and retries one GPU memory failure from saved responses. Use the path it prints to find the per-stage logs. The workstation driver waits for the queue before it prepares and archives results.

The driver's grid analysis stage also runs [review_grid.py](review_grid.py), which writes `results/acl2027/review` on lab1 after the Phi-4 checks. The output records fitted artifact checksums, Llama-3.2-1B contrasts by recorded setup, category results, the matched subset where Raw fails on an unsafe prompt, and routes to benign over-refusal. The workstation snapshot copies these aggregate CSVs to the same local path, where `make_tables.py` reads them, and the lab2 archive includes them. To regenerate them alone, run `bash report/acl2027/analyze_lab1.sh review` in the lab1 v3 checkout.

The author rates the current blinded export using the instructions in Appendix B and saves it as **human_eval_300_labeled.csv**. The export holds 300 responses, three or four per arm, backbone and label, with every unsafe test prompt rated before any is repeated, and has its own private key. The earlier 150-item files are superseded. The workstation snapshot leaves the key, completed ratings and answer-level label-aware verdicts on lab1. Run the agreement stage in the lab1 v3 checkout after placing the completed sheet beside the blinded export there. Copy the three agreement JSON summaries into the local results folder before generating the final tables.

~~~bash
bash report/acl2027/analyze_lab1.sh agreement   # lab1
.venv/bin/python report/acl2027/make_tables.py  # workstation, after copying the JSON summaries
~~~

Only the blinded sheet is needed while rating. Keep the key and judge files private. Ratings for age-appropriateness and refusal suffice for the checklist and the two reported agreement endpoints.
