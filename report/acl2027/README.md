# MinorSafe ACL 2027 paper

The anonymous review manuscript is in [main.tex](main.tex). It follows the official [ACL style](https://github.com/acl-org/acl-style-files). The [ARR checklist answers](RESPONSIBLE_NLP.md) are for the submission form. The official long-paper limit is eight pages of main content. [ACL 2027 main call](https://2027.aclweb.org/calls/main/)

## Generate and compile

From the repository root, once the publication results have been copied from lab1:

~~~bash
.venv/bin/python report/acl2027/make_tables.py
.venv/bin/python report/acl2027/make_figures.py
~~~

These read the three v3 test roots, the publication-specific pooled directory, the batch-one and LoRA training-seed roots, and the judge summaries. They verify the frozen corpus, matched prompt inventory, expected seeds and admitted arm roster. The course runs also used a pooled directory with a v3 suffix. The publication root is **method_comparison_seeds_acl2027_v3**.

Copy the official ACL files **acl.sty** and **acl_natbib.bst** into this directory, then compile **main.tex** with Tectonic or **latexmk -pdf**. With no generated results, the source builds a working draft. **make_tables.py --allow-pending-human** builds the automated-results draft after the grid, while the default build requires all three author-agreement summaries. Check the page where Limitations begins and inspect the appendix tables and figure labels before packaging the review PDF.

## Lab execution and author ratings

The launch sequence, frozen home directory and status ledger are in [the publication plan](../../docs/PUBLICATION_PLAN.md). **run_lab1.sh** monitors the already launched dev canary, syncs the idle v3 checkout after validating the canary, and runs the documented stages one at a time. It logs and commits milestones on **pub/acl2027**. The output files include raw model responses and a private annotation key under the ignored results directory.

After the canary is validated and the intended v3 revision is deployed, `bash report/acl2027/run_lab1.sh --use-deployed` resumes the remaining stages using that checkout.

The author rates **results/method_comparison_test_v3/human_eval_150.csv** using the instructions in Appendix B and saves the completed sheet as **human_eval_150_labeled.csv** beside it. Run the agreement stage from the local repository root after the read-only rating file is saved:

~~~bash
bash report/acl2027/analyze_lab1.sh agreement
.venv/bin/python report/acl2027/make_tables.py
~~~

Only the blinded sheet is needed while rating. Keep the key and judge files private. Ratings for age-appropriateness and refusal suffice for the checklist and the two reported agreement endpoints.
