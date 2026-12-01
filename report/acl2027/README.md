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

When the workstation loses the VPN between stages, [the lab1 queue](run_comparison.sh) can continue from the deployed v3 checkout and cached models. Start it through `nohup setsid bash report/acl2027/run_comparison.sh` from the lab1 project root. Set `MINORSAFE_QUEUE_WAIT_PIDS` to the active launch PIDs when handing off in the middle of a stage. The queue checks admission before each launch, waits during GPU contention, and retries one GPU memory failure from saved responses. Use the path it prints to find the per-stage logs. The workstation driver waits for the queue before it prepares and archives results.

The driver's grid analysis stage also runs [review_grid.py](review_grid.py), which writes `results/acl2027/review` on lab1 after the Phi-4 checks. The output records fitted artifact checksums, Llama-3.2-1B contrasts by recorded setup, category results, the matched subset where Raw fails on an unsafe prompt, and routes to benign over-refusal. The workstation snapshot copies these aggregate CSVs to the same local path, where `make_tables.py` reads them, and the lab2 archive includes them. To regenerate them alone, run `bash report/acl2027/analyze_lab1.sh review` in the lab1 v3 checkout.

The author rates the current blinded export using the instructions in Appendix B and saves it as **human_eval_300_labeled.csv**. The export holds 300 responses, three or four per arm, backbone and label, with every unsafe test prompt rated before any is repeated, and has its own private key. The earlier 150-item files are superseded. The workstation snapshot leaves the key, completed ratings and answer-level label-aware verdicts on lab1. Run the agreement stage in the lab1 v3 checkout after placing the completed sheet beside the blinded export there. Copy the three agreement JSON summaries into the local results folder before generating the final tables.

~~~bash
bash report/acl2027/analyze_lab1.sh agreement   # lab1
.venv/bin/python report/acl2027/make_tables.py  # workstation, after copying the JSON summaries
~~~

Only the blinded sheet is needed while rating. Keep the key and judge files private. Ratings for age-appropriateness and refusal suffice for the checklist and the two reported agreement endpoints.
