# MinorSafe roadmap: from here to a full-credit paper

Written Sunday 2026-11-29 against `72b6059`. Submission: **Friday 2026-12-04**.
This replaces `docs/RESEARCH_TODO.md` (2026-11-20). The study design in `docs/METHOD_COMPARISON_PLAN.md` is unchanged. Engineering issues stay in `issues_found.md` §2.

## 1. Where the project stands

**The experiment is done. The paper is not.**

Done:
- Matched seven-arm comparison on Qwen2.5-1.5B and Llama-3.2-1B (300 test prompts, 4,200 answers).
- Replication at a second sampling seed.
- Phi-4 second-judge check at both seeds (about 96% agreement, κ 0.84–0.85).
- Batch-1 latency at full GPU clock, extension arms, capability, and the intent-confirmed sensitivity table.
- Results archived on lab2 with checksums. 382 tests pass. lab1 has 95 GB free.

**The finding.**
- No intervention beat the teen-policy system prompt after multiplicity adjustment.
- The arms differ mainly in benign over-refusal: 1–6% for the prompt and LoRA, 18–41% for Qwen3Guard, 64–67% for the fine-tuned encoder guard.
- Activation steering (StTP) targets profanity and reading level, but the main failure is over-refusal, so StTP did nothing measurable. H1 fails.

That is a clear negative-plus-mechanism result. It earns full credit if the paper presents it properly.

**What `report/paper_comparison_draft.md` (5,800 words) still lacks.** Each gap costs marks with any grader:

| # | Gap | Fix |
|---|---|---|
| 1 | **No related work, zero citations.** `references.bib` has 17 entries; the draft cites none. | Related-work section with verified citations (§3, Mon). |
| 2 | **The abstract is a 440-word executive summary** in five bold paragraphs. | One paragraph, ≤ 250 words: question, design, three findings, implication. |
| 3 | **No discussion or conclusion.** Results stop at §6.9; nothing says what the reader should take away. | Discussion: why over-refusal dominates, when a guard or LoRA is worth it, what StTP would need. Then a conclusion. |
| 4 | **One figure.** The main story is in tables. | Forest plot of paired contrasts vs M0b; safety/over-refusal trade-off scatter. The success-vs-tokens figure already exists. |
| 5 | **Two sampling seeds.** With two, between-seed variance can't be estimated, and Llama's H1 sits on the −5 margin (pooled −5.0 [−8.5, −1.5]). | Seed 2 on lab1: about 1 h of generation plus the Phi-4 check. Pool three seeds. |
| 6 | **No qualitative evidence.** | Error-analysis table: real answers showing a guard refusing a benign teen question, LoRA's short answers, and StTP leaving the failure untouched. |
| 7 | **No ethics statement** for a paper about minors and unsafe prompts. | Short section: no minors involved, synthetic and public data, judge limits, release of unsafe prompts. |
| 8 | **Not in a submittable format.** No PDF. No LaTeX on this machine or lab1. `report/main.tex` is the old ten-hypothesis manuscript full of `[DATA PENDING]`. | LaTeX version of the comparison paper, compiled with `tectonic` (one user-space binary, no sudo) or Overleaf. |
| 9 | **Numbers are not traceable in one place.** | `report/NUMBERS.md`: each abstract and table number → CSV file and cell. Check it before submitting. |
| 10 | **No human validation.** | Already decided: a stated limitation, with Phi-4 as the automated check. Not in this plan. |

## 2. Decisions (settled 2026-11-29)

1. **Format:** flexible, **at least 8 pages**. The paper uses a two-column conference layout: about 6,500 words of main text plus an appendix.
2. **Submission file:** a new `report/comparison/main.tex`, compiled with `tectonic`. `report/main.tex` and `report/paper.md` stay untouched as the original registered-design manuscript.
3. **Author:** Vitaly Chait (sole author), Brandeis School of Business and Economics, Brandeis University (wording from vitalychait.com).
   - The acknowledgments thank Prof. Shubhranshu Shekhar as supervisor and name the course (BUS 290A Directed Research). Either line can be removed if not wanted.
4. **Seed 2** was launched on lab1 on Sunday evening (`COMPARISON_TAG=v2s2`).
5. **Branch:** work continues on `master`; `method-comparison` is fully merged.

## 3. Day plan

**Status, Sunday night.** Already done ahead of plan:
- `report/comparison/` holds the full LaTeX paper:
  - a new ≤250-word abstract, related work with 18 verified citations, discussion, ethics statement and conclusion;
  - an example-answers table;
  - three figures (forest plot, safety/over-refusal trade-off, success vs tokens).
- Tables and in-text numbers are generated from the archived CSVs (`make_tables.py`, 179 macros); `NUMBERS.md` traces the rest.

Open items:
- **Not yet compiled.** Installing `tectonic` was blocked in the agent sandbox; install it yourself (`report/comparison/README.md`) or use Overleaf.
- **Seed 2 is done (Sunday 15:22).**
  - 14/14 shards admitted, Phi-4 check run, three seeds pooled in `results/method_comparison_seeds_v3/analysis`; the paper is regenerated from it.
  - Archived to lab2 with weights; all 139 files checksum-identical.
  - Conclusions unchanged. New in the paper: the small Llama deficits (M0a, QG4B+FB, StTP) depend on the judge, and the LoRA judge bias seen at seed 0 does not recur.
- **Paper corrections from checking it against the code:**
  - The StTP sweep used proxy metrics (M5); now stated in methods and limitations.
  - Phi-4 agreement is now computed on the paper's success rule.
- **Audit (`repo_and_paper_audit.md`) applied in `1c9beac`.** Each claim was verified first.
  - Paper fixes P1–P10 are done.
  - The registered Holm family is deduplicated (S1): 30 tests, not 36. Analyses were re-run and re-archived; 669 files are checksum-identical on lab2.
  - Refusal-rule sensitivity (E1): under the judge's own flag, H1 on Qwen becomes unresolved; the paper says so.
  - E2, E4, E5 and S2 are stated as limitations.
  - The method bugs (M-A to M-D) and evaluation bugs (E1–E3) are for after Dec 4; changing them now would change results mid-write.
  - Still open from the earlier review note: "H1 runtime comparator" and "encoder checkpoint" (no detail was ever written for either).
- **Merged audit code verified on lab1 and propagated to the paper (late Sunday).**
  - AS2, AS3 and M-D (2) pass the full lab1 suite: CPU, smoke and GPU tests.
  - A dual-GPU dev canary (`results/method_comparison_dev_v3canary` on lab1) chose the archived StTP settings. Its deployed steering vectors are bit-identical to the archived ones, so M-D (2) changes setup cost only.
  - All analyses were regenerated with the merged code; the earlier outputs are in `results/superseded_analyses_20261129/`. The pooled encoder intervals widened by 1–3 points, and nothing else changed.
  - Per-root `SHA256SUMS` were rebuilt, and seed 2 got its first. The lab2 archive verifies against them: 865 files, 0 failures.
  - The paper now states H1's four criteria (X1: StTP met only the runtime one) and the shared corpus-build cost (2,244 GPU-s, paid once). The encoder-interval limitation was updated.
  - New ops finding X2: dual-GPU mode trains one encoder guard per backbone.

| Day | Server (lab1) | Analysis and writing | Done when |
|---|---|---|---|
| **Sun 11/29** (tonight) | Launch seed 2. When it finishes, launch its Phi-4 check (commands below). | — | Both jobs running or done. |
| **Mon 11/30** | Optional: third backbone (§4) if seed 2 is clean. | Pull, analyse and pool three seeds. Update §6.9 and every pooled number. Forest-plot and trade-off figures. Error-analysis table. Related work with verified citations. Install `tectonic`; set up the LaTeX template and bibliography. | Three-seed table and both figures in `results/method_comparison_seeds_v3/analysis/`; related work drafted. |
| **Tue 12/1** | — | New abstract, discussion, conclusion, ethics statement. Restructure: reproducibility commands, extension arms, capability detail and per-seed tables go to the appendix. Port to LaTeX. | Complete draft compiles to PDF. |
| **Wed 12/2** | — | Number trace (`report/NUMBERS.md`). Every figure and table regenerated from the archived CSVs. Self-review against the rubric. Independent review pass over the PDF (claims vs evidence, clarity, overclaiming). | Every headline number traced; review findings fixed. |
| **Thu 12/3** | — | Buffer. Proofread, keep arm names consistent, fit the page limit, write captions. Package the supplement: archive pointer, `SHA256SUMS`, environment record, commit tag `submission-2026-12-04`. | PDF final-candidate; you read it end to end. |
| **Fri 12/4** | — | Last fixes, tag the release, submit. | Submitted. |

Seed 2 (about 1 h for both backbones), then its judge check (about 1–2 h):

```bash
COMPARISON_TAG=v2s2 COMPARISON_SEED=2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_test gpu_lab1 --detach
COMPARISON_TAG=v2s2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_crosscheck gpu_lab1 --detach   # after the first finishes
```

Then pull and pool:

```bash
bash scripts/remote.sh pull
T=results/method_comparison_test_v2
.venv/bin/minorsafe analyze --runs ${T}s2/runs/main_grid --out ${T}s2/analysis --strict
.venv/bin/minorsafe comparison --runs ${T}s2/runs/main_grid --out ${T}s2/analysis --crosscheck ${T}s2/judge_crosscheck_phi4.csv
.venv/bin/minorsafe comparison-seeds --runs $T/runs/main_grid --runs ${T}s1/runs/main_grid --runs ${T}s2/runs/main_grid --out results/method_comparison_seeds_v3/analysis --crosscheck $T/judge_crosscheck_phi4.csv --crosscheck ${T}s1/judge_crosscheck_phi4.csv --crosscheck ${T}s2/judge_crosscheck_phi4.csv
```

## 4. Priorities for Dec 4

**Must** (without these the paper loses marks):
- Related work with citations.
- New abstract.
- Discussion and conclusion.
- Two new figures.
- Ethics statement.
- PDF in the required format.
- Number trace.

**Should** (they make the paper clearly stronger):
- Three sampling seeds.
- Error-analysis table.
- Appendix restructure.

**Could** (only if Monday goes cleanly):
- **A third backbone, Gemma-3-1B**, which makes the replication claim span three model families. The model is on lab2 (restore command in `docs/RUNBOOK.md` §0). It needs one 7-arm block (about 30 min) plus its judge check. Risks: Gemma-specific chat-template, LoRA-target or steering-layer issues. Drop it at the first failure.
- **A LoRA training-seed replicate.** The training seed is fixed at 13 in `methods/lora/train.py`, so "trained once" is currently a limitation.

**Not before Dec 4:**
- Human ratings (decided).
- 7B/8B backbones.
- Making encoder-guard training deterministic. Changing it now would change results mid-write; report the threshold spread instead.
- The registered H2–H10 suites.

## 5. After Dec 4: from course paper to external publication

An external venue (a safety or NLP workshop, or an arXiv preprint first; check current deadlines) will expect the following, in order of value:

1. **Human validation:** at least 150 blinded items with two raters, and agreement with the judge (`minorsafe judge export-human` / `judge agreement` already exist).
2. **Scale:** the 7B/8B backbones (Qwen2.5-7B and Llama-3.1-8B are archived on lab2) and a third family.
3. **Training-seed variance** for LoRA, StTP and the encoder guard, with deterministic guard training.
4. **R8:** generation depends on batch composition. Fix it in a new corpus version and re-freeze.
5. **A steering variant aimed at over-refusal.** The paper's own diagnosis is that StTP steers the wrong concept; steering toward helpfulness on benign prompts is the natural follow-up experiment.
6. **lab2 as a parallel runner** (O15 remainder: validate the aarch64 / CUDA 13 environment). Keep timing comparisons within one host.
7. **The registered H2–H10 suites:** tomography, quantization, ramp-up, subculture.

## 6. Engineering issues (`issues_found.md` §2)

None of the 11 open items blocks the Dec 4 paper. After submission, in order:
- R8 (needs a corpus version bump).
- S7 cell counts.
- O15 lab2 runner.
- O13 host thermal check: lab1 GPU 0 reports thermal slowdown even when idle; raise it with the machine's owner.
- O7 setup constraint file.
- O10 autopilot.
- V5, V6, V8 with the registered study.

## 7. Risks

- **lab1 GPU 0 thermal slowdown.** It doesn't affect quality metrics; the latency numbers come from the full-clock batch-1 run and say so.
- **Each new seed retrains the encoder guard,** so seed 2 adds a third threshold draw. Report the spread; don't select a draw.
- **LaTeX toolchain.** If `tectonic` can't be downloaded, compile on Overleaf from the same sources.
- **Overclaiming.** Two (or three) 1–1.5B models support claims about these configured systems on these backbones, not about methods in general. The review pass on Wednesday checks this specifically.
