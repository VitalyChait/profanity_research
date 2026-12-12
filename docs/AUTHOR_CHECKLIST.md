# What waits for the author

Created 11 December 2026, 20:05 EST. The ARR deadline is **4 January 2027**. Only the author can do or decide these. Everything else in [TODO.md](TODO.md) is done or runs without the author.

Tick an item here, or tell Claude the answer, and Claude updates the paper and the docs.

## A. Must do before submission

1. [ ] **Revoke old keys.** Delete `MISTRAL_KEY` from `.remote.env` and revoke the key in the Mistral console. Confirm that the old rotated `HF_TOKEN` is revoked on Hugging Face. Claude never reads `.remote.env`, so it cannot check either.
2. [ ] **OpenReview.** Complete the profile (affiliation, conflicts, DBLP link) and sign up for the ARR reviewing duty that comes with submitting.
3. [ ] **Overleaf build.** Upload `report/acl2027/main_v4.tex`, `references.bib` and `generated_v4/` and compile. The local build (`bash report/acl2027/build_pdf.sh`, 11 December) has 21 pages, no overfull lines and no undefined references, and the main text ends on page 8. Tables 8–10 float to page 9 after the Limitations heading, as you accepted earlier. Recheck that if Overleaf breaks the pages differently.
4. [ ] **Anonymity check.** Claude's local check on 11 December found no name, e-mail, GitHub account or personal link in `main_v4.tex`, the bibliography or the PDF text, and the PDF's author and title fields are empty. Repeat the check on the Overleaf PDF and on anything you upload as a supplement.
5. [ ] **Your edit and final read-through.** You said you would edit the paper once the work is done. Numbers come from `generated_v4/numbers_v4.tex`: change the wording, not the macros, or tell Claude to regenerate.
6. [ ] **Release and supplement (review finding 17).** Decide what may be redistributed: the ToxicChat text in the 100 public Slice C rows, the Gemma-written Slice B prompts and the human ratings. Then decide where the anonymous release is hosted. The export, rebuild and manifest commands are in `report/acl2027/README.md` ("Release of the v4 test set"). The release already leaves out upstream text and keeps a hash and the licence for each public row.

## B. Confirm (a yes or no each)

7. [x] **No AI tools in the ratings.** The Ethics statement and Responsible NLP E1 say "every human rating was made without AI tools". Does that hold for all three raters, including the matched-audit third rater? *Author, 12 December: yes. The text stays.*
8. [x] **No ethics review.** The Ethics statement says no ethics review was required (you confirmed this on 5 December). Does that still hold under your institution's rules now that a third volunteer rated? *Author, 12 December: no review was needed. The text stays.*
9. [ ] **lab1 GPU 0 cooling (O13).** It reached 90–91 °C with thermal slowdown during concurrent judging. Tell the lab admin, or say it is handled. *Author, 12 December: maybe someone is handling it. Still open, but it does not block submission: no further GPU job is planned, and at 14:24 EST on 12 December both lab1 GPUs sat idle at 32 °C with no thermal slowdown. Recheck the temperature before any new multi-hour GPU job.*

## C. Paper choices (a default is in place; change only if you disagree)

10. [ ] **Matched audit in the main text?** Default: no, because page 8 is full. Candidate sentence: "When a judge passes one of two replies, the raters prefer it 90–100% of the time; the judges' errors are ties." A cut elsewhere would have to pay for it.
11. [ ] **Review finding 10.** Default: no up-front sentence on the equal-weight-per-family estimand. Appendix C reports the reply-weighted check, under which no H1a or H2 cell changes.
12. [ ] **Review finding 19.** Default: the encoder guard's 46.7% benign fallback stays in the Guards paragraph and Appendix C, not beside H2.
13. [ ] **Exploratory results stay in Appendix C** (decision 2): the seed replication, the tuned arms, Track C, the matched audit and the Safe-Child-LLM external check. Move or cut any of them.
14. [ ] **The partial Mistral Large 4 column stays** (decision 3), with the §9 deviation note.
15. [ ] **Frontier judges.** The Track A frontier-judge calibration and most of the Track B bake-off are not in the paper; only the high-effort judge's verdicts and the bake-off's headline numbers are. Add more, or leave them out.

## D. Optional work that needs your money, quota or go-ahead

16. [ ] **KORA** (korabench.ai): cited, not run. It needs paid OpenAI and Anthropic judges and a simulated-child, multi-turn toolchain around the arms.
17. [ ] **Track C frontier head-to-head** from the Track C spec. It spends frontier-CLI quota.
18. [ ] **Camera-ready only:** thank the second and third raters by name once the paper is accepted. The anonymous version must not.
