# ARR Responsible NLP Research checklist (v4 paper)

Answers for the OpenReview form, for [main_v4.tex](main_v4.tex). Section names refer to that anonymous manuscript. The author's rater, consent and ethics-review answers were confirmed on 5 December 2026. [ARR Responsible NLP Research checklist](https://aclrollingreview.org/responsibleNLPresearch/)

| Item | Response |
|---|---|
| A1 · Limitations | Yes. **Limitations** covers the single policy (a user of about 15), English, four backbones of at most 8B, one sample per prompt, one steering estimator (plus exploratory fixed-layer and 3-candidate ablations), the 100 public Slice C rows held out without human re-rating, two raters (one an author; a third, a partner of an author, on the exploratory matched audit), the drafting model's family, the judge switch, and the judges' weak agreement with the raters on test replies. |
| A2 · Potential risks | Yes. **Ethics Statement**: teen-restricted and unsafe requests, invented insults, no real conversations, and the release licence. **Discussion** and **Limitations** warn that absolute success rates are judge-inflated. |
| B1 · Citation of artifacts | Yes. **Related Work**, **Data**, **Systems** and **Measurement** cite the corpus, backbones, guards, steering and LoRA methods, the judges and vLLM. |
| B2 · Terms and licenses | Yes. **Ethics Statement**: native prompts under CC BY 4.0, public rows under their original licences. The [asset inventory](ASSET_TERMS.md) links the upstream data and model terms. |
| B3 · Intended use | Yes. The study is an offline comparison under one research policy; **Limitations** names what would be needed before generalising it. |
| B4 · Identifiers and offensive content | Yes. The new prompts are written by a model and checked by both raters; none are real conversations, and the design asked for requests, not explicit content (**Ethics Statement**). Insults use invented nonwords. The 100 public rows come from the existing corpus. |
| B5 · Documentation | Yes. **Data** describes the policy, the three slices, how prompts were written, labelled and kept, and the language (English). |
| B6 · Dataset statistics | Yes. **Data** and its slice table give the counts per slice and label (475 test prompts: A 180, B 136, C 159). |
| C1 · Computational budget | Yes. **Systems** gives the backbones and the GPU; **Cost** and its tables give training, setup-inference and runtime GPU-seconds and tokens per arm. The confirmatory grid ran in about 3.5 hours on one workstation; each local judge scored the 17,100 replies in about 2–3 hours. |
| C2 · Experimental settings | Yes. **Systems** gives decoding (seed 0, temperature 0.7, up to 1,024 new tokens), the LoRA and steering setup, and the guard thresholds; **Appendix B** gives every prompt and the rubric. |
| C3 · Descriptive statistics | Yes. **Hypotheses** and **Results** give point estimates with 95% family-bootstrap intervals, Holm adjustment where preregistered, and the margins. Each prompt is answered once; **Limitations** says so. |
| C4 · Tools and versions | Yes. **Systems** and **Measurement** name the serving tools and judge models; the run manifests and the preregistration record model revisions and package versions. |
| D1 · Rating instructions | Yes, in the released materials. The raters' instructions and codebook ship with the data; **Data** and **Measurement** summarise the task, the age-15 policy and the rated fields. |
| D2 · Recruitment and compensation | Two raters, an author and a friend of an author, plus a third rater for the exploratory matched audit only, a partner of an author. Both non-author raters volunteered without payment (**Ethics Statement**). No crowdworkers or minors. |
| D3 · Consent and data use | Yes. The second and third raters agreed to the use and release of their ratings (third rater confirmed by the author, 11 December 2026). Prompts and replies are synthetic or come from an existing public corpus; no personal information was collected. |
| D4 · Institutional review | No review was required (author, 5 December 2026); stated in the **Ethics Statement**. |
| D5 · Annotator demographics | Not collected beyond the raters' roles (one author, one independent volunteer, and for the matched audit a partner of an author); no demographic representativeness is claimed (**Limitations**). |
| E1 · AI assistance | Yes. AI coding assistants helped write the analysis code and draft the text; the authors checked both, and every human rating was made without AI tools (**Ethics Statement**). |
