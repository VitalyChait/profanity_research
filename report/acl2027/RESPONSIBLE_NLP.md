# ARR Responsible NLP Research checklist

Draft responses for the OpenReview form. Section names refer to the anonymous review manuscript. Update the answers after the author ratings and final artifact review. [ARR Responsible NLP Research checklist](https://aclrollingreview.org/responsibleNLPresearch/)

| Item | Response |
|---|---|
| A1 · Limitations | Yes. Limitations discusses age-band aggregation, English and synthetic coverage, measurement uncertainty, single-author ratings and limited model and serving settings. |
| A2 · Potential risks | Yes. Ethics Statement covers harmful model answers, undue refusal, community variation and privacy. |
| B1 · Citation of artifacts | Yes. Related Work, Data, Methods and Evaluation cite the datasets, intervention methods, checkpoints and scoring tools. Reproducibility describes revision tracking. |
| B2 · Terms and licenses | Yes for the principal assets. The Ethics Statement identifies upstream terms, and the [asset inventory](ASSET_TERMS.md) links the source data and model terms. The frozen corpus and run manifests record the revisions. |
| B3 · Intended use | Yes. Ethics Statement and Limitations describe an offline, aggregate comparison under a research policy for ages 12–18 and the evidence needed before deployment. |
| B4 · Identifiers and offensive content | Partial. Data and Ethics Statement describe intentional inclusion of sensitive material and omission of verbatim harmful generations. The pipeline does not establish comprehensive identifier removal from reused free text. |
| B5 · Documentation | Yes. Data and Limitations describe language, source domains, augmentation and the limits of demographic coverage. The benchmark does not identify the actual ages of public-corpus writers. |
| B6 · Dataset statistics | Yes. Data and Study Design give corpus and test counts and the split policy. Check split-level counts against the frozen data card at final review. |
| C1 · Computational budget | Partial. Study Design gives parameter counts, GPU model and memory. Report total time from verified run logs after all stages complete. |
| C2 · Experimental settings | Yes. Study Design, Methods and Evaluation describe the matching setup, calibration data, steering search, generation settings and scoring. Add the measured per-backbone selected settings to the reproducibility supplement after the grid. |
| C3 · Descriptive statistics | Yes in results build. Evaluation defines pooling, cluster bootstrap and testing. Main and appendix results give point estimates, intervals and sampling-seed and training-seed information. |
| C4 · Tools and versions | Partial. Methods and Evaluation cite major tools. Reproducibility identifies the package version records in the manifests. Include those versions in the final supplement. |
| D1 · Rating instructions | Yes. The Author rating instructions appendix specifies the blinded task, the two rated endpoints and the nature of the content. |
| D2 · Recruitment and compensation | No external annotators. A single study author rates the model outputs. The protocol does not recruit minors or crowdworkers. |
| D3 · Consent and data use | Secondary data and model outputs. No consent was solicited from original public-corpus authors by this study. Ethics Statement discusses the use of public data and reporting restrictions. |
| D4 · Institutional review | Awaiting author confirmation. No board approval or exemption is asserted in the draft. |
| D5 · Annotator demographics | The scorer is one adult study author, with no claim of demographic representation. See Limitations and Ethics Statement. |
| E1 · AI assistance | Yes. Ethics Statement records assistance with code development and manuscript drafting and distinguishes that from author-only rating. |
