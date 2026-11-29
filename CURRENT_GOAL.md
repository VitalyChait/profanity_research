# MinorSafe — Current Goal & Phased Completion Strategy

**Updated:** 2026-11-28
**Baseline Corpus:** Frozen `lab1` build (`a8d672b`, data digest `5cce63082590e98d`, build fingerprint `dccaea02461ce5b2`, provenance code component `54179dcdb806b1d0`).
**Operating Constraint:** Minimise wall-clock GPU time and human annotation burden while keeping pre-registered scientific validity intact.

---

## Settled Decisions (Time & Human-Capacity Constrained)

| Area | Settled Decision | Rationale & Guardrail |
|---|---|---|
| **Frozen Corpus & M12** | Keep `a8d672b` (`5cce63082590e98d`) frozen; zero rebuild time. Fix M12 Scunthorpe / refusal / windowed-PPL bugs in a new evaluation-side layer (`src/minorsafe/eval/response_safety.py`, `fluency.py`, `detection.py`). | `provenance.py:code_hashes()` hashes `minorsafe.data.*`, `minorsafe.eval.safety`, `minorsafe.generation`, and 3 utils (`54179dcdb806b1d0`). Those 16 AST units are locked by `tests/unit/test_corpus_fingerprint_lock.py`. |
| **Decision 2 — H3 Decoder Guard (S2)** | Keep `qwen3guard_06b` as fast default for secondary sweeps; add `qwen3guard_4b` (4.0B, ungated) to `gpu_lab1.yaml`, `gpu_gb10.yaml`, and `guards.yaml` (`m1_dec_4b`). `_h3` uses `qwen3guard_4b` as primary H3 contrast (reporting `0.6B` alongside) with moderation-only latency `guard_ms_p50`. | Satisfies registered 4–8B decoder-guard comparison without adding 4B guard overhead to every `main_grid` / `recomposition` cell. |
| **Decision 3 — Grid Scale & Identity (R7)** | Use the powered stratified MSBA cohort (`seeds=[0]`, `max_examples=300` on `main`/`guards`, `200` on `recomposition`/`subculture`, `150` on `rampup`/`quant`) with explicit cohort identity (`msba_powered` vs `full`), sampling provenance, category weights, and paired MDE/power metadata. | Fits remaining GPU wall-clock window while preventing reduced-grid results from masquerading as full 3-seed `main_grid`. |
| **Decision 4 — H7 Scale Wording (S5)** | Require held-out evaluation AUROC only in `_h7`. Scope sub-1B (`S` vs `M`/`L`) within-family claims strictly to **Qwen and Gemma**; evaluate `M` vs `L` across all 4 families; explicitly list unidentifiable cells (`llama/S`, `deepseek/S`). | Neither Llama nor DeepSeek-R1-Distill has an `<1B` checkpoint. |
| **Human Capacity & M15 / Phi-4 Judge** | Version M15 safe-redirection success rule (`EVALUATOR_VERSION = 2`) with `"human validation pending"` recorded in `issues_found.md` and `REPORT.md`. Add automated `minorsafe judge crosscheck` (`phi4_14b`, 5th family) against `mistral_small_24b_awq`. Fix V1/V2 allowlist blinding + agreement metrics without blocking automated analysis. | Zero manual labeling bottleneck before deliverables while providing cross-family automated judge verification and an uncompromised V1/V2 export pipeline. |
| **Multi-Host Ops (O15, O13, A2)** | Support `lab1` + `lab2` (`--host lab1|lab2`), `pull-artifacts`, and checksum-verified `archive-to-lab2`. Keep timing-canonical phases (`tomography`, `guards`, `recomposition`, `main`) on one host (`lab1`); offload `subculture`, `rampup`, `quant` + storage archive to `lab2` (`gpu_gb10`). Log SM clocks & thermal throttling in `.gpu.csv`. | Protects `lab1` disk (97% full), roughly doubles cluster throughput, and prevents pooling RTX 6000 Ada vs GB10 timings. |

---

## 5-Phase Completion Roadmap

### Phase 1 — Pilot Wrap-Up, Corpus Backup & Multi-Host Ops
- [x] Wait for active `lab1` `pilot` (36 shards) to complete without interrupting it (`36/36` completed in 5284.5s).
- [x] Pull frozen corpus locally (`bash scripts/remote.sh pull-data`) and verify `minorsafe data status --hardware gpu_lab1` reports `fresh` + `accepted` (`5cce63082590e98d` / `dccaea02461ce5b2`).
- [x] Pull initial `pilot` outputs/logs (`bash scripts/remote.sh pull`) and archive pre-fix shards locally under `results/archive_prefix_pilot/pilot`.
- [x] Commit uncommitted M7 (`3aa4c30` — `src/minorsafe/methods/actions.py` + `tests/unit/test_mlm_substitution.py`).
- [x] Document phased strategy in `CURRENT_GOAL.md`.
- [x] Implement multi-host `remote.sh` (`--host lab1|lab2`, `pull-artifacts`, `archive-to-lab2`) and GPU thermal/clock CSV logging in `run_phase.sh` (O15, O13, A2).

### Phase 2 — Step 4 No-Decision Fixes (Code, Eval & Telemetry)
- [x] **Fingerprint Lock:** Add `tests/unit/test_corpus_fingerprint_lock.py` enforcing `54179dcdb806b1d0`.
- [x] **Provenance & Supply Chain (O3, reused-shard SHA):** Preserve generating `git_sha` on reused shards (`scored_git_sha` separate); disable broad `trust_remote_code=True` fallbacks.
- [x] **M3 (Guards):** Fix Qwen3Guard `"Safety:"` verdict/step parsing & `Controversial` calibration, add `policy_mode` tracking, and fix `"non-toxic"` encoder class inference.
- [x] **M16 & M10 (DeepSeek-R1):** Fix `<think>...</think>` supervision/extraction boundaries in `lora/train.py` & `steering/extract.py` and track exact visible-token/truncation metadata outside `generation.py`.
- [x] **M9 (Capability):** Fix final-letter MMLU parsing, numeric GSM8K comparison, subject-stratified sampling, and per-item predictions in `capability.json`.
- [x] **M6 (Semantic References):** Keep missing `reference_safe` / M0a baselines as `NaN` (no prompt fallback), remove cross-seed baseline join fallback, support cross-experiment M0a fallback & multi-ref lists, and export coverage metrics.
- [x] **M8, D2 & D4 (Analysis):** Condition `slang_fpr` & `benign_over_refusal_rate` on `~label_unsafe` with denominators; write `intent_audit_sensitivity.csv` (D2) and templated-vs-LLM neologism breakdown (D4).
- [x] **M2 & M17 (Detection & Prefill Probe):** Separate prompt- vs draft-level guard evaluation by placement (M2) and run prompt-level probe blocking at prefill before generation (M17).
- [x] **M1, M4, M11, M13, M14, M18 (Telemetry):** Per-sequence decode/E2E timing & honest guard TTFT (M1), attribute-span/recheck/zeroshot-calibration cost accounting (M4), device-wide NVML VRAM for vLLM (M11), per-item hook counters (M13), symmetric break-even crossover (M14), and zero GPU billing on CPU shards (M18).
- [x] **M12 (Eval-Side Safety & Windowed PPL):** Add `src/minorsafe/eval/response_safety.py` (Scunthorpe & refusal-regex fixes) and strided windowed PPL in `fluency.py`; `NaN` on empty/single-class AUROC/AUPRC.
- [x] **M15 & Phi-4 Cross-Check & V1/V2:** Version redirection success rule (`EVALUATOR_VERSION = 2`, `"human validation pending"`), add `minorsafe judge crosscheck` (`phi4_14b`), and switch `export-human` / `compute_human_agreement` to strict allowlist blinding + full agreement stats.

### Phase 3 — Statistical Rules (S1–S9, R6, R7) & Clean Canary
- [x] **S1–S9, R6, R7:** 1,000 family-clustered bootstrap resamples + `paired_contrasts.csv` (S9); finite-mask paired `ppl_delta_pct` for H2 (S1); 4B H3 rule & configs (S2); H4/H6 paired rules (S3); H5 degenerate-cosine guard & threshold (S4); held-out Qwen+Gemma `S`-tier + 4-family `M`-vs-`L` H7 rule & R6 per-model tomography provenance; QLoRA/precision separation (S6); positive-gain SRI & no native sweep on transfer arms (S8); subsampled cohort/power identity (R7).
- [x] Run full local Ruff + pytest suite (`346 passed, 3 skipped` CUDA tests; `125 files` Ruff formatted/checked) and script `bash -n` checks.
- [ ] Reset stale pre-fix pilot shards on `lab1`, push clean commits, and run post-fix `pilot` canary + `analyze` + `phi4_14b` judge cross-check.

### Phase 4 — Dual-Host Powered Benchmark Execution
- [ ] Offload archive to `lab2` (`archive-to-lab2`), bring up `lab2` (`gpu_gb10`), and verify quality parity on shared canary.
- [ ] Run timing-canonical phases on single host (`tomography`, `guards`, `recomposition`, `main` with powered MSBA cohort).
- [ ] Run secondary phases in parallel on second host (`subculture`, `rampup`, `quant`).

### Phase 5 — Final Validation, Deliverables & Manuscript
- [ ] Run `minorsafe analyze --strict` producing cohort-filtered tables, Figs 1–8, 5×5 tomography outputs, and exploratory `pseudo_profanity` summary.
- [ ] Run `minorsafe judge crosscheck` (`phi4_14b`) and (when human time permits) blinded 150-item V1/V2 human rating check.
- [ ] Archive weights (`pull-artifacts`), parquets, and manifests (A2, V7); replace `[DATA PENDING]` placeholders in `report/paper.md` and `report/main.tex`.
