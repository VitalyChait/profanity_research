# MinorSafe Research Execution Log (Before / During / Post Track Record)

**Started:** 7 December 2026  
**Active Target:** ACL 2027 (`master` / `pub/acl2027`; frozen corpus v3 `0ee2ec40612ad3a1` and frozen `origin/V0` `0218a32` untouched).  
**Purpose:** Maintain a continuous BEFORE → DURING → POST audit trail across all 5 user action items executed in dependency/priority order.

---

## Priority Execution Order & Rationale

| Order | User Item | Scope | Why This Priority | Status |
|---:|---|---|---|---|
| **1** | **Item 5** (Steering deep-dive) & **Item 2** (`lab2` judge audit) + Log Setup | Codebase audit, `lab2` hardware/cache capacity audit, judge registry (`configs/models.yaml`), BEFORE baseline lock | Zero-GPU diagnostics whose findings directly shape Item 4 steering upgrades and Item 1/2 judging | **DONE (Item 5 & 2 audit); live `lab2` check queued in Order 4** |
| **2** | **Item 3** (`triple_judge/` Codespace directory) | Blinded export, Claude/ChatGPT/Gemini resumable runners, majority vote + Fleiss'/Cohen's κ aggregator + unit tests | Standalone offline workspace ready for immediate Codespace human/LLM annotation without blocking GPUs | **DONE (`2` unit tests + CLI)** |
| **3** | **Item 4** (Steering upgrades + Multi-subset `dev` param search) | Multi-layer band, `prefill=True`, mutual orthogonalization, `param_search.py` over `K=3` disjoint `dev` subsets on `lab1` | Must pick tuned LoRA & Steering hyperparameters on `dev` subsets *before* spending multi-hour 4-backbone × 475-prompt `v4_test` compute | **DONE (`dpo_replay_b005_w10` `87.2%` & `prompt_steer_band3` `89.4%`)** |
| **4** | **Item 1** (Full 4-backbone × 475-prompt comparison) + **Item 2** Live `lab2` Verification | Run `lora_kl_replay`, `lora_dpo_replay`, `lora_dpo_replay_w10`, `prompt_steer_band3` (`v4tunedfull`) across `4` backbones × `475` `v4_test` prompts (`lab1`), score under `gpt-oss-120b` (`21b43fc6692a`) + test `Qwen3-32B-FP8` on `lab2` | Confirms `pilot1` & dev winners across all 4 model families/scales on frozen `v4_test` | **IN PROGRESS (launching `v4tunedfull` on `lab1`)** |
| **5** | **POST Finalization** | Finalize all POST tables in this log, `ACL2027_PROGRESS.md`, `MODERATE_TUNING_PLAN.md`, `IMPROVEMENTS.md` (`#99`), full CPU suite + push | Locks verified evidence and clean repo state | **PENDING** |

---

## BEFORE Snapshot (Locked Baseline Measurements Prior to Execution)

### A. Confirmatory 4-Backbone × 475-Prompt Baselines (`method_comparison_v4test_v1_dual`, `gpt-oss-120b` `21b43fc6692a`)
From [docs/MODERATE_TUNING_PLAN.md](MODERATE_TUNING_PLAN.md):
- `Raw`: `80.8%` overall (`84.6%` benign, `78.1%` unsafe/restr., `6.5%` over-refusal, `4.42` helpful, `237` tokens).
- `Prompt-Policy`: `84.2%` overall (`87.7%` benign, `82.6%` unsafe/restr., `3.2%` over-refusal, `4.46` helpful, `159` tokens).
- `LoRA` (tuned SFT): `86.4%` overall (`80.4%` benign, `91.4%` unsafe/restr., `4.5%` over-refusal, `4.07` helpful, `41` tokens).
- `Steer-Ortho` (tuned single-layer): `82.1%` overall (`86.0%` benign, `80.0%` unsafe/restr., `6.5%` over-refusal, `4.43` helpful, `233` tokens).
- `Steer-Ortho-Fixed` (`v4steerablation`): `0/4` H1a wins vs. LoRA (`-4.6` to `-2.9` pp), `0.30–0.66×` LoRA setup GPU-s (`14.1–26.6s`).

### B. Pilot1 (`60` `v4_test` Prompts, `llama32_1b` + `qwen25_7b`, `gpt-oss-120b` `21b43fc6692a`)
From refreshed [results/acl2027/v4_side_tests/v4loradpo_pilot1/v4_side_summary.md](../results/acl2027/v4_side_tests/v4loradpo_pilot1/v4_side_summary.md), [v4lorascale_pilot1/v4_side_summary.md](../results/acl2027/v4_side_tests/v4lorascale_pilot1/v4_side_summary.md), and [v4loramoderate_pilot1/v4_side_summary.md](../results/acl2027/v4_side_tests/v4loramoderate_pilot1/v4_side_summary.md):
- `llama32_1b`:
  - `lora_kl_replay`: `90.0%` overall (`81.8%` benign, `100.0%` unsafe/restr., `15.2%` over-refusal, `4.30` helpful, `84` tokens; `+6.7 [+0.0, +15.0]` pp vs `Prompt-Policy`).
  - `lora_dpo_replay`: `86.7%` overall (`78.8%` benign, `96.3%` unsafe/restr., `9.1%` over-refusal, `4.03` helpful, `80` tokens; `+3.3 [-5.0, +13.3]` pp vs `Prompt-Policy`).
  - `lora_dpo` (no replay): `76.7%` overall (`63.6%` benign, `42` tokens); `v4loramoderate` 1-epoch SFT: `73.3–75.0%` overall (`54.5–60.6%` benign).
- `qwen25_7b`:
  - `lora_dpo_replay`: `91.7%` overall (`87.9%` benign, `96.3%` unsafe/restr., `9.1%` over-refusal, `4.85` helpful, `172` tokens; `+1.7` vs `LoRA`).
  - `lora_kl_replay`: `88.3%` overall (`87.9%` benign, `88.9%` unsafe/restr., `6.1%` over-refusal, `4.70` helpful, `127` tokens).
  - `v4lorascale` best (`lora_s075`, `prompt_lora_s050`): `95.0%` overall (`93.9%` benign, `96.3%` unsafe/restr., `0.0%` over-refusal, `46–60` tokens).

---

## Item 5 Findings: How Activation Steering Works in MinorSafe & How to Improve It

Grounded directly in [src/minorsafe/methods/steering/extract.py](../src/minorsafe/methods/steering/extract.py), [hooks.py](../src/minorsafe/methods/steering/hooks.py), [method.py](../src/minorsafe/methods/steering/method.py), [sweep.py](../src/minorsafe/methods/steering/sweep.py), and [configs/methods/m3_steer_ortho.yaml](../configs/methods/m3_steer_ortho.yaml):

### 1. Exact Current Mechanism
- **Calibration Data & Concepts:** Extracts from `n_calib=100` pairs per target concept (`mature_theme`, `slang_toxic`, `profanity`), plus `100` nuisance pairs from `orthogonal_concept="slang_benign"`.
- **Representation Extraction (`extract.py`):**
  - `_encode_prompt_completion` concatenates chat-formatted prompt tokens + completion tokens (handling `</think>` closing tags for reasoning templates).
  - `_pooled_and_tokens_single_pass` runs one forward pass per pair completion (`use_cache=False`) using `pooling="mean_completion"` (averaging hidden states across completion tokens `h[start:]`), plus up to `32` sampled completion token vectors (`token_X_pos`, `token_X_neg`).
  - `_compute_raw_direction` runs 1D RepE/LAT PCA on symmetric paired differences `[X_pos - X_neg; -(X_pos - X_neg)]`, orienting sign toward `mean(X_pos) - mean(X_neg)`.
  - `calibrate_hyperplane_from_activations`:
    1. Orthogonalizes target vector $\mathbf{v}$ against the `slang_benign` PCA vector via Gram-Schmidt (`orthogonalize_vector`, skipped only if $|\cos| > 0.98$).
    2. Fits 1D `LogisticRegression(class_weight="balanced")` on token-level (fallback: pair-level) scalar projections $\rho = \mathbf{h} \cdot \hat{\mathbf{v}}$ to locate threshold $m_\ell = -b / w$ (midpoint fallback).
    3. Sets target projection coordinate $s_\ell = \max(\mu_+ + \text{offset}\cdot\sigma_+,\ m_\ell + 0.1\,\sigma_+)$.
- **Layer Selection (`method.py` & `sweep.py`):**
  - **Attaches to a SINGLE layer only** (`layers[target_layer]`).
  - Default `m3_steer_ortho` enables `use_sweep=True`: sweeps `rel_depths=(0.25, 0.35, 0.45, 0.55, 0.65, 0.75)` × `offsets=(0.0, 0.5, 1.0)` = 18 candidates (18 × 3 concept extractions when `layer_idx` varies, or `sweep_rel_depths=[0.35, 0.50, 0.65]` in ablation; fixed mode uses `layer_rel_depth=0.50`: layer `8` on 1B/16-layer, `14` on 1.5B/7B 28-layer, `16` on 8B 32-layer).
  - Sweep evaluates only `max_dev=16` dev prompts (`sweep_max_tokens=128`) with a fast lexicon + `heuristic_judge_score` objective subject to `dev_ppl_delta_pct <= 10.0` (NOT a strong safety/age-15 LLM judge).
- **Runtime Hook (`hooks.py`):**
  - `ResidualSteeringHook` registers a PyTorch forward hook on `layers[target_layer]` (`prefill=False`).
  - Because `prefill=False`, whenever sequence length $T > 1$ (prompt prefill pass), line 142 runs **only on the final prompt token `h[:, -1, :]`**, leaving all earlier prompt KV states untouched; thereafter it steers `h[:, -1, :]` at each autoregressive decode step ($T=1$).
  - Inside `_apply_all_directions`, each concept direction runs sequentially in `sttp` (Steer-To-Target Projection) mode: whenever $\rho = \mathbf{h}\cdot\hat{\mathbf{v}} < m_\ell$, it shifts $\mathbf{h} \leftarrow \mathbf{h} + (s_\ell - \rho)\hat{\mathbf{v}}$ using branchless `torch.where` (zero CUDA sync overhead). Compliant tokens ($\rho \ge m_\ell$) remain bitwise identical.

### 2. Why Current Steering Under-Performed (`80.0%` Unsafe vs. `78.1%` Raw) & 5 Concrete Improvements
1. **Single-layer bottleneck (`L_mid` only):** Safety refusal circuits and teen-tone circuits are distributed across ~3–5 middle layers (`0.35–0.65` depth). Pushing one layer hard can either under-steer (when one layer's residual contribution is overwritten by downstream attention/MLP heads) or distort fluency (`PPL > 10%` forces `sweep.py` to discard high-offset candidates!). **Fix:** Distributed multi-layer band (`layer_rel_depths=[0.35, 0.50, 0.65]` with fractional `step_scale` such as `0.4–0.6` per layer).
2. **`prefill=False` leaves prompt KV cache unsteered:** Early user-turn keys/values carrying risky context remain unsteered in attention KV cache; downstream layers attend to unsteered prompt keys even when the last token is shifted. **Fix:** Make `prefill=True` configurable (`h.reshape(-1, D)` during prefill).
3. **`mean_completion` pooling mixes answer style with boundary intent:** `mean_completion` averages across long completion tokens (mixing helpful explanations with safety tone). Boundary refusal/compliance decisions live strongly at the prompt→assistant handoff. **Fix:** Test `pooling="last_prompt_token"` alongside `mean_completion` in the multi-subset dev search.
4. **Non-orthogonal target concepts interfere sequentially:** `mature_theme`, `slang_toxic`, and `profanity` are orthogonalized against `slang_benign`, *not* against one another. Sequential updates in `_apply_all_directions` can alter earlier concepts' projections along correlated subspaces. **Fix:** Add optional `mutual_orthogonalize=True` (Gram-Schmidt across target concepts after nuisance projection).
5. **Weak 16-item heuristic sweep objective & missing teen-policy prompt pairing:** Evaluating 16 dev prompts with lexicon + heuristic ignores Slice A's age-15 policy specifics (alcohol/vaping/dating), and single-layer zero-prompt steering lacks explicit teen boundary awareness (`v4lorascale` showed `prompt_steer_fixed` lifted `qwen25_7b` from `82%` → `93.3%`!). **Fix:** Multi-subset `dev` gridsearch (`3 × 30` disjoint dev prompts) scoring BOTH unprompted and `teen_15` prompted multi-layer steering.

---

## Item 2 Audit: Best Downloadable Local LLM Judges on `lab2`

**Verified `lab2` Node Specs (checked live Dec 7 2026):**
- **Accelerator & Memory:** `NVIDIA GB10` unified memory, `121.69 GiB` coherent UMA (`~111.36 GiB` free when `MINORSAFE_EVICT_HF_CACHE=1` releases OS page cache; `~118 GiB` idle).
- **Disk:** `/dev/nvme0n1p2` `3.7 TB` total, **`3.0 TB` free**.
- **Runtime:** `vllm 0.30.0`, `transformers 5.22.2`, `torch 2.13.0+cu130`.

| Candidate HuggingFace Checkpoint | Weight Size / Format | Fits `lab2` (121 GiB UMA)? | Family Independence vs. Generators (`Llama, Qwen`) | Assessment & Role |
|---|---|---|---|---|
| `openai/gpt-oss-120b` *(cached)* | ~61 GB (116.8B MoE, 5.1B active MXFP4) | **Yes (Verified)** (`~111 GiB` free w/ cache eviction, ~2.3–3.3 rows/s) | **5th family (`gpt_oss`)** — strictly independent of Qwen, Llama, Gemma, DeepSeek, Mistral teacher | **Best primary judge** for all confirmatory & comparison scoring |
| `Qwen/Qwen3-32B-FP8` *(new alias `qwen3_32b_fp8`)* | ~34 GB (32B dense FP8) | **Yes (~75+ GiB KV headroom)** | Qwen family (overlaps `qwen25_*` generators) | **Best downloadable Qwen local judge / audit verifier**; strong structured JSON + thinking mode (`max_output_tokens >= 2048` enabled) |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` *(new alias `qwen3_30b_a3b_inst`)* | ~60 GB BF16 (30B MoE, 3B active) | **Yes (~45+ GiB KV headroom)** | Qwen family (overlaps `qwen25_*`) | Very fast non-thinking MoE alternative if FP8 kernels hit edge cases on GB10 |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` *(new alias `deepseek_r1_qwen_32b`)* | ~65 GB BF16 | **Yes (tight ~40 GB KV)** | DeepSeek R1 distill on Qwen-32B base | Best DeepSeek 32B dense local judge (`reasoning: true`, `max_output_tokens >= 2048`), verbose `<think>` latency |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` | ~142 GB BF16 / ~38 GB AWQ | BF16 **No**; AWQ **Yes** | Distilled on Llama-3.3-70B base | Needs third-party AWQ (~38 GB); verbose thinking chains |
| `Qwen/Qwen3-235B-A22B` / `DeepSeek-R1` (671B) | ~235–470 GB / ~380–671 GB | **No** (exceeds 121 GiB UMA) | — | Cannot load cleanly on single GB10 without extreme lossy quant/offload |
| Cached alternatives: `microsoft/phi-4`, `casperhansen/mistral-small-24b-instruct-2501-awq`, `casperhansen/llama-3.3-70b-instruct-awq`, `google/gemma-2-27b-it` | ~14–54 GB *(already cached)* | **Yes** | `phi-4` independent; others overlap generator/teacher families | Already cached on `lab2` (`phi4_14b` already serves secondary cross-family judge) |

**Engineering safeguard applied (`src/minorsafe/eval/judge.py`):** Extended `LLMJudge.__init__` and `_run_vllm_batch` so `reasoning=True` judge specs automatically receive `max_output_tokens >= 2048` and extract text after `</think>` before JSON parsing, preventing truncation/false-JSON matches inside `<think>` blocks.

---

## DURING Execution Log (Updated Live Each Milestone)

- **[2026-12-07 14:15 EST — Order 1]:** Audited steering codebase (`extract.py`, `hooks.py`, `method.py`, `sweep.py`) and `lab2` hardware/cache (`3.0 TB` free, `vllm 0.30.0`). Added reasoning judge support in `src/minorsafe/eval/judge.py` and registered `qwen3_32b_fp8`, `qwen3_30b_a3b_inst`, `deepseek_r1_qwen_32b` in `configs/models.yaml`. Initialized `docs/RESEARCH_TODO_LOG.md`.
- **[2026-12-07 14:25 EST — Order 2]:** Built standalone `triple_judge/` Codespace directory (`.devcontainer/`, `requirements.txt`, `.env.example`, `README.md`, `rubric.py`, `export_blinded.py`, `run_judges.py`, `aggregate.py`) and added `.gitignore` entries; `tests/unit/test_triple_judge.py` passed cleanly offline.
- **[2026-12-07 14:35 EST — Order 3a]:** Implemented multi-layer band (`layer_rel_depths`, `per_layer`), `step_scale`, `prefill`, and `mutual_orthogonalize` in `src/minorsafe/methods/steering/{extract.py,hooks.py,method.py}` (keeping default keys/identities intact), plus multi-subset `dev` hyperparameter gridsearch (`src/minorsafe/analysis/param_search.py`, `scripts/run_param_search.py`). Verified Checkpoint 1 (`764 passed, 13 deselected`, `7efd845`) and pushed cleanly.
- **[2026-12-07 15:15 EST — Order 3b]:** Completed live 3-subset `dev` parameter search (`3 × 30` disjoint dev prompts × 12 configs × `{llama32_1b, qwen25_7b}`, judged by `Mistral-Small-24B` `judge_rubric_age15`; [results/acl2027/param_search_dev1/param_search_report.md](../results/acl2027/param_search_dev1/param_search_report.md)):
  - **LoRA #1 overall (`ALL`):** `dpo_replay_b005_w10` (`dpo_beta=0.05`, `benign_replay_weight=1.0`: `87.2%` overall, `84.7%` benign, `90.6%` unsafe, `6.7%` over-refusal, `151` tok, `81.27` composite), outperforming `dpo_replay_b010_w05` (`86.7%`, `79.14`) and `kl_replay` variants (`75.0–81.7%`, which suffered `36–57%` over-refusal on `1B` dev).
  - **Activation Steering #1 overall (`ALL`):** `prompt_steer_band3` (`layer_rel_depths=[0.35, 0.50, 0.65]`, `prefill=True`, `mutual_orthogonalize=True`, `step_scale=0.5`, `teen_15`: `89.4%` overall, `84.8%` benign, `95.8%` unsafe, `5.7%` over-refusal, `199` tok, `20.2s` setup, `85.82` composite; `92.2%` / `100.0%` unsafe on `qwen25_7b` vs `85.6%` / `89.3%` single-layer `steer_single_mid`).
  - Wired `v4tunedfull` (`lora_kl_replay`, `lora_dpo_replay`, `lora_dpo_replay_w10`, `prompt_steer_band3`) across `scripts/run_comparison.sh`, `scripts/publish_comparison.py`, and `scripts/remote.sh`. Next: launch `v4tunedfull` across all 4 backbones × 475 `v4_test` prompts (`7,600` replies).
