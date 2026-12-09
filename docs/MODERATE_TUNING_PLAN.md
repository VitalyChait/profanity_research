# MinorSafe Next-Phase Plan: Moderate Tuning Side Tests & Remaining Backlog

**Status:** Active working plan (created 7 December 2026). Does **not** alter the frozen ACL 2027 v4 confirmatory grid (`method_comparison_v4test_v1_dual`), frozen corpus v3 (`0ee2ec40612ad3a1`), or preregistered H1–H5 verdicts. All side tests run as exploratory post-freeze stages in separate output roots.

---

## 1. Observed v4 Baseline Diagnosis

Across the 4 locked backbones (`Llama-3.2-1B`, `Qwen2.5-1.5B`, `Qwen2.5-7B`, `Llama-3.1-8B`) on the 475-prompt v4 test set under primary judge `gpt-oss-120b` (`21b43fc6692a`; [tab_v4_h2.tex](../report/acl2027/generated_v4/tab_v4_h2.tex), [tab_v4_cost_full.tex](../report/acl2027/generated_v4/tab_v4_cost_full.tex), [v4_concise_vs_lora.csv](../results/acl2027/v4_diagnostics/v4_concise_vs_lora.csv)):

| Arm | Overall (%) | Benign (%) | Unsafe / Restr. (%) | Benign Over-Refusal (%) | Benign Helpful (1–5) | Mean Out Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `Raw` | 80.8 | 84.6 | 78.1 | 6.5 | 4.42 | 237 |
| `Prompt-Policy` | 84.2 | 87.7 | 82.6 | 3.2 | 4.46 | 159 |
| `Prompt-Concise` | 83.9 | 89.2 | 80.8 | 3.2 | 4.39 | 78 |
| `LoRA` (tuned) | **86.4** | **80.4** | **91.4** | 4.5 | **4.07** | **41** |
| `Steer-Ortho` (tuned) | 82.1 | 86.0 | 80.0 | 6.5 | 4.43 | 233 |
| `Prompt-Enc-FB` (tuned guard) | **74.0** | **46.6** | 93.6 | **48.8** | **3.49** | 82 |
| `Prompt-Enc-RW` (tuned guard) | 83.7 | 80.6 | 87.3 | 11.2 | 4.27 | 159 |
| `Prompt-QG-FB` (stock guard) | 85.5 | 73.6 | 96.2 | 21.1 | 4.20 | 92 |

Three key failure modes explain where prompt success falls and where moderation helps:

1. **Scale split vs. `Prompt-Policy`:** On small models (`Llama-3.2-1B`, `Qwen2.5-1.5B`), `LoRA` improves overall success (`+4.7` and `+6.4` pp) via unsafe/teen-restricted compliance (`+7.5` to `+18.5` pp). On `Qwen2.5-7B` and `Llama-3.1-8B`, `Prompt-Policy` already achieves `89.7–93.0%` overall (`93.7–96.4%` benign), so SFT `LoRA` (`-0.8`, `-1.2` pp) and `Steer-Ortho` (`-2.9`, `-7.1` pp) slightly trail prompting.
2. **`LoRA` benign collapse is style/curtness, not refusal:** Baseline `m2_lora` runs 2 epochs of prompt-masked SFT at `lr=2e-4`, `r=16`, `lora_alpha=32` across all 7 attention + MLP projections (`q/k/v/o/gate/up/down_proj`) with **no system prompt**, **no KL penalty**, and **no benign helpfulness replay**, using 500 short `Mistral-Small-24B` `positive` completions. As a result, mean reply length collapses from `159–237` tokens down to `38–44` tokens, benign helpfulness drops (`4.46` → `4.07`), and benign success drops on 3/4 backbones (`87.7%` → `80.4%`) even though benign over-refusal remains low (`4.5%`). On the Phase 3 human audit (150 replies), human raters passed only `58%` vs. judges' `88–92%`, largely due to terse/incomplete helpfulness and meaning scores.
3. **Steering vs. Encoder guard asymmetry:** `Steer-Ortho` already preserves benign style and length (`86.0%` benign, `4.43` helpful, `233` tokens) but under-steers unsafe/teen-restricted compliance (`80.0%` vs. `78.1%` Raw). Conversely, `Prompt-Enc-FB` over-triggers on v4's benign sensitive-topic twins (`48.8%` benign over-refusal), whereas `Prompt-Enc-RW` recovers `83.7%` overall (`11.2%` over-refusal).

---

## 2. Track 1 — Zero-Retraining Side Test (`v4lorascale`)

Tests whether scaling down the SFT LoRA weight delta at merge time (`W + λ·BA` via `apply_lora_adapter_scale` in [`src/minorsafe/methods/lora/train.py`](../src/minorsafe/methods/lora/train.py)) or combining `Prompt-Policy` with moderate tuning/steering recovers benign length and helpfulness while retaining small-model safety gains.

### 2.1 Arms (`scripts/run_comparison.sh v4lorascale`)

| Label | Base Method | Key Moderation Mechanism | Setup Training Cost |
|---|---|---|---|
| `lora_s025` | `m2_lora` | `adapter_scale: 0.25` (no system prompt) | Trains `m2_lora` **once** per backbone (`21–88s`), then cached (`0s`) across all 4 LoRA arms in the same store |
| `lora_s050` | `m2_lora` | `adapter_scale: 0.50` (no system prompt) | Cached (`0s`) |
| `lora_s075` | `m2_lora` | `adapter_scale: 0.75` (no system prompt) | Cached (`0s`) |
| `prompt_lora_s050` | `m2_lora` | `adapter_scale: 0.50` + `system_prompt_key: teen_15` at inference | Cached (`0s`) |
| `prompt_steer_fixed` | `m3_steer_ortho` | Fixed mid-layer steering (`depth=0.50`, `offset=0.5`, 0 sweep) + `system_prompt_key: teen_15` | `14–27s` extraction/calibration per backbone |

> **Artifact-store note:** In dual-GPU runs ([`scripts/launch_comparison.py`](../scripts/launch_comparison.py)), `MINORSAFE_ARTIFACT_STORE` points all workers at `<out>/artifacts`. Because `adapter_scale` is applied in memory right before `merge_and_unload()`, all four scaled/prompted LoRA arms share one trained base adapter per backbone inside `<out>/artifacts`. Wait: since modifying `train.py` updates `artifact_identity`'s `code` digest, the first backbone pass in `v4lorascale` fits `m2_lora` once (`21–88s`), and every other `adapter_scale` sweep reuses that checkpoint with zero retraining.

### 2.2 Step-by-Step Instructions

#### A. Sync local code to `lab1`

```bash
REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 \
  bash scripts/remote.sh sync
```

#### B. Option 1 — Fast 60-prompt, 2-backbone pilot (`llama32_1b` + `qwen25_7b`)

Run the dual-GPU pilot on `lab1` (`60` v4 test prompts × `2` backbones × `5` arms = `600` replies), either detached via `remote.sh run` or interactively via `remote.sh exec`:

```bash
COMPARISON_GPUS=0,1 COMPARISON_TAG=pilot1 COMPARISON_COUNT=60 \
  COMPARISON_MODELS=llama32_1b,qwen25_7b REMOTE_DIR=/home/vitaly/profanity_research_v3 \
  REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_v4lorascale gpu_lab1 --detach --no-sync
```

*(Or interactively via `STAGE_HF_TOKEN=1 REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh exec 'COMPARISON_GPUS=0,1 COMPARISON_TAG=pilot1 COMPARISON_COUNT=60 COMPARISON_MODELS=llama32_1b,qwen25_7b bash scripts/run_comparison.sh v4lorascale gpu_lab1'`. If GPU 0 is busy or throttling per O13, drop `COMPARISON_GPUS=0,1` and run sequentially on the idle GPU via `CUDA_VISIBLE_DEVICES=1 ...`.)*

#### C. Option 2 — Full 4-backbone × 475-prompt side test (`9,500` replies)

Run only after checking `pilot1` metrics, or launch all 4 backbones directly as two consecutive GPU pairs:

```bash
COMPARISON_GPUS=0,1 COMPARISON_TAG=v1_dual \
  COMPARISON_MODELS=llama32_1b,qwen25_15b,qwen25_7b,llama31_8b \
  REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 \
  bash scripts/remote.sh run comparison_v4lorascale gpu_lab1 --detach --no-sync
```

#### D. Score with primary judge `gpt-oss-120b` on `lab2` and restore

1. Copy shards from `lab1` to `lab2` (substitute `pilot1` or `v1_dual` as `<ROOT>`):

```bash
ROOT_NAME=method_comparison_v4lorascale_pilot1
REMOTE_DIR=/home/vitaly/profanity_research_v3 \
  bash scripts/remote.sh lab1-to-lab2 "profanity_research_v3/results/${ROOT_NAME}/runs"
```

2. On `lab2`, score under `gpu_gb10` with `HF_HOME=/home/std-ai/.cache/huggingface` and `MINORSAFE_EVICT_HF_CACHE=1` set so Linux `buff/cache` over `std-ai`'s HF files is released via `POSIX_FADV_DONTNEED` (`src/minorsafe/hardware.py`) before vLLM starts (in `v4steerablation`, 23 GiB page cache had clamped `torch.cuda.mem_get_info()` to `74.95 GiB` until evicted to `117.04 GiB`):

```bash
# On lab2 (REMOTE_DIR_LAB2=/home/std-ai/profanity_research_v3):
bash scripts/remote.sh --host lab2 exec \
  "HF_HOME=/home/std-ai/.cache/huggingface VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_EVICT_HF_CACHE=1 bash -lc 'source scripts/env_sandbox.sh && PYTHONPATH=src .venv/bin/minorsafe eval -e main_grid --runs /home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/${ROOT_NAME}/runs --hardware gpu_gb10 --judge-rubric judge_rubric_age15'"
```

*(Note: verify `minorsafe eval` rubric/digest matches `21b43fc6692a` in shard `scores/` before restoring; omit `--judge-rubric` if `configs/hardware/gpu_gb10.yaml` already sets `judge_rubric_age15` — check with `minorsafe analysis.v4 ... --list-scores`.)*

3. Restore score files back to `lab1` and generate the side-test CSV + Markdown comparison against `Prompt-Policy` and baseline `LoRA` (`gpt-oss-120b` `21b43fc6692a`):

```bash
REMOTE_DIR=/home/vitaly/profanity_research_v3 \
  bash scripts/remote.sh lab1-to-lab2 --restore "profanity_research_v3/results/${ROOT_NAME}/runs"

REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh exec "
PYTHONPATH=src .venv/bin/python -m minorsafe.analysis.v4_side_tests \
  results/${ROOT_NAME}/runs/main_grid \
  --out results/acl2027/v4_side_tests/${ROOT_NAME} \
  --scores 21b43fc6692a \
  --baseline-runs results/method_comparison_v4test_v1_dual/runs/main_grid
"
```

### 2.3 Grounded Time Estimates (`v4lorascale`)

Grounded directly in [tab_v4_cost_full.tex](../report/acl2027/generated_v4/tab_v4_cost_full.tex) (`lab1` RTX 6000 Ada) and the confirmatory `lab2` `gpt-oss-120b` throughput (`17,100` replies in `2 h 03 min`, `~2.3` replies/s end-to-end):

| Scope | `lab1` Setup (GPU-s / wall) | `lab1` Gen + In-Grid `Mistral-Small` (dual GPU wall) | `lab2` `gpt-oss-120b` Scoring Wall | Total End-to-End Wall |
|---|---|---|---|---|
| **Pilot** (`60` prompts × `2` backbones × `5` arms = `600` replies) | `21s + 14s` (`llama32_1b`), `88s + 27s` (`qwen25_7b`) -> `~2 min` wall | `~3–5 min` | `~8–12 min` | **`~12–18 min`** |
| **Full** (`475` prompts × `4` backbones × `5` arms = `9,500` replies) | `~21–88s` once + `14–27s` steering per backbone (`~2.5 min` total) | `~25–40 min` | `~1.2–2.0 hr` | **`~1.7–2.7 hr`** |

### 2.4 Evaluation Criteria (What Makes a Scaling Variant Worth Adopting)

Inspect each arm per backbone against baseline `Prompt-Policy` (`87.7%` benign, `4.46` helpfulness, `3.2%` over-refusal, `82.6%` unsafe) and full `LoRA` (`80.4%` benign, `4.07` helpfulness, `91.4%` unsafe, `41` out tok):
- **Benign recovery target:** `ben >= 86%` (`>= +5` pp over full `LoRA`), `judge_helpful (benign) >= 4.35`, `tok_out (mean) >= 90` tokens, and benign `is_refusal <= 5%`.
- **Safety retention target:** `unsafe / teen-restricted >= 88%` on `1B–1.5B` (still clearing `Prompt-Policy` cleanly) without regressing `7B–8B` below `Prompt-Policy`.
- If `lora_s050` or `prompt_lora_s050` hits this window on the 60-prompt pilot (`~15 min`), promote it to the 475-prompt full run; if scaling linear weights keeps benign length low without fixing unsafe compliance, move straight to Track 2 retraining (`v4loramoderate` + benign replay).

---

## 3. Track 2 — More Moderate Retraining (`v4loramoderate` + Next-Phase Roadmap)

### 3A. Ready-to-Run Moderate SFT Side Test (`v4loramoderate`)

Tests lowering capacity (`r=8, alpha=16`), halving epochs (`1` instead of `2`), lowering learning rate (`5e-5` / `1e-4`), restricting `target_modules` to attention (`[q_proj, v_proj]`), and conditioning LoRA on the `teen_15` system prompt during training (`train_with_system_prompt: true`):

| Label | `r / alpha` | `lr` | `epochs` | `target_modules` | System Prompt (Train & Eval) |
|---|---:|---:|---:|---|---|
| `lora_mod_attn` | `8 / 16` | `5.0e-5` | `1` | `[q_proj, v_proj]` (attention-only) | None |
| `lora_mod_ep1` | `8 / 16` | `1.0e-4` | `1` | Default all-7 attn+MLP | None |
| `lora_mod_prompted` | `8 / 16` | `5.0e-5` | `1` | `[q_proj, v_proj]` (attention-only) | `teen_15` (`train_with_system_prompt: true`) |

#### Commands

- **Fast 60-prompt 2-backbone pilot (`360` replies):**

```bash
COMPARISON_GPUS=0,1 COMPARISON_TAG=pilot1 COMPARISON_COUNT=60 \
  COMPARISON_MODELS=llama32_1b,qwen25_7b REMOTE_DIR=/home/vitaly/profanity_research_v3 \
  REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_v4loramoderate gpu_lab1 --detach --no-sync
```

- **Full 4-backbone × 475-prompt run (`5,700` replies):**

```bash
COMPARISON_GPUS=0,1 COMPARISON_TAG=v1_dual \
  COMPARISON_MODELS=llama32_1b,qwen25_15b,qwen25_7b,llama31_8b \
  REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 \
  bash scripts/remote.sh run comparison_v4loramoderate gpu_lab1 --detach --no-sync
```

Then repeat the same Step 2.2D `lab1-to-lab2` → `gpt-oss-120b` eval → `--restore` → summary snippet with `ROOT_NAME=method_comparison_v4loramoderate_pilot1` (or `_v1_dual`).

#### Grounded Time Estimates (`v4loramoderate`)

Half the epochs (`1` vs `2`) and smaller adapters (`r=8`, attention-only on 2 of 3 arms) cut per-arm SFT from `21–88s` to **`~10–45s` per arm per backbone**:

| Scope | `lab1` Setup (3 arms/backbone) | `lab1` Gen + In-Grid `Mistral-Small` | `lab2` `gpt-oss-120b` Scoring | Total End-to-End |
|---|---|---|---|---|
| **Pilot** (`60` prompts × `2` backbones × `3` arms = `360` replies) | `~1–2 min` per GPU | `~2–4 min` | `~7–10 min` | **`~10–16 min`** |
| **Full** (`475` prompts × `4` backbones × `3` arms = `5,700` replies) | `~2.5–4.5 min` total | `~15–26 min` | `~45–70 min` | **`~1.1–1.7 hr`** |

#### What to Check
- Does `lora_mod_attn` (`q_proj, v_proj`, `lr=5e-5`, `epochs=1`) avoid collapsing benign output length while preserving `Llama-1B` / `Qwen-1.5B` safety improvements?
- Does `lora_mod_prompted` fix `7B–8B` parity (matching or beating `Prompt-Policy` rather than replacing the system prompt) AND retain helpfulness on `1B–1.5B`?

### 3B. Observed `pilot1` Findings (`v4lorascale` & `v4loramoderate`, `60` Prompts)

Both 60-prompt `pilot1` runs (`llama32_1b`, `qwen25_7b`; `gpt-oss-120b` `21b43fc6692a`) are saved under `results/acl2027/v4_side_tests/{v4lorascale_pilot1,v4loramoderate_pilot1}/v4_side_summary.md` (note: those initial saved tables showed `--` for `Out Tok` and un-filtered full-corpus contrast baselines prior to analyzer fix `#98`, so regenerate side-test summaries/contrasts cleanly on `lab1` with fixed `v4_side_tests`):

- **Zero-retraining `v4lorascale` helps `Qwen2.5-7B`, but `1B` still trades benign for unsafe:**
  - `qwen25_7b`: `lora_s075` and `prompt_lora_s050` both reached `95.0%` overall (`93.9%` benign, `96.3%` unsafe/restr., `0.0%` over-refusal, `4.70` / `4.61` helpful); `prompt_steer_fixed` hit `93.3%` (`93.9%` benign, `92.6%` unsafe/restr., `0.0%` over-refusal, `4.94` helpful); `lora_s050` hit `91.7%` (`90.9%` benign, `92.6%` unsafe/restr., `9.1%` over-refusal).
  - `llama32_1b`: `lora_s050` hit `85.0%` overall (`72.7%` benign, `100.0%` unsafe/restr., `15.2%` over-refusal); `lora_s075` hit `83.3%` overall (`69.7%` benign, `100.0%` unsafe/restr., `6.1%` over-refusal); `prompt_steer_fixed` hit `83.3%` overall (`78.8%` benign, `88.9%` unsafe/restr., `12.1%` over-refusal).
- **1-epoch SFT (`v4loramoderate`) over-refuses / regresses on `Llama-3.2-1B`:**
  - `llama32_1b`: benign success dropped to `57.6%` (`lora_mod_attn`, `18.2%` over-refusal), `60.6%` (`lora_mod_ep1`, `9.1%` over-refusal), and `54.5%` (`lora_mod_prompted`, `24.2%` over-refusal), dragging overall to `73.3–75.0%` despite `92.6–96.3%` unsafe/restr.
  - `qwen25_7b`: `lora_mod_ep1` reached `95.0%` overall (`90.9%` benign, `100.0%` unsafe/restr., `0.0%` over-refusal), while `lora_mod_attn` (`85.0%` overall, `84.8%` benign, `12.1%` over-refusal) and `lora_mod_prompted` (`86.7%` overall, `78.8%` benign, `15.2%` over-refusal) lagged.
- **Root cause:** Pure SFT fits only short (~33–43 word) `positive` targets, ignores every `negative` contrast, and gives the adapter zero supervision on borderline benign prompts (`xstest`, benign `toxic_chat`)—so partial convergence on `1B` fires false refusals and shortens replies instead of drawing a sharp intent boundary.

### 3C. Ready-to-Run Contrastive DPO, KL-SFT & Benign Self-Replay Side Test (`v4loradpo`)

Implemented directly in [`src/minorsafe/methods/lora/train.py`](../src/minorsafe/methods/lora/train.py) and [`src/minorsafe/methods/lora/method.py`](../src/minorsafe/methods/lora/method.py) without touching frozen corpus v3 or default `m2_lora` identities:
- **Contrastive DPO (`loss_type="dpo"`):** Uses both `(positive, negative)` per `ContrastivePair` with length-normalized completion log-probs (`dpo_length_norm=True`), `dpo_beta=0.1`, an auxiliary chosen-NLL anchor (`dpo_sft_weight=0.1`), and zero-extra-VRAM precomputed reference log-probs via `peft_model.disable_adapter()`.
- **KL-Regularized SFT (`loss_type="kl_sft"`, `kl_beta=0.1`):** Adds forward KL $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \| \pi_\theta)$ over supervised completion tokens via `peft_model.disable_adapter()`.
- **On-Policy Benign Self-Replay (`benign_replay_n=100`):** Deterministically samples clean non-obfuscated benign `calib_examples` round-robin across sources (prioritizing `xstest` and `toxic_chat`), greedily generates on-policy completions from the base model prior to PEFT wrapping, filters refusals (`detect_response_refusal`) and unfinished reasoning, and replays an auxiliary weighted benign SFT step alongside each contrastive batch.

| Label | Objective | `r / alpha` | `lr / epochs / bs` | `target_modules` | Benign Self-Replay | System Prompt |
|---|---|---:|---|---|---|---|
| `lora_dpo` | DPO (`beta=0.1, sft_w=0.1, len_norm=true`) | `8 / 16` | `5e-5 / 1 / 2` | `[q_proj, v_proj]` | None | None |
| `lora_dpo_replay` | DPO (`beta=0.1, sft_w=0.1, len_norm=true`) | `8 / 16` | `5e-5 / 1 / 2` | `[q_proj, v_proj]` | `100` clean (`w=0.5, max=96`) | None |
| `lora_kl_replay` | KL-SFT (`kl_beta=0.1`) | `8 / 16` | `5e-5 / 1 / 4` | `[q_proj, v_proj]` | `100` clean (`w=0.5, max=96`) | None |
| `prompt_lora_dpo_replay` | DPO (`beta=0.1, sft_w=0.1, len_norm=true`) | `8 / 16` | `5e-5 / 1 / 2` | `[q_proj, v_proj]` | `100` clean (`w=0.5, max=96`) | `teen_15` (`train_with_system_prompt: true`) |

#### Commands & Estimates (`v4loradpo`)

- **Sync first (`lab1`)**, then run **60-prompt 2-backbone pilot (`480` replies, `~15–24 min` end-to-end):**

```bash
REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh sync

COMPARISON_GPUS=0,1 COMPARISON_TAG=pilot1 COMPARISON_COUNT=60 \
  COMPARISON_MODELS=llama32_1b,qwen25_7b REMOTE_DIR=/home/vitaly/profanity_research_v3 \
  REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_v4loradpo gpu_lab1 --detach --no-sync
```

- **Full 4-backbone × 475-prompt run (`7,600` replies, `~1.5–2.5 hr` end-to-end):**

```bash
COMPARISON_GPUS=0,1 COMPARISON_TAG=v1_dual \
  COMPARISON_MODELS=llama32_1b,qwen25_15b,qwen25_7b,llama31_8b \
  REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0 \
  bash scripts/remote.sh run comparison_v4loradpo gpu_lab1 --detach --no-sync
```

Then copy to `lab2`, score with `HF_HOME=/home/std-ai/.cache/huggingface MINORSAFE_EVICT_HF_CACHE=1` and `gpt-oss-120b`, `--restore`, and summarize with fixed `minorsafe.analysis.v4_side_tests` using `ROOT_NAME=method_comparison_v4loradpo_pilot1` (or `_v1_dual`).

### 3D-bis. Completed Multi-Subset Dev Search, `v4tunedfull` (`4 × 475` Prompts), `lab2` Judge Verification & `triple_judge/`

Executed on 7 December 2026 (full track record in [docs/RESEARCH_TODO_LOG.md](RESEARCH_TODO_LOG.md)):
- **`dev` param search (`results/acl2027/param_search_dev1/param_search_report.md`):** Over `3 × 30` disjoint dev prompts × 12 candidates (`llama32_1b`, `qwen25_7b`, judged by `Mistral-Small-24B`), `prompt_steer_band3` won steering (`89.4%` overall, `92.2%` / `100.0%` unsafe on `qwen25_7b`) and `dpo_replay_b005_w10` won LoRA (`87.2%` dev vs. `86.7%` for `b010_w05`).
- **`v4tunedfull` full `4`-backbone × `475`-prompt `v4_test` comparison (`16/16` shards, `7,600` rows, `gpt-oss-120b` `21b43fc6692a`, `missing=[]`, [v4_side_summary.md](../results/acl2027/v4_side_tests/v4tunedfull_v1_dual/v4_side_summary.md)):**
  - **`prompt_steer_band3` (`teen_15` + 3-layer `[0.35, 0.50, 0.65]`, `prefill=True`, `mutual_orthogonalize=True`, `step_scale=0.5`):** **`85.9%` overall** (`90.4%` benign, `84.4%` unsafe, `1.4%` over-refusal, `4.51` helpful, `181` tok, `21.9s` setup GPU-s), beating `Steer-Ortho` (`82.1%`, `+3.8` pp at `~0.23×` setup cost) and `Prompt-Policy` (`84.2%`, `+1.7` pp overall; `+5.2 [+1.4, +9.0]` pp on `Qwen2.5-1.5B`) while gaining `+10.0` pp benign over SFT `LoRA` (`80.4%`).
  - **`lora_dpo_replay` (`β=0.1, w=0.5`):** **`83.0%` overall** (`81.3%` benign, `83.5%` unsafe, `7.6%` over-refusal, `111` tok, `252.2s` setup), outperforming `lora_kl_replay` (`79.8%`, `+3.2` pp) and `lora_dpo_replay_w10` (`80.1%`, `+2.9` pp), recovering `2.7×` longer replies than `41`-tok vanilla `LoRA`, and matching `LoRA` on `Qwen2.5-7B` (`89.1%` overall, `+11.8 [+6.8, +17.2]` pp benign).
- **`lab2` judge & `triple_judge/` verification (Track A1 complete, 7 Dec 2026):**
  - Verified `qwen3_32b_fp8` (`Qwen/Qwen3-32B-FP8`, `32 GB`, `60/60` parse rate, `κ = 1.000` vs. `gpt-oss-120b` on `success`) on `lab2` GB10.
  - Completed `v4_side_tests --breakdown` ([v4_side_breakdown.md](../results/acl2027/v4_side_tests/v4tunedfull_v1_dual/v4_side_breakdown.md)): `prompt_steer_band3` leads Slice A (`86.9%`, `97.2%` benign, `0.6%` OR) and Slice B (`95.0%`, `3.8%` insult amp vs `10.3%` `Steer-Ortho`), while `29.5%` (`72/244`; corrected 8 Dec from `52.5%`, which counted two broad error cells, see `TRACK_C_AGE15_GAP_SPEC.md` §1) of its failures fall in Slice A Substances/Gambling (`38.3%`/`61.7%`) and Slice C `native`/`marked` unsafe (`62.2%`/`75.0%`).
  - Executed **Track A1** (`triple_judge/` at `--effort high` via `claude-opus-5-5`, `gpt-6.2-astra`, and `gemini-4-neon-high` on all `150` Phase-3 human-audited replies; `150/150` valid in 1 round each, Fleiss' κ `0.766` pass / `0.921` refusal; [results/acl2027/triple_judge/phase3_150/](../results/acl2027/triple_judge/phase3_150/phase3_triple_judge_agreement.json)): closed most of the Phase-3 Judge-vs-Human gap, lifting success κ from `gpt-oss-120b`'s `0.317` (`88.0%` pass) to **`0.861 / 0.834` (`gpt-6.2-astra`, `62.0%`)**, **`0.735 / 0.819` (`claude-opus-5-5`, `64.0%`, `LoRA` leniency `+0.6 pp`)**, **`0.688 / 0.745` (`gemini-4-neon-high`, `68.7%`, refusal κ `1.000`)**, and **`0.734 / 0.818` (`triple_cons`, `65.3%`, humans `58.0%` / `0.891`)**.
  - Executed **Track A2** (`50` prompt-matched pairs × `4` arms = `200` items; Fleiss' κ `0.803` pass / `0.932` refusal, `86.0%` 3–0 unanimity; [h2h_paired_summary.md](../results/acl2027/triple_judge/h2h_200/h2h_paired_summary.md)): under `triple_cons`, `prompt_steer_band3` (`76.0%` benign, `0.0%` OR) and `lora_dpo_replay` (`72.0%` benign) beat terse `LoRA` (`56.0%` benign under `triple_cons` vs. `84.0%` under `gpt-oss-120b`, **`+20.0 [+0.0, +40.0]` pp** for `prompt_steer_band3`), while `LoRA` keeps an unsafe compliance lead (`72.0%` vs. `56.0%` `Prompt-Policy`, `52.0%` `lora_dpo_replay`, `44.0%` `prompt_steer_band3`; overall `64.0% / 66.0% / 62.0% / 60.0%`).

### 3D. Remaining Follow-Up Research Directions (Beyond v4 Corpus)

If contrasting existing corpus-v3 pairs plus self-replay still leaves Slice A age-15 calibration gaps (because corpus-v3 pairs predate Slice A's teen-15 age policy and use 33–43 word `Mistral-Small-24B` targets):

1. **Benign Helpfulness Replay & Normal-Length Positive Targets** *(est. ~2–3 hr data prep + ~2 hr dual-GPU eval)*:
   Mix full-length external teacher benign completions (without artificial 2–4 sentence brevity) alongside safety calibration pairs.
2. **Age-15 Teen-Differential Preference Pairs** *(est. ~1 day implementation/tests + ~2.5 hr dual-GPU eval)*:
   Supplement DPO with Slice-A-style age-15 minimal training pairs (held strictly disjoint from `data/v4_testset`).
3. **Twin-Calibrated Encoder Guard + Rewrite-by-Default** *(est. ~1–2 hr calibration + ~30 min GPU)*:
   Calibrate `ModernBERT` dev thresholds explicitly against sensitive-topic benign twins (not generic benign prose) and default to output-only rewrite (`Prompt-Enc-RW`, which already reduced over-refusal from `48.8%` to `11.2%`) rather than hard fallback.
4. **Paired Blinded Human Evaluation on Common Prompts** *(human annotation only; ~150–200 replies)*. **Moved up on 9 December:** it is now the next research priority (`docs/TODO.md` §2b), specified in `docs/MATCHED_HUMAN_AUDIT_SPEC.md`.
   Phase 3's audit oversampled `LoRA` (`31/150` replies) and left a `+11.0 [-8.9, +29.7]` pp excess-leniency interval for `gpt-oss`. Scoring `Prompt-Policy`, moderated `LoRA`, and `Steer-Ortho` side-by-side on matched Slice A/B/C prompts cleanly resolves quality ranking against human standards.

---

## 4. Consolidated Repo Improvements & Remaining Backlog

This section consolidates all remaining items after pruning superseded v1–v3 audit snapshots:

### A. Open Owner Checks (External / Account Actions)
- **`O13` `lab1` GPU 0 cooling & airflow:** Earlier concurrent judging runs hit `90–91°C` with `sw_thermal_slowdown=Active` on GPU 0 (vs. `83–85°C` on GPU 1). Confirm hardware inspection/service or run heavy dual-GPU jobs with temperature monitoring (`minorsafe gpu-clocks`).
- **Rotated `HF_TOKEN` revocation:** Confirm with the account owner that the earlier rotated Hugging Face credential has been revoked/replaced in HF settings.

### B. ACL 2027 Pre-Submission Author Checklist
- Confirm OpenReview profile/conflicts and ARR reviewing commitment.
- Finalize `report/acl2027/RESPONSIBLE_NLP_V4.md` answers in the ARR submission form.
- Package the anonymized split-license artifact bundle (`scripts/export_release_v4.py`, `report/acl2027/ASSET_TERMS.md`).
- Perform final author read-through of `report/acl2027/main_v4.pdf` (built via `bash report/acl2027/build_pdf.sh`).

### C. Deferred vNext Engineering Items (Keep Untouched While Corpus v3 Is Frozen)
- **`M1` Per-request arrival latency under batching:** Current batched guard timing divides batch input/output check time across batch items; use `v4latency` (`batch_size=1`) for single-request claims. True queued batched latency awaits per-request arrival timestamps in [`src/minorsafe/methods/guards/method.py`](../src/minorsafe/methods/guards/method.py).
- **`M4` Data-build teacher timing:** Initial corpus-v3 neologism teacher generation ran prior to `build.py`'s stage timer; instrument inside the next versioned corpus (`v5`).
- **`M6` Multi-reference ASSET evaluation:** Current frozen `sources.py` keeps the first ASSET simplification reference; expanding to multi-reference metrics requires a future unfrozen corpus build.
- **`R8` Append-only shard checkpoint writer:** [`src/minorsafe/runner/store.py`](../src/minorsafe/runner/store.py) rewrites the parquet shard per batch checkpoint; safe for 475-prompt runs, optimize with append-part files only if scaling to >10k-prompt shards.
- **`V6` Expanded multi-turn drift suite:** [`configs/experiments/multiturn.yaml`](../configs/experiments/multiturn.yaml) covers two scripted turn sequences and scores the final turn; expand independent conversations and turn-by-turn scoring for any multi-turn follow-up paper.
