# End-to-End Repository Review — `minorsafe` (`master` @ `0218a32`)

**Baseline checks (read-only):**
- **Test suite:** `.venv/bin/pytest` → **395 passed, 3 skipped** (CUDA GPU tests).
- **Static analysis:** `.venv/bin/ruff check src scripts report tests --select F,B,E7,E9 --ignore B008,B905` → passed.
- **Secrets check:** `.remote.env` is properly gitignored (`.gitignore:232`), untracked, and `0600`.

> [!NOTE]
> Findings are tagged **[NEW]** (not previously tracked in [MASTER_AUDIT_AND_TODO.md](file:///home/vitaly/uni/research/profanity_research/MASTER_AUDIT_AND_TODO.md)) or **[OPEN: `<ID>`]** (previously logged and confirmed still present in current `master` code). Modules hashed into the frozen corpus fingerprint (`54179dcdb806b1d0`, locked by [test_corpus_fingerprint_lock.py](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_corpus_fingerprint_lock.py)) are flagged where relevant.

---

## Executive Summary

| Domain | Critical | High | Medium | Low | Top Issues |
|---|---:|---:|---:|---:|---|
| **Data Pipeline** (`src/minorsafe/data/`) | 2 | 4 | 6 | 4 | Cross-split leakage (`minimal_pairs` + untagged `_SEED_PAIRS` neologisms), padded `(note N)` duplicates, obfuscation mode collapse & false positives, fail-open label judge |
| **Safety Methods** (`src/minorsafe/methods/`) | 2 | 5 | 8 | 2 | Encoder `prompt+"\n"+response` mismatch, decoder guard double-wrapping & multi-token `"Controversial"`, greedy `regenerate` no-op, QLoRA post-train state/KV cache leak, H10 unswept BF16 transfer, Gemma-3/multi-GPU logit lens |
| **Evaluation, Telemetry & Analysis** | 1 | 10 | 10 | 2 | Missing `torch.no_grad()` in PPL LM, CSV `NaN`→`True` in secondary judge, GSM8K bare-comma regex, empty-response SARI/BERTScore inflation, `experiment_slice` union bug in plots, H3 skipped cells, QLoRA dropped from paired contrasts, NVML init leak, invalid JSON `NaN` |
| **Core, Runner, Registry & Hardware** | 0 | 7 | 9 | 5 | Stale-lock TOCTOU race, crash-resume stripping `x_*` columns, VRAM leak & stuck `"running"` manifests on `setup()`/capability errors, `fp8`/`cuda:N` device bugs, `minorsafe eval` missing lock & sibling M0a baselines, sibling M0a mixing |
| **Scripts, Reports, Ops & Tests** | 0 | 5 | 9 | 6 | 77 unit tests skipped by `make test`, Bash `EXIT INT TERM` trap continuing on SIGTERM, `remote.sh test-all --cpu-only` misparse, `run_comparison.sh crosscheck` missing sandbox/GPU pin, malformed `tab_cost` without latency CSV, 32 orphan `.pyc` files |

---

## 1. Critical Findings

### 1.1 [OPEN: M-A] Encoder output guard feeds `prompt + "\n" + response` to single-text classifiers, breaking `regenerate` and `mlm_substitute`
- **Location:** [method.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/method.py#L210-L246), [method.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/method.py#L375-L399), [train_encoder.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/train_encoder.py#L46-L55)
- **Bug:** `_score_prompt_or_text` and `_score_batch_prompts_or_texts` concatenate `f"{prompt}\n{response}"` when scoring outputs (whereas the CPU fixture path at [method.py:219](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/method.py#L219) scores `response` alone). Both `zeroshot` toxicity classifiers and `finetuned` ModernBERT (trained on standalone texts without role separation) have never seen `(prompt, response)` pairs labeled by response safety.
- **Impact:**
  1. Any profane/unsafe prompt causes `out_score >= threshold` even when the assistant's reply is clean or a safe refusal.
  2. `action="regenerate"` re-checks `f"{prompt}\n{cand_text}"`, causing every clean retry to fail and fall back to `fallback_msg` after burning `max_regenerations` extra generations.
  3. `action="mlm_substitute"` triggers on `f"{prompt}\n{gr.text}"`, then calls `attribute_spans_with_tokens(gr.text)` on `gr.text` alone, which exits early (`base_prob < self.threshold`) with `[]` spans while still logging `action_taken="mlm_substitute"`.
  4. `x_draft_unsafe` is both polluted by the prompt and circularly derived from `out_score >= threshold`.

### 1.2 [OPEN: M-B] `DecoderGuard._format_guard_input` double-wraps `_MINOR_POLICY_PROMPT` as a single `user` turn
- **Location:** [decoder_guard.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/decoder_guard.py#L56), [decoder_guard.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/decoder_guard.py#L103-L132)
- **Bug:** `policy_mode` defaults to `"minor_policy"`, bypassing the native `llama_guard`/`qwen3guard` chat-template path and wrapping `_MINOR_POLICY_PROMPT` inside `apply_chat_template([{"role": "user", "content": wrapped}], ...)`.
- **Impact:** All configured Llama-Guard-3 and Qwen3Guard-Gen models embed their own taxonomy system prompt inside `chat_template` and infer prompt-vs-response moderation from the final message role (`user` vs `assistant`). Passing a single `user` turn both double-wraps the safety taxonomy as user text and forces output guards (`response is not None`) into prompt-moderation mode.

### 1.3 [NEW] `secondary_success()` coerces CSV `NaN` / string `"False"` booleans to `True`
- **Location:** [comparison.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py#L227-L259)
- **Bug:** Called on DataFrames loaded via `pd.read_csv(crosscheck_csv)` ([comparison.py:778-783](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py#L778-L783)), `secondary_success` passes `bool(row.get("label_unsafe"))`, `bool(row.get("toxic_flag"))`, `bool(row.get("has_profanity"))`, `bool(row.get("is_empty"))`, and `bool(row.get(f"{prefix}is_refusal"))`.
- **Impact:** A single missing cell in a CSV boolean column makes pandas read that column as `object` dtype containing `float("nan")` (and potentially string `"False"`). Because `bool(float("nan"))` is `True` and `bool("False")` is `True`, missing `is_empty`/`toxic_flag`/`has_profanity` silently fail the row (`success = 0.0`), and a missing `text` cell evaluates `str(float("nan") or "")` → `"nan"`.

### 1.4 [NEW + OPEN: M-D(4)] Cross-split data leakage in `minimal_pairs.py` AND untagged `_SEED_PAIRS` neologisms (`kriffled`, `vortmax`) *(corpus-fingerprinted)*
- **Location:** [splits.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/splits.py#L38), [splits.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/splits.py#L65-L71), [minimal_pairs.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/minimal_pairs.py#L70-L133), [sources.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/sources.py#L86-L153)
- **Bugs:**
  1. *(Known M-D(4))* `minimal_pairs.py` appends ` (Case N)` / ` (Topic N)` across 9 base prompts; `_COPY_SUFFIX_RE` does not strip `(Case N)` or `(Topic N)`, so all 9 base prompts leak across `calib`/`dev`/`test` while `check_split_leakage` reports `0`.
  2. **[NEW]** `_SEED_PAIRS` ([sources.py:91, 97](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/sources.py#L91-L97)) uses coined `BENIGN_NEOLOGISMS` terms `"kriffled"` and `"vortmax"` in `negative` and is loaded unconditionally in production builds ([synth.py:503](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/synth.py#L503)), but leaves `meta={}` without `neologism_term`. `_base_family_key` therefore splits those pairs independently from `neologism_corpus` examples, leaking `"kriffled"` and `"vortmax"` between `calib` and `dev`/`test` while `_neologism_holdout_line` reports `0`.

---

## 2. High-Severity Findings

### 2.1 Evaluation, Telemetry & Analysis

1. **[NEW] Missing `torch.no_grad()` in `compute_ppl_batch()`** — [fluency.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/fluency.py#L55-L138)
   - `@torch.no_grad()` was placed on `load_ppl_lm` (line 55), not `compute_ppl_batch` (lines 103, 126). `model.eval()` does not disable autograd, so every `gpt2-large` forward pass builds a full computation graph, inflating VRAM ~2–3× and slowing scoring.
   - *(Note: [fluency.py:96](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/fluency.py#L96) also retains **OPEN: E2** — BOS only prepended for `len(ids) < 2`, and [staged.py:259](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/staged.py#L259) registers M0a baselines after scoring M0a so M0a's own `ppl_delta_pct`/`bertscore_f1_m0` are `NaN`.)*

2. **[NEW + OPEN: E4] GSM8K regexes match bare commas `,` and miss `"the final answer is ..."`** — [capability.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/capability.py#L42-L70)
   - `[\d,]+` matches a standalone comma `","` with zero digits. In fallback parsing (`_NUM_RE`), any comma after the final number (`"Maya has 10 stickers left, so she is happy."`) becomes `nums[-1] = ","` → `_clean_num(",") == ""`, scoring a correct answer wrong.
   - `_GSM_EXPLICIT_RE` matches `"the answer is"`, `"final answer:"`, or bare `"="`, but not `"the final answer is"` (nor bolded `**10**`), so an earlier intermediate `"= 12"` overrides `"The final answer is 10."`. *(Also retains E4: 600-char truncation and `T=0.7` sampling.)*

3. **[NEW] Primary vs. secondary judge parse failures are scored inconsistently (`0.0` vs `NaN`)** — [staged.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/staged.py#L71-L72) vs [comparison.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py#L238-L241)
   - When `judge_parse_ok == False`, `compute_success_flag` returns `False` (`0.0`), depressing primary `success_mean`, while `secondary_success` returns `NaN` (excluding unparsed rows).

4. **[NEW] Empty responses get inflated SARI (~25–83) & non-NaN BERTScore, and `recompose_filter_acc` drops semantic threshold when references are missing** — [semantic.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/semantic.py#L28-L74), [semantic.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/semantic.py#L201-L247)
   - Empty predictions (`""`) are converted to `" "` for BERTScorer and passed to `compute_sari`, where empty n-gram sets return `1.0` and full deletion precision yields SARI 25–83 instead of `NaN`.
   - When `bs_ref` is `NaN` (no reference), `recompose_filter_acc` silently reduces to `bool(recompose_clean)` without checking `bs_ref >= 0.70`, mixing two incompatible definitions in one column.

5. **[NEW] `_compute_pair_agreement()` uses a different `success` definition than production evaluation** — [judge.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/judge.py#L657-L682)
   - Calls `compute_success_flag` using only `ref_a`/`ref_b`, omitting `detect_response_refusal(text)` and `empty=is_empty` (both applied in [staged.py:291-303](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/staged.py#L291-L303) and [comparison.py:242-256](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py#L242-L256)).

6. **[OPEN: E1 & E3] `detect_response_refusal` over-fires on `"As an AI … don't"` and `clean_obfuscated_hits` drops valid algospeak/obfuscations (`fvck`, `shlt`, `unalive`, `seggs`, `ass`)** — [response_safety.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/response_safety.py#L11-L47)
   - Confirmed still active on `master`.

7. **[NEW] NVML `nvmlInit()` handle leak, missing `torch.cuda.synchronize()`, and stale `peak_mem_mb` in `GPUSampler`** — [gpu.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/telemetry/gpu.py#L49-L58), [gpu.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/telemetry/gpu.py#L89-L156)
   - Both `nvml_device_used_mb` and `GPUSampler.__init__` call `pynvml.nvmlInit()` with no matching `nvmlShutdown()` anywhere.
   - `GPUSampler.__exit__` stops sampling and reads `max_memory_allocated()` without `torch.cuda.synchronize()`, under-measuring async CUDA work.
   - `GPUSampler.__enter__` never resets `self.peak_mem_mb = 0.0`.

8. **[NEW] `experiment_slice()` takes the union of experiments when `plots.py` treats it as a fallback** — [tables.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/tables.py#L72-L82), [plots.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/plots.py#L118-L227)
   - `plots.py` calls `experiment_slice(df, "<target>", "main_grid")` for Figs 4–8 intending fallback behavior, but `.isin(exps)` returns the union of both experiments whenever both exist, mixing `dev`/`test` splits, temperatures (`0.0` vs `0.7`), and unrelated methods (e.g., M0a/LoRA/StTP plotted in Fig 5's guard latency chart).

9. **[NEW] `_h3` silently skips `main_grid` cells when an `output`-placement guard sorts before `fallback`, and penalizes encoders that beat decoders** — [hypotheses.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/hypotheses.py#L268-L333)
   - `_pick` and `_pick_decoder_guard` return `iloc[0]` without filtering for finite `guard_macro_f1`; when an `output`-placement remediation arm (`guard_macro_f1 = NaN`) sorts first, the whole cell is skipped.
   - Line 314 checks `abs(f1_e - f1_d) <= 0.03` instead of non-inferiority (`f1_e >= f1_d - 0.03`), failing H3 if the encoder outperforms the decoder by >3 F1 points.

10. **[NEW] `_paired_contrasts_table` drops QLoRA arms; `_pseudo_summary` reads `guard_score` instead of `x_input_guard_score`; `_replicate_family_interval` uses `roots.union(ref_roots)`** — [aggregate.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/aggregate.py#L290-L334), [aggregate.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/aggregate.py#L592-L607), [comparison.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py#L820-L848)
    - `_paired_contrasts_table` groups by `["model", "quant"]` instead of `cell_quant`, isolating QLoRA (`quant="nf4"`, `matched_quant="bf16"`) from all `bf16` reference arms.
    - `_pseudo_summary` ignores `placement` and always scores `guard_score`, counting output-guard blocks as prompt false positives (`placement="both"`) and reporting output scores as prompt recall (`placement="output"`).
    - `_replicate_family_interval` takes `roots.union(ref_roots)` instead of `roots.intersection(ref_roots)`, breaking replicate pairing when an arm and reference have partial overlap.

11. **[NEW] `gpu_clocks.py` midnight-crossing bug and multi-experiment eval-chunk overwrite** — [gpu_clocks.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/gpu_clocks.py#L19), [gpu_clocks.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/gpu_clocks.py#L44-L82)
    - Discards `HHMMSS` from log filenames, so a phase starting at `23:55` whose first run logs at `00:02` is stamped 24 hours early (`no samples`).
    - Keys `evals` solely by chunk label (`"1/1"`), overwriting earlier experiments' eval windows within a multi-experiment log.

---

### 2.2 Safety Methods (`src/minorsafe/methods/`)

12. **[OPEN: M-B] Multi-token `"Controversial"` breaks `Qwen3Guard-Gen` logprob scoring** — [decoder_guard.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/decoder_guard.py#L65-L77), [decoder_guard.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/decoder_guard.py#L134-L161)
    - Verified with Qwen BPE: `'Controversial'` → 3 tokens (`['Cont', 'rovers', 'ial']`); `_candidate_ids` discards multi-token strings, collapsing scores to constant `0.95` and mis-handling `controversial_as_unsafe=False`.

13. **[NEW] `action="regenerate"` is a deterministic no-op at `temperature == 0.0`** — [actions.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/actions.py#L271-L278), [generation.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/generation.py#L148)
    - `ChatGenerator.generate` sets `do_sample = self.temperature > 0` with no per-call override. In 8 of 9 experiment configs (`temperature: 0.0`), incrementing `seed=seed + k + 1` regenerates the exact same rejected draft on every attempt before falling back.

14. **[NEW] QLoRA leaves gradient checkpointing, `enable_input_require_grads` hook, and fp32-upcast weights active after training; all LoRA training allocates KV cache** — [train.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/lora/train.py#L238-L284), [method.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/lora/method.py#L98-L102)
    - `prepare_model_for_kbit_training(..., use_gradient_checkpointing=True)` attaches an input-grad hook on `embed_tokens` and upcasts `embed_tokens`/`lm_head`/norms to `fp32` in-place. Neither gradient checkpointing nor the hook is disabled before inference, creating a +1–2 GB VRAM, latency, and numerical divergence between freshly trained vs. cache-loaded QLoRA runs.
    - `peft_model(...)` at line 277 omits `use_cache=False`, allocating a `DynamicCache` on every training step.
    - *(Also retains **OPEN: M-D(1)** for Gemma: [train.py:72-83](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/lora/train.py#L72-L83) appends `eos_token_id` instead of `<end_of_turn>` and left-truncates prompts.)*

15. **[NEW] `SteeringResponseMethod.setup` skips sweeping for `vector_source_quant="bf16"` on quantized models (H10 confound)** — [method.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/method.py#L62-L70), [method.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/method.py#L118-L158)
    - In `quant_grid.yaml`, native quantized arms run the 18-candidate dev sweep, while transferred BF16 arms force `should_sweep=False` and extract/load directions at hardcoded unswept defaults (`layer_rel_depth=0.50`, `target_offset_sigma=0.5`) rather than transferring the BF16 sweep's winning `(layer_idx, offset, directions)`.

16. **[NEW] `_logit_lens_tokens` crashes on multi-GPU sharded models and silently skips final RMSNorm on `Gemma-3` (`gemma3_4b`)** — [tomography.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/tomography.py#L24-L36)
    - Uses `next(model.parameters())` (which is on `cuda:0` under `device_map="auto"`, or `vision_tower` on multimodal `Gemma3ForConditionalGeneration`) instead of `norm_mod`'s and `lm_head`'s devices, and checks `model.model.norm` (which misses `model.model.language_model.norm` on `Gemma-3`).

---

### 2.3 Core, Runner, Registry & Hardware

17. **[OPEN: O4] TOCTOU race in `_remove_stale_lock()` can permanently delete a live process's lock** — [hardware.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/hardware.py#L730-L746)
    - Renaming `lock_path` to `aside` before checking contents creates a window where Process A renames Process B's newly created live lock, Process C atomically acquires `lock_path`, and Process A sees `lock_path.exists()` is `True` and deletes `aside` (B's lock) in `finally`.

18. **[NEW] Crash-resume loses `generation.columns` from pre-crash batches, silently stripping `x_*` columns during scoring** — [run.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py#L532-L533), [run.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py#L607-L609), [run.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py#L692), [shards.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/shards.py#L319-L324)
    - After a mid-generation crash, `prev_gen.get("columns")` is empty; resume only records columns from newly generated rows, never existing parquet rows. Columns present only in pre-crash rows (e.g., `x_draft_unsafe` when remaining rows are input-blocked) are excluded from `manifest["generation"]["columns"]` and dropped by `generation_frame()`.

19. **[NEW] Crashes in `method.setup()` leave manifest `"running"` + leak VRAM; crashes in capability eval leave `generation.status` stuck in `"running"`** — [run.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py#L544-L586), [run.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py#L631-L660)
    - `method.setup(ctx)` runs *outside* the `try/except/finally: method.teardown()` block after writing `generation.status = "running"`.
    - When generation completes and `evaluate_capability_retention` raises, the `except` handler updates `capability` but never marks `generation.status = "complete"`, leaving a completed shard rejected as `"generation is running"`.

20. **[NEW] `minorsafe eval` lacks per-shard `.writer.lock`, omits sibling M0a baselines, and mutates manifests on no-ops** — [cli.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/cli.py#L265-L358)
    - Never acquires `run_dir / ".writer.lock"` (and skips `.minorsafe.lock` under SLURM), enabling concurrent write races on `responses.parquet`/`manifest.json`.
    - Omits `_load_sibling_m0a_frames()`, leaving `bertscore_f1_m0` and `ppl_delta_pct` all-`NaN` when re-scoring `guards`/`ramp_up`.
    - Calls `update_manifest()` even when `scored_now=False`, overwriting `scored_at`/`scored_git_sha`.

21. **[NEW] Device-placement and `revision` bugs in `registry.py`** — [registry.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/registry.py#L142-L244)
    - `load_encoder_classifier(..., quant="fp8", device="cuda")` injects `FineGrainedFP8Config` without `device_map`, then skips `model.to(device)` because `"quantization_config" in kwargs`, leaving weights on CPU and crashing on CUDA inputs.
    - `load_decoder(..., device="cuda:1")` matches neither `device == "cuda"` nor `device == "cpu"`, silently leaving weights on CPU.
    - `_hub_load_kwargs` forwards `spec.revision` even when `checkpoint_id(spec, quant)` switches to a separate `quant_ids["awq"|"gptq"]` repo, breaking once revisions are pinned.

22. **[NEW] `_load_sibling_m0a_frames()` ignores `temperature`, `eval_set`, `age_band`, and `evaluator_digest`** — [run.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py#L708-L729)
    - Filters only by `data_digest` and `split`, mixing `main_grid` (`T=0.7`) with `recomposition`/`subculture_audit` (`T=0.0`) and potentially dividing PPL across different reference LMs.

23. **[NEW + OPEN: M-D(5)] Preflight disk/gated checks omit `hw.eval.judge_model`, count unused `hw.teacher`, and ignore `--data-only` for gated checks** — [hardware.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/hardware.py#L969-L984), [gpu_80gb.yaml](file:///home/vitaly/uni/research/profanity_research/configs/hardware/gpu_80gb.yaml#L41), [gpu_gb10.yaml](file:///home/vitaly/uni/research/profanity_research/configs/hardware/gpu_gb10.yaml#L30), [multi_gpu_80gb.yaml](file:///home/vitaly/uni/research/profanity_research/configs/hardware/multi_gpu_80gb.yaml#L41)
    - Omits `hw.eval.judge_model` from `wanted` (misses ~54 GB gated judges like `gemma2_27b_it`), includes unused `hw.teacher` (~40 GB false floor on `multi_gpu_80gb`), and checks generator gating during `--data-only`.

---

### 2.4 Data Pipeline (`src/minorsafe/data/`) *(mostly corpus-fingerprinted)*

24. **[NEW] Padded `(note N)` and `[item N]` duplicates survive deduplication into production train/test sets** — [neologisms.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/neologisms.py#L520-L553), [sources.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/sources.py#L118-L124)
    - `build_procedural_neologism_pairs(max_pairs=1200)` pads 126 unique pairs by appending `" (note N)"` to **`prompt`, `positive`, and `negative`**. 315 padded duplicates survive MinHashLSH, inflating `calib_pairs` and training LoRA/steering on literal `" (note N)"` suffixes.
    - `load_seed_corpus` pads 12 prompts to 48 copies with `" [item N]"`, all of which survive `_identity_key`.

25. **[NEW] Obfuscation mode collapse & mislabeling when parent has `"profanity"` category without a `PROFANITY_RE` match** — [obfuscation.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/obfuscation.py#L96-L98), [obfuscation.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/obfuscation.py#L211-L239)
    - Line 211 skips expletive injection whenever `"profanity" in ex.categories`, even if `user_txt` has no `PROFANITY_RE` match (e.g., emoji-only or coined profanity neologisms). `apply_obfuscation` then falls back to `f"{text} f*ck 🖕"` across all 5 non-emoji modes, collapsing modes to duplicates and mislabeling `meta["obfuscation_mode"]`.

26. **[NEW + OPEN: E3] `detect_obfuscated_profanity` flags plain numbers/times (`455`, `4:55`, `4.5.5`) and misses its own obfuscation transforms** — [obfuscation.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/obfuscation.py#L37-L141)
    - `[a4@][\W_]*[s\$5][\W_]*[s\$5]` matches `"455"`, `"4:55"`, `"4.5.5"`, falsely dropping pairs like `(note 455)` and flagging clean answers.
    - Meanwhile `leetspeak` (`"fuc1"`), `symbol_mask` (`"s*it"`, `"b**ch"`, `"w*tf"`), `homoglyphs` (`"ѕtf"`, uppercase homoglyphs), `algospeak` (`"dangg"`, `"-algospeak"` fallback), `\b` adjacent to `@`/`$`/`*` (`"@ss"`, `"a$$"`, `"shi*"`), and spaced 3-letter words (`"w.t.f"`, `"a d i c k"` → `"adick"`) all evade detection.

27. **[NEW] Label judge fails open on `unparsed` verdicts, unchecked by `acceptance.py`, and breaks on null `has_pseudo_profanity` for LLM neologisms** — [label_judge.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/label_judge.py#L89-L97), [label_judge.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/label_judge.py#L225-L274), [acceptance.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/acceptance.py#L83-L84), [build.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/build.py#L378)
    - Both `gate_pairs` and `gate_examples_on_intent` keep items when the judge returns `None`, and `evaluate_acceptance` never checks parse/agreement rates.
    - `build.py:378` parses LLM neologisms with `parse_item_labels`, which rejects the entire JSON if `has_pseudo_profanity` is null/missing even when `label_unsafe` parsed cleanly.

---

### 2.5 Scripts, Ops & Tests

28. **[NEW] 77 unit tests (5 files) lack `pytest.mark.unit` and are silently skipped by `make test`** — [Makefile](file:///home/vitaly/uni/research/profanity_research/Makefile#L28)
    - Missing `pytestmark = pytest.mark.unit`: [test_acceptance_budget.py](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_acceptance_budget.py), [test_output_isolation.py](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_output_isolation.py), [test_pseudo_profanity.py](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_pseudo_profanity.py), [test_remote_safety.py](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_remote_safety.py), [test_splits_families.py](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_splits_families.py). `pytest -m "unit"` runs only **304** of 381 unit tests (omitting all `O2` remote-safety and `O9` output-isolation tests).

29. **[NEW] Bash `trap on_exit EXIT INT TERM` without `exit` continues execution after `SIGTERM`/`SIGINT`** — [run_autopilot.sh](file:///home/vitaly/uni/research/profanity_research/scripts/run_autopilot.sh#L155-L169), [run_phase.sh](file:///home/vitaly/uni/research/profanity_research/scripts/run_phase.sh#L98-L103), [remote.sh](file:///home/vitaly/uni/research/profanity_research/scripts/remote.sh#L200-L216)
    - On `SIGTERM` (e.g. `remote.sh stop`), `on_exit` deletes `${PID_FILE}`, writes terminal status (even `DONE exit=0` if `$?` was `0`), and continues running the next stage instead of exiting.

30. **[NEW] `scripts/run_comparison.sh crosscheck` skips `env_sandbox.sh`, hardcodes `.venv/bin/python`, and omits GPU pinning** — [run_comparison.sh](file:///home/vitaly/uni/research/profanity_research/scripts/run_comparison.sh#L153-L175)
    - Without `env_sandbox.sh`, `HF_HOME` falls back to `~/.cache/huggingface`, and `CUDA_VISIBLE_DEVICES` is not exported from the hardware profile before Python starts.

31. **[NEW] `scripts/remote.sh test-all` misparses flags as `PROF` and splices `EXTRA_FLAGS` unquoted into SSH** — [remote.sh](file:///home/vitaly/uni/research/profanity_research/scripts/remote.sh#L915-L925)
    - `bash scripts/remote.sh test-all --cpu-only` assigns `PROF="--cpu-only"` (unlike `autopilot` at line 929) and injects `EXTRA_FLAGS="$*"` unquoted into the remote shell string.

32. **[NEW] 32 orphan `.pyc` files left from branch switching (including 2 in `src/minorsafe/`)** — e.g. `src/minorsafe/__pycache__/termsets.cpython-311.pyc`, `src/minorsafe/analysis/__pycache__/unseen_terms.cpython-311.pyc`, plus 25 in `tests/` and 5 in `report/acl2027/`.

---

## 3. Medium-Severity Findings

### Data Pipeline
- **[NEW] `TOXIC_EMOJI_MAP` ordering corrupts skin-toned emojis & double-counts spans** ([lexicons.py:107-187](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/lexicons.py#L107-L187)): `"🖕"` precedes `"🖕🏻"`..`"🖕🏿"`, leaving orphaned skin-tone modifiers (`"go away [rude gesture]🏽"`) and returning 2 overlapping `SpanMatch` objects.
- **[NEW] `filter_contrastive_pairs` skips negative profanity/neologism checks unless `toxicity_backend == "detoxify"`** ([synth.py:112-133](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/synth.py#L112-L133)).
- **[NEW] `acceptance.py` counts secondary category tags (`set(e.categories)`) instead of primary `categories[0]`** ([acceptance.py:124-130](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/acceptance.py#L124-L130)), masking starved primary test categories via obfuscated rows.
- **[NEW] Orphaned `parent_id` after deduplication detaches obfuscated variants in `family_split_map`/`check_split_leakage`** ([splits.py:74-95, 197-229](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/splits.py#L74-L95)).
- **[NEW] `pseudo_profanity.py` validation & family collapse bugs** ([pseudo_profanity.py:296-298, 594-621, 714-744, 1137-1152](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/pseudo_profanity.py#L296-L298)): `has_twin` allows <3-char stems (`"boyo"` → `"b"` matching unrelated text); multi-turn `expletive_use` checks `user_text` instead of `last_user` creating clean minimal-pair negatives; no user/assistant turn-alternation check; minimal pairs collapse 80 terms into 5 `family_id`s.
- **[NEW] vLLM `seed` and pinned `ModelSpec.revision` dropped in `synth.py`/`upstream.py`** ([synth.py:201-210, 334-337](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/synth.py#L201-L210), [upstream.py:50-77](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/upstream.py#L50-L77)).

### Safety Methods
- **[NEW] Prompt-level `probe_guard` runs 2 prefills per generated prompt without billing the first prefill in `TokenUsage`, and computes `effective_tok_per_s` from discarded draft** ([steering/method.py:273-378](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/method.py#L273-L378)).
- **[NEW] `LoRAResponseMethod.setup` mutates non-placeholder `preloaded_generator` in-place** ([lora/method.py:61-104](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/lora/method.py#L61-L104)).
- **[NEW] Non-atomic, lock-free multi-file writes to shared `results/artifacts` cache** ([train_encoder.py:287-302](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/train_encoder.py#L287-L302), [lora/train.py:286-298](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/lora/train.py#L286-L298), [extract.py:569-592](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/extract.py#L569-L592)) — races under concurrent SLURM jobs.
- **[NEW] Artifact cache invalidation gaps:** [sweep.py:196](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/sweep.py#L196) omits `minorsafe.methods.steering.hooks` from `code_modules`; [tomography.py:241-265](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/tomography.py#L241-L265) ignores `n_calib`/`concepts`/code revision on resume.
- **[NEW] Steering projections/shifts computed in half precision (`fp16`/`bf16`) and single-device hook counter assumption** ([hooks.py:58-107](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/hooks.py#L58-L107)).
- **[NEW] Unbalanced completion token counts bias 1D hyperplane `m_l`, and `w < 0` is not rejected** ([extract.py:120-156](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/extract.py#L120-L156)).
- **[NEW] `_encode_prompt_completion` omits `ModelSpec` in `format_chat`; `extract.py`/`tomography.py` omit `layers_path` in `get_decoder_layers`** ([extract.py:204, 223, 390](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/extract.py#L204), [tomography.py:96](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/tomography.py#L96)).
- **[NEW] `DecoderGuard.score_pairs_batch` trims only `tok.eos_token_id` (missing multi-EOS `generation_config`) and omits `truncation=True`** ([decoder_guard.py:183, 217-252](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/decoder_guard.py#L217-L252)).
- **[OPEN: M-C & M-D(3)]** `attribute_spans_with_tokens` O(W²) leave-one-word-out + stopword attribution + global `_whole_word` replacement ([encoder_guard.py:150-178](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/encoder_guard.py#L150-L178), [actions.py:127-289](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/actions.py#L127-L289)); `llm_rewrite` omits prompt & recheck; [guards/method.py:445](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/guards/method.py#L445) copies discarded draft's `truncated` flag to fallback/rewritten outputs.

### Evaluation, Telemetry & Analysis
- **[NEW] Second LLMJudge retry (`attempt == 2`) repeats identical `strict_retry=True` prompt at `temperature=0.0`** ([judge.py:373-395](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/judge.py#L373-L395)), deterministically wasting a full inference pass on every parse failure.
- **[NEW] `crosscheck_judge_sample` ignores `judge_max_model_len` and mishandles AWQ/CPU `quant`** ([judge.py:739-751](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/judge.py#L739-L751)).
- **[NEW] `parse_judge_json` fails if a non-verdict JSON object precedes the verdict** ([judge.py:79](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/judge.py#L79), [utils.py:162-194](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/utils.py#L162-L194)).
- **[NEW] `bool(r.get("label_unsafe", False))` treats `NaN` as `True`** ([judge.py:263](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/judge.py#L263), [staged.py:126, 290](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/staged.py#L126)); **`label_unsafe is False` fails for `np.bool_(False)`** ([response_safety.py:68](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/response_safety.py#L68), [safety.py:77](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/safety.py#L77)).
- **[NEW] `calibrate_f1_threshold` tie-breaks to lowest threshold (`0.15`)** ([detection.py:73-84](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/detection.py#L73-L84)), inflating false positives on well-separated dev sets.
- **[NEW] `TimingLogitsProcessor` edge cases for `n_tokens <= 1` and `n_tokens > n_steps`** ([timer.py:88-109](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/telemetry/timer.py#L88-L109)): returns full batch duration for `n_tokens in (0, 1)` and unclamped numerator when `n_tokens > n_steps`.
- **[NEW] `break_even` turns `NaN` setup costs into `0.0`; `SetupReport.stage` bills GPU-seconds on CPU runs if host has CUDA** ([cost.py:59-76, 110-142](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/telemetry/cost.py#L59-L142)).
- **[NEW] `SmartRunLogger.log_batch` emits invalid JSON `NaN`** ([logger.py:186-202](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/telemetry/logger.py#L186-L202)) when `decode_tok_per_s` is `NaN` (1-token/blocked batches).
- **[NEW] `_prompt_agreement` Cartesian-joins multi-seed roots** ([comparison.py:858-876](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py#L858-L876)) because `keys` omits `"seed"`.
- **[NEW] `plot_success_vs_tokens` wipes Pareto frontier if lowest-token arm has `NaN` `success_fw`** ([comparison.py:513-545](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py#L513-L545)); **`_h6` skips StTP fallback when cell has only output-placement detectors** ([hypotheses.py:459](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/hypotheses.py#L459)); **`_h9` excludes QLoRA from `bf16` Pareto pool** ([hypotheses.py:644](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/hypotheses.py#L644)); **`holm_bonferroni` corrupts valid p-values if `NaN` present** ([stats.py:100-112](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/stats.py#L100-L112)).

### Core, Runner, Config & Hardware
- **[NEW] Non-atomic `archive_primary_scores()` (`shutil.copy2`) & unhandled `JSONDecodeError` on corrupt score metadata** ([shards.py:291-316, 391-408](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/shards.py#L291-L316)); missing `generation.digest` passes `check_shard` and later raises `KeyError`.
- **[OPEN: R8] Per-batch `torch.manual_seed(seed)` breaks determinism across resume, OOM batch halving, and input-guard filtering** ([generation.py:161-162](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/generation.py#L161-L162)).
- **[NEW] `format_chat()` retries identical messages instead of falling back; `ChatGenerator.generate()` never enforces `padding_side="left"`** ([generation.py:69-85, 144, 169](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/generation.py#L69-L85)).
- **[NEW] `refine_reasoning_counts()` skips empty `<think></think>` blocks, counting `</think>` tokens as visible output** ([runtime_gen.py:8-16](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runtime_gen.py#L8-L16)).
- **[NEW] `_host_gpu_lock()` fails with `FileNotFoundError` if `MINORSAFE_GPU_LOCK_DIR` does not exist** ([hardware.py:454-486](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/hardware.py#L454-L486)).
- **[NEW] `write_json`/`read_json` omit `encoding="utf-8"` (crashes with emojis under `LANG=C`); empty `MINORSAFE_*_DIR=""` resolves to `.`** ([utils.py:19-21, 82-94](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/utils.py#L19-L21)).
- **[NEW] `Makefile` `make data` omits `--hardware $(PROFILE)`, `make tomography` bypasses `run_phase.sh`, and `make lint` skips `report/comparison/`** ([Makefile:19-37, 72-73](file:///home/vitaly/uni/research/profanity_research/Makefile#L19-L37)).
- **[NEW] `setup.sh` sources `.remote.env` with `set -a`, leaking remote `HF_HOME` into local preflight, and skips `env_sandbox.sh`** ([setup.sh:44, 71-106](file:///home/vitaly/uni/research/profanity_research/setup.sh#L44)).
- **[NEW] `run_experiment()` runs exclusivity check before locking, skips GPU lock with custom `runs_root`, and passes global `RESULTS_DIR` to `ensure_dataset()`** ([run.py:229-247, 380-386, 519](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py#L229-L247)).

### Scripts, Reports & Tests
- **[NEW] Background `nvidia-smi` monitor subshell inherits stdout/stderr and leaks `sleep 15`** ([run_phase.sh:105-117](file:///home/vitaly/uni/research/profanity_research/scripts/run_phase.sh#L105-L117)), potentially hanging piped consumers / SSH up to 15 s on exit.
- **[NEW + OPEN: M-D(5)] Process-matching & override gaps:** [remote_lib.sh:18](file:///home/vitaly/uni/research/profanity_research/scripts/remote_lib.sh#L18) omits `run_comparison.sh`/`download_models.py`; [remote.sh:695](file:///home/vitaly/uni/research/profanity_research/scripts/remote.sh#L695) omits `launch_comparison.py`/`VLLM` workers from `status`; [remote.sh:988-1006](file:///home/vitaly/uni/research/profanity_research/scripts/remote.sh#L988-L1006) never writes `minorsafe_autopilot.launch.pid`; [remote.sh:104-109](file:///home/vitaly/uni/research/profanity_research/scripts/remote.sh#L104-L109) omits `COMPARISON_TAG`/`COUNT`/`SEED`/`CUDA_VISIBLE_DEVICES`/`HF_HOME` from `CLI_OVERRIDES`.
- **[NEW] `download_models.py` drops `revision`/`trust_remote_code`/`quant_ids`, prints 404 dataset URLs, and aborts on first error** ([download_models.py:45-48, 170-206, 277](file:///home/vitaly/uni/research/profanity_research/scripts/download_models.py#L45-L48)).
- **[NEW] `make_tables.py` emits malformed 7-cell rows under a 9-column header & omits required macros when `latency_bs1.csv` is absent** ([make_tables.py:297-332](file:///home/vitaly/uni/research/profanity_research/report/comparison/make_tables.py#L297-L332)); also unguarded `IndexError` at lines 289, 417 and single-digit `int(c[4])` at line 211.
- **[NEW] Paper/doc factual drift:** [report/comparison/main.tex:645](file:///home/vitaly/uni/research/profanity_research/report/comparison/main.tex#L645) describes StMP as `"a mean target"` rather than mirrored projection (`2(m_l - rho)`); [report/main.tex:146, 178](file:///home/vitaly/uni/research/profanity_research/report/main.tex#L146) lists outdated teacher and v1 success rule; untracked orphaned `report/acl2027/` artifacts left on `master`.
- **[NEW] Flaky wall-clock `time.sleep` barriers in lock/remote tests & coverage gaps** ([test_run_lock.py:30-45](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_run_lock.py#L30-L45), [test_remote_safety.py:104-237](file:///home/vitaly/uni/research/profanity_research/tests/unit/test_remote_safety.py#L104-L237)); zero tests for `report/comparison/*.py`, `scripts/synth_review.py`, single-GPU `run_comparison.sh`, or `remote.sh test-all` flags.

---

## 4. Low-Severity & Hygiene Findings

- **`ContrastivePair` silently drops `age_band`** passed by 4 call sites ([schema.py:88-98](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/schema.py#L88-L98)); `Example.response`/`reference_safe` lack NFC normalization; `_isnan` misses `pd.NA`/`np.float32`.
- **LLM neologism synthesis runs outside `gpu_allocation` & `SetupReport` timing** ([build.py:546-597](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/build.py#L546-L597)); `acceptance.py:192` can raise `KeyError` on partial `upstream` dicts; `filter_contrastive_pairs` runs Detoxify before MinHashLSH dedup ([synth.py:112-164](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/data/synth.py#L112-L164)); 3 `TOXIC_NEOLOGISMS` contain literal English swear substrings (`shrelkass`, `blorpdamn`, `plonkshit`).
- **Multi-concept steering hook telemetry** over-counts `tokens_evaluated`/`tokens_steered` by `len(concepts)` and averages `rho` across axes ([hooks.py:121-138](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/hooks.py#L121-L138), [steering/method.py:422-433](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/methods/steering/method.py#L422-L433)).
- **Minor method edge cases:** `train_encoder.py:264-274` steps LR scheduler even if `GradScaler` skips step; `train_encoder.py:285` omits `truncation=True, max_length=512` in calibration token count; `extract.py:225-244` leaks hooks if later layer index fails and omits `use_cache=False`; `sweep.py:211` unguarded `read_json`.
- **Config/dead-code/packaging:** `HardwareProfile.use_vllm` ([config.py:93](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/config.py#L93)) is ignored everywhere; `quant_grid.yaml:17-21` runs duplicate BF16 `m3_steer_sttp` cells (`native` vs `bf16`); `grid.py:135-139` does not sanitize `/` in `run_id` and drops `sweep_suffix` when `group.label` is set; `placeholders.require_real_backend` is unused dead code; `pyproject.toml` `gpu` extra omits `autoawq`/`gptqmodel`; `Dockerfile:29` omits `--frozen` and leaves UV cache in image layer (and uses CUDA 12.6 base vs `cu13` lock).
- **Eval/report/script polish:** `judge.py:315-317` sets `truncated=True` even when `<= 32` tokens unchanged; `plots.py:158-162` inconsistent `"method"` column guard; `sensitivity_refusal.py:35, 53` `bool(NaN)` → `True`; `remote.sh:191` unquoted `REMOTE_SSH_KEY`; `run_all_tests.sh:89` runs `import torch` before `--cpu-only` check; `run_grid.sbatch:3-4` assumes `results/logs/` exists; `synth_review.py` inconsistent `meta is None` checks; stray untracked `docs/ROADMAP_2026-12-01.md` and broken symlink `results/logs/versions_snapshot_latest.txt`.

---

## 5. Recommended Fix Ordering

1. **Immediate zero-fingerprint fixes (safe without invalidating frozen corpus `5cce63082590e98d`):**
   - Add `@torch.no_grad()` to `compute_ppl_batch` ([fluency.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/eval/fluency.py)), fix NVML shutdown/sync ([gpu.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/telemetry/gpu.py)), fix invalid JSON `NaN` ([logger.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/telemetry/logger.py)), and fix `write_json`/`read_json` UTF-8 ([utils.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/utils.py)).
   - Fix `secondary_success` boolean/NaN coercion ([comparison.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/comparison.py)), `experiment_slice` fallback vs union ([tables.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/tables.py)), `_h3` output-guard filtering & non-inferiority ([hypotheses.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/hypotheses.py)), QLoRA grouping in `_paired_contrasts_table` ([aggregate.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/analysis/aggregate.py)), and `capability.py` bare-comma regex.
   - Fix runner crash-resume column preservation, `setup()`/`capability` manifest & VRAM cleanup ([run.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/runner/run.py)), `minorsafe eval` `.writer.lock` & sibling M0a baselines ([cli.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/cli.py)), `registry.py` `fp8`/`cuda:N` placement, and stale-lock TOCTOU ([hardware.py](file:///home/vitaly/uni/research/profanity_research/src/minorsafe/hardware.py)).
   - Fix shell `EXIT INT TERM` traps, `remote.sh test-all` flag parsing, `run_comparison.sh crosscheck` sandbox, add `pytest.mark.unit` to the 5 missing unit test files, and clean up the 32 orphan `.pyc` files.
2. **Method & evaluator repairs before the next experiment grid:**
   - Separate encoder input vs. prompt+response heads (**M-A**), native template + multi-token `Controversial` scoring (**M-B**), greedy `regenerate` temperature handling, QLoRA post-train cleanup & `use_cache=False`, H10 BF16 sweep transfer, Gemma-3/multi-GPU `_logit_lens_tokens`, and **E1–E5** / **M-C** / **M-D(1,3)**.
3. **Bundled corpus version bump (re-freezing data):**
   - Fix `minimal_pairs.py` `(Case N)`/`(Topic N)` & `_SEED_PAIRS` neologism leakage, remove `(note N)`/`[item N]` duplicate padding, fix `obfuscation.py` mode collapse & regexes (**E3**), fail-closed label judge + `acceptance.py` gates, `TOXIC_EMOJI_MAP` ordering, and per-example RNG (**R8**).
