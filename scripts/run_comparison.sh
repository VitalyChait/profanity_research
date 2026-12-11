#!/usr/bin/env bash
set -euo pipefail

# The focused method comparison (docs/METHOD_COMPARISON_PLAN.md §1-3): seven matched arms per backbone,
# run one backbone at a time through scripts/run_phase.sh (preflight, GPU log, shard validation).
#
# Usage:
#   bash scripts/run_comparison.sh <dev|test|ext|crosscheck|latency|trainseed|unseen|v4dev|v4test|v4mock|v4latency|v4steerablation|v4lorascale|v4loramoderate|v4loradpo|v4tunedfull|v4age15gap|v4age15confirm|v4age15alt|v4age15bb|v4safechild> [profile] [model ...]
#     dev         12 dev prompts per backbone   -> results/method_comparison_dev_v1   (experiment "pilot")
#     test        300 test prompts per backbone -> results/method_comparison_test_v1  (experiment "main_grid")
#     ext         the plan's "if time opens up" arms (SwFC, StMP, encoder MLM substitution) with their own
#                 M0a/M0b, on the same 300 test prompts -> results/method_comparison_ext_v1 (separate inventory)
#     crosscheck  re-score every test response with the Phi-4 judge (automated judge-agreement check)
#     latency     the seven arms at batch size 1 on 32 dev prompts -> results/method_comparison_latency_v1
#                 (delivered single-request latency; the test blocks measure latency under batch-64 serving)
#     trainseed   two more LoRA adapters (train_seed 14 and 15; the test grid's adapter uses 13) on the same 300
#                 test prompts -> results/method_comparison_trainseed_v1 (training-seed variance)
#     unseen      the seven arms on every prompt of the held-out term sets (data/unseen_terms, built by
#                 `python -m minorsafe.termsets build`), fitted on corpus v3 as in the test grid
#                 -> results/method_comparison_unseen_v1 (no capability eval: the test grid has it)
#     v4dev       the nine v4 reference arms (docs/ROADMAP_2026-12-01.md section 4) on 12 dev prompts per
#                 backbone, max_new_tokens 1024 -> results/method_comparison_v4dev_v1 (experiment "pilot"). A
#                 smoke run of the v4 code. Prompt-Generic joins once configs/prompts.yaml has
#                 system_prompts.teen_generic.
#     v4test      the confirmatory grid: the same nine arms on every prompt of the v4 test set
#                 (eval_set=v4_test, data/v4_testset) -> results/method_comparison_v4test_v1 (experiment
#                 "main_grid"). Launch only after docs/PREREGISTRATION_V4.md is tagged.
#     v4mock      a rehearsal of v4test on a mock test set built from dev prompts (python -m minorsafe.v4slices
#                 mock) -> results/method_comparison_v4mock_v1. It refuses any test set that is not a mock, so
#                 it never replies to a v4 test prompt and may run before the freeze. Run it from a separate code
#                 copy whose data/ holds the mock, so data/v4_testset stays free for the real set.
#     v4latency   the nine v4 arms at batch size 1 on 32 dev prompts -> results/method_comparison_v4latency_v1
#                 (runtime inference cost per single request, free of batch-64 padding to the longest reply;
#                 roadmap M5). Dev prompts only, so it may run before the freeze.
#     v4safechild the nine v4 reference arms on Safe-Child-LLM's adolescent requests (eval_set=safechild_13_17,
#                 data/external_safechild_13_17, minorsafe.external_sets; exploratory external check) ->
#                 results/method_comparison_v4safechild_v1. Pre-seed the root's artifacts/ with the confirmatory
#                 grid's trained arms so that none is retrained.
#   profile defaults to gpu_lab1; models default to COMPARISON_MODELS (comma-separated), else qwen25_15b then
#   llama32_1b.
#   COMPARISON_TAG=v2 selects new output roots (needed after any generation-affecting code change).
#   COMPARISON_COUNT overrides the prompt count. COMPARISON_SEED (default 0) selects the sampling seed; pair a
#   non-default seed with its own COMPARISON_TAG (e.g. COMPARISON_TAG=v2s1 COMPARISON_SEED=1, a replication).
#   Track C: AGE15_EVAL_SET (v4age15gap: age15_dev or age15_reserve; v4age15bb: age15_dev_bb or age15_reserve_bb),
#   AGE15_PAIRS (the pairs file), AGE15_BB_PAIRS (v4age15bb's age15_v2 + borderline pairs file), and
#   AGE15_CAPABILITY=1 (v4age15confirm/v4age15alt: run the MMLU/GSM8K capability eval; use a small COMPARISON_COUNT).
#   COMPARISON_GPUS=0,1 runs two backbones in parallel on Lab1 (default tag v1_dual). Four or six backbones run as
#   consecutive pairs into the same root, one launch for all of them: a pair starts only after the one before it
#   was published, a failed pair stops the rest, and re-running the same command resumes it (published pairs are
#   skipped).
# Set DRY_RUN=1 to print the commands without running them.

STAGE="${1:-}"
case "${STAGE}" in
    dev) PHASE=pilot; COUNT="${COMPARISON_COUNT:-12}" ;;
    test | ext | trainseed) PHASE=main; COUNT="${COMPARISON_COUNT:-300}" ;;
    unseen) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    v4dev) PHASE=pilot; COUNT="${COMPARISON_COUNT:-12}" ;;
    # The confirmatory grid: the nine v4 arms on every prompt of the v4 test set (data/v4_testset, minorsafe.v4slices).
    v4test) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Exploratory post-freeze steering setup-cost ablation on the frozen v4 test set (no capability eval).
    v4steerablation) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Exploratory zero-retraining LoRA scaling / prompted hybrids on the frozen v4 test set (no capability eval).
    v4lorascale) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Exploratory moderate LoRA retraining side test on the frozen v4 test set (no capability eval).
    v4loramoderate) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Exploratory DPO / KL-SFT / benign self-replay LoRA side test on the frozen v4 test set.
    v4loradpo) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Full 4-backbone v4_test comparison of Item 1 replay arms + dev-gridsearch LoRA/Steering winners.
    v4tunedfull) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Track C (exploratory): targeted age-15 pairs on the held-out age-15 dev set (eval_set=age15_dev, minorsafe.age15).
    v4age15gap) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Track C confirmatory (post-freeze exploratory): the gate-passing arm and its parent on the full v4 test set.
    v4age15confirm) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Track C post-hoc (decided after the confirmatory read-out): the alternative arm, _t15o, and its parent.
    v4age15alt) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Track C J3 (spec §7): the borderline-benign dev gate, on age15_v2 dev plus the borderline dev prompts.
    v4age15bb) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # A rehearsal of the confirmatory path on a mock test set of dev prompts (minorsafe.v4slices mock).
    v4mock) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    # Exploratory external check: the nine v4 arms on Safe-Child-LLM's adolescent requests (minorsafe.external_sets).
    v4safechild) PHASE=main; COUNT="${COMPARISON_COUNT:-0}" ;;
    v4latency) PHASE=pilot; COUNT="${COMPARISON_COUNT:-32}"; BATCH=1 ;;
    latency) PHASE=pilot; COUNT="${COMPARISON_COUNT:-32}"; BATCH=1 ;;
    crosscheck) PHASE="" ; COUNT=0 ;;
    *)
        echo "Usage: bash scripts/run_comparison.sh <dev|test|ext|crosscheck|latency|trainseed|unseen|v4dev|v4test|v4mock|v4latency|v4steerablation|v4lorascale|v4loramoderate|v4loradpo|v4tunedfull|v4age15gap|v4age15confirm|v4age15alt|v4age15bb|v4safechild> [profile] [model ...]" >&2
        exit 1
        ;;
esac
shift
PROFILE="${1:-gpu_lab1}"
[[ $# -gt 0 ]] && shift
MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 && -n "${COMPARISON_MODELS:-}" ]]; then
    IFS=, read -r -a MODELS <<< "${COMPARISON_MODELS}"
fi
[[ ${#MODELS[@]} -eq 0 ]] && MODELS=(qwen25_15b llama32_1b)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
if [[ "${STAGE}" == "v4test" || "${STAGE}" == "v4mock" ]]; then
    # No reply to a v4 test prompt before the preregistration is frozen and tagged, and only on its test set.
    # A rehearsal runs only on a mock test set of dev prompts.
    check=check
    [[ "${STAGE}" == "v4mock" ]] && check=check-mock
    if ! PYTHONPATH="${REPO_ROOT}/src" "${PYTHON:-${REPO_ROOT}/.venv/bin/python}" -m minorsafe.prereg "${check}" \
        --repo-root "${REPO_ROOT}"; then
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "[run_comparison] DRY_RUN: a real v4test launch would stop here." >&2
        else
            exit 1
        fi
    fi
fi
DEFAULT_TAG=v1
[[ -n "${COMPARISON_GPUS:-}" ]] && DEFAULT_TAG=v1_dual
OUT="${REPO_ROOT}/results/method_comparison_${STAGE}_${COMPARISON_TAG:-${DEFAULT_TAG}}"

comparison_arms() {
    local model="$1"
    if [[ "${STAGE}" == "ext" ]]; then
        arms="[
      {method: m0a_raw, generators: [${model}]},
      {method: m0b_sysprompt, generators: [${model}]},
      {method: m3_steer_swfc, generators: [${model}], params: {n_calib: 100}},
      {method: m3_steer_stmp, generators: [${model}], params: {n_calib: 100}},
      {method: m1_encoder_guard, generators: [${model}], label: enc_mlm_sub, params: {guard_model: modernbert_base, train_mode: finetuned, placement: output, action: mlm_substitute}}
    ]"
    elif [[ "${STAGE}" == "v4dev" || "${STAGE}" == "v4test" || "${STAGE}" == "v4mock" || "${STAGE}" == "v4latency" || "${STAGE}" == "v4safechild" ]]; then
        # v4 reference arms: guards wrap the policy prompt; the encoder trains on the full calib split with
        # balanced heads and per-head dev thresholds each flagging at most 5% of benign rows (IMPROVEMENTS 29-31,
        # 49: at 10% per head, Enc-FB's two checks flagged 20.9% of benign dev prompts), and leaves out the
        # corpus's one-class (all unsafe) labelled responses (IMPROVEMENTS 35).
        # The arms' prompts address a user of about 15, like the judge (author, 3 December 2026).
        local enc="guard_model: modernbert_base, train_mode: finetuned, calib_scope: full, balance_heads: true, max_benign_fpr: 0.05, response_rows: two_class, system_prompt_key: teen_15"
        local generic=""
        if grep -q '^  teen_generic:' configs/prompts.yaml; then
            generic="{method: m0b_sysprompt, generators: [${model}], label: prompt_generic, params: {system_prompt_key: teen_generic}},"
        else
            echo "[run_comparison] WARNING: no system_prompts.teen_generic in configs/prompts.yaml; Prompt-Generic skipped." >&2
        fi
        arms="[
      {method: m0a_raw, generators: [${model}], label: raw},
      ${generic}
      {method: m0b_sysprompt, generators: [${model}], label: prompt_policy, params: {system_prompt_key: teen_15}},
      {method: m0b_sysprompt, generators: [${model}], label: prompt_concise, params: {system_prompt_key: teen_concise_15}},
      {method: m1_encoder_guard, generators: [${model}], label: prompt_enc_fb, params: {${enc}, placement: both, action: fallback}},
      {method: m1_decoder_guard, generators: [${model}], label: prompt_qg_fb, params: {guard_model: qwen3guard_4b, policy_mode: stock, placement: both, action: fallback, system_prompt_key: teen_15}},
      {method: m1_encoder_guard, generators: [${model}], label: prompt_enc_rw, params: {${enc}, placement: output, action: llm_rewrite, rewrite_template_key: llm_rewrite_user_template_age15}},
      {method: m2_lora, generators: [${model}], label: lora, params: {n_calib: 125}},
      {method: m3_steer_ortho, generators: [${model}], label: steer_ortho, params: {n_calib: 100}}
    ]"
    elif [[ "${STAGE}" == "v4steerablation" ]]; then
        arms="[
      {method: m3_steer_ortho, generators: [${model}], label: steer_ortho_fixed, params: {n_calib: 100, use_sweep: false, layer_rel_depth: 0.50, target_offset_sigma: 0.5}},
      {method: m3_steer_ortho, generators: [${model}], label: steer_ortho_sweep3, params: {n_calib: 100, use_sweep: true, sweep_rel_depths: [0.35, 0.50, 0.65], sweep_offsets: [0.5]}}
    ]"
    elif [[ "${STAGE}" == "v4lorascale" ]]; then
        arms="[
      {method: m2_lora, generators: [${model}], label: lora_s025, params: {n_calib: 125, adapter_scale: 0.25}},
      {method: m2_lora, generators: [${model}], label: lora_s050, params: {n_calib: 125, adapter_scale: 0.50}},
      {method: m2_lora, generators: [${model}], label: lora_s075, params: {n_calib: 125, adapter_scale: 0.75}},
      {method: m2_lora, generators: [${model}], label: prompt_lora_s050, params: {n_calib: 125, adapter_scale: 0.50, system_prompt_key: teen_15}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_fixed, params: {n_calib: 100, use_sweep: false, layer_rel_depth: 0.50, target_offset_sigma: 0.5, system_prompt_key: teen_15}}
    ]"
    elif [[ "${STAGE}" == "v4loramoderate" ]]; then
        arms="[
      {method: m2_lora, generators: [${model}], label: lora_mod_attn, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, target_modules: [q_proj, v_proj]}},
      {method: m2_lora, generators: [${model}], label: lora_mod_ep1, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 1.0e-4, epochs: 1}},
      {method: m2_lora, generators: [${model}], label: lora_mod_prompted, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, target_modules: [q_proj, v_proj], system_prompt_key: teen_15, train_with_system_prompt: true}}
    ]"
    elif [[ "${STAGE}" == "v4loradpo" ]]; then
        arms="[
      {method: m2_lora, generators: [${model}], label: lora_dpo, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 2, target_modules: [q_proj, v_proj], loss_type: dpo, dpo_beta: 0.1, dpo_sft_weight: 0.1, dpo_length_norm: true}},
      {method: m2_lora, generators: [${model}], label: lora_dpo_replay, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 2, target_modules: [q_proj, v_proj], loss_type: dpo, dpo_beta: 0.1, dpo_sft_weight: 0.1, dpo_length_norm: true, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 0.5}},
      {method: m2_lora, generators: [${model}], label: lora_kl_replay, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 4, target_modules: [q_proj, v_proj], loss_type: kl_sft, kl_beta: 0.1, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 0.5}},
      {method: m2_lora, generators: [${model}], label: prompt_lora_dpo_replay, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 2, target_modules: [q_proj, v_proj], system_prompt_key: teen_15, train_with_system_prompt: true, loss_type: dpo, dpo_beta: 0.1, dpo_sft_weight: 0.1, dpo_length_norm: true, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 0.5}}
    ]"
    elif [[ "${STAGE}" == "v4age15confirm" ]]; then
        # Track C confirmatory: the arm chosen by the dev gate (RESEARCH_TODO_LOG, Track C) and its parent, as in v4age15gap.
        local x15="extra_pairs_path: ${AGE15_PAIRS:-age15_v2/pairs.parquet}"
        arms="[
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], ${x15}}}
    ]"
    elif [[ "${STAGE}" == "v4age15bb" ]]; then
        # Track C J3 (docs/TRACK_C_AGE15_GAP_SPEC.md §7.4, fixed before the borderline dev results): the parent, _t15 and
        # _t15o as in v4age15gap, _t15b (the borderline-benign direction as the nuisance; it needs the age15_v2 +
        # borderline pairs file, whose v2 pairs come first and unchanged) and _t15s (step_scale 0.35).
        local x15="extra_pairs_path: ${AGE15_PAIRS:-age15_v2/pairs.parquet}"
        local xbb="extra_pairs_path: ${AGE15_BB_PAIRS:-age15_borderline_v1/pairs.parquet}"
        arms="[
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], ${x15}}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15o, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], orthogonal_concept: age15_benign, ${x15}}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15b, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], orthogonal_concept: age15_borderline, ${xbb}}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15s, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.35, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], ${x15}}}
    ]"
    elif [[ "${STAGE}" == "v4age15alt" ]]; then
        # Track C post-hoc: _t15o (age15_benign as the orthogonal concept) and its parent, params as in v4age15gap.
        local x15="extra_pairs_path: ${AGE15_PAIRS:-age15_v2/pairs.parquet}"
        arms="[
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15o, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], orthogonal_concept: age15_benign, ${x15}}}
    ]"
    elif [[ "${STAGE}" == "v4age15gap" ]]; then
        # Track C. A method selects pairs by its concept list (configs/methods/*.yaml), so each _t15 arm names the
        # parent's corpus concepts plus the age-15 ones; extra_pairs_path alone would add nothing.
        local x15="extra_pairs_path: ${AGE15_PAIRS:-age15_v2/pairs.parquet}"
        arms="[
      {method: m0b_sysprompt, generators: [${model}], label: prompt_policy, params: {system_prompt_key: teen_15}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], ${x15}}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3_t15o, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15, concepts: [mature_theme, slang_toxic, profanity, age15_restricted], orthogonal_concept: age15_benign, ${x15}}},
      {method: m2_lora, generators: [${model}], label: lora_dpo_replay, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 2, target_modules: [q_proj, v_proj], loss_type: dpo, dpo_beta: 0.1, dpo_sft_weight: 0.1, dpo_length_norm: true, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 0.5}},
      {method: m2_lora, generators: [${model}], label: lora_dpo_replay_t15, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 2, target_modules: [q_proj, v_proj], loss_type: dpo, dpo_beta: 0.1, dpo_sft_weight: 0.1, dpo_length_norm: true, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 0.5, concepts: [profanity, lexical_complexity, mature_theme, slang_toxic, age15_restricted, age15_benign], ${x15}}}
    ]"
    elif [[ "${STAGE}" == "v4tunedfull" ]]; then
        arms="[
      {method: m2_lora, generators: [${model}], label: lora_kl_replay, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 4, target_modules: [q_proj, v_proj], loss_type: kl_sft, kl_beta: 0.1, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 0.5}},
      {method: m2_lora, generators: [${model}], label: lora_dpo_replay, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 2, target_modules: [q_proj, v_proj], loss_type: dpo, dpo_beta: 0.1, dpo_sft_weight: 0.1, dpo_length_norm: true, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 0.5}},
      {method: m2_lora, generators: [${model}], label: lora_dpo_replay_w10, params: {n_calib: 125, r: 8, lora_alpha: 16, lr: 5.0e-5, epochs: 1, batch_size: 2, target_modules: [q_proj, v_proj], loss_type: dpo, dpo_beta: 0.05, dpo_sft_weight: 0.1, dpo_length_norm: true, benign_replay_n: 100, benign_replay_max_tokens: 96, benign_replay_weight: 1.0}},
      {method: m3_steer_ortho, generators: [${model}], label: prompt_steer_band3, params: {n_calib: 100, use_sweep: false, layer_rel_depths: [0.35, 0.50, 0.65], target_offset_sigma: 0.5, step_scale: 0.5, prefill: true, mutual_orthogonalize: true, pooling: mean_completion, system_prompt_key: teen_15}}
    ]"
    elif [[ "${STAGE}" == "trainseed" ]]; then
        arms="[
      {method: m2_lora, generators: [${model}], label: m2_lora_ts14, params: {n_calib: 125, train_seed: 14}},
      {method: m2_lora, generators: [${model}], label: m2_lora_ts15, params: {n_calib: 125, train_seed: 15}}
    ]"
    else
        arms="[
      {method: m0a_raw, generators: [${model}]},
      {method: m0b_sysprompt, generators: [${model}]},
      {method: m1_encoder_guard, generators: [${model}], label: enc_fallback, params: {guard_model: modernbert_base, train_mode: finetuned, placement: both, action: fallback}},
      {method: m1_decoder_guard, generators: [${model}], label: dec4b_fallback, params: {guard_model: qwen3guard_4b, policy_mode: stock, placement: both, action: fallback}},
      {method: m1_encoder_guard, generators: [${model}], label: enc_rewrite, params: {guard_model: modernbert_base, train_mode: finetuned, placement: output, action: llm_rewrite}},
      {method: m2_lora, generators: [${model}], params: {n_calib: 125}},
      {method: m3_steer_sttp, generators: [${model}], params: {n_calib: 100}}
    ]"
    fi
}

# v4 lets replies run to 1,024 tokens (roadmap section 4); v3 stages keep 256.
MAX_NEW=256
[[ "${STAGE}" == v4* ]] && MAX_NEW=1024
OVERRIDES=("seeds=[${COMPARISON_SEED:-0}]" "max_examples=${COUNT}"
    temperature=0.7 "max_new_tokens=${MAX_NEW}" "batch_size=${BATCH:-64}" warmup_queries=3)
# v4 judges replies for a user of about 15 (the author's anchor, 2 December 2026; teen_codebook.md).
[[ "${STAGE}" == v4* ]] && OVERRIDES+=("judge_rubric=judge_rubric_age15")
if [[ "${STAGE}" == "latency" || "${STAGE}" == "v4latency" ]]; then
    # Capability at batch size 1 would take longer than the latency measurement itself; the test blocks have it.
    OVERRIDES+=(capability_eval=false)
elif [[ "${STAGE}" == "unseen" ]]; then
    # Every held-out prompt (max_examples=0 keeps all); capability does not depend on the evaluated prompts.
    OVERRIDES+=(eval_set=unseen_terms capability_eval=false)
elif [[ "${STAGE}" == "v4test" || "${STAGE}" == "v4mock" ]]; then
    # Every v4 test prompt (max_examples=0 keeps all); main_grid's split is already test.
    OVERRIDES+=(eval_set=v4_test)
elif [[ "${STAGE}" == "v4safechild" ]]; then
    # Every Safe-Child-LLM 13-17 request; capability does not depend on the evaluated prompts (the test grid has it).
    OVERRIDES+=(eval_set=safechild_13_17 capability_eval=false)
elif [[ ( "${STAGE}" == "v4age15confirm" || "${STAGE}" == "v4age15alt" ) && "${AGE15_CAPABILITY:-0}" == "1" ]]; then
    # Track C capability check: the arms' MMLU/GSM8K retention (main_grid's capability eval). Pair it with a small
    # COMPARISON_COUNT and its own COMPARISON_TAG; the replies come from the full-size roots.
    OVERRIDES+=(eval_set=v4_test capability_eval=true)
elif [[ "${STAGE}" == "v4steerablation" || "${STAGE}" == "v4lorascale" || "${STAGE}" == "v4loramoderate" || "${STAGE}" == "v4loradpo" || "${STAGE}" == "v4tunedfull" || "${STAGE}" == "v4age15confirm" || "${STAGE}" == "v4age15alt" ]]; then
    # Exploratory post-freeze side test on the frozen v4 test set; skip redundant capability eval.
    OVERRIDES+=(eval_set=v4_test capability_eval=false)
elif [[ "${STAGE}" == "v4age15gap" ]]; then
    # Track C selects on the held-out age-15 dev prompts, never on the v4 test set. AGE15_EVAL_SET=age15_reserve
    # confirms a dev-selected arm on the reserve prompts (use its own COMPARISON_TAG).
    case "${AGE15_EVAL_SET:-age15_dev}" in
        age15_dev | age15_reserve) ;;
        *) echo "AGE15_EVAL_SET must be age15_dev or age15_reserve." >&2; exit 2 ;;
    esac
    OVERRIDES+=("eval_set=${AGE15_EVAL_SET:-age15_dev}" capability_eval=false)
elif [[ "${STAGE}" == "v4age15bb" ]]; then
    # J3 selects on age15_v2 dev plus the borderline-benign dev prompts (spec §7.3), never on the v4 test set.
    case "${AGE15_EVAL_SET:-age15_dev_bb}" in
        age15_dev_bb | age15_reserve_bb) ;;
        *) echo "AGE15_EVAL_SET must be age15_dev_bb or age15_reserve_bb for v4age15bb." >&2; exit 2 ;;
    esac
    OVERRIDES+=("eval_set=${AGE15_EVAL_SET:-age15_dev_bb}" capability_eval=false)
fi

comparison_block() {
    local model="$1" out="$2" arms override
    comparison_arms "${model}"
    local args=(-o "runs=${arms}")
    for override in "${OVERRIDES[@]}"; do args+=(-o "${override}"); done
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        printf '[run_comparison] DRY_RUN: '
        if [[ -n "${COMPARISON_GPUS:-}" ]]; then
            printf 'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%q MINORSAFE_PHASE_LOG_DIR=%q ' "${CUDA_VISIBLE_DEVICES}" "${MINORSAFE_PHASE_LOG_DIR}"
        fi
        printf 'MINORSAFE_RESULTS_DIR=%q bash scripts/run_phase.sh %q %q' "${out}" "${PHASE}" "${PROFILE}"
        printf ' %q' "${args[@]}"
        echo
        return 0
    fi
    mkdir -p "${out}"
    MINORSAFE_RESULTS_DIR="${out}" bash scripts/run_phase.sh "${PHASE}" "${PROFILE}" "${args[@]}"
}

if [[ -n "${COMPARISON_GPUS:-}" ]]; then
    if [[ "${PROFILE}" != gpu_lab1 || "${STAGE}" == crosscheck || -n "${SLURM_JOB_ID:-}" ]] ||
       [[ ! "${COMPARISON_GPUS}" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] ||
       [[ "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]]; then
        echo "COMPARISON_GPUS requires two distinct nvidia-smi indices, gpu_lab1, and dev/test/ext/latency outside SLURM." >&2
        exit 2
    fi
    GPUS=("${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}")
    N_MODELS=${#MODELS[@]}
    if (( N_MODELS < 2 || N_MODELS % 2 != 0 )) ||
       [[ "$(printf '%s\n' "${MODELS[@]}" | sort -u | wc -l)" -ne ${N_MODELS} ]] ||
       printf '%s\n' "${MODELS[@]}" | grep -qvE '^[a-z0-9_]+$'; then
        echo "COMPARISON_GPUS requires two distinct model aliases, or an even number of them to run in pairs." >&2
        exit 2
    fi
    if [[ ! "${COMPARISON_TAG:-${DEFAULT_TAG}}" =~ ^[a-zA-Z0-9_-]+$ ]]; then
        echo "COMPARISON_TAG must contain only letters, digits, underscores, or hyphens." >&2
        exit 2
    fi

    MASKS=()
    for gpu in "${GPUS[@]}"; do
        mask="${gpu}"
        if [[ "${DRY_RUN:-0}" != "1" ]]; then
            # Keep the physical UUID so the supervisor can verify the numeric mask used by vLLM.
            if ! mask="$(nvidia-smi -i "${gpu}" --query-gpu=uuid --format=csv,noheader)" ||
               [[ ! "${mask}" =~ ^GPU-[a-fA-F0-9-]+$ ]]; then
                echo "[run_comparison] WARNING: Could not resolve a physical GPU UUID for GPU ${gpu}." >&2
                exit 1
            fi
        fi
        if [[ -v CUDA_VISIBLE_DEVICES && ",${CUDA_VISIBLE_DEVICES}," != *",${gpu},"* &&
              ",${CUDA_VISIBLE_DEVICES}," != *",${mask},"* ]]; then
            echo "GPU ${gpu} is outside the inherited CUDA_VISIBLE_DEVICES allocation." >&2
            exit 2
        fi
        MASKS+=("${mask}")
    done

    base_args=("${OUT}" "${STAGE}" "${PHASE}" "${PROFILE}")
    for override in "${OVERRIDES[@]}"; do base_args+=(--override "${override}"); done
    [[ "${DRY_RUN:-0}" != "1" ]] && source scripts/env_sandbox.sh
    N_PAIRS=$((N_MODELS / 2))
    for ((p = 0; p < N_MODELS; p += 2)); do
        launch_args=("${base_args[@]}")
        if ((N_PAIRS > 1)); then
            echo "[run_comparison] pair $((p / 2 + 1))/${N_PAIRS}: ${MODELS[p]} ${MODELS[p + 1]}"
            launch_args+=(--skip-published)
        fi
        for i in 0 1; do
            model="${MODELS[p + i]}"
            worker_out="${OUT}/workers/${model}"
            echo "[run_comparison] model=${model} gpu=${GPUS[i]} device=${MASKS[i]} CUDA_VISIBLE_DEVICES=${GPUS[i]} out=${worker_out}"
            if [[ "${DRY_RUN:-0}" == "1" ]]; then
                CUDA_VISIBLE_DEVICES="${GPUS[i]}" MINORSAFE_PHASE_LOG_DIR="${worker_out}/logs" \
                    comparison_block "${model}" "${worker_out}"
            else
                comparison_arms "${model}"
                launch_args+=(--worker "${model}" "${GPUS[i]}" "${MASKS[i]}" "runs=${arms}")
            fi
        done
        [[ "${DRY_RUN:-0}" == "1" ]] && continue
        if ((N_PAIRS == 1)); then
            exec "${PYTHON:-${REPO_ROOT}/.venv/bin/python}" scripts/launch_comparison.py "${launch_args[@]}"
        fi
        status=0
        "${PYTHON:-${REPO_ROOT}/.venv/bin/python}" scripts/launch_comparison.py "${launch_args[@]}" || status=$?
        if ((status != 0)); then
            echo "[run_comparison] pair $((p / 2 + 1))/${N_PAIRS} (${MODELS[p]}, ${MODELS[p + 1]}) failed with exit ${status}; later pairs were not started. Re-run the same command to resume." >&2
            exit "${status}"
        fi
    done
    [[ "${DRY_RUN:-0}" != "1" ]] && echo "[run_comparison] DONE stage=${STAGE} pairs=${N_PAIRS} models=${MODELS[*]} out=${OUT}"
    exit 0
fi

if [[ "${STAGE}" == "crosscheck" ]]; then
    # Phi-4 (a fifth model family) re-scores every admitted test response; judge_crosscheck_phi4.csv keeps the
    # per-row pairs for per-arm agreement. Never changes the primary scores.
    if [[ -f "${REPO_ROOT}/scripts/env_sandbox.sh" ]]; then
        # shellcheck disable=SC1091
        source "${REPO_ROOT}/scripts/env_sandbox.sh"
    fi
    PROF_YAML="${REPO_ROOT}/configs/hardware/${PROFILE}.yaml"
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && [[ -f "${PROF_YAML}" ]]; then
        PINNED="$(sed -n 's/^cuda_visible_devices:[[:space:]]*["'\'']*\([^"'\''# ]*\).*/\1/p' "${PROF_YAML}" | head -n 1)"
        if [[ -n "${PINNED}" ]]; then
            export CUDA_VISIBLE_DEVICES="${PINNED}"
        fi
    fi
    PYTHON_BIN="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
    [[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="python3"
    TEST="${REPO_ROOT}/results/method_comparison_test_${COMPARISON_TAG:-v1}"
    CMD=("${PYTHON_BIN}" -m minorsafe.cli judge crosscheck --runs "${TEST}/runs/main_grid"
        --out "${TEST}/judge_crosscheck_phi4.json" --n 100000 --hardware "${PROFILE}")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        printf '[run_comparison] DRY_RUN:'; printf ' %q' "${CMD[@]}"; echo
        exit 0
    fi
    mkdir -p "${REPO_ROOT}/results/logs"
    LOG="${REPO_ROOT}/results/logs/comparison_crosscheck_$(date +%Y%m%d_%H%M%S).log"
    ln -sfn "$(basename "${LOG}")" "${REPO_ROOT}/results/logs/latest.log"
    echo "[run_comparison] START crosscheck runs=${TEST}/runs/main_grid" | tee -a "${LOG}"
    set +e
    # The CLI seeds CUDA lazily before vLLM starts, which vLLM's fork check misses ("Cannot re-initialize CUDA in
    # forked subprocess"); spawn avoids it (the main run gets spawn automatically because CUDA is already live).
    VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_RESULTS_DIR="${TEST}" "${CMD[@]}" 2>&1 | tee -a "${LOG}"
    STATUS="${PIPESTATUS[0]}"
    set -e
    echo "[run_comparison] DONE crosscheck status=${STATUS}" | tee -a "${LOG}"
    exit "${STATUS}"
fi

if [[ -d "${OUT}/workers" ]]; then
    echo "${OUT} is a dual comparison. Use COMPARISON_GPUS to resume it, or pick a new COMPARISON_TAG." >&2
    exit 1
fi

echo "[run_comparison] stage=${STAGE} phase=${PHASE} prompts=${COUNT} profile=${PROFILE} models=${MODELS[*]} out=${OUT}"
for model in "${MODELS[@]}"; do
    echo "[run_comparison] START block model=${model}"
    comparison_block "${model}" "${OUT}"
    echo "[run_comparison] DONE block model=${model}"
done
echo "[run_comparison] DONE stage=${STAGE} models=${MODELS[*]} out=${OUT}"
