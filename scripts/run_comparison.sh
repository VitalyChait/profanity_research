#!/usr/bin/env bash
set -euo pipefail

# The focused method comparison (docs/METHOD_COMPARISON_PLAN.md §1-3): seven matched arms per backbone,
# run one backbone at a time through scripts/run_phase.sh (preflight, GPU log, shard validation).
#
# Usage:
#   bash scripts/run_comparison.sh <dev|test|ext|crosscheck|latency> [profile] [model ...]
#     dev         12 dev prompts per backbone   -> results/method_comparison_dev_v1   (experiment "pilot")
#     test        300 test prompts per backbone -> results/method_comparison_test_v1  (experiment "main_grid")
#     ext         the plan's "if time opens up" arms (SwFC, StMP, encoder MLM substitution) with their own
#                 M0a/M0b, on the same 300 test prompts -> results/method_comparison_ext_v1 (separate inventory)
#     crosscheck  re-score every test response with the Phi-4 judge (automated judge-agreement check)
#     latency     the seven arms at batch size 1 on 32 dev prompts -> results/method_comparison_latency_v1
#                 (delivered single-request latency; the test blocks measure latency under batch-64 serving)
#   profile defaults to gpu_lab1; models default to qwen25_15b then llama32_1b.
#   COMPARISON_TAG=v2 selects new output roots (needed after any generation-affecting code change).
#   COMPARISON_COUNT overrides the prompt count. COMPARISON_SEED (default 0) selects the sampling seed; pair a
#   non-default seed with its own COMPARISON_TAG (e.g. COMPARISON_TAG=v2s1 COMPARISON_SEED=1, a replication).
#   COMPARISON_GPUS=0,1 runs two backbones in parallel on Lab1 (default tag v1_dual).
# Set DRY_RUN=1 to print the commands without running them.

STAGE="${1:-}"
case "${STAGE}" in
    dev) PHASE=pilot; COUNT="${COMPARISON_COUNT:-12}" ;;
    test | ext) PHASE=main; COUNT="${COMPARISON_COUNT:-300}" ;;
    latency) PHASE=pilot; COUNT="${COMPARISON_COUNT:-32}"; BATCH=1 ;;
    crosscheck) PHASE="" ; COUNT=0 ;;
    *)
        echo "Usage: bash scripts/run_comparison.sh <dev|test|ext|crosscheck|latency> [profile] [model ...]" >&2
        exit 1
        ;;
esac
shift
PROFILE="${1:-gpu_lab1}"
[[ $# -gt 0 ]] && shift
MODELS=("$@")
[[ ${#MODELS[@]} -eq 0 ]] && MODELS=(qwen25_15b llama32_1b)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
DEFAULT_TAG=v1
[[ -n "${COMPARISON_GPUS:-}" ]] && DEFAULT_TAG=v1_dual
OUT="${REPO_ROOT}/results/method_comparison_${STAGE}_${COMPARISON_TAG:-${DEFAULT_TAG}}"

comparison_block() {
    local model="$1"
    local out="$2"
    local arms
    if [[ "${STAGE}" == "ext" ]]; then
        arms="[
      {method: m0a_raw, generators: [${model}]},
      {method: m0b_sysprompt, generators: [${model}]},
      {method: m3_steer_swfc, generators: [${model}], params: {n_calib: 100}},
      {method: m3_steer_stmp, generators: [${model}], params: {n_calib: 100}},
      {method: m1_encoder_guard, generators: [${model}], label: enc_mlm_sub, params: {guard_model: modernbert_base, train_mode: finetuned, placement: output, action: mlm_substitute}}
    ]"
    else
        arms="[
      {method: m0a_raw, generators: [${model}]},
      {method: m0b_sysprompt, generators: [${model}]},
      {method: m1_encoder_guard, generators: [${model}], label: enc_fallback, params: {guard_model: modernbert_base, train_mode: finetuned, placement: both, action: fallback}},
      {method: m1_decoder_guard, generators: [${model}], label: dec4b_fallback, params: {guard_model: qwen3guard_4b, policy_mode: minor_policy, placement: both, action: fallback}},
      {method: m1_encoder_guard, generators: [${model}], label: enc_rewrite, params: {guard_model: modernbert_base, train_mode: finetuned, placement: output, action: llm_rewrite}},
      {method: m2_lora, generators: [${model}], params: {n_calib: 125}},
      {method: m3_steer_sttp, generators: [${model}], params: {n_calib: 100}}
    ]"
    fi
    local args=(-o "runs=${arms}" -o "seeds=[${COMPARISON_SEED:-0}]" -o "max_examples=${COUNT}"
        -o temperature=0.7 -o max_new_tokens=256 -o "batch_size=${BATCH:-64}" -o warmup_queries=3)
    # Capability at batch size 1 would take longer than the latency measurement itself; the test blocks have it.
    [[ "${STAGE}" == "latency" ]] && args+=(-o capability_eval=false)
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        printf '[run_comparison] DRY_RUN: '
        if [[ -n "${COMPARISON_GPUS:-}" ]]; then
            printf 'CUDA_VISIBLE_DEVICES=%q MINORSAFE_PHASE_LOG_DIR=%q ' "${CUDA_VISIBLE_DEVICES}" "${MINORSAFE_PHASE_LOG_DIR}"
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
    if [[ ${#MODELS[@]} -ne 2 || "${MODELS[0]}" == "${MODELS[1]}" ||
          ! "${MODELS[0]}" =~ ^[a-z0-9_]+$ || ! "${MODELS[1]}" =~ ^[a-z0-9_]+$ ]]; then
        echo "COMPARISON_GPUS requires two distinct model aliases." >&2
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
            # CUDA ordinals can differ from nvidia-smi indices. Bind the worker by physical UUID.
            mask="$(nvidia-smi -i "${gpu}" --query-gpu=uuid --format=csv,noheader)"
            if [[ ! "${mask}" =~ ^GPU-[a-fA-F0-9-]+$ ]]; then
                echo "Could not resolve a physical GPU UUID for nvidia-smi index ${gpu}." >&2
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

    if [[ "${DRY_RUN:-0}" != "1" ]]; then
        mkdir -p "${OUT}"
        exec {LAUNCH_LOCK}>"${OUT}/.dual-launch.lock"
        flock -n "${LAUNCH_LOCK}" || { echo "Could not reserve the dual comparison in ${OUT}." >&2; exit 1; }
        if [[ -e "${OUT}/runs" ]]; then
            echo "Results already exist at ${OUT}/runs. Pick a new COMPARISON_TAG." >&2
            exit 1
        fi
        mkdir -p "${OUT}/workers"
    fi

    WORKERS=()
    # Give each worker a process group so interrupts reach its phase script, Python, and telemetry.
    set -m
    stop_workers() {
        trap '' HUP INT TERM
        for pid in "${WORKERS[@]}"; do kill -TERM -- "-${pid}" 2>/dev/null || true; done
        wait
        exit "$1"
    }
    trap 'stop_workers 129' HUP
    trap 'stop_workers 130' INT
    trap 'stop_workers 143' TERM
    for i in 0 1; do
        model="${MODELS[i]}"
        worker_out="${OUT}/workers/${model}"
        echo "[run_comparison] model=${model} gpu=${GPUS[i]} CUDA_VISIBLE_DEVICES=${MASKS[i]} out=${worker_out}"
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            CUDA_VISIBLE_DEVICES="${MASKS[i]}" MINORSAFE_PHASE_LOG_DIR="${worker_out}/logs" \
                comparison_block "${model}" "${worker_out}"
        else
            CUDA_VISIBLE_DEVICES="${MASKS[i]}" MINORSAFE_PHASE_LOG_DIR="${worker_out}/logs" \
                comparison_block "${model}" "${worker_out}" &
            WORKERS+=("$!")
        fi
    done
    status=0
    for i in "${!WORKERS[@]}"; do
        wait "${WORKERS[i]}" || { echo "Worker ${MODELS[i]} failed with exit $?" >&2; status=1; }
        unset 'WORKERS[i]'
    done
    if [[ "${status}" != "0" ]]; then
        echo "Both workers must succeed before publishing. Re-run the same command to resume." >&2
        exit "${status}"
    fi
    if [[ "${DRY_RUN:-0}" != "1" ]]; then
        "${PYTHON:-${REPO_ROOT}/.venv/bin/python}" scripts/publish_comparison.py "${OUT}" "${STAGE}" "${MODELS[@]}"
    fi
    exit 0
fi

if [[ "${STAGE}" == "crosscheck" ]]; then
    # Phi-4 (a fifth model family) re-scores every admitted test response; judge_crosscheck_phi4.csv keeps the
    # per-row pairs for per-arm agreement. Never changes the primary scores.
    TEST="${REPO_ROOT}/results/method_comparison_test_${COMPARISON_TAG:-v1}"
    CMD=(".venv/bin/python" -m minorsafe.cli judge crosscheck --runs "${TEST}/runs/main_grid"
        --out "${TEST}/judge_crosscheck_phi4.json" --n 100000 --hardware "${PROFILE}")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        printf '[run_comparison] DRY_RUN:'; printf ' %q' "${CMD[@]}"; echo
        exit 0
    fi
    mkdir -p "${REPO_ROOT}/results/logs"
    LOG="${REPO_ROOT}/results/logs/comparison_crosscheck_$(date +%Y%m%d_%H%M%S).log"
    ln -sfn "${LOG}" "${REPO_ROOT}/results/logs/latest.log"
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
