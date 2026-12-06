#!/usr/bin/env bash
set -euo pipefail

# Execute one MinorSafe pipeline phase, logging to results/logs/<phase>_<timestamp>.log.
# Usage: bash scripts/run_phase.sh <phase> [profile] [extra cli args...]
#   phases: smoke pilot data tomography rampup guards main recomposition subculture quant multiturn analyze
#   (aliases: main_grid ramp_up subculture_audit quant_grid)
#   profile: hardware profile name in configs/hardware/ or "auto" (default)
# Set DRY_RUN=1 to print the command without executing it.
PHASE="${1:-smoke}"
PROFILE="${2:-${PROFILE:-auto}}"
EXTRA_ARGS=()
if [[ $# -ge 3 ]]; then
    EXTRA_ARGS=("${@:3}")
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
export TOKENIZERS_PARALLELISM="false"
CLI=("${PYTHON}" -m minorsafe.cli)

run_experiment() {
    # --final is required (and only meaningful) for experiments whose config targets the test split.
    local exp="$1"
    local split
    split="$(sed -n 's/^split:[[:space:]]*\([a-z]*\).*/\1/p' "configs/experiments/${exp}.yaml")"
    local args=(run --experiment "${exp}" --hardware "${PROFILE}")
    if [[ "${split}" == "test" ]]; then
        args+=(--final)
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        args+=("${EXTRA_ARGS[@]}")
    fi
    CMD=("${CLI[@]}" "${args[@]}")
}

case "${PHASE}" in
    smoke)                    CMD=("${CLI[@]}" smoke --hardware cpu_debug) ;;
    pilot)                    run_experiment pilot ;;
    data)                     CMD=("${CLI[@]}" data build --hardware "${PROFILE}") ;;
    tomography)               CMD=("${CLI[@]}" tomography --hardware "${PROFILE}") ;;
    rampup|ramp_up)           run_experiment ramp_up ;;
    guards)                   run_experiment guards ;;
    main|main_grid)           run_experiment main_grid ;;
    recomposition)            run_experiment recomposition ;;
    subculture|subculture_audit) run_experiment subculture_audit ;;
    quant|quant_grid)         run_experiment quant_grid ;;
    multiturn)                run_experiment multiturn ;;
    analyze)                  CMD=("${CLI[@]}" analyze) ;;
    *)
        echo "Unknown phase: ${PHASE}" >&2
        echo "Valid phases: smoke pilot data tomography rampup guards main recomposition subculture quant multiturn analyze" >&2
        exit 1
        ;;
esac

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${CMD[@]}"
    echo
    exit 0
fi

# Sandbox Python/uv/HF/Triton/cache paths inside REPO_ROOT after DRY_RUN check.
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/env_sandbox.sh"

# Respect hardware profile GPU pinning (e.g. cuda_visible_devices: "0" on multi-GPU lab hosts).
PROF_YAML="${REPO_ROOT}/configs/hardware/${PROFILE}.yaml"
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]] && [[ -f "${PROF_YAML}" ]]; then
    PINNED_GPUS="$(sed -n 's/^cuda_visible_devices:[[:space:]]*["'\'']*\([^"'\''# ]*\).*/\1/p' "${PROF_YAML}" | head -n 1)"
    if [[ -n "${PINNED_GPUS}" ]]; then
        export CUDA_VISIBLE_DEVICES="${PINNED_GPUS}"
    fi
fi

LOG_DIR="${MINORSAFE_PHASE_LOG_DIR:-${REPO_ROOT}/results/logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${PHASE}_$(date +%Y%m%d_%H%M%S)_$$.log"
ln -sfn "${LOG_FILE##*/}" "${LOG_DIR}/latest.log"

echo "[run_phase] START phase=${PHASE} profile=${PROFILE} host=$(hostname) user=${USER:-unknown} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} log=${LOG_FILE}" | tee -a "${LOG_FILE}"

# Run initial hardware, exclusivity, credential, and environment checks before GPU experiment phases.
# Data builds load the teacher and judge onto the GPU and fill the HF cache, so they are checked too (O14).
if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]] && [[ "${PHASE}" != "smoke" ]] && [[ "${PHASE}" != "analyze" ]]; then
    PREFLIGHT_ARGS=(preflight --hardware "${PROFILE}")
    if [[ "${PHASE}" == "data" ]]; then
        PREFLIGHT_ARGS+=(--data-only)
    fi
    if [[ "${MINORSAFE_ALLOW_BUSY:-0}" == "1" ]]; then
        PREFLIGHT_ARGS+=(--allow-busy)
    fi
    "${CLI[@]}" "${PREFLIGHT_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
fi

GPU_MON_PID=""
cleanup_gpu_mon() {
    if [[ -n "${GPU_MON_PID}" ]]; then
        kill "${GPU_MON_PID}" 2>/dev/null || true
        wait "${GPU_MON_PID}" 2>/dev/null || true
        GPU_MON_PID=""
    fi
}
on_signal_phase() {
    cleanup_gpu_mon
    exit "$1"
}
trap cleanup_gpu_mon EXIT
trap 'on_signal_phase 130' INT
trap 'on_signal_phase 143' TERM

if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_CSV="${LOG_FILE%.log}.gpu.csv"
    # Clock and throttle state per 15-s sample (O13); `minorsafe gpu-clocks` joins it with the run windows in the log.
    # New fields go last so older readers keep their column positions.
    echo "timestamp,index,utilization.gpu,memory.used,temperature.gpu,clocks.current.sm,clocks_throttle_reasons.hw_thermal_slowdown,power.draw,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.sw_power_cap" > "${GPU_CSV}"
    (
        SLEEP_PID=""
        trap 'kill "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT
        while true; do
            nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,temperature.gpu,clocks.current.sm,clocks_throttle_reasons.hw_thermal_slowdown,power.draw,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.sw_power_cap --format=csv,noheader >> "${GPU_CSV}" 2>/dev/null || true
            sleep 15 &
            SLEEP_PID=$!
            wait "${SLEEP_PID}" 2>/dev/null || true
        done
    ) </dev/null >/dev/null 2>&1 &
    GPU_MON_PID=$!
fi

T_START="$(date +%s)"
set +e
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
STATUS="${PIPESTATUS[0]}"
set -e
T_END="$(date +%s)"
ELAPSED="$((T_END - T_START))"

echo "[run_phase] DONE phase=${PHASE} profile=${PROFILE} elapsed=${ELAPSED}s status=${STATUS} log=${LOG_FILE}" | tee -a "${LOG_FILE}"
exit "${STATUS}"
