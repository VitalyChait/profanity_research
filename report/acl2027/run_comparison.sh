#!/usr/bin/env bash
set -euo pipefail
source scripts/remote_lib.sh
# Start from the deployed v3 checkout. Keep the queue visible to remote_lib.sh.
ms_project_guard "$PWD" require
mkdir -p results/logs
queue_dir=${MINORSAFE_QUEUE_LOG_DIR:-$(mktemp -d results/logs/acl2027-queue.XXXXXX)}
printf 'Stage logs in %s\n' "$queue_dir"
exec 8>results/logs/acl2027-server-queue.lock
flock -w 55 8
log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
trap 'log "Server queue stopped at line $LINENO."' ERR
export PYTHONNOUSERSITE=1 UV_NO_MODIFY_PATH=1 TOKENIZERS_PARALLELISM=false MINORSAFE_ALLOW_BUSY=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
verify() {
    .venv/bin/python report/acl2027/verify_stage.py "$@"
}
run_stage() {
    local stage="$1" tag="$2" seed="$3" models="$4" gpus="$5" count="$6" trial=0 oom_retried=0 phase_log
    local -a allocation=(env -u CUDA_VISIBLE_DEVICES)
    if [[ -z "$gpus" ]]; then allocation=(env CUDA_VISIBLE_DEVICES=0); fi
    while true; do
        trial=$((trial+1))
        phase_log="$queue_dir/${stage}-${tag}-${models:-default}-${trial}.log"
        log "Running $stage $tag, seed $seed, models ${models:-default}. Log $phase_log"
        if "${allocation[@]}" COMPARISON_TAG="$tag" COMPARISON_SEED="$seed" COMPARISON_MODELS="$models" \
            COMPARISON_GPUS="$gpus" COMPARISON_COUNT="$count" \
            bash scripts/run_comparison.sh "$stage" gpu_lab1 >"$phase_log" 2>&1; then
            log "Completed $stage $tag, models ${models:-default}."
            return 0
        fi
        if grep -aEq 'foreign GPU compute process|GPU\(s\) exceed idle thresholds|another MinorSafe job' "$phase_log"; then
            log 'GPU contention detected. Retrying in three minutes.'
            sleep 180
        elif (( oom_retried == 0 )) && grep -aEq 'CUDA out of memory|torch.OutOfMemoryError' "$phase_log"; then
            oom_retried=1
            log 'GPU memory error. Retrying once from the saved checkpoints.'
            sleep 30
        else
            tail -n 20 "$phase_log" | cut -c 1-260
            return 1
        fi
    done
}
pair() {
    local stage="$1" tag="$2" experiment="$3" seed="$4" models="$5" count="$6"
    if verify "$stage" "$tag" "$experiment" "$models" "$count" "$seed"; then return 0; fi
    run_stage "$stage" "$tag" "$seed" "$models" 0,1 "$count"
    verify "$stage" "$tag" "$experiment" "$models" "$count" "$seed"
}

log 'Waiting for the project work that was active at handoff.'
for job in ${MINORSAFE_QUEUE_WAIT_PIDS:-}; do
    while state=$(ps -p "$job" -o stat=) && [[ "${state//[[:space:]]/}" != Z* ]]; do sleep 30; done
done
all=qwen25_15b,llama32_1b,gemma3_1b,qwen25_7b,llama31_8b,gemma3_4b
pairs=(qwen25_15b,llama32_1b gemma3_1b,qwen25_7b llama31_8b,gemma3_4b)
verify test v3 main_grid "$all" 300 0
verify test v3s1 main_grid "$all" 300 1
for models in "${pairs[@]}"; do pair test v3s2 main_grid 2 "$models" 300; done
verify test v3s2 main_grid "$all" 300 2
log 'All three test seeds are admitted.'
if [ ! -s results/method_comparison_test_v3/human_eval_300.csv ]; then
    (umask 077 && bash report/acl2027/analyze_lab1.sh export)
fi
if ! verify trainseed v3 main_grid "$all" 300 0; then
    run_stage trainseed v3 0 "$all" '' 300
    verify trainseed v3 main_grid "$all" 300 0
fi
for tag in v3 v3s1 v3s2; do
    root="results/method_comparison_test_$tag"
    if [ ! -s "$root/judge_crosscheck_phi4.json" ] || [ ! -s "$root/judge_crosscheck_phi4.csv" ]; then
        run_stage crosscheck "$tag" 0 '' '' ''
        test -s "$root/judge_crosscheck_phi4.json"
        test -s "$root/judge_crosscheck_phi4.csv"
    fi
done
for models in "${pairs[@]}"; do pair latency v3 pilot 0 "$models" 32; done
verify latency v3 pilot "$all" 32 0
if [ ! -s results/method_comparison_test_v3/judge_rubric_sensitivity.csv ]; then
    bash report/acl2027/analyze_lab1.sh rubric
fi
if [ ! -s results/method_comparison_test_v3/human_eval_300_label_aware.csv ]; then
    bash report/acl2027/analyze_lab1.sh author-rubric
fi
log 'GPU stages and judge checks completed on lab1. The workstation driver can prepare and archive the results.'

