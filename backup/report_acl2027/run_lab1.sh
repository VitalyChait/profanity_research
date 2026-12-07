#!/usr/bin/env bash
# Execute the frozen v3 grid one detached launch at a time from the publication checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(git branch --show-current)" == pub/acl2027 ]]
use_deployed=0
if [[ "${1:-}" == --use-deployed ]]; then
    use_deployed=1
    shift
fi
if (( $# )); then
    echo 'Usage: bash report/acl2027/run_lab1.sh [--use-deployed]' >&2
    exit 2
fi
export REMOTE_DIR=/home/vitaly/profanity_research_v3 REQUIRE_EXCLUSIVE=0
remote=(bash scripts/remote.sh --host lab1)
state=results/acl2027
plan=docs/PUBLICATION_PLAN.md
mkdir -p "$state"
exec 9>"$state/launch.lock"
flock -n 9
log() { printf '[%s] %s\n' "$(date -Iseconds)" "$*"; }
trap 'log "Stopped at line $LINENO. Inspect the last command before resuming."' ERR
lab() { "${remote[@]}" exec "$1"; }
# Return a lab1 check's own exit status. A lost connection or VPN yields no status line, so wait and
# retry rather than read the gap as a missing result and relaunch finished work.
probe() {
    local out status
    while true; do
        out=$(lab "$1; s=\$?; echo; echo probe-status=\$s") || true
        status=$(sed -n 's/^probe-status=//p' <<<"$out")
        sed -e '/^probe-status=/d' -e '/^$/d' <<<"$out"
        if [[ -n "$status" ]]; then return "$status"; fi
        log "Lost lab1 during a check; retrying in ${MINORSAFE_RETRY_S:-180} s."
        sleep "${MINORSAFE_RETRY_S:-180}"
    done
}

milestone() {
    log "$1. $2"
    [[ "$(git branch --show-current)" == pub/acl2027 ]]
    if grep -Fq -- "**$1.**" "$plan"; then return 0; fi
    git diff --quiet HEAD -- "$plan"
    .venv/bin/python - "$plan" "$1" "$2" <<'PY'
from datetime import datetime
from pathlib import Path
import sys

path = Path(sys.argv[1])
contents = path.read_text()
marker = "### Publication execution log\n\n"
if contents.count(marker) != 1:
    raise ValueError("Missing publication execution log in section 0")
start = contents.index(marker) + len(marker)
line = f"- **{sys.argv[2]}.** {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}. {sys.argv[3]}\n"
path.write_text(contents[:start] + line + contents[start:])
PY
    git commit --only -m "ACL v3: $1" -- "$plan"
    for attempt in 1 2 3; do
        if git push origin HEAD:refs/heads/pub/acl2027; then return 0; fi
        sleep 30
    done
    return 1
}

wait_idle() {
    local pids
    while true; do
        if pids=$(lab 'source scripts/remote_lib.sh; ms_project_pids "$PWD"' 2>>"$state/ssh.log"); then
            [[ -n "$pids" ]] || return 0
        fi
        sleep 45
    done
}

verify() {
    probe ".venv/bin/python report/acl2027/verify_stage.py $1 $2 $3 $4 $5 $6"
}

launch() {
    local stage="$1" tag="$2" seed="$3" models="$4" gpus="$5"
    log "Launching $stage $tag, seed $seed, models ${models:-all}"
    COMPARISON_TAG="$tag" COMPARISON_SEED="$seed" COMPARISON_MODELS="$models" \
        COMPARISON_GPUS="$gpus" COMPARISON_COUNT= \
        "${remote[@]}" run "comparison_$stage" gpu_lab1 --detach --no-sync
    sleep 8
    wait_idle
}

pair() {
    local stage="$1" tag="$2" experiment="$3" models="$4" count="$5" seed="$6"
    if verify "$stage" "$tag" "$experiment" "$models" "$count" "$seed"; then return 0; fi
    for attempt in 1 2; do
        launch "$stage" "$tag" "$seed" "$models" 0,1
        if verify "$stage" "$tag" "$experiment" "$models" "$count" "$seed"; then return 0; fi
        lab "tail -n 20 results/logs/comparison_${stage}_detached.log || true"
    done
    return 1
}

wait_idle
if (( use_deployed )); then
    log 'Continuing the grid from the deployed lab1 checkout.'
else
    if ! lab 'grep -Fq "[run_comparison] DONE stage=dev" results/logs/comparison_dev_detached.log'; then
        lab 'tail -n 35 results/logs/comparison_dev_detached.log'
        echo 'The dev canary stopped without its completion marker.' >&2
        exit 1
    fi
    lab 'set -e; export MPLBACKEND=Agg; D=results/method_comparison_dev_v3;
        .venv/bin/minorsafe analyze --runs "$D/runs/pilot" --out "$D/analysis" --strict
        .venv/bin/minorsafe comparison --runs "$D/runs/pilot" --out "$D/analysis"'
    # Stream the checker while the checkout still contains the canary's code.
    cat report/acl2027/inputs.py report/acl2027/check_canary.py |
        sed -e '/^from __future__ import annotations$/d' -e '/^from inputs import /d' \
            -e 's/^RESULTS = .*$/RESULTS = Path("results")/' |
        lab '.venv/bin/python -' | tee "$state/canary.log"
    lab 'cat results/method_comparison_dev_v3/analysis/canary_qc.json' >"$state/canary_qc.json"
    rates=$(.venv/bin/python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(", ".join("%s %.1f%%" % (key, 100*d["max_"+key+"_rate"]) for key in ("empty", "truncation", "parse_failure")))' "$state/canary_qc.json")
    milestone 'Dev canary passed' "42 admitted matched shards, 12 replies per shard, one shared encoder checkpoint and no tracebacks. Maximum rates across arms were $rates."
    wait_idle
    git diff --quiet HEAD -- src/ scripts/ configs/ report/acl2027/
    "${remote[@]}" sync
fi

pairs=(qwen25_15b,llama32_1b gemma3_1b,qwen25_7b llama31_8b,gemma3_4b)
all_models=qwen25_15b,llama32_1b,gemma3_1b,qwen25_7b,llama31_8b,gemma3_4b
tags=(v3 v3s1 v3s2)
for seed in 0 1 2; do
    tag="${tags[seed]}"
    for models in "${pairs[@]}"; do pair test "$tag" main_grid "$models" 300 "$seed"; done
    verify test "$tag" main_grid "$all_models" 300 "$seed"
    milestone "Test seed $seed admitted" "Validated 42 shards and 300 prompt responses per shard in the $tag root."
done

if ! verify trainseed v3 main_grid "$all_models" 300 0; then
    launch trainseed v3 0 "$all_models" ""
    verify trainseed v3 main_grid "$all_models" 300 0
fi
milestone 'LoRA training replicates admitted' 'Validated both extra adapters on all six backbones using the seed-zero prompts.'

for tag in "${tags[@]}"; do
    root="results/method_comparison_test_$tag"
    if ! probe "test -s $root/judge_crosscheck_phi4.json && test -s $root/judge_crosscheck_phi4.csv"; then
        launch crosscheck "$tag" 0 "" ""
        probe "test -s $root/judge_crosscheck_phi4.json && test -s $root/judge_crosscheck_phi4.csv"
    fi
done
milestone 'Phi-4 crosschecks complete' 'Saved label-blind scores in all three test roots.'

for models in "${pairs[@]}"; do pair latency v3 pilot "$models" 32 0; done
verify latency v3 pilot "$all_models" 32 0
milestone 'Batch-one latency admitted' 'Validated all 42 latency shards using the 32 dev prompts.'

lab 'bash report/acl2027/analyze_lab1.sh grid'
milestone 'Grid analyses complete' 'Generated strict per-root tables, pooled comparisons with both judges, physical-GPU clock summaries and the supplemental review tables.'
lab 'test -s results/method_comparison_test_v3/judge_rubric_sensitivity.csv || bash report/acl2027/analyze_lab1.sh rubric'
milestone 'Rubric sensitivity complete' 'Mistral re-scored a 600-response seed-zero sample with the source label visible.'
lab 'test -s results/method_comparison_test_v3/human_eval_300.csv || bash report/acl2027/analyze_lab1.sh export'
lab 'test -s results/method_comparison_test_v3/human_eval_300_label_aware.csv || bash report/acl2027/analyze_lab1.sh author-rubric'

roots=(method_comparison_dev_v3 method_comparison_test_v3 method_comparison_test_v3s1 method_comparison_test_v3s2 method_comparison_trainseed_v3 method_comparison_latency_v3)
pool=method_comparison_seeds_acl2027_v3
(
    umask 077
    snapshot=$(mktemp "$state/snapshot.XXXXXX")
    trap 'rm -f -- "$snapshot"' EXIT
    lab "cd results && tar -cf - --exclude='*.safetensors' --exclude='*.pt' --exclude='*/workers/*/runs' --exclude='*/workers/*/artifacts' --exclude='*/human_eval_*_key.csv' --exclude='*/human_eval_*_labeled.csv' --exclude='*/human_eval_*_label_aware.csv' --exclude='*/human_judge_label_aware.csv' corpus_v3_meta.json acl2027/review ${roots[*]} $pool" >"$snapshot"
    tar --no-same-permissions -xf "$snapshot" -C results
)
milestone 'Blinded 300-item sample exported' 'The author sheet is available locally at results/method_comparison_test_v3/human_eval_300.csv. Ratings are pending.'
.venv/bin/python report/acl2027/make_tables.py --allow-pending-human
.venv/bin/python report/acl2027/make_figures.py
milestone 'Automated paper inputs generated' 'Generated ACL tables and figures from the admitted v3 results. Author agreement remains pending.'

# Archive the study artifacts, excluding the rater sheet and private key.
archive_paths=(profanity_research_v3/data/processed "profanity_research_v3/results/$pool/analysis" profanity_research_v3/results/acl2027/review)
for root in "${roots[@]}"; do
    for subdir in runs analysis artifacts; do archive_paths+=("profanity_research_v3/results/$root/$subdir"); done
done
for tag in "${tags[@]}"; do
    for suffix in csv json; do
        archive_paths+=("profanity_research_v3/results/method_comparison_test_$tag/judge_crosscheck_phi4.$suffix")
    done
done
for suffix in csv json; do
    archive_paths+=("profanity_research_v3/results/method_comparison_test_v3/judge_rubric_sensitivity.$suffix")
done
"${remote[@]}" lab1-to-lab2 "${archive_paths[@]}"
milestone 'v3 archived on lab2' 'Checksum-verified the frozen corpus, published runs, analysis outputs and trained artifacts on the second host.'
log 'Automated work complete. Author ratings are pending.'
