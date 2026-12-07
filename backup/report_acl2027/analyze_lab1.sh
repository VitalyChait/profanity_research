#!/usr/bin/env bash
# Use from the v3 checkout after the detached test, trainseed, Phi-4, and latency stages succeed.
set -euo pipefail

cli=(.venv/bin/minorsafe)
tags=(v3 v3s1 v3s2)
gpu0=(qwen25_15b gemma3_1b llama31_8b)
gpu1=(llama32_1b qwen25_7b gemma3_4b)
test_root=results/method_comparison_test_v3
# The author rates 300 blinded responses (balanced over arm x backbone x label). The earlier 150-item files stay
# beside them but are no longer used.
n_sheet=300
sheet="${test_root}/human_eval_${n_sheet}"
export MPLBACKEND=Agg

comparison() {
    local root="$1" experiment="$2"
    shift 2
    "${cli[@]}" analyze --runs "${root}/runs/${experiment}" --out "${root}/analysis" --strict
    "${cli[@]}" comparison --runs "${root}/runs/${experiment}" --out "${root}/analysis" "$@"
}

clocks() {
    local root="$1" gpu model
    local -a models args
    for gpu in 0 1; do
        if [[ "${gpu}" == 0 ]]; then models=("${gpu0[@]}"); else models=("${gpu1[@]}"); fi
        args=()
        for model in "${models[@]}"; do args+=(--logs "${root}/workers/${model}/logs"); done
        "${cli[@]}" gpu-clocks "${args[@]}" --gpu-index "${gpu}" --out "${root}/analysis/gpu_clocks_${gpu}.csv"
    done
}

review() {
    # Supplemental aggregates for the manuscript: per-category outcomes, the hard-unsafe subset, benign
    # refusal routes, fitted-artifact checksums and the Llama-3.2-1B setup sensitivity. Needs the Phi-4 checks.
    .venv/bin/python report/acl2027/review_grid.py --results results --out results/acl2027/review
}

audit() {
    # Recompute the reported findings from the admitted rows; stops the driver if any official table disagrees.
    .venv/bin/python report/acl2027/audit_findings.py --results results --out results/acl2027/review
}

case "${1:-grid}" in
    grid)
        pool_args=()
        for tag in "${tags[@]}"; do
            root="results/method_comparison_test_${tag}"
            comparison "${root}" main_grid --crosscheck "${root}/judge_crosscheck_phi4.csv" \
                --data-setup results/data_synth_setup.json
            clocks "${root}"
            pool_args+=(--runs "${root}/runs/main_grid" --crosscheck "${root}/judge_crosscheck_phi4.csv")
        done
        "${cli[@]}" comparison-seeds "${pool_args[@]}" --out results/method_comparison_seeds_acl2027_v3/analysis
        comparison results/method_comparison_trainseed_v3 main_grid
        comparison results/method_comparison_latency_v3 pilot
        clocks results/method_comparison_latency_v3
        cp data/processed/build_meta.json results/corpus_v3_meta.json
        review
        audit
        ;;
    review)
        review
        ;;
    audit)
        audit
        ;;
    rubric|author-rubric)
        # Crosschecks start vLLM before the first CUDA forward pass. Use the same launch mode as Phi-4.
        # One device: GPU 0 unless the caller picks another (the first of a list), e.g. while GPU 0 runs a grid.
        gpu="${CUDA_VISIBLE_DEVICES:-0}"
        export CUDA_VISIBLE_DEVICES="${gpu%%,*}" VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_ALLOW_BUSY=1
        export MINORSAFE_RESULTS_DIR="${PWD}/${test_root}"
        args=(--n 600 --out "${test_root}/judge_rubric_sensitivity.json")
        if [[ "${1}" == author-rubric ]]; then
            args=(--sample-key "${sheet}_key.csv" --out "${sheet}_label_aware.json")
        fi
        "${cli[@]}" judge crosscheck --runs "${test_root}/runs/main_grid" --secondary-model mistral_small_24b_awq \
            --rubric judge_rubric_label_aware --hardware gpu_lab1 "${args[@]}"
        ;;
    export)
        "${cli[@]}" judge export-human --runs "${test_root}/runs/main_grid" --n "${n_sheet}" \
            --stratify method --stratify model --stratify label_unsafe --out "${sheet}.csv"
        ;;
    agreement)
        args=(--human-csv "${sheet}_labeled.csv" --key "${sheet}_key.csv")
        "${cli[@]}" judge agreement "${args[@]}" --out "${test_root}/human_judge_agreement.json"
        "${cli[@]}" judge agreement "${args[@]}" --judge-detail "${test_root}/judge_crosscheck_phi4.csv" \
            --out "${test_root}/human_judge_agreement_phi4.json"
        "${cli[@]}" judge agreement "${args[@]}" --judge-detail "${sheet}_label_aware.csv" \
            --out "${test_root}/human_judge_agreement_label_aware.json"
        ;;
    *) echo 'Usage: bash report/acl2027/analyze_lab1.sh [grid|review|audit|rubric|export|author-rubric|agreement]' >&2; exit 2 ;;
esac
