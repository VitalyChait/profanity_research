"""CLI runner for multi-subset dev parameter gridsearch across LoRA and Activation Steering."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from minorsafe.analysis.param_search import run_param_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-subset dev parameter search for LoRA and Steering.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for param search reports.")
    parser.add_argument("--models", default="llama32_1b,qwen25_7b", help="Comma-separated model aliases.")
    parser.add_argument("--kind", choices=("all", "lora", "steering"), default="all")
    parser.add_argument("--profile", default="gpu_lab1")
    parser.add_argument("--quant", default="bf16")
    parser.add_argument("--n-subsets", type=int, default=3)
    parser.add_argument("--subset-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--judge-backend", choices=("vllm", "hf", "heuristic"), default="vllm")
    parser.add_argument("--judge-model", default="mistral_small_24b_awq")
    parser.add_argument("--rubric", default="judge_rubric_age15")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    _, sum_df, best = run_param_search(
        out_dir=args.out,
        model_aliases=models,
        kind=args.kind,
        profile=args.profile,
        quant=args.quant,
        n_subsets=args.n_subsets,
        subset_size=args.subset_size,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        judge_backend=args.judge_backend,
        judge_model=None if args.judge_backend == "heuristic" else args.judge_model,
        rubric_key=args.rubric,
    )
    print(f"[param_search] Evaluated {len(sum_df)} rows. Best overall: {best.get('overall')}")


if __name__ == "__main__":
    main()
