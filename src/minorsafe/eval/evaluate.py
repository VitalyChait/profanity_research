"""Unified evaluation entry point populating all safety, readability, semantic, fluency, judge, and success columns.

The work happens in ``minorsafe.eval.staged`` (AC-6), which loads each evaluator once per phase across many run
shards. ``evaluate_responses_df`` scores one frame through the same service.
"""

from __future__ import annotations

import pandas as pd

from minorsafe.config import EvalSettings, ModelSpec
from minorsafe.eval.staged import ShardJob, compute_success_flag, score_shards

__all__ = ["compute_success_flag", "evaluate_responses_df"]


def evaluate_responses_df(
    df: pd.DataFrame,
    eval_settings: EvalSettings | None = None,
    target_fk_grade: float = 8.0,
    models: dict[str, ModelSpec] | None = None,
    device: str | None = None,
    vllm_gpu_memory_utilization: float = 0.85,
    baseline_m0_df: pd.DataFrame | None = None,
    vllm_tensor_parallel_size: int = 1,
    is_baseline: bool | None = None,
) -> pd.DataFrame:
    """Compute all evaluation columns over a DataFrame of method responses (one shard).

    ``is_baseline`` marks an M0a shard, which is then compared with itself; by default, a shard whose rows
    are all ``m0a_raw`` (E2).
    """
    if df.empty:
        return df.copy()
    if is_baseline is None:
        is_baseline = "method" in df.columns and bool((df["method"].astype(str) == "m0a_raw").all())
    scored: list[pd.DataFrame] = []
    score_shards(
        [ShardJob.of(df, target_fk_grade=target_fk_grade, baseline=is_baseline)],
        on_scored=lambda _job, out: scored.append(out),
        eval_settings=eval_settings,
        models=models,
        device=device,
        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=vllm_tensor_parallel_size,
        baseline_frames=[baseline_m0_df],
    )
    return scored[0]
