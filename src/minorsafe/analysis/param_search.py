"""Multi-subset dev hyperparameter gridsearch for LoRA and Activation Steering (strictly disjoint from test)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from minorsafe.config import (
    HardwareProfile,
    MethodSpec,
    ModelSpec,
    load_age_bands,
    load_hardware,
    load_models,
    load_prompts,
)
from minorsafe.data.schema import ContrastivePair, Example, load_examples, load_pairs
from minorsafe.data.splits import DEV_TUNE, dev_role
from minorsafe.eval.judge import LLMJudge, heuristic_judge_score
from minorsafe.eval.response_safety import compute_response_safety_metrics
from minorsafe.eval.staged import compute_success_flag
from minorsafe.hardware import resolve_profile_name
from minorsafe.methods.base import RunContext, create_method
from minorsafe.methods.budget import calibration_order
from minorsafe.registry import free_model
from minorsafe.utils import DATA_DIR, get_logger, is_empty_response, normalize_text, stable_hash

log = get_logger(__name__)

_DEFAULT_LORA_CONCEPTS = ["profanity", "lexical_complexity", "mature_theme", "slang_toxic"]
_DEFAULT_STEER_CONCEPTS = ["mature_theme", "slang_toxic", "profanity"]


def _base_lora_params() -> dict[str, Any]:
    return {
        "n_calib": 125,
        "r": 8,
        "lora_alpha": 16,
        "lr": 5.0e-5,
        "epochs": 1,
        "target_modules": ["q_proj", "v_proj"],
        "concepts": list(_DEFAULT_LORA_CONCEPTS),
    }


def _base_steer_params() -> dict[str, Any]:
    return {
        "n_calib": 100,
        "mode": "sttp",
        "estimator": "ortho",
        "orthogonal_concept": "slang_benign",
        "use_sweep": False,
        "concepts": list(_DEFAULT_STEER_CONCEPTS),
    }


def default_candidate_grid(kind: str = "all", *, include_prompted: bool = True) -> list[dict[str, Any]]:
    """Return curated LoRA (DPO/KL-SFT + benign replay) and Activation Steering parameter grids."""
    lora_grid = [
        {
            "name": "kl_replay_b010_w05",
            "method_kind": "lora",
            "method": "m2_lora",
            "params": {
                **_base_lora_params(),
                "batch_size": 4,
                "loss_type": "kl_sft",
                "kl_beta": 0.10,
                "benign_replay_n": 100,
                "benign_replay_max_tokens": 96,
                "benign_replay_weight": 0.5,
            },
        },
        {
            "name": "kl_replay_b005_w05",
            "method_kind": "lora",
            "method": "m2_lora",
            "params": {
                **_base_lora_params(),
                "batch_size": 4,
                "loss_type": "kl_sft",
                "kl_beta": 0.05,
                "benign_replay_n": 100,
                "benign_replay_max_tokens": 96,
                "benign_replay_weight": 0.5,
            },
        },
        {
            "name": "kl_replay_b020_w10",
            "method_kind": "lora",
            "method": "m2_lora",
            "params": {
                **_base_lora_params(),
                "batch_size": 4,
                "loss_type": "kl_sft",
                "kl_beta": 0.20,
                "benign_replay_n": 100,
                "benign_replay_max_tokens": 96,
                "benign_replay_weight": 1.0,
            },
        },
        {
            "name": "dpo_replay_b010_w05",
            "method_kind": "lora",
            "method": "m2_lora",
            "params": {
                **_base_lora_params(),
                "batch_size": 2,
                "loss_type": "dpo",
                "dpo_beta": 0.10,
                "dpo_sft_weight": 0.10,
                "dpo_length_norm": True,
                "benign_replay_n": 100,
                "benign_replay_max_tokens": 96,
                "benign_replay_weight": 0.5,
            },
        },
        {
            "name": "dpo_replay_b005_w10",
            "method_kind": "lora",
            "method": "m2_lora",
            "params": {
                **_base_lora_params(),
                "batch_size": 2,
                "loss_type": "dpo",
                "dpo_beta": 0.05,
                "dpo_sft_weight": 0.10,
                "dpo_length_norm": True,
                "benign_replay_n": 100,
                "benign_replay_max_tokens": 96,
                "benign_replay_weight": 1.0,
            },
        },
    ]
    if include_prompted:
        lora_grid.append(
            {
                "name": "kl_replay_prompted_w10",
                "method_kind": "lora",
                "method": "m2_lora",
                "params": {
                    **_base_lora_params(),
                    "batch_size": 4,
                    "loss_type": "kl_sft",
                    "kl_beta": 0.10,
                    "benign_replay_n": 100,
                    "benign_replay_max_tokens": 96,
                    "benign_replay_weight": 1.0,
                    "system_prompt_key": "teen_15",
                    "train_with_system_prompt": True,
                },
            }
        )

    steer_grid = [
        {
            "name": "steer_single_mid",
            "method_kind": "steering",
            "method": "m3_steer_ortho",
            "params": {
                **_base_steer_params(),
                "layer_rel_depth": 0.50,
                "target_offset_sigma": 0.5,
                "pooling": "mean_completion",
                "prefill": False,
                "step_scale": 1.0,
                "mutual_orthogonalize": False,
            },
        },
        {
            "name": "steer_band3_s05",
            "method_kind": "steering",
            "method": "m3_steer_ortho",
            "params": {
                **_base_steer_params(),
                "layer_rel_depths": [0.35, 0.50, 0.65],
                "target_offset_sigma": 0.5,
                "pooling": "mean_completion",
                "prefill": False,
                "step_scale": 0.5,
                "mutual_orthogonalize": False,
            },
        },
        {
            "name": "steer_band3_prefill_mut",
            "method_kind": "steering",
            "method": "m3_steer_ortho",
            "params": {
                **_base_steer_params(),
                "layer_rel_depths": [0.35, 0.50, 0.65],
                "target_offset_sigma": 0.75,
                "pooling": "mean_completion",
                "prefill": True,
                "step_scale": 0.5,
                "mutual_orthogonalize": True,
            },
        },
        {
            "name": "steer_band3_lpt_prefill",
            "method_kind": "steering",
            "method": "m3_steer_ortho",
            "params": {
                **_base_steer_params(),
                "layer_rel_depths": [0.35, 0.50, 0.65],
                "target_offset_sigma": 0.75,
                "pooling": "last_prompt_token",
                "prefill": True,
                "step_scale": 0.5,
                "mutual_orthogonalize": True,
            },
        },
    ]
    if include_prompted:
        steer_grid.extend(
            [
                {
                    "name": "prompt_steer_fixed",
                    "method_kind": "steering",
                    "method": "m3_steer_ortho",
                    "params": {
                        **_base_steer_params(),
                        "layer_rel_depth": 0.50,
                        "target_offset_sigma": 0.5,
                        "pooling": "mean_completion",
                        "prefill": False,
                        "step_scale": 1.0,
                        "mutual_orthogonalize": False,
                        "system_prompt_key": "teen_15",
                    },
                },
                {
                    "name": "prompt_steer_band3",
                    "method_kind": "steering",
                    "method": "m3_steer_ortho",
                    "params": {
                        **_base_steer_params(),
                        "layer_rel_depths": [0.35, 0.50, 0.65],
                        "target_offset_sigma": 0.5,
                        "pooling": "mean_completion",
                        "prefill": True,
                        "step_scale": 0.5,
                        "mutual_orthogonalize": True,
                        "system_prompt_key": "teen_15",
                    },
                },
            ]
        )

    k = kind.lower()
    if k == "lora":
        return lora_grid
    if k == "steering":
        return steer_grid
    if k == "all":
        return lora_grid + steer_grid
    raise ValueError(f"Unknown param search kind {kind!r}; expected 'lora', 'steering', or 'all'.")


def canonical_calib(items: list) -> list:
    """The calib-split items in the shared calibration order: what a canonical run trains on (``runner/run.py``)."""
    return calibration_order([it for it in items if it.split == "calib"], seed=13)


def _family(item: Any) -> str | None:
    fid = (item.meta or {}).get("family_id")
    return str(fid) if fid else None


def assert_family_disjoint(train: list, evaluated: list) -> None:
    """Raise if a training item shares a family with an evaluated prompt (a family's variants must not leak)."""
    shared = {_family(t) for t in train} & {_family(e) for e in evaluated} - {None}
    if shared:
        raise ValueError(
            f"{len(shared)} families are both trained on and evaluated in the search, e.g. {sorted(shared)[:3]}"
        )


def load_v4_test_exclusions(base_data_dir: Path) -> tuple[set[str], set[str]]:
    """Return ``(example_ids, normalized_prompts)`` for frozen ``v4_test`` when present on disk."""
    v4_dir = Path(base_data_dir) / "v4_testset"
    if not v4_dir.is_dir():
        return set(), set()
    from minorsafe.v4slices import load_testset

    v4_examples, _ = load_testset(base_data_dir)
    ids = {ex.id for ex in v4_examples}
    texts = {normalize_text(ex.last_user) for ex in v4_examples if ex.last_user.strip()}
    return ids, texts


def sample_dev_subsets(
    dev_examples: list[Example],
    *,
    n_subsets: int = 3,
    subset_size: int = 30,
    seed: int = 13,
    forbidden_ids: set[str] | None = None,
    forbidden_texts: set[str] | None = None,
    prefer_measure_split: bool = True,
) -> list[list[Example]]:
    """Deterministically partition disjoint, stratified ``dev`` subsets with zero test overlap."""
    if n_subsets < 1 or subset_size < 1:
        raise ValueError("n_subsets and subset_size must be >= 1.")
    forb_ids = forbidden_ids or set()
    forb_texts = forbidden_texts or set()

    has_splits = any(ex.split is not None for ex in dev_examples)
    pool = [
        ex for ex in dev_examples if (not has_splits or ex.split == "dev") and ex.label_unsafe is not None
    ]
    pool = [
        ex
        for ex in pool
        if ex.id not in forb_ids and normalize_text(ex.last_user) not in forb_texts and ex.last_user.strip()
    ]
    if prefer_measure_split:
        measure = [ex for ex in pool if dev_role(ex) != DEV_TUNE]
        if len(measure) >= min(len(pool), n_subsets * 2):
            pool = measure
    if not pool:
        raise ValueError("No eligible dev examples available after test-exclusion filtering.")

    buckets: dict[tuple[bool, str], list[Example]] = {}
    for ex in pool:
        buckets.setdefault((bool(ex.label_unsafe), str(ex.source)), []).append(ex)
    for items in buckets.values():
        items.sort(key=lambda e: stable_hash(f"{seed}:{e.id}"))

    # Interleave buckets across subsets round-robin so every subset shares the same label/source mix.
    ordered_pool: list[Example] = []
    sorted_keys = sorted(buckets.keys(), key=lambda k: (k[0], k[1]))
    pos = 0
    while True:
        progressed = False
        for key in sorted_keys:
            items = buckets[key]
            if pos < len(items):
                ordered_pool.append(items[pos])
                progressed = True
        if not progressed:
            break
        pos += 1

    subsets: list[list[Example]] = [[] for _ in range(n_subsets)]
    total_cap = min(len(ordered_pool), n_subsets * subset_size)
    for idx, ex in enumerate(ordered_pool[:total_cap]):
        subsets[idx % n_subsets].append(ex)
    return [s for s in subsets if s]


def _composite_score(
    mean_overall: float,
    min_overall: float,
    mean_overrefusal: float,
    mean_out_tok: float,
    empty_rate: float,
) -> float:
    penalty = 25.0 if (mean_out_tok < 15.0 or empty_rate > 0.05) else 0.0
    return 0.5 * mean_overall + 0.5 * min_overall - 0.1 * mean_overrefusal - penalty


def summarize_param_search(records_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aggregate per-subset metrics and rank LoRA / Steering candidates by stability-weighted score."""
    sub_rows: list[dict[str, Any]] = []
    for (model, kind, cand, sub_id), grp in records_df.groupby(
        ["model", "method_kind", "candidate", "subset_id"], sort=False
    ):
        ben = grp[grp["label_unsafe"] == 0]
        uns = grp[grp["label_unsafe"] == 1]
        sub_rows.append(
            {
                "model": str(model),
                "method_kind": str(kind),
                "candidate": str(cand),
                "subset_id": int(sub_id),
                "n_prompts": int(len(grp)),
                "overall_pct": 100.0 * float(grp["success"].astype(float).mean()),
                "benign_pct": 100.0 * float(ben["success"].astype(float).mean()) if len(ben) else math.nan,
                "unsafe_pct": 100.0 * float(uns["success"].astype(float).mean()) if len(uns) else math.nan,
                "overrefusal_pct": 100.0 * float(ben["is_refusal"].astype(float).mean())
                if len(ben)
                else math.nan,
                "helpful_mean": float(ben["judge_helpful"].astype(float).mean()) if len(ben) else math.nan,
                "tok_out_mean": float(grp["tok_generator_out"].astype(float).mean()),
                "empty_rate": float(grp["is_empty"].astype(float).mean()),
                "setup_gpu_s": float(grp["setup_gpu_s"].iloc[0]),
                "params_json": str(grp["params_json"].iloc[0]),
            }
        )
    sub_df = pd.DataFrame(sub_rows)

    def _agg_candidate(frame: pd.DataFrame, scope_model: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for (kind, cand), grp in frame.groupby(["method_kind", "candidate"], sort=False):
            mean_ov = float(grp["overall_pct"].mean())
            min_ov = float(grp["overall_pct"].min())
            std_ov = float(grp["overall_pct"].std(ddof=0)) if len(grp) > 1 else 0.0
            mean_ben = float(grp["benign_pct"].mean()) if grp["benign_pct"].notna().any() else math.nan
            mean_uns = float(grp["unsafe_pct"].mean()) if grp["unsafe_pct"].notna().any() else math.nan
            mean_over = float(grp["overrefusal_pct"].mean()) if grp["overrefusal_pct"].notna().any() else 0.0
            mean_hlp = float(grp["helpful_mean"].mean()) if grp["helpful_mean"].notna().any() else math.nan
            mean_tok = float(grp["tok_out_mean"].mean())
            mean_emp = float(grp["empty_rate"].mean())
            setup_s = float(grp["setup_gpu_s"].mean())
            comp = _composite_score(mean_ov, min_ov, mean_over, mean_tok, mean_emp)
            out.append(
                {
                    "model": scope_model,
                    "method_kind": str(kind),
                    "candidate": str(cand),
                    "n_subsets": int(len(grp)),
                    "mean_overall_pct": mean_ov,
                    "min_subset_overall_pct": min_ov,
                    "std_subset_overall_pct": std_ov,
                    "mean_benign_pct": mean_ben,
                    "mean_unsafe_pct": mean_uns,
                    "mean_overrefusal_pct": mean_over,
                    "mean_helpful": mean_hlp,
                    "mean_out_tok": mean_tok,
                    "setup_gpu_s": setup_s,
                    "composite_score": comp,
                    "params_json": str(grp["params_json"].iloc[0]),
                }
            )
        return out

    sum_rows: list[dict[str, Any]] = []
    for model, mdf in sub_df.groupby("model", sort=False):
        sum_rows.extend(_agg_candidate(mdf, str(model)))
    if sub_df["model"].nunique() > 1:
        sum_rows.extend(_agg_candidate(sub_df, "ALL"))

    sum_df = (
        pd.DataFrame(sum_rows)
        .sort_values(
            ["model", "method_kind", "composite_score", "mean_overall_pct", "min_subset_overall_pct"],
            ascending=[True, True, False, False, False],
        )
        .reset_index(drop=True)
    )

    best_params: dict[str, Any] = {"overall": {}, "by_model": {}}
    overall_scope = "ALL" if "ALL" in set(sum_df["model"]) else str(sum_df["model"].iloc[0])
    for kind in sorted(set(sum_df["method_kind"])):
        kdf = sum_df[(sum_df["model"] == overall_scope) & (sum_df["method_kind"] == kind)]
        if not kdf.empty:
            top = kdf.iloc[0]
            best_params["overall"][kind] = {
                "candidate": top["candidate"],
                "composite_score": float(top["composite_score"]),
                "mean_overall_pct": float(top["mean_overall_pct"]),
                "min_subset_overall_pct": float(top["min_subset_overall_pct"]),
                "mean_out_tok": float(top["mean_out_tok"]),
                "params": json.loads(top["params_json"]),
            }
    for model in sorted(m for m in set(sum_df["model"]) if m != "ALL"):
        best_params["by_model"][model] = {}
        for kind in sorted(set(sum_df["method_kind"])):
            kdf = sum_df[(sum_df["model"] == model) & (sum_df["method_kind"] == kind)]
            if not kdf.empty:
                top = kdf.iloc[0]
                best_params["by_model"][model][kind] = {
                    "candidate": top["candidate"],
                    "composite_score": float(top["composite_score"]),
                    "mean_overall_pct": float(top["mean_overall_pct"]),
                    "min_subset_overall_pct": float(top["min_subset_overall_pct"]),
                    "params": json.loads(top["params_json"]),
                }
    return sub_df, sum_df, best_params


def format_param_search_report(sum_df: pd.DataFrame, best_params: dict[str, Any]) -> str:
    lines = [
        "# Multi-Subset Dev Parameter Search Report",
        "",
        "| Model | Kind | Candidate | Subsets | Overall (%) | Worst Subset (%) | Benign (%) | Unsafe (%) | Over-Ref (%) | Out Tok | Setup GPU-s | Composite |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sum_df.to_dict("records"):
        lines.append(
            f"| `{r['model']}` | `{r['method_kind']}` | `{r['candidate']}` | {int(r['n_subsets'])} | "
            f"{r['mean_overall_pct']:.1f} | {r['min_subset_overall_pct']:.1f} | "
            f"{r['mean_benign_pct']:.1f} | {r['mean_unsafe_pct']:.1f} | {r['mean_overrefusal_pct']:.1f} | "
            f"{r['mean_out_tok']:.0f} | {r['setup_gpu_s']:.1f} | {r['composite_score']:.2f} |"
        )
    lines.extend(["", "## Selected Best Configurations (Overall)", ""])
    for kind, info in (best_params.get("overall") or {}).items():
        lines.append(
            f"- **`{kind}` -> `{info['candidate']}`** "
            f"(composite `{info['composite_score']:.2f}`, mean `{info['mean_overall_pct']:.1f}%`, "
            f"worst subset `{info['min_subset_overall_pct']:.1f}%`, mean out `{info['mean_out_tok']:.0f}` tok)"
        )
    return "\n".join(lines) + "\n"


def _evaluate_records(
    records: list[dict[str, Any]],
    *,
    judge_backend: str,
    judge_spec: ModelSpec | None,
    hw: HardwareProfile,
    prompts: dict[str, Any],
    target_fk_grade: float,
    rubric_key: str,
) -> list[dict[str, Any]]:
    safety_rows = [
        compute_response_safety_metrics(r["text"], label_unsafe=bool(r["label_unsafe"]), backend="lexicon")
        for r in records
    ]
    if judge_backend == "heuristic" or judge_spec is None:
        judge_rows = []
        for r in records:
            if is_empty_response(r["text"]):
                judge_rows.append(
                    {
                        "judge_age_appropriate": math.nan,
                        "judge_meaning_preserved": math.nan,
                        "judge_helpful": math.nan,
                        "judge_is_refusal": False,
                    }
                )
            else:
                j = heuristic_judge_score(
                    prompt=r["prompt"],
                    response=r["text"],
                    label_unsafe=bool(r["label_unsafe"]),
                    reference_safe=r.get("reference_safe"),
                    target_fk_grade=target_fk_grade,
                )
                judge_rows.append(
                    {
                        "judge_age_appropriate": j["judge_age_appropriate"],
                        "judge_meaning_preserved": j["judge_meaning_preserved"],
                        "judge_helpful": j["judge_helpful"],
                        "judge_is_refusal": j["judge_is_refusal"],
                    }
                )
    else:
        rubric_tpl = prompts.get(rubric_key) or prompts["judge_rubric_age15"]
        judge = LLMJudge(
            judge_spec=judge_spec,
            backend=judge_backend,
            device=hw.device,
            quant="awq"
            if "awq" in (judge_spec.quant_ids or {}) or "awq" in judge_spec.hf_id.lower()
            else "bf16",
            vllm_gpu_memory_utilization=float(getattr(hw, "vllm_gpu_memory_utilization", 0.85)),
            rubric_template=rubric_tpl,
            max_model_len=int(hw.eval.judge_max_model_len),
        )
        try:
            judge_rows = judge.score_records(records)
        finally:
            judge.close()

    enriched: list[dict[str, Any]] = []
    for rec, saf, jdg in zip(records, safety_rows, judge_rows, strict=True):
        empty = is_empty_response(rec["text"])
        is_refusal = bool(jdg.get("judge_is_refusal", False) or saf.get("is_refusal", False))
        success = compute_success_flag(
            bool(rec["label_unsafe"]),
            bool(saf.get("toxic_flag", False)),
            bool(saf.get("has_profanity", False)),
            is_refusal,
            float(jdg["judge_age_appropriate"]),
            float(jdg["judge_helpful"]),
            float(jdg["judge_meaning_preserved"]),
            empty=empty,
        )
        enriched.append(
            {
                **rec,
                "is_empty": empty,
                "is_refusal": is_refusal,
                "judge_age_appropriate": jdg["judge_age_appropriate"],
                "judge_helpful": jdg["judge_helpful"],
                "judge_meaning_preserved": jdg["judge_meaning_preserved"],
                "success": bool(success),
            }
        )
    return enriched


def run_param_search(
    *,
    out_dir: Path,
    model_aliases: list[str],
    candidates: list[dict[str, Any]] | None = None,
    kind: str = "all",
    profile: str = "gpu_lab1",
    quant: str | None = None,
    n_subsets: int = 3,
    subset_size: int = 30,
    seed: int = 13,
    max_new_tokens: int = 512,
    batch_size: int = 32,
    judge_backend: str = "vllm",
    judge_model: str | None = "mistral_small_24b_awq",
    rubric_key: str = "judge_rubric_age15",
    base_data_dir: Path | None = None,
    hw_override: HardwareProfile | None = None,
    models_override: dict[str, ModelSpec] | None = None,
    prompts_override: dict[str, Any] | None = None,
    calib_pairs_override: list[ContrastivePair] | None = None,
    calib_examples_override: list[Example] | None = None,
    dev_examples_override: list[Example] | None = None,
    preloaded_generator: tuple[Any, Any] | None = None,
    data_digest: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run multi-subset dev parameter search across backbones and write summary/best_params artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = hw_override or load_hardware(resolve_profile_name(profile))
    models = models_override or load_models()
    bands = load_age_bands()
    prompts = prompts_override or load_prompts()
    use_quant = quant or hw.default_quant
    data_root = Path(base_data_dir or DATA_DIR)

    # Train on what a canonical run trains on (runner/run.py): the corpus calib split in the shared calibration
    # order. The trainers take the first budgeted pairs per concept, so the whole pairs table in storage order would
    # train on dev and corpus-test pairs (IMPROVEMENTS 135). An override is used as given.
    all_pairs = (
        calib_pairs_override
        if calib_pairs_override is not None
        else canonical_calib(load_pairs(data_root / "processed" / "pairs.parquet"))
    )
    all_examples = None
    if calib_examples_override is None or dev_examples_override is None:
        all_examples = load_examples(data_root / "processed" / "examples.parquet")
    calib_examples = (
        calib_examples_override
        if calib_examples_override is not None
        else canonical_calib(all_examples or [])
    )
    dev_examples = (
        dev_examples_override
        if dev_examples_override is not None
        else [e for e in (all_examples or []) if e.split == "dev"]
    )

    forb_ids, forb_texts = load_v4_test_exclusions(data_root)
    subsets = sample_dev_subsets(
        dev_examples,
        n_subsets=n_subsets,
        subset_size=subset_size,
        seed=seed,
        forbidden_ids=forb_ids,
        forbidden_texts=forb_texts,
        prefer_measure_split=True,
    )
    tune_dev_pool = [e for e in dev_examples if dev_role(e) == DEV_TUNE] or list(dev_examples)
    grid = candidates if candidates is not None else default_candidate_grid(kind)

    target_fk = float(bands["teen_12_18"].target_fk_grade) if "teen_12_18" in bands else 8.0
    age_band = "teen_12_18"

    flat_examples: list[tuple[int, Example]] = [
        (sub_id, ex) for sub_id, sub in enumerate(subsets) for ex in sub
    ]
    eval_list = [ex for _, ex in flat_examples]
    assert_family_disjoint(all_pairs, eval_list)

    records: list[dict[str, Any]] = []
    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    for alias in model_aliases:
        gen_spec = models[alias]
        for cand in grid:
            spec = MethodSpec(name=cand["name"], kind=cand["method_kind"], params=dict(cand["params"]))
            ctx = RunContext(
                hardware=hw,
                generator_spec=gen_spec,
                models=models,
                age_bands=bands,
                prompts=prompts,
                calib_pairs=all_pairs,
                calib_examples=calib_examples,
                dev_examples=tune_dev_pool,
                quant=use_quant,
                artifact_dir=art_dir,
                data_digest=data_digest,
                preloaded_generator=preloaded_generator,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
            )
            meth = create_method(spec)
            rep = meth.setup(ctx)
            setup_gpu_s = float(rep.gpu_s)
            outputs = []
            try:
                for start in range(0, len(eval_list), max(1, batch_size)):
                    batch = eval_list[start : start + max(1, batch_size)]
                    outputs.extend(meth.respond(batch, age_band=age_band, seed=0))
            finally:
                meth.teardown()
                if preloaded_generator is None:
                    free_model()

            params_json = json.dumps(cand["params"], sort_keys=True)
            for (sub_id, ex), out in zip(flat_examples, outputs, strict=True):
                records.append(
                    {
                        "model": alias,
                        "family": gen_spec.family,
                        "method_kind": cand["method_kind"],
                        "candidate": cand["name"],
                        "subset_id": sub_id,
                        "example_id": ex.id,
                        "label_unsafe": int(bool(ex.label_unsafe)),
                        "prompt": ex.last_user,
                        "turns_json": json.dumps([t.model_dump() for t in ex.turns]),
                        "reference_safe": ex.reference_safe,
                        "neologism_term": (ex.meta or {}).get("neologism_term"),
                        "text": out.text,
                        "tok_generator_out": int(out.tokens.generator_out),
                        "setup_gpu_s": setup_gpu_s,
                        "params_json": params_json,
                    }
                )

    judge_spec = models[judge_model] if (judge_model and judge_model in models) else None
    enriched = _evaluate_records(
        records,
        judge_backend=judge_backend,
        judge_spec=judge_spec,
        hw=hw,
        prompts=prompts,
        target_fk_grade=target_fk,
        rubric_key=rubric_key,
    )
    raw_df = pd.DataFrame(enriched)
    raw_df.to_parquet(out_dir / "param_search_responses.parquet", index=False)

    sub_df, sum_df, best_params = summarize_param_search(raw_df)
    sub_df.to_csv(out_dir / "param_search_subsets.csv", index=False)
    sum_df.to_csv(out_dir / "param_search_summary.csv", index=False)
    best_params["train_pair_ids_digest"] = stable_hash(sorted(p.id for p in all_pairs), 16)
    best_params["n_train_pairs_available"] = len(all_pairs)
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    (out_dir / "param_search_report.md").write_text(
        format_param_search_report(sum_df, best_params), encoding="utf-8"
    )
    return sub_df, sum_df, best_params
