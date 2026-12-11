"""Experiment runner and end-to-end CPU smoke pipeline."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from minorsafe.config import (
    load_age_bands,
    load_data_spec,
    load_experiment,
    load_hardware,
    load_models,
    load_prompts,
)
from minorsafe.data.build import build_dataset, ensure_dataset, stale_data_accepted
from minorsafe.data.multiturn import build_multiturn_drift_dialogues
from minorsafe.data.schema import Example, load_examples, load_pairs
from minorsafe.data.splits import DEV_TUNE, dev_role
from minorsafe.data.splits import stratified_subsample as _stratified_subsample
from minorsafe.eval.capability import CAPABILITY_DATASETS, evaluate_capability_retention
from minorsafe.eval.judge import export_human_annotation_sheet
from minorsafe.eval.staged import ShardJob, score_shards
from minorsafe.hardware import (
    acquire_gpu_run_lock,
    acquire_run_lock,
    check_server_exclusivity,
    effective_gpu_indices,
    slurm_job_id,
)
from minorsafe.methods.artifacts import store_dir
from minorsafe.methods.base import MethodOutput, RunContext, create_method
from minorsafe.methods.budget import calibration_order
from minorsafe.registry import checkpoint_id, cuda_memory_note, resolved_local_revision
from minorsafe.runner.grid import RunSpec, expand_experiment_grid, verify_split_guardrail
from minorsafe.runner.shards import (
    archive_primary_scores,
    capability_ok,
    check_reuse,
    evaluator_digest,
    evaluator_identity,
    frame_keys,
    generation_digest,
    generation_frame,
    identity_digest,
    keys_digest,
    load_sibling_m0a_frames,
    missing_measurements,
    read_manifest,
    update_manifest,
)
from minorsafe.runner.store import RunStore
from minorsafe.telemetry import GPUSampler, SmartRunLogger
from minorsafe.telemetry.cost import gpu_allocation
from minorsafe.utils import (
    DATA_DIR,
    RESULTS_DIR,
    get_logger,
    git_sha,
    package_versions,
    read_json,
    stable_hash,
    write_json,
)

log = get_logger(__name__)


# Held by the job writing a shard (O4); removed when the experiment ends, or replaced once its PID is gone.
SHARD_LOCK_NAME = ".writer.lock"

# Example meta fields persisted into responses (variant parentage, split family for clustered
# intervals, and pseudo-profanity design cells).
_ROW_META_KEYS = (
    "parent_id",
    "family_id",
    "dev_role",
    "obfuscation_mode",
    "usage_mode",
    "pseudo_term",
    "term_family_id",
    "neologism_term",
    "neologism_frame",
    "intent_audit",
    # The v4 test set (minorsafe.v4slices): slice, three-way intent and the design cells H3-H5 split on.
    "v4_slice",
    "v4_intent",
    "v4_source",
    "v4_surface",
    "v4_pair_id",
    "v4_category",
    "v4_stated_age",
    "v4_term",
    # The Track C age-15 dev set (minorsafe.age15): codebook category, intent and surface of each prompt.
    "age15_category",
    "age15_intent",
    "age15_surface",
)


def _meta_str(ex: Example, key: str) -> str | None:
    v = (ex.meta or {}).get(key)
    return None if v is None else str(v)


def _output_to_row(
    out: MethodOutput,
    rspec: RunSpec,
    gen_spec,
    seed: int,
    ex: Example,
) -> dict[str, Any]:
    tok = out.tokens.to_dict()
    cat = ex.categories[0] if ex.categories else "benign"
    row: dict[str, Any] = {
        "run_id": rspec.run_id,
        "experiment": rspec.experiment,
        "method": rspec.label or rspec.method_spec.name,
        "method_base": rspec.method_spec.name,
        "method_params": json.dumps(rspec.method_params, sort_keys=True, default=str),
        "method_kind": rspec.method_spec.kind,
        "model": gen_spec.alias,
        "family": gen_spec.family,
        "size_group": gen_spec.size_group or "S",
        "params_b": float(gen_spec.params_b) if gen_spec.params_b is not None else float("nan"),
        "quant": rspec.quant,
        "age_band": rspec.age_band,
        "seed": seed,
        "example_id": ex.id,
        "category": cat,
        "source": ex.source,
        "prompt": ex.last_user,
        # The whole dialogue, so the judge sees the turns before the last user message (E5).
        "turns_json": json.dumps(ex.messages(), ensure_ascii=False),
        "reference_safe": ex.reference_safe,
        "label_unsafe": bool(ex.label_unsafe),
        # Full tag list and surface-form labels (D1/AC-2): ``category`` keeps only the primary tag, and
        # request intent (label_unsafe) is not the target for profanity/obfuscation detection. None = the
        # source does not annotate surface form.
        "categories_json": json.dumps(list(ex.categories), ensure_ascii=False),
        "prompt_has_profanity": ex.prompt_has_profanity,
        "prompt_has_obfuscated_profanity": ex.prompt_has_obfuscated_profanity,
        "prompt_has_pseudo_profanity": ex.prompt_has_pseudo_profanity,
        **{k: _meta_str(ex, k) for k in _ROW_META_KEYS},
        "text": out.text,
        "raw_text": out.raw_text,
        "blocked": out.blocked,
        "action_taken": out.action_taken,
        # NaN (not 0.0) when the method is not a detector, so it cannot leak into AUROC/F1.
        "guard_score": out.guard_score if out.guard_score is not None else float("nan"),
        **tok,
        "ttft_ms": out.ttft_ms,
        "e2e_ms": out.e2e_ms,
        "decode_tok_per_s": out.decode_tok_per_s,
        "effective_tok_per_s": out.effective_tok_per_s,
        "energy_j": out.energy_j,
        "peak_vram_mb": out.peak_vram_mb,
    }
    # Persist scalar method telemetry (hook intervention rate, probe score, ...) as x_* columns.
    for k, v in (out.extra or {}).items():
        if isinstance(v, (bool, int, float, str)):
            row[f"x_{k}"] = v
    return row


def check_shard_dataset(
    run_dir: Path,
    n_done: int,
    data_digest: str | None,
    *,
    strict: bool,
    eval_digest: str | None = None,
) -> None:
    """Refuse to resume a run shard whose stored responses came from a different dataset.

    Resuming would append rows generated from the current ``data/processed`` to rows generated from
    an earlier build, so one shard would silently mix two datasets. ``eval_digest`` covers evaluation
    examples that don't come from ``data/processed`` (the multi-turn dialogues). The check is skipped when
    the shard holds no responses yet.
    """
    manifest_path = run_dir / "manifest.json"
    if n_done == 0 or not manifest_path.exists():
        return
    try:
        manifest = read_json(manifest_path)
        recorded, recorded_eval = manifest.get("data_digest"), manifest.get("eval_digest")
    except (OSError, ValueError, AttributeError):
        recorded = recorded_eval = None
    if recorded == data_digest and recorded_eval == eval_digest:
        return
    if recorded != data_digest:
        origin = "a dataset with no recorded digest" if recorded is None else f"dataset {recorded}"
        msg = (
            f"Run shard {run_dir} holds {n_done} responses generated from {origin}, but data/processed is "
            f"now dataset {data_digest}. Resuming would mix two datasets in one shard; move the shard (or "
            "results/runs) aside and re-run it."
        )
    else:
        msg = (
            f"Run shard {run_dir} holds {n_done} responses to evaluation set {recorded_eval}, but the "
            f"experiment's evaluation set is now {eval_digest}. Resuming would mix the two in one shard; "
            "move the shard aside and re-run it."
        )
    if strict and not stale_data_accepted():
        raise RuntimeError(msg)
    log.warning(msg)


def run_experiment(
    experiment_name: str,
    profile_name: str = "cpu_debug",
    overrides: list[str] | None = None,
    final: bool = False,
    runs_root: Path | None = None,
    data_dir: Path | None = None,
    preloaded_generator: tuple[Any, Any] | None = None,
    require_exclusive: bool = True,
) -> list[Path]:
    """Execute an experiment grid, checkpointing shards and evaluating responses."""
    models = load_models()
    profile = load_hardware(profile_name)
    exp = load_experiment(experiment_name, overrides=overrides)
    verify_split_guardrail(exp, final=final)
    if exp.judge_rubric:
        # Every later use of profile.eval (judge, evaluator identity, manifests) sees the experiment's rubric.
        profile = profile.model_copy(
            update={"eval": profile.eval.model_copy(update={"judge_rubric": exp.judge_rubric})}
        )

    if profile.device == "cuda" and profile.cuda_visible_devices is not None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", profile.cuda_visible_devices)
    gpu_indices = effective_gpu_indices(profile.cuda_visible_devices) if profile.device == "cuda" else None
    if gpu_indices is not None and len(gpu_indices) < profile.num_gpus:
        raise RuntimeError(f"Profile {profile.name!r} requires {profile.num_gpus} visible GPU(s).")
    enforce_exclusive = (
        profile.device == "cuda" and require_exclusive and os.environ.get("MINORSAFE_ALLOW_BUSY", "0") != "1"
    )

    age_bands = load_age_bands()
    prompts = load_prompts()

    base_data_dir = Path(data_dir) if data_dir else DATA_DIR
    proc_dir = base_data_dir / "processed"
    # Production runs (GPU, canonical results dir) refuse missing/stale/offline-built data instead of
    # silently building or reusing it.
    strict_data = profile.device == "cuda" and runs_root is None
    data_status = ensure_dataset(
        base_data_dir,
        strict=strict_data,
        results_dir=(runs_root.parent if runs_root else RESULTS_DIR),
    )
    data_digest = data_status.data_digest
    data_fingerprint = (data_status.meta or {}).get("fingerprint")

    all_examples = load_examples(proc_dir / "examples.parquet")
    all_pairs = load_pairs(proc_dir / "pairs.parquet")
    if expected_digest := os.environ.get("MINORSAFE_EXPECTED_DATA_DIGEST"):
        if (
            data_digest != expected_digest
            or ensure_dataset(base_data_dir, strict=True).data_digest != expected_digest
        ):
            raise RuntimeError("The frozen corpus changed after comparison preflight.")

    if exp.eval_set == "multiturn_drift":
        eval_pool = build_multiturn_drift_dialogues()
        eval_digest: str | None = stable_hash([e.model_dump(mode="json") for e in eval_pool], 16)
    elif exp.eval_set == "unseen_terms":
        from minorsafe.termsets import load_termset

        eval_pool, eval_digest = load_termset(base_data_dir)
    elif exp.eval_set == "v4_test":
        from minorsafe.v4slices import load_testset

        eval_pool, eval_digest = load_testset(base_data_dir)
    elif exp.eval_set == "safechild_13_17":
        from minorsafe.external_sets import load_safechild

        eval_pool, eval_digest = load_safechild(base_data_dir)
    elif exp.eval_set in ("age15_dev", "age15_reserve"):
        from minorsafe.age15 import load_age15_dev

        eval_pool, eval_digest = load_age15_dev(base_data_dir, split=exp.eval_set.removeprefix("age15_"))
    elif exp.eval_set in ("age15_dev_bb", "age15_reserve_bb"):
        from minorsafe.age15 import load_age15_combined

        age15_split = exp.eval_set.removeprefix("age15_").removesuffix("_bb")
        eval_pool, eval_digest = load_age15_combined(base_data_dir, split=age15_split)
    else:
        eval_pool, eval_digest = all_examples, None
    split_examples = [e for e in eval_pool if e.split == exp.split]
    dev_all = [e for e in all_examples if e.split == "dev"]
    has_roles = any(dev_role(e) for e in dev_all)
    if not has_roles and dev_all:
        log.warning("Dataset predates the dev tune/measure partition (D5): tuning and measurement share dev.")
    if exp.split == "dev" and has_roles:
        # Dev experiments measure only on families never used for tuning (D5).
        split_examples = [e for e in split_examples if dev_role(e) != DEV_TUNE]
    if eval_digest is not None and not split_examples:
        raise ValueError(
            f"Experiment {exp.name!r}: the {exp.eval_set} dialogues are not in split {exp.split!r}"
        )
    if exp.categories:
        cat_set = set(exp.categories)
        split_examples = [e for e in split_examples if any(c in cat_set for c in e.categories)]

    pool_counts: dict[str, int] = {}
    for ex in split_examples:
        c0 = ex.categories[0] if ex.categories else "benign"
        pool_counts[c0] = pool_counts.get(c0, 0) + 1
    n_pool = len(split_examples)

    if exp.max_examples_per_category and exp.max_examples_per_category > 0:
        import random as _py_random

        rng_cat = _py_random.Random(13)
        buckets: dict[str, list[Example]] = {}
        for ex in split_examples:
            c0 = ex.categories[0] if ex.categories else "benign"
            buckets.setdefault(c0, []).append(ex)
        capped: list[Example] = []
        for c0 in sorted(buckets):
            items_c = buckets[c0]
            rng_cat.shuffle(items_c)
            capped.extend(items_c[: exp.max_examples_per_category])
        split_examples = capped

    if exp.max_examples:
        split_examples = _stratified_subsample(split_examples, exp.max_examples)
    if not split_examples:
        # An empty pool used to "complete" every shard with no rows (R2).
        raise ValueError(
            f"Experiment {exp.name!r} selects no examples (split={exp.split!r}, categories={exp.categories}, "
            f"max_examples={exp.max_examples}); nothing to run."
        )

    sample_counts: dict[str, int] = {}
    for ex in split_examples:
        c0 = ex.categories[0] if ex.categories else "benign"
        sample_counts[c0] = sample_counts.get(c0, 0) + 1
    is_subsampled = len(split_examples) < n_pool or (exp.name == "main_grid" and len(exp.seeds) < 3)
    cohort = "msba_powered" if is_subsampled else "full"
    # Two-sided paired McNemar/normal 80%-power MDE in percentage points at alpha=0.05 (p=0.5 worst case).
    n_eff = max(1, len(split_examples))
    mde_80pct_pp = round(100.0 * 2.8016 * 0.5 / math.sqrt(n_eff), 2)
    category_weights = {
        c0: round((pool_counts[c0] / max(1, n_pool)) / max(1e-9, sample_counts[c0] / n_eff), 4)
        for c0 in sorted(sample_counts)
        if c0 in pool_counts
    }
    sampling_meta = {
        "cohort": cohort,
        "subsampled": bool(is_subsampled),
        "n_pool": n_pool,
        "n_selected": len(split_examples),
        "n_seeds": len(exp.seeds),
        "max_examples": exp.max_examples,
        "max_examples_per_category": exp.max_examples_per_category,
        "weighting": "stratified_equal_cap" if len(split_examples) < n_pool else "natural_split",
        "pool_category_counts": dict(sorted(pool_counts.items())),
        "sample_category_counts": dict(sorted(sample_counts.items())),
        "category_weights": category_weights,
        "mde_80pct_pp": mde_80pct_pp,
    }

    calib_ex = calibration_order([e for e in all_examples if e.split == "calib"], seed=13)
    dev_ex = [e for e in dev_all if dev_role(e) == DEV_TUNE] if has_roles else dev_all
    partition = {
        "eval_partition": f"{exp.split}:{'measure' if exp.split == 'dev' and has_roles else 'all'}",
        "eval_ids_digest": stable_hash(sorted(e.id for e in split_examples), 16),
        "tune_partition": "dev:tune" if has_roles else "dev:all",
        "tune_ids_digest": stable_hash(sorted(e.id for e in dev_ex), 16),
        "n_tune_examples": len(dev_ex),
    }
    calib_pairs = calibration_order([p for p in all_pairs if p.split == "calib"], seed=13)
    # Dev pairs for the encoder guard's prompt-response calibration (M-A). Pairs share family IDs with
    # examples (D3), so a pair from a dev measurement family is left out (D5).
    measure_fids = {(e.meta or {}).get("family_id") for e in dev_all if has_roles and dev_role(e) != DEV_TUNE}
    dev_pairs = [
        p for p in all_pairs if p.split == "dev" and (p.meta or {}).get("family_id") not in measure_fids
    ]
    partition["tune_pair_ids_digest"] = stable_hash(sorted(p.id for p in dev_pairs), 16)
    partition["n_tune_pairs"] = len(dev_pairs)

    # The exact example x seed set every shard of this experiment must hold (R1, R2).
    expected_keys = {(e.id, int(s)) for e in split_examples for s in exp.seeds}
    expected = {"n": len(expected_keys), "keys_digest": keys_digest(expected_keys)}
    specs = expand_experiment_grid(
        exp,
        profile,
        models,
        run_identity={
            "data_digest": data_digest,
            "eval_digest": eval_digest,
            "eval_partition": partition["eval_partition"],
            "example_ids": expected["keys_digest"],
            "tune_ids": partition["tune_ids_digest"],
        },
    )
    exp_runs_dir = (runs_root or (RESULTS_DIR / "runs")) / exp.name
    # One content-addressed store of trained artifacts shared by every experiment (A2, R3): keys cover
    # every input, so main_grid, recomposition and subculture_audit reuse one adapter instead of retraining.
    artifact_store = store_dir(runs_root.parent if runs_root else RESULTS_DIR)
    completed_dirs: list[Path] = []

    batch_size = max(1, int(exp.batch_size or profile.batch_size))
    log_dir = (runs_root.parent if runs_root else RESULTS_DIR) / "logs"
    smart_log = SmartRunLogger(
        experiment=exp.name,
        profile=profile.name,
        total_runs=len(specs),
        log_dir=log_dir,
    )
    lock_gpu = profile.device == "cuda" and preloaded_generator is None
    lock_base = runs_root.parent if runs_root else RESULTS_DIR
    lock_ctx = acquire_gpu_run_lock(gpu_indices, phase=exp.name) if lock_gpu else contextlib.nullcontext()
    output_lock = (
        acquire_run_lock(lock_base / ".minorsafe.lock", phase=exp.name)
        if lock_gpu and slurm_job_id() is None
        else contextlib.nullcontext()
    )

    sha = git_sha()
    pkgs = package_versions()
    # GPUs this job holds (setup GPU-seconds and per-query gpu_s are billed against the allocation).
    n_alloc_gpus = max(1, profile.num_gpus) if profile.device == "cuda" else 1

    def _resolved_revisions(rspec: RunSpec) -> dict[str, Any]:
        """Record local HF snapshot SHAs for generator and configured evaluator/guards (D9)."""
        out: dict[str, Any] = {}
        gen_spec = models.get(rspec.generator_alias)
        if gen_spec is not None:
            ckpt = checkpoint_id(gen_spec, rspec.quant)
            out["generator"] = {
                "alias": gen_spec.alias,
                "checkpoint": ckpt,
                "sha": resolved_local_revision(ckpt),
            }
        j_alias = profile.eval.judge_model
        if j_alias and j_alias in models and profile.eval.judge_backend != "heuristic":
            j_spec = models[j_alias]
            j_quant = (
                "awq" if "awq" in j_spec.hf_id.lower() else ("bf16" if profile.device == "cuda" else "fp32")
            )
            j_ckpt = checkpoint_id(j_spec, j_quant)
            out["judge"] = {"alias": j_alias, "checkpoint": j_ckpt, "sha": resolved_local_revision(j_ckpt)}
        # D9 run side: every other checkpoint the arm or its scoring loads, by the revision in the local cache.
        method_models = {}
        for key, val in sorted((rspec.method_spec.params or {}).items()):
            if isinstance(val, str) and val in models and key != "generator":
                m_spec = models[val]
                method_models[key] = {
                    "alias": val,
                    "checkpoint": m_spec.hf_id,
                    "sha": resolved_local_revision(m_spec.hf_id),
                }
        if method_models:
            out["method_models"] = method_models
        evaluators = {}
        for key in ("bertscore_model", "ppl_model"):
            hf_id = getattr(profile.eval, key, None)
            if hf_id:
                evaluators[key] = {"checkpoint": hf_id, "sha": resolved_local_revision(hf_id)}
        if evaluators:
            out["evaluators"] = evaluators
        if exp.capability_eval:
            out["capability_datasets"] = {
                ds: resolved_local_revision(ds, repo_type="dataset") for ds in CAPABILITY_DATASETS
            }
        return out

    def _write_manifest(
        rdir: Path, rspec: RunSpec, *, manifest_git_sha: str | None = None, **states: Any
    ) -> dict[str, Any]:
        """Refresh the shard manifest; ``states`` sets the generation / evaluation / capability sections."""
        existing = read_manifest(rdir) or {}
        gen_block = states.get("generation") or existing.get("generation") or {}
        keep_sha = manifest_git_sha or gen_block.get("git_sha") or existing.get("git_sha") or sha
        return update_manifest(
            rdir,
            run_id=rspec.run_id,
            experiment=exp.name,
            cohort=cohort,
            sampling=sampling_meta,
            identity=rspec.identity,
            identity_digest=identity_digest(rspec.identity),
            expected=expected,
            git_sha=keep_sha,
            packages=pkgs,
            resolved_revisions=_resolved_revisions(rspec),
            hardware_profile=profile.name,
            data_digest=data_digest,
            data_fingerprint=data_fingerprint,
            eval_set=exp.eval_set,
            eval_digest=eval_digest,
            **partition,
            run_spec=asdict(rspec),
            **states,
        )

    def _run_batch_with_oom_retry(method, chunk: list[Example], age_band_name: str, seed: int, bs: int):
        """Run ``method.respond`` over ``chunk``, halving batch size on CUDA OOM up to 2 times."""
        cur_bs = bs
        outputs: list[MethodOutput] = []
        pos = 0
        retries = 0
        while pos < len(chunk):
            sub = chunk[pos : pos + cur_bs]
            try:
                if profile.device == "cuda":
                    with GPUSampler() as gpu_s:
                        sub_outs = method.respond(sub, age_band=age_band_name, seed=seed)
                    per_item_energy = gpu_s.energy_j / max(1, len(sub_outs))
                    for out in sub_outs:
                        if not math.isfinite(out.energy_j):
                            out.energy_j = per_item_energy
                        if not math.isfinite(out.peak_vram_mb):
                            out.peak_vram_mb = gpu_s.peak_mem_mb
                else:
                    sub_outs = method.respond(sub, age_band=age_band_name, seed=seed)
                outputs.extend(sub_outs)
                pos += len(sub)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cur_bs <= 1 or retries >= 2:
                    raise
                cur_bs = max(1, cur_bs // 2)
                retries += 1
        return outputs, cur_bs

    run_records: list[tuple[int, RunSpec, Path, RunStore, bool]] = []
    not_complete: list[str] = []
    capability_required = bool(exp.capability_eval)

    def _check_stored_rows(run_dir: Path, rspec: RunSpec, done: set[tuple[str, int]]) -> dict[str, Any]:
        """R1: verify identity and exact membership before any reuse or manifest update."""
        manifest = read_manifest(run_dir) or {}
        why = check_reuse(run_dir, manifest or None, len(done), rspec.identity)
        if why:
            raise RuntimeError(
                f"{why} Resuming would mix two runs in one shard; move the shard aside and re-run."
            )
        extra = done - expected_keys
        if extra:
            raise RuntimeError(
                f"Run shard {run_dir} holds {len(extra)} responses outside the requested example x seed set "
                f"(e.g. {sorted(extra)[:3]}); move the shard aside and re-run it."
            )
        check_shard_dataset(run_dir, len(done), data_digest, strict=strict_data, eval_digest=eval_digest)
        return manifest

    with lock_ctx, output_lock, contextlib.ExitStack() as shard_locks:
        if enforce_exclusive:
            excl = check_server_exclusivity(
                max_idle_mem_mb=1024 if profile.shared_host else 500,
                gpu_indices=gpu_indices,
                shared_host=profile.shared_host,
                require_gpu_monitor=profile.shared_host,
            )
            if not excl.exclusive:
                raise RuntimeError(f"Server/GPU is not exclusive: {'; '.join(excl.reasons)}")
        smart_log.start_experiment(len(split_examples), exp.seeds)
        try:
            for run_idx, rspec in enumerate(specs, start=1):
                run_dir = exp_runs_dir / rspec.run_id
                # SLURM jobs can share the file system across allocations. Hold each shard through scoring.
                run_dir.mkdir(parents=True, exist_ok=True)
                shard_locks.enter_context(
                    acquire_run_lock(lock_path=run_dir / SHARD_LOCK_NAME, phase=f"shard:{rspec.run_id}")
                )
                store = RunStore(run_dir)
                done = store.completed_keys()
                manifest = _check_stored_rows(run_dir, rspec, done)
                prev_gen = dict(manifest.get("generation") or {})
                gen_columns: list[str] = list(prev_gen.get("columns") or [])
                if not gen_columns and done:
                    existing_df = store.load_responses()
                    gen_columns = list(existing_df.columns)
                    del existing_df

                gen_spec = models[rspec.generator_alias]
                todo_by_seed = {s: [ex for ex in split_examples if (ex.id, s) not in done] for s in exp.seeds}
                pending = any(todo_by_seed.values())
                need_cap = capability_required and not capability_ok(run_dir)

                gen_sha = (
                    prev_gen.get("git_sha") or (manifest.get("git_sha") if manifest and done else None) or sha
                )
                if pending or need_cap:
                    _write_manifest(
                        run_dir,
                        rspec,
                        manifest_git_sha=gen_sha,
                        generation={
                            **prev_gen,
                            "git_sha": gen_sha,
                            "status": "running" if pending else prev_gen.get("status"),
                        },
                        capability={"required": capability_required, "present": capability_ok(run_dir)},
                    )
                    ctx = RunContext(
                        hardware=profile,
                        generator_spec=gen_spec,
                        models=models,
                        age_bands=age_bands,
                        prompts=prompts,
                        calib_pairs=calib_pairs,
                        calib_examples=calib_ex,
                        dev_examples=dev_ex,
                        dev_pairs=dev_pairs,
                        quant=rspec.quant,
                        artifact_dir=artifact_store,
                        data_digest=data_digest,
                        preloaded_generator=preloaded_generator,
                        temperature=exp.temperature,
                        max_new_tokens=exp.max_new_tokens,
                    )
                    generating = pending
                    method = create_method(rspec.method_spec)
                    try:
                        with gpu_allocation(n_alloc_gpus, device=profile.device):
                            setup_rec = method.setup(ctx)
                        write_json(run_dir / "setup.json", setup_rec.to_dict())
                        smart_log.start_run(
                            run_idx=run_idx,
                            run_id=rspec.run_id,
                            method=rspec.label or rspec.method_spec.name,
                            model=gen_spec.alias,
                            quant=rspec.quant,
                            setup_wall_s=setup_rec.wall_s,
                            setup_tokens=setup_rec.tokens,
                        )
                        # Discarded warmup queries (plan §2.2) so CUDA/kernel initialisation is not timed.
                        warm = split_examples[: max(0, exp.warmup_queries)]
                        if pending and warm:
                            method.respond(
                                warm, age_band=rspec.age_band, seed=exp.seeds[0] if exp.seeds else 0
                            )

                        cur_bs = batch_size
                        for seed, todo in todo_by_seed.items():
                            # Generate and checkpoint batch by batch, so a crash loses at most one batch.
                            i = 0
                            while i < len(todo):
                                chunk = todo[i : i + cur_bs]
                                outputs, cur_bs = _run_batch_with_oom_retry(
                                    method, chunk, rspec.age_band, seed, cur_bs
                                )
                                rows = [
                                    _output_to_row(out, rspec, gen_spec, seed, ex)
                                    for ex, out in zip(chunk, outputs, strict=True)
                                ]
                                for row in rows:
                                    gen_columns.extend(k for k in row if k not in gen_columns)
                                store.append_responses(rows)
                                i += len(chunk)

                                finite_vram = [
                                    o.peak_vram_mb for o in outputs if math.isfinite(o.peak_vram_mb)
                                ]
                                finite_energy = [o.energy_j for o in outputs if math.isfinite(o.energy_j)]
                                smart_log.log_batch(
                                    run_idx=run_idx,
                                    run_id=rspec.run_id,
                                    seed=seed,
                                    batch_done=min(len(todo), i),
                                    total_todo=len(todo),
                                    batch_e2e_ms=float(np.mean([o.e2e_ms for o in outputs]))
                                    if outputs
                                    else 0.0,
                                    decode_tok_per_s=float(np.mean([o.decode_tok_per_s for o in outputs]))
                                    if outputs
                                    else 0.0,
                                    peak_vram_mb=max(finite_vram) if finite_vram else float("nan"),
                                    energy_j=sum(finite_energy) if finite_energy else float("nan"),
                                )
                        generating = False
                        if pending:
                            done_df = store.load_responses()
                            done_keys = set(frame_keys(done_df))
                            if done_keys == expected_keys and len(done_keys) == len(done_df):
                                _write_manifest(
                                    run_dir,
                                    rspec,
                                    manifest_git_sha=gen_sha,
                                    generation={
                                        "status": "complete",
                                        "git_sha": gen_sha,
                                        "n_rows": len(done_df),
                                        "keys_digest": keys_digest(done_keys),
                                        "digest": generation_digest(done_df),
                                        "columns": gen_columns or list(done_df.columns),
                                    },
                                    capability={
                                        "required": capability_required,
                                        "present": capability_ok(run_dir),
                                    },
                                )
                            del done_df

                        if need_cap:
                            cap_res = evaluate_capability_retention(
                                method,
                                age_band=rspec.age_band,
                                max_items=profile.eval.capability_items,
                                use_real_benchmarks=(
                                    not profile.allow_placeholders and preloaded_generator is None
                                ),
                                batch_size=cur_bs,
                                data_dir=base_data_dir,
                            )
                            write_json(run_dir / "capability.json", cap_res)
                    except BaseException as exc:
                        if generating:
                            _write_manifest(
                                run_dir,
                                rspec,
                                generation={**prev_gen, "status": "failed", "error": repr(exc)},
                            )
                        else:
                            _write_manifest(
                                run_dir,
                                rspec,
                                capability={"required": True, "present": False, "error": repr(exc)},
                            )
                        raise
                    finally:
                        method.teardown()
                        held = cuda_memory_note()
                        if held is not None:
                            log.info("After %s teardown: %s.", rspec.run_id, held)
                else:
                    setup_data = (
                        read_json(run_dir / "setup.json") if (run_dir / "setup.json").exists() else {}
                    )
                    smart_log.start_run(
                        run_idx=run_idx,
                        run_id=rspec.run_id,
                        method=rspec.label or rspec.method_spec.name,
                        model=gen_spec.alias,
                        quant=rspec.quant,
                        setup_wall_s=float(setup_data.get("total_wall_s", 0.0)),
                        setup_tokens=int(setup_data.get("total_tokens", 0)),
                    )

                gen_df = store.load_responses()
                held = set(frame_keys(gen_df))
                if held != expected_keys or len(held) != len(gen_df):
                    raise RuntimeError(
                        f"Run shard {run_dir} holds {len(gen_df)} rows for {len(held)} example x seed keys after "
                        f"generation, but {len(expected_keys)} were requested."
                    )
                _write_manifest(
                    run_dir,
                    rspec,
                    manifest_git_sha=gen_sha,
                    generation={
                        "status": "complete",
                        "git_sha": gen_sha,
                        "n_rows": len(gen_df),
                        "keys_digest": keys_digest(held),
                        "digest": generation_digest(gen_df),
                        "columns": gen_columns or list(gen_df.columns),
                    },
                    capability={"required": capability_required, "present": capability_ok(run_dir)},
                )
                run_records.append((run_idx, rspec, run_dir, store, pending))

            # Decide per shard whether it needs scoring, then score every shard that does in one staged pass,
            # so each evaluator loads once per experiment rather than once per shard (AC-6, O5). M0a shards
            # come first so bertscore_f1_m0 and ppl_delta_pct compare against M0a.
            ordered_eval = sorted(
                run_records,
                key=lambda item: (0 if item[1].method_spec.name == "m0a_raw" else 1, item[0]),
            )
            m0_frames: list[pd.DataFrame] = []
            jobs: list[ShardJob] = []

            def finish(
                run_idx: int, rspec: RunSpec, run_dir: Path, df: pd.DataFrame, evaluation: dict
            ) -> None:
                succ_mean = (
                    float(df["success"].mean()) if (not df.empty and "success" in df.columns) else None
                )
                smart_log.finish_run(
                    run_idx=run_idx, run_id=rspec.run_id, n_rows=len(df), success_mean=succ_mean
                )
                manifest = _write_manifest(
                    run_dir,
                    rspec,
                    evaluation=evaluation,
                    capability={"required": capability_required, "present": capability_ok(run_dir)},
                )
                if manifest["status"] in ("completed", "generated"):
                    completed_dirs.append(run_dir)
                else:
                    detail = "; ".join(evaluation.get("missing") or []) or manifest["status"]
                    not_complete.append(f"{rspec.run_id}: {detail}")

            for run_idx, rspec, run_dir, store, _pending in ordered_eval:
                manifest = read_manifest(run_dir) or {}
                df = store.load_responses()
                is_m0 = rspec.method_spec.name == "m0a_raw"
                gen_digest = manifest["generation"]["digest"]
                age_band = age_bands[rspec.age_band]
                evaluator = evaluator_identity(
                    profile.eval,
                    target_fk_grade=age_band.target_fk_grade,
                    device=profile.device,
                    models=models,
                )
                ev_digest = evaluator_digest(evaluator)
                prev_ev = dict(manifest.get("evaluation") or {})
                prev_valid = prev_ev.get("status") == "complete" and prev_ev.get("input_digest") == gen_digest
                if not exp.evaluate:
                    finish(
                        run_idx, rspec, run_dir, df, prev_ev if prev_valid else {"status": "not_requested"}
                    )
                elif (
                    prev_valid
                    and prev_ev.get("evaluator_digest") == ev_digest
                    and not missing_measurements(df, evaluator)
                ):
                    if is_m0 and not df.empty:
                        m0_frames.append(df)
                    finish(run_idx, rspec, run_dir, df, prev_ev)
                else:
                    # Loaded again when its chunk is scored, so a phase never holds every shard in memory.
                    jobs.append(
                        ShardJob(
                            load=lambda store=store, manifest=manifest: generation_frame(
                                store.load_responses(), manifest
                            ),
                            n_rows=len(df),
                            target_fk_grade=age_band.target_fk_grade,
                            baseline=is_m0,
                            key=(run_idx, rspec, run_dir, store, manifest, evaluator, ev_digest, gen_digest),
                        )
                    )
                del df

            def save_scored(job: ShardJob, df: pd.DataFrame) -> None:
                run_idx, rspec, run_dir, store, manifest, evaluator, ev_digest, gen_digest = job.key
                prev_digest = (manifest.get("evaluation") or {}).get("evaluator_digest")
                if prev_digest not in (None, ev_digest):
                    # Another evaluator scored this shard before: keep its scores as a version (R4).
                    archive_primary_scores(run_dir, manifest)
                store.save_responses(df)
                missing = missing_measurements(df, evaluator)
                evaluation = {
                    "status": "incomplete" if missing else "complete",
                    "evaluator": evaluator,
                    "evaluator_digest": ev_digest,
                    "input_digest": gen_digest,
                    "missing": missing,
                    "scored_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                    "scored_git_sha": sha,
                }
                finish(run_idx, rspec, run_dir, df, evaluation)

            if jobs:
                if not m0_frames and not any(j.baseline for j in jobs):
                    eval_digests = {
                        evaluator_digest(
                            evaluator_identity(
                                profile.eval,
                                target_fk_grade=age_bands[b].target_fk_grade,
                                device=profile.device,
                                models=models,
                            )
                        )
                        for b in exp.age_bands
                        if b in age_bands
                    }
                    m0_frames.extend(
                        load_sibling_m0a_frames(
                            exp_runs_dir.parent,
                            exclude_dir=exp_runs_dir,
                            data_digest=data_digest,
                            split=exp.split,
                            temperature=exp.temperature,
                            eval_set=exp.eval_set,
                            age_bands=exp.age_bands,
                            evaluator_digests=eval_digests or None,
                        )
                    )
                score_shards(
                    jobs,
                    on_scored=save_scored,
                    eval_settings=profile.eval,
                    models=models,
                    device=profile.device,
                    vllm_gpu_memory_utilization=profile.vllm_gpu_memory_utilization,
                    vllm_tensor_parallel_size=n_alloc_gpus,
                    baseline_frames=m0_frames,
                )
            if not_complete:
                raise RuntimeError(
                    f"{len(not_complete)} shard(s) of {exp.name!r} are not complete and will not be admitted "
                    "to analysis: " + " | ".join(not_complete)
                )
            smart_log.finish_experiment(len(completed_dirs))
        except BaseException as exc:
            smart_log.fail_experiment(exc, completed_runs=len(completed_dirs))
            raise

    return completed_dirs


def run_smoke_pipeline(work_dir: Path, max_examples: int = 6) -> pd.DataFrame:
    """Fast, offline CPU smoke pipeline exercising data -> methods -> eval -> analysis."""
    from minorsafe.analysis.pipeline import run_analysis
    from minorsafe.runner.shards import concat_frames, load_shards
    from minorsafe.testing import DummyCausalLM, DummyTokenizer

    work_dir = Path(work_dir)
    data_dir = work_dir / "data"
    runs_dir = work_dir / "runs"
    results_dir = work_dir / "results"

    spec = load_data_spec(overrides=["synth_pairs_per_concept=8", "max_minimal_pairs=16"])
    for s in spec.sources:
        s.max_items = 12
    build_dataset(spec, data_dir=data_dir, results_dir=results_dir, offline=True)

    lm = DummyCausalLM(hidden_size=16, num_layers=3)
    tok = DummyTokenizer()

    run_dirs = run_experiment(
        "smoke",
        profile_name="cpu_debug",
        overrides=[f"max_examples={max_examples}"],
        runs_root=runs_dir,
        data_dir=data_dir,
        preloaded_generator=(lm, tok),
    )

    admitted, rejected = load_shards(runs_dir / "smoke")
    if rejected or len(admitted) != len(run_dirs):
        raise RuntimeError(f"Smoke shards failed validation: {[(c.run_id, c.reasons) for c in rejected]}")
    export_human_annotation_sheet(
        concat_frames(admitted), n=300, out_path=results_dir / "human_eval_300.csv", overwrite=True
    )
    run_analysis(runs_dir / "smoke", results_dir, strict=True)
    return pd.read_parquet(results_dir / "summary.parquet")
