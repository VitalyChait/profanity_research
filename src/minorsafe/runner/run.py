"""Experiment runner and end-to-end CPU smoke pipeline."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
from dataclasses import asdict
from datetime import datetime, timezone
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
from minorsafe.eval.capability import evaluate_capability_retention
from minorsafe.eval.evaluate import evaluate_responses_df
from minorsafe.eval.judge import export_human_annotation_sheet
from minorsafe.hardware import acquire_run_lock, check_server_exclusivity, visible_gpu_indices
from minorsafe.methods.base import MethodOutput, RunContext, create_method
from minorsafe.methods.budget import calibration_order
from minorsafe.runner.grid import RunSpec, expand_experiment_grid, verify_split_guardrail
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

    enforce_exclusive = (
        profile.device == "cuda" and require_exclusive and os.environ.get("MINORSAFE_ALLOW_BUSY", "0") != "1"
    )
    if enforce_exclusive:
        excl = check_server_exclusivity(
            max_idle_mem_mb=1024 if profile.shared_host else 500,
            gpu_indices=visible_gpu_indices(profile.cuda_visible_devices),
            shared_host=profile.shared_host,
        )
        if not excl.exclusive:
            raise RuntimeError(f"Server/GPU is not exclusive: {'; '.join(excl.reasons)}")

    age_bands = load_age_bands()
    prompts = load_prompts()

    base_data_dir = Path(data_dir) if data_dir else DATA_DIR
    proc_dir = base_data_dir / "processed"
    # Production runs (GPU, canonical results dir) refuse missing/stale/offline-built data instead of
    # silently building or reusing it.
    strict_data = profile.device == "cuda" and runs_root is None
    data_status = ensure_dataset(base_data_dir, strict=strict_data, results_dir=RESULTS_DIR)
    data_digest = data_status.data_digest
    data_fingerprint = (data_status.meta or {}).get("fingerprint")

    all_examples = load_examples(proc_dir / "examples.parquet")
    all_pairs = load_pairs(proc_dir / "pairs.parquet")

    if exp.eval_set == "multiturn_drift":
        eval_pool = build_multiturn_drift_dialogues()
        eval_digest: str | None = stable_hash([e.model_dump(mode="json") for e in eval_pool], 16)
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
    if exp.max_examples:
        split_examples = _stratified_subsample(split_examples, exp.max_examples)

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

    specs = expand_experiment_grid(exp, profile, models)
    exp_runs_dir = (runs_root or (RESULTS_DIR / "runs")) / exp.name
    completed_dirs: list[Path] = []

    batch_size = max(1, int(exp.batch_size or profile.batch_size))
    log_dir = (runs_root.parent if runs_root else RESULTS_DIR) / "logs"
    smart_log = SmartRunLogger(
        experiment=exp.name,
        profile=profile.name,
        total_runs=len(specs),
        log_dir=log_dir,
    )
    smart_log.start_experiment(len(split_examples), exp.seeds)

    lock_ctx = (
        acquire_run_lock(phase=exp.name)
        if profile.device == "cuda" and runs_root is None
        else contextlib.nullcontext()
    )

    sha = git_sha()
    pkgs = package_versions()
    # GPUs this job holds (setup GPU-seconds and per-query gpu_s are billed against the allocation).
    n_alloc_gpus = max(1, profile.num_gpus) if profile.device == "cuda" else 1

    def _write_manifest(rdir: Path, rspec: RunSpec, status: str) -> None:
        write_json(
            rdir / "manifest.json",
            {
                "run_id": rspec.run_id,
                "experiment": exp.name,
                "git_sha": sha,
                "packages": pkgs,
                "hardware_profile": profile.name,
                "data_digest": data_digest,
                "data_fingerprint": data_fingerprint,
                "eval_set": exp.eval_set,
                "eval_digest": eval_digest,
                **partition,
                "run_spec": asdict(rspec),
                "status": status,
                "updated_at": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
            },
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

    try:
        with lock_ctx:
            for run_idx, rspec in enumerate(specs, start=1):
                run_dir = exp_runs_dir / rspec.run_id
                store = RunStore(run_dir)
                done = store.completed_keys()

                gen_spec = models[rspec.generator_alias]
                todo_by_seed = {s: [ex for ex in split_examples if (ex.id, s) not in done] for s in exp.seeds}
                pending = any(todo_by_seed.values())
                need_cap = bool(exp.capability_eval and not (run_dir / "capability.json").exists())

                if pending or need_cap:
                    check_shard_dataset(
                        run_dir, len(done), data_digest, strict=strict_data, eval_digest=eval_digest
                    )
                    _write_manifest(run_dir, rspec, "running")
                    ctx = RunContext(
                        hardware=profile,
                        generator_spec=gen_spec,
                        models=models,
                        age_bands=age_bands,
                        prompts=prompts,
                        calib_pairs=calib_pairs,
                        calib_examples=calib_ex,
                        dev_examples=dev_ex,
                        quant=rspec.quant,
                        artifact_dir=exp_runs_dir / "_artifacts",
                        preloaded_generator=preloaded_generator,
                        temperature=exp.temperature,
                        max_new_tokens=exp.max_new_tokens,
                    )
                    method = create_method(rspec.method_spec)
                    with gpu_allocation(n_alloc_gpus):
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

                    try:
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
                    except BaseException:
                        _write_manifest(run_dir, rspec, "failed")
                        raise
                    finally:
                        method.teardown()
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

                run_records.append((run_idx, rspec, run_dir, store, pending))

            # Evaluate M0a baseline shards first so bertscore_f1_m0 and ppl_delta_pct compare against M0a.
            ordered_eval = sorted(
                run_records,
                key=lambda item: (0 if item[1].method_spec.name == "m0a_raw" else 1, item[0]),
            )
            m0_dfs: list[pd.DataFrame] = []
            for run_idx, rspec, run_dir, store, pending in ordered_eval:
                df = store.load_responses()
                age_band = age_bands[rspec.age_band]
                needs_eval = "success" not in df.columns or bool(df["success"].isna().any())
                if exp.evaluate and not df.empty and (pending or needs_eval):
                    baseline_m0_df = pd.concat(m0_dfs, ignore_index=True) if m0_dfs else None
                    df = evaluate_responses_df(
                        df,
                        eval_settings=profile.eval,
                        target_fk_grade=age_band.target_fk_grade,
                        models=models,
                        device=profile.device,
                        vllm_gpu_memory_utilization=profile.vllm_gpu_memory_utilization,
                        vllm_tensor_parallel_size=n_alloc_gpus,
                        baseline_m0_df=baseline_m0_df,
                    )
                    store.save_responses(df)

                if rspec.method_spec.name == "m0a_raw" and not df.empty:
                    m0_dfs.append(df)

                succ_mean = (
                    float(df["success"].mean()) if (not df.empty and "success" in df.columns) else None
                )
                smart_log.finish_run(
                    run_idx=run_idx, run_id=rspec.run_id, n_rows=len(df), success_mean=succ_mean
                )
                _write_manifest(run_dir, rspec, "completed")
                completed_dirs.append(run_dir)
    except BaseException as exc:
        smart_log.fail_experiment(exc, completed_runs=len(completed_dirs))
        raise

    smart_log.finish_experiment(len(completed_dirs))
    return completed_dirs


def run_smoke_pipeline(work_dir: Path, max_examples: int = 6) -> pd.DataFrame:
    """Fast, offline CPU smoke pipeline exercising data -> methods -> eval -> analysis."""
    from minorsafe.analysis.aggregate import aggregate_experiment_results
    from minorsafe.analysis.plots import generate_all_figures
    from minorsafe.analysis.report import generate_executive_report
    from minorsafe.analysis.tables import generate_all_tables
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

    all_dfs = [
        pd.read_parquet(d / "responses.parquet") for d in run_dirs if (d / "responses.parquet").exists()
    ]
    combined_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    export_human_annotation_sheet(combined_df, n=150, out_path=results_dir / "human_eval_150.csv")

    summary_df = aggregate_experiment_results(runs_dir / "smoke", results_dir)
    generate_all_figures(summary_df, results_dir / "figures")
    generate_all_tables(summary_df, results_dir / "tables", responses_df=combined_df)
    generate_executive_report(summary_df, results_dir, responses_df=combined_df)
    return summary_df
