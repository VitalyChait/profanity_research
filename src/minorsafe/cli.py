"""Typer CLI entry point for MinorSafe (minorsafe)."""

from __future__ import annotations

import contextlib
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import typer

from minorsafe.analysis.pipeline import EmptyStudyError, run_analysis
from minorsafe.config import load_age_bands, load_data_spec, load_hardware
from minorsafe.data.build import build_dataset, check_dataset
from minorsafe.eval.judge import (
    compute_human_agreement,
    crosscheck_judge_sample,
    export_human_annotation_sheet,
)
from minorsafe.eval.staged import ShardJob, score_shards
from minorsafe.hardware import (
    ensure_jit_toolchain,
    gpu_phase,
    gpu_summary,
    resolve_profile_name,
    run_preflight_checks,
)
from minorsafe.runner.run import SHARD_LOCK_NAME, run_experiment, run_smoke_pipeline
from minorsafe.runner.shards import (
    PRIMARY,
    RESPONSES,
    archive_primary_scores,
    check_shard,
    concat_frames,
    evaluator_digest,
    evaluator_identity,
    generation_frame,
    load_shards,
    load_sibling_m0a_frames,
    missing_measurements,
    read_manifest,
    shard_dirs,
    update_manifest,
    write_score_version,
)
from minorsafe.runner.store import atomic_write_parquet
from minorsafe.utils import DATA_DIR, RESULTS_DIR, git_sha, read_json, write_json

app = typer.Typer(
    name="minorsafe",
    help="Cost-Effective Age-Appropriate LLM Response Generation & Safety Steering for Minors (12-18).",
    no_args_is_help=True,
)
judge_app = typer.Typer(
    help="LLM Judge evaluation and 150-response human annotation tools.", no_args_is_help=True
)
data_app = typer.Typer(help="Dataset construction and data card.", no_args_is_help=True)
app.add_typer(judge_app, name="judge")
app.add_typer(data_app, name="data")

# One shared option definition so every command accepts the same flags (plan §0.2 uses --hardware).
_HW_HELP = "Hardware profile name in configs/hardware/, or 'auto' to detect from nvidia-smi."


def _hardware_option(default: str = "auto"):
    return typer.Option(default, "--hardware", "--profile", "-p", help=_HW_HELP)


def _load_all_responses(runs_dir: Path, scores: str = PRIMARY) -> pd.DataFrame:
    """Rows of every admitted shard (R5); rejected shards are logged with their reasons and left out."""
    admitted, _rejected = load_shards(Path(runs_dir), scores=scores)
    return concat_frames(admitted)


@app.command("info")
def cmd_info(hardware: str = _hardware_option()) -> None:
    """Print the resolved hardware profile and detected GPUs."""
    hw = load_hardware(resolve_profile_name(hardware))
    typer.echo(f"Hardware Profile: {hw.name} ({hw.device}); allow_placeholders={hw.allow_placeholders}")
    typer.echo(f"Detected Hardware: {gpu_summary()}")


@app.command("preflight")
def cmd_preflight(
    hardware: str = _hardware_option(),
    allow_busy: bool = typer.Option(
        False, "--allow-busy", help="Do not fail if another user or GPU process is active."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON preflight report."),
    data_only: bool = typer.Option(
        False, "--data-only", help="Count only the data build's models (teacher, judge) as downloads."
    ),
) -> None:
    """Run initial hardware, CUDA, server exclusivity, secret safety, disk, and HF auth checks."""
    rep = run_preflight_checks(
        profile_name=hardware, require_exclusive=not allow_busy, scope="data" if data_only else "all"
    )
    if as_json:
        typer.echo(json.dumps(rep, indent=2))
        raise typer.Exit(0 if rep["ok"] else 1)

    typer.echo(
        f"[PASS] Profile: {rep['profile']} (device={rep['device']}, "
        f"allow_placeholders={rep['allow_placeholders']})"
    )
    cuda = rep["cuda"]
    gpus = rep["gpus"]
    typer.echo(
        f"[{'PASS' if (rep['device'] == 'cpu' or cuda['available']) else 'FAIL'}] "
        f"CUDA: available={cuda['available']} gpus={len(gpus)} bf16={cuda['bf16_supported']}"
    )
    for g in gpus:
        typer.echo(
            f"       GPU {g['index']}: {g['name']} | mem={g['memory_used_mb']}/{g['memory_total_mb']}MB "
            f"| util={g['utilization_pct']}% | temp={g['temperature_c']}C"
        )
    excl = rep["exclusivity"]
    excl_tag = "PASS" if excl["exclusive"] else ("WARN" if allow_busy else "FAIL")
    typer.echo(
        f"[{excl_tag}] Exclusivity: exclusive={excl['exclusive']} "
        f"(gpu_procs={len(excl['gpu_processes'])}, other_users={excl['other_logged_in_users']})"
    )
    cred = rep["credential_safety"]
    typer.echo(
        f"[{'PASS' if cred['ok'] else 'FAIL'}] Secrets: .remote.env exists={cred['env_exists']} "
        f"gitignored={cred['gitignored']} tracked={cred['tracked']} mode={cred['mode_octal']}"
    )
    disk = rep["disk"]
    for vol in disk.get("volumes", []):
        tag = "PASS" if vol["free_gb"] >= vol["need_gb"] else "FAIL"
        typer.echo(
            f"[{tag}] Disk: {vol['free_gb']}GB free, {vol['need_gb']}GB needed on the mount of "
            + ", ".join(f"{k}={v}" for k, v in vol["paths"].items())
        )
    if disk.get("to_download"):
        typer.echo(
            f"[INFO] Not yet cached (~{disk['estimated_downloads_gb']} GB): {', '.join(disk['to_download'])}"
        )
    hf = rep["hf_auth"]
    hf_tag = "PASS" if (hf["token_present"] or not hf["gated_models"]) else "WARN"
    typer.echo(
        f"[{hf_tag}] HF Auth: token_present={hf['token_present']} gated_models={len(hf['gated_models'])}"
    )
    for w in rep["warnings"]:
        typer.echo(f"[WARN] {w}")
    for e in rep["errors"]:
        typer.echo(f"[FAIL] {e}", err=True)

    if rep["ok"]:
        typer.echo("Preflight PASSED.")
        raise typer.Exit(0)
    typer.echo(f"Preflight FAILED ({len(rep['errors'])} error(s)).", err=True)
    raise typer.Exit(1)


@data_app.command("build")
def cmd_data_build(
    hardware: str = _hardware_option(),
    override: list[str] = typer.Option(None, "--override", "-o"),
    teacher: str | None = typer.Option(
        None, "--teacher", help="Override synthetic data teacher alias in models.yaml."
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Use only the built-in seed corpus (no HF downloads)."
    ),
) -> None:
    """Build evaluation examples, contrastive pairs, obfuscated variants, and results/data_card.md."""
    spec = load_data_spec(overrides=override)
    profile = "cpu_debug" if offline else resolve_profile_name(hardware)
    if not offline:
        ensure_jit_toolchain()  # the vLLM teacher compiles kernels with ninja and nvcc on the GB10 (item 22)
    with _gpu_job_lock(profile, "data_build"):
        examples, pairs, card_path = build_dataset(
            spec,
            data_dir=DATA_DIR,
            results_dir=RESULTS_DIR,
            offline=offline,
            hardware_profile=None if offline else profile,
            teacher_override=teacher,
            overrides=list(override or []),
        )
    typer.echo(f"Built {len(examples)} examples and {len(pairs)} pairs. Data card: {card_path}")


def _gpu_job_lock(hardware: str | None, phase: str):
    """Use the same scoped GPU reservation for auxiliary GPU commands."""
    return gpu_phase(load_hardware(resolve_profile_name(hardware)), phase)


# Exit code for "data/processed must be rebuilt" (distinct from 1 = the command itself failed).
DATA_REBUILD_EXIT = 3


@data_app.command("status")
def cmd_data_status(
    hardware: str = _hardware_option(),
    offline: bool = typer.Option(False, "--offline", help="Expect an offline (seed-corpus) build."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Check whether data/processed is what `data build` would produce now.

    Exit 0 = current; exit 3 = missing, unrecorded (built before provenance was recorded) or stale
    (data-building code, data spec, synth prompts, teacher or pair filter changed since the build).
    """
    status = check_dataset(DATA_DIR, offline=offline, hardware_profile=None if offline else hardware)
    typer.echo(json.dumps(status.to_dict(), indent=2) if as_json else status.describe())
    raise typer.Exit(0 if status.fresh else DATA_REBUILD_EXIT)


@data_app.command("report")
def cmd_data_report() -> None:
    """Print results/data_card.md."""
    card = RESULTS_DIR / "data_card.md"
    if not card.exists():
        typer.echo(f"No data card at {card}; run `minorsafe data build` first.", err=True)
        raise typer.Exit(1)
    typer.echo(card.read_text(encoding="utf-8"))


@app.command("run")
def cmd_run(
    experiment: str = typer.Option(..., "--experiment", "-e"),
    hardware: str = _hardware_option(),
    override: list[str] = typer.Option(None, "--override", "-o"),
    final: bool = typer.Option(
        False, "--final", help="Required guardrail flag when running on 'test' split."
    ),
) -> None:
    """Execute an experiment grid with atomic Parquet checkpointing."""
    profile = resolve_profile_name(hardware)
    dirs = run_experiment(experiment_name=experiment, profile_name=profile, overrides=override, final=final)
    typer.echo(f"Completed {len(dirs)} run shards for experiment '{experiment}' on profile '{profile}'.")


@app.command("eval")
def cmd_eval(
    experiment: str = typer.Option(..., "--experiment", "-e"),
    hardware: str = _hardware_option(),
    runs_dir: Path = typer.Option(RESULTS_DIR / "runs", "--runs", "--runs-dir"),
    promote: bool = typer.Option(
        False,
        "--promote",
        help="Make these scores primary; the previous primary scores are kept as a version.",
    ),
    rescore: bool = typer.Option(False, "--rescore", help="Score again even if this evaluator already did."),
    judge_rubric: str | None = typer.Option(
        None,
        "--judge-rubric",
        help="prompts.yaml rubric for the judge. Default: the rubric of the shards' primary scores "
        "(v4 roots: judge_rubric_age15), never silently the profile's default.",
    ),
    judge_model: str | None = typer.Option(
        None,
        "--judge-model",
        help="models.yaml alias of the judge, instead of the profile's (e.g. phi4_14b): a secondary judge "
        "scores the whole grid as its own score version.",
    ),
) -> None:
    """Score saved run shards with this profile's evaluator, as a separate score version (R4).

    Generations are never changed. A shard never scored gets primary scores. A shard whose primary scores
    came from another evaluator keeps them; the new scores go to scores/<evaluator_digest>.parquet, which
    `analyze --scores <digest>` selects. --promote makes the new scores primary instead.
    """
    from minorsafe.config import load_models
    from minorsafe.hardware import acquire_run_lock, slurm_job_id

    hw = load_hardware(resolve_profile_name(hardware))
    models = load_models()
    bands = load_age_bands()

    def _is_m0(chk) -> bool:
        return (chk.manifest or {}).get("identity", {}).get("method") == "m0a_raw"

    m0_frames: list[pd.DataFrame] = []
    jobs: list[ShardJob] = []

    def record(chk, eval_df: pd.DataFrame, evaluator: dict, digest: str, scored_now: bool) -> None:
        manifest = chk.manifest or {}
        gen_digest = manifest["generation"]["digest"]
        prim_digest = (manifest.get("evaluation") or {}).get("evaluator_digest")
        missing = missing_measurements(eval_df, evaluator)
        if promote or prim_digest is None or prim_digest == digest:
            if scored_now or eval_df is not chk.df or prim_digest != digest:
                if prim_digest not in (None, digest):
                    archive_primary_scores(chk.run_dir, manifest)
                if scored_now or eval_df is not chk.df:
                    atomic_write_parquet(chk.run_dir / RESPONSES, eval_df)
                update_manifest(
                    chk.run_dir,
                    evaluation={
                        "status": "incomplete" if missing else "complete",
                        "evaluator": evaluator,
                        "evaluator_digest": digest,
                        "input_digest": gen_digest,
                        "missing": missing,
                        "scored_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                        "scored_by": "eval",
                        "scored_git_sha": git_sha(),
                    },
                )
            where = "primary scores"
        else:
            if scored_now:
                write_score_version(chk.run_dir, eval_df, evaluator=evaluator, input_digest=gen_digest)
            where = f"score version {digest} (primary scores from {prim_digest} kept)"
        state = "scored" if scored_now else "already scored"
        gaps = f"; MISSING {', '.join(missing)}" if missing else ""
        typer.echo(f"{chk.run_dir.name}: {state} as {where} ({len(eval_df)} rows{gaps})")

    with contextlib.ExitStack() as locks:
        phase = f"eval:{experiment}"
        locks.enter_context(gpu_phase(hw, phase))
        if hw.device == "cuda":
            if slurm_job_id() is None:
                locks.enter_context(acquire_run_lock(runs_dir.parent / ".minorsafe.lock", phase=phase))

        usable = []
        for directory in shard_dirs(runs_dir / experiment):
            locks.enter_context(acquire_run_lock(directory / SHARD_LOCK_NAME, phase=f"eval:{directory.name}"))
            chk = check_shard(directory, require_scores=False)
            if chk.ok and chk.df is not None:
                usable.append(chk)
            else:
                typer.echo(f"Skipped {chk.run_dir}: {'; '.join(chk.reasons)}", err=True)
        if not usable:
            typer.echo(f"No complete generations to score under {runs_dir / experiment}.", err=True)
            raise typer.Exit(1)
        from minorsafe.runner.shards import rescore_rubric, rescore_settings

        try:
            rubric = rescore_rubric((c.manifest or {} for c in usable), judge_rubric)
            hw = hw.model_copy(update={"eval": rescore_settings(hw.eval, rubric, judge_model, models)})
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(f"Judge: {hw.eval.judge_model}; rubric: {rubric}")

        # Score M0a first so every shard gets baselines from the same evaluator (AC-6, O5).
        ordered = sorted(usable, key=lambda c: (0 if _is_m0(c) else 1, str(c.run_dir)))
        for chk in ordered:
            manifest = chk.manifest or {}
            band = bands[str(manifest.get("run_spec", {}).get("age_band", "teen_12_18"))]
            evaluator = evaluator_identity(
                hw.eval, target_fk_grade=band.target_fk_grade, device=hw.device, models=models
            )
            digest = evaluator_digest(evaluator)
            prim = manifest.get("evaluation") or {}
            existing = None
            if (
                prim.get("evaluator_digest") == digest
                and prim.get("status") == "complete"
                and prim.get("input_digest") == manifest["generation"]["digest"]
            ):
                existing = chk.df
            else:
                version = check_shard(chk.run_dir, scores=digest)
                existing = version.df if version.ok else None
            if existing is not None and not rescore:
                if _is_m0(chk) and not existing.empty:
                    m0_frames.append(existing)
                record(chk, existing, evaluator, digest, scored_now=False)
            else:
                jobs.append(
                    ShardJob.of(
                        generation_frame(chk.df, manifest),
                        target_fk_grade=band.target_fk_grade,
                        baseline=_is_m0(chk),
                        key=(chk, evaluator, digest),
                    )
                )
        if jobs:
            if not m0_frames and not any(j.baseline for j in jobs):
                ref_m = usable[0].manifest or {}
                ref_ident = ref_m.get("identity") or {}
                ref_digests = {j.key[2] for j in jobs}
                ref_bands = {
                    str((c.manifest or {}).get("identity", {}).get("age_band"))
                    for c in usable
                    if (c.manifest or {}).get("identity", {}).get("age_band")
                }
                m0_frames.extend(
                    load_sibling_m0a_frames(
                        runs_dir,
                        exclude_dir=runs_dir / experiment,
                        data_digest=ref_m.get("data_digest"),
                        split=ref_ident.get("split"),
                        temperature=ref_ident.get("temperature"),
                        eval_set=ref_ident.get("eval_set", ref_m.get("eval_set")),
                        age_bands=ref_bands or None,
                        evaluator_digests=ref_digests,
                    )
                )

            def save(job: ShardJob, eval_df: pd.DataFrame) -> None:
                chk, evaluator, digest = job.key
                record(chk, eval_df, evaluator, digest, scored_now=True)

            score_shards(
                jobs,
                on_scored=save,
                eval_settings=hw.eval,
                models=models,
                device=hw.device,
                vllm_gpu_memory_utilization=hw.vllm_gpu_memory_utilization,
                vllm_tensor_parallel_size=max(1, hw.num_gpus) if hw.device == "cuda" else 1,
                baseline_frames=m0_frames,
            )


@judge_app.command("export-human")
def cmd_judge_export(
    n: int = typer.Option(
        300, "--n", help="Human annotation sample size (Decision 6, raised from 150 to 300)."
    ),
    runs_dir: Path = typer.Option(RESULTS_DIR / "runs", "--runs", "--runs-dir"),
    out: Path = typer.Option(RESULTS_DIR / "human_eval_300.csv", "--out"),
    overwrite: bool = typer.Option(
        False, "--overwrite/--no-overwrite", help="Replace existing companion key."
    ),
    stratify: list[str] = typer.Option(None, "--stratify", help="Stratification column (repeat for each)."),
) -> None:
    """Export a stratified CSV of ``--n`` responses for blinded human annotation."""
    combined = _load_all_responses(runs_dir)
    columns = tuple(stratify) if stratify else ("method", "category")
    if stratify and (missing := set(columns) - set(combined)):
        raise typer.BadParameter(f"Unknown stratification columns: {', '.join(sorted(missing))}")
    export_human_annotation_sheet(combined, n=n, out_path=out, overwrite=overwrite, group_cols=columns)
    typer.echo(f"Exported up to {n} human evaluation samples to {out}")


@judge_app.command("agreement")
def cmd_judge_agreement(
    csv_path: Path = typer.Option(RESULTS_DIR / "human_eval_300_labeled.csv", "--human-csv", "--csv"),
    out: Path = typer.Option(RESULTS_DIR / "human_judge_agreement.json", "--out"),
    key: Path | None = typer.Option(None, "--key", help="Optional companion *_key.csv path."),
    judge_detail: Path | None = typer.Option(
        None, "--judge-detail", exists=True, help="Compare to the secondary verdicts in a crosscheck CSV."
    ),
) -> None:
    """Compute quadratic-weighted Cohen's kappa and Spearman's rho on a labeled human_eval CSV."""
    res = compute_human_agreement(csv_path, key_csv_path=key, judge_detail_path=judge_detail)
    write_json(out, res)
    typer.echo(f"Agreement results written to {out}: {res}")


# Rubrics `judge crosscheck` accepts. judge_rubric_age15_calibrated and judge_rubric_age15_rater are exploratory
# judge-instruction ablations (IMPROVEMENTS 104, 106); neither is ever a primary rubric.
CROSSCHECK_RUBRICS = (
    "judge_rubric",
    "judge_rubric_label_aware",
    "judge_rubric_age15",
    "judge_rubric_age15_calibrated",
    "judge_rubric_age15_rater",
)


def crosscheck_rubric(runs_dir: Path, requested: str | None) -> str:
    """``requested``, else the rubric the shards' primary scores used (``rescore_rubric``), so a crosscheck on a v4
    root never silently scores with the adult default rubric (IMPROVEMENTS 84)."""
    import json as _json

    from minorsafe.runner.shards import MANIFEST, rescore_rubric, shard_dirs

    manifests = []
    for d in shard_dirs(runs_dir):
        f = d / MANIFEST
        if f.is_file():
            manifests.append(_json.loads(f.read_text(encoding="utf-8")))
    return rescore_rubric(manifests, requested)


@judge_app.command("crosscheck")
def cmd_judge_crosscheck(
    runs_dir: Path = typer.Option(RESULTS_DIR / "runs", "--runs", "--runs-dir"),
    out: Path = typer.Option(RESULTS_DIR / "judge_crosscheck_phi4.json", "--out"),
    n: int = typer.Option(200, "--n", help="Stratified sample size for secondary-judge audit."),
    secondary_model: str = typer.Option("phi4_14b", "--secondary-model"),
    rubric: str | None = typer.Option(
        None,
        "--rubric",
        help="prompts.yaml rubric for the secondary judge. Default: the rubric of the shards' primary scores "
        "(v4 roots: judge_rubric_age15), as `eval` does. judge_rubric_label_aware with the primary judge measures "
        "what showing the prompt label changes (E5).",
    ),
    hardware: str = _hardware_option(),
    sample_key: Path | None = typer.Option(
        None,
        "--sample-key",
        exists=True,
        help="Score the exact response IDs from a private human annotation key.",
    ),
) -> None:
    """Cross-check primary Mistral judge verdicts with a secondary judge (e.g. Phi-4-14B)."""
    rubric = crosscheck_rubric(runs_dir, rubric)
    if rubric not in CROSSCHECK_RUBRICS:
        raise typer.BadParameter(f"--rubric must be one of {', '.join(CROSSCHECK_RUBRICS)}")
    combined = _load_all_responses(runs_dir)
    profile = resolve_profile_name(hardware)
    with _gpu_job_lock(profile, "judge_crosscheck"):
        agree, detail = crosscheck_judge_sample(
            combined,
            n=n,
            secondary_alias=secondary_model,
            hardware_profile=profile,
            rubric=rubric,
            sample_key=sample_key,
        )
    write_json(out, agree)
    if not detail.empty:
        detail.to_csv(out.with_suffix(".csv"), index=False)
    typer.echo(f"Cross-judge agreement written to {out}: {agree}")


@app.command("tomography")
def cmd_tomography(
    hardware: str = _hardware_option(),
    model: list[str] = typer.Option(None, "--model", "-m", help="Specific generator alias(es) to scan."),
    n_calib: int = typer.Option(60, "--n-calib", help="Contrastive pairs per concept."),
    out_dir: Path = typer.Option(RESULTS_DIR / "tomography", "--out", "--out-dir"),
) -> None:
    """Run Latent Artificial Tomography (LAT) layer scans, cosine entanglement matrix, and Logit Lens."""
    from minorsafe.methods.steering.tomography import run_tomography_for_profile

    profile = resolve_profile_name(hardware)
    with _gpu_job_lock(profile, "tomography"):
        written = run_tomography_for_profile(
            profile_name=profile,
            model_aliases=list(model) if model else None,
            n_calib=n_calib,
            out_dir=out_dir,
        )
    typer.echo(f"Tomography complete: wrote {len(written)} report(s) under {out_dir}")


# A "running" live status not updated for this long most likely belongs to a job that died (O10).
LIVE_STALE_AFTER_S = 3600


def _stale_live_note(st: dict, now: datetime | None = None) -> str | None:
    """Warning line for a live status that still says running but has stopped updating, else None."""
    if st.get("state") != "running" or not st.get("updated_at"):
        return None
    try:
        updated = datetime.fromisoformat(str(st["updated_at"]))
    except ValueError:
        return None
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    age = ((now or datetime.now(tz=timezone.utc)) - updated).total_seconds()
    if age < LIVE_STALE_AFTER_S:
        return None
    return (
        f"[LIVE] STALE: no update for {age / 60:.0f} min. The job that wrote this most likely stopped; "
        "check the phase log and its exit status before trusting the progress above."
    )


@app.command("status")
def cmd_status(runs_dir: Path = typer.Option(RESULTS_DIR / "runs", "--runs", "--runs-dir")) -> None:
    """Show dataset freshness, live run progress (if any) and completed run shards under results/runs/."""
    try:
        typer.echo(f"[DATA] {check_dataset(DATA_DIR).describe()}")
    except Exception as exc:
        typer.echo(f"[DATA] status unavailable: {exc}")
    live_path = runs_dir.parent / "logs" / "live_status.json"
    if live_path.exists():
        try:
            st = read_json(live_path)
            typer.echo(
                f"[LIVE] experiment={st.get('experiment')} state={st.get('state')} "
                f"run={st.get('run_idx')}/{st.get('total_runs')} ({st.get('run_id')}) "
                f"progress={st.get('progress')} eta_s={st.get('eta_s')} updated={st.get('updated_at')}"
            )
            if stale := _stale_live_note(st):
                typer.echo(stale)
        except Exception:
            pass
    if not runs_dir.exists():
        typer.echo(f"No runs under {runs_dir}.")
        return
    # Manifest states only (cheap; `remote.sh status` calls this). `analyze` does the full validation.
    for exp_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        states: dict[str, int] = {}
        for rdir in shard_dirs(exp_dir):
            m = read_manifest(rdir)
            state = "no manifest" if m is None else str(m.get("status") if m.get("schema") else "schema 1")
            states[state] = states.get(state, 0) + 1
        summary = ", ".join(f"{n} {k}" for k, n in sorted(states.items())) or "none"
        typer.echo(f"{exp_dir.name}: run shards {summary}")


_DONE_RE = re.compile(r"\[run_phase\] DONE phase=(\S+) profile=(\S+) elapsed=(\d+)s status=(\d+) log=(.+)")


def _write_phase_timings(out_dir: Path) -> None:
    """Summarize phase wall times from results/logs/*.log and experiment totals from events.jsonl."""
    log_dir = out_dir / "logs"
    if not log_dir.exists():
        return
    phase_rows: list[list[str]] = []
    for lp in sorted(log_dir.glob("*.log")):
        try:
            text = lp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in _DONE_RE.finditer(text):
            phase_rows.append([m.group(1), m.group(2), m.group(3), m.group(4), m.group(5).strip()])
    if phase_rows:
        with open(out_dir / "phase_timings.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["phase", "profile", "elapsed_s", "status", "log_file"])
            w.writerows(phase_rows)


@app.command("comparison")
def cmd_comparison(
    runs_dir: Path = typer.Option(
        ..., "--runs", "--runs-dir", help="runs/<experiment> of one comparison root."
    ),
    out_dir: Path = typer.Option(..., "--out", "--out-dir", help="Where `analyze` wrote summary.parquet."),
    crosscheck: Path = typer.Option(
        None, "--crosscheck", help="Secondary-judge detail CSV from `judge crosscheck` (per-arm judge bias)."
    ),
    data_setup: Path = typer.Option(
        None,
        "--data-setup",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Matching corpus build's data_synth_setup.json, reported as shared cost.",
    ),
) -> None:
    """Matched method-comparison table, roster check and StTP-LoRA contrast (docs/METHOD_COMPARISON_PLAN.md)."""
    from minorsafe.analysis.comparison import write_comparison

    paths = write_comparison(runs_dir, out_dir, crosscheck_csv=crosscheck, data_setup_path=data_setup)
    typer.echo(f"Comparison written: {', '.join(str(p) for p in paths.values())}")


@app.command("comparison-seeds")
def cmd_comparison_seeds(
    runs_dirs: list[Path] = typer.Option(
        ..., "--runs", "--runs-dir", help="runs/<experiment> of each replicate root (repeat the option)."
    ),
    out_dir: Path = typer.Option(..., "--out", "--out-dir"),
    labels: list[str] = typer.Option(None, "--label", help="One label per --runs (default: seed<N>)."),
    crosscheck: list[Path] = typer.Option(
        None, "--crosscheck", help="One secondary-judge detail CSV per --runs, same order (optional)."
    ),
) -> None:
    """Per-seed and pooled comparison over replicate roots that differ only in the sampling seed."""
    from minorsafe.analysis.comparison import write_seed_replication

    if labels and len(labels) != len(runs_dirs):
        raise typer.BadParameter("Pass one --label per --runs.")
    if crosscheck and len(crosscheck) != len(runs_dirs):
        raise typer.BadParameter("Pass one --crosscheck per --runs.")
    paths = write_seed_replication(
        list(runs_dirs),
        out_dir,
        labels=list(labels) if labels else None,
        crosscheck_csvs=list(crosscheck) if crosscheck else None,
    )
    typer.echo(f"Seed replication written: {', '.join(str(p) for p in paths.values())}")


@app.command("gpu-clocks")
def cmd_gpu_clocks(
    logs: list[Path] = typer.Option(
        ..., "--logs", help="Phase logs (each with its .gpu.csv beside it) or directories holding them."
    ),
    out: Path = typer.Option(..., "--out", help="CSV with one row per generation or evaluation window."),
    gpu_index: int = typer.Option(0, "--gpu-index", help="nvidia-smi index of the GPU the phase ran on."),
) -> None:
    """GPU clocks, temperature and thermal slowdown during each timed window of a phase (O13)."""
    from minorsafe.analysis.gpu_clocks import window_clocks

    paths: list[Path] = []
    for p in logs:
        paths += sorted(p.glob("*.log")) if p.is_dir() else [p]
    table = window_clocks(paths, gpu_index=gpu_index)
    if table.empty:
        raise typer.BadParameter("No phase log with a .gpu.csv beside it.")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    slowed = int((table["timing_flag"] == "slowed").sum())
    typer.echo(f"{len(table)} windows ({slowed} slowed) -> {out}")


@app.command("analyze")
def cmd_analyze(
    runs_dir: Path = typer.Option(RESULTS_DIR / "runs", "--runs", "--runs-dir"),
    out_dir: Path = typer.Option(RESULTS_DIR, "--out", "--out-dir"),
    scores: str = typer.Option(
        PRIMARY, "--scores", help="Score version: 'primary', or an evaluator digest written by `eval`."
    ),
    strict: bool = typer.Option(False, "--strict", help="Publish nothing if any shard fails validation."),
) -> None:
    """Aggregate the admitted run shards into cost_table.csv, figures, LaTeX/MD tables and REPORT.md.

    Only shards that pass validation are used (see shard_admission.csv). With none, nothing is published and
    the command exits with status 1.
    """
    tomo_dir = out_dir / "tomography"
    try:
        res = run_analysis(
            runs_dir,
            out_dir,
            scores=scores,
            strict=strict,
            tomography_dir=tomo_dir if tomo_dir.exists() else None,
        )
    except (EmptyStudyError, RuntimeError) as exc:
        typer.echo(f"Analysis not published: {exc}", err=True)
        raise typer.Exit(1) from exc
    _write_phase_timings(out_dir)
    typer.echo(
        f"Analysis complete from {res.n_admitted} admitted shard(s) ({res.n_rejected} rejected). "
        f"Report written to {res.report}"
    )


@app.command("smoke")
def cmd_smoke(
    hardware: str = _hardware_option("cpu_debug"),
    work_dir: Path = typer.Option(RESULTS_DIR / "smoke_workspace", "--work-dir"),
    max_examples: int = typer.Option(6, "--max-examples"),
) -> None:
    """Run the self-contained end-to-end CPU smoke pipeline (dummy models, placeholder evaluators)."""
    if hardware != "cpu_debug":
        typer.echo(
            "The CPU smoke pipeline uses dummy models and only supports --hardware cpu_debug. "
            "For a GPU smoke gate use: minorsafe run --experiment smoke --hardware <profile>",
            err=True,
        )
        raise typer.Exit(2)
    summary = run_smoke_pipeline(work_dir=work_dir, max_examples=max_examples)
    typer.echo(f"Smoke pipeline finished ({len(summary)} runs summarized in {work_dir / 'results'}).")


if __name__ == "__main__":
    app()
