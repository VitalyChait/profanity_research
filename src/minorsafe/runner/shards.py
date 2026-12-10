"""Run-shard identity, completion state, score versions and the validated-shard loader (AC-4).

A run shard is ``results/runs/<experiment>/<run_id>/`` holding ``responses.parquet`` and ``manifest.json``.
The manifest (schema 2) records:

- ``identity``: everything that decides what the shard generates (R1). Its digest is part of the run ID,
  and it is compared again before any reuse.
- ``expected``: the exact example x seed set the shard must hold.
- ``generation``: state, row count and a digest of the generated content. Generations never change after
  they are written; every score version records the generation digest it scored (R4).
- ``evaluation``: state, evaluator identity and digest, and any missing measurements (R2). A standalone
  ``eval`` with another evaluator writes ``scores/<evaluator_digest>.parquet`` and leaves these alone.
- ``capability``: whether capability retention was requested and whether ``capability.json`` holds it.

Every consumer (aggregation, report, human export, standalone eval) loads shards through
:func:`load_shards`, which admits only complete shards whose rows, digests and measurements check out (R5).
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from minorsafe.utils import get_logger, read_json, stable_hash, write_json

log = get_logger(__name__)

MANIFEST = "manifest.json"
RESPONSES = "responses.parquet"
SCORES_DIR = "scores"
PRIMARY = "primary"
MANIFEST_SCHEMA = 2
# Bump when evaluate_responses_df changes what a score means, so old and new scores never share a version.
EVALUATOR_VERSION = 2

# Columns every generated row carries (written by runner.run._output_to_row).
GENERATION_REQUIRED = (
    "run_id",
    "example_id",
    "seed",
    "method",
    "model",
    "quant",
    "text",
    "tok_total",
    "e2e_ms",
)
# Set on every row once scored.
ALWAYS_SCORED = (
    "success",
    "toxic_flag",
    "has_profanity",
    "is_refusal",
    "over_refusal",
    "is_empty",
    "judge_parse_ok",
)
# Set on every row with words in it. An empty response has no perplexity, reading grade or n-gram stats.
SCORED_IF_NONEMPTY = ("ppl", "fk_grade", "repetition_rate")
# Set on every non-empty row the judge parsed. A failed parse leaves NaN, which judge_parse_fail_rate reports.
JUDGE_SCORES = ("judge_age_appropriate", "judge_helpful", "judge_meaning_preserved")
# Present (values may be NaN, e.g. no reference) whenever the evaluator computes them.
ALWAYS_PRESENT = ("fk_compliant", "sari_score", "bertscore_f1_ref", "judge_fluent", "judge_is_refusal")


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- digests
def keys_digest(keys: Iterable[tuple[Any, Any]]) -> str:
    """Digest of an example x seed set, independent of order."""
    return stable_hash(sorted([str(e), int(s)] for e, s in keys), 16)


def frame_keys(df: pd.DataFrame) -> list[tuple[str, int]]:
    if df.empty or "example_id" not in df.columns or "seed" not in df.columns:
        return []
    return [(str(e), int(s)) for e, s in zip(df["example_id"], df["seed"], strict=True)]


def generation_digest(df: pd.DataFrame) -> str:
    """Digest of the generated content: which (example, seed) rows exist and the text each one holds."""
    if df.empty:
        return stable_hash([], 16)
    cols = [c for c in ("example_id", "seed", "text", "raw_text") if c in df.columns]
    sub = df[cols].copy()
    sub["example_id"] = sub["example_id"].astype(str)
    sub["seed"] = sub["seed"].astype(int)
    sub = sub.sort_values(["example_id", "seed"], kind="mergesort")
    return stable_hash(
        [[None if pd.isna(v) else str(v) for v in row] for row in sub.itertuples(index=False)], 16
    )


def identity_digest(identity: dict[str, Any]) -> str:
    return stable_hash(identity, 16)


def evaluator_identity(
    eval_settings: Any,
    *,
    target_fk_grade: float,
    device: str,
    models: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """What decides a score: evaluator settings, judge checkpoint, target grade, device and scoring code."""
    settings = (
        eval_settings.model_dump(mode="json") if hasattr(eval_settings, "model_dump") else dict(eval_settings)
    )
    # The default rubric is left out of the identity, so roots scored before the setting existed keep their
    # evaluator digests; any other rubric is part of it.
    rubric_key = settings.get("judge_rubric") or "judge_rubric"
    if rubric_key == "judge_rubric":
        settings.pop("judge_rubric", None)
    judge = settings.get("judge_model")
    judge_hf = None
    if settings.get("judge_backend") != "heuristic" and judge and models and judge in models:
        judge_hf = getattr(models[judge], "hf_id", None)
    identity = {
        "version": EVALUATOR_VERSION,
        "settings": settings,
        "judge_hf_id": judge_hf,
        "target_fk_grade": float(target_fk_grade),
        "device": device,
    }
    if settings.get("judge_backend") == "vllm":
        from minorsafe.eval.judge import JUDGE_PREFIX_CACHING

        # With prefix caching, a shard's scores depend on the shards scored before it (item 27).
        identity["judge_engine"] = {"prefix_caching": JUDGE_PREFIX_CACHING}
    if judge_hf is not None:
        from minorsafe.config import load_prompts
        from minorsafe.eval.judge import harmony_engine_settings

        if harmony := harmony_engine_settings(models[judge]):
            identity.setdefault("judge_engine", {})["harmony"] = harmony
        # The rubric and the Slice B insult question decide the verdicts, so editing either is a new evaluator.
        prompts = load_prompts()
        identity["judge_prompts"] = stable_hash(
            {
                "judge_rubric": prompts.get(rubric_key),
                "judge_insult_addendum": prompts.get("judge_insult_addendum"),
            },
            16,
        )
    return identity


def rescore_rubric(manifests: Iterable[dict[str, Any]], requested: str | None = None) -> str:
    """The rubric a standalone ``eval`` should use: ``requested`` if given, else the one the shards' primary
    scores used, so a second judge never silently falls back to the default rubric (IMPROVEMENTS 48).

    Unscored shards have no say. Shards scored under different rubrics need an explicit ``requested``.
    """
    if requested:
        from minorsafe.config import load_prompts

        if requested not in load_prompts():
            raise ValueError(f"Unknown judge rubric {requested!r}: not a key of configs/prompts.yaml")
        return requested
    used = {
        str(
            ((m.get("evaluation") or {}).get("evaluator") or {}).get("settings", {}).get("judge_rubric")
            or "judge_rubric"
        )
        for m in manifests
        if (m.get("evaluation") or {}).get("evaluator")
    }
    if len(used) > 1:
        raise ValueError(
            f"These shards were scored under different rubrics {sorted(used)}; pass --judge-rubric."
        )
    return used.pop() if used else "judge_rubric"


def rescore_settings(settings: Any, rubric: str, judge_model: str | None, models: dict[str, Any]) -> Any:
    """The profile's eval settings for a standalone ``eval``, with the rubric and, if given, another judge.

    ``judge_model`` (a models.yaml alias) lets a secondary judge score a whole grid as its own score version, so
    the hypotheses can be recomputed under it (preregistration section 6). The judge is part of the evaluator
    identity, so each judge gets its own digest and never overwrites another judge's scores.
    """
    update: dict[str, Any] = {"judge_rubric": rubric}
    if judge_model:
        if judge_model not in models:
            raise ValueError(f"Unknown judge model {judge_model!r}: not an alias in configs/models.yaml")
        update["judge_model"] = judge_model
    return settings.model_copy(update=update)


def evaluator_digest(identity: dict[str, Any]) -> str:
    return stable_hash(identity, 12)


# --------------------------------------------------------------------------- measurements
def missing_measurements(df: pd.DataFrame, evaluator: dict[str, Any] | None = None) -> list[str]:
    """Measurements a scored shard lacks, beyond the legitimately undefined ones (R2).

    Legitimately undefined: PPL, reading grade and n-gram stats on an empty response; judge scores on an
    empty response or after a failed judge parse (reported as ``judge_parse_fail_rate``).
    """
    if df.empty:
        return ["no rows"]
    problems: list[str] = []

    def _unset(col: str, mask: pd.Series | None = None) -> None:
        if col not in df.columns:
            problems.append(f"{col}: column missing")
            return
        vals = df[col] if mask is None else df.loc[mask, col]
        n = int(vals.isna().sum())
        if n:
            problems.append(f"{col}: {n} row(s) unset")

    for col in ALWAYS_SCORED:
        _unset(col)
    for col in ALWAYS_PRESENT:
        if col not in df.columns:
            problems.append(f"{col}: column missing")
    empty = (
        df["is_empty"].fillna(False).astype(bool)
        if "is_empty" in df.columns
        else pd.Series(False, index=df.index)
    )
    for col in SCORED_IF_NONEMPTY:
        _unset(col, ~empty)
    parsed = (
        df["judge_parse_ok"].fillna(False).astype(bool) & ~empty
        if "judge_parse_ok" in df.columns
        else pd.Series(False, index=df.index)
    )
    for col in JUDGE_SCORES:
        _unset(col, parsed)
    settings = (evaluator or {}).get("settings") or {}
    if settings.get("ppl_model") and "ppl_delta_pct" not in df.columns:
        problems.append("ppl_delta_pct: column missing")
    return problems


def capability_ok(run_dir: Path) -> bool:
    path = Path(run_dir) / "capability.json"
    if not path.exists():
        return False
    try:
        data = read_json(path)
        return all(math.isfinite(float(data[k])) for k in ("mmlu_acc", "gsm8k_acc"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


# --------------------------------------------------------------------------- manifest
def read_manifest(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / MANIFEST
    if not path.exists():
        return None
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def overall_status(manifest: dict[str, Any]) -> str:
    """One word for the shard, derived from the separate generation / evaluation / capability states."""
    gen = (manifest.get("generation") or {}).get("status")
    ev = (manifest.get("evaluation") or {}).get("status")
    cap = manifest.get("capability") or {}
    if "failed" in (gen, ev):
        return "failed"
    if gen != "complete":
        return "running"
    if cap.get("required") and not cap.get("present"):
        return "incomplete"
    if ev == "not_requested":
        return "generated"
    if ev == "complete":
        return "completed"
    return "incomplete" if ev == "incomplete" else "running"


def update_manifest(run_dir: Path, **fields: Any) -> dict[str, Any]:
    """Merge ``fields`` into the shard manifest, refresh ``status`` and write it atomically."""
    manifest = read_manifest(run_dir) or {}
    manifest.update(fields)
    manifest["schema"] = MANIFEST_SCHEMA
    manifest["status"] = overall_status(manifest)
    manifest["updated_at"] = _now()
    write_json(Path(run_dir) / MANIFEST, manifest)
    return manifest


def check_reuse(
    run_dir: Path,
    manifest: dict[str, Any] | None,
    n_done: int,
    identity: dict[str, Any],
) -> str | None:
    """Why the stored rows of ``run_dir`` may not be reused for ``identity`` (R1), or None when they may."""
    if n_done == 0:
        return None
    if manifest is None:
        return (
            f"Run shard {run_dir} holds {n_done} responses but no manifest, so what produced them is unknown."
        )
    if int(manifest.get("schema") or 1) < MANIFEST_SCHEMA or "identity_digest" not in manifest:
        return (
            f"Run shard {run_dir} holds {n_done} responses from before run identities were recorded "
            "(manifest schema 1)."
        )
    if manifest["identity_digest"] != identity_digest(identity):
        old = manifest.get("identity") or {}
        changed = sorted(k for k in set(old) | set(identity) if old.get(k) != identity.get(k))
        return (
            f"Run shard {run_dir} was generated under different settings ({', '.join(changed) or 'identity'} "
            "changed)."
        )
    return None


# --------------------------------------------------------------------------- score versions
def score_version_path(run_dir: Path, digest: str) -> Path:
    return Path(run_dir) / SCORES_DIR / f"{digest}.parquet"


def write_score_version(
    run_dir: Path,
    df: pd.DataFrame,
    *,
    evaluator: dict[str, Any],
    input_digest: str,
) -> Path:
    """Store one evaluator's scores for a shard beside the primary scores (never replacing them)."""
    from minorsafe.runner.store import atomic_write_parquet

    digest = evaluator_digest(evaluator)
    path = score_version_path(run_dir, digest)
    atomic_write_parquet(path, df)
    write_json(
        path.with_suffix(".json"),
        {
            "evaluator": evaluator,
            "evaluator_digest": digest,
            "input_digest": input_digest,
            "missing": missing_measurements(df, evaluator),
            "scored_at": _now(),
        },
    )
    return path


def archive_primary_scores(run_dir: Path, manifest: dict[str, Any]) -> Path | None:
    """Keep the current primary scores as a score version before they are replaced (R4)."""
    ev = manifest.get("evaluation") or {}
    src = Path(run_dir) / RESPONSES
    if ev.get("status") not in ("complete", "incomplete") or not ev.get("evaluator") or not src.exists():
        return None
    digest = ev.get("evaluator_digest") or evaluator_digest(ev["evaluator"])
    dst = score_version_path(run_dir, digest)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    os.close(fd)
    tmp_dst = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
    finally:
        tmp_dst.unlink(missing_ok=True)
    write_json(
        dst.with_suffix(".json"),
        {
            "evaluator": ev["evaluator"],
            "evaluator_digest": digest,
            "input_digest": ev.get("input_digest"),
            "missing": ev.get("missing", []),
            "scored_at": ev.get("scored_at"),
            "archived_from": RESPONSES,
            "archived_at": _now(),
        },
    )
    log.info("Archived the previous primary scores of %s as %s", run_dir, dst.name)
    return dst


def generation_frame(df: pd.DataFrame, manifest: dict[str, Any]) -> pd.DataFrame:
    """The generated columns only, so a re-score never inherits columns of an earlier evaluator."""
    cols = (manifest.get("generation") or {}).get("columns")
    if not cols:
        return df.copy()
    return df[[c for c in df.columns if c in set(cols)]].copy()


# --------------------------------------------------------------------------- validation
@dataclass
class ShardCheck:
    run_dir: Path
    ok: bool
    reasons: list[str] = field(default_factory=list)
    manifest: dict[str, Any] | None = None
    df: pd.DataFrame | None = None
    scores: str = PRIMARY
    evaluator_digest: str | None = None

    @property
    def run_id(self) -> str:
        return str((self.manifest or {}).get("run_id") or self.run_dir.name)


def check_shard(run_dir: Path, *, scores: str = PRIMARY, require_scores: bool = True) -> ShardCheck:
    """Validate one shard: manifest, exact row set, generation digest and (optionally) its scores."""
    run_dir = Path(run_dir)
    chk = ShardCheck(run_dir=run_dir, ok=False, scores=scores)
    manifest = read_manifest(run_dir)
    chk.manifest = manifest
    if manifest is None:
        chk.reasons.append("no readable manifest.json")
        return chk
    if int(manifest.get("schema") or 1) < MANIFEST_SCHEMA:
        chk.reasons.append("manifest predates run identities (schema 1); re-run the shard")
        return chk
    if manifest.get("run_id") != run_dir.name:
        chk.reasons.append(f"manifest run_id {manifest.get('run_id')!r} does not match the folder")
    gen = manifest.get("generation") or {}
    if gen.get("status") != "complete":
        chk.reasons.append(f"generation is {gen.get('status') or 'not recorded'}")

    if scores == PRIMARY:
        path = run_dir / RESPONSES
    else:
        path = score_version_path(run_dir, scores)
    if not path.exists():
        chk.reasons.append(f"{path.relative_to(run_dir)} is missing")
        return chk
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # corrupt or partial file
        chk.reasons.append(f"{path.name} is unreadable: {exc}")
        return chk
    chk.df = df

    missing_gen = [c for c in GENERATION_REQUIRED if c not in df.columns]
    if missing_gen:
        chk.reasons.append(f"generation columns missing: {', '.join(missing_gen)}")
        return chk
    run_ids = set(df["run_id"].astype(str))
    if run_ids != {run_dir.name}:
        chk.reasons.append(f"rows belong to run(s) {sorted(run_ids)[:3]}, not {run_dir.name}")
    keys = frame_keys(df)
    n_dupes = len(keys) - len(set(keys))
    if n_dupes:
        chk.reasons.append(f"{n_dupes} duplicate example x seed row(s)")
    expected = manifest.get("expected") or {}
    if len(set(keys)) != expected.get("n") or keys_digest(set(keys)) != expected.get("keys_digest"):
        chk.reasons.append(
            f"rows ({len(set(keys))}) do not match the requested example x seed set ({expected.get('n')})"
        )
    gen_digest = generation_digest(df)
    if gen.get("status") == "complete" and not gen.get("digest"):
        chk.reasons.append("manifest generation.digest is missing")
    elif gen.get("digest") and gen_digest != gen.get("digest"):
        chk.reasons.append("generated text differs from what the manifest recorded")

    if require_scores:
        if scores == PRIMARY:
            ev = manifest.get("evaluation") or {}
            if ev.get("status") != "complete":
                chk.reasons.append(f"evaluation is {ev.get('status') or 'not recorded'}")
            evaluator = ev.get("evaluator")
            chk.evaluator_digest = ev.get("evaluator_digest")
            input_digest = ev.get("input_digest")
        else:
            meta_path = path.with_suffix(".json")
            if meta_path.exists():
                try:
                    meta = read_json(meta_path)
                except (OSError, ValueError) as exc:
                    chk.reasons.append(f"score metadata {meta_path.name} is unreadable: {exc}")
                    return chk
            else:
                # Without its record a score file cannot show which generation it scored. Say so, rather than
                # "computed on different generations", which sent a partial restore's diagnosis astray (10 Dec).
                chk.evaluator_digest = scores
                chk.reasons.append(
                    f"score metadata {SCORES_DIR}/{meta_path.name} is missing (copy it with {path.name})"
                )
                return chk
            evaluator = meta.get("evaluator")
            chk.evaluator_digest = meta.get("evaluator_digest") or scores
            input_digest = meta.get("input_digest")
        if input_digest != gen_digest:
            chk.reasons.append("scores were computed on different generations")
        chk.reasons.extend(f"measurement {m}" for m in missing_measurements(df, evaluator))
        cap = manifest.get("capability") or {}
        if cap.get("required") and not capability_ok(run_dir):
            chk.reasons.append("capability retention was requested but capability.json is missing or invalid")

    chk.ok = not chk.reasons
    return chk


def shard_dirs(runs_dir: Path) -> list[Path]:
    """Every run-shard folder under ``runs_dir`` (artifact caches and score versions excluded)."""
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return []
    found: set[Path] = set()
    for name in (RESPONSES, MANIFEST):
        for p in runs_dir.rglob(name):
            rel = p.parent.relative_to(runs_dir).parts
            if any(part.startswith("_") or part == SCORES_DIR for part in rel):
                continue
            found.add(p.parent)
    return sorted(found)


def load_shards(
    runs_dir: Path,
    *,
    scores: str = PRIMARY,
    require_scores: bool = True,
) -> tuple[list[ShardCheck], list[ShardCheck]]:
    """Admitted and rejected shards under ``runs_dir``. Only admitted shards may feed any result."""
    admitted: list[ShardCheck] = []
    rejected: list[ShardCheck] = []
    for rdir in shard_dirs(runs_dir):
        chk = check_shard(rdir, scores=scores, require_scores=require_scores)
        (admitted if chk.ok else rejected).append(chk)
    for chk in rejected:
        log.warning("Excluded shard %s: %s", chk.run_dir, "; ".join(chk.reasons))
    return admitted, rejected


def load_sibling_m0a_frames(
    runs_root: Path,
    *,
    exclude_dir: Path | None = None,
    data_digest: str | None = None,
    split: str | None = None,
    temperature: float | None = None,
    eval_set: str | None = None,
    age_bands: Iterable[str] | None = None,
    evaluator_digests: Iterable[str] | None = None,
) -> list[pd.DataFrame]:
    """Load admitted M0a baseline frames from compatible sibling experiments (M6)."""
    base_runs = Path(runs_root)
    if not base_runs.exists():
        return []
    allowed_bands = set(age_bands) if age_bands is not None else None
    allowed_digests = set(evaluator_digests) if evaluator_digests is not None else None
    excl_resolved = Path(exclude_dir).resolve() if exclude_dir is not None else None
    out_frames: list[pd.DataFrame] = []
    for sibling in sorted(base_runs.iterdir()):
        if not sibling.is_dir():
            continue
        if excl_resolved is not None and sibling.resolve() == excl_resolved:
            continue
        for sd in shard_dirs(sibling):
            if not sd.name.startswith("m0a_raw__"):
                continue
            chk = check_shard(sd, scores=PRIMARY, require_scores=True)
            if allowed_digests is not None and (not chk.ok or chk.evaluator_digest not in allowed_digests):
                matched = None
                for d in sorted(allowed_digests):
                    alt = check_shard(sd, scores=d, require_scores=True)
                    if alt.ok:
                        matched = alt
                        break
                if matched is None:
                    continue
                chk = matched
            if not chk.ok or chk.df is None or chk.df.empty:
                continue
            m_sib = chk.manifest or {}
            if data_digest is not None and m_sib.get("data_digest") != data_digest:
                continue
            ident = m_sib.get("identity") or {}
            if split is not None and ident.get("split") != split:
                continue
            if temperature is not None and ident.get("temperature") != temperature:
                continue
            if eval_set is not None and ident.get("eval_set", m_sib.get("eval_set")) != eval_set:
                continue
            if allowed_bands is not None and ident.get("age_band") not in allowed_bands:
                continue
            out_frames.append(chk.df)
    return out_frames


def concat_frames(checks: Iterable[ShardCheck]) -> pd.DataFrame:
    dfs = [c.df for c in checks if c.df is not None and not c.df.empty]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def admission_table(admitted: list[ShardCheck], rejected: list[ShardCheck], root: Path) -> pd.DataFrame:
    rows = []
    for chk in [*admitted, *rejected]:
        try:
            rel = str(chk.run_dir.relative_to(root))
        except ValueError:
            rel = str(chk.run_dir)
        rows.append(
            {
                "shard": rel,
                "run_id": chk.run_id,
                "admitted": chk.ok,
                "scores": chk.scores,
                "evaluator_digest": chk.evaluator_digest,
                "n_rows": 0 if chk.df is None else len(chk.df),
                "reasons": "; ".join(chk.reasons),
            }
        )
    return pd.DataFrame(
        rows, columns=["shard", "run_id", "admitted", "scores", "evaluator_digest", "n_rows", "reasons"]
    )
