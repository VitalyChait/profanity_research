"""One analysis pass: admitted shards -> summary, figures, tables and REPORT.md (R5, V3).

Every pass first retires the outputs of the previous pass (listed in ``analysis_manifest.json``), so a figure,
table or report never outlives the shards it was made from. With no admitted shard the pass publishes nothing
and records an explicit empty status instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from minorsafe.analysis.aggregate import summarize_shards
from minorsafe.analysis.plots import generate_all_figures
from minorsafe.analysis.report import generate_executive_report
from minorsafe.analysis.tables import generate_all_tables
from minorsafe.runner.shards import PRIMARY, admission_table, concat_frames, load_shards
from minorsafe.utils import get_logger, read_json, source_tree, write_json

log = get_logger(__name__)

ANALYSIS_MANIFEST = "analysis_manifest.json"
ANALYSIS_STATUS = "analysis_status.json"
ADMISSION_CSV = "shard_admission.csv"
# Written by analyses before the manifest existed; retired once so they cannot survive an empty study.
_LEGACY_OUTPUTS = ("REPORT.md",)


class EmptyStudyError(RuntimeError):
    """No run shard passed validation, so there is nothing to publish."""


@dataclass
class AnalysisResult:
    status: str  # "ok" | "empty"
    n_admitted: int
    n_rejected: int
    report: Path | None = None
    outputs: list[Path] = field(default_factory=list)
    evaluator_digests: list[str] = field(default_factory=list)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def retire_previous_outputs(out_dir: Path) -> list[Path]:
    """Delete the files the previous analysis pass wrote (and only those)."""
    out_dir = Path(out_dir)
    removed: list[Path] = []
    manifest_path = out_dir / ANALYSIS_MANIFEST
    listed: list[str] = list(_LEGACY_OUTPUTS)
    if manifest_path.exists():
        try:
            listed += [str(p) for p in read_json(manifest_path).get("outputs", [])]
        except (OSError, ValueError, AttributeError):
            log.warning("Unreadable %s; only known outputs are retired.", manifest_path)
    for rel in listed:
        path = out_dir / rel
        if _inside(path, out_dir) and path.is_file():
            path.unlink()
            removed.append(path)
    manifest_path.unlink(missing_ok=True)
    return removed


def run_analysis(
    runs_dir: Path,
    out_dir: Path,
    *,
    scores: str = PRIMARY,
    strict: bool = False,
    tomography_dir: Path | None = None,
) -> AnalysisResult:
    """Validate shards, then (re)write every analysis output from the admitted ones only.

    ``strict`` refuses to publish when any shard was rejected. Raises :class:`EmptyStudyError` after recording
    the empty status when no shard is admitted.
    """
    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    admitted, rejected = load_shards(runs_dir, scores=scores)
    retire_previous_outputs(out_dir)
    admission_table(admitted, rejected, runs_dir).to_csv(out_dir / ADMISSION_CSV, index=False)
    evaluators = sorted({c.evaluator_digest for c in admitted if c.evaluator_digest})
    status = {
        "runs_dir": str(runs_dir),
        "scores": scores,
        "n_admitted": len(admitted),
        "n_rejected": len(rejected),
        "evaluator_digests": evaluators,
        "created_at": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
        "source": source_tree(),  # the analysis code revision; shards record their own generation revision
    }

    if strict and rejected:
        write_json(out_dir / ANALYSIS_STATUS, {**status, "status": "refused"})
        summarize_shards([], out_dir)  # retires the aggregate outputs too
        raise RuntimeError(
            f"{len(rejected)} shard(s) failed validation and --strict is set; see {out_dir / ADMISSION_CSV}."
        )
    if not admitted:
        write_json(out_dir / ANALYSIS_STATUS, {**status, "status": "empty"})
        summarize_shards([], out_dir)
        raise EmptyStudyError(
            f"No admitted run shards under {runs_dir} ({len(rejected)} rejected, see {out_dir / ADMISSION_CSV}); "
            "nothing was published."
        )
    if len(evaluators) > 1:
        log.warning("Admitted shards were scored by %d different evaluators: %s", len(evaluators), evaluators)

    summary_df = summarize_shards(
        [(c.run_dir, c.df) for c in admitted if c.df is not None],
        out_dir,
        evaluator_digests={c.run_dir: c.evaluator_digest for c in admitted},
    )
    responses_df = concat_frames(admitted)
    figs = generate_all_figures(summary_df, out_dir / "figures", tomography_dir=tomography_dir)
    tables = generate_all_tables(
        summary_df, out_dir / "tables", responses_df=responses_df, tomography_dir=tomography_dir
    )
    report = generate_executive_report(
        summary_df,
        out_dir,
        responses_df=responses_df,
        tomography_dir=tomography_dir,
        admission={**status, "rejected": {c.run_id: c.reasons for c in rejected}},
    )
    outputs = [*figs, *(f.with_suffix(".png") for f in figs), *tables, report]
    outputs = [p for p in outputs if Path(p).exists()]
    write_json(
        out_dir / ANALYSIS_MANIFEST,
        {
            **status,
            "outputs": sorted(str(Path(p).relative_to(out_dir)) for p in outputs if _inside(p, out_dir)),
        },
    )
    write_json(out_dir / ANALYSIS_STATUS, {**status, "status": "ok"})
    return AnalysisResult(
        status="ok",
        n_admitted=len(admitted),
        n_rejected=len(rejected),
        report=report,
        outputs=outputs,
        evaluator_digests=evaluators,
    )
