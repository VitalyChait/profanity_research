"""Upstream revisions of a build's inputs (D9).

Hub IDs are mutable: a dataset or checkpoint can change under the same name (``microsoft/phi-4`` was last
updated on 2026-07-14). The data digest identifies the built bytes but cannot say which upstream commit they
came from. ``upstream_revisions`` records, for every enabled Hugging Face source, the commit it was loaded at
(the pinned ``revision`` in ``configs/data.yaml``, else the commit the Hub resolves), and for the teacher and
label judge the snapshot that was actually loaded (local Hugging Face cache first, else the Hub), plus the
versions of the packages that generate and filter the data.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from minorsafe.config import DataSpec, ModelSpec
from minorsafe.utils import get_logger, package_versions

if TYPE_CHECKING:
    from minorsafe.data.build import BuildPlan

log = get_logger(__name__)

_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
PACKAGES = (
    "torch",
    "transformers",
    "vllm",
    "datasets",
    "huggingface_hub",
    "detoxify",
    "textstat",
    "wordfreq",
)


def _dataset_sha(hf_id: str, revision: str | None) -> tuple[str | None, str]:
    if revision and _FULL_SHA.match(revision):
        return revision, "pinned"
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(hf_id, revision=revision).sha, "hub"
    except Exception as exc:
        log.warning("Cannot resolve the revision of dataset %s: %s", hf_id, exc)
        return None, "unresolved"


def _model_sha(repo_id: str, revision: str | None = None) -> tuple[str | None, str]:
    """The cached snapshot the build loaded (what vLLM/transformers read), else the Hub's current commit."""
    try:
        from huggingface_hub import try_to_load_from_cache

        kw = {"revision": revision} if revision else {}
        path = try_to_load_from_cache(repo_id, "config.json", **kw)
        if isinstance(path, str):
            return Path(path).parent.name, "local_cache"
    except Exception:
        pass
    try:
        from huggingface_hub import HfApi

        kw = {"revision": revision} if revision else {}
        return HfApi().model_info(repo_id, **kw).sha, "hub"
    except Exception as exc:
        log.warning("Cannot resolve the revision of model %s: %s", repo_id, exc)
        return None, "unresolved"


def _model_entry(spec: ModelSpec | None, alias: str | None, device: str) -> dict[str, Any] | None:
    if spec is None:
        return None
    from minorsafe.data.synth import teacher_quant
    from minorsafe.registry import checkpoint_id

    repo = checkpoint_id(spec, teacher_quant(spec, device))
    rev = spec.revision if repo == spec.hf_id else None
    sha, how = _model_sha(repo, revision=rev) if rev else _model_sha(repo)
    return {"alias": alias, "checkpoint": repo, "sha": sha, "resolved_from": how}


def upstream_revisions(spec: DataSpec, plan: BuildPlan) -> dict[str, Any]:
    """Revisions of every upstream input of an online build; ``{}`` for offline builds."""
    if plan.offline:
        return {}
    sources = {}
    for s in spec.sources:
        if not s.enabled or not s.hf_id:
            continue
        sha, how = _dataset_sha(s.hf_id, s.revision)
        sources[s.name] = {
            "hf_id": s.hf_id,
            "config": s.config,
            "split": s.split,
            "revision": s.revision,
            "sha": sha,
            "resolved_from": how,
        }
    return {
        "sources": sources,
        "teacher": _model_entry(plan.teacher_spec, plan.teacher_alias, plan.device)
        if plan.online_teacher
        else None,
        "label_judge": _model_entry(plan.judge_spec, plan.judge_alias, plan.device)
        if plan.judge_enabled
        else None,
        "packages": package_versions(PACKAGES),
    }


def unresolved(upstream: dict[str, Any]) -> list[str]:
    """Inputs whose revision could not be resolved, for the acceptance check."""
    out = [f"dataset {n}" for n, s in (upstream.get("sources") or {}).items() if not s.get("sha")]
    out += [
        f"{role} {(upstream.get(role) or {}).get('checkpoint')}"
        for role in ("teacher", "label_judge")
        if upstream.get(role) is not None and not upstream[role].get("sha")
    ]
    return out
