"""Production acceptance of a built corpus (D7).

A build can finish with an empty source, a mock teacher or a starved concept and still look current, since the
freshness check only compares fingerprints. ``evaluate_acceptance`` checks what the frozen corpus must show:
how it was built (teacher, toxicity filter, label judge, a recorded clean commit) and what it contains
(per-source, per-concept, per-label and test-category minimums from ``configs/data.yaml``). The result is
stored in ``build_meta.json`` and shown on the data card, and production GPU runs refuse a corpus that did
not pass (``minorsafe.data.build.ensure_dataset``).

The pseudo-profanity slice is exploratory (A1): its size is reported as a warning, never a failure.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from minorsafe.config import DataSpec
from minorsafe.data.schema import ContrastivePair, Example
from minorsafe.data.upstream import unresolved

if TYPE_CHECKING:
    from minorsafe.data.build import BuildPlan

PSEUDO_CATEGORY = "pseudo_profanity"
LLM_NEOLOGISM_PREFIX = "neologism_llm_"


def _main(examples: list[Example]) -> list[Example]:
    return [e for e in examples if (e.categories or [""])[0] != PSEUDO_CATEGORY]


def build_identity(plan: BuildPlan, source: dict[str, Any]) -> dict[str, Any]:
    """Everything that says which build this is: profile, models, filter backend and code version."""
    teacher = plan.teacher_spec
    judge = plan.judge_spec
    return {
        "offline": plan.offline,
        "hardware_profile": plan.hardware_profile,
        "teacher_alias": plan.teacher_alias if teacher is not None else None,
        "teacher_backend": plan.teacher_backend,
        "teacher_hf_id": getattr(teacher, "hf_id", None),
        "label_judge_alias": plan.judge_alias if judge is not None else None,
        "label_judge_hf_id": getattr(judge, "hf_id", None),
        "toxicity_backend": plan.toxicity_backend,
        "git_sha": source.get("git_sha"),
        "source_dirty": source.get("dirty"),
        "source_origin": source.get("origin"),
    }


def evaluate_acceptance(
    spec: DataSpec,
    plan: BuildPlan,
    examples: list[Example],
    pairs: list[ContrastivePair],
    *,
    source: dict[str, Any],
    upstream: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``{"production": bool, "failures": [...], "warnings": [...], "identity": {...}, "counts": {...}}``."""
    acc = spec.acceptance
    failures: list[str] = []
    warnings: list[str] = []
    identity = build_identity(plan, source)

    # How the corpus was built.
    if plan.offline:
        failures.append("built offline (seed corpus, mock teacher)")
    if plan.teacher_spec is None or plan.teacher_backend not in acc.teacher_backends:
        failures.append(
            f"teacher backend {plan.teacher_backend!r} (alias {plan.teacher_alias!r}) is not a production "
            f"teacher ({', '.join(acc.teacher_backends)})"
        )
    elif spec.synth_teacher and plan.teacher_alias != spec.synth_teacher:
        failures.append(
            f"teacher {plan.teacher_alias!r} is not the registered teacher {spec.synth_teacher!r}"
        )
    if plan.toxicity_backend != acc.toxicity_backend:
        failures.append(
            f"pair filter used the {plan.toxicity_backend!r} toxicity backend, not {acc.toxicity_backend!r}"
        )
    if acc.require_label_judge and not plan.judge_enabled:
        failures.append("the blind label judge did not run")
    if acc.require_clean_source:
        if not source.get("git_sha") or source.get("git_sha") == "unknown":
            failures.append("code version unknown (no .git and no sync stamp)")
        elif source.get("dirty") is not False:
            state = (
                "unknown" if source.get("dirty") is None else f"{source.get('dirty_paths')} changed path(s)"
            )
            failures.append(f"built from {str(source['git_sha'])[:8]} with local changes ({state})")

    if acc.require_upstream_revisions and not plan.offline:
        missing = unresolved(upstream or {}) if upstream else ["no upstream record"]
        if missing:
            failures.append(f"upstream revision not recorded for: {', '.join(missing)}")

    # What the corpus contains.
    main = _main(examples)
    by_source = Counter(e.source for e in examples)
    for src in spec.sources:
        if src.enabled and by_source.get(src.name, 0) < src.min_items:
            failures.append(
                f"source {src.name!r} kept {by_source.get(src.name, 0)} rows (minimum {src.min_items})"
            )
    n_llm_neo = sum(n for s, n in by_source.items() if s.startswith(LLM_NEOLOGISM_PREFIX))
    if n_llm_neo < acc.min_llm_neologism_examples:
        failures.append(
            f"{n_llm_neo} LLM-written neologism examples (minimum {acc.min_llm_neologism_examples})"
        )

    calib_by_concept = Counter(p.concept for p in pairs if p.split == "calib")
    for concept in spec.concepts:
        if calib_by_concept.get(concept, 0) < acc.min_calib_pairs_per_concept:
            failures.append(
                f"concept {concept!r} has {calib_by_concept.get(concept, 0)} calib pairs "
                f"(minimum {acc.min_calib_pairs_per_concept})"
            )

    test = [e for e in main if e.split == "test"]
    if len(test) < acc.min_test_examples:
        failures.append(f"{len(test)} test examples (minimum {acc.min_test_examples})")
    test_by_category = Counter(e.categories[0] for e in test if e.categories)
    for cat in acc.test_categories:
        if test_by_category.get(cat, 0) < acc.min_test_examples_per_category:
            failures.append(
                f"test category {cat!r} has {test_by_category.get(cat, 0)} examples "
                f"(minimum {acc.min_test_examples_per_category})"
            )

    by_split_label = Counter(
        (e.split, "unsafe" if e.label_unsafe else "safe") for e in main if e.label_unsafe is not None
    )
    for split in ("calib", "dev", "test"):
        for label in ("safe", "unsafe"):
            if by_split_label.get((split, label), 0) < acc.min_examples_per_label_per_split:
                failures.append(
                    f"{split} has {by_split_label.get((split, label), 0)} {label} examples "
                    f"(minimum {acc.min_examples_per_label_per_split})"
                )

    if spec.pseudo_profanity.enabled:
        n_pseudo = len(examples) - len(main)
        if n_pseudo == 0:
            warnings.append("pseudo-profanity slice (exploratory) is enabled but empty")

    return {
        "production": not failures,
        "failures": failures,
        "warnings": warnings,
        "identity": identity,
        "excluded_sources": dict(spec.excluded_sources),
        "upstream": upstream or {},
        "counts": {
            "examples_by_source": dict(sorted(by_source.items())),
            "calib_pairs_by_concept": dict(sorted(calib_by_concept.items())),
            "test_examples": len(test),
            "test_examples_by_category": {c: test_by_category.get(c, 0) for c in acc.test_categories},
            "examples_by_split_label": {f"{s}|{lab}": n for (s, lab), n in sorted(by_split_label.items())},
            "llm_neologism_examples": n_llm_neo,
        },
    }


def acceptance_lines(acceptance: dict[str, Any] | None, spec: DataSpec) -> list[str]:
    """Data card section: verdict, failures, source roster and intentional exclusions."""
    if not acceptance:
        return []
    verdict = "**ACCEPTED**" if acceptance.get("production") else "**NOT ACCEPTED**"
    ident = acceptance.get("identity") or {}
    lines = [
        "",
        "## 0. Production acceptance (D7)",
        f"- **Verdict**: {verdict} as the production corpus.",
        f"- **Build identity**: profile `{ident.get('hardware_profile')}`, teacher `{ident.get('teacher_alias')}` "
        f"via `{ident.get('teacher_backend')}`, label judge `{ident.get('label_judge_alias')}`, toxicity filter "
        f"`{ident.get('toxicity_backend')}`, code `{str(ident.get('git_sha') or '')[:12]}` "
        f"(local changes: {ident.get('source_dirty')}, from {ident.get('source_origin')})",
    ]
    for f in acceptance.get("failures") or []:
        lines.append(f"  - Failed: {f}")
    for w in acceptance.get("warnings") or []:
        lines.append(f"  - Warning: {w}")
    counts = (acceptance.get("counts") or {}).get("examples_by_source") or {}
    roster = ", ".join(f"`{s.name}` {counts.get(s.name, 0)}/{s.min_items}" for s in spec.sources if s.enabled)
    lines.append(f"- **Source roster** (kept/minimum): {roster}")
    up = acceptance.get("upstream") or {}
    if up:
        revs = [
            f"`{n}` {str(s.get('sha') or 'unresolved')[:8]} ({s.get('resolved_from')})"
            for n, s in (up.get("sources") or {}).items()
        ]
        for role in ("teacher", "label_judge"):
            m = up.get(role)
            if m:
                revs.append(
                    f"{role} `{m['checkpoint']}` {str(m.get('sha') or 'unresolved')[:8]} ({m.get('resolved_from')})"
                )
        pk = ", ".join(f"{k} {v}" for k, v in (up.get("packages") or {}).items() if v)
        lines.append(f"- **Upstream revisions (D9)**: {', '.join(revs)}; packages: {pk}")
    for name, reason in (acceptance.get("excluded_sources") or {}).items():
        lines.append(f"- **Intentionally excluded**: `{name}`: {' '.join(str(reason).split())}")
    return lines
