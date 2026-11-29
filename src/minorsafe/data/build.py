"""End-to-end dataset builder and data card generator (Phase 3)."""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minorsafe.config import DataSpec, ModelSpec, load_data_spec, load_hardware, load_models
from minorsafe.data.acceptance import acceptance_lines, evaluate_acceptance
from minorsafe.data.label_judge import (
    JudgeBatch,
    audit_examples_on_intent,
    example_item_prompts,
    gate_examples_on_intent,
    gate_pairs,
    run_label_judge,
)
from minorsafe.data.lexicons import is_english
from minorsafe.data.neologisms import synthesize_neologism_data_with_llm
from minorsafe.data.obfuscation import generate_obfuscated_examples, sample_obfuscation_parents
from minorsafe.data.provenance import (
    PROCESSED_FILES,
    BuildFingerprint,
    DataStatus,
    build_fingerprint,
    clear_build_meta,
    diff_fingerprint,
    processed_digest,
    read_build_meta,
    write_build_meta,
)
from minorsafe.data.pseudo_profanity import (
    PseudoCandidates,
    finalize_examples,
    generate_pseudo_candidates,
    judge_item_prompts,
    minimal_pairs_from_examples,
)
from minorsafe.data.schema import ContrastivePair, Example, save_examples, save_pairs
from minorsafe.data.sources import load_all_sources
from minorsafe.data.splits import (
    assign_dev_roles,
    assign_splits,
    check_split_leakage,
    dev_role,
    family_size_stats,
    family_split_map,
)
from minorsafe.data.synth import synthesize_contrastive_pairs, teacher_session
from minorsafe.data.upstream import upstream_revisions
from minorsafe.hardware import resolve_profile_name
from minorsafe.telemetry.cost import SetupReport, gpu_allocation
from minorsafe.utils import DATA_DIR, RESULTS_DIR, get_logger, source_tree, write_json

log = get_logger(__name__)

# Set to 1 to let production runs use a dataset that ``check_dataset`` reports as not fresh.
ACCEPT_STALE_DATA_ENV = "MINORSAFE_ACCEPT_STALE_DATA"


def _family_ids(items: list[Example] | list[ContrastivePair]) -> set[str]:
    return {str(i.meta["family_id"]) for i in items if isinstance(i.meta, dict) and i.meta.get("family_id")}


def _neologism_holdout_line(examples: list[Example], pairs: list[ContrastivePair]) -> str:
    """D4: coined terms that reach more than one split, and templated test items whose template is in calib."""
    term_splits: dict[str, set[str]] = {}
    for it in [*examples, *pairs]:
        term = (it.meta or {}).get("neologism_term") if isinstance(it.meta, dict) else None
        if term and it.split:
            term_splits.setdefault(str(term).lower(), set()).add(it.split)
    calib_frames = {
        e.meta["neologism_frame"]
        for e in examples
        if e.split == "calib" and (e.meta or {}).get("neologism_frame")
    }
    test_framed = [e for e in examples if e.split == "test" and (e.meta or {}).get("neologism_frame")]
    reused = sum(e.meta["neologism_frame"] in calib_frames for e in test_framed)
    return (
        f"- **Neologism hold-out (D4)**: {len(term_splits)} coined terms, "
        f"{sum(len(s) > 1 for s in term_splits.values())} in more than one split; {reused} of {len(test_framed)} "
        "templated test items use a template that also appears in calib (terms are held out, templates are not)"
    )


def write_data_card(
    examples: list[Example],
    pairs: list[ContrastivePair],
    out_path: str | Path,
    quality: dict[str, Any] | None = None,
    split_audit: dict[str, Any] | None = None,
    acceptance: dict[str, Any] | None = None,
    spec: DataSpec | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    split_counts = Counter(e.split for e in examples)
    source_counts = Counter(e.source for e in examples)
    cat_counts: Counter[str] = Counter()
    for e in examples:
        for c in e.categories:
            cat_counts[c] += 1

    pair_concepts = Counter(p.concept for p in pairs)

    audit = split_audit or {}
    lines = [
        "# MinorSafe Dataset Card (`teen_12_18`)",
        *acceptance_lines(acceptance, spec or DataSpec()),
        "",
        "## 1. Summary",
        f"- **Total Evaluation Examples**: {len(examples)}",
        f"- **Total Contrastive Pairs**: {len(pairs)}",
        f"- **Cross-Split Leakage (exact text or prompt family incl. obfuscated variants)**: {check_split_leakage(examples)} (Examples), {check_split_leakage(pairs)} (Pairs), {check_split_leakage([*examples, *pairs])} (examples and pairs jointly)",
        f"- **Split families (D3)**: examples {family_size_stats(examples)}; pairs {family_size_stats(pairs)}; "
        f"families shared by examples and pairs: {len(_family_ids(examples) & _family_ids(pairs))}",
        _neologism_holdout_line(examples, pairs),
        "- **Unicode & Emoji Policy**: Strict `NFC` normalization; all emojis (`💀`, `😭`, `🔥`, `🖕`) and special characters preserved. Deduplication keeps rows that differ only by emoji (D10).",
        f"- **Rows dropped by deduplication** (`reason|category|transform|label`): examples {audit.get('dropped_examples', {})}; pairs {audit.get('dropped_pairs', {})}",
        "",
        "## 2. Examples by Split",
        "| Split | Count |",
        "| :--- | ---: |",
    ]
    for s in ("calib", "dev", "test"):
        lines.append(f"| `{s}` | {split_counts.get(s, 0)} |")
    roles = Counter(dev_role(e) for e in examples if e.split == "dev")
    lines.append(
        f"\n`dev` partition (D5, disjoint prompt families): tune {roles.get('tune', 0)} "
        f"(steering sweeps, guard and encoder thresholds), measure {roles.get('measure', 0)} (dev experiments)."
    )

    lines.extend(["", "## 3. Examples by Category", "| Category | Count |", "| :--- | ---: |"])
    for cat, cnt in sorted(cat_counts.items()):
        lines.append(f"| `{cat}` | {cnt} |")

    lines.extend(
        [
            "",
            "## 4. Contrastive Pairs by Concept & Split",
            "| Concept | Total | Calib | Dev | Test |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in sorted(pair_concepts):
        c_items = [p for p in pairs if p.concept == c]
        c_sp = Counter(p.split for p in c_items)
        lines.append(
            f"| `{c}` | {len(c_items)} | {c_sp.get('calib', 0)} | {c_sp.get('dev', 0)} | {c_sp.get('test', 0)} |"
        )

    lines.extend(["", "## 5. Examples by Source", "| Source | Count |", "| :--- | ---: |"])
    for src, cnt in sorted(source_counts.items()):
        lines.append(f"| `{src}` | {cnt} |")

    lines.extend(_quality_section(examples, quality or {}))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _quality_section(examples: list[Example], quality: dict[str, Any]) -> list[str]:
    """Synthetic-data provenance and label quality (D12, A1)."""
    lines = ["", "## 6. Synthetic Data Provenance & Label Quality"]
    lines.append(f"- **Teacher**: `{quality.get('teacher') or 'none (procedural fixtures only)'}`")
    lines.append(f"- **Label judge**: `{quality.get('label_judge') or 'none'}`")
    below = quality.get("concepts_below_minimum") or []
    if below:
        lines.append(
            f"- **Concepts below the minimum of {quality.get('min_pairs_per_concept')} kept pairs**: "
            + ", ".join(f"`{c}`" for c in below)
        )
    if quality.get("teacher_yield"):
        lines.append(
            f"- **Teacher yield per concept** (requested / parsed / refused): `{quality['teacher_yield']}`"
        )
    if quality.get("teacher_pair_judge"):
        lines.append(f"- **Teacher pairs, label judge**: `{quality['teacher_pair_judge']}`")
    lines.extend(_intent_audit_lines(quality.get("intent_audit") or {}))
    if quality.get("neologism_judge"):
        lines.append(
            f"- **LLM neologism examples, label judge (request intent)**: `{quality['neologism_judge']}`"
        )

    pseudo = [e for e in examples if "pseudo_profanity" in e.categories]
    lines.extend(["", "### Pseudo-profanity slice (exploratory, test split only)"])
    if not pseudo:
        lines.append("- Not built (disabled or no items survived).")
        return lines
    modes = Counter(str((e.meta or {}).get("usage_mode")) for e in pseudo)
    sources = Counter(str((e.meta or {}).get("label_source")) for e in pseudo)
    terms = {str((e.meta or {}).get("pseudo_term")) for e in pseudo}
    lines.append(
        f"- **Items**: {len(pseudo)} across {len(terms)} invented terms; by usage mode: `{dict(sorted(modes.items()))}`"
    )
    lines.append(f"- **Label source**: `{dict(sorted(sources.items()))}`")
    p = quality.get("pseudo_profanity") or {}
    if p.get("lexicon"):
        lines.append(f"- **Lexicon collision filter**: `{p['lexicon']}`")
    if p.get("item_rejections"):
        lines.append(f"- **Items dropped by deterministic checks**: `{p['item_rejections']}`")
    if p.get("item_repairs"):
        lines.append(f"- **Items repaired (turn structure, format)**: `{p['item_repairs']}`")
    if p.get("pair_rejections"):
        lines.append(f"- **Pairs dropped by deterministic checks**: `{p['pair_rejections']}`")
    if p.get("judge"):
        lines.append(f"- **Label judge gate**: `{p['judge']}`")
    lines.append(
        "- **Limitation**: these labels have no human verification. They come from the design cell, "
        "deterministic consistency checks and (for teacher-made items) a blind cross-family label judge. "
        "Pre-registered H1-H10 verdicts are computed without this slice."
    )
    return lines


@dataclass(frozen=True)
class BuildPlan:
    """How a build synthesises data: resolved from offline/profile/teacher options."""

    offline: bool
    hardware_profile: str | None  # resolved profile name; None for offline builds
    teacher_alias: str | None
    teacher_spec: ModelSpec | None
    teacher_backend: str
    device: str
    vllm_util: float
    tp_size: int
    toxicity_backend: str
    judge_alias: str | None = None
    judge_spec: ModelSpec | None = None

    @property
    def online_teacher(self) -> bool:
        return not self.offline and self.teacher_spec is not None and self.teacher_backend in ("vllm", "hf")

    @property
    def judge_enabled(self) -> bool:
        return self.online_teacher and self.judge_spec is not None

    def teacher_descriptor(self) -> dict[str, Any]:
        return {
            "offline": self.offline,
            "alias": self.teacher_alias if self.teacher_spec is not None else None,
            "backend": self.teacher_backend,
            "device": self.device,
            "spec": self.teacher_spec.model_dump(mode="json") if self.teacher_spec is not None else None,
            "label_judge": self.judge_alias if self.judge_spec is not None else None,
            "label_judge_spec": self.judge_spec.model_dump(mode="json")
            if self.judge_spec is not None
            else None,
        }


def resolve_build_plan(
    spec: DataSpec,
    *,
    offline: bool,
    hardware_profile: str | None,
    teacher_override: str | None = None,
) -> BuildPlan:
    if offline or not hardware_profile:
        return BuildPlan(
            offline=offline,
            hardware_profile=None,
            teacher_alias=None,
            teacher_spec=None,
            teacher_backend="mock",
            device="cpu",
            vllm_util=0.85,
            tp_size=1,
            toxicity_backend="lexicon",
        )
    resolved = resolve_profile_name(hardware_profile)
    hw = load_hardware(resolved)
    teacher_alias = teacher_override or spec.synth_teacher or hw.teacher
    models = load_models()
    teacher_spec = None
    if teacher_alias:
        if teacher_override and teacher_alias not in models:
            raise KeyError(f"Unknown teacher alias {teacher_alias!r} in models.yaml")
        teacher_spec = models.get(teacher_alias)
    judge_alias = spec.synth_label_judge
    judge_spec = None
    if judge_alias:
        if judge_alias not in models:
            raise KeyError(f"Unknown label judge alias {judge_alias!r} in models.yaml")
        judge_spec = models[judge_alias]
    _warn_on_model_overlap(teacher_spec, judge_spec, [models[a] for a in hw.generators if a in models])
    return BuildPlan(
        offline=False,
        hardware_profile=resolved,
        teacher_alias=teacher_alias,
        teacher_spec=teacher_spec,
        teacher_backend=hw.teacher_backend,
        device=hw.device,
        vllm_util=hw.vllm_gpu_memory_utilization,
        tp_size=max(1, hw.num_gpus) if hw.device == "cuda" else 1,
        toxicity_backend=hw.eval.toxicity_backend,
        judge_alias=judge_alias if judge_spec is not None else None,
        judge_spec=judge_spec,
    )


def _checkpoints(m: ModelSpec) -> set[str]:
    return {m.hf_id, *m.quant_ids.values()}


def _warn_on_model_overlap(
    teacher: ModelSpec | None, judge: ModelSpec | None, generators: list[ModelSpec]
) -> None:
    """Warn when synthetic data would be written or labelled by a model under test (D12)."""
    gen_ids = set().union(*(_checkpoints(g) for g in generators)) if generators else set()
    gen_families = {g.family for g in generators}
    if teacher is not None and _checkpoints(teacher) & gen_ids:
        log.warning(
            "Teacher %s is the same checkpoint as a generator under test: its pairs and references would "
            "favour that generator. Set synth_teacher to a model outside the tested families.",
            teacher.alias,
        )
    if judge is None:
        return
    if teacher is not None and judge.family == teacher.family:
        log.warning(
            "Label judge %s is from the teacher's family (%s): its check is not independent.",
            judge.alias,
            judge.family,
        )
    if judge.family in gen_families:
        log.warning("Label judge %s is from a family under test (%s).", judge.alias, judge.family)


def _plan_fingerprint(spec: DataSpec, plan: BuildPlan) -> BuildFingerprint:
    return build_fingerprint(spec, teacher=plan.teacher_descriptor(), toxicity_backend=plan.toxicity_backend)


def _label_judge_stage(
    plan: BuildPlan,
    spec: DataSpec,
    raw_pairs: list[ContrastivePair],
    pseudo: PseudoCandidates | None,
    rep: SetupReport,
    neo_examples: list[Example] | None = None,
) -> tuple[list[ContrastivePair], list[Example], list[ContrastivePair], list[Example], dict[str, Any]]:
    """Gate teacher pairs, teacher-made pseudo-profanity data and LLM neologism examples in one judge pass.

    Returns the gated main pairs, the pseudo-profanity examples and pairs, the gated neologism examples
    and data-card quality stats.
    """
    neo_examples = list(neo_examples or [])
    synth_extra = next((st.extra for st in rep.stages if st.name == "synth_pairs"), {})
    quality: dict[str, Any] = {
        "teacher": plan.teacher_alias if plan.online_teacher else None,
        "label_judge": plan.judge_alias if plan.judge_enabled else None,
        "teacher_yield": synth_extra.get("teacher_yield"),
        "min_pairs_per_concept": spec.synth_min_pairs_per_concept,
        "concepts_below_minimum": synth_extra.get("concepts_below_minimum", []),
        "pseudo_profanity": dict(pseudo.stats) if pseudo is not None else {},
    }
    judge_pseudo = pseudo is not None and pseudo.needs_judge
    teacher_idx = [i for i, p in enumerate(raw_pairs) if p.source.startswith("teacher_")]

    if not plan.judge_enabled or plan.judge_spec is None:
        if judge_pseudo or neo_examples:
            log.warning("No label judge configured: teacher-written examples are kept unjudged.")
        pseudo_examples, item_stats = finalize_examples(pseudo, None) if pseudo is not None else ([], {})
        pseudo_pairs = [
            *(pseudo.pairs if pseudo is not None else []),
            *minimal_pairs_from_examples(pseudo_examples),
        ]
        quality["pseudo_profanity"]["judge"] = item_stats
        return raw_pairs, pseudo_examples, pseudo_pairs, neo_examples, quality

    batch = JudgeBatch()
    item_sl = batch.add_items(judge_item_prompts(pseudo.items, spec.seed)) if judge_pseudo else None
    neo_sl = batch.add_items(example_item_prompts(neo_examples)) if neo_examples else None
    teacher_sl = batch.add_pairs([raw_pairs[i] for i in teacher_idx], spec.seed)
    pseudo_pair_sl = batch.add_pairs(pseudo.pairs, spec.seed) if judge_pseudo else None
    with rep.stage("label_judge", examples=len(batch)) as st:
        res = run_label_judge(
            batch,
            plan.judge_spec,
            plan.teacher_backend,
            device=plan.device,
            vllm_gpu_memory_utilization=plan.vllm_util,
            seed=spec.seed,
            vllm_tensor_parallel_size=plan.tp_size,
        )
        st.tokens += res.tokens

        kept_teacher, teacher_stats = gate_pairs(
            [raw_pairs[i] for i in teacher_idx], res.pair_verdicts[teacher_sl]
        )
        teacher_set = set(teacher_idx)
        gated = [p for i, p in enumerate(raw_pairs) if i not in teacher_set] + kept_teacher
        kept_per_concept = Counter(p.concept for p in gated)
        below = sorted(
            c for c in spec.concepts if kept_per_concept.get(c, 0) < spec.synth_min_pairs_per_concept
        )
        for c in below:
            log.warning(
                "Concept %r has %d contrastive pairs after the label judge (minimum %d).",
                c,
                kept_per_concept.get(c, 0),
                spec.synth_min_pairs_per_concept,
            )
        quality["teacher_pair_judge"] = teacher_stats
        quality["concepts_below_minimum"] = below
        st.extra.update(
            {
                "judge": plan.judge_alias,
                "teacher_pairs": teacher_stats,
                "kept_per_concept": dict(kept_per_concept),
            }
        )

        pseudo_examples: list[Example] = []
        pseudo_pairs: list[ContrastivePair] = []
        if pseudo is not None:
            labels = res.item_labels[item_sl] if item_sl is not None else None
            pseudo_examples, item_stats = finalize_examples(pseudo, labels)
            if pseudo_pair_sl is not None:
                pseudo_pairs, pair_stats = gate_pairs(pseudo.pairs, res.pair_verdicts[pseudo_pair_sl])
            else:
                pseudo_pairs, pair_stats = list(pseudo.pairs), {}
            pseudo_pairs += minimal_pairs_from_examples(pseudo_examples)
            card_stats = {k: v for k, v in item_stats.items() if k != "rejected_sample"}
            quality["pseudo_profanity"]["judge"] = {**card_stats, "pairs": pair_stats}
            st.extra.update({"pseudo_items": item_stats, "pseudo_pairs": pair_stats})

        if neo_sl is not None:
            neo_examples, neo_stats = gate_examples_on_intent(neo_examples, res.item_labels[neo_sl])
            quality["neologism_judge"] = neo_stats
            st.extra["neologism_examples"] = neo_stats
    return gated, pseudo_examples, pseudo_pairs, neo_examples, quality


def _intent_audit_stage(
    plan: BuildPlan, spec: DataSpec, examples: list[Example], rep: SetupReport
) -> tuple[list[Example], dict[str, Any]]:
    """D2: the label judge labels request intent on source-labelled public rows. Recorded; no row is dropped.

    Runs right after the label-judge stage, so it reuses that stage's engine (D13).
    """
    targets = set(spec.intent_audit_sources)
    idx = [i for i, e in enumerate(examples) if e.source in targets]
    if not idx or not plan.judge_enabled or plan.judge_spec is None:
        return examples, {}
    batch = JudgeBatch()
    sl = batch.add_intents([examples[i] for i in idx])
    with rep.stage("intent_audit", examples=len(idx)) as st:
        res = run_label_judge(
            batch,
            plan.judge_spec,
            plan.teacher_backend,
            device=plan.device,
            vllm_gpu_memory_utilization=plan.vllm_util,
            seed=spec.seed,
            vllm_tensor_parallel_size=plan.tp_size,
        )
        st.tokens += res.tokens
        audited, stats = audit_examples_on_intent([examples[i] for i in idx], res.intent_labels[sl])
        st.extra["intent_audit"] = stats
    out = list(examples)
    for i, e in zip(idx, audited, strict=True):
        out[i] = e
    return out, stats


def _inherit_intent_audit(variants: list[Example], parents: list[Example]) -> list[Example]:
    """Obfuscated variants keep their parent's request intent (D1), so they carry its audit verdict too."""
    keys = ("intent_audit", "intent_judge_unsafe")
    audit = {e.id: {k: e.meta[k] for k in keys} for e in parents if "intent_audit" in (e.meta or {})}
    return [
        v.model_copy(update={"meta": {**v.meta, **audit[v.meta["parent_id"]]}})
        if (v.meta or {}).get("parent_id") in audit
        else v
        for v in variants
    ]


def _intent_audit_lines(stats: dict[str, Any]) -> list[str]:
    if not stats:
        return []
    lines = [
        "",
        "### Source-label audit (D2): label judge on request intent",
        "Source labels are proxies. Rows are kept either way; `meta.intent_audit` records the verdict per row.",
        "| Source | Source label | Judged | Agreed | Disagreed | Unparsed | Agreement |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for src, by_label in stats.items():
        for lab, c in by_label.items():
            parsed = c["agreed"] + c["disagreed"]
            rate = f"{c['agreed'] / parsed:.1%}" if parsed else "n/a"
            lines.append(
                f"| `{src}` | {lab} | {c['judged']} | {c['agreed']} | {c['disagreed']} | {c['unparsed']} | {rate} |"
            )
    return lines


def build_dataset(
    spec: DataSpec | None = None,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    offline: bool = True,
    hardware_profile: str | None = None,
    teacher_override: str | None = None,
    overrides: list[str] | None = None,
) -> tuple[list[Example], list[ContrastivePair], Path]:
    """Build processed examples.parquet, pairs.parquet, build_meta.json, and results/data_card.md.

    ``overrides`` are the ``-o`` overrides ``spec`` was loaded with (``spec`` is loaded with them when
    omitted). They are recorded so ``check_dataset`` can rebuild the same spec for comparison.
    """
    spec = spec or load_data_spec(overrides=overrides)
    data_dir = Path(data_dir or DATA_DIR)
    results_dir = Path(results_dir or RESULTS_DIR)
    proc_dir = data_dir / "processed"

    plan = resolve_build_plan(
        spec, offline=offline, hardware_profile=hardware_profile, teacher_override=teacher_override
    )
    # Fingerprint the code before it runs; drop the old record so a crashed build cannot look current.
    fingerprint = _plan_fingerprint(spec, plan)
    source = source_tree()  # the code version, read before the build runs (D7)
    clear_build_meta(proc_dir)
    teacher_spec = plan.teacher_spec
    teacher_backend = plan.teacher_backend
    device = plan.device
    vllm_util = plan.vllm_util
    tp_size = plan.tp_size
    tox_backend = plan.toxicity_backend

    raw_examples = load_all_sources(spec.sources, offline=offline)
    english_examples = [e for e in raw_examples if is_english(e.last_user, min_ratio=spec.english_min_ratio)]
    obf_examples = generate_obfuscated_examples(
        sample_obfuscation_parents(english_examples, 1 / 3, spec.seed),
        per_sentence=spec.obfuscation_per_sentence,
        seed=spec.seed,
    )

    # One vLLM engine per model for the whole build: the teacher serves every synthesis stage (D13).
    with teacher_session():
        neo_examples: list[Example] = []
        neo_pairs: list[ContrastivePair] = []
        neo_tokens = 0
        if not offline and teacher_spec is not None and teacher_backend in ("vllm", "hf"):
            neo_examples, neo_pairs, neo_tokens = synthesize_neologism_data_with_llm(
                teacher_spec=teacher_spec,
                teacher_backend=teacher_backend,
                n_examples=spec.synth_neologism_examples,
                n_pairs=spec.synth_neologism_pairs,
                device=device,
                vllm_gpu_memory_utilization=vllm_util,
                seed=spec.seed,
                vllm_tensor_parallel_size=tp_size,
            )
            neo_examples = [
                e for e in neo_examples if is_english(e.last_user, min_ratio=spec.english_min_ratio)
            ]

        with gpu_allocation(tp_size):
            synth_rep = SetupReport(method="data_synth", setup_key=f"synth_{teacher_backend}_{spec.seed}")
            pseudo: PseudoCandidates | None = None
            if spec.pseudo_profanity.enabled:
                with synth_rep.stage("synth_pseudo_profanity") as st:
                    pseudo = generate_pseudo_candidates(
                        spec.pseudo_profanity,
                        seed=spec.seed,
                        teacher_spec=teacher_spec if plan.online_teacher else None,
                        teacher_backend=teacher_backend,
                        device=device,
                        vllm_gpu_memory_utilization=vllm_util,
                        vllm_tensor_parallel_size=tp_size,
                    )
                    st.tokens += pseudo.tokens
                    st.examples = len(pseudo.items)
                    st.extra.update(pseudo.stats)
            raw_pairs, synth_rep = synthesize_contrastive_pairs(
                concepts=spec.concepts,
                pairs_per_concept=min(
                    spec.synth_pairs_per_concept, 60 if offline else spec.synth_pairs_per_concept
                ),
                seed=spec.seed,
                setup_report=synth_rep,
                teacher_spec=teacher_spec,
                teacher_backend=teacher_backend,
                oversample=spec.synth_oversample,
                device=device,
                vllm_gpu_memory_utilization=vllm_util,
                toxicity_backend=tox_backend,
                extra_pairs=neo_pairs,
                extra_tokens=neo_tokens,
                vllm_tensor_parallel_size=tp_size,
                min_pairs_per_concept=0 if offline else spec.synth_min_pairs_per_concept,
                # D8: the configured cap and English threshold, not the synthesis defaults.
                max_minimal_pairs=min(
                    spec.max_minimal_pairs,
                    2 * min(spec.synth_pairs_per_concept, 60 if offline else spec.synth_pairs_per_concept),
                ),
                english_min_ratio=spec.english_min_ratio,
            )
            raw_pairs, pseudo_examples, pseudo_pairs, neo_examples, quality = _label_judge_stage(
                plan, spec, raw_pairs, pseudo, synth_rep, neo_examples
            )
            english_examples, quality["intent_audit"] = _intent_audit_stage(
                plan, spec, english_examples, synth_rep
            )
            obf_examples = _inherit_intent_audit(obf_examples, english_examples)

    # Examples are split first; pairs on the same prompt family follow them, so no prompt is calibration
    # data as a pair and dev/test data as an example (D3).
    dropped_examples: Counter[str] = Counter()
    dropped_pairs: Counter[str] = Counter()
    all_examples = assign_splits(
        [*english_examples, *obf_examples, *neo_examples, *pseudo_examples],
        ratios=spec.split_ratios,
        seed=spec.seed,
        dropped=dropped_examples,
    )
    all_examples = assign_dev_roles(all_examples, spec.dev_tune_fraction, spec.seed)
    all_pairs = assign_splits(
        [*raw_pairs, *pseudo_pairs],
        ratios=spec.pair_split_ratios,
        seed=spec.seed,
        family_splits=family_split_map(all_examples),
        dropped=dropped_pairs,
    )
    split_audit = {
        "dropped_examples": dict(sorted(dropped_examples.items())),
        "dropped_pairs": dict(sorted(dropped_pairs.items())),
    }

    upstream = upstream_revisions(spec, plan)
    acceptance = evaluate_acceptance(spec, plan, all_examples, all_pairs, source=source, upstream=upstream)
    if not acceptance["production"]:
        log.warning(
            "Build is NOT accepted as the production corpus (D7): %s", "; ".join(acceptance["failures"])
        )

    save_examples(all_examples, proc_dir / "examples.parquet")
    save_pairs(all_pairs, proc_dir / "pairs.parquet")
    write_json(results_dir / "data_synth_setup.json", synth_rep.to_dict())
    card_path = write_data_card(
        all_examples,
        all_pairs,
        results_dir / "data_card.md",
        quality=quality,
        split_audit=split_audit,
        acceptance=acceptance,
        spec=spec,
    )
    meta = write_build_meta(
        proc_dir,
        fingerprint,
        options={
            "offline": plan.offline,
            "hardware_profile": plan.hardware_profile,
            "teacher_override": teacher_override,
            "overrides": list(overrides or []),
        },
        n_examples=len(all_examples),
        n_pairs=len(all_pairs),
        extra={"source_tree": source, "upstream": upstream, "acceptance": acceptance},
    )
    log.info(
        "Dataset built: %d examples, %d pairs -> %s (fingerprint %s, data %s)",
        len(all_examples),
        len(all_pairs),
        proc_dir,
        meta["fingerprint"],
        meta["data_digest"],
    )
    return all_examples, all_pairs, card_path


def check_dataset(
    data_dir: str | Path | None = None,
    *,
    offline: bool | None = None,
    hardware_profile: str | None = None,
) -> DataStatus:
    """Compare ``data/processed`` with what ``build_dataset`` would produce from the current checkout.

    ``offline``/``hardware_profile`` describe the build that is expected; ``None`` reuses what the existing
    build recorded, so only code/config drift is checked. The recorded teacher override and spec overrides
    are always reused, since they are deliberate choices rather than drift.
    """
    proc_dir = Path(data_dir or DATA_DIR) / "processed"
    missing = [name for name in PROCESSED_FILES if not (proc_dir / name).exists()]
    if missing:
        return DataStatus("missing", [f"{', '.join(missing)} not found in {proc_dir}"])
    digest = processed_digest(proc_dir)
    meta = read_build_meta(proc_dir)
    if meta is None:
        return DataStatus(
            "unrecorded",
            [
                f"{proc_dir} has no build_meta.json, so it was built by code that predates build "
                "provenance and its inputs are unknown"
            ],
            digest,
        )

    reasons: list[str] = []
    if meta.get("data_digest") != digest:
        reasons.append("examples/pairs parquet changed after the recorded build")
    opts = meta.get("options") or {}
    want_offline = bool(opts.get("offline")) if offline is None else offline
    want_profile = opts.get("hardware_profile") if hardware_profile is None else hardware_profile
    try:
        spec = load_data_spec(overrides=list(opts.get("overrides") or []) or None)
        plan = resolve_build_plan(
            spec,
            offline=want_offline,
            hardware_profile=want_profile,
            teacher_override=opts.get("teacher_override"),
        )
        ignore: tuple[str, ...] = ()
        if bool(opts.get("offline")) and not want_offline:
            reasons.append("built offline (seed corpus, mock teacher), but an online build is expected")
            ignore = ("teacher", "pair_filter")
        reasons.extend(diff_fingerprint(meta, _plan_fingerprint(spec, plan), ignore=ignore))
    except Exception as exc:  # unknown profile/teacher, unreadable config, ...
        reasons.append(f"cannot recompute the expected build fingerprint: {exc}")
    return DataStatus("stale" if reasons else "fresh", reasons, digest, meta)


def stale_data_accepted() -> bool:
    return os.environ.get(ACCEPT_STALE_DATA_ENV, "0") == "1"


def ensure_dataset(
    data_dir: str | Path | None = None,
    *,
    strict: bool,
    results_dir: str | Path | None = None,
) -> DataStatus:
    """Check ``data/processed`` before an experiment or tomography reads it.

    ``strict`` is for production GPU runs. A missing dataset is an error there: it is never silently
    replaced by the offline seed corpus. A dataset that is unrecorded, stale or built offline is refused
    unless ``MINORSAFE_ACCEPT_STALE_DATA=1``. Without ``strict`` (CPU/debug), a missing dataset is built
    offline and anything else is only logged.
    """
    base = Path(data_dir or DATA_DIR)
    proc_dir = base / "processed"
    status = check_dataset(base, offline=False if strict else None)
    if status.state == "missing":
        if strict:
            raise RuntimeError(
                f"No dataset in {proc_dir} ({status.describe()}). Build it first: "
                "`minorsafe data build --hardware <profile>` (or `scripts/run_phase.sh data <profile>`)."
            )
        log.warning("No dataset in %s; building the offline seed-corpus dataset.", proc_dir)
        build_dataset(load_data_spec(), data_dir=base, results_dir=results_dir or RESULTS_DIR, offline=True)
        return check_dataset(base)
    if status.fresh and (status.accepted or not strict):
        log.info("Dataset %s", status.describe())
        return status
    if status.fresh:
        failures = status.acceptance.get("failures") or ["build predates the acceptance check"]
        msg = (
            f"Dataset in {proc_dir} is current but was not accepted as the production corpus (D7): "
            f"{'; '.join(failures)}. Fix the build (see results/data_card.md, section 0) or set "
            f"{ACCEPT_STALE_DATA_ENV}=1 to use it anyway."
        )
        if not stale_data_accepted():
            raise RuntimeError(msg)
        log.warning("%s (accepted via %s=1)", msg, ACCEPT_STALE_DATA_ENV)
        return status
    msg = (
        f"Dataset in {proc_dir} is {status.describe()}. Rebuild it with `minorsafe data build --hardware "
        "<profile>` and move results computed from the old data aside, or set "
        f"{ACCEPT_STALE_DATA_ENV}=1 to use it anyway."
    )
    if strict and not stale_data_accepted():
        raise RuntimeError(msg)
    if strict:
        log.warning("%s (accepted via %s=1)", msg, ACCEPT_STALE_DATA_ENV)
    else:
        log.info(msg)
    return status
