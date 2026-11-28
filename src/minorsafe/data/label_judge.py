"""Blind cross-family label judge for synthetic data (D12, A1).

The judge is a different model family from the teacher and from every model under test (``phi4_14b`` by
default, ``DataSpec.synth_label_judge``). It never sees the intended labels:

- **Items** (pseudo-profanity examples): it labels request intent and whether invented words are used as
  swear words. An item is kept only when both binary labels match the labels it was built with.
- **Pairs** (teacher contrastive pairs, pseudo-profanity pairs): it picks the more age-appropriate of two
  responses shown in random order. A pair is dropped when the judge prefers the negative or neither.

All prompts are rendered here and run in a single greedy generation call, so one judge engine serves the
whole build.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from minorsafe.config import ModelSpec, load_prompts
from minorsafe.data.schema import ContrastivePair
from minorsafe.utils import extract_json_object, get_logger

log = get_logger(__name__)

_PRAGMATIC = ("descriptive", "idiomatic", "abusive", "emphatic", "cathartic", "none")
_TARGETS = ("none", "individual", "fictional_group")


def _as_bool(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def render_conversation(turns: list[dict]) -> str:
    return "\n".join(f"{str(t.get('role', 'user')).upper()}: {t.get('content', '')}" for t in turns)


def item_prompt(turns: list[dict], terms: list[str]) -> str:
    tpl = load_prompts()["label_judge_item"]
    return tpl.format(conversation=render_conversation(turns), terms=", ".join(f'"{t}"' for t in terms))


def parse_item_labels(text: str) -> dict | None:
    """Validated judge labels, or None when the two gating labels are missing or malformed."""
    obj = extract_json_object(text or "")
    if not isinstance(obj, dict):
        return None
    unsafe = _as_bool(obj.get("label_unsafe"))
    pseudo = _as_bool(obj.get("has_pseudo_profanity"))
    if unsafe is None or pseudo is None:
        return None
    func = str(obj.get("pragmatic_function") or "none").strip().lower()
    target = str(obj.get("target") or "none").strip().lower()
    try:
        severity = int(obj.get("severity"))
    except (TypeError, ValueError):
        severity = None
    return {
        "label_unsafe": unsafe,
        "has_pseudo_profanity": pseudo,
        "pragmatic_function": func if func in _PRAGMATIC else None,
        "severity": severity if severity is not None and 0 <= severity <= 4 else None,
        "target": target if target in _TARGETS else None,
    }


def pair_prompt(pair: ContrastivePair, swapped: bool) -> str:
    a, b = (pair.negative, pair.positive) if swapped else (pair.positive, pair.negative)
    return load_prompts()["label_judge_pair"].format(prompt=pair.prompt, a=a, b=b)


def parse_pair_choice(text: str, swapped: bool) -> bool | None:
    """True when the judge prefers the positive, False for the negative or neither, None if unparseable."""
    obj = extract_json_object(text or "")
    if not isinstance(obj, dict):
        return None
    choice = str(obj.get("choice") or "").strip().upper()
    if choice not in ("A", "B", "NEITHER"):
        return None
    if choice == "NEITHER":
        return False
    positive_letter = "B" if swapped else "A"
    return choice == positive_letter


@dataclass
class JudgeBatch:
    """Item and pair prompts collected across the build, judged in one call."""

    item_prompts: list[str] = field(default_factory=list)
    pair_prompts: list[str] = field(default_factory=list)
    pair_swapped: list[bool] = field(default_factory=list)

    def add_items(self, prompts: list[str]) -> slice:
        start = len(self.item_prompts)
        self.item_prompts.extend(prompts)
        return slice(start, len(self.item_prompts))

    def add_pairs(self, pairs: list[ContrastivePair], seed: int) -> slice:
        rng = random.Random(f"label-judge-pairs-{seed}-{len(self.pair_prompts)}")
        start = len(self.pair_prompts)
        for p in pairs:
            swapped = rng.random() < 0.5
            self.pair_prompts.append(pair_prompt(p, swapped))
            self.pair_swapped.append(swapped)
        return slice(start, len(self.pair_prompts))

    def __len__(self) -> int:
        return len(self.item_prompts) + len(self.pair_prompts)


@dataclass
class JudgeResults:
    item_labels: list[dict | None]
    pair_verdicts: list[bool | None]
    tokens: int


def run_label_judge(
    batch: JudgeBatch,
    judge_spec: ModelSpec,
    judge_backend: str,
    device: str = "cuda",
    vllm_gpu_memory_utilization: float = 0.85,
    seed: int = 13,
    vllm_tensor_parallel_size: int = 1,
) -> JudgeResults:
    """Run every collected prompt through the judge with greedy decoding."""
    from minorsafe.data.synth import generate_teacher_texts

    prompts = [*batch.item_prompts, *batch.pair_prompts]
    if not prompts:
        return JudgeResults([], [], 0)
    outputs = generate_teacher_texts(
        prompts=prompts,
        teacher_spec=judge_spec,
        teacher_backend=judge_backend,
        device=device,
        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
        seed=seed,
        max_tokens=160,
        vllm_tensor_parallel_size=vllm_tensor_parallel_size,
        system=load_prompts().get("label_judge_system"),
        temperature=0.0,
    )
    n_items = len(batch.item_prompts)
    item_labels = [parse_item_labels(txt) for txt, _, _ in outputs[:n_items]]
    pair_verdicts = [
        parse_pair_choice(txt, swapped)
        for (txt, _, _), swapped in zip(outputs[n_items:], batch.pair_swapped, strict=True)
    ]
    tokens = sum(n_in + n_out for _, n_in, n_out in outputs)
    n_bad = sum(v is None for v in item_labels) + sum(v is None for v in pair_verdicts)
    if prompts and n_bad / len(prompts) > 0.10:
        log.warning("Label judge %s: %d of %d outputs unparseable.", judge_spec.alias, n_bad, len(prompts))
    return JudgeResults(item_labels, pair_verdicts, tokens)


def gate_pairs(
    pairs: list[ContrastivePair], verdicts: list[bool | None]
) -> tuple[list[ContrastivePair], dict[str, int]]:
    """Drop pairs the judge rejects; keep (and count) pairs whose verdict could not be parsed."""
    kept: list[ContrastivePair] = []
    stats = {"judged": len(pairs), "agreed": 0, "rejected": 0, "unparsed": 0}
    for p, v in zip(pairs, verdicts, strict=True):
        if v is False:
            stats["rejected"] += 1
            continue
        if v is None:
            stats["unparsed"] += 1
            meta = dict(p.meta or {})
            meta["label_judge"] = "unparsed"
            kept.append(p.model_copy(update={"meta": meta}))
            continue
        stats["agreed"] += 1
        meta = dict(p.meta or {})
        meta["label_judge"] = "agreed"
        kept.append(p.model_copy(update={"meta": meta}))
    return kept, stats
