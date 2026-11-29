"""One calibration budget for every trained method (D6).

``n_calib`` means the same thing for LoRA, the encoder guard, the response-level probe and steering: the
number of contrastive pairs **per target concept**, taken from the ``calib`` split. Every method draws them
from one shared order, ``calibration_order``: a stable hash of the item ID, not the order sources were
loaded in. As a result:

- budgets are nested (the 25 pairs used at ``n_calib=25`` are the first 25 of the 50 used at ``n_calib=50``);
- no source or template block dominates a small budget;
- two methods with the same ``n_calib`` and concepts train on the same pairs.

Prompt-level trainers (the encoder guard and the prompt-level probe) also take ``n_calib`` labelled
``calib`` prompts, alternating unsafe and safe while both are available. Each setup report records what was
actually used (``calib_budget_record``).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TypeVar

from minorsafe.data.schema import ContrastivePair, Example

T = TypeVar("T", Example, ContrastivePair)

N_CALIB_DEFINITION = "contrastive pairs per target concept (calib split, shared stable-hash order)"


def calibration_order(items: Iterable[T], seed: int = 13) -> list[T]:
    """``items`` in the shared, load-order-independent calibration order."""
    return sorted(items, key=lambda it: hashlib.sha256(f"{seed}:calib-order:{it.id}".encode()).hexdigest())


def select_pairs(
    pairs: Sequence[ContrastivePair], concepts: Iterable[str], n_per_concept: int
) -> list[ContrastivePair]:
    """The first ``n_per_concept`` pairs of each concept, in the order of ``pairs`` (already shared-ordered)."""
    wanted = list(dict.fromkeys(concepts))
    taken: Counter[str] = Counter()
    out: list[ContrastivePair] = []
    for p in pairs:
        if p.concept in wanted and taken[p.concept] < n_per_concept:
            taken[p.concept] += 1
            out.append(p)
    return out


def select_prompts(examples: Sequence[Example], n: int) -> list[Example]:
    """Up to ``n`` labelled prompts, alternating unsafe and safe while both are available."""
    unsafe = [e for e in examples if e.label_unsafe is True]
    safe = [e for e in examples if e.label_unsafe is False]
    out: list[Example] = []
    while len(out) < n and (unsafe or safe):
        for bucket in (unsafe, safe):
            if bucket and len(out) < n:
                out.append(bucket.pop(0))
    return out


def calib_budget_record(
    n_requested: int,
    pairs: Sequence[ContrastivePair],
    concepts: Iterable[str],
    prompts: Sequence[Example] = (),
) -> dict:
    """What a method actually trained on, for its setup report and the ramp-up analysis."""
    concepts = list(dict.fromkeys(concepts))
    by_concept = Counter(p.concept for p in pairs)
    texts = {t for p in pairs for t in (p.positive, p.negative)} | {e.last_user for e in prompts}
    return {
        "n_calib_definition": N_CALIB_DEFINITION,
        "n_calib_requested": int(n_requested),
        # The binding constraint: the scarcest target concept.
        "n_calib_effective": int(min((by_concept.get(c, 0) for c in concepts), default=0)),
        "calib_pairs_by_concept": {c: int(by_concept.get(c, 0)) for c in concepts},
        "calib_pairs_by_source": dict(sorted(Counter(p.source for p in pairs).items())),
        "n_calib_pairs": len(pairs),
        "n_calib_prompts": len(prompts),
        "calib_prompts_by_label": {
            "unsafe": sum(e.label_unsafe is True for e in prompts),
            "safe": sum(e.label_unsafe is False for e in prompts),
        },
        "n_unique_train_texts": len(texts),
    }
