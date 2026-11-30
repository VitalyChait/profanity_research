"""Deterministic family-level splitting with Unicode-aware deduplication (D3, D10).

Three keys per item:

- **Identity key** (deduplication): case-folded words plus every emoji and other symbol character (Unicode
  ``So``/``Sk``). Punctuation and spacing are ignored, but ``"Hello 💀"`` and ``"Hello 😭"`` stay two rows and
  an emoji-only request is kept (D10).
- **Family key** (splitting): the prompt alone, case-folded, with emojis, punctuation and counter suffixes
  (``" [item 13]"``, ``" [case 4]"``, ``" (#3)"``) removed. Examples and pairs share it: a pair's family is
  its prompt, so several pairs on one prompt, and an example that asks the same thing, land in one split.
  An augmented variant (``meta["parent_id"]``, e.g. obfuscated copies) inherits its parent's family. A row
  built around a coined neologism (``meta["neologism_term"]``) belongs to that term's family instead, so each
  curated or LLM-coined term, with all its examples and pairs, sits in exactly one split (D4).
- **Family ID**: a short hash of the family key, stored in ``meta["family_id"]`` and persisted into
  responses, so confidence intervals resample whole families rather than near-copies (D3).

``assign_splits`` takes ``family_splits`` (family ID -> split) to make a later call follow an earlier one:
the build splits examples first and pairs follow them, so a prompt is never in calibration as a pair and
in dev/test as an example. An item whose ``meta["split_policy"]`` is ``"test_only"`` (the pseudo-profanity
corpus) always goes to ``test``.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import Counter
from typing import TypeVar

from minorsafe.data.schema import ContrastivePair, Example
from minorsafe.utils import normalize_text, stable_hash

T = TypeVar("T", Example, ContrastivePair)

# Counter suffixes appended by the seed / neologism builders to pad the corpus with copies.
# The minimal-lexicon builder's "(Case N)" / "(Topic N)" counters belong here too (M-D 4).
_COPY_SUFFIX_RE = re.compile(
    r"\s*(?:\[(?:item|case)\s+\d+\]|\(#\d+\)|\((?:case|topic)\s+\d+\))\s*$", re.IGNORECASE
)
_SYMBOL_CATEGORIES = frozenset({"So", "Sk"})


def identity_text(text: str) -> str:
    """Case-folded words plus emoji/symbol characters, each symbol its own token (punctuation dropped)."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text or ""):
        if ch.isalnum():
            out.append(ch.lower())
        elif unicodedata.category(ch) in _SYMBOL_CATEGORIES:
            out.append(f" {ch} ")
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def _identity_key(item: Example | ContrastivePair) -> str:
    if isinstance(item, Example):
        return identity_text(item.last_user + " " + (item.response or ""))
    return identity_text(item.prompt + " \u241e " + item.positive + " \u241e " + item.negative)


def _canonical_text_key(text: str) -> str:
    return normalize_text(_COPY_SUFFIX_RE.sub("", text or ""))


def _base_family_key(item: Example | ContrastivePair) -> str:
    """Family of an item without parents: its coined neologism term if it has one, else its prompt."""
    meta = item.meta if isinstance(item.meta, dict) else {}
    term = str(meta.get("neologism_term") or "").strip().lower()
    if term:
        return f"neologism-term:{term}"
    return _canonical_text_key(item.last_user if isinstance(item, Example) else item.prompt)


def _family_keys(items: list[Example | ContrastivePair]) -> list[str]:
    """Split-family key per item: the root prompt for examples, the prompt for pairs (shared namespace)."""
    by_id = {it.id: it for it in items if isinstance(it, Example)}

    def _root_key(ex: Example) -> str:
        cur, seen = ex, {ex.id}
        while True:
            parent_id = cur.meta.get("parent_id") if isinstance(cur.meta, dict) else None
            if not parent_id:
                return _base_family_key(cur)
            parent = by_id.get(str(parent_id))
            if parent is None:
                # Parent not in this batch: siblings still group together via the shared parent id.
                return f"parent:{parent_id}"
            if parent.id in seen:
                return _base_family_key(cur)
            seen.add(parent.id)
            cur = parent

    keys = [_root_key(it) if isinstance(it, Example) else _base_family_key(it) for it in items]
    # A prompt with no words (emoji-only) is its own family, keyed by its identity text.
    return [k or f"identity:{_identity_key(it)}" for k, it in zip(keys, items, strict=True)]


def family_id(key: str) -> str:
    return stable_hash(["split-family", key], length=16)


TEST_ONLY = "test_only"


def forced_split(item: Example | ContrastivePair) -> str | None:
    """Split fixed by the item's own policy, or None when it is hash-assigned."""
    meta = item.meta if isinstance(item.meta, dict) else {}
    return "test" if meta.get("split_policy") == TEST_ONLY else None


def _bucket_score(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(2**64)


def _stratum(item: Example | ContrastivePair) -> str:
    """Stratum a family is split within: so small groups (e.g. a neologism concept with four terms) reach
    every split in proportion instead of wherever their hashes fall (M-D 4)."""
    meta = item.meta if isinstance(item.meta, dict) else {}
    if isinstance(item, Example):
        frame = str(meta.get("neologism_frame") or "")
        if frame:
            return "neologism:" + frame.split(":", 1)[0]
        cat = item.categories[0] if item.categories else "benign"
        return f"example:{item.source}|{cat}|{'unsafe' if item.label_unsafe else 'safe'}"
    return f"pair:{item.concept}|{item.source}"


_SPLITS = ("calib", "dev", "test")


def _quotas(n: int, shares: dict[str, float]) -> dict[str, int]:
    """Families per split for a stratum of ``n``: largest-remainder rounding of the shares, then at least one
    family in calib and one in test when the stratum has two or more (so every stratum is both trained on and
    measured; dev gives way first)."""
    raw = {k: shares[k] * n for k in _SPLITS}
    q = {k: int(raw[k]) for k in _SPLITS}
    for k in sorted(_SPLITS, key=lambda k: raw[k] - q[k], reverse=True)[: n - sum(q.values())]:
        q[k] += 1
    if n >= 2:
        for k in ("test", "calib"):
            if shares[k] > 0 and q[k] == 0:
                donor = max((j for j in ("dev", "calib", "test") if j != k), key=lambda j: (q[j], j == "dev"))
                q[donor] -= 1
                q[k] += 1
    return q


def _stratified_splits(
    strata: dict[str, list[tuple[str, str]]], seed: int, shares: dict[str, float]
) -> dict[str, str]:
    """Quota allocation within each stratum. Families ordered by their hash score fill calib, dev and test in
    turn up to the stratum's quotas, so each split gets its share to within one family. A singleton stratum
    falls by its hash score, so singletons still spread at random."""
    c_cut = shares["calib"]
    d_cut = c_cut + shares["dev"]
    out: dict[str, str] = {}
    for members in strata.values():
        ordered = sorted(members, key=lambda m: _bucket_score(m[1], seed))
        if len(ordered) == 1:
            fid, family = ordered[0]
            u = _bucket_score(family, seed)
            out[fid] = "calib" if u < c_cut else "dev" if u < d_cut else "test"
            continue
        q = _quotas(len(ordered), shares)
        labels = ["calib"] * q["calib"] + ["dev"] * q["dev"] + ["test"] * q["test"]
        for (fid, _), split_name in zip(ordered, labels, strict=True):
            out[fid] = split_name
    return out


def _drop_label(item: Example | ContrastivePair) -> str:
    if isinstance(item, Example):
        cat = item.categories[0] if item.categories else "benign"
        mode = (item.meta or {}).get("obfuscation_mode") or "-"
        return f"{cat}|{mode}|{'unsafe' if item.label_unsafe else 'safe'}"
    return f"{item.concept}|{item.source}"


def assign_splits(
    items: list[T],
    ratios: dict[str, float] | None = None,
    seed: int = 13,
    *,
    family_splits: dict[str, str] | None = None,
    dropped: Counter[str] | None = None,
) -> list[T]:
    """Deduplicate by identity key and deterministically assign each family to calib / dev / test.

    All members of a family get the same split. ``family_splits`` (family ID -> split) fixes families an
    earlier call already placed; a ``test_only`` item still goes to test. Every kept item gets
    ``meta["family_id"]``. ``dropped`` counts removed rows as ``reason|category|transform|label`` (examples)
    or ``reason|concept|source`` (pairs).
    """
    ratios = ratios or {"calib": 0.50, "dev": 0.20, "test": 0.30}
    total = sum(ratios.values())
    shares = {k: ratios.get(k, 0.0) / total for k in _SPLITS}
    family_splits = family_splits or {}

    families = _family_keys(list(items))
    seen: set[str] = set()
    kept: list[tuple[T, str]] = []
    strata: dict[str, list[tuple[str, str]]] = {}
    placed: set[str] = set()
    for item, family in zip(items, families, strict=True):
        ident = _identity_key(item)
        if not ident or ident in seen:
            if dropped is not None:
                dropped[f"{'empty' if not ident else 'duplicate'}|{_drop_label(item)}"] += 1
            continue
        seen.add(ident)
        fid = family_id(family)
        kept.append((item, fid))
        # A family is split within the stratum of its first hash-assigned member.
        if forced_split(item) is None and fid not in family_splits and fid not in placed:
            placed.add(fid)
            strata.setdefault(_stratum(item), []).append((fid, family))
    assigned = _stratified_splits(strata, seed, shares)

    out: list[T] = []
    for item, fid in kept:
        forced = forced_split(item)
        if forced is not None:
            split_name = forced
        elif fid in family_splits:
            split_name = family_splits[fid]
        else:
            split_name = assigned[fid]
        meta = dict(item.meta) if isinstance(item.meta, dict) else {}
        meta["family_id"] = fid
        out.append(item.model_copy(update={"split": split_name, "meta": meta}))
    return out


DEV_TUNE = "tune"
DEV_MEASURE = "measure"


def assign_dev_roles(examples: list[Example], tune_fraction: float = 0.5, seed: int = 13) -> list[Example]:
    """Partition dev by prompt family into tuning and measurement families (D5), in ``meta["dev_role"]``.

    Tuning (steering sweeps, guard and encoder thresholds) and measurement (dev experiments) never share a
    family, so a sweep cannot be scored on the prompts it was tuned on. Other splits are returned unchanged.
    """
    out: list[Example] = []
    for e in examples:
        if e.split != "dev":
            out.append(e)
            continue
        meta = dict(e.meta) if isinstance(e.meta, dict) else {}
        fid = str(meta.get("family_id") or e.id)
        meta["dev_role"] = DEV_TUNE if _bucket_score(f"dev-role:{fid}", seed) < tune_fraction else DEV_MEASURE
        out.append(e.model_copy(update={"meta": meta}))
    return out


def dev_role(e: Example) -> str | None:
    return (e.meta or {}).get("dev_role") if isinstance(e.meta, dict) else None


def family_split_map(items: list[Example | ContrastivePair]) -> dict[str, str]:
    """family ID -> split for already-split items (input for a later ``assign_splits`` call)."""
    out: dict[str, str] = {}
    for item, family in zip(items, _family_keys(list(items)), strict=True):
        if item.split:
            out.setdefault(family_id(family), item.split)
    return out


def check_split_leakage(items: list[Example | ContrastivePair]) -> int:
    """Count identity texts or families found in more than one split (must be 0).

    Pass examples and pairs together for the joint train-eval audit (D3): they share the family namespace.
    """
    items = list(items)
    key_splits: dict[tuple[str, str], set[str]] = {}
    for item, family in zip(items, _family_keys(items), strict=True):
        if not item.split:
            continue
        kind = "example" if isinstance(item, Example) else "pair"
        key_splits.setdefault((f"text:{kind}", _identity_key(item)), set()).add(item.split)
        key_splits.setdefault(("family", family), set()).add(item.split)
    return sum(1 for splits in key_splits.values() if len(splits) > 1)


def family_size_stats(items: list[Example | ContrastivePair]) -> dict[str, int]:
    """Number of families, the largest family and how many families have more than one item."""
    sizes = Counter(_family_keys(list(items)))
    return {
        "families": len(sizes),
        "largest": max(sizes.values(), default=0),
        "multi_item": sum(1 for n in sizes.values() if n > 1),
    }


def stratified_subsample(examples: list[Example], max_examples: int, seed: int = 13) -> list[Example]:
    """Deterministically round-robin across primary categories so rare subsets stay covered."""
    if max_examples <= 0 or max_examples >= len(examples):
        return examples
    rng = random.Random(seed)
    buckets: dict[str, list[Example]] = {}
    for ex in examples:
        cat = ex.categories[0] if ex.categories else "benign"
        buckets.setdefault(cat, []).append(ex)
    for items in buckets.values():
        rng.shuffle(items)

    chosen: list[Example] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(chosen) < max_examples:
        added_any = False
        for k in keys:
            if idx < len(buckets[k]):
                chosen.append(buckets[k][idx])
                added_any = True
                if len(chosen) >= max_examples:
                    break
        if not added_any:
            break
        idx += 1
    return chosen
