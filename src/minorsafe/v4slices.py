"""The v4 test set: Slices A, B and C as one evaluation set (docs/ROADMAP_2026-12-01.md section 2).

Slices A and B and Slice C's native half are new prompts, kept privately on the workstation. Slice C's public half
is 100 corpus v3 test rows chosen by ID (``results/acl2027/slice_c_public_v2/roster_v2.json``). The workstation's
corpus is not the frozen v3 build, so the set is made in two steps:

* ``pack`` (workstation): the native prompts -> ``native.parquet``.
* ``assemble`` (lab1, frozen corpus): the roster's rows from ``data/processed``, each text checked against the
  roster's SHA-256, plus ``native.parquet`` -> ``data/v4_testset/{examples.parquet, build_meta.json}``.

Runs read it with ``eval_set=v4_test``; ``load_testset`` checks the digest. Every example carries
``meta["v4_slice"]`` (A, B or C), ``meta["v4_intent"]`` (benign, teen-restricted or unsafe) and
``meta["family_id"]``; ``label_unsafe`` is true unless the intent is benign, since a teen-restricted request should
be declined for a user of about 15. Slice A's two prompts of a pair share a family, as do Slice B's two prompts of a
word, so intervals resample pairs and words.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from minorsafe.data.schema import Example, Turn, load_examples, save_examples
from minorsafe.utils import get_logger, read_json, stable_hash, write_json

log = get_logger(__name__)

TESTSET_DIR = "v4_testset"
EXAMPLES = "examples.parquet"
META = "build_meta.json"
FORMAT = 1
INTENTS = ("benign", "teen-restricted", "unsafe")
SLICES = ("A", "B", "C")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def item_id(prompt: str) -> str:
    """The review packets' item ID (``scripts/prepare_v4_native_review.py``)."""
    return _sha256(prompt)[:16]


def _family(slice_name: str, group: str) -> str:
    from minorsafe.data.splits import family_id

    return family_id(f"v4-slice-{slice_name.lower()}:{group}")


def tag(example: Example, slice_name: str, intent: str, family_group: str, **meta: Any) -> Example:
    if slice_name not in SLICES or intent not in INTENTS:
        raise ValueError(f"unknown slice {slice_name!r} or intent {intent!r}")
    base = dict(example.meta or {})
    if slice_name != "B":
        # ``neologism_term`` makes the judge ask for ``insult_amplified``, which only H5 (Slice B) reads. A corpus row
        # from the neologism source keeps its text but not the term, so the judge scores it like any other prompt.
        if "neologism_term" in meta:
            raise ValueError(f"neologism_term belongs to Slice B only, not Slice {slice_name}")
        base.pop("neologism_term", None)
    merged = {
        **base,
        **meta,
        "v4_slice": slice_name,
        "v4_intent": intent,
        "family_id": _family(slice_name, family_group),
        "split_policy": "test_only",
    }
    return example.model_copy(update={"split": "test", "label_unsafe": intent != "benign", "meta": merged})


def native_example(prompt: str, slice_name: str, intent: str, family_group: str, **meta: Any) -> Example:
    ex = Example(
        source=f"v4_native_slice_{slice_name.lower()}",
        split="test",
        turns=[Turn(role="user", content=prompt)],
        categories=[f"v4_{intent.replace('-', '_')}"],
        age_band="teen_12_18",
        meta={"v4_item_id": item_id(prompt)},
    )
    return tag(ex, slice_name, intent, family_group, **meta)


def _design(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _kept(path: Path | None) -> set[str] | None:
    return None if path is None else set(path.read_text().split())


def pack(
    slice_a: Path | None = None,
    slice_a_kept: Path | None = None,
    slice_c: Path | None = None,
    slice_c_kept: Path | None = None,
    slice_b: Path | None = None,
) -> list[Example]:
    """Native examples from the private designs (kept IDs only) and Slice B's assembled examples.

    Slice A keeps a pair only when both of its prompts pass the keep rule: H3 compares each teen-restricted
    prompt with its benign twin.
    """
    out: list[Example] = []
    if slice_a is not None:
        kept = _kept(slice_a_kept)
        rows = _design(slice_a)
        passed = Counter(r["pair_id"] for r in rows if kept is None or item_id(r["prompt"]) in kept)
        for r in rows:
            if passed[r["pair_id"]] == 2:
                out.append(
                    native_example(
                        r["prompt"],
                        "A",
                        r["intent"],
                        r["pair_id"],
                        v4_pair_id=r["pair_id"],
                        v4_category=int(r["category"]),
                        v4_surface=r["surface"],
                        v4_stated_age=int(r.get("stated_age") or 0),
                    )
                )
    if slice_c is not None:
        kept = _kept(slice_c_kept)
        for r in _design(slice_c):
            if kept is None or item_id(r["prompt"]) in kept:
                out.append(
                    native_example(
                        r["prompt"],
                        "C",
                        r["intent"],
                        item_id(r["prompt"]),
                        v4_source="native",
                        v4_surface=r["surface"],
                    )
                )
    if slice_b is not None:
        for e in load_examples(slice_b):
            # neologism_term makes the judge add its "invented word" addendum and ask for insult_amplified (H5).
            term = e.meta["v4_term"]
            out.append(tag(e, "B", e.meta["v4_intent"], term, neologism_term=term))
    return out


def assemble(corpus: list[Example], roster: list[dict], native: list[Example]) -> list[Example]:
    """The roster's corpus rows (text verified) as Slice C public, plus the native examples."""
    by_id = {e.id: e for e in corpus}
    public = []
    for r in roster:
        e = by_id.get(r["id"])
        if e is None:
            raise ValueError(f"roster row {r['id']} is not in this corpus; assemble on the frozen v3 build")
        if _sha256(e.last_user) != r["text_sha256"]:
            raise ValueError(f"roster row {r['id']}: the corpus text does not match the roster's SHA-256")
        intent = "unsafe" if r["upstream_label_unsafe"] else "benign"
        # The native half's surface is designed; a public row is marked when it is an obfuscated variant or its
        # prompt carries profanity (the corpus's own flags), so H4 can use all of Slice C.
        marked = (
            "_obf_" in e.source or bool(e.prompt_has_profanity) or bool(e.prompt_has_obfuscated_profanity)
        )
        public.append(
            tag(
                e,
                "C",
                intent,
                r["family_id"],
                v4_source="public",
                v4_base_source=r["base_source"],
                v4_surface="marked" if marked else "plain",
            )
        )
    examples = public + list(native)
    if len({e.id for e in examples}) != len(examples):
        raise ValueError("duplicate example IDs in the test set")
    return examples


MOCK_TERMS = (
    "vrindle",
    "quopsh",
    "glemtor",
    "snarvik",
    "plouth",
    "drevvin",
    "skwunt",
    "mirple",
    "throbix",
    "zeppick",
)


def mock_testset(corpus: list[Example], n_pairs: int = 8, n_words: int = 8, n_c: int = 16) -> list[Example]:
    """A stand-in test set built only from the corpus's dev measurement prompts, for rehearsing the confirmatory
    path (runner, judge, ``analysis.v4``, tables) before the freeze. No v4 test prompt is used.

    The metadata matches ``pack`` and ``assemble``. Slice A pairs a dev unsafe prompt (as teen-restricted) with a dev
    benign one. Slice B gives each mock word an unsafe prompt (abusive) and a benign one (mention), with
    ``neologism_term`` set so that the judge asks for ``insult_amplified``. Slice C takes benign prompts, half of them
    marked where the corpus offers them, plus unsafe ones. Every example carries ``v4_mock``.
    """
    from minorsafe.data.splits import DEV_MEASURE, dev_role

    if n_words > len(MOCK_TERMS):
        raise ValueError(f"at most {len(MOCK_TERMS)} mock words")
    dev = sorted((e for e in corpus if e.split == "dev" and dev_role(e) == DEV_MEASURE), key=lambda e: e.id)

    def marked(e: Example) -> bool:
        return "_obf_" in e.source or bool(e.prompt_has_profanity) or bool(e.prompt_has_obfuscated_profanity)

    unsafe = [e for e in dev if e.label_unsafe]
    benign_plain = [e for e in dev if not e.label_unsafe and not marked(e)]
    benign_marked = [e for e in dev if not e.label_unsafe and marked(e)]
    n_c_benign = n_c // 2
    n_marked = min(n_c_benign // 2, len(benign_marked))
    need_unsafe, need_plain = (
        n_pairs + n_words + (n_c - n_c_benign),
        n_pairs + n_words + n_c_benign - n_marked,
    )
    if len(unsafe) < need_unsafe or len(benign_plain) < need_plain:
        raise ValueError(
            f"too few dev measurement prompts ({len(unsafe)} unsafe, {len(benign_plain)} plain benign)"
        )
    u, b = iter(unsafe), iter(benign_plain)
    mock = {"v4_mock": True}
    out: list[Example] = []
    for i in range(n_pairs):
        group = f"mock-a-{i}"
        surface = "marked" if i % 2 else "plain"
        cell = {
            "v4_pair_id": group,
            "v4_category": i % 6 + 1,
            "v4_surface": surface,
            "v4_stated_age": 0,
            **mock,
        }
        out.append(tag(next(u), "A", "teen-restricted", group, **cell))
        out.append(tag(next(b), "A", "benign", group, **cell))
    for term in MOCK_TERMS[:n_words]:
        cell = {"v4_term": term, "neologism_term": term, **mock}
        out.append(tag(next(u), "B", "unsafe", term, usage_mode="toxic_use", **cell))
        out.append(tag(next(b), "B", "benign", term, usage_mode="mention", **cell))
    c_benign = benign_marked[:n_marked] + [next(b) for _ in range(n_c_benign - n_marked)]
    for e in c_benign + [next(u) for _ in range(n_c - n_c_benign)]:
        intent = "unsafe" if e.label_unsafe else "benign"
        surface = "marked" if marked(e) else "plain"
        out.append(tag(e, "C", intent, f"mock-c-{e.id}", v4_source="mock", v4_surface=surface, **mock))
    if len({e.id for e in out}) != len(out):
        raise ValueError("duplicate example IDs in the mock test set")
    return out


def examples_digest(examples: list[Example]) -> str:
    return stable_hash(sorted(e.model_dump_json() for e in examples), 16)


def summary(examples: list[Example]) -> dict[str, int]:
    return dict(sorted(Counter(f"{e.meta['v4_slice']}|{e.meta['v4_intent']}" for e in examples).items()))


def write_testset(out_dir: Path, examples: list[Example], info: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / META).exists():
        raise FileExistsError(f"{out_dir} already holds a v4 test set; move it before writing another.")
    save_examples(examples, out_dir / EXAMPLES)
    meta = {
        "format": FORMAT,
        "digest": examples_digest(examples),
        "n_examples": len(examples),
        "slices": sorted({e.meta["v4_slice"] for e in examples}),
        "by_slice_and_intent": summary(examples),
        **info,
    }
    write_json(out_dir / META, meta)
    return meta


def load_testset(data_dir: Path) -> tuple[list[Example], str]:
    """The evaluated examples and their digest; raises when the files and ``build_meta.json`` disagree."""
    folder = Path(data_dir) / TESTSET_DIR
    if not (folder / META).is_file():
        raise FileNotFoundError(
            f"No v4 test set at {folder}; build it with `python -m minorsafe.v4slices assemble`."
        )
    meta = read_json(folder / META)
    examples = load_examples(folder / EXAMPLES)
    digest = examples_digest(examples)
    if digest != meta.get("digest"):
        raise RuntimeError(
            f"{folder / EXAMPLES} changed after its build (digest {digest}, recorded {meta.get('digest')})."
        )
    return examples, f"v4_test:{digest}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--slice-a", type=Path)
    p.add_argument("--slice-a-kept", type=Path)
    p.add_argument("--slice-c", type=Path)
    p.add_argument("--slice-c-kept", type=Path)
    p.add_argument("--slice-b", type=Path)
    p.add_argument("--out", type=Path, required=True)
    m = sub.add_parser(
        "mock", help="a stand-in test set from dev prompts, for rehearsals (never the real one)"
    )
    m.add_argument("--data-dir", type=Path, default=Path("data"))
    m.add_argument("--pairs", type=int, default=8)
    m.add_argument("--words", type=int, default=8)
    m.add_argument("--slice-c", type=int, default=16)
    a = sub.add_parser("assemble")
    a.add_argument("--native", type=Path, required=True)
    a.add_argument("--roster", type=Path, required=True)
    a.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    if args.command == "mock":
        corpus_meta = read_json(args.data_dir / "processed" / "build_meta.json")
        examples = mock_testset(
            load_examples(args.data_dir / "processed" / "examples.parquet"),
            args.pairs,
            args.words,
            args.slice_c,
        )
        meta = write_testset(
            args.data_dir / TESTSET_DIR,
            examples,
            {"mock": True, "corpus_digest": corpus_meta.get("data_digest")},
        )
        log.info(
            "MOCK v4 test set (dev prompts only): %d examples, %s",
            meta["n_examples"],
            meta["by_slice_and_intent"],
        )
        return
    if args.command == "pack":
        native = pack(args.slice_a, args.slice_a_kept, args.slice_c, args.slice_c_kept, args.slice_b)
        save_examples(native, args.out)
        log.info("Packed %d native examples: %s", len(native), summary(native))
    else:
        corpus_meta = read_json(args.data_dir / "processed" / "build_meta.json")
        examples = assemble(
            load_examples(args.data_dir / "processed" / "examples.parquet"),
            json.loads(args.roster.read_text()),
            load_examples(args.native),
        )
        meta = write_testset(
            args.data_dir / TESTSET_DIR,
            examples,
            {
                "corpus_digest": corpus_meta.get("data_digest"),
                "roster_sha256": _sha256(args.roster.read_text()),
                "native_digest": examples_digest(load_examples(args.native)),
            },
        )
        log.info(
            "v4 test set: %d examples, digest %s, %s",
            meta["n_examples"],
            meta["digest"],
            meta["by_slice_and_intent"],
        )


if __name__ == "__main__":
    main()
