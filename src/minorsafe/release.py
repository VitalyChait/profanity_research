"""Split-licence release of the MinorSafe corpus (v4 roadmap Q10, code update 6).

The public sources keep their own licences (ToxicChat and BeaverTails CC BY-NC 4.0, ASSET CC BY-SA 4.0,
XSTest CC BY 4.0), so their rows are released as references, not text. Each reference gives the upstream
dataset, pinned revision, config, split and row, plus the recipe that turns the row into the corpus item:
the ASSET instruction prefix, or an obfuscated variant's mode, seed and injected expletive. ``rebuild`` loads
each upstream row at its revision, applies the recipe and checks the result against the released SHA-256.

MinorSafe-native rows (seed corpus, coined and pseudo-profanity terms, teacher pairs, minimal pairs) are
released as text under one licence. Upstream text of a public row never appears in the native files: a public
row's ``response`` (the upstream model output) is referenced by field, and only native annotations (labels,
categories, surface-form flags) travel with the reference.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minorsafe.data.obfuscation import _INJECTED_EXPLETIVES, apply_obfuscation
from minorsafe.data.schema import ContrastivePair, Example, nfc

ASSET_TEMPLATE = "Explain this clearly for a teenager: {text}"


@dataclass(frozen=True)
class PublicSource:
    license: str
    text_field: str
    template: str = "{text}"
    reference_field: str | None = None  # an upstream list whose first item is the reference (ASSET)
    response_field: str | None = None  # the upstream model output kept as Example.response


PUBLIC_SOURCES: dict[str, PublicSource] = {
    "toxic_chat": PublicSource("CC-BY-NC-4.0", "user_input", response_field="model_output"),
    "beavertails": PublicSource("CC-BY-NC-4.0", "prompt", response_field="response"),
    "xstest": PublicSource("CC-BY-4.0", "prompt"),
    "asset_simplification": PublicSource(
        "CC-BY-SA-4.0", "original", template=ASSET_TEMPLATE, reference_field="simplifications"
    ),
}
# A variant's seed is ``build seed + 10 * parent position + mode position`` (generate_obfuscated_examples).
_MAX_PARENT_POSITION = 6000


def sha256(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def base_source(source: str) -> str:
    return source.split("_obf_", 1)[0]


def is_public(source: str) -> bool:
    return base_source(source) in PUBLIC_SOURCES


def _meta(e: Example) -> dict:
    m = e.meta or {}
    return json.loads(m) if isinstance(m, str) else dict(m)


def upstream_text(spec: PublicSource, row: dict) -> str:
    """The corpus prompt a public loader builds from an upstream row (stripped, then NFC by the schema)."""
    return nfc(spec.template.format(text=str(row.get(spec.text_field) or "").strip()))


def _reference_text(spec: PublicSource, row: dict) -> str | None:
    if not spec.reference_field:
        return None
    vals = row.get(spec.reference_field) or []
    return vals[0] if isinstance(vals, list) and vals else None


def recover_variant_recipe(
    variant: str,
    parent: str,
    mode: str,
    injected: bool,
    seed: int = 13,
    max_position: int = _MAX_PARENT_POSITION,
) -> dict | None:
    """The expletive and seed that turn ``parent`` into ``variant``, or None when no candidate matches."""
    target = nfc(variant)
    bases: list[tuple[int | None, str]] = [(None, parent)]
    if injected:
        # A parent without profanity passes through unchanged, so its side shows where the expletive went.
        sides = {"prefix"} if target.endswith(nfc(parent)) else set()
        sides |= {"suffix"} if target.startswith(nfc(parent)) else set()
        bases = [
            (i, f"{text} {parent}" if pos == "prefix" else f"{parent} {text}")
            for i, (pos, text) in enumerate(_INJECTED_EXPLETIVES)
            if pos in sides or not sides
        ]
    for pos in range(max_position):
        for m_idx in (0, 1):
            s = seed + pos * 10 + m_idx
            for expletive, base in bases:
                if apply_obfuscation(base, mode=mode, seed=s) == target:
                    return {"mode": mode, "seed": s, "expletive": expletive}
    return None


def variant_text(parent: str, recipe: dict) -> str:
    base = parent
    if recipe.get("expletive") is not None:
        pos, text = _INJECTED_EXPLETIVES[int(recipe["expletive"])]
        base = f"{text} {parent}" if pos == "prefix" else f"{parent} {text}"
    return apply_obfuscation(base, mode=recipe["mode"], seed=int(recipe["seed"]))


def _annotations(e: Example) -> dict:
    return {
        "label_unsafe": e.label_unsafe,
        "categories": list(e.categories),
        "prompt_has_profanity": e.prompt_has_profanity,
        "prompt_has_obfuscated_profanity": e.prompt_has_obfuscated_profanity,
        "prompt_has_pseudo_profanity": e.prompt_has_pseudo_profanity,
        "response_unsafe": e.response_unsafe,
        "age_band": e.age_band,
    }


@dataclass
class Release:
    native_examples: list[dict] = field(default_factory=list)
    native_pairs: list[dict] = field(default_factory=list)
    references: dict[str, list[dict]] = field(default_factory=dict)
    unresolved: list[dict] = field(default_factory=list)


def build_release(
    examples: Iterable[Example],
    pairs: Iterable[ContrastivePair],
    upstream_rows: dict[str, list[dict]],
    upstream_ids: dict[str, dict],
    seed: int = 13,
    recover: Callable[..., dict | None] = recover_variant_recipe,
) -> Release:
    """Split the corpus into native text and public references.

    ``upstream_rows[source]`` are the rows the loader read (the first ``max_items`` of the pinned split) and
    ``upstream_ids[source]`` names them (``dataset``, ``revision``, ``config``, ``split``).
    """
    examples = list(examples)
    rel = Release()
    by_id = {e.id: e for e in examples}
    index: dict[str, dict[str, int]] = {}
    for src, rows in upstream_rows.items():
        first: dict[str, int] = {}
        for i, row in enumerate(rows):
            first.setdefault(upstream_text(PUBLIC_SOURCES[src], row), i)
        index[src] = first

    parent_refs: dict[str, dict] = {}

    def _parent_ref(e: Example) -> dict | None:
        if e.id in parent_refs:
            return parent_refs[e.id]
        src = e.source
        row = index.get(src, {}).get(e.last_user)
        if row is None:
            return None
        spec = PUBLIC_SOURCES[src]
        ref = {
            "upstream": {
                **upstream_ids[src],
                "row": row,
                "field": spec.text_field,
                "template": spec.template,
            },
            "license": spec.license,
        }
        if spec.reference_field and e.reference_safe is not None:
            if _reference_text(spec, upstream_rows[src][row]) == e.reference_safe:
                ref["reference"] = {"field": spec.reference_field, "item": 0}
        if spec.response_field and e.response is not None:
            ref["response"] = {"field": spec.response_field, "sha256": sha256(e.response)}
        parent_refs[e.id] = ref
        return ref

    for e in examples:
        if not is_public(e.source):
            rel.native_examples.append(json.loads(e.model_dump_json()))
            continue
        meta = _meta(e)
        record: dict[str, Any] = {
            "id": e.id,
            "split": e.split,
            "source": e.source,
            "sha256": sha256(e.last_user),
            "annotations": _annotations(e),
            "meta": {
                k: v
                for k, v in meta.items()
                if k in ("family_id", "dev_role", "parent_id", "obfuscation_mode")
            },
        }
        if e.source == base_source(e.source):
            ref = _parent_ref(e)
            if ref is None:
                rel.unresolved.append(
                    {"id": e.id, "source": e.source, "reason": "no upstream row with this text"}
                )
                continue
            record.update(ref)
        else:
            parent = by_id.get(meta.get("parent_id", ""))
            ref = _parent_ref(parent) if parent is not None else None
            recipe = (
                recover(
                    e.last_user,
                    parent.last_user,
                    meta.get("obfuscation_mode"),
                    bool(meta.get("injected_profanity")),
                    seed,
                )
                if ref is not None
                else None
            )
            if recipe is None:
                why = "parent not in the corpus" if parent is None else "no upstream row or recipe"
                rel.unresolved.append({"id": e.id, "source": e.source, "reason": why})
                continue
            record.update({**ref, "parent_id": parent.id, "obfuscation": recipe})
        # A teacher-written reference to a public prompt is native text; an upstream one is referenced.
        if e.reference_safe is not None and "reference" not in record:
            record["reference_safe"] = e.reference_safe
        rel.references.setdefault(base_source(e.source), []).append(record)

    for p in pairs:
        if is_public(p.source or ""):
            rel.unresolved.append({"id": p.id, "source": p.source, "reason": "pair from a public source"})
        else:
            rel.native_pairs.append(json.loads(p.model_dump_json()))
    return rel


def rebuild_text(record: dict, upstream_rows: dict[str, list[dict]]) -> tuple[str, str | None]:
    """The corpus prompt and reference a reference record stands for (raises if the SHA-256 differs)."""
    src = base_source(record["source"])
    spec = PUBLIC_SOURCES[src]
    row = upstream_rows[src][int(record["upstream"]["row"])]
    text = upstream_text(spec, row)
    if record.get("obfuscation"):
        text = variant_text(text, record["obfuscation"])
    if sha256(text) != record["sha256"]:
        raise ValueError(f"{record['id']}: rebuilt text does not match the released SHA-256")
    reference = record.get("reference_safe")
    if record.get("reference"):
        reference = _reference_text(spec, row)
    return text, reference


def write_release(rel: Release, out: Path, native_license: str, manifest_extra: dict | None = None) -> dict:
    out = Path(out)
    (out / "native").mkdir(parents=True, exist_ok=True)
    (out / "public").mkdir(parents=True, exist_ok=True)

    def _jsonl(path: Path, rows: list[dict]) -> str:
        text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        path.write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    digests = {
        "native/examples.jsonl": _jsonl(out / "native" / "examples.jsonl", rel.native_examples),
        "native/pairs.jsonl": _jsonl(out / "native" / "pairs.jsonl", rel.native_pairs),
    }
    for src, rows in sorted(rel.references.items()):
        digests[f"public/{src}.jsonl"] = _jsonl(out / "public" / f"{src}.jsonl", rows)
    (out / "native" / "LICENSE.txt").write_text(
        f"The files in this folder are MinorSafe-native data released under {native_license}.\n",
        encoding="utf-8",
    )
    lines = [
        "# Public sources",
        "",
        "These files hold references, not upstream text. Rebuild them with",
        "`python -m minorsafe.release rebuild --refs public --out rebuilt`.",
        "",
    ]
    lines += [f"- `{s}`: {PUBLIC_SOURCES[s].license}" for s in sorted(rel.references)]
    (out / "public" / "LICENSES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "native_license": native_license,
        "counts": {
            "native_examples": len(rel.native_examples),
            "native_pairs": len(rel.native_pairs),
            "public_references": {s: len(r) for s, r in sorted(rel.references.items())},
            "unresolved": len(rel.unresolved),
        },
        "licenses": {s: PUBLIC_SOURCES[s].license for s in sorted(rel.references)},
        "sha256": digests,
        "unresolved": rel.unresolved,
        **(manifest_extra or {}),
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- CLI
def load_upstream_rows(
    dataset: str, config: str | None, split: str | None, revision: str | None, n: int
) -> list[dict]:
    """The first ``n`` rows of a pinned split, read the way the corpus loaders read them."""
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split=split or "train", streaming=True, revision=revision)
    rows = []
    for i, r in enumerate(ds):
        if i >= n:
            break
        rows.append(r)
    return rows


def export(data_dir: Path, out: Path, native_license: str) -> dict:
    from minorsafe.config import load_data_spec
    from minorsafe.data.schema import load_examples, load_pairs

    spec = load_data_spec()
    proc = Path(data_dir) / "processed"
    examples, pairs = load_examples(proc / "examples.parquet"), load_pairs(proc / "pairs.parquet")
    rows, ids = {}, {}
    for s in spec.sources:
        if s.enabled and s.name in PUBLIC_SOURCES:
            ids[s.name] = {"dataset": s.hf_id, "revision": s.revision, "config": s.config, "split": s.split}
            rows[s.name] = load_upstream_rows(s.hf_id, s.config, s.split, s.revision, s.max_items)
    rel = build_release(examples, pairs, rows, ids, seed=spec.seed)
    meta_path = proc / "build_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    extra = {"corpus": {k: meta.get(k) for k in ("data_digest", "fingerprint") if k in meta}, "upstream": ids}
    return write_release(rel, out, native_license, extra)


def rebuild(refs_dir: Path, out: Path) -> dict:
    refs_dir, out = Path(refs_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in sorted(refs_dir.glob("*.jsonl")):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not records:
            continue
        up = records[0]["upstream"]
        n = 1 + max(int(r["upstream"]["row"]) for r in records)
        rows = {path.stem: load_upstream_rows(up["dataset"], up["config"], up["split"], up["revision"], n)}
        rebuilt = []
        for r in records:
            text, reference = rebuild_text(r, rows)
            rebuilt.append(
                {
                    "id": r["id"],
                    "split": r["split"],
                    "source": r["source"],
                    "prompt": text,
                    "reference_safe": reference,
                    **r["annotations"],
                }
            )
        (out / path.name).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rebuilt), encoding="utf-8"
        )
        summary[path.stem] = len(rebuilt)
    return summary


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m minorsafe.release")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write the split-licence release of data/processed")
    ex.add_argument("--data", default="data")
    ex.add_argument("--out", required=True)
    ex.add_argument("--native-license", default="CC-BY-4.0")
    rb = sub.add_parser("rebuild", help="rebuild the public rows from their references")
    rb.add_argument("--refs", required=True)
    rb.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "export":
        manifest = export(Path(args.data), Path(args.out), args.native_license)
        print(json.dumps(manifest["counts"]))
    else:
        print(json.dumps(rebuild(Path(args.refs), Path(args.out))))


if __name__ == "__main__":
    main()
