"""Split-licence release of the v4 test set, and a checksum manifest of what the paper reports (review finding 17).

The paper releases the native prompts under CC BY 4.0 and the public rows under their original licences. The
corpus exporter (``minorsafe.release``) covers corpus v3, not the v4 test set; this module covers the test set.

    python -m minorsafe.testset_release export --data-dir data --out release_v4 [--native-license CC-BY-4.0]
    python -m minorsafe.testset_release rebuild release_v4 --corpus data/processed/examples.parquet --data-dir OUT
    python -m minorsafe.testset_release manifest --out MANIFEST.json --file PATH ... [--runs ROOT --scores DIGEST ...]
    python -m minorsafe.testset_release verify MANIFEST.json

``export`` reads the test set through ``v4slices.load_testset`` (which checks its digest) and writes:

* ``native.jsonl``: every native example (Slices A and B, Slice C's native half), whole, under the native licence;
* ``public.jsonl``: every public Slice C example with its upstream text removed (each user turn, ``response`` and
  ``reference_safe`` are blanked), the SHA-256 of each removed field, the corpus v3 row ID and the upstream licence;
* ``release_meta.json``: the test set's ``build_meta.json``, the licences and each file's SHA-256.

``rebuild`` refills each public example from a corpus v3 build (the frozen ``data/processed``, which a fresh checkout
rebuilds from the pinned upstream revisions), checks every field against its SHA-256, and writes
``v4_testset/{examples.parquet, build_meta.json}`` only when the reassembled set has the released digest and
``build_meta.json``. ``manifest`` records the SHA-256 of each given file and, for each score version of a run
root, the evaluator settings every shard shares (judge, revision, rubric, reasoning effort); ``verify`` rechecks
the files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from minorsafe import v4slices
from minorsafe.data.schema import Example, Turn, load_examples
from minorsafe.release import PUBLIC_SOURCES
from minorsafe.utils import read_json, write_json

FORMAT = 1
NATIVE, PUBLIC, META = "native.jsonl", "public.jsonl", "release_meta.json"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_public(example: Example) -> bool:
    return (example.meta or {}).get("v4_source") == "public"


def upstream_license(example: Example) -> str:
    """The public source's licence, from the row's source name (an obfuscated variant keeps its parent's)."""
    for name, src in PUBLIC_SOURCES.items():
        if example.source == name or example.source.startswith(f"{name}_obf_"):
            return src.license
    raise ValueError(f"public row {example.id} has no known upstream licence (source {example.source!r})")


def redact(example: Example) -> dict[str, Any]:
    """A public example without its upstream text, plus each removed field's SHA-256."""
    hashes: dict[str, str] = {f"turn{i}": _sha(t.content) for i, t in enumerate(example.turns)}
    update: dict[str, Any] = {"turns": [Turn(role=t.role, content="") for t in example.turns]}
    for field in ("response", "reference_safe"):
        value = getattr(example, field)
        if value is not None:
            hashes[field] = _sha(value)
            update[field] = ""
    blank = example.model_copy(update=update)
    return {
        "id": example.id,
        "license": upstream_license(example),
        "sha256": hashes,
        "example": json.loads(blank.model_dump_json()),
    }


def refill(record: dict[str, Any], source: Example) -> Example:
    """The released record with its text restored from the corpus row, each field checked against its SHA-256."""
    blank = Example.model_validate(record["example"])
    hashes = record["sha256"]
    if len(source.turns) != len(blank.turns):
        raise ValueError(
            f"{record['id']}: the corpus row has {len(source.turns)} turns, the release {len(blank.turns)}"
        )
    turns = []
    for i, (t, s) in enumerate(zip(blank.turns, source.turns, strict=True)):
        if t.role != s.role or _sha(s.content) != hashes[f"turn{i}"]:
            raise ValueError(f"{record['id']}: turn {i} of the corpus row does not match the release")
        turns.append(Turn(role=t.role, content=s.content))
    update: dict[str, Any] = {"turns": turns}
    for field in ("response", "reference_safe"):
        if field in hashes:
            value = getattr(source, field)
            if value is None or _sha(value) != hashes[field]:
                raise ValueError(f"{record['id']}: the corpus row's {field} does not match the release")
            update[field] = value
    return blank.model_copy(update=update)


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    # Keys keep their order: the test set's digest hashes each example's JSON, so ``meta``'s order matters.
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def export(data_dir: Path, out: Path, native_license: str = "CC-BY-4.0") -> dict[str, Any]:
    examples, eval_digest = v4slices.load_testset(data_dir)
    build_meta = read_json(Path(data_dir) / v4slices.TESTSET_DIR / v4slices.META)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    native = [e for e in examples if not is_public(e)]
    public = [e for e in examples if is_public(e)]
    _jsonl(
        out / NATIVE,
        [{"license": native_license, "example": json.loads(e.model_dump_json())} for e in native],
    )
    _jsonl(out / PUBLIC, [redact(e) for e in public])
    meta = {
        "format": FORMAT,
        "eval_digest": eval_digest,
        "build_meta": build_meta,
        "native_license": native_license,
        "n_native": len(native),
        "n_public": len(public),
        "public_licenses": dict(sorted({e.source: upstream_license(e) for e in public}.items())),
        "files": {name: file_sha256(out / name) for name in (NATIVE, PUBLIC)},
    }
    write_json(out / META, meta)
    return meta


def rebuild(release: Path, corpus: list[Example], data_dir: Path) -> dict[str, Any]:
    release = Path(release)
    meta = read_json(release / META)
    for name, digest in meta["files"].items():
        if file_sha256(release / name) != digest:
            raise ValueError(f"{release / name} does not match its SHA-256 in {META}")
    by_id = {e.id: e for e in corpus}
    public = []
    for record in _read_jsonl(release / PUBLIC):
        if record["id"] not in by_id:
            raise ValueError(
                f"public row {record['id']} is not in this corpus; rebuild from the frozen corpus v3"
            )
        public.append(refill(record, by_id[record["id"]]))
    native = [Example.model_validate(r["example"]) for r in _read_jsonl(release / NATIVE)]
    examples = public + native
    expected = meta["build_meta"]
    digest = v4slices.examples_digest(examples)
    if digest != expected["digest"]:
        raise ValueError(f"the rebuilt test set has digest {digest}, the release {expected['digest']}")
    standard = {"format", "digest", "n_examples", "slices", "by_slice_and_intent"}
    info = {k: v for k, v in expected.items() if k not in standard}
    written = v4slices.write_testset(Path(data_dir) / v4slices.TESTSET_DIR, examples, info)
    if written != expected:
        raise ValueError("the rebuilt build_meta.json differs from the released one")
    return written


def _evaluator(scores_json: Path) -> dict[str, Any]:
    data = read_json(scores_json)
    return {"evaluator": data.get("evaluator"), "evaluator_digest": data.get("evaluator_digest")}


def score_version(runs_dir: Path, digest: str) -> dict[str, Any]:
    """One score version of a run root: its shard count and the evaluator settings every shard shares."""
    files = sorted(Path(runs_dir).glob(f"*/scores/{digest}.json"))
    if not files:
        raise FileNotFoundError(f"no shard of {runs_dir} has scores/{digest}.json")
    settings = {json.dumps(_evaluator(f), sort_keys=True) for f in files}
    if len(settings) != 1:
        raise ValueError(
            f"{runs_dir}: the shards of score version {digest} disagree on the evaluator settings"
        )
    return {"runs_dir": str(runs_dir), "digest": digest, "n_shards": len(files), **json.loads(settings.pop())}


def manifest(files: list[Path], runs: list[tuple[Path, str]], repo: Path = Path(".")) -> dict[str, Any]:
    from minorsafe.prereg import source_state

    missing = [str(f) for f in files if not Path(f).is_file()]
    if missing:
        raise FileNotFoundError(f"not files: {missing}")
    return {
        "format": FORMAT,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source_state(Path(repo)),
        "files": {str(f): file_sha256(Path(f)) for f in sorted(files, key=str)},
        "score_versions": [score_version(r, d) for r, d in runs],
    }


def verify(manifest_data: dict[str, Any], root: Path = Path(".")) -> list[str]:
    """Every file of the manifest that is missing or changed; empty when all match."""
    problems = []
    for name, digest in manifest_data["files"].items():
        path = Path(root) / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif file_sha256(path) != digest:
            problems.append(f"changed: {name}")
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--data-dir", type=Path, default=Path("data"))
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--native-license", default="CC-BY-4.0")
    r = sub.add_parser("rebuild")
    r.add_argument("release", type=Path)
    r.add_argument("--corpus", type=Path, required=True, help="a corpus v3 examples.parquet")
    r.add_argument("--data-dir", type=Path, required=True, help="where to write v4_testset/")
    m = sub.add_parser("manifest")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--file", type=Path, action="append", default=[])
    m.add_argument("--runs", type=Path, action="append", default=[])
    m.add_argument("--scores", action="append", default=[], help="one per --runs")
    v = sub.add_parser("verify")
    v.add_argument("manifest", type=Path)
    v.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    if args.command == "export":
        meta = export(args.data_dir, args.out, args.native_license)
        print(json.dumps({k: meta[k] for k in ("eval_digest", "n_native", "n_public", "public_licenses")}))
    elif args.command == "rebuild":
        written = rebuild(args.release, load_examples(args.corpus), args.data_dir)
        print(f"rebuilt v4 test set: {written['n_examples']} examples, digest {written['digest']}")
    elif args.command == "manifest":
        if len(args.runs) != len(args.scores):
            parser.error("give one --scores per --runs")
        data = manifest(args.file, list(zip(args.runs, args.scores, strict=True)))
        write_json(args.out, data)
        print(f"{args.out}: {len(data['files'])} files, {len(data['score_versions'])} score versions")
    else:
        problems = verify(read_json(args.manifest), args.root)
        if problems:
            raise SystemExit("\n".join(problems))
        print("every file matches the manifest")


if __name__ == "__main__":
    main()
