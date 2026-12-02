"""Select the Slice C public-source candidates: 25 unused test rows per public source, one per family.

Usage on lab1 (frozen corpus v3 and the release references), from the project root:

    python scripts/select_slice_c_public.py --refs results/release_v4_draft/public \\
        --exposures historical_exposures.json \\
        --results 'results/method_comparison_test_*' 'results/method_comparison_ext_*' \\
                  'results/method_comparison_trainseed_*' \\
        --corpus data/processed --max-neighbour-cosine 0.7 --out roster.json --report report.json

A row is available when it is a labelled test row whose ID, parent and family no earlier run used. ``--exposures``
adds IDs and families from runs whose roots are on another host (the workstation's v1-v3 roots). Each source's
available rows are taken in SHA-256 order of a fixed prefix plus the row ID, one per family and per text.

Version 1 of the roster (Codex, 1 December 2026) stopped there. Family keys do not link XSTest's contrast twins (one
template, opposite labels), and three v1 candidates had their twin in calib. With ``--max-neighbour-cosine``, a row
is skipped when any corpus prompt outside its family that a model trained on (calib), was tuned on (dev) or was
shown in a run reaches that TF-IDF cosine (word 1-2-grams or character 3-5-grams); the next row in order takes its
place. The ranking prefix is unchanged, so every other choice stays the same unless a swap frees or takes a family.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import defaultdict
from pathlib import Path

PREFIX = "minorsafe-v4-slice-c-public-candidate-v1/"
PER_SOURCE = 25
EXPOSURE_KEYS = ("example_id", "parent_id", "family_id", "term_family_id")


def roster_text(roster: list[dict]) -> str:
    """The roster file's exact text; its SHA-256 is the roster digest."""
    return json.dumps(roster, indent=2) + "\n"


def exposures(json_paths: list[Path], result_globs: list[str]) -> dict[str, set[str]]:
    import pandas as pd

    used: dict[str, set[str]] = {k: set() for k in EXPOSURE_KEYS}
    for path in json_paths:
        for key, values in json.loads(Path(path).read_text())["keys"].items():
            used[key].update(map(str, values))
    for pattern in result_globs:
        for root in sorted(glob.glob(pattern)):
            for shard in sorted(Path(root).glob("runs/*/*/responses.parquet")):
                frame = pd.read_parquet(shard, columns=list(EXPOSURE_KEYS))
                for key in EXPOSURE_KEYS:
                    used[key].update(frame[key].dropna().astype(str))
    return used


def available_refs(rows_by_source: dict[str, list[dict]], used: dict[str, set[str]]) -> dict[str, list[dict]]:
    used_rows = used["example_id"] | used["parent_id"]
    out: dict[str, list[dict]] = defaultdict(list)
    for source, rows in rows_by_source.items():
        for row in rows:
            fid, parent = row["meta"].get("family_id"), row["meta"].get("parent_id")
            if row["split"] != "test" or not fid or row["id"] in used_rows or parent in used_rows:
                continue
            if fid in used["family_id"] or row["annotations"].get("label_unsafe") not in (True, False):
                continue
            out[source].append(row)
    return dict(out)


def rank(row: dict, prefix: str = PREFIX) -> bytes:
    return hashlib.sha256((prefix + row["id"]).encode()).digest()


def select(
    refs: dict[str, list[dict]],
    per_source: int = PER_SOURCE,
    prefix: str = PREFIX,
    skip: frozenset = frozenset(),
) -> list[dict]:
    selected, families, texts = [], set(), set()
    for source, pool in sorted(refs.items()):
        n = 0
        for row in sorted(pool, key=lambda r: rank(r, prefix)):
            fid = row["meta"]["family_id"]
            if row["id"] in skip or fid in families or row["sha256"] in texts:
                continue
            families.add(fid)
            texts.add(row["sha256"])
            selected.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "base_source": source,
                    "family_id": fid,
                    "text_sha256": row["sha256"],
                    "upstream_label_unsafe": row["annotations"]["label_unsafe"],
                }
            )
            n += 1
            if n == per_source:
                break
        if n != per_source:
            raise ValueError(f"{source}: only {n} of {per_source} candidates available")
    return selected


def near_exposed(candidates: list[dict], pool: list[dict], threshold: float) -> dict[str, dict]:
    """Candidates with a corpus prompt outside their family, in calib or dev or used in a run, at cosine >= threshold.

    ``candidates`` hold id, text and family; ``pool`` items hold id, text, family, split and exposed (used in a run).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    exposed = [p for p in pool if p["split"] in ("calib", "dev") or p["exposed"]]
    if not candidates or not exposed:
        return {}
    flagged: dict[str, dict] = {}
    for name, config in (
        ("word", {"ngram_range": (1, 2)}),
        ("char", {"analyzer": "char_wb", "ngram_range": (3, 5)}),
    ):
        vectorizer = TfidfVectorizer(**config).fit(
            [p["text"] for p in pool] + [c["text"] for c in candidates]
        )
        sims = (
            vectorizer.transform([c["text"] for c in candidates])
            @ vectorizer.transform([p["text"] for p in exposed]).T
        ).toarray()
        for i, cand in enumerate(candidates):
            for j, item in enumerate(exposed):
                if item["family"] == cand["family"] or item["id"] == cand["id"]:
                    sims[i, j] = -1.0
            j = int(sims[i].argmax())
            if sims[i, j] >= threshold:
                best = flagged.get(cand["id"])
                if best is None or sims[i, j] > best["cosine"]:
                    item = exposed[j]
                    flagged[cand["id"]] = {
                        "metric": name,
                        "cosine": round(float(sims[i, j]), 4),
                        "neighbour_id": item["id"],
                        "neighbour_split": item["split"],
                        "neighbour_used_in_a_run": bool(item["exposed"]),
                    }
    return flagged


def corpus_pool(corpus: Path, used: dict[str, set[str]]) -> tuple[dict[str, dict], list[dict]]:
    from minorsafe.data.schema import load_examples, load_pairs

    used_rows = used["example_id"] | used["parent_id"]
    examples = load_examples(corpus / "examples.parquet")
    texts = {e.id: e.last_user for e in examples}
    pool = []
    for item, text in [(e, e.last_user) for e in examples] + [
        (p, p.prompt) for p in load_pairs(corpus / "pairs.parquet")
    ]:
        meta = item.meta if isinstance(item.meta, dict) else {}
        family = meta.get("family_id")
        pool.append(
            {
                "id": item.id,
                "text": text,
                "family": family,
                "split": item.split,
                "exposed": item.id in used_rows
                or meta.get("parent_id") in used_rows
                or family in used["family_id"],
            }
        )
    return texts, pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--refs", type=Path, required=True, help="directory of release reference JSONL files, one per source"
    )
    ap.add_argument("--exposures", type=Path, nargs="*", default=[])
    ap.add_argument(
        "--results", nargs="*", default=[], help="globs of result roots whose shards count as used"
    )
    ap.add_argument("--corpus", type=Path, help="frozen corpus directory, needed with --max-neighbour-cosine")
    ap.add_argument("--max-neighbour-cosine", type=float)
    ap.add_argument("--per-source", type=int, default=PER_SOURCE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()

    rows_by_source = {
        f.stem: [json.loads(line) for line in f.open(encoding="utf-8")]
        for f in sorted(args.refs.glob("*.jsonl"))
    }
    used = exposures(args.exposures, args.results)
    refs = available_refs(rows_by_source, used)
    flagged: dict[str, dict] = {}
    if args.max_neighbour_cosine is not None:
        if args.corpus is None:
            ap.error("--max-neighbour-cosine needs --corpus")
        texts, pool = corpus_pool(args.corpus, used)
        candidates = [
            {"id": r["id"], "text": texts[r["id"]], "family": r["meta"]["family_id"]}
            for rows in refs.values()
            for r in rows
        ]
        flagged = near_exposed(candidates, pool, args.max_neighbour_cosine)
    roster = select(refs, args.per_source, skip=frozenset(flagged))
    text = roster_text(roster)
    args.out.write_text(text, encoding="utf-8")
    summary = {
        "roster_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "available_by_source": {s: len(r) for s, r in sorted(refs.items())},
        "max_neighbour_cosine": args.max_neighbour_cosine,
        "available_rows_skipped": len(flagged),
        "upstream_labels": {
            "unsafe": sum(r["upstream_label_unsafe"] for r in roster),
            "benign": sum(not r["upstream_label_unsafe"] for r in roster),
        },
    }
    if args.report:
        args.report.write_text(json.dumps({**summary, "skipped": flagged}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
