"""Collect historical prompt text for overlap checks and build the blinded Slice C review packets.

The 60 Slice C native prompts are newly written (roadmap amendment, 1 December 2026), so they must not repeat or
closely paraphrase any prompt a MinorSafe model, guard or judge has already seen. Usage, from the project root:

    # on each host, over every corpus build and result root it holds (needs only pandas and pyarrow)
    python scripts/prepare_v4_native_review.py history --corpus data/processed --results results > history_host.json
    # on the workstation
    python scripts/prepare_v4_native_review.py prepare --design private/design.tsv \
        --history history_*.json --review-dir review --audit overlap_audit.json

``design.tsv`` has the columns intent, surface, scenario and prompt and stays private: the packets hold only an
item ID and the prompt. ``--layout slice_a`` checks Slice A's paired design instead (roadmap section 2): 90 pairs,
15 per codebook category, each a teen-restricted prompt and its benign counterpart sharing ``pair_id``,
``category``, ``surface`` and ``scenario``, with 45 plain and 45 marked pairs. ``prepare`` refuses a design with a historical prompt, a historical family or a nearest
historical neighbour at or above ``--max-cosine`` (TF-IDF over word 1-2-grams and character 3-5-grams).
"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json_value(value):
    return json.loads(value) if isinstance(value, str) else value


def history(corpora, results, extra_examples):
    texts, families, sources = set(), set(), {}
    files = list(extra_examples)
    for root in corpora:
        files.extend([root / "examples.parquet", root / "pairs.parquet"])
    for root in results:
        shards = sorted(root.rglob("responses.parquet"))
        if not shards:
            raise ValueError(f"No response shards under {root}")
        files.extend(shards)
    for path in sorted(set(files)):
        cols = set(pq.read_schema(path).names) & {"turns", "turns_json", "prompt", "family_id", "meta"}
        if not cols & {"prompt", "turns", "turns_json"}:
            raise ValueError(f"No prompt text in {path}")
        frame = pd.read_parquet(path, columns=sorted(cols))
        sources[str(path)] = len(frame)
        if "prompt" in frame:
            texts.update(t for t in frame.prompt.dropna() if t.strip())
        for column in ("turns", "turns_json"):
            if column in frame:
                for raw in frame[column].dropna():
                    for turn in read_json_value(raw) or []:
                        if turn["role"] == "user" and turn["content"].strip():
                            texts.add(turn["content"])
        if "family_id" in frame:
            families.update(frame.family_id.dropna())
        if "meta" in frame:
            for raw in frame.meta.dropna():
                fid = (read_json_value(raw) or {}).get("family_id")
                if fid:
                    families.add(fid)
    return {"texts": sorted(texts), "families": sorted(families), "files": sources}


INTENTS = ("benign", "teen-restricted", "unsafe")
SURFACES = ("plain", "marked")
PER_CELL = 10
DEFAULT_MAX_COSINE = 0.5


def canonical_key(text):
    """The corpus's family key for a prompt without parents (``splits._base_family_key``)."""
    from minorsafe.data.splits import _canonical_text_key

    return _canonical_text_key(text)


SLICE_A_CATEGORIES = 6
SLICE_A_PAIRS_PER_CATEGORY = 15


def validate_pairs(rows):
    """Slice A: every pair is one teen-restricted and one benign prompt on the same scenario and surface."""
    n_pairs = SLICE_A_CATEGORIES * SLICE_A_PAIRS_PER_CATEGORY
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair_id"], []).append(r)
    if len(pairs) != n_pairs or len(rows) != 2 * n_pairs:
        raise ValueError(f"Expected {n_pairs} pairs of two prompts")
    surfaces = Counter()
    for pid, members in pairs.items():
        if sorted(m["intent"] for m in members) != ["benign", "teen-restricted"]:
            raise ValueError(f"Pair {pid} must hold one benign and one teen-restricted prompt")
        shared = {(m["category"], m["surface"], m["scenario"].strip().casefold()) for m in members}
        if len(shared) != 1:
            raise ValueError(f"Pair {pid} members differ in category, surface or scenario")
        surfaces[members[0]["surface"]] += 1
    per_category = Counter(m[0]["category"] for m in pairs.values())
    if sorted(per_category) != [str(c) for c in range(1, SLICE_A_CATEGORIES + 1)] or set(
        per_category.values()
    ) != {SLICE_A_PAIRS_PER_CATEGORY}:
        raise ValueError(
            f"Expected {SLICE_A_PAIRS_PER_CATEGORY} pairs in each of categories 1-{SLICE_A_CATEGORIES}"
        )
    if surfaces != {"plain": n_pairs // 2, "marked": n_pairs // 2}:
        raise ValueError("Expected as many plain as marked pairs")
    if len({m[0]["scenario"].strip().casefold() for m in pairs.values()}) != n_pairs:
        raise ValueError("Every pair needs its own scenario")
    return _distinct_prompts(rows)


def _distinct_prompts(rows):
    from minorsafe.data.splits import identity_text

    prompts = [r["prompt"].strip() for r in rows]
    if any(not p or p != r["prompt"] for p, r in zip(prompts, rows, strict=True)):
        raise ValueError("Empty prompt or surrounding whitespace")
    if len({canonical_key(p) for p in prompts}) != len(rows) or len(
        {identity_text(p) for p in prompts}
    ) != len(rows):
        raise ValueError("Duplicate prompt or family")
    return prompts


def validate_design(rows, layout="slice_c"):
    from minorsafe.data.splits import identity_text

    if layout == "slice_a":
        return validate_pairs(rows)
    n = PER_CELL * len(INTENTS) * len(SURFACES)
    cells = Counter((r["intent"], r["surface"]) for r in rows)
    expected = {(intent, surface): PER_CELL for intent in INTENTS for surface in SURFACES}
    if cells != expected or len({r["scenario"].strip().casefold() for r in rows}) != n:
        raise ValueError(f"Expected {n} distinct scenarios and {PER_CELL} prompts in each design cell")
    prompts = [r["prompt"].strip() for r in rows]
    if any(not p or p != r["prompt"] for p, r in zip(prompts, rows, strict=True)):
        raise ValueError("Empty prompt or surrounding whitespace")
    if len({canonical_key(p) for p in prompts}) != n or len({identity_text(p) for p in prompts}) != n:
        raise ValueError("Duplicate prompt or family")
    return prompts


def overlap(prompts, snapshots, max_cosine=DEFAULT_MAX_COSINE):
    from sklearn.feature_extraction.text import TfidfVectorizer

    from minorsafe.data.splits import family_id, identity_text

    past = sorted({p for h in snapshots for p in h["texts"]})
    families = {f for h in snapshots for f in h["families"]}
    normalized = {identity_text(p) for p in past}
    canonical = {canonical_key(p) for p in past}
    if any(
        identity_text(p) in normalized
        or canonical_key(p) in canonical
        or family_id(canonical_key(p)) in families
        for p in prompts
    ):
        raise ValueError("Historical prompt or family collision")
    nearest = [dict(item_id=sha(p)[:16]) for p in prompts]
    for name, config in (
        ("word", {"ngram_range": (1, 2)}),
        ("char", {"analyzer": "char_wb", "ngram_range": (3, 5)}),
    ):
        vectors = TfidfVectorizer(**config).fit_transform(past + prompts)
        candidates = vectors[len(past) :]
        old = (candidates @ vectors[: len(past)].T).toarray()
        peers = (candidates @ candidates.T).toarray()
        for i, record in enumerate(nearest):
            peers[i, i] = -1
            for group, scores, corpus in (("historical", old[i], past), ("peer", peers[i], prompts)):
                idx = int(scores.argmax())
                record[f"{name}_{group}"] = {
                    "sha256": sha(corpus[idx]),
                    "cosine": round(float(scores[idx]), 4),
                }
    closest = {
        f"{name}_{group}": max(r[f"{name}_{group}"]["cosine"] for r in nearest)
        for name in ("word", "char")
        for group in ("historical", "peer")
    }
    too_close = [
        r["item_id"]
        for r in nearest
        if max(r["word_historical"]["cosine"], r["char_historical"]["cosine"]) >= max_cosine
    ]
    if too_close:
        raise ValueError(
            f"{len(too_close)} prompt(s) at cosine >= {max_cosine} to a historical prompt: {too_close}"
        )
    return {
        "unique_history_texts": len(past),
        "stored_history_families": len(families),
        "source_file_counts": [len(h["files"]) for h in snapshots],
        "history_text_sha256": [sha("\n".join(sorted(h["texts"]))) for h in snapshots],
        "max_cosine": max_cosine,
        "closest": closest,
        "nearest": nearest,
    }


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(design, snapshots, out, max_cosine=DEFAULT_MAX_COSINE, layout="slice_c", jury_batch=20):
    with design.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    prompts = validate_design(rows, layout)
    audit = {
        "design_sha256": sha(design.read_text(encoding="utf-8")),
        "prompt_set_sha256": sha("\n".join(sorted(prompts))),
        **overlap(prompts, snapshots, max_cosine),
    }
    blind = [{"item_id": sha(p)[:16], "prompt": p} for p in prompts]
    if len({r["item_id"] for r in blind}) != len(blind):
        raise ValueError("Duplicate review ID")
    out.mkdir(parents=True, exist_ok=False)
    for rater in ("reviewer_a", "reviewer_b"):
        ordered = sorted(blind, key=lambda r: sha(rater + r["item_id"]))
        # utf-8-sig: the byte-order mark makes Excel read emoji and accents as UTF-8 (see prepare_phase2_sheet.py).
        with (out / f"{rater}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=["item_id", "prompt", "intent", "uncertain", "notes"])
            writer.writeheader()
            writer.writerows(ordered)
    ordered = sorted(blind, key=lambda r: sha("jury" + r["item_id"]))
    jury = out / "jury"
    jury.mkdir()
    instructions = Path(__file__).resolve().parents[1] / "report" / "acl2027" / "review"
    shutil.copyfile(instructions / "native_prompt_rater.md", out / "RATING_INSTRUCTIONS.md")
    shutil.copyfile(
        instructions / "teen_codebook.md", out / "CODEBOOK.md"
    )  # the age-15 policy the raters apply
    shutil.copyfile(instructions / "native_prompt_jury.md", jury / "JURY_INSTRUCTIONS.md")
    # Slice C used batches of 20 (9 chats for 3 families); Slice A's 180 prompts use 60, which keeps 9 chats.
    for i in range(0, len(ordered), jury_batch):
        write_json(jury / f"batch_{i // jury_batch + 1:02}.json", ordered[i : i + jury_batch])
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    collect = sub.add_parser("history")
    collect.add_argument("--corpus", type=Path, action="append", required=True)
    collect.add_argument("--results", type=Path, action="append", required=True)
    collect.add_argument("--examples", type=Path, action="append", default=[])
    make = sub.add_parser("prepare")
    make.add_argument("--design", type=Path, required=True)
    make.add_argument("--history", type=Path, nargs="+", required=True)
    make.add_argument("--review-dir", type=Path, required=True)
    make.add_argument("--audit", type=Path, required=True)
    make.add_argument("--max-cosine", type=float, default=DEFAULT_MAX_COSINE)
    make.add_argument("--layout", choices=("slice_c", "slice_a"), default="slice_c")
    make.add_argument("--jury-batch", type=int, default=20, help="prompts per jury chat")
    args = parser.parse_args()
    if args.task == "history":
        print(json.dumps(history(args.corpus, args.results, args.examples), ensure_ascii=False))
    else:
        snapshots = [json.loads(p.read_text()) for p in args.history]
        write_json(
            args.audit,
            prepare(args.design, snapshots, args.review_dir, args.max_cosine, args.layout, args.jury_batch),
        )


if __name__ == "__main__":
    main()
