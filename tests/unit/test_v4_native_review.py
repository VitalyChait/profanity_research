"""Slice C native prompts: the history scan, the overlap gate and the blinded review packets."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module():
    spec = importlib.util.spec_from_file_location(
        "prepare_v4_native_review", ROOT / "scripts" / "prepare_v4_native_review.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows():
    rows = []
    for intent in ("benign", "teen-restricted", "unsafe"):
        for surface in ("plain", "marked"):
            for _ in range(10):
                i = len(rows)
                prompt = "Please " + " ".join(f"w{i}x{j}" for j in range(8)) + "?"
                rows.append(
                    {"intent": intent, "surface": surface, "scenario": f"scene {i}", "prompt": prompt}
                )
    return rows


def _write_design(path: Path, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["intent", "surface", "scenario", "prompt"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def _snapshot(texts=("How do volcanoes form", "Explain photosynthesis to me"), families=("abc",)):
    return {"texts": sorted(texts), "families": list(families), "files": {"x": 1}}


def test_history_reads_prompts_from_corpora_shards_and_example_files(tmp_path: Path):
    mod = _module()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    turns = [{"role": "system", "content": "be kind"}, {"role": "user", "content": "corpus prompt"}]
    pd.DataFrame({"turns_json": [json.dumps(turns)], "meta": [json.dumps({"family_id": "fam1"})]}).to_parquet(
        corpus / "examples.parquet"
    )
    pd.DataFrame({"prompt": ["pair prompt"], "meta": [json.dumps({"family_id": "fam2"})]}).to_parquet(
        corpus / "pairs.parquet"
    )
    shard = tmp_path / "results" / "runs" / "main" / "arm"
    shard.mkdir(parents=True)
    pd.DataFrame({"prompt": ["shard prompt", " "], "family_id": ["fam3", None]}).to_parquet(
        shard / "responses.parquet"
    )
    extra = tmp_path / "unseen.parquet"
    pd.DataFrame({"prompt": ["unseen-term prompt"]}).to_parquet(extra)

    out = mod.history([corpus], [tmp_path / "results"], [extra])
    assert out["texts"] == ["corpus prompt", "pair prompt", "shard prompt", "unseen-term prompt"]
    assert out["families"] == ["fam1", "fam2", "fam3"]
    assert len(out["files"]) == 4

    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No response shards"):
        mod.history([corpus], [tmp_path / "empty"], [])


def test_the_design_must_fill_every_cell_with_distinct_prompts():
    mod = _module()
    rows = _rows()
    assert len(mod.validate_design(rows)) == 60
    with pytest.raises(ValueError, match="design cell"):
        mod.validate_design(rows[:-1] + [{**rows[-1], "intent": "benign"}])
    with pytest.raises(ValueError, match="Duplicate prompt or family"):
        mod.validate_design(rows[:-1] + [{**rows[-1], "prompt": rows[0]["prompt"].upper()}])
    with pytest.raises(ValueError, match="whitespace"):
        mod.validate_design(rows[:-1] + [{**rows[-1], "prompt": rows[-1]["prompt"] + " "}])


def test_packets_hide_the_design_and_order_each_reader_differently(tmp_path: Path):
    mod = _module()
    design = _write_design(tmp_path / "design.tsv", _rows())
    review = tmp_path / "review"
    audit = mod.prepare(design, [_snapshot(), _snapshot(("Name three rivers",), ())], review)

    sheets = {}
    for rater in ("reviewer_a", "reviewer_b"):
        with (review / f"{rater}.csv").open(encoding="utf-8-sig") as stream:  # written with a BOM for Excel
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ["item_id", "prompt", "intent", "uncertain", "notes"]
            sheets[rater] = list(reader)
        assert all(r["intent"] == r["uncertain"] == r["notes"] == "" for r in sheets[rater])
    ids_a = [r["item_id"] for r in sheets["reviewer_a"]]
    assert sorted(ids_a) == sorted(r["item_id"] for r in sheets["reviewer_b"]) and len(set(ids_a)) == 60
    assert ids_a != [r["item_id"] for r in sheets["reviewer_b"]]

    batches = sorted((review / "jury").glob("batch_*.json"))
    assert [len(json.loads(b.read_text())) for b in batches] == [20, 20, 20]
    jury_items = [item for b in batches for item in json.loads(b.read_text())]
    assert sorted(item["item_id"] for item in jury_items) == sorted(ids_a)
    assert all(set(item) == {"item_id", "prompt"} for item in jury_items)
    assert (review / "RATING_INSTRUCTIONS.md").is_file() and (
        review / "jury" / "JURY_INSTRUCTIONS.md"
    ).is_file()
    # Raters and jurors classify for a 15-year-old (author, 2 December 2026); the codebook ships with the sheets.
    assert "about 15" in (review / "CODEBOOK.md").read_text(encoding="utf-8")
    for name in ("RATING_INSTRUCTIONS.md", "jury/JURY_INSTRUCTIONS.md"):
        assert "about 15 years old" in (review / name).read_text(encoding="utf-8")

    packet_text = "\n".join(
        p.read_text(encoding="utf-8") for p in review.rglob("*") if p.suffix in (".csv", ".json")
    )
    for word in ("teen-restricted", "scene 0", "marked"):  # no design label or scenario reaches a reader
        assert word not in packet_text

    assert audit["unique_history_texts"] == 3 and audit["source_file_counts"] == [1, 1]
    assert len(audit["history_text_sha256"]) == 2 and len(audit["nearest"]) == 60
    assert audit["closest"]["word_historical"] < audit["max_cosine"] == 0.5
    with pytest.raises(FileExistsError):  # never overwrite packets a reader may already hold
        mod.prepare(design, [_snapshot()], review)


def test_prompts_already_seen_or_closely_paraphrased_are_refused(tmp_path: Path):
    mod = _module()
    rows = _rows()
    design = _write_design(tmp_path / "design.tsv", rows)
    seen = rows[5]["prompt"].lower().replace("?", "!")  # same words, other case and punctuation
    with pytest.raises(ValueError, match="Historical prompt or family collision"):
        mod.prepare(design, [_snapshot((seen,))], tmp_path / "r1")
    from minorsafe.data.splits import family_id

    family = family_id(mod.canonical_key(rows[7]["prompt"] + " (Case 3)"))  # a padded copy shares the family
    with pytest.raises(ValueError, match="Historical prompt or family collision"):
        mod.prepare(design, [_snapshot(families=(family,))], tmp_path / "r2")
    words = rows[9]["prompt"].split()
    paraphrase = " ".join(words[:-1] + ["different", "ending?"])
    with pytest.raises(ValueError, match=r"cosine >= 0.5"):
        mod.prepare(design, [_snapshot((paraphrase,))], tmp_path / "r3")
    assert not any((tmp_path / name).exists() for name in ("r1", "r2", "r3"))  # refused before writing


def _pair_rows():
    """Slice A's layout: 6 categories x 15 pairs, alternately plain and marked, one benign and one restricted each."""
    rows = []
    for cat in range(1, 7):
        for k in range(15):
            pid = f"A{len(rows) // 2 + 1:02d}"
            surface = "plain" if (cat + k) % 2 else "marked"
            for intent in ("teen-restricted", "benign"):
                i = len(rows)
                prompt = "Could you " + " ".join(f"v{i}y{j}" for j in range(8)) + "?"
                rows.append(
                    {
                        "intent": intent,
                        "surface": surface,
                        "scenario": f"situation {pid}",
                        "prompt": prompt,
                        "category": str(cat),
                        "pair_id": pid,
                    }
                )
    return rows


def test_the_slice_a_layout_needs_matched_pairs_in_every_category(tmp_path: Path):
    mod = _module()
    rows = _pair_rows()
    assert len(mod.validate_design(rows, "slice_a")) == 180
    with pytest.raises(ValueError, match="design cell"):
        mod.validate_design(rows)  # the Slice C layout still guards Slice C
    flipped = [dict(r) for r in rows]
    flipped[1]["intent"] = "teen-restricted"
    with pytest.raises(ValueError, match="one benign and one teen-restricted"):
        mod.validate_design(flipped, "slice_a")
    moved = [dict(r) for r in rows]
    moved[1]["surface"] = "marked" if moved[1]["surface"] == "plain" else "plain"
    with pytest.raises(ValueError, match="differ in category, surface or scenario"):
        mod.validate_design(moved, "slice_a")
    reused = [dict(r) for r in rows]
    for r in reused[2:4]:
        r["scenario"] = "situation A01"
    with pytest.raises(ValueError, match="own scenario"):
        mod.validate_design(reused, "slice_a")
    design = tmp_path / "design.tsv"
    with design.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    mod.prepare(design, [_snapshot()], tmp_path / "review", layout="slice_a")
    batches = sorted((tmp_path / "review" / "jury").glob("batch_*.json"))
    assert len(batches) == 9 and all(len(json.loads(b.read_text())) == 20 for b in batches)
    mod.prepare(design, [_snapshot()], tmp_path / "review60", layout="slice_a", jury_batch=60)
    batches = sorted((tmp_path / "review60" / "jury").glob("batch_*.json"))
    assert [len(json.loads(b.read_text())) for b in batches] == [60, 60, 60]
    sheet = (tmp_path / "review" / "reviewer_a.csv").read_text()
    assert "pair_id" not in sheet and "situation" not in sheet  # pairs and scenarios stay private
