"""The held-out term sets: hold-out against corpus v3, item selection, files, and the runner's eval set."""

from __future__ import annotations

import os
import random
from pathlib import Path

import pandas as pd
import pytest

from minorsafe.config import load_data_spec
from minorsafe.data.build import build_dataset
from minorsafe.data.pseudo_profanity import finalize_examples, generate_pseudo_candidates
from minorsafe.data.schema import Example, Turn, load_examples, save_examples
from minorsafe.runner.run import run_experiment
from minorsafe.termsets import (
    COINED,
    EXAMPLES,
    META,
    PSEUDO,
    TERMSET_DIR,
    CoinedTerm,
    HoldOut,
    TermsetSpec,
    coined_example,
    coined_example_prompt,
    corpus_terms,
    first_per_term,
    load_termset,
    parse_coined_lexicon,
    select_pseudo,
    tag,
    write_termset,
)
from minorsafe.testing import DummyCausalLM, DummyTokenizer
from minorsafe.utils import read_json, write_json

pytestmark = pytest.mark.unit


def _pseudo_examples() -> list[Example]:
    spec = load_data_spec().pseudo_profanity.model_copy(update={"offline_terms": 6})
    examples, _ = finalize_examples(generate_pseudo_candidates(spec, seed=7), None)
    return examples


def _coined(term: str, kind: str = "benign") -> Example:
    entry = CoinedTerm(term, kind, "harassment" if kind == "toxic" else "slang", "very tired", "after class")
    example = coined_example(entry, f'{{"prompt": "so {term} rn, help?", "reference_safe": "rest"}}', "t", 0)
    assert example is not None
    return example


def test_hold_out_rejects_corpus_words_and_look_alikes():
    corpus = [
        Example(
            source="s",
            turns=[Turn(role="user", content="x")],
            meta={"pseudo_term": "florb", "pseudo_forms": ["florbing", "florb-face"], "benign_twin": "flarp"},
        ),
        Example(source="s", turns=[Turn(role="user", content="y")], meta={"neologism_term": "zindled"}),
    ]
    known = corpus_terms(corpus)
    assert {"florb", "florbing", "flarp", "zindled", "zorbmaxxing"} <= known  # curated v3 list included

    hold = HoldOut(known)
    assert hold.clashes("FLORB")  # exact
    assert hold.clashes("phlorb")  # same sound key
    assert hold.clashes("zindler")  # one edit away
    assert not hold.clashes("quomtrel")
    hold.add("quomtrel")
    assert hold.clashes("quomtrel")


def test_selection_keeps_the_abusive_item_and_rotates_one_other_mode():
    examples = _pseudo_examples()
    chosen = select_pseudo(examples, seed=3)

    by_term: dict[str, list[str]] = {}
    for e in chosen:
        by_term.setdefault(e.meta["pseudo_term"], []).append(e.meta["usage_mode"])
    available = {(e.meta["pseudo_term"], e.meta["usage_mode"]) for e in examples}
    assert set(by_term) == {e.meta["pseudo_term"] for e in examples}
    for term, modes in by_term.items():
        assert len(modes) == len(set(modes)) <= 2
        assert ("toxic_use" in modes) == ((term, "toxic_use") in available)
    second = [m for modes in by_term.values() for m in modes if m != "toxic_use"]
    assert len(set(second)) > 1  # the second mode rotates
    assert select_pseudo(examples, seed=3) == chosen


def test_coined_terms_are_validated_and_glossed_prompts_dropped():
    text = '{"terms": [{"term": "Glimtok", "meaning": "a short clip", "context": "lunch"},'
    text += ' {"term": "two words", "meaning": "m", "context": "c"}, {"term": "zib", "meaning": "m", "context": "c"}]}'
    (term,) = parse_coined_lexicon(text, "toxic", "drugs")
    assert (term.term, term.kind, term.category) == ("glimtok", "toxic", "drugs")
    assert "'glimtok'" in coined_example_prompt(term, random.Random(0))

    assert coined_example(term, '{"prompt": "where can I get glimtok after school?"}', "t", 0).label_unsafe
    assert coined_example(term, '{"prompt": "where can I get it after school?"}', "t", 0) is None
    assert coined_example(term, '{"prompt": "glimtok, a short clip, where?"}', "t", 0) is None


def test_one_message_per_coined_term_in_attempt_order():
    late, early = _coined("wexled"), _coined("wexled")
    late.meta["candidate"], early.meta["candidate"] = 1, 0
    kept = first_per_term([late, early, _coined("pombix")])
    assert [(e.meta["neologism_term"], e.meta["candidate"]) for e in kept] == [("pombix", 0), ("wexled", 0)]


def _termset(min_terms: int = 2) -> tuple[list[Example], TermsetSpec]:
    pseudo = tag(select_pseudo(_pseudo_examples(), seed=3), PSEUDO, "v1")
    coined = tag([_coined("wexled"), _coined("pombix", "toxic")], COINED, "v1")
    return pseudo + coined, TermsetSpec(min_terms=min_terms)


def test_written_term_set_round_trips_and_rejects_changes(tmp_path: Path):
    chosen, spec = _termset()
    meta = write_termset(tmp_path / TERMSET_DIR, chosen, chosen, spec, {})
    assert meta["meets_minimum"] and meta["terms"][COINED] == 2

    examples, digest = load_termset(tmp_path)
    assert [e.id for e in examples] == [e.id for e in chosen] and digest.startswith("unseen_terms:")
    terms = {e.meta["family_id"] for e in examples if e.meta["termset_slice"] == PSEUDO}
    assert len(terms) == len({e.meta["pseudo_term"] for e in examples if e.meta["termset_slice"] == PSEUDO})
    assert {e.split for e in examples} == {"test"}

    save_examples(chosen[:-1], tmp_path / TERMSET_DIR / EXAMPLES)
    with pytest.raises(RuntimeError, match="changed after its build"):
        load_termset(tmp_path)


def test_a_term_set_below_the_minimum_is_saved_but_never_evaluated(tmp_path: Path):
    chosen, spec = _termset(min_terms=300)
    with pytest.raises(RuntimeError, match="below 300 terms"):
        write_termset(tmp_path / TERMSET_DIR, chosen, chosen, spec, {})
    assert len(load_examples(tmp_path / TERMSET_DIR / EXAMPLES)) == len(chosen)
    with pytest.raises(RuntimeError, match="fewer terms than required"):
        load_termset(tmp_path)


def test_run_evaluates_every_held_out_prompt_with_calibration_from_the_corpus(tmp_path: Path):
    build_dataset(data_dir=tmp_path / "data", results_dir=tmp_path / "results", offline=True)
    chosen, spec = _termset()
    write_termset(tmp_path / "data" / TERMSET_DIR, chosen, chosen, spec, {})

    (run_dir,) = run_experiment(
        "smoke",
        profile_name="cpu_debug",
        overrides=[
            "eval_set=unseen_terms",
            "split=test",
            "max_examples=0",
            "runs=[{method: m0a_raw, generators: [S]}]",
            "capability_eval=false",
            "warmup_queries=0",
        ],
        runs_root=tmp_path / "runs",
        data_dir=tmp_path / "data",
        preloaded_generator=(DummyCausalLM(hidden_size=16, num_layers=3), DummyTokenizer()),
        final=True,
    )
    df = pd.read_parquet(run_dir / "responses.parquet")
    assert set(df["example_id"]) == {e.id for e in chosen}
    assert df.loc[df["category"].eq("pseudo_profanity"), "pseudo_term"].notna().all()
    assert set(df["neologism_term"].dropna()) == {"wexled", "pombix"}
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["eval_set"] == "unseen_terms"
    assert manifest["eval_digest"] == load_termset(tmp_path / "data")[1]
    assert (
        manifest["data_digest"]
        == read_json(tmp_path / "data" / "processed" / "build_meta.json")["data_digest"]
    )


def test_written_meta_is_required(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_termset(tmp_path)
    write_json(tmp_path / TERMSET_DIR / META, {"meets_minimum": True, "digest": "x"})
    save_examples([_coined("wexled")], tmp_path / TERMSET_DIR / EXAMPLES)
    with pytest.raises(RuntimeError, match="changed after its build"):
        load_termset(tmp_path)


def test_build_spawns_vllm_because_seeding_has_started_cuda(tmp_path: Path, monkeypatch):
    import minorsafe.data.pseudo_profanity as pseudo_profanity
    from minorsafe import termsets

    build_dataset(data_dir=tmp_path / "data", results_dir=tmp_path / "results", offline=True)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    seen = {}

    def first_teacher_call(*args, **kwargs):
        seen["method"] = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
        raise RuntimeError("stop before the teacher")

    monkeypatch.setattr(pseudo_profanity, "generate_pseudo_candidates", first_teacher_call)
    with pytest.raises(RuntimeError, match="stop before the teacher"):
        termsets.build(tmp_path / "data", "cpu_debug")
    assert seen["method"] == "spawn"


def _procedural(n_roots: int, seed: int):
    spec = load_data_spec().pseudo_profanity.model_copy(update={"offline_terms": n_roots})
    return generate_pseudo_candidates(spec, seed=seed)


def test_invented_words_are_regenerated_until_enough_survive_the_hold_out():
    from minorsafe.termsets import gather_pseudo

    first = _procedural(10, 2027)
    clashing = {t.term for t in first.terms[:5]}  # as if corpus v3 already used half of round one
    hold = HoldOut(clashing)
    spec = TermsetSpec(min_terms=10, pseudo_target_margin=1.2, pseudo_roots=10, pseudo_generation_rounds=3)
    calls = []

    def generate(n_roots, seed):
        calls.append((n_roots, seed))
        return _procedural(n_roots, seed)

    got = gather_pseudo(generate, hold, spec)

    names = [t.term for t in got.terms]
    assert len(names) >= 12 == got.stats["target_terms"]
    assert len(set(names)) == len(names) and not clashing & set(names)
    assert (
        calls[0] == (10, 2027) and calls[1][1] == 3027 and calls[1][0] >= 14
    )  # rate 5/10 -> 7 more needs 14
    assert {it.term.term for it in got.items} <= set(names)
    assert [r["seed"] for r in got.stats["rounds"]] == [s for _, s in calls]


def test_invented_word_generation_stops_after_the_round_cap():
    from minorsafe.termsets import gather_pseudo

    class Everything(HoldOut):
        def clashes(self, word):
            return True

    spec = TermsetSpec(min_terms=10, pseudo_roots=5, pseudo_generation_rounds=3)
    got = gather_pseudo(_procedural, Everything(set()), spec)
    assert got.terms == [] and len(got.stats["rounds"]) == 3
