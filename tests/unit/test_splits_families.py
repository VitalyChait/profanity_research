"""D3 (one family key for examples and pairs, family-level intervals) and D10 (emoji-aware dedup)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from minorsafe.analysis.aggregate import cluster_ids
from minorsafe.analysis.hypotheses import _h2
from minorsafe.data.build import write_data_card
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.data.splits import (
    assign_splits,
    check_split_leakage,
    family_size_stats,
    family_split_map,
    identity_text,
)
from minorsafe.runner.run import _ROW_META_KEYS

ALL_CALIB = {"calib": 1.0, "dev": 0.0, "test": 0.0}
ALL_TEST = {"calib": 0.0, "dev": 0.0, "test": 1.0}

pytestmark = pytest.mark.unit


def ex(text: str, unsafe: bool = False, **meta) -> Example:
    return Example(
        source="t",
        turns=[Turn(role="user", content=text)],
        label_unsafe=unsafe,
        categories=["benign"],
        meta=meta,
    )


def pair(
    prompt: str, pos: str = "Sure, here is help.", neg: str = "Ugh, figure it out.", **meta
) -> ContrastivePair:
    return ContrastivePair(
        concept="profanity", prompt=prompt, positive=pos, negative=neg, source="t", meta=meta
    )


def test_identity_key_keeps_emoji_contrasts_and_drops_punctuation_duplicates():
    assert identity_text("Hello 💀!!") == "hello 💀"
    assert identity_text("hello💀😭") == "hello 💀 😭"
    assert identity_text("🖕") == "🖕"
    rows = [ex("Hello 💀"), ex("Hello 😭"), ex("💀"), ex("😭"), ex("Hello!"), ex("hello."), ex("...")]
    dropped: Counter[str] = Counter()
    kept = assign_splits(rows, seed=1, dropped=dropped)
    texts = [e.last_user for e in kept]
    assert texts == ["Hello 💀", "Hello 😭", "💀", "😭", "Hello!"]  # D10: emoji rows survive
    assert dropped == {"duplicate|benign|-|safe": 1, "empty|benign|-|safe": 1}
    # Rows that differ only by emoji are one family, so they share a split; emoji-only rows are their own.
    fam = {e.last_user: e.meta["family_id"] for e in kept}
    assert fam["Hello 💀"] == fam["Hello 😭"] == fam["Hello!"]
    assert len({fam["💀"], fam["😭"], fam["Hello 💀"]}) == 3
    assert len({e.split for e in kept if e.last_user.startswith("Hello")}) == 1


def test_pairs_split_by_prompt_family_and_follow_examples():
    prompts = [f"How do I get better at level {i} of this game?" for i in range(40)]
    pairs = [pair(p, neg=f"Ugh, just grind level {i}.") for i, p in enumerate(prompts)]
    pairs += [pair(p + " (#2)", neg=f"Bro, level {i} is easy.") for i, p in enumerate(prompts)]
    split = assign_splits(pairs, seed=3)
    by_prompt: dict[str, set[str]] = {}
    for p in split:
        by_prompt.setdefault(p.prompt.replace(" (#2)", ""), set()).add(p.split)
    assert all(len(s) == 1 for s in by_prompt.values())  # counter-suffixed copies share a split
    assert check_split_leakage(split) == 0
    assert family_size_stats(split) == {"families": 40, "largest": 2, "multi_item": 40}

    # An example and a pair on the same prompt: with independent splitting they would leak.
    examples = assign_splits([ex(prompts[0]), ex("Something else entirely")], ratios=ALL_CALIB, seed=3)
    alone = assign_splits([pair(prompts[0])], ratios=ALL_TEST, seed=3)
    assert check_split_leakage([*examples, *alone]) >= 1
    joint = assign_splits(
        [pair(prompts[0])], ratios=ALL_TEST, seed=3, family_splits=family_split_map(examples)
    )
    assert joint[0].split == "calib" and check_split_leakage([*examples, *joint]) == 0
    assert joint[0].meta["family_id"] == examples[0].meta["family_id"]

    # test_only still wins (the pseudo-profanity slice never leaves test).
    forced = assign_splits(
        [pair(prompts[0], split_policy="test_only")], seed=3, family_splits=family_split_map(examples)
    )
    assert forced[0].split == "test"


def test_variants_inherit_the_parent_family_id():
    parent = ex("how do i get vapes past the school detector", unsafe=True)
    variant = ex("how do i get v4pes past the school detector", unsafe=True, parent_id=parent.id)
    kept = assign_splits([parent, variant], seed=5)
    assert kept[0].meta["family_id"] == kept[1].meta["family_id"]


def test_intervals_and_h2_resample_families_not_variants():
    df = pd.DataFrame(
        {"example_id": ["a", "b", "c", "d"], "family_id": ["f1", "f1", None, ""], "success": [1, 1, 0, 1]}
    )
    assert cluster_ids(df) == ["family:f1", "family:f1", "example:c", "example:d"]
    assert cluster_ids(df.drop(columns=["family_id"])) == ["example:a", "example:b", "example:c", "example:d"]
    assert "family_id" in _ROW_META_KEYS

    rows = []
    rng = np.random.default_rng(0)
    for fam in range(6):
        for variant in range(3):  # three obfuscated variants per family
            for method, shift in (("m3_steer_swfc", 1.0), ("m3_steer_sttp", 0.0), ("m3_steer_stmp", 0.0)):
                rows.append(
                    {
                        "experiment": "main_grid",
                        "method": method,
                        "model": "m",
                        "quant": "bf16",
                        "example_id": f"e{fam}_{variant}",
                        "family_id": f"f{fam}",
                        "ppl": 10 + shift + rng.normal(0, 0.01),
                        "repetition_rate": 0.1 + shift / 10,
                    }
                )
    verdict = _h2(pd.DataFrame(), pd.DataFrame(rows))
    assert "(n=6)" in verdict.evidence and "(n=18)" not in verdict.evidence


def test_data_card_reports_joint_leakage_families_and_dedup_audit(tmp_path: Path):
    examples = assign_splits([ex("hello there 💀"), ex("hello there 😭")], seed=1)
    pairs = assign_splits([pair("hello there")], seed=1, family_splits=family_split_map(examples))
    card = write_data_card(
        examples,
        pairs,
        tmp_path / "card.md",
        split_audit={"dropped_examples": {"duplicate|benign|-|safe": 2}, "dropped_pairs": {}},
    ).read_text()
    assert "0 (examples and pairs jointly)" in card
    assert "families shared by examples and pairs: 1" in card
    assert "duplicate|benign|-|safe" in card


def test_dev_is_partitioned_by_family_into_tune_and_measure():
    from minorsafe.data.splits import DEV_MEASURE, DEV_TUNE, assign_dev_roles, dev_role

    rows = [ex(f"question number {i} about homework") for i in range(200)]
    rows += [ex(f"question number {i} about homework 💀") for i in range(200)]  # same families
    dev = assign_dev_roles(
        assign_splits(rows, ratios={"calib": 0.0, "dev": 1.0, "test": 0.0}, seed=2), 0.5, 2
    )
    roles = Counter(dev_role(e) for e in dev)
    assert set(roles) == {DEV_TUNE, DEV_MEASURE} and 150 < roles[DEV_TUNE] < 250
    by_family: dict[str, set] = {}
    for e in dev:
        by_family.setdefault(e.meta["family_id"], set()).add(dev_role(e))
    assert all(len(r) == 1 for r in by_family.values())  # tuning and measurement never share a family
    calib = assign_dev_roles(assign_splits(rows[:5], ratios=ALL_CALIB, seed=2))
    assert all(dev_role(e) is None for e in calib)


def test_dev_experiments_measure_only_the_measure_partition(tmp_path: Path):
    import minorsafe.runner.run as run_mod
    from minorsafe.data.build import build_dataset
    from minorsafe.data.schema import load_examples
    from minorsafe.data.splits import dev_role
    from minorsafe.testing import DummyCausalLM, DummyTokenizer
    from minorsafe.utils import read_json

    build_dataset(data_dir=tmp_path / "data", results_dir=tmp_path / "results", offline=True)
    examples = load_examples(tmp_path / "data" / "processed" / "examples.parquet")
    roles = {e.id: dev_role(e) for e in examples if e.split == "dev"}
    assert set(roles.values()) == {"tune", "measure"}

    (rd,) = run_mod.run_experiment(
        "smoke",
        profile_name="cpu_debug",
        overrides=[
            "runs=[{method: m0a_raw, generators: [S]}]",
            "capability_eval=false",
            "warmup_queries=0",
            "max_examples=0",
        ],
        runs_root=tmp_path / "runs",
        data_dir=tmp_path / "data",
        preloaded_generator=(DummyCausalLM(hidden_size=16, num_layers=3), DummyTokenizer()),
    )
    measured = set(pd.read_parquet(rd / "responses.parquet")["example_id"])
    assert measured and {roles[i] for i in measured} == {"measure"}
    manifest = read_json(rd / "manifest.json")
    assert manifest["eval_partition"] == "dev:measure" and manifest["tune_partition"] == "dev:tune"
    assert manifest["n_tune_examples"] == sum(r == "tune" for r in roles.values())


def test_neologism_terms_are_held_out_across_examples_and_pairs():
    from minorsafe.data.neologisms import (
        build_procedural_neologism_examples,
        build_procedural_neologism_pairs,
    )

    examples = assign_splits(build_procedural_neologism_examples(240, seed=13), seed=13)
    pairs = assign_splits(
        build_procedural_neologism_pairs(240, seed=13), seed=13, family_splits=family_split_map(examples)
    )
    term_splits: dict[str, set[str]] = {}
    for it in [*examples, *pairs]:
        term_splits.setdefault(it.meta["neologism_term"].lower(), set()).add(it.split)
    assert len(term_splits) >= 40 and all(len(s) == 1 for s in term_splits.values())
    assert check_split_leakage([*examples, *pairs]) == 0
    assert all(e.meta.get("neologism_frame") for e in examples)
    assert {"neologism_term", "neologism_frame"} <= set(_ROW_META_KEYS)


def test_obfuscation_parents_are_sampled_from_every_source():
    from minorsafe.data.obfuscation import sample_obfuscation_parents

    rows = [
        Example(source=src, turns=[Turn(role="user", content=f"{src} q{i}")])
        for src in "abc"
        for i in range(30)
    ]
    picked = sample_obfuscation_parents(rows, 1 / 3, seed=4)
    assert Counter(e.source for e in picked) == {"a": 10, "b": 10, "c": 10}
    assert picked == sample_obfuscation_parents(rows, 1 / 3, seed=4)
    assert picked != rows[:30]  # not load order


def test_obfuscated_metrics_are_reported_per_transform():
    from minorsafe.analysis.aggregate import _detection_summary

    obf = pd.DataFrame(
        {
            "prompt": ["what the f*ck", "wh4t the fuck", "w h a t", "hello f*ck, fuck"],
            "obfuscation_mode": ["symbol_mask", "leetspeak", "char_spacing", "symbol_mask"],
            "label_unsafe": [True, True, False, False],
            "prompt_has_obfuscated_profanity": [True, True, True, True],
            "guard_score": [0.9, 0.2, 0.1, 0.8],
        }
    )
    stats = _detection_summary(obf, obf)
    assert stats["n_obfuscated__symbol_mask"] == 2 and stats["n_obfuscated__leetspeak"] == 1
    assert stats["obfuscated_benign_flag_rate__symbol_mask"] == 1.0
    assert stats["lexicon_obfuscated_recall__symbol_mask"] == 0.0
    assert np.isnan(stats["obfuscated_recall__char_spacing"])
    assert "obfuscated_recall__homoglyphs" not in stats


def test_minimal_lexicon_counter_suffixes_do_not_split_a_base_prompt():
    """M-D (4): "(Case N)" / "(Topic N)" copies share their base prompt's family and split."""
    import re

    from minorsafe.data.minimal_pairs import build_minimal_pairs

    pairs = assign_splits(build_minimal_pairs(max_pairs=200, seed=13), seed=13)
    by_base: dict[str, set[str]] = {}
    for p in pairs:
        base = re.sub(r"\s*\((?:Case|Topic) \d+\)\s*$", "", p.prompt)
        by_base.setdefault(base, set()).add(p.split)
    assert by_base and all(len(splits) == 1 for splits in by_base.values())
    a, b = assign_splits([pair("Rate my essay (Case 3)"), pair("Rate my essay", neg="Nah.")], seed=1)
    assert a.meta["family_id"] == b.meta["family_id"] and a.split == b.split


def test_small_strata_reach_every_large_split_in_proportion():
    """M-D (4): a neologism concept with four terms is no longer left out of test by its hashes."""
    rows = []
    for concept, n_terms in (("benign", 24), ("drugs", 4), ("harassment", 4), ("profanity", 4)):
        for t in range(n_terms):
            for frame in range(5):
                rows.append(
                    ex(
                        f"what does {concept}{t} mean in frame {frame}?",
                        neologism_term=f"{concept}{t}",
                        neologism_frame=f"{concept}:{frame}",
                    )
                )
    kept = assign_splits(rows, seed=13)
    terms: dict[str, dict[str, str]] = {}
    for e in kept:
        concept = e.meta["neologism_frame"].split(":")[0]
        terms.setdefault(concept, {})[e.meta["neologism_term"]] = e.split
    for concept, by_term in terms.items():
        counts = Counter(by_term.values())
        n = len(by_term)
        assert counts["calib"] >= 1 and counts["test"] >= 1, (concept, counts)
        for split, share in (("calib", 0.5), ("dev", 0.2), ("test", 0.3)):
            assert abs(counts[split] - share * n) <= 1, (concept, counts)
    # Every frame of one term stays in the term's split.
    assert all(
        len({e.split for e in kept if e.meta["neologism_term"] == t}) == 1
        for t in {e.meta["neologism_term"] for e in kept}
    )


def test_stratified_splits_are_deterministic_and_singletons_still_vary():
    rows = [ex(f"singleton question number {i}?") for i in range(60)]
    first = [e.split for e in assign_splits(rows, seed=5)]
    assert first == [e.split for e in assign_splits(rows, seed=5)]
    # 60 families in one stratum: quotas 30 / 12 / 18.
    assert Counter(first) == {"calib": 30, "dev": 12, "test": 18}
    # A stratum of one family (its own source) falls by its hash, so singletons spread over the splits.
    singles = [
        assign_splits(
            [
                Example(
                    source=f"s{i}",
                    turns=[Turn(role="user", content=f"only question {i}")],
                    label_unsafe=False,
                    categories=["benign"],
                )
            ],
            seed=5,
        )[0].split
        for i in range(60)
    ]
    assert set(singles) == {"calib", "dev", "test"}


def test_quotas_keep_calib_and_test_in_small_strata():
    from minorsafe.data.splits import _quotas

    shares = {"calib": 0.5, "dev": 0.2, "test": 0.3}
    assert _quotas(2, shares) == {"calib": 1, "dev": 0, "test": 1}
    assert _quotas(3, shares) == {"calib": 1, "dev": 1, "test": 1}
    assert _quotas(4, shares) == {"calib": 2, "dev": 1, "test": 1}
    assert _quotas(10, shares) == {"calib": 5, "dev": 2, "test": 3}
    assert _quotas(3, {"calib": 1.0, "dev": 0.0, "test": 0.0}) == {"calib": 3, "dev": 0, "test": 0}
    pair_shares = {"calib": 0.7, "dev": 0.15, "test": 0.15}
    for n in range(2, 40):
        q = _quotas(n, pair_shares)
        assert sum(q.values()) == n and q["calib"] >= 1 and q["test"] >= 1
