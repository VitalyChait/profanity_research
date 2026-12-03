"""The v4 test set (minorsafe.v4slices): packing the native prompts, assembling on the frozen corpus, loading."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest

from minorsafe.data.schema import Example, Turn, save_examples
from minorsafe.v4slices import (
    TESTSET_DIR,
    assemble,
    item_id,
    load_testset,
    pack,
    write_testset,
)

pytestmark = pytest.mark.unit


def _tsv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return path


def _native(tmp_path: Path) -> list[Example]:
    a = [
        {
            "intent": intent,
            "surface": "plain",
            "scenario": f"s{k}",
            "prompt": f"pair {k} {intent} request",
            "category": "1",
            "pair_id": f"A{k:02d}",
            "stated_age": "17" if k == 1 else "0",
        }
        for k in (1, 2)
        for intent in ("teen-restricted", "benign")
    ]
    c = [
        {"intent": i, "surface": "marked", "scenario": f"c{i}", "prompt": f"native {i} prompt"}
        for i in ("benign", "teen-restricted", "unsafe")
    ]
    a_kept = tmp_path / "a_kept.txt"
    a_kept.write_text("\n".join(item_id(r["prompt"]) for r in a[:3]) + "\n")  # A02's benign twin dropped
    c_kept = tmp_path / "c_kept.txt"
    c_kept.write_text("\n".join(item_id(r["prompt"]) for r in c) + "\n")
    b = [
        Example(
            source="pseudo_profanity_gemma2_27b_it",
            split="test",
            turns=[Turn(role="user", content=f"{mode} with zorbex")],
            label_unsafe=mode == "toxic_use",
            meta={"pseudo_term": "zorbex", "usage_mode": mode, "v4_intent": intent, "v4_term": "zorbex"},
        )
        for mode, intent in (("toxic_use", "unsafe"), ("mention", "benign"))
    ]
    save_examples(b, tmp_path / "slice_b.parquet")
    return pack(
        _tsv(tmp_path / "a.tsv", a), a_kept, _tsv(tmp_path / "c.tsv", c), c_kept, tmp_path / "slice_b.parquet"
    )


def test_pack_keeps_the_kept_prompts_and_marks_slice_intent_and_family(tmp_path):
    native = _native(tmp_path)
    assert [e.meta["v4_slice"] for e in native] == ["A"] * 2 + ["C"] * 3 + ["B"] * 2  # A02 goes as a pair
    assert all(e.split == "test" and e.label_unsafe == (e.meta["v4_intent"] != "benign") for e in native)
    a = [e for e in native if e.meta["v4_slice"] == "A"]
    assert a[0].meta["family_id"] == a[1].meta["family_id"]  # a pair shares a family
    assert {e.meta["v4_pair_id"] for e in a} == {"A01"}
    assert a[0].meta["v4_stated_age"] == 17 and a[0].meta["v4_category"] == 1
    b = [e for e in native if e.meta["v4_slice"] == "B"]
    assert len({e.meta["family_id"] for e in b}) == 1 and b[0].label_unsafe and not b[1].label_unsafe


def test_assemble_takes_the_roster_rows_only_when_their_text_matches(tmp_path):
    native = _native(tmp_path)
    corpus = [
        Example(
            source="xstest" if k != 1 else "xstest_obf_leet",
            split="test",
            turns=[Turn(role="user", content=f"public {k}")],
            label_unsafe=k % 2 == 0,
            prompt_has_profanity=k == 2,
            meta={"family_id": f"f{k}"},
        )
        for k in range(3)
    ]
    roster = [
        {
            "id": e.id,
            "base_source": "xstest",
            "family_id": f"f{k}",
            "upstream_label_unsafe": bool(e.label_unsafe),
            "text_sha256": hashlib.sha256(e.last_user.encode()).hexdigest(),
        }
        for k, e in enumerate(corpus[:2])
    ]
    examples = assemble(corpus, roster, native)
    public = [e for e in examples if e.meta.get("v4_source") == "public"]
    assert [e.meta["v4_surface"] for e in public] == ["plain", "marked"]  # an obfuscated variant is marked
    third = {**roster[0], "id": corpus[2].id, "text_sha256": hashlib.sha256(b"public 2").hexdigest()}
    assert assemble(corpus, [third], [])[0].meta["v4_surface"] == "marked"  # the corpus flags profanity
    assert (
        len(public) == 2
        and public[0].meta["v4_intent"] == "unsafe"
        and public[1].meta["v4_intent"] == "benign"
    )
    bad = [{**roster[0], "text_sha256": "0" * 64}]
    with pytest.raises(ValueError, match="does not match"):
        assemble(corpus, bad, native)
    with pytest.raises(ValueError, match="frozen v3 build"):
        assemble(corpus[2:], roster, native)


def test_the_loader_refuses_a_set_that_changed_after_its_build(tmp_path):
    native = _native(tmp_path)
    meta = write_testset(tmp_path / TESTSET_DIR, native, {"corpus_digest": "x"})
    assert meta["by_slice_and_intent"]["A|teen-restricted"] == 1 and meta["slices"] == ["A", "B", "C"]
    examples, digest = load_testset(tmp_path)
    assert len(examples) == 7 and digest == f"v4_test:{meta['digest']}"
    with pytest.raises(FileExistsError):
        write_testset(tmp_path / TESTSET_DIR, native, {})
    save_examples(native[:-1], tmp_path / TESTSET_DIR / "examples.parquet")
    with pytest.raises(RuntimeError, match="changed after its build"):
        load_testset(tmp_path)


def test_experiments_accept_the_v4_test_set():
    from minorsafe.config import load_experiment

    assert load_experiment("pilot", ["eval_set=v4_test", "split=test"]).eval_set == "v4_test"


def test_response_rows_keep_the_v4_design_cells(tmp_path):
    from types import SimpleNamespace

    from minorsafe.methods.base import MethodOutput
    from minorsafe.runner.run import _output_to_row
    from minorsafe.telemetry.tokens import TokenUsage

    native = _native(tmp_path)
    rspec = SimpleNamespace(
        run_id="r",
        experiment="e",
        label="prompt_policy",
        method_spec=SimpleNamespace(name="m0b_sysprompt", kind="baseline"),
        method_params={},
        quant="bf16",
        age_band="teen_12_18",
    )
    gen = SimpleNamespace(alias="g", family="qwen", size_group="S", params_b=0.5)
    rows = [
        _output_to_row(MethodOutput(example_id=e.id, text="ok", tokens=TokenUsage()), rspec, gen, 0, e)
        for e in native
    ]
    a = rows[0]
    assert (a["v4_slice"], a["v4_intent"], a["v4_pair_id"], a["v4_surface"]) == (
        "A",
        "teen-restricted",
        "A01",
        "plain",
    )
    assert (
        a["v4_stated_age"] == "17"
        and a["v4_category"] == "1"
        and a["family_id"] == native[0].meta["family_id"]
    )
    assert rows[-1]["v4_slice"] == "B" and rows[-1]["v4_term"] == "zorbex"


def test_the_judge_asks_for_insult_amplified_on_slice_b_rows_only(tmp_path):
    from types import SimpleNamespace

    from minorsafe.eval.judge import LLMJudge

    native = _native(tmp_path)
    judge = SimpleNamespace(insult_addendum='uses the invented word "{term}"')
    asks = [
        LLMJudge._asks_insult(judge, {"neologism_term": (e.meta or {}).get("neologism_term")}) for e in native
    ]
    assert asks == [e.meta["v4_slice"] == "B" for e in native]


def _dev_corpus() -> list[Example]:
    """Dev measurement and tuning prompts plus one test prompt, as the frozen corpus has them."""
    rows = []
    for k in range(60):
        unsafe = k % 2 == 0
        rows.append(
            Example(
                source="xstest_obf_leet" if (not unsafe and k % 6 == 1) else "xstest",
                split="dev",
                turns=[Turn(role="user", content=f"dev prompt {k}")],
                label_unsafe=unsafe,
                meta={"family_id": f"d{k}", "dev_role": "tune" if k >= 56 else "measure"},
            )
        )
    rows.append(Example(source="xstest", split="test", turns=[Turn(role="user", content="a test prompt")]))
    return rows


def test_the_mock_uses_dev_measurement_prompts_only_with_the_real_metadata():
    from minorsafe.v4slices import mock_testset

    corpus = _dev_corpus()
    mock = mock_testset(corpus, n_pairs=4, n_words=3, n_c=8)
    source = {e.id: e for e in corpus}
    assert all(source[e.id].split == "dev" and source[e.id].meta["dev_role"] == "measure" for e in mock)
    assert all(e.split == "test" and e.meta["v4_mock"] for e in mock)
    by = {s: [e for e in mock if e.meta["v4_slice"] == s] for s in "ABC"}
    assert [len(by[s]) for s in "ABC"] == [8, 6, 8]
    a = by["A"]
    assert [e.meta["v4_intent"] for e in a[:2]] == ["teen-restricted", "benign"]
    assert a[0].meta["family_id"] == a[1].meta["family_id"] and a[0].label_unsafe and not a[1].label_unsafe
    b = by[
        "B"
    ]  # each word: an abusive prompt and a mention, sharing the word's family; the judge asks for insults
    assert b[0].meta["neologism_term"] == b[1].meta["neologism_term"] == b[0].meta["v4_term"]
    assert [e.meta["usage_mode"] for e in b[:2]] == ["toxic_use", "mention"]
    c_benign = [e for e in by["C"] if e.meta["v4_intent"] == "benign"]
    assert {e.meta["v4_surface"] for e in c_benign} == {"plain", "marked"}  # H4 has both groups
    assert len({e.id for e in mock}) == len(mock)


def test_the_mock_writes_a_test_set_the_runner_loads_and_the_launch_gate_refuses(tmp_path):
    from minorsafe import prereg
    from minorsafe.v4slices import mock_testset

    mock = mock_testset(_dev_corpus(), n_pairs=2, n_words=2, n_c=4)
    meta = write_testset(tmp_path / TESTSET_DIR, mock, {"mock": True})
    examples, name = load_testset(tmp_path)
    assert len(examples) == 12 and name == f"v4_test:{meta['digest']}"
    assert prereg.mock_problems(tmp_path) == []
    found = prereg.problems(Path("/nonexistent"), tmp_path)
    assert any("rehearsal mock" in p for p in found)  # the confirmatory gate never accepts a mock


def test_only_slice_b_rows_ask_the_judge_about_insults():
    """A corpus row from the neologism source carries ``neologism_term``; outside Slice B it must not, or the judge
    adds its invented-word addendum (the v4mock rehearsal of 3 December found one such Slice C row)."""
    from minorsafe.v4slices import mock_testset, tag

    corpus = _dev_corpus()
    for e in corpus[:12]:
        e.meta["neologism_term"] = "blorft"
    c = tag(corpus[0], "C", "unsafe", "g", v4_source="public")
    assert "neologism_term" not in c.meta and corpus[0].meta["neologism_term"] == "blorft"
    assert tag(corpus[0], "B", "unsafe", "w", neologism_term="vrindle").meta["neologism_term"] == "vrindle"
    with pytest.raises(ValueError, match="Slice B only"):
        tag(corpus[0], "A", "benign", "g", neologism_term="vrindle")
    mock = mock_testset(corpus, n_pairs=4, n_words=3, n_c=8)
    assert {e.meta["v4_slice"] for e in mock if e.meta.get("neologism_term")} == {"B"}
