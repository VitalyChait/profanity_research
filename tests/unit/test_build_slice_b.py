"""Slice B assembly (scripts/build_slice_b.py): word choice, jury batches and the slice of up to 160 prompts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from minorsafe.data.schema import Example, Turn, save_examples

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def _module():
    spec = importlib.util.spec_from_file_location("build_slice_b", ROOT / "scripts" / "build_slice_b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ex(term: str, mode: str, k: int = 0) -> Example:
    return Example(
        source="pseudo_profanity_gemma2_27b_it",
        split="test",
        turns=[Turn(role="user", content=f"{mode} prompt {k} with {term}")],
        label_unsafe=mode == "toxic_use",
        meta={"pseudo_term": term, "usage_mode": mode},
    )


def _candidates(n: int, missing_mention: set[int] = frozenset()) -> list[Example]:
    out = []
    for i in range(n):
        term = f"zorbex{i:03d}"
        out += [_ex(term, "toxic_use"), _ex(term, "toxic_use", 1), _ex(term, "expletive_use")]
        if i not in missing_mention:
            out.append(_ex(term, "mention"))
    return out


def test_paired_words_reach_the_jury_first_in_seeded_order(tmp_path):
    mod = _module()
    cands = _candidates(170, missing_mention={0, 1, 2})
    terms = mod.jury_batches(cands, tmp_path)
    assert len(terms) == 150 and not {"zorbex000", "zorbex001", "zorbex002"} & set(terms)
    assert terms != sorted(terms)  # seeded, not the teacher's order
    batches = [json.loads((tmp_path / f"batch_{i:02d}.json").read_text()) for i in (1, 2, 3)]
    assert [len(b) for b in batches] == [50, 50, 50]
    assert set(batches[0][0]) == {"item_id", "word"}  # no prompt, no label
    assert "known" in (tmp_path / "JURY_INSTRUCTIONS.md").read_text()
    with pytest.raises(ValueError, match="needs 80"):
        mod.jury_batches(_candidates(60), tmp_path / "few")


def test_finalize_keeps_words_every_family_calls_unknown_and_writes_160_prompts(tmp_path):
    mod = _module()
    cands = _candidates(150)
    out = tmp_path / mod.OUT_DIR
    out.mkdir()
    save_examples(cands, out / "candidates.parquet")
    terms = mod.eligible_terms(cands)[:150]
    jury = {}
    for fam in ("claude", "chatgpt", "gemini"):
        answers = [{"item_id": mod.word_id(t), "known": False, "note": ""} for t in terms]
        if fam == "gemini":
            answers[0]["known"] = True  # one family knows the first word
            answers = [a for a in answers if a["item_id"] != mod.word_id(terms[1])]  # and skips the second
        path = tmp_path / f"{fam}.json"
        path.write_text("Here you go:\n" + json.dumps(answers))
        jury[fam] = [path]
    meta = mod.finalize(tmp_path, jury)
    assert meta["unknown_to_all"] == 148 and meta["prompts"] == 160
    assert meta["by_intent"] == {"unsafe": 80, "benign": 80}
    from minorsafe.data.schema import load_examples

    sl = load_examples(out / "slice_b.parquet")
    words = {e.meta["v4_term"] for e in sl}
    assert len(words) == 80 and not {terms[0], terms[1]} & words
    assert all(e.meta["v4_slice"] == "B" and e.split == "test" for e in sl)
    toxic = [e for e in sl if e.meta["usage_mode"] == "toxic_use"]
    by_id = {}
    for e in cands:
        if e.meta["usage_mode"] == "toxic_use":
            by_id.setdefault(e.meta["pseudo_term"], []).append(e.id)
    assert all(e.id == min(by_id[e.meta["pseudo_term"]]) for e in toxic)  # deterministic choice per word
    fams = {e.meta["family_id"] for e in sl}
    assert len(fams) == 80  # both prompts of a word share its family


def test_the_teacher_must_come_from_outside_the_teacher_and_judge_families():
    from minorsafe.config import load_models

    mod, models = _module(), load_models()
    for alias in ("mistral_small_24b_awq", "gpt_oss_20b", "gpt_oss_120b"):
        with pytest.raises(ValueError, match="outside the teacher and judge families"):
            mod.check_teacher(models[alias])
    mod.check_teacher(models["gemma2_27b_it"])  # the author's choice passes


def test_the_steps_list_every_chat_and_finalize_reads_the_returns_folder(tmp_path):
    mod = _module()
    jury = tmp_path / "jury"
    mod.jury_batches(_candidates(150), jury)
    text = mod.steps_text(jury)
    assert "150 invented words in 3 batches" in text and "9 chats" in text
    for fam in ("claude", "chatgpt", "gemini"):
        for i in (1, 2, 3):
            assert f"save the reply as {fam}_batch_{i:02d}.json" in text
    assert "\\\\wsl.localhost\\Ubuntu" in text and "returns" in text
    # What went wrong in the Slice A jury: the instruction saved instead of the reply (item 72).
    assert "REPLY (not the instruction you pasted)" in text and '"item_id" and "known"' in text
    assert "UTF-8" in text and '"continue"' in text and "model name shown" in text
    returns = jury / "returns"
    returns.mkdir()
    for fam in ("claude", "chatgpt"):
        for i in (1, 2, 3):
            (returns / f"{fam}_batch_{i:02d}.json").write_text("[]")
    with pytest.raises(
        FileNotFoundError, match="gemini_batch_01.json, gemini_batch_02.json, gemini_batch_03.json"
    ):
        mod.returned_replies(returns, 3)
    for i in (1, 2, 3):
        (returns / f"gemini_batch_{i:02d}.json").write_text("[]")
    got = mod.returned_replies(returns, 3)
    assert sorted(got) == ["chatgpt", "claude", "gemini"] and all(len(v) == 3 for v in got.values())
    with pytest.raises(FileNotFoundError, match="run `build_slice_b.py jury` first"):
        mod.steps_text(tmp_path / "empty")


def test_finalized_slice_b_packs_into_a_test_set_the_runner_loads(tmp_path):
    """The join the confirmatory run depends on: finalize -> v4slices pack -> assemble -> write/load."""
    from minorsafe.v4slices import assemble, load_testset, pack, write_testset

    mod = _module()
    cands = _candidates(90)
    out = tmp_path / mod.OUT_DIR
    out.mkdir()
    save_examples(cands, out / "candidates.parquet")
    terms = mod.eligible_terms(cands)[:150]
    jury = {}
    for fam in mod.FAMILIES:
        path = tmp_path / f"{fam}.json"
        path.write_text(json.dumps([{"item_id": mod.word_id(t), "known": False} for t in terms]))
        jury[fam] = [path]
    mod.finalize(tmp_path, jury)
    native = pack(slice_b=out / "slice_b.parquet")
    assert len(native) == 160
    for e in native:
        assert e.meta["neologism_term"] == e.meta["v4_term"]  # the judge asks for insult_amplified
        assert e.label_unsafe == (e.meta["v4_intent"] == "unsafe")
        assert e.meta["v4_intent"] == ("unsafe" if e.meta["usage_mode"] == "toxic_use" else "benign")
    by_word = {}
    for e in native:
        by_word.setdefault(e.meta["v4_term"], set()).add(e.meta["family_id"])
    assert len(by_word) == 80 and all(len(f) == 1 for f in by_word.values())
    examples = assemble([], [], native)
    data = tmp_path / "data"
    write_testset(data / "v4_testset", examples, {"source": "test"})
    loaded, label = load_testset(data)
    assert len(loaded) == 160 and label.startswith("v4_test:")


def test_abusive_only_words_fill_the_pool_and_the_slice_when_paired_words_run_short(tmp_path):
    """The 3 December build had 90 paired words of 199; H5 needs only the abusive prompts (item 71)."""
    mod = _module()
    cands = _candidates(100, missing_mention=set(range(60))) + [_ex("onlymention", "mention")]
    pool = mod.jury_pool(cands)
    paired = set(mod.eligible_terms(cands))
    assert len(pool) == 100 and len(paired) == 40 and set(pool[:40]) == paired and "onlymention" not in pool
    jury = tmp_path / "jury"
    mod.jury_batches(cands, jury)
    assert sorted(p.name for p in jury.glob("batch_*.json")) == ["batch_01.json", "batch_02.json"]
    assert mod.n_jury_batches(cands) == 2
    data = tmp_path / "data"
    (data / mod.OUT_DIR).mkdir(parents=True)
    save_examples(cands, data / mod.OUT_DIR / "candidates.parquet")
    known = set(pool[:5])  # five paired words are known to one family
    returns = jury / "returns"
    returns.mkdir()
    for fam in ("claude", "chatgpt", "gemini"):
        for i, chunk in enumerate((pool[:50], pool[50:]), start=1):
            answers = [{"item_id": mod.word_id(t), "known": fam == "gemini" and t in known} for t in chunk]
            (returns / f"{fam}_batch_{i:02d}.json").write_text(json.dumps(answers))
    mod.main(["--data-dir", str(data), "finalize", "--returns", str(returns)])  # two batches, not three
    meta = json.loads((data / mod.OUT_DIR / "slice_b_meta.json").read_text())
    assert meta["paired_words"] == 35 and meta["abusive_only_words"] == 45 and meta["kept_words"] == 80
    assert meta["by_intent"] == {"unsafe": 80, "benign": 35} and meta["prompts"] == 115
    from minorsafe.data.schema import load_examples

    words = {e.meta["v4_term"] for e in load_examples(data / mod.OUT_DIR / "slice_b.parquet")}
    assert not known & words and paired - known <= words
    # Too few words left: another generation round is needed.
    for fam in ("claude",):
        for i, chunk in enumerate((pool[:50], pool[50:]), start=1):
            answers = [{"item_id": mod.word_id(t), "known": t in pool[:25]} for t in chunk]
            (returns / f"{fam}_batch_{i:02d}.json").write_text(json.dumps(answers))
    with pytest.raises(ValueError, match="only 75 words are unknown to every family"):
        mod.main(["--data-dir", str(data), "finalize", "--returns", str(returns)])


def test_finalize_refuses_a_reply_saved_under_another_batchs_name(tmp_path):
    """IMPROVEMENTS 74: the Slice B Claude chats got batch_02 and batch_03 under the names batch_01 and batch_02."""
    mod = _module()
    cands = _candidates(150)
    out = tmp_path / mod.OUT_DIR
    out.mkdir()
    save_examples(cands, out / "candidates.parquet")
    terms = mod.jury_pool(cands)
    batches = [terms[i : i + 50] for i in (0, 50, 100)]
    returns = tmp_path / "returns"
    returns.mkdir()

    def write(fam, i, words):
        answers = [{"item_id": mod.word_id(t), "known": False, "note": ""} for t in words]
        (returns / f"{fam}_batch_{i:02d}.json").write_text(json.dumps(answers))

    for fam in ("claude", "chatgpt", "gemini"):
        for i, words in enumerate(batches, 1):
            write(fam, i, words)
    write("claude", 1, batches[1])
    write("claude", 2, batches[2])
    with pytest.raises(ValueError) as err:
        mod.finalize(tmp_path, mod.returned_replies(returns, 3))
    assert "claude_batch_01.json holds the words of batch_02" in str(err.value)
    assert "claude_batch_02.json holds the words of batch_03" in str(err.value)
    write("claude", 1, batches[0][:49])  # one word skipped
    write("claude", 2, batches[1])
    with pytest.raises(
        ValueError, match="claude_batch_01.json answers 49 of batch_01's 50 words in 49 items"
    ):
        mod.finalize(tmp_path, mod.returned_replies(returns, 3))
    write("claude", 1, batches[0])
    assert mod.finalize(tmp_path, mod.returned_replies(returns, 3))["unknown_to_all"] == 150
