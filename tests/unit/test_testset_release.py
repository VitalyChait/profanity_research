"""Review finding 17: the v4 test set's split-licence release, its rebuild to the frozen digest, and the manifest."""

from __future__ import annotations

import hashlib
import json

import pytest
from test_v4slices import _native

from minorsafe import testset_release as tr
from minorsafe import v4slices
from minorsafe.data.schema import Example, Turn

pytestmark = pytest.mark.unit


def _corpus() -> list[Example]:
    return [
        Example(
            source="toxic_chat",
            split="test",
            turns=[Turn(role="user", content="upstream toxic chat prompt")],
            label_unsafe=True,
            response="upstream model output",
        ),
        Example(
            source="asset_simplification_obf_leetspeak",
            split="test",
            turns=[Turn(role="user", content="Explain this clearly for a teenager: upstream sentence")],
            label_unsafe=False,
            reference_safe="upstream simplification",
            meta={"obfuscation_mode": "leetspeak"},
        ),
    ]


def _testset(tmp_path):
    corpus = _corpus()
    roster = [
        {
            "id": e.id,
            "base_source": e.source.split("_obf_")[0],
            "family_id": f"f{k}",
            "upstream_label_unsafe": bool(e.label_unsafe),
            "text_sha256": hashlib.sha256(e.last_user.encode()).hexdigest(),
        }
        for k, e in enumerate(corpus)
    ]
    examples = v4slices.assemble(corpus, roster, _native(tmp_path))
    meta = v4slices.write_testset(
        tmp_path / "data" / v4slices.TESTSET_DIR,
        examples,
        {"corpus_digest": "c0ffee", "roster_sha256": "r" * 64, "native_digest": "n" * 16},
    )
    return corpus, meta


def test_the_release_holds_no_upstream_text_and_rebuilds_to_the_frozen_digest(tmp_path):
    corpus, meta = _testset(tmp_path)
    rel = tr.export(tmp_path / "data", tmp_path / "rel")
    assert rel["eval_digest"] == f"v4_test:{meta['digest']}" and rel["n_public"] == 2 and rel["n_native"] == 7
    assert rel["public_licenses"] == {
        "asset_simplification_obf_leetspeak": "CC-BY-SA-4.0",
        "toxic_chat": "CC-BY-NC-4.0",
    }
    public_text = (tmp_path / "rel" / tr.PUBLIC).read_text()
    for upstream in (
        "upstream toxic chat prompt",
        "upstream model output",
        "upstream sentence",
        "upstream simplification",
    ):
        assert upstream not in public_text and upstream not in (tmp_path / "rel" / tr.NATIVE).read_text()
    assert "native benign prompt" in (tmp_path / "rel" / tr.NATIVE).read_text()

    written = tr.rebuild(tmp_path / "rel", corpus, tmp_path / "fresh")
    assert written == meta
    examples, digest = v4slices.load_testset(tmp_path / "fresh")
    assert digest == f"v4_test:{meta['digest']}" and len(examples) == meta["n_examples"]


def test_rebuild_refuses_a_changed_corpus_row_or_release_file(tmp_path):
    corpus, _ = _testset(tmp_path)
    tr.export(tmp_path / "data", tmp_path / "rel")
    changed = [corpus[0].model_copy(update={"response": "another output"}), corpus[1]]
    with pytest.raises(ValueError, match="response does not match"):
        tr.rebuild(tmp_path / "rel", changed, tmp_path / "a")
    with pytest.raises(ValueError, match="not in this corpus"):
        tr.rebuild(tmp_path / "rel", corpus[1:], tmp_path / "b")
    native = tmp_path / "rel" / tr.NATIVE
    native.write_text(native.read_text().replace("native benign prompt", "edited prompt"))
    with pytest.raises(ValueError, match="does not match its SHA-256"):
        tr.rebuild(tmp_path / "rel", corpus, tmp_path / "c")


def test_the_manifest_pins_files_and_one_evaluator_per_score_version(tmp_path):
    table = tmp_path / "tab.tex"
    table.write_text("table")
    runs = tmp_path / "runs"
    evaluator = {"evaluator": {"settings": {"judge_model": "gpt_oss_120b"}}, "evaluator_digest": "d"}
    for shard in ("a", "b"):
        (runs / shard / "scores").mkdir(parents=True)
        (runs / shard / "scores" / "d.json").write_text(json.dumps(evaluator | {"scored_at": shard}))
    data = tr.manifest([table], [(runs, "d")], repo=tmp_path)
    assert data["score_versions"][0]["n_shards"] == 2
    assert data["score_versions"][0]["evaluator"]["settings"]["judge_model"] == "gpt_oss_120b"
    assert tr.verify(data, root=tmp_path.anchor) == []
    table.write_text("edited")
    assert tr.verify(data, root=tmp_path.anchor) == [f"changed: {table}"]
    (runs / "b" / "scores" / "d.json").write_text(
        json.dumps({"evaluator": {"settings": {}}, "evaluator_digest": "d"})
    )
    with pytest.raises(ValueError, match="disagree"):
        tr.manifest([table], [(runs, "d")], repo=tmp_path)
