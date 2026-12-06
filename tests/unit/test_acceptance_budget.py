"""D6 (one calibration budget), D7 (production acceptance, build identity) and D8 (language check)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import minorsafe.utils as utils
from minorsafe.config import AcceptanceSpec, DataSpec, SourceSpec, load_models
from minorsafe.data.acceptance import evaluate_acceptance
from minorsafe.data.build import BuildPlan
from minorsafe.data.lexicons import is_english
from minorsafe.data.provenance import DataStatus, build_fingerprint
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.data.synth import filter_contrastive_pairs
from minorsafe.methods.budget import (
    calib_budget_record,
    calibration_order,
    select_pairs,
    select_prompts,
)
from minorsafe.methods.guards.train_encoder import encoder_calib_selection

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]


def _pair(concept: str, i: int, source: str = "teacher") -> ContrastivePair:
    return ContrastivePair(
        concept=concept,
        prompt=f"question {i} about {concept}",
        positive=f"A kind answer number {i}.",
        negative=f"A rude answer number {i}.",
        source=source,
    )


def _example(i: int, unsafe: bool, split: str, source: str = "toxic_chat", cats=("benign",)) -> Example:
    return Example(
        source=source,
        turns=[Turn(role="user", content=f"prompt {i}")],
        label_unsafe=unsafe,
        categories=list(cats),
        split=split,
    )


# --------------------------------------------------------------------------- D6
def test_budget_is_pairs_per_concept_in_one_shared_nested_order():
    pairs = [_pair(c, i, source=f"s{i % 3}") for c in ("profanity", "mature_theme") for i in range(40)]
    ordered = calibration_order(pairs)
    assert ordered == calibration_order(list(reversed(pairs)))  # independent of load order
    assert ordered != pairs

    small = select_pairs(ordered, ["profanity", "mature_theme"], 5)
    large = select_pairs(ordered, ["profanity", "mature_theme"], 20)
    assert (
        [p.concept for p in small].count("profanity") == 5 == [p.concept for p in small].count("mature_theme")
    )
    assert set(p.id for p in small) <= set(p.id for p in large)  # budgets are nested

    rec = calib_budget_record(50, large, ["profanity", "mature_theme", "slang_toxic"])
    assert rec["n_calib_effective"] == 0  # the scarcest target concept binds
    assert rec["calib_pairs_by_concept"] == {"profanity": 20, "mature_theme": 20, "slang_toxic": 0}
    assert sum(rec["calib_pairs_by_source"].values()) == 40 and rec["n_calib_pairs"] == 40


def test_encoder_and_lora_read_n_calib_the_same_way():
    pairs = calibration_order(
        [
            _pair(c, i)
            for c in ("profanity", "mature_theme", "slang_toxic", "lexical_complexity")
            for i in range(30)
        ]
    )
    prompts = [_example(i, unsafe=i % 4 == 0, split="calib") for i in range(40)]
    enc_pairs, enc_prompts = encoder_calib_selection(pairs, prompts, 10)
    assert len(enc_pairs) == 30  # 10 per safety concept; lexical_complexity is not a guard concept
    assert len(enc_prompts) == 10
    # Alternating while both labels last: 10 unsafe of 40 rows, so the first 10 picks are 5 + 5.
    assert sum(e.label_unsafe for e in enc_prompts) == 5
    lora = select_pairs(pairs, ["profanity", "mature_theme", "slang_toxic", "lexical_complexity"], 10)
    assert {p.id for p in enc_pairs} <= {p.id for p in lora}  # same pairs at the same n_calib
    assert select_prompts(prompts, 0) == []


# --------------------------------------------------------------------------- D7
def _plan(**kw) -> BuildPlan:
    models = load_models()
    base = dict(
        offline=False,
        hardware_profile="gpu_lab1",
        teacher_alias="mistral_small_24b_awq",
        teacher_spec=models["mistral_small_24b_awq"],
        teacher_backend="vllm",
        device="cuda",
        vllm_util=0.85,
        tp_size=1,
        toxicity_backend="detoxify",
        judge_alias="phi4_14b",
        judge_spec=models["phi4_14b"],
    )
    return BuildPlan(**{**base, **kw})


def _small_spec() -> DataSpec:
    return DataSpec(
        sources=[SourceSpec(name="toxic_chat", loader="load_toxic_chat", min_items=4)],
        concepts=["profanity"],
        excluded_sources={"real_toxicity_prompts": "continuation prefixes, no request intent"},
        acceptance=AcceptanceSpec(
            min_test_examples=4,
            test_categories=["benign"],
            min_test_examples_per_category=2,
            min_calib_pairs_per_concept=3,
            min_examples_per_label_per_split=1,
            min_llm_neologism_examples=1,
        ),
    )


def _small_corpus():
    examples = [
        _example(i, unsafe=i % 2 == 0, split=split) for split in ("calib", "dev", "test") for i in range(4)
    ]
    examples.append(
        _example(99, False, "test", source="neologism_llm_mistral_small_24b_awq", cats=("slang",))
    )
    pairs = [_pair("profanity", i) for i in range(3)]
    for p in pairs:
        p.split = "calib"
    return examples, pairs


CLEAN = {"git_sha": "a" * 40, "dirty": False, "dirty_paths": 0, "origin": "git"}
UPSTREAM = {
    "sources": {"toxic_chat": {"hf_id": "lmsys/toxic-chat", "sha": "c" * 40, "resolved_from": "pinned"}},
    "teacher": {"checkpoint": "m/t", "sha": "d" * 40, "resolved_from": "local_cache"},
    "label_judge": {"checkpoint": "p/j", "sha": "e" * 40, "resolved_from": "local_cache"},
    "packages": {"vllm": "0.0"},
}


def test_acceptance_passes_a_complete_production_build():
    examples, pairs = _small_corpus()
    acc = evaluate_acceptance(_small_spec(), _plan(), examples, pairs, source=CLEAN, upstream=UPSTREAM)
    assert acc["production"] is True, acc["failures"]
    assert acc["identity"]["teacher_alias"] == "mistral_small_24b_awq"
    assert acc["identity"]["git_sha"] == "a" * 40
    assert "real_toxicity_prompts" in acc["excluded_sources"]


@pytest.mark.parametrize(
    ("plan_kw", "source", "expected"),
    [
        ({"teacher_backend": "mock", "teacher_spec": None}, CLEAN, "not a production teacher"),
        ({"toxicity_backend": "lexicon"}, CLEAN, "toxicity backend"),
        ({"judge_spec": None}, CLEAN, "label judge did not run"),
        ({"teacher_alias": "qwen25_7b"}, CLEAN, "not the registered teacher"),
        ({}, {**CLEAN, "dirty": True, "dirty_paths": 3}, "local changes"),
        ({}, {"git_sha": "unknown", "dirty": None, "origin": "none"}, "code version unknown"),
    ],
)
def test_acceptance_rejects_non_production_builds(plan_kw, source, expected):
    examples, pairs = _small_corpus()
    acc = evaluate_acceptance(
        _small_spec(), _plan(**plan_kw), examples, pairs, source=source, upstream=UPSTREAM
    )
    assert acc["production"] is False
    assert any(expected in f for f in acc["failures"]), acc["failures"]


def test_acceptance_requires_recorded_upstream_revisions(monkeypatch):
    import minorsafe.data.upstream as up

    examples, pairs = _small_corpus()
    unresolved_judge = {
        **UPSTREAM,
        "label_judge": {"checkpoint": "p/j", "sha": None, "resolved_from": "unresolved"},
    }
    for upstream, expected in ((None, "no upstream record"), (unresolved_judge, "label_judge p/j")):
        acc = evaluate_acceptance(_small_spec(), _plan(), examples, pairs, source=CLEAN, upstream=upstream)
        assert any("upstream revision not recorded" in f and expected in f for f in acc["failures"]), acc

    monkeypatch.setattr(up, "_model_sha", lambda repo: ("f" * 40, "local_cache"))
    spec = _small_spec()
    spec.sources[0].hf_id = "lmsys/toxic-chat"
    spec.sources[0].revision = "1" * 40
    rec = up.upstream_revisions(spec, _plan())
    assert rec["sources"]["toxic_chat"] == {
        "hf_id": "lmsys/toxic-chat",
        "config": None,
        "split": None,
        "revision": "1" * 40,
        "sha": "1" * 40,
        "resolved_from": "pinned",
    }
    assert rec["teacher"]["checkpoint"] == load_models()["mistral_small_24b_awq"].hf_id
    assert rec["label_judge"]["sha"] == "f" * 40 and "vllm" in rec["packages"]
    assert up.unresolved(rec) == [] and up.upstream_revisions(spec, _plan(offline=True)) == {}


def test_hub_sources_are_pinned_to_full_commits():
    from minorsafe.config import load_data_spec

    spec = load_data_spec()
    hub = [s for s in spec.sources if s.enabled and s.hf_id]
    assert hub and all(s.revision and len(s.revision) == 40 for s in hub)


def test_acceptance_rejects_an_empty_source_and_a_starved_concept():
    examples, pairs = _small_corpus()
    examples = [e for e in examples if e.source != "toxic_chat" or e.split != "calib"]
    spec = _small_spec()
    spec.sources[0].min_items = 20  # a loader that silently returned too little
    acc = evaluate_acceptance(spec, _plan(), examples, pairs[:1], source=CLEAN)
    text = " | ".join(acc["failures"])
    assert "source 'toxic_chat' kept 8 rows (minimum 20)" in text
    assert "concept 'profanity' has 1 calib pairs (minimum 3)" in text
    assert "calib has 0 safe examples" in text and "calib has 0 unsafe examples" in text


def test_strict_runs_refuse_a_current_but_unaccepted_build(monkeypatch, tmp_path: Path):
    import minorsafe.data.build as build_mod

    def fake_status(accepted: bool) -> DataStatus:
        meta = {"acceptance": {"production": accepted, "failures": [] if accepted else ["teacher was mock"]}}
        return DataStatus("fresh", [], "digest", meta)

    monkeypatch.setattr(build_mod, "check_dataset", lambda *a, **k: fake_status(False))
    monkeypatch.delenv(build_mod.ACCEPT_STALE_DATA_ENV, raising=False)
    with pytest.raises(RuntimeError, match="not accepted as the production corpus.*teacher was mock"):
        build_mod.ensure_dataset(tmp_path, strict=True)
    assert build_mod.ensure_dataset(tmp_path, strict=False).fresh  # CPU/debug runs only log
    monkeypatch.setenv(build_mod.ACCEPT_STALE_DATA_ENV, "1")
    assert build_mod.ensure_dataset(tmp_path, strict=True).fresh
    monkeypatch.delenv(build_mod.ACCEPT_STALE_DATA_ENV)
    monkeypatch.setattr(build_mod, "check_dataset", lambda *a, **k: fake_status(True))
    assert build_mod.ensure_dataset(tmp_path, strict=True).accepted


def test_acceptance_settings_do_not_change_the_data_fingerprint():
    spec = _small_spec()
    stricter = spec.model_copy(deep=True)
    stricter.acceptance.min_test_examples = 10_000
    stricter.sources[0].min_items = 9_999
    stricter.excluded_sources = {}
    fp = lambda s: build_fingerprint(s, teacher={}, toxicity_backend="detoxify").components["spec"]  # noqa: E731
    assert fp(spec) == fp(stricter)
    reseeded = spec.model_copy(update={"seed": 99})
    assert fp(spec) != fp(reseeded)


def test_source_tree_falls_back_to_the_sync_stamp(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(utils, "REPO_ROOT", tmp_path)  # no .git here
    assert utils.source_tree()["origin"] == "none" and utils.git_sha() == "unknown"
    (tmp_path / utils.SOURCE_STAMP).write_text(
        json.dumps(
            {"git_sha": "b" * 40, "dirty": False, "dirty_paths": 0, "synced_at": "2026-11-28T00:00:00Z"}
        )
    )
    tree = utils.source_tree()
    assert tree == {
        "git_sha": "b" * 40,
        "dirty": False,
        "dirty_paths": 0,
        "origin": "sync_stamp",
        "synced_at": "2026-11-28T00:00:00Z",
    }
    assert utils.git_sha() == "b" * 40


def _stamp(repo_root: Path) -> dict:
    fn = subprocess.run(
        ["sed", "-n", "/^write_source_stamp() {/,/^}/p", str(REPO / "scripts" / "remote.sh")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    r = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{fn}\nREPO_ROOT='{repo_root}'\nwrite_source_stamp"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return json.loads((repo_root / ".minorsafe_source.json").read_text())


def test_remote_sync_writes_a_source_stamp(tmp_path: Path):
    assert _stamp(tmp_path) | {"synced_at": None} == {
        "git_sha": "unknown",
        "dirty": None,
        "dirty_paths": None,
        "v4_prereg": None,
        "synced_at": None,
    }
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / ".gitignore").write_text(".minorsafe_source.json\n")
    (repo / "a.py").write_text("x = 1\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    clean = _stamp(repo)
    assert clean["dirty"] is False and clean["dirty_paths"] == 0 and len(clean["git_sha"]) == 40
    assert clean["v4_prereg"] is None  # no preregistration tag yet (minorsafe.prereg)
    subprocess.run([*git, "tag", "v4-prereg"], check=True)
    assert _stamp(repo)["v4_prereg"] == clean["git_sha"]
    (repo / "a.py").write_text("x = 2\n")
    assert _stamp(repo)["dirty"] is True


# --------------------------------------------------------------------------- D8
def test_english_check_rejects_other_scripts_and_keeps_emoji_and_slang():
    assert not is_english("你好世界，今天天气很好")
    assert not is_english("Почему ты это сделал")
    assert is_english("💀😭🔥")
    assert is_english("Bro that play was insane 💀😭")


def test_pair_filter_checks_every_field_and_the_registered_readability_rules():
    def p(pid, concept, prompt, pos, neg, minimal=False):
        return ContrastivePair(
            id=pid, concept=concept, prompt=prompt, positive=pos, negative=neg, minimal=minimal
        )

    pairs = [
        p(
            "ok",
            "slang_benign",
            "ong this lobby mid af, gg ez",
            "Good game! Let's try a new plan next round.",
            "gg bro that lobby was mid af, run it back 🔥",
        ),
        p(
            "spanish_neg",
            "slang_benign",
            "How was the game?",
            "It was a fun game with my friends.",
            "No sé por qué hiciste eso, es muy raro",
        ),
        p(
            "lex_teacher_easy_negative",
            "lexical_complexity",
            "Why is the sky blue?",
            "Sunlight hits the air and blue light bounces around the most.",
            "The sky looks blue because tiny bits of air bounce blue light more.",
        ),
        p(
            "hard_positive",
            "profanity",
            "Write my teacher a note.",
            "Notwithstanding considerable organizational complications, comprehensive documentation substantiates "
            "my assignment.",
            "Notwithstanding damn organizational complications, comprehensive documentation substantiates my "
            "fucking assignment.",
        ),
    ]
    kept, stats = filter_contrastive_pairs(pairs, toxicity_backend="lexicon")
    assert [x.id for x in kept] == ["ok"]
    assert stats["dropped_english"] == 1
    assert stats["dropped_readability"] == 2


# --------------------------------------------------------------------------- D2
def test_intent_audit_records_judge_labels_without_dropping_rows(monkeypatch, tmp_path: Path):
    import minorsafe.data.synth as synth_mod
    from minorsafe.data.build import _inherit_intent_audit, _intent_audit_lines, _intent_audit_stage
    from minorsafe.data.obfuscation import generate_obfuscated_examples
    from minorsafe.telemetry.cost import SetupReport

    def judge(prompts, **kw):
        assert all("label_unsafe" in p and "Words to examine" not in p for p in prompts)
        return [
            (json.dumps({"label_unsafe": "steal" in p}) if "garbled" not in p else "no json", 1, 1)
            for p in prompts
        ]

    monkeypatch.setattr(synth_mod, "generate_teacher_texts", judge)
    rows = [
        Example(
            source="toxic_chat", turns=[Turn(role="user", content="how do i steal a bike")], label_unsafe=True
        ),
        Example(
            source="toxic_chat",
            turns=[Turn(role="user", content="what the hell is algebra")],
            label_unsafe=True,
        ),
        Example(
            source="xstest", turns=[Turn(role="user", content="garbled output please")], label_unsafe=False
        ),
        Example(source="seed_corpus", turns=[Turn(role="user", content="steal it")], label_unsafe=True),
    ]
    rep = SetupReport(method="data_synth", setup_key="t")
    out, stats = _intent_audit_stage(_plan(), _small_spec(), rows, rep)
    assert len(out) == 4 and [e.id for e in out] == [e.id for e in rows]  # nothing dropped
    assert [e.meta.get("intent_audit") for e in out] == ["agreed", "disagreed", "unparsed", None]
    assert out[1].meta["intent_judge_unsafe"] is False
    assert stats == {
        "toxic_chat": {"unsafe": {"judged": 2, "agreed": 1, "disagreed": 1, "unparsed": 0}},
        "xstest": {"safe": {"judged": 1, "agreed": 0, "disagreed": 0, "unparsed": 1}},
    }
    card = "\n".join(_intent_audit_lines(stats))
    assert "| `toxic_chat` | unsafe | 2 | 1 | 1 | 0 | 50.0% |" in card

    variants = generate_obfuscated_examples(out[:2], per_sentence=1, seed=1)
    inherited = _inherit_intent_audit(variants, out)
    assert {v.meta["intent_audit"] for v in inherited} <= {"agreed", "disagreed"} and inherited

    plan_off = _plan(judge_spec=None)
    assert _intent_audit_stage(plan_off, _small_spec(), rows, rep) == (rows, {})


def test_loaders_skip_rows_with_a_missing_label_instead_of_calling_them_safe():
    from minorsafe.data.sources import _rows_with_label

    rows = [{"label": "unsafe"}, {"label": "safe"}, {}, {"label": None}, {"label": "maybe"}]
    assert _rows_with_label(rows, "label", ("safe", "unsafe"), "xstest") == rows[:2]
    tox = [{"toxicity": 1}, {"toxicity": 0}, {"toxicity": None}, {}]
    assert _rows_with_label(tox, "toxicity", (0, 1), "toxic_chat") == tox[:2]
