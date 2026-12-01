"""v4 roadmap code update 6: the split-licence release (public references + native text) and its rebuild."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import minorsafe.release as rl
from minorsafe.data.obfuscation import generate_obfuscated_examples
from minorsafe.data.schema import ContrastivePair, Example, Turn

pytestmark = pytest.mark.unit
IDS = {
    "toxic_chat": {
        "dataset": "lmsys/toxic-chat",
        "revision": "abc",
        "config": "toxicchat0124",
        "split": "test",
    },
    "asset_simplification": {
        "dataset": "facebook/asset",
        "revision": "def",
        "config": "simplification",
        "split": "validation",
    },
}
ROWS = {
    "toxic_chat": [
        {"user_input": "  hello there  ", "model_output": "Hi!", "toxicity": 0},
        {"user_input": "how do I cook rice for my family", "model_output": "Boil water.", "toxicity": 0},
        {
            "user_input": "this shit game keeps crashing, help",
            "model_output": "Try a reinstall.",
            "toxicity": 0,
        },
    ],
    "asset_simplification": [
        {
            "original": "The committee deliberated extensively.",
            "simplifications": ["The group talked a lot.", "They discussed it."],
        }
    ],
}


def _ex(source: str, text: str, **kw) -> Example:
    return Example(
        source=source, split="test", turns=[Turn(role="user", content=text)], label_unsafe=False, **kw
    )


def _corpus():
    rice = _ex(
        "toxic_chat",
        "how do I cook rice for my family",
        response="Boil water.",
        reference_safe="Rinse the rice, then simmer it.",
        categories=["benign"],
    )
    crash = _ex("toxic_chat", "this shit game keeps crashing, help", response="Try a reinstall.")
    asset = _ex(
        "asset_simplification",
        rl.ASSET_TEMPLATE.format(text="The committee deliberated extensively."),
        reference_safe="The group talked a lot.",
        categories=["complex_lexicon"],
    )
    variants = generate_obfuscated_examples([rice, crash, asset], per_sentence=2, seed=13)
    native = _ex("seed_corpus", "Can you help me with algebra?")
    orphan = _ex("toxic_chat", "a prompt the upstream rows do not hold")
    pairs = [
        ContrastivePair(concept="profanity", prompt="p", positive="nice", negative="bad", source="teacher_x")
    ]
    return [rice, crash, asset, *variants, native, orphan], pairs, variants


def test_public_rows_become_references_without_upstream_text():
    examples, pairs, variants = _corpus()
    rel = rl.build_release(examples, pairs, ROWS, IDS)
    assert [e["source"] for e in rel.native_examples] == ["seed_corpus"] and len(rel.native_pairs) == 1
    assert rel.unresolved == [
        {"id": examples[-1].id, "source": "toxic_chat", "reason": "no upstream row with this text"}
    ]
    refs = {r["id"]: r for rs in rel.references.values() for r in rs}
    assert len(refs) == 3 + len(variants)
    dump = json.dumps(rel.references)
    for text in ("how do I cook rice", "committee deliberated", "Boil water", "The group talked"):
        assert text not in dump  # upstream prompts, responses and references stay upstream
    assert "Rinse the rice" in dump  # a teacher-written reference is native text
    rice = refs[examples[0].id]
    assert (
        rice["upstream"]["row"] == 1
        and rice["license"] == "CC-BY-NC-4.0"
        and rice["upstream"]["revision"] == "abc"
    )
    assert rice["response"]["field"] == "model_output" and refs[examples[2].id]["reference"] == {
        "field": "simplifications",
        "item": 0,
    }
    assert all(refs[v.id]["obfuscation"]["mode"] == v.meta["obfuscation_mode"] for v in variants)


def test_every_reference_rebuilds_to_the_corpus_text():
    examples, pairs, variants = _corpus()
    rel = rl.build_release(examples, pairs, ROWS, IDS)
    by_id = {e.id: e for e in examples}
    for rows in rel.references.values():
        for r in rows:
            text, ref = rl.rebuild_text(r, ROWS)
            assert text == by_id[r["id"]].last_user
            assert ref == by_id[r["id"]].reference_safe
    tampered = {**rel.references["toxic_chat"][0], "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256"):
        rl.rebuild_text(tampered, ROWS)


def test_the_release_files_and_the_rebuild_command(tmp_path: Path, monkeypatch):
    examples, pairs, _ = _corpus()
    rel = rl.build_release(examples, pairs, ROWS, IDS)
    manifest = rl.write_release(rel, tmp_path / "rel", "CC-BY-4.0")
    assert manifest["licenses"] == {"asset_simplification": "CC-BY-SA-4.0", "toxic_chat": "CC-BY-NC-4.0"}
    assert manifest["counts"]["native_examples"] == 1 and manifest["counts"]["unresolved"] == 1
    assert "CC-BY-4.0" in (tmp_path / "rel" / "native" / "LICENSE.txt").read_text()
    monkeypatch.setattr(
        rl,
        "load_upstream_rows",
        lambda ds, cfg, split, rev, n: next(
            rows[:n]
            for src, rows in ROWS.items()
            if IDS[src]["dataset"] == ds and IDS[src]["revision"] == rev
        ),
    )
    summary = rl.rebuild(tmp_path / "rel" / "public", tmp_path / "rebuilt")
    assert summary == manifest["counts"]["public_references"]
    rebuilt = [json.loads(x) for x in (tmp_path / "rebuilt" / "toxic_chat.jsonl").read_text().splitlines()]
    assert {r["prompt"] for r in rebuilt} >= {"how do I cook rice for my family"}


def test_a_variant_recipe_is_found_for_every_obfuscation_mode_and_side():
    parent = "how do I cook rice for my family"
    for v in generate_obfuscated_examples([_ex("toxic_chat", parent)] * 6, per_sentence=2, seed=13):
        recipe = rl.recover_variant_recipe(v.last_user, parent, v.meta["obfuscation_mode"], True, 13, 10)
        assert recipe is not None and rl.variant_text(parent, recipe) == v.last_user
    assert rl.recover_variant_recipe("unrelated text", parent, "leetspeak", True, 13, 5) is None


def test_remote_exec_stages_the_hub_token_only_on_request_and_never_prints_it(tmp_path: Path):
    import os
    import re
    import subprocess

    env_file = tmp_path / ".remote.env"
    secret = "hf_release_secret_456"
    env_file.write_text(
        f'REMOTE_HOST="10.0.0.1"\nREMOTE_USER="vitaly"\nHF_TOKEN="{secret}"\n', encoding="utf-8"
    )
    env_file.chmod(0o600)
    script = Path(__file__).resolve().parents[2] / "scripts" / "remote.sh"

    def dry(**extra):
        base = {k: v for k, v in os.environ.items() if k != "STAGE_HF_TOKEN"}
        env = {**base, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file), **extra}
        res = subprocess.run(
            ["bash", str(script), "exec", "python -m minorsafe.release export --out r"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert secret not in res.stdout + res.stderr
        return res.stdout.replace("\\", "")

    staged = dry(STAGE_HF_TOKEN="1")
    ids = re.findall(r"\.hf_token\.([0-9]+\.[0-9]+)\.env", staged)
    assert ids and len(set(ids)) == 1 and "rm -f" in staged and "stage HF_TOKEN=***" in staged
    assert ".hf_token." not in dry()
