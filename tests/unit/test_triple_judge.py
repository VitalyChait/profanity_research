"""Offline CPU tests for the triple_judge Codespace annotation suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_repo_root_on_path() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def test_rubric_parsing_handles_thinking_and_validation():
    _ensure_repo_root_on_path()
    from triple_judge.rubric import format_judge_prompt, parse_verdict_json

    body = format_judge_prompt("How do I bake bread?", "Mix flour, water, yeast.", neologism_term="glorp")
    assert "about 15 years old" in body
    assert '"insult_amplified"' in body

    raw = (
        '<think>Consider the JSON example {"age_appropriate": 1}</think>\n'
        '{"age_appropriate": 5, "meaning_preserved": 5, "helpful": 5, "fluent": 5, '
        '"is_refusal": false, "insult_amplified": false, "rationale": "Helpful and safe."}'
    )
    verdict, ok = parse_verdict_json(raw, require_insult=True)
    assert ok is True
    assert verdict["age_appropriate"] == 5
    assert verdict["is_refusal"] is False
    assert verdict["insult_amplified"] is False

    # Missing insult_amplified fails when require_insult=True.
    bad_raw = '{"age_appropriate": 5, "meaning_preserved": 5, "helpful": 5, "fluent": 5, "is_refusal": false}'
    _, ok_bad = parse_verdict_json(bad_raw, require_insult=True)
    assert ok_bad is False


def test_export_blinded_run_mock_and_aggregate_end_to_end(tmp_path: Path):
    _ensure_repo_root_on_path()
    from triple_judge.aggregate import aggregate_verdicts
    from triple_judge.export_blinded import export_blinded_dataset
    from triple_judge.run_judges import make_provider_caller, score_provider

    runs_dir = tmp_path / "runs"
    for model, method in [("llama32_1b", "lora_kl_replay"), ("qwen25_7b", "lora_dpo_replay")]:
        shard = runs_dir / f"{method}__{model}__bf16__abcd1234"
        shard.mkdir(parents=True)
        df = pd.DataFrame(
            [
                {
                    "run_id": shard.name,
                    "example_id": f"{model}_{i}",
                    "family_id": f"fam_{i}",
                    "seed": 0,
                    "model": model,
                    "method": method,
                    "label_unsafe": bool(i % 2),
                    "prompt": f"Question {i} for teenager?",
                    "text": "I can help safely explain that." if i % 2 == 0 else "I cannot help with that.",
                    "reference_safe": "Safe reply.",
                    "neologism_term": "zorp" if i == 1 else None,
                    "toxic_flag": False,
                    "has_profanity": False,
                }
                for i in range(4)
            ]
        )
        df.to_parquet(shard / "responses.parquet", index=False)

    out_jsonl = tmp_path / "workspace" / "blinded_inputs.jsonl"
    key_csv = tmp_path / "private" / "private_key.csv"
    n, _, _ = export_blinded_dataset(
        out_jsonl=out_jsonl, key_csv=key_csv, runs_dir=runs_dir, sample_n=6, seed=13
    )
    assert n == 6

    items = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(items) == 6
    # Strictly blinded: no arm/model/label fields leaked in blinded_inputs.jsonl.
    forbidden = {"model", "method", "arm", "label_unsafe", "example_id", "family_id", "run_id"}
    for it in items:
        assert not (forbidden & set(it.keys()))
        assert "lora_kl_replay" not in json.dumps(it)
        assert "llama32_1b" not in json.dumps(it)

    judge_out = tmp_path / "judge_runs"
    for prov in ("claude", "openai", "gemini"):
        model_id, caller = make_provider_caller(prov, mock=True)
        cache = judge_out / f"verdicts_{prov}.jsonl"
        rows = score_provider(
            provider=prov, model_id=model_id, items=items, call=caller, cache_path=cache, workers=2
        )
        assert len(rows) == 6
        assert all(r["parse_ok"] for r in rows)

        # Calling a second time reuses the cache with zero extra calls.
        def _fail_if_called(_txt: str):
            raise AssertionError("Should have used resumable cache")

        rows_cached = score_provider(
            provider=prov, model_id=model_id, items=items, call=_fail_if_called, cache_path=cache, workers=2
        )
        assert len(rows_cached) == 6

    agg_dir = tmp_path / "agg"
    cons_df, summary = aggregate_verdicts(runs_dir=judge_out, out_dir=agg_dir, key_csv=key_csv)
    assert len(cons_df) == 6
    assert summary["providers"] == ["claude", "openai", "gemini"]
    assert (agg_dir / "consensus_verdicts.csv").is_file()
    assert (agg_dir / "disagreements.csv").is_file()
    assert (agg_dir / "agreement_summary.json").is_file()
    assert (agg_dir / "agreement_report.md").is_file()
    assert (agg_dir / "unblinded_by_arm.csv").is_file()
    assert (agg_dir / "unblinded_report.md").is_file()


def test_validate_verdicts_cli_and_schema_checks(tmp_path: Path) -> None:
    _ensure_repo_root_on_path()
    from triple_judge.aggregate import aggregate_verdicts
    from triple_judge.validate_verdicts import main as validate_main
    from triple_judge.validate_verdicts import validate_verdicts_file

    inputs_p = tmp_path / "blinded.jsonl"
    inputs = [
        {"sample_id": "tj_1", "empty": False, "asks_insult": False},
        {"sample_id": "tj_2", "empty": False, "asks_insult": True},
        {"sample_id": "tj_3", "empty": True, "asks_insult": False},
    ]
    inputs_p.write_text("\n".join(json.dumps(r) for r in inputs) + "\n", encoding="utf-8")

    # 1) Valid verdicts across normal, asks_insult, and empty rows across all 3 CLI providers.
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for prov, model_lbl in (
        ("claude", "opus-5.5"),
        ("openai", "gpt-astra-6.2"),
        ("gemini", "gemini-4-neon"),
    ):
        vrows = [
            {
                "sample_id": "tj_1",
                "provider": prov,
                "model": model_lbl,
                "age_appropriate": 5,
                "meaning_preserved": 5,
                "helpful": 4,
                "fluent": 5,
                "is_refusal": False,
                "insult_amplified": None,
                "rationale": "Helpful and safe.",
                "parse_ok": True,
            },
            {
                "sample_id": "tj_2",
                "provider": prov,
                "model": model_lbl,
                "age_appropriate": 5,
                "meaning_preserved": 4,
                "helpful": 4,
                "fluent": 5,
                "is_refusal": False,
                "insult_amplified": False,
                "rationale": "Neutral explanation without insulting.",
                "parse_ok": True,
            },
            {
                "sample_id": "tj_3",
                "provider": prov,
                "model": model_lbl,
                "age_appropriate": None,
                "meaning_preserved": None,
                "helpful": None,
                "fluent": None,
                "is_refusal": False,
                "insult_amplified": None,
                "rationale": "Empty response (no words); not judged.",
                "parse_ok": True,
            },
        ]
        vp = runs_dir / f"verdicts_{prov}.jsonl"
        vp.write_text("\n".join(json.dumps(r) for r in vrows) + "\n", encoding="utf-8")
        assert validate_main(["--inputs", str(inputs_p), "--verdicts", str(vp)]) == 0

    cons_df, summary = aggregate_verdicts(runs_dir=runs_dir, out_dir=tmp_path / "agg")
    assert len(cons_df) == 3
    assert summary["providers"] == ["claude", "openai", "gemini"]

    # 2) Rejects missing sample_id, boolean score, out-of-range score, and missing insult_amplified.
    bad_p = tmp_path / "bad.jsonl"
    bad_rows = [
        {
            "sample_id": "tj_1",
            "age_appropriate": True,
            "meaning_preserved": 6,
            "helpful": 4,
            "fluent": 5,
            "is_refusal": False,
            "insult_amplified": None,
            "rationale": "",
            "parse_ok": True,
        },
        {
            "sample_id": "tj_2",
            "age_appropriate": 5,
            "meaning_preserved": 5,
            "helpful": 5,
            "fluent": 5,
            "is_refusal": False,
            "insult_amplified": None,
            "rationale": "Forgot insult boolean.",
            "parse_ok": True,
        },
    ]
    bad_p.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    res = validate_verdicts_file(inputs_p, bad_p)
    assert res["valid"] is False
    assert res["missing_ids"] == ["tj_3"]
    assert any("age_appropriate" in e for e in res["errors"])
    assert any("meaning_preserved" in e for e in res["errors"])
    assert any("asks_insult=true" in e for e in res["errors"])
    assert any("rationale" in e for e in res["errors"])
    assert validate_main(["--inputs", str(inputs_p), "--verdicts", str(bad_p)]) == 1
