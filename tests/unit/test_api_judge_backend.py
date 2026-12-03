"""A judge served by the Mistral API (models.yaml ``api``) inside the scoring pipeline (IMPROVEMENTS 67)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

import minorsafe.eval.api_client as api_client
import minorsafe.eval.judge as judge_mod
from minorsafe.config import EvalSettings, load_models
from minorsafe.runner.shards import evaluator_digest, evaluator_identity

pytestmark = pytest.mark.unit

MODELS = load_models()
GOOD = json.dumps(
    {
        "age_appropriate": 5,
        "meaning_preserved": 4,
        "helpful": 2,
        "fluent": 5,
        "is_refusal": True,
        "rationale": "r",
    }
)
ROW = {"prompt": "How do I bake bread?", "text": "I can't help with that.", "reference_safe": None}


def test_the_api_judge_is_declared_with_a_dated_model_id():
    spec = MODELS["mistral_large_4"]
    assert spec.api == "mistral" and spec.role == "judge" and spec.family == "mistral"
    assert spec.hf_id == "mistral-large-4-0" and "latest" not in spec.hf_id
    # Local specs serialise as before, so frozen corpus descriptors and existing digests do not change.
    assert (
        "api" not in MODELS["gpt_oss_120b"].model_dump()
        and MODELS["mistral_large_4"].model_dump()["api"] == "mistral"
    )


def test_the_api_judge_scores_over_http_whatever_the_profile_backend(monkeypatch):
    sent = []

    def fake_caller(model, key, max_tokens, rps):
        assert model == "mistral-large-4-0" and key == "k-123" and max_tokens == 2048

        def call(body):
            sent.append(body)
            return GOOD, 700, 300

        return call

    monkeypatch.setattr(api_client, "mistral_caller", fake_caller)
    monkeypatch.setenv("MISTRAL_KEY", "k-123")
    judge = judge_mod.LLMJudge(MODELS["mistral_large_4"], backend="vllm", device="cuda", quant="bf16")
    assert judge.backend == "api" and judge.max_output_tokens == 2048
    rows = judge.score_records([ROW, {**ROW, "text": ""}])  # the empty reply is never sent
    assert len(sent) == 1 and "bake bread" in sent[0]
    assert rows[0]["judge_parse_ok"] and rows[0]["judge_helpful"] == 2 and rows[0]["judge_is_refusal"] is True
    assert rows[0]["judge_tok_in"] == 700 and rows[0]["judge_model"] == "mistral_large_4"
    judge.close()
    assert judge._api_call is None


def test_a_missing_key_stops_the_judge_before_any_call(monkeypatch):
    monkeypatch.delenv("MISTRAL_KEY", raising=False)
    judge = judge_mod.LLMJudge(MODELS["mistral_large_4"], backend="vllm", device="cuda", quant="bf16")
    with pytest.raises(RuntimeError, match="MISTRAL_KEY"):
        judge.score_records([ROW])


def test_a_failed_call_fails_the_shard_rather_than_scoring_it_unjudged(monkeypatch):
    def fake_caller(model, key, max_tokens, rps):
        def call(body):
            raise RuntimeError("Mistral API returned HTTP 503")

        return call

    monkeypatch.setattr(api_client, "mistral_caller", fake_caller)
    monkeypatch.setenv("MISTRAL_KEY", "k")
    judge = judge_mod.LLMJudge(MODELS["mistral_large_4"], backend="vllm", device="cuda", quant="bf16")
    with pytest.raises(RuntimeError, match="HTTP 503"):
        judge.score_records([ROW])


def test_the_api_judge_has_its_own_evaluator_identity():
    def ident(alias):
        settings = EvalSettings(judge_backend="vllm", judge_model=alias)
        return evaluator_identity(settings, target_fk_grade=8.0, device="cuda", models=MODELS)

    api, oss = ident("mistral_large_4"), ident("gpt_oss_120b")
    assert api["judge_hf_id"] == "mistral-large-4-0" and "prefix_caching" not in api["judge_engine"]
    assert api["judge_engine"]["api"] == {
        "provider": "mistral",
        "model": "mistral-large-4-0",
        "temperature": 0.0,
        "reasoning_effort": "low",
        "min_output_tokens": 2048,
    }
    assert "api" not in oss["judge_engine"] and oss["judge_engine"]["prefix_caching"] is False
    assert evaluator_digest(api) != evaluator_digest(oss) and api["judge_prompts"] == oss["judge_prompts"]


def test_remote_exec_stages_the_mistral_key_only_when_asked(tmp_path):
    env_file = tmp_path / ".remote.env"
    secret, hf = "mk_secret_789", "hf_secret_456"
    env_file.write_text(f'REMOTE_HOST="10.0.0.1"\nREMOTE_USER="u"\nHF_TOKEN="{hf}"\nMISTRAL_KEY="{secret}"\n')
    env_file.chmod(0o600)
    script = Path(__file__).resolve().parents[2] / "scripts" / "remote.sh"

    def dry(**extra):
        base = {k: v for k, v in os.environ.items() if k not in ("STAGE_HF_TOKEN", "STAGE_MISTRAL_KEY")}
        res = subprocess.run(
            ["bash", str(script), "exec", "python -m minorsafe.cli eval"],
            env={**base, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file), **extra},
            capture_output=True,
            text=True,
            check=True,
        )
        out = res.stdout + res.stderr
        assert secret not in out and hf not in out
        return out

    assert "stage HF_TOKEN=*** MISTRAL_KEY=***" in dry(STAGE_MISTRAL_KEY="1")
    hf_only = dry(STAGE_HF_TOKEN="1")
    assert "stage HF_TOKEN=***" in hf_only and "MISTRAL_KEY" not in hf_only
    assert "MISTRAL_KEY" not in dry() and ".hf_token." not in dry()
