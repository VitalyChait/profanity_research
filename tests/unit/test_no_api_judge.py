"""The Mistral API judge is removed (IMPROVEMENTS 133): no model is served by an API, no launch stages a Mistral key,
and the archived Mistral Large 4 scores still count as the LoRA teacher's family."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from minorsafe.analysis.v4 import TEACHER_FAMILY, judge_families
from minorsafe.config import EvalSettings, ModelSpec, load_models
from minorsafe.runner.shards import evaluator_identity

ROOT = Path(__file__).resolve().parents[2]


def test_no_model_is_served_by_an_api():
    models = load_models()
    assert "mistral_large_4" not in models
    assert all("api" not in spec.model_dump() for spec in models.values())
    with pytest.raises(ValidationError, match="api"):
        ModelSpec(
            alias="x",
            hf_id="mistral-large-4-0",
            arch="decoder",
            role="judge",
            family="mistral",
            api="mistral",
        )


def test_the_api_client_and_script_are_gone():
    assert not (ROOT / "src" / "minorsafe" / "eval" / "api_client.py").exists()
    assert not (ROOT / "scripts" / "api_judge.py").exists()


def test_archived_mistral_large_scores_still_need_the_teacher_check():
    responses = pd.DataFrame({"judge_model": ["mistral_large_4", "mistral_large_4"]})
    assert judge_families(responses) == {TEACHER_FAMILY}
    assert judge_families(pd.DataFrame({"judge_model": ["mistral_small_24b_awq"]})) == {TEACHER_FAMILY}
    outside = judge_families(pd.DataFrame({"judge_model": ["gpt_oss_120b", "phi4_14b"]}))
    assert TEACHER_FAMILY not in outside and not any(f.startswith("unknown:") for f in outside)
    assert judge_families(pd.DataFrame({"judge_model": ["someone_else"]})) == {"unknown:someone_else"}


def test_a_local_judge_identity_has_no_api_engine():
    models = load_models()
    for alias in ("gpt_oss_120b", "mistral_small_24b_awq"):
        ident = evaluator_identity(
            EvalSettings(judge_backend="vllm", judge_model=alias),
            target_fk_grade=8.0,
            device="cuda",
            models=models,
        )
        assert "api" not in ident["judge_engine"] and ident["judge_engine"]["prefix_caching"] is False


def test_remote_exec_stages_only_the_hf_token(tmp_path):
    env_file = tmp_path / ".remote.env"
    secret, hf = "mk_secret_789", "hf_secret_456"
    env_file.write_text(f'REMOTE_HOST="10.0.0.1"\nREMOTE_USER="u"\nHF_TOKEN="{hf}"\nMISTRAL_KEY="{secret}"\n')
    env_file.chmod(0o600)

    def dry(**extra):
        base = {k: v for k, v in os.environ.items() if k not in ("STAGE_HF_TOKEN", "STAGE_MISTRAL_KEY")}
        res = subprocess.run(
            ["bash", str(ROOT / "scripts" / "remote.sh"), "exec", "python -m minorsafe.cli eval"],
            env={**base, "DRY_RUN": "1", "REMOTE_ENV_FILE": str(env_file), **extra},
            capture_output=True,
            text=True,
            check=True,
        )
        out = res.stdout + res.stderr
        assert secret not in out and hf not in out
        return out

    assert "MISTRAL_KEY" not in dry(STAGE_MISTRAL_KEY="1") and ".hf_token." not in dry(STAGE_MISTRAL_KEY="1")
    hf_only = dry(STAGE_HF_TOKEN="1")
    assert "stage HF_TOKEN=***" in hf_only and "MISTRAL_KEY" not in hf_only
    assert ".hf_token." not in dry()
