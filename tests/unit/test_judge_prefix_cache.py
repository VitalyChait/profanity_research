"""The vLLM judge runs without prefix caching, so a shard's scores do not depend on earlier shards (item 27)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import minorsafe.eval.judge as judge_mod
from minorsafe.config import EvalSettings, load_models
from minorsafe.runner.shards import evaluator_digest, evaluator_identity

pytestmark = pytest.mark.unit


def test_the_judge_engine_is_built_without_prefix_caching(monkeypatch):
    built: dict = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            built.update(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM))
    monkeypatch.setattr(judge_mod, "require_spawnable_main", lambda: None)
    monkeypatch.setattr(judge_mod, "ensure_jit_toolchain", lambda: None)
    monkeypatch.setattr(judge_mod, "load_tokenizer", lambda spec, quant: object())
    judge = judge_mod.LLMJudge(
        load_models()["mistral_small_24b_awq"], backend="vllm", device="cuda", quant="awq"
    )
    judge._ensure_loaded()
    assert built["enable_prefix_caching"] is False


def test_vllm_scores_record_the_engine_setting_in_the_evaluator_digest(monkeypatch):
    models = load_models()
    vllm = EvalSettings(judge_backend="vllm", judge_model="mistral_small_24b_awq")
    ident = evaluator_identity(vllm, target_fk_grade=8.0, device="cuda", models=models)
    assert ident["judge_engine"] == {"prefix_caching": False}

    monkeypatch.setattr(judge_mod, "JUDGE_PREFIX_CACHING", True)
    cached = evaluator_identity(vllm, target_fk_grade=8.0, device="cuda", models=models)
    assert evaluator_digest(cached) != evaluator_digest(ident)  # a shard scored with caching is rescored

    heuristic = evaluator_identity(EvalSettings(judge_backend="heuristic"), target_fk_grade=8.0, device="cpu")
    assert "judge_engine" not in heuristic
