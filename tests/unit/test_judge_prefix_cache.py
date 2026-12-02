"""The vLLM judge runs without prefix caching, so a shard's scores do not depend on earlier shards (item 27)."""

from __future__ import annotations

import logging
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


def test_the_judge_engine_keeps_headroom_when_the_process_still_holds_memory(monkeypatch, caplog):
    """Canary pair 2 (2 December 2026): the worker held 8.03 GiB when the judge took 0.82 of lab1's 47.4 GiB card,
    and a forward pass ran out of memory. The judge now lowers its fraction so 4 GiB stay free."""
    gib = 2**30
    total = int(47.38 * gib)
    # Only the CUDA context held: the configured fraction is kept, so earlier runs are unaffected.
    assert judge_mod.judge_memory_utilization(0.82, int(46.9 * gib), total) == 0.82
    # The failed canary worker: lowered so that free - budget = 4 GiB.
    util = judge_mod.judge_memory_utilization(0.82, int(38.85 * gib), total)
    assert util < 0.82 and (38.85 - util * 47.38) == pytest.approx(4.0, abs=0.05)

    built: dict = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            built.update(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM))
    monkeypatch.setattr(judge_mod, "require_spawnable_main", lambda: None)
    monkeypatch.setattr(judge_mod, "ensure_jit_toolchain", lambda: None)
    monkeypatch.setattr(judge_mod, "load_tokenizer", lambda spec, quant: object())
    monkeypatch.setattr(judge_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(judge_mod.torch.cuda, "empty_cache", lambda: None)

    def no_context():
        raise AssertionError("reading free memory would create a CUDA context")

    # A process that has not used CUDA holds no GPU memory: it reads nothing, so vLLM can still fork (lab2's
    # gpt-oss script failed under spawn when the check created a context).
    monkeypatch.setattr(judge_mod.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(judge_mod.torch.cuda, "mem_get_info", no_context)
    judge_mod.LLMJudge(
        load_models()["mistral_small_24b_awq"],
        backend="vllm",
        device="cuda",
        quant="awq",
        vllm_gpu_memory_utilization=0.82,
    )._ensure_loaded()
    assert built["gpu_memory_utilization"] == 0.82
    monkeypatch.setattr(judge_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(judge_mod.torch.cuda, "memory_allocated", lambda: 8 * gib)
    monkeypatch.setattr(judge_mod.torch.cuda, "memory_reserved", lambda: 8 * gib)
    for free, expected in ((int(46.9 * gib), 0.82), (int(38.85 * gib), util)):
        monkeypatch.setattr(judge_mod.torch.cuda, "mem_get_info", lambda free=free: (free, total))
        judge = judge_mod.LLMJudge(
            load_models()["mistral_small_24b_awq"],
            backend="vllm",
            device="cuda",
            quant="awq",
            vllm_gpu_memory_utilization=0.82,
        )
        with caplog.at_level(logging.INFO):
            judge._ensure_loaded()
        assert built["gpu_memory_utilization"] == expected
    # What the process held before the judge's cleanup: allocated (live tensors) apart from reserved (cache).
    assert (
        "Before the judge engine starts, this process has 8.00 GiB allocated, 8.00 GiB reserved"
        in caplog.text
    )


def test_the_memory_note_reads_nothing_without_a_cuda_context(monkeypatch):
    """After each arm the runner logs what the process still holds; a process that never used CUDA logs nothing
    and does not create a context."""
    from minorsafe import registry

    def no_context():
        raise AssertionError("would create a CUDA context")

    monkeypatch.setattr(registry.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(registry.torch.cuda, "memory_allocated", no_context)
    assert registry.cuda_memory_note() is None
    monkeypatch.setattr(registry.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(registry.torch.cuda, "memory_allocated", lambda: 8.03 * 2**30)
    monkeypatch.setattr(registry.torch.cuda, "memory_reserved", lambda: 8.5 * 2**30)
    monkeypatch.setattr(registry.torch.cuda, "mem_get_info", lambda: (int(38.85 * 2**30), int(47.38 * 2**30)))
    assert registry.cuda_memory_note() == (
        "8.03 GiB allocated, 8.50 GiB reserved, 38.85 of 47.38 GiB free on the device"
    )


def test_freeing_a_model_clears_the_cublas_workspace_before_emptying_the_cache(monkeypatch):
    """The workspace can sit inside a freed model's weight block and stop empty_cache from releasing any of it
    (item 41), so free_model clears it first; a process without a CUDA context clears nothing."""
    from minorsafe import registry

    calls: list[str] = []
    monkeypatch.setattr(registry.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry.torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(
        registry.torch._C, "_cuda_clearCublasWorkspaces", lambda: calls.append("clear_cublas"), raising=False
    )
    monkeypatch.setattr(registry.torch.cuda, "is_initialized", lambda: True)
    registry.free_model()
    assert calls == ["clear_cublas", "empty_cache"]
    calls.clear()
    monkeypatch.setattr(registry.torch.cuda, "is_initialized", lambda: False)
    registry.free_model()
    assert calls == ["empty_cache"]
