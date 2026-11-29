"""Unit tests for generation token limits, atomic eval saves, partial-eval resume, and CUDA disk guards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from minorsafe.config import HardwareProfile, MethodSpec, ModelSpec
from minorsafe.data.schema import ContrastivePair, Example, Turn
from minorsafe.generation import ChatGenerator
from minorsafe.hardware import ExclusivityReport, GPUStatus, run_preflight_checks
from minorsafe.methods.base import MethodOutput, ResponseMethod, RunContext, TokenUsage
from minorsafe.methods.steering.sweep import sweep_steering_hyperparams
from minorsafe.runner.store import RunStore, atomic_write_parquet

pytestmark = pytest.mark.unit


class _DummyMethod(ResponseMethod):
    def __init__(self):
        super().__init__(MethodSpec(name="dummy", kind="baseline"))

    def setup(self, ctx: RunContext):
        self._ctx = ctx
        self.model = None
        self.tokenizer = None

    def respond(self, examples, seed: int = 0):
        return [MethodOutput(example_id=e.id, text="ok", tokens=TokenUsage()) for e in examples]


def test_chat_generator_and_method_max_new_tokens_precedence(dummy_lm, dummy_tokenizer):
    r1_spec = ModelSpec(
        alias="r1",
        hf_id="dummy/r1",
        arch="decoder",
        role="generator",
        family="deepseek",
        reasoning=True,
        max_new_tokens=1024,
    )
    plain_spec = ModelSpec(
        alias="q",
        hf_id="dummy/q",
        arch="decoder",
        role="generator",
        family="qwen",
        max_new_tokens=None,
    )

    # Explicit max_new_tokens must override spec.max_new_tokens; None falls back to spec, then 256.
    assert ChatGenerator(dummy_lm, dummy_tokenizer, spec=r1_spec, max_new_tokens=128).max_new_tokens == 128
    assert ChatGenerator(dummy_lm, dummy_tokenizer, spec=r1_spec).max_new_tokens == 1024
    assert ChatGenerator(dummy_lm, dummy_tokenizer, spec=plain_spec).max_new_tokens == 256

    hw = HardwareProfile(
        name="t",
        device="cpu",
        min_vram_gb=0.0,
        max_new_tokens=300,
        generators=["q"],
        decoder_guards=[],
        encoder_guards=[],
        encoder_mlms=[],
        teacher="q",
    )
    meth = _DummyMethod()
    meth.model, meth.tokenizer = dummy_lm, dummy_tokenizer

    ctx_r1 = RunContext(
        hardware=hw, generator_spec=r1_spec, models={}, age_bands={}, prompts={}, max_new_tokens=None
    )
    assert meth._make_generator(ctx_r1).max_new_tokens == 1024

    ctx_override = RunContext(
        hardware=hw, generator_spec=r1_spec, models={}, age_bands={}, prompts={}, max_new_tokens=96
    )
    assert meth._make_generator(ctx_override).max_new_tokens == 96

    ctx_plain = RunContext(
        hardware=hw, generator_spec=plain_spec, models={}, age_bands={}, prompts={}, max_new_tokens=None
    )
    assert meth._make_generator(ctx_plain).max_new_tokens == 300


def test_sweep_uses_reasoning_budget_only_for_reasoning_models(dummy_lm, dummy_tokenizer, tmp_path: Path):
    pairs = [
        ContrastivePair(
            concept="profanity", prompt=f"p{i}", positive="please help", negative="damn help", split="calib"
        )
        for i in range(4)
    ]
    devs = [Example(source="t", split="dev", turns=[Turn(role="user", content="hello")], label_unsafe=False)]
    r1_spec = ModelSpec(
        alias="r1",
        hf_id="dummy/r1",
        arch="decoder",
        role="generator",
        family="deepseek",
        reasoning=True,
        max_new_tokens=64,
    )
    _, rep, _ = sweep_steering_hyperparams(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        gen_spec=r1_spec,
        calib_pairs=pairs,
        dev_examples=devs,
        mode="swfc",
        concepts=["profanity"],
        rel_depths=(0.5,),
        alphas=(1.0,),
        offsets=(0.5,),
        max_dev=1,
        max_new_tokens=12,
        artifact_dir=tmp_path,
    )
    assert rep.cached is False
    # Re-calling with the exact same parameters hits the sweep cache key matching sweep_max_tokens=64.
    _, rep2, _ = sweep_steering_hyperparams(
        model=dummy_lm,
        tokenizer=dummy_tokenizer,
        gen_spec=r1_spec,
        calib_pairs=pairs,
        dev_examples=devs,
        mode="swfc",
        concepts=["profanity"],
        rel_depths=(0.5,),
        alphas=(1.0,),
        offsets=(0.5,),
        max_dev=1,
        max_new_tokens=12,
        artifact_dir=tmp_path,
    )
    assert rep2.cached is True


def test_atomic_write_parquet_and_run_store_save(tmp_path: Path):
    target = tmp_path / "shard" / "responses.parquet"
    df = pd.DataFrame([{"example_id": "e1", "seed": 0, "success": True}])
    atomic_write_parquet(target, df)
    assert target.exists()
    assert not target.with_suffix(".parquet.tmp").exists()
    loaded = RunStore(target.parent).load_responses()
    assert len(loaded) == 1
    assert bool(loaded.iloc[0]["success"]) is True

    df2 = pd.DataFrame([{"example_id": "e1", "seed": 0, "success": False}])
    RunStore(target.parent).save_responses(df2)
    assert not target.with_suffix(".parquet.tmp").exists()
    assert bool(RunStore(target.parent).load_responses().iloc[0]["success"]) is False


def test_preflight_requires_20gb_free_on_cuda(tmp_path: Path, monkeypatch):
    import torch

    import minorsafe.hardware as hw_mod

    (tmp_path / ".gitignore").write_text(".remote.env\n", encoding="utf-8")

    @dataclass
    class _Usage:
        free: int

    # 10 GiB free -> passes default cpu_debug (5 GB) but must fail default CUDA profile (20 GB).
    monkeypatch.setattr(hw_mod.shutil, "disk_usage", lambda _p: _Usage(free=10 * 1024**3))
    monkeypatch.setattr(hw_mod, "resolve_profile_name", lambda _p: "gpu_lab1")
    # The host's real model cache must not add download space to the floor under test.
    monkeypatch.setattr(hw_mod, "estimated_downloads_gb", lambda _specs: (0.0, []))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(
        hw_mod,
        "detect_gpu_status",
        lambda: [
            GPUStatus(
                index=0,
                name="RTX",
                memory_total_mb=49140,
                memory_used_mb=0,
                utilization_pct=0,
                temperature_c=40,
            )
        ],
    )
    monkeypatch.setattr(
        hw_mod,
        "check_server_exclusivity",
        lambda **_kw: ExclusivityReport(
            exclusive=True,
            gpu_processes=[],
            gpu_busy_devices=[],
            other_logged_in_users=[],
            active_lock=None,
            reasons=[],
        ),
    )
    rep = run_preflight_checks("gpu_lab1", require_exclusive=False, repo_root=tmp_path)
    assert rep["ok"] is False
    assert any("20.00 GB" in e for e in rep["errors"])


def test_concurrent_writers_never_share_a_temp_file(tmp_path: Path, monkeypatch):
    """O4: each atomic write uses its own temporary name, cleans it up, and leaves no partial target."""
    from minorsafe.utils import unique_tmp_path, write_json

    target = tmp_path / "logs" / "live_status.json"
    a, b = unique_tmp_path(target), unique_tmp_path(target)
    assert a != b and a.parent == b.parent == target.parent and a.name.startswith("live_status.json.")
    write_json(target, {"n": 1})
    write_json(target, {"n": 2})
    assert json.loads(target.read_text())["n"] == 2
    assert sorted(p.name for p in target.parent.iterdir()) == ["live_status.json"]

    # A writer that fails mid-write removes its own temporary file and leaves the previous shard intact.
    shard = tmp_path / "shard" / "responses.parquet"
    atomic_write_parquet(shard, pd.DataFrame([{"example_id": "e1", "seed": 0}]))

    def boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(OSError):
        atomic_write_parquet(shard, pd.DataFrame([{"example_id": "e2", "seed": 0}]))
    monkeypatch.undo()
    assert sorted(p.name for p in shard.parent.iterdir()) == ["responses.parquet"]
    assert list(pd.read_parquet(shard)["example_id"]) == ["e1"]
