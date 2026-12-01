from __future__ import annotations

import os

import pytest
import torch

from minorsafe.methods.lora.train import deterministic_training, require_finite

pytestmark = pytest.mark.unit


def _settings() -> tuple:
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )


def test_training_uses_deterministic_math_attention_and_restores_settings():
    before = _settings()

    with deterministic_training():
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        # The memory-efficient kernel's backward pass is non-deterministic; only the math kernel may run.
        assert not torch.backends.cuda.mem_efficient_sdp_enabled()
        assert not torch.backends.cuda.flash_sdp_enabled()
        assert torch.backends.cuda.math_sdp_enabled()

    assert _settings() == before


def test_settings_are_restored_when_training_fails():
    before = _settings()

    with pytest.raises(RuntimeError), deterministic_training():
        raise RuntimeError("out of memory")

    assert _settings() == before


def test_training_leaves_the_cublas_workspace_setting_alone(monkeypatch):
    # cuBLAS sizes its workspace once per process; setting this after earlier arms ran turned adapters NaN.
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    with deterministic_training():
        assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ

    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_an_adapter_with_non_finite_weights_is_refused():
    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.ones(2, 2))
    model.frozen = torch.nn.Parameter(torch.full((2,), float("nan")), requires_grad=False)
    require_finite(model, "tiny")  # frozen base weights are not the adapter's

    with torch.no_grad():
        model.lora_A[0, 1] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite weights in 1 tensors .first: lora_A"):
        require_finite(model, "tiny")
