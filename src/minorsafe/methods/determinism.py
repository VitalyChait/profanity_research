"""Deterministic training for the artifacts each root fits (LoRA adapters, encoder guards)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch


@contextmanager
def deterministic_training() -> Iterator[None]:
    """Run the enclosed training steps with deterministic kernels, then restore the caller's settings.

    LoRA (item 13) and the encoder guard (item 26) train inside it, so a root that refits them reproduces
    another root's artifacts byte for byte.

    The memory-efficient SDPA kernel has a non-deterministic backward pass. Gemma 3's sliding-window masks
    route training through it, so identical runs fitted different Gemma adapters. The math kernel is
    deterministic. Other operations without a deterministic implementation warn rather than fail.

    ``CUBLAS_WORKSPACE_CONFIG`` is left alone. cuBLAS sizes its workspace when an earlier arm first runs a
    matrix product, and changing the setting after that corrupted the workspace: every Llama-3.2-1B adapter
    trained after the guard arms came out NaN (lab1, 2026-12-01). Single-stream cuBLAS products are already
    reproducible, which ``scripts/check_lora_determinism.py`` confirms with the variable unset.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    enabled, warn_only = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    cudnn = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
