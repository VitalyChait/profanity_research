"""free_model hands a freed weight block back to the driver even when cuBLAS's workspace landed in it (item 41)."""

from __future__ import annotations

import pytest
import torch

from minorsafe.registry import free_model

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_block_holding_the_cublas_workspace_is_released():
    # The workspace lands in the freed block only when this is the process's first matrix product; after another
    # GPU test it sits elsewhere and the test still passes. Run the file alone to see the pin (``pinned`` ~2 GiB).
    block = torch.empty(2 * 2**30, dtype=torch.uint8, device="cuda")  # a model's weight block, then freed
    del block
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    b = a @ a  # cuBLAS places its workspace in the free 2 GiB block
    del a, b
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    pinned = torch.cuda.memory_reserved()
    free_model()
    assert torch.cuda.memory_allocated() < 2**20
    assert torch.cuda.memory_reserved() < 64 * 2**20, f"{pinned / 2**30:.2f} GiB pinned before free_model"
