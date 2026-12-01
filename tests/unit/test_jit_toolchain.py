"""vLLM's FlashInfer sampler compiles its kernels on the GB10 and needs ninja and nvcc on PATH."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from minorsafe.hardware import ensure_jit_toolchain

pytestmark = pytest.mark.unit


def test_environment_bin_and_cuda_compiler_join_path(tmp_path: Path, monkeypatch):
    cuda = tmp_path / "cuda"
    (cuda / "bin").mkdir(parents=True)
    (cuda / "bin" / "nvcc").write_text("#!/bin/sh\n")
    (cuda / "bin" / "nvcc").chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("CUDA_HOME", str(cuda))

    ensure_jit_toolchain()
    ensure_jit_toolchain()  # idempotent

    path = os.environ["PATH"].split(os.pathsep)
    assert path[0] == str(Path(sys.executable).parent)  # the environment's ninja wins
    assert path.count(str(cuda / "bin")) == 1 and path.count(path[0]) == 1
    assert os.environ["CUDA_HOME"] == str(cuda)


def test_path_is_left_alone_when_the_tools_are_already_there(tmp_path: Path, monkeypatch):
    nvcc_dir = tmp_path / "bin"
    nvcc_dir.mkdir()
    (nvcc_dir / "nvcc").write_text("#!/bin/sh\n")
    (nvcc_dir / "nvcc").chmod(0o755)
    original = os.pathsep.join([str(Path(sys.executable).parent), str(nvcc_dir), "/usr/bin"])
    monkeypatch.setenv("PATH", original)
    monkeypatch.delenv("CUDA_HOME", raising=False)

    ensure_jit_toolchain()

    assert os.environ["PATH"] == original
    assert "CUDA_HOME" not in os.environ
