"""X2: dual-GPU workers share one artifact store, and a lock makes one of them train while the other waits."""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from minorsafe.methods.artifacts import serialized_per_store, store_dir

pytestmark = pytest.mark.unit


def test_the_store_can_be_shared_through_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("MINORSAFE_ARTIFACT_STORE", raising=False)
    assert store_dir(tmp_path / "w1") == tmp_path / "w1" / "artifacts"
    monkeypatch.setenv("MINORSAFE_ARTIFACT_STORE", str(tmp_path / "shared"))
    assert store_dir(tmp_path / "w1") == store_dir(tmp_path / "w2") == tmp_path / "shared"


@serialized_per_store
def _train(model_spec, artifact_dir, log):
    """Train once: the second caller finds the checkpoint the first one wrote."""
    ckpt = Path(artifact_dir) / model_spec.alias
    with open(log, "a") as fh:
        fh.write("enter\n")
    if (ckpt / "done").exists():
        result = "cached"
    else:
        time.sleep(0.3)
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "done").write_text("1")
        result = "trained"
    with open(log, "a") as fh:
        fh.write(f"leave {result}\n")


def test_two_workers_train_the_shared_artifact_once(tmp_path):
    spec = SimpleNamespace(alias="modernbert_base")
    log = tmp_path / "log.txt"
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_train, args=(spec, tmp_path / "store", log)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert log.read_text().splitlines() == ["enter", "leave trained", "enter", "leave cached"]
