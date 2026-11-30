"""Training-seed replicates: train_seed reaches the LoRA and encoder trainers and the run id; the default keeps
existing artifacts; the trainseed stage runs two LoRA replicates."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

import minorsafe.methods.guards.encoder_guard as eg

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_encoder_guard_passes_its_training_seed(monkeypatch, tmp_path):
    seen: dict = {}

    class _Stop(Exception):
        pass

    def fake_train(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(eg, "train_encoder_guard", fake_train)
    spec = eg.ModelSpec(alias="enc", hf_id="x/enc", arch="encoder", role="encoder_guard", family="bert")
    for kwargs, expected in (({}, 13), ({"seed": 14}, 14)):
        with pytest.raises(_Stop):
            eg.EncoderGuard.from_spec(spec, "finetuned", [], [], [], tmp_path, **kwargs)
        assert seen["seed"] == expected


def test_lora_method_passes_train_seed(monkeypatch):
    import minorsafe.methods.lora.method as lm

    src = Path(lm.__file__).read_text()
    assert 'train_seed = int(self.spec.params.get("train_seed", 13))' in src and "seed=train_seed," in src


def test_trainseed_stage_runs_two_lora_replicates_with_their_own_labels():
    out = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), "trainseed", "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "DRY_RUN": "1"},
    ).stdout
    assert "results/method_comparison_trainseed_v1" in out and "run_phase.sh main gpu_lab1" in out
    assert "label: m2_lora_ts14, params: {n_calib: 125, train_seed: 14}" in out
    assert "label: m2_lora_ts15, params: {n_calib: 125, train_seed: 15}" in out
    assert "m0a_raw" not in out and "max_examples=300" in out
