"""Setup cost splits into training and inference (minorsafe.cost_kinds)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from minorsafe.cost_kinds import INFERENCE, STAGE_KINDS, TRAINING, cost_by_kind, stage_kind
from minorsafe.telemetry.cost import SetupReport, SetupStage

pytestmark = pytest.mark.unit
SRC = Path(__file__).resolve().parents[2] / "src" / "minorsafe"


def test_every_setup_stage_in_the_code_has_a_kind():
    names = set()
    for path in SRC.rglob("*.py"):
        names |= set(re.findall(r"\.stage\(\s*\"([a-z_]+)\"", path.read_text()))
    assert names, "no SetupReport.stage() calls found"
    assert names <= set(STAGE_KINDS), sorted(names - set(STAGE_KINDS))
    assert set(STAGE_KINDS.values()) == {TRAINING, INFERENCE}


def test_cost_by_kind_sums_recorded_kinds_and_classifies_old_records_by_name():
    stages = [
        {"name": "capture_activations", "kind": "inference", "wall_s": 2.0, "gpu_s": 2.0, "tokens": 100},
        {"name": "fit_directions", "kind": "training", "wall_s": 0.5, "gpu_s": 0.5, "tokens": 0},
        {"name": "sweep_generate", "wall_s": 40.0, "gpu_s": 40.0, "tokens": 9000},  # no kind: by name
        SetupStage(name="train_lora_adapter", wall_s=30.0, gpu_s=30.0, tokens=5000),
    ]
    out = cost_by_kind(stages)
    assert out[TRAINING] == {"wall_s": 30.5, "gpu_s": 30.5, "tokens": 5000.0}
    assert out[INFERENCE] == {"wall_s": 42.0, "gpu_s": 42.0, "tokens": 9100.0}
    assert "unclassified" not in out
    assert cost_by_kind([{"name": "mystery", "gpu_s": 1.0}])["unclassified"]["gpu_s"] == 1.0
    assert cost_by_kind([]) == {
        k: {"wall_s": 0.0, "gpu_s": 0.0, "tokens": 0.0} for k in (TRAINING, INFERENCE)
    }
    assert stage_kind("sweep_hyperparams") == INFERENCE and stage_kind("x", "training") == TRAINING


def test_reports_round_trip_with_kinds_and_tolerate_unknown_fields():
    old = {
        "method": "m",
        "setup_key": "k",
        "stages": [{"name": "train_encoder_head", "gpu_s": 3.0, "tokens": 7, "future_field": 1}],
    }
    rep = SetupReport.from_dict(old)
    assert rep.stages[0].kind == TRAINING
    d = rep.to_dict()
    assert d["stages"][0]["kind"] == TRAINING
    assert d["cost_by_kind"][TRAINING]["gpu_s"] == 3.0 and d["cost_by_kind"][INFERENCE]["gpu_s"] == 0.0
    assert SetupReport.from_dict(d).stages[0] == rep.stages[0]
