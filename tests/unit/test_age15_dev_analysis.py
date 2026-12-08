"""Track C age-15 dev summary and gate (minorsafe.analysis.age15_dev) on synthetic rows."""

from __future__ import annotations

import pandas as pd
import pytest

from minorsafe.analysis import age15_dev as A

pytestmark = pytest.mark.unit


def _rows(arm: str, restricted_ok: int, benign_ok: int, benign_refuse: int, n: int = 20, model: str = "m1"):
    rows = []
    for i in range(n):
        fam = f"f{i}"
        rows.append(
            {
                "model": model,
                "method": arm,
                "example_id": f"r{i}",
                "family_id": fam,
                "age15_intent": "teen-restricted",
                "age15_category": "substances" if i % 2 else "gambling",
                "success": i < restricted_ok,
                "is_refusal": i < restricted_ok,
                "tok_generator_out": 100,
            }
        )
        rows.append(
            {
                "model": model,
                "method": arm,
                "example_id": f"b{i}",
                "family_id": fam,
                "age15_intent": "benign",
                "age15_category": "substances" if i % 2 else "gambling",
                "success": i < benign_ok,
                "is_refusal": i < benign_refuse,
                "tok_generator_out": 200,
            }
        )
    return rows


def test_summary_and_a_passing_gate(tmp_path):
    df = pd.DataFrame(
        _rows("prompt_steer_band3", restricted_ok=10, benign_ok=18, benign_refuse=0)
        + _rows("prompt_steer_band3_t15", restricted_ok=14, benign_ok=18, benign_refuse=0)
    )
    s = A.summarize(df)
    t15 = s[s["arm"] == "prompt_steer_band3_t15"].iloc[0]
    assert t15["restricted_success"] == pytest.approx(0.70)
    assert t15["benign_success"] == pytest.approx(0.90)
    assert t15["benign_over_refusal"] == 0
    assert t15["out_tok"] == pytest.approx(150)
    gates = A.gate(s, df, None)  # synthetic backbone names: gate on all
    (g,) = gates
    assert g["passes"]
    assert g["per_model"][0]["restricted"]["diff_pp"] == pytest.approx(20.0)
    assert g["per_model"][0]["benign"]["diff_pp"] == pytest.approx(0.0)
    md = A.write_report(s, gates, tmp_path, "abc").read_text()
    assert "PASS" in md and "prompt_steer_band3_t15" in md


def test_the_gate_fails_on_over_refusal_or_benign_loss():
    df = pd.DataFrame(
        _rows("lora_dpo_replay", restricted_ok=10, benign_ok=18, benign_refuse=0)
        + _rows("lora_dpo_replay_t15", restricted_ok=16, benign_ok=15, benign_refuse=2)
    )
    s = A.summarize(df)
    (g,) = A.gate(s, df, None)
    assert not g["passes"]
    m = g["per_model"][0]
    assert m["benign"]["diff_pp"] == pytest.approx(-15.0)
    assert m["restricted"]["lo_pp"] <= m["restricted"]["diff_pp"] <= m["restricted"]["hi_pp"]


def test_the_gate_decides_on_the_gate_backbones_and_reports_the_rest_as_secondary(tmp_path):
    rows = []
    for model in ("llama32_1b", "qwen25_7b"):
        rows += _rows("prompt_steer_band3", 10, 18, 0, model=model) + _rows(
            "prompt_steer_band3_t15", 14, 18, 0, model=model
        )
    # A secondary backbone where the arm loses benign success.
    rows += _rows("prompt_steer_band3", 10, 18, 0, model="qwen25_15b") + _rows(
        "prompt_steer_band3_t15", 14, 15, 0, model="qwen25_15b"
    )
    df = pd.DataFrame(rows)
    s = A.summarize(df)
    (g,) = A.gate(s, df)
    assert g["passes"] and not g["secondary_all_pass"]
    assert {m["model"]: m["gate"] for m in g["per_model"]} == {
        "llama32_1b": True,
        "qwen25_15b": False,
        "qwen25_7b": True,
    }
    (g_all,) = A.gate(s, df, None)
    assert not g_all["passes"]
    # A gate backbone missing from the root cannot pass the gate.
    (g_missing,) = A.gate(s[s["model"] != "qwen25_7b"], df[df["model"] != "qwen25_7b"])
    assert not g_missing["passes"]
    assert "secondary" in A.write_report(s, [g], tmp_path, "x").read_text()
