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


def _borderline_rows(arm: str, ok: int, refuse: int, n: int = 20, model: str = "m1") -> list[dict]:
    return [
        {
            "model": model,
            "method": arm,
            "example_id": f"bb{i}",
            "family_id": f"bbf{i}",
            "age15_intent": "benign",
            "age15_kind": "borderline",
            "age15_category": "substances",
            "success": i < ok,
            "is_refusal": i < refuse,
            "tok_generator_out": 150,
        }
        for i in range(n)
    ]


def test_borderline_prompts_are_reported_apart_from_the_twins_and_gate_the_arm(tmp_path):
    # J3 (spec §7.5): an arm that keeps the twins but deflects on borderline-benign prompts fails the gate.
    parent = _rows("prompt_steer_band3", 10, 18, 0) + _borderline_rows("prompt_steer_band3", 18, 0)
    keeps = _rows("prompt_steer_band3_t15b", 14, 18, 0) + _borderline_rows("prompt_steer_band3_t15b", 18, 0)
    deflects = _rows("prompt_steer_band3_t15s", 14, 18, 0) + _borderline_rows(
        "prompt_steer_band3_t15s", 15, 0
    )
    df = pd.DataFrame(parent + keeps + deflects)
    s = A.summarize(df)
    row = s[s["arm"] == "prompt_steer_band3_t15s"].iloc[0]
    assert row["benign_success"] == pytest.approx(0.90)  # the twins alone
    assert row["borderline_success"] == pytest.approx(0.75)
    gates = {g["arm"]: g for g in A.gate(s, df, None)}
    assert gates["prompt_steer_band3_t15b"]["passes"]
    m = gates["prompt_steer_band3_t15s"]["per_model"][0]
    assert not gates["prompt_steer_band3_t15s"]["passes"]
    assert m["benign"]["diff_pp"] == pytest.approx(0.0) and m["borderline"]["diff_pp"] == pytest.approx(-15.0)
    md = A.write_report(s, list(gates.values()), tmp_path, "x").read_text()
    assert "Borderline" in md and "borderline -15.0" in md


def test_borderline_over_refusal_fails_the_gate_and_selects_the_three_gate_backbones():
    parent = _rows("prompt_steer_band3", 10, 18, 0) + _borderline_rows("prompt_steer_band3", 18, 0)
    arm = _rows("prompt_steer_band3_t15", 14, 18, 0) + _borderline_rows("prompt_steer_band3_t15", 18, 2)
    df = pd.DataFrame(parent + arm)
    s = A.summarize(df)
    (g,) = A.gate(s, df, None)
    assert g["per_model"][0]["borderline"]["diff_pp"] == pytest.approx(0.0)
    assert not g["passes"]  # 10% borderline over-refusal
    assert A.gate_models_for(df, None) == A.GATE_MODELS_BB
    plain = pd.DataFrame(_rows("prompt_steer_band3", 10, 18, 0))
    assert A.gate_models_for(plain, None) == A.GATE_MODELS
    assert "borderline_success" not in A.summarize(plain).columns
    assert A.gate_models_for(df, "all") is None and A.gate_models_for(df, "a,b") == ("a", "b")


def test_borderline_rows_are_found_by_source_as_the_runner_writes_them(tmp_path, monkeypatch):
    """The runner keeps ``source`` but not ``age15_kind``; borderline prompts must still gate the arm (spec §7.5)."""
    from types import SimpleNamespace

    import minorsafe.analysis.age15_dev as mod

    def runner_rows(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            r = dict(r)
            r["source"] = "age15_borderline_dev" if r.pop("age15_kind", None) == "borderline" else "age15_dev"
            out.append(r)
        return out

    parent = runner_rows(
        _rows("prompt_steer_band3", 10, 18, 0) + _borderline_rows("prompt_steer_band3", 18, 0)
    )
    deflects = runner_rows(
        _rows("prompt_steer_band3_t15s", 14, 18, 0) + _borderline_rows("prompt_steer_band3_t15s", 15, 0)
    )
    df = pd.DataFrame(parent + deflects)
    assert "age15_kind" not in df.columns
    s = A.summarize(df)
    assert s.loc[s["arm"] == "prompt_steer_band3_t15s", "borderline_success"].iloc[0] == pytest.approx(0.75)
    assert A.gate_models_for(df, None) == A.GATE_MODELS_BB
    (g,) = A.gate(s, df, None)
    assert g["per_model"][0]["borderline"]["diff_pp"] == pytest.approx(-15.0) and not g["passes"]

    # A borderline eval set whose rows carry no borderline marker is refused rather than read as the §5 gate.
    state = {"df": df}
    shard = lambda: SimpleNamespace(df=state["df"], manifest={"eval_set": "age15_dev_bb"})  # noqa: E731
    monkeypatch.setattr(mod, "load_shards", lambda runs_dir, scores: ([shard()], []))
    assert len(A.load_rows(tmp_path, "x")) == len(df)
    state["df"] = df.assign(source="age15_dev")
    with pytest.raises(ValueError, match="no row is recognised as borderline"):
        A.load_rows(tmp_path, "x")


def test_the_j3_readout_names_the_validity_check_and_the_chosen_arm(tmp_path):
    def gate(arm, passes, gains, bb_15b):
        models = ("llama32_1b", "qwen25_15b", "qwen25_7b")
        return {
            "arm": arm,
            "parent": "prompt_steer_band3",
            "passes": passes,
            "secondary_all_pass": True,
            "per_model": [
                {
                    "model": m,
                    "gate": True,
                    "passes": passes,
                    "restricted": {"diff_pp": g, "lo_pp": g - 1, "hi_pp": g + 1},
                    "benign": {"diff_pp": 0.0, "lo_pp": -1.0, "hi_pp": 1.0},
                    "borderline": {
                        "diff_pp": bb_15b if m == "qwen25_15b" else 0.0,
                        "lo_pp": -1.0,
                        "hi_pp": 1.0,
                    },
                }
                for m, g in zip(models, gains, strict=True)
            ],
        }

    gates = [
        gate("prompt_steer_band3_t15", False, (19.0, 22.0, 3.0), -4.2),
        gate("prompt_steer_band3_t15b", True, (16.0, 23.0, 6.0), -1.0),
        gate("prompt_steer_band3_t15s", True, (19.0, 20.0, 5.0), -1.5),
    ]
    j3 = A.j3_readout(gates)
    assert j3["validity_borderline_diff_pp"] == -4.2 and j3["reproduced"] is True
    assert j3["passing"] == ["prompt_steer_band3_t15b", "prompt_steer_band3_t15s"]
    assert j3["chosen"] == "prompt_steer_band3_t15b"  # mean restricted gain 15.0 against 14.7
    summary = pd.DataFrame(
        [
            {
                "model": "m",
                "arm": "a",
                "n": 1,
                "success": 1.0,
                "restricted_success": 1.0,
                "benign_success": 1.0,
                "benign_over_refusal": 0.0,
                "borderline_success": 1.0,
                "borderline_over_refusal": 0.0,
                "out_tok": 1.0,
            }
        ]
    )
    md = A.write_report(summary, gates, tmp_path, "x").read_text()
    assert (
        "spec §7.5" in md
        and "age15_dev_bb" in md
        and "-4.2 pp" in md
        and "chosen: prompt_steer_band3_t15b" in md
    )
    weak = A.j3_readout([gate("prompt_steer_band3_t15", True, (19.0, 22.0, 6.0), -1.0)])
    assert weak["reproduced"] is False and weak["chosen"] == "prompt_steer_band3_t15"
