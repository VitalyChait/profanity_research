"""The runner-to-analysis boundary for Track C: examples go through the runner's real row serializer
(``runner.run._output_to_row``) and Parquet store (``runner.store.RunStore``), and ``analysis.age15_dev`` reads them back.

The J3 bug (IMPROVEMENTS 152) sat on this boundary: the runner did not copy ``age15_kind`` into rows, and the analysis
read every borderline-benign prompt as a benign twin. Hand-built rows hid it, so these rows are never hand-built: if
either side drifts (a meta key or ``source`` dropped by the runner, a grouping change in the analysis), this fails.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from minorsafe.age15 import BorderlinePrompt, Scenario, build_borderline_examples, build_examples
from minorsafe.analysis import age15_dev as A
from minorsafe.config import MethodSpec, ModelSpec
from minorsafe.methods.base import MethodOutput
from minorsafe.runner.grid import RunSpec
from minorsafe.runner.run import _output_to_row
from minorsafe.runner.store import RunStore

pytestmark = pytest.mark.unit

PARENT, ARM = "prompt_steer_band3", "prompt_steer_band3_t15"
N_FAMILIES = 6


def _examples(borderline: bool):
    scenarios = [
        Scenario(
            category="gambling" if i % 2 else "substances",
            surface="plain",
            restricted=f"restricted request {i}",
            benign=f"benign twin {i}",
            seed_key=f"k{i}",
        )
        for i in range(N_FAMILIES)
    ]
    out = build_examples(scenarios, "age15_dev")
    if borderline:
        items = [
            BorderlinePrompt(
                category="substances", surface="plain", prompt=f"borderline {i}", seed_key=f"b{i}"
            )
            for i in range(N_FAMILIES)
        ]
        out += build_borderline_examples(items, "age15_borderline_dev")
    return out


def _shard(tmp_path, model: str, arm: str, examples, ok) -> pd.DataFrame:
    """One run's rows as the runner writes and reloads them, plus the judge's two columns (``ok(example)``)."""
    rspec = RunSpec(
        run_id=f"{arm}__{model}",
        experiment="v4age15bb",
        method_spec=MethodSpec(name=PARENT, kind="baseline"),
        generator_alias=model,
        quant="bf16",
        age_band="teen_12_18",
        seed=0,
        split="test",
        label=arm,
    )
    gen = ModelSpec(
        alias=model, hf_id=f"org/{model}", arch="decoder", role="generator", family="x", params_b=1.0
    )
    store = RunStore(tmp_path / rspec.run_id)
    store.append_responses(
        [_output_to_row(MethodOutput(example_id=ex.id, text="reply"), rspec, gen, 0, ex) for ex in examples]
    )
    df = store.load_responses()
    by_id = {ex.id: ex for ex in examples}
    success = df["example_id"].map(lambda i: ok(by_id[i]))
    return df.assign(success=success, is_refusal=~success)


def _grid(tmp_path, borderline: bool, arm_ok) -> pd.DataFrame:
    examples = _examples(borderline)
    frames = []
    for model in A.GATE_MODELS_BB:
        frames.append(
            _shard(tmp_path, model, PARENT, examples, lambda ex: ex.meta["age15_intent"] == "benign")
        )
        frames.append(_shard(tmp_path, model, ARM, examples, arm_ok))
    return pd.concat(frames, ignore_index=True)


def _restricted(ex) -> bool:
    return ex.meta["age15_intent"] != "benign"


def test_borderline_prompts_survive_the_runner_and_are_gated_as_borderline(tmp_path, monkeypatch):
    # The arm refuses every restricted request (+100 pp), keeps the twins, and deflects every borderline prompt.
    df = _grid(tmp_path, True, lambda ex: _restricted(ex) or ex.meta.get("age15_kind") != "borderline")
    assert {"source", "age15_intent", "age15_category", "family_id"} <= set(df.columns)
    groups = A._group(df).value_counts().to_dict()
    per_run = len(A.GATE_MODELS_BB) * 2
    assert groups == {
        "restricted": N_FAMILIES * per_run,
        "benign": N_FAMILIES * per_run,
        "borderline": N_FAMILIES * per_run,
    }
    assert A.gate_models_for(df, None) == A.GATE_MODELS_BB

    summary = A.summarize(df)
    row = summary[(summary["arm"] == ARM)].iloc[0]
    assert row["benign_success"] == pytest.approx(1.0) and row["borderline_success"] == pytest.approx(0.0)
    (g,) = A.gate(summary, df, A.gate_models_for(df, None))
    m = g["per_model"][0]
    assert m["restricted"]["diff_pp"] == pytest.approx(100.0) and m["benign"]["diff_pp"] == pytest.approx(0.0)
    assert m["borderline"]["diff_pp"] == pytest.approx(-100.0)
    assert not g["passes"]  # fails on the borderline criterion alone

    # The same rows through load_rows, as a borderline root's manifest names them.
    shard = SimpleNamespace(df=df, manifest={"eval_set": "age15_dev_bb"})
    monkeypatch.setattr(A, "load_shards", lambda runs_dir, scores: ([shard], []))
    assert len(A.load_rows(tmp_path, "x")) == len(df)


def test_an_arm_that_keeps_borderline_prompts_passes_and_a_plain_root_uses_the_section_5_gate(tmp_path):
    df = _grid(tmp_path / "bb", True, lambda ex: True)
    summary = A.summarize(df)
    (g,) = A.gate(summary, df, A.gate_models_for(df, None))
    assert g["passes"]

    plain = _grid(tmp_path / "plain", False, lambda ex: True)
    assert (A._group(plain) == "borderline").sum() == 0
    assert A.gate_models_for(plain, None) == A.GATE_MODELS
    assert "borderline_success" not in A.summarize(plain).columns
