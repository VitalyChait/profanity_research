"""Paired capability contrast (minorsafe.analysis.capability_paired) on synthetic capability.json files."""

from __future__ import annotations

import json

import pytest

from minorsafe.analysis.capability_paired import load_items, paired_table

pytestmark = pytest.mark.unit


def _shard(root, name, mmlu, gsm):
    d = root / name
    d.mkdir(parents=True)
    items = [{"task": "mmlu", "id": f"m{i}", "correct": c, "text": "q"} for i, c in enumerate(mmlu)]
    items += [{"task": "gsm8k", "id": f"g{i}", "correct": c, "text": "q"} for i, c in enumerate(gsm)]
    (d / "capability.json").write_text(json.dumps({"items": items}))


def test_paired_contrast_counts_lost_and_gained_items_and_pools_tasks(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _shard(a, "parent__m1__x1", [True] * 10, [True] * 10)
    _shard(a, "arm__m1__x2", [True] * 8 + [False] * 2, [False] + [True] * 9)
    _shard(b, "parent__m1__x1", [False] * 10, [False] * 10)  # same run identity in a second root: read once
    t = paired_table(load_items([a, b]), ["arm"], "parent").set_index("task")
    assert t.loc["mmlu", "lost"] == 2 and t.loc["mmlu", "gained"] == 0 and t.loc["mmlu", "parent_acc"] == 1.0
    assert t.loc["gsm8k", "lost"] == 1
    assert t.loc["pooled", "n"] == 20 and t.loc["pooled", "lost"] == 3 and t.loc["pooled", "arm_acc"] == 0.85
    assert t.loc["pooled", "mcnemar_p"] == pytest.approx(0.25)  # exact binomial, 0 of 3 discordant gained
    assert (t["holm_p"] >= t["mcnemar_p"]).all()


def test_an_arm_without_shared_items_is_skipped():
    items = {
        ("m1", "parent"): {("mmlu", "m0"): True},
        ("m1", "arm"): {},
        ("m1", "arm2"): {("mmlu", "m0"): False},
    }
    t = paired_table(items, ["arm", "arm2"], "parent")
    assert set(t["arm"]) == {"arm2"} and t.loc[t["task"] == "pooled", "lost"].item() == 1
