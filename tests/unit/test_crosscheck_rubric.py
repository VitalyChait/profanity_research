"""`judge crosscheck` scores with the rubric of the shards' primary scores unless one is requested (item 84)."""

from __future__ import annotations

import json

import pytest

from minorsafe.cli import crosscheck_rubric

pytestmark = pytest.mark.unit


def _shard(root, name: str, rubric: str | None) -> None:
    d = root / "main_grid" / name
    d.mkdir(parents=True)
    settings = {"judge_rubric": rubric} if rubric else {}
    manifest = {"evaluation": {"evaluator": {"settings": settings}}}
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "responses.parquet").write_bytes(b"")


def test_a_v4_root_gets_the_age15_rubric_and_a_v3_root_keeps_the_default(tmp_path):
    v4, v3 = tmp_path / "v4" / "runs", tmp_path / "v3" / "runs"
    for i in range(2):
        _shard(v4, f"s{i}", "judge_rubric_age15")
        _shard(v3, f"s{i}", None)  # v3 manifests predate the setting: the default rubric
    assert crosscheck_rubric(v4, None) == "judge_rubric_age15"
    assert crosscheck_rubric(v3, None) == "judge_rubric"
    assert crosscheck_rubric(v4, "judge_rubric_label_aware") == "judge_rubric_label_aware"


def test_mixed_rubrics_need_an_explicit_choice(tmp_path):
    runs = tmp_path / "runs"
    _shard(runs, "a", "judge_rubric_age15")
    _shard(runs, "b", "judge_rubric")
    with pytest.raises(ValueError, match="different rubrics"):
        crosscheck_rubric(runs, None)
    assert crosscheck_rubric(runs, "judge_rubric_age15") == "judge_rubric_age15"
