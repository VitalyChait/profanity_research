from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from report.acl2027.inputs import DATA_DIGEST, GRID, TAGS, Grid, unique_index

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("problem", "error"),
    [(None, None), ("cohort", "share the evaluator and prompt roster"), ("count", "seed-2 manifests")],
)
def test_publication_grid_validates_prompt_cohorts_across_sampling_seeds(tmp_path, problem, error):
    table = GRID.to_frame(index=False).assign(n_prompts=280)
    for seed, tag in enumerate(TAGS):
        root = tmp_path / f"method_comparison_test_{tag}"
        analysis = root / "analysis"
        analysis.mkdir(parents=True)
        (analysis / "comparison_roster.json").write_text(
            json.dumps(
                {
                    "data_digests": [DATA_DIGEST],
                    "single_evaluator_and_corpus": True,
                    "identical_prompts_across_models": True,
                    "complete": True,
                    "rejected_shards": [],
                    "evaluator_digests": ["evaluator"],
                }
            )
        )
        table.to_csv(analysis / "comparison_table.csv", index=False)
        for model, arm in GRID:
            shard = root / "runs/main_grid" / f"{model}-{arm}"
            shard.mkdir(parents=True)
            manifest = {
                "data_digest": DATA_DIGEST,
                "eval_ids_digest": "b" * 16 if seed == 2 and problem == "cohort" else "a" * 16,
                "expected": {"n": 299 if seed == 2 and problem == "count" else 300},
                "identity": {
                    "generator": model,
                    "label": arm,
                    "seeds": [seed],
                    "example_ids": f"{seed:016x}",
                },
            }
            (shard / "manifest.json").write_text(json.dumps(manifest))

    pooled = tmp_path / "method_comparison_seeds_acl2027_v3/analysis"
    pooled.mkdir(parents=True)
    table.assign(n_responses=840).to_csv(pooled / "comparison_seed_replication.csv", index=False)

    if error:
        with pytest.raises(ValueError, match=error):
            Grid(tmp_path)
    else:
        grid = Grid(tmp_path)
        assert grid.total_rows == 37_800
        pd.testing.assert_index_equal(grid.primary.index, GRID)


def test_text_ranges_keep_the_sign_of_negative_endpoints(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "report/acl2027"))
    from report.acl2027.make_tables import span

    assert span(pd.Series([-0.033, -0.026])) == "$-$3.3 to $-$2.6"
    assert span(pd.Series([-0.01, 0.02])) == "$-$1.0 to 2.0"
    assert span(pd.Series([0.917, 1.0])) == "91.7 to 100.0"
    assert span(pd.Series([0.5, 0.5])) == "50.0"


def test_unique_index_rejects_repeated_keys():
    frame = pd.DataFrame({"model": ["a", "a"], "arm": ["x", "x"], "value": [1, 2]})

    with pytest.raises(ValueError, match="Repeated"):
        unique_index(frame, ["model", "arm"])
    assert unique_index(frame.iloc[:1], ["model", "arm"]).loc[("a", "x"), "value"] == 1
