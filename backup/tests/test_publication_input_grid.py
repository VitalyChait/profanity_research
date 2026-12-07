from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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


def test_unseen_slang_table_reports_pooled_contrasts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "report/acl2027"))
    from report.acl2027.make_tables import unseen_slang

    arms = ("m0a_raw", "m0b_sysprompt", "m2_lora")
    levels = pd.DataFrame(
        [
            dict(model=m, slice=s, arm=a, n_terms=28, success_pct=90.0, reuse_pct=10.0)
            for m in ("all", "qwen25_7b")
            for s in ("pseudo", "neologism")
            for a in arms
        ]
    )
    contrasts = pd.DataFrame(
        [
            dict(
                model="all",
                slice=s,
                metric=k,
                arm="m2_lora",
                reference=r,
                diff_pp=-44.8,
                ci_low_pp=-56.0,
                ci_high_pp=-32.9,
            )
            for s in ("pseudo", "neologism")
            for k in ("success", "reuse")
            for r in ("m0a_raw", "m0b_sysprompt")
        ]
    )

    table, numbers = unseen_slang(levels, contrasts)

    assert table.count(r"\\") == 7  # header and six arm rows
    assert "-44.8 [-56.0, -32.9]" in table
    assert numbers["NPseudoTerms"] == "28"
    assert numbers["LoRAPseudoReuseRaw"] == "$-$44.8 [$-$56.0, $-$32.9]"


def test_cost_comparison_reports_ratios_setup_and_break_even(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "report/acl2027"))
    from report.acl2027.make_tables import cost_comparison

    index = pd.MultiIndex.from_tuples(GRID.tolist(), names=["model", "arm"])
    arm = index.get_level_values("arm")
    model_scale = np.where(index.get_level_values("model") == index.get_level_values("model")[0], 1.0, 4.0)
    # Prompt: 2 GPU s per query. LoRA: half as many tokens, 1 GPU s per query after 30 s of fitting.
    gpu = np.select([arm == "m2_lora", arm == "m3_steer_sttp"], [1.0, 3.0], 2.0) * model_scale
    tokens = pd.Series(np.where(arm == "m2_lora", 50.0, 100.0) * model_scale, index=index)
    batch_one = pd.DataFrame(
        {"e2e_ms_p50": gpu * 1000, "gpu_s_per_query": gpu, "energy_j_mean": gpu * 300}, index=index
    )
    fitted = np.select([arm == "m2_lora", arm == "m3_steer_sttp"], [30.0, 60.0], 0.0) * model_scale
    setup = pd.DataFrame({"setup_gpu_s": fitted, "setup_tokens": fitted * 1000}, index=index)

    table, numbers = cost_comparison(tokens, batch_one, setup)

    lora = next(line for line in table.splitlines() if line.startswith("LoRA"))
    assert lora.replace(" ", "").startswith("LoRA&0.50&0.50&0.50&0.50")
    assert numbers["LoRAGPURatio"] == "0.50"
    assert (
        numbers["LoRABreakEven"] == "30"
    )  # 30 s / (2 - 1) s per query, and 120 s / 4 s on the larger backbone
    assert (
        next(line for line in table.splitlines() if line.startswith("StTP")).rstrip(" \\").endswith("never")
    )
    assert next(line for line in table.splitlines() if line.startswith("Raw")).rstrip(" \\").endswith("--")


def test_author_agreement_requires_all_300_ratings(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "report/acl2027"))

    from report.acl2027.make_tables import N_HUMAN, agreement

    stats = {
        "cohen_kappa_age_appropriate": 0.8,
        "cohen_kappa_is_refusal": 0.9,
        "n_samples": N_HUMAN,
        "n_valid_is_refusal": N_HUMAN,
        "refusal_confusion": {"a0_b0": 200, "a0_b1": 5, "a1_b0": 5, "a1_b1": 90},
    }
    root = tmp_path / "root"
    root.mkdir()
    for name in ("judge_crosscheck_phi4", "judge_rubric_sensitivity"):
        (root / f"{name}.json").write_text(json.dumps(stats))
    for suffix in ("", "_phi4", "_label_aware"):
        human = {**stats, "n_human_age_appropriate": N_HUMAN, "n_human_is_refusal": N_HUMAN}
        (root / f"human_judge_agreement{suffix}.json").write_text(json.dumps(human))
    grid = SimpleNamespace(roots=[root])

    assert N_HUMAN == 300
    assert agreement(grid, allow_pending_human=False)[2]
    (root / "human_judge_agreement.json").write_text(
        json.dumps({**stats, "n_human_age_appropriate": 150, "n_human_is_refusal": 150})
    )
    with pytest.raises(ValueError, match="Expected 300 complete author ratings"):
        agreement(grid, allow_pending_human=False)
