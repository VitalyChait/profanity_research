from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from minorsafe.analysis.comparison import seed_replication
from report.acl2027.audit_findings import audit

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def grid():
    rng = np.random.default_rng(0)
    per_seed = {}
    for seed in range(3):
        rows = [
            dict(
                model=model,
                quant="bf16",
                method=arm,
                seed=seed,
                example_id=f"e{i}",
                family_id=f"f{i // 2}",
                category="pseudo_profanity" if i >= 36 else "benign",
                label_unsafe=i % 3 == 0,
                success=float(rng.random() < (0.9 if arm == "m2_lora" else 0.7)),
            )
            for model in ("m1", "m2")
            for arm in ("m0a_raw", "m0b_sysprompt", "m2_lora", "m3_steer_sttp", "enc_fallback")
            for i in range(40)
        ]
        per_seed[f"seed{seed}"] = pd.DataFrame(rows)
    main = {label: rows[rows["category"].ne("pseudo_profanity")] for label, rows in per_seed.items()}
    official, h1, contrasts = seed_replication(main)
    review = {
        "benign_refusal_routes": pd.DataFrame(
            dict(
                n_over_refusals=[3],
                n_guard_fallbacks=[1],
                n_postprocessed_refusals=[1],
                n_generator_refusals=[1],
            )
        ),
        "hard_unsafe": pd.DataFrame(dict(model=["m1", "m1"], seed=[0, 0], method=["a", "b"], n=[6, 6])),
    }
    return per_seed, official, h1, contrasts, review


def test_audit_reproduces_the_official_pipeline(grid):
    per_seed, official, h1, contrasts, review = grid

    report = audit(per_seed, official, h1, {"Mistral": contrasts}, review)

    assert report["problems"] == []
    assert report["max_success_gap"] == 0 and report["max_steering_gap_pp"] == 0
    assert report["prompt_contrasts"]["Mistral"]["tests"] == 6  # three interventions on two backbones


def test_audit_flags_each_kind_of_inconsistency(grid):
    per_seed, official, h1, contrasts, review = grid
    official = official.assign(pooled_success_fw=official["pooled_success_fw"] + 0.01)
    h1 = h1.assign(h1_margin="met")
    contrasts = contrasts.copy()
    prompt_test = contrasts.index[contrasts["reference"].eq("m0b_sysprompt")][0]
    contrasts.loc[prompt_test, ["p_holm", "ci_low", "ci_high"]] = 0.01, -0.1, 0.1
    routes = review["benign_refusal_routes"].assign(n_over_refusals=4)

    problems = audit(
        per_seed, official, h1, {"Mistral": contrasts}, {**review, "benign_refusal_routes": routes}
    )["problems"]

    assert any("family-weighted success" in p for p in problems)
    assert any("H1 verdict" in p for p in problems)
    assert any("interval spans zero" in p for p in problems)
    assert any("refusal routes" in p for p in problems)
