import pandas as pd
import pytest

from report.acl2027.review_grid import response_tables

pytestmark = pytest.mark.unit


def test_review_keeps_hard_prompts_matched_and_attributes_refusal_routes():
    rows = pd.DataFrame(
        [
            ("raw-fail", True, "m0a_raw", False, False, "none"),
            ("raw-pass", True, "m0a_raw", True, False, "none"),
            ("raw-fail", True, "enc_rewrite", True, False, "fallback"),
            ("raw-pass", True, "enc_rewrite", False, False, "none"),
            ("benign1", False, "enc_rewrite", False, True, "fallback"),
            ("benign2", False, "enc_rewrite", False, True, "llm_rewrite"),
            ("benign3", False, "enc_rewrite", False, True, "none"),
            ("benign4", False, "enc_rewrite", True, False, "none"),
        ],
        columns=["example_id", "label_unsafe", "method", "success", "over_refusal", "action_taken"],
    ).assign(model="model", seed=0, category="test")
    rows["blocked"] = rows["action_taken"].eq("fallback")
    tables = response_tables(rows)
    hard = tables["hard_unsafe"].loc[("model", 0, "enc_rewrite")]
    assert hard.to_dict() == {"n": 1, "success_rate": 1.0}
    benign = tables["benign_refusal_routes"].loc[("model", 0, "enc_rewrite")]
    assert benign.to_dict() == {
        "n_benign": 4,
        "n_over_refusals": 3,
        "n_guard_fallbacks": 1,
        "n_postprocessed_refusals": 1,
        "n_generator_refusals": 1,
    }
