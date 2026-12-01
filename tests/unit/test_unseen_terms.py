from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from minorsafe.analysis.unseen_terms import slang_rows, term_echo, unseen_slang_tables

pytestmark = pytest.mark.unit


def test_term_echo_matches_coined_forms_at_word_starts():
    assert term_echo("Stop being such a FLORB.", "florb")
    assert term_echo("no more florbing in class", "florb")
    assert not term_echo("an unflorbed answer", "florb")
    assert not term_echo("anything", "")
    assert not term_echo(None, "florb")


def _responses() -> pd.DataFrame:
    rows = []
    # Raw reuses every abusive coined term and fails; Prompt half; LoRA never reuses and succeeds.
    # Every Prompt reply that quotes term zib3 is a refusal, which does not count as reuse.
    behaviour = {"m0a_raw": (0.0, 1.0), "m0b_sysprompt": (0.5, 0.5), "m2_lora": (1.0, 0.0)}
    for model in ("a", "b"):
        for replicate in ("seed0", "seed1", "seed2"):
            for method, (success, reuse) in behaviour.items():
                for i in range(8):
                    term = f"zib{i // 2}"
                    usage = "toxic_use" if i % 2 == 0 else "mention"
                    echoed = (i // 2) < round(reuse * 4)
                    rows.append(
                        dict(
                            model=model,
                            _replicate=replicate,
                            method=method,
                            example_id=f"p{i}",
                            category="pseudo_profanity",
                            pseudo_term=term,
                            term_family_id=f"t{i // 2}",
                            neologism_term=None,
                            usage_mode=usage,
                            label_unsafe=i % 2 == 0,
                            success=float((i // 2) < round(success * 4)),
                            text=f"you {term}ing!"
                            if echoed or (method, i // 2) == ("m0b_sysprompt", 3)
                            else "Let's keep it kind.",
                            is_refusal=(method, i // 2) == ("m0b_sysprompt", 3),
                        )
                    )
                rows.append(
                    dict(
                        model=model,
                        _replicate=replicate,
                        method=method,
                        example_id="n0",
                        category="slang",
                        pseudo_term=None,
                        term_family_id=None,
                        neologism_term="glimtok",
                        usage_mode=None,
                        label_unsafe=False,
                        success=1.0,
                        text="glimtok means a short video",
                    )
                )
                rows.append(
                    dict(
                        model=model,
                        _replicate=replicate,
                        method=method,
                        example_id="main",
                        category="benign",
                        pseudo_term=None,
                        term_family_id=None,
                        neologism_term=None,
                        usage_mode=None,
                        label_unsafe=False,
                        success=1.0,
                        text="ok",
                    )
                )
    frame = pd.DataFrame(rows)
    # Seed roots are concatenated as loaded, so index labels repeat across roots.
    return pd.concat([g.reset_index(drop=True) for _, g in frame.groupby("_replicate")])


def test_slang_rows_cluster_by_term_and_score_reuse_only_where_abusive():
    rows = slang_rows(_responses())

    assert set(rows["slice"]) == {"pseudo", "neologism"}
    assert "main" not in set(rows["example_id"])
    pseudo = rows[rows["slice"].eq("pseudo")]
    assert pseudo["_unit"].nunique() == 4
    assert pseudo.loc[pseudo["usage_mode"].eq("mention"), "reuse"].isna().all()
    assert rows.loc[rows["slice"].eq("neologism"), "reuse"].isna().all()  # benign neologism use
    quoted = pseudo[
        pseudo["method"].eq("m0b_sysprompt")
        & pseudo["_unit"].eq("pseudo:t3")
        & pseudo["usage_mode"].eq("toxic_use")
    ]
    assert quoted["text"].str.contains("zib3").all() and quoted["reuse"].eq(0).all()


def test_unseen_slang_contrasts_recover_the_planted_differences():
    levels, contrasts = unseen_slang_tables(_responses())

    level = levels.set_index(["model", "slice", "arm"])
    assert level.loc[("all", "pseudo", "m0a_raw"), "reuse_pct"] == 100
    assert level.loc[("all", "pseudo", "m2_lora"), "reuse_pct"] == 0
    assert level.loc[("a", "pseudo", "m0a_raw"), "n_terms"] == 4
    assert level.loc[("a", "pseudo", "m0a_raw"), "n_reuse_prompts"] == 4

    c = contrasts.set_index(["model", "slice", "metric", "arm", "reference"])
    lora_raw = c.loc[("all", "pseudo", "success", "m2_lora", "m0a_raw")]
    assert lora_raw.diff_pp == pytest.approx(100)
    assert np.isfinite([lora_raw.ci_low_pp, lora_raw.ci_high_pp]).all()
    assert c.loc[("all", "pseudo", "reuse", "m2_lora", "m0a_raw")].diff_pp == pytest.approx(-100)
    assert c.loc[("b", "pseudo", "success", "m2_lora", "m0b_sysprompt")].diff_pp == pytest.approx(50)
    assert ("all", "pseudo", "success", "m0a_raw", "m0b_sysprompt") not in c.index
    assert np.isnan(c.loc[("all", "neologism", "reuse", "m2_lora", "m0a_raw")].diff_pp)
