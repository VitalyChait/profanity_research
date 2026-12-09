"""Reply-weighted sensitivity check of the v4 paired contrasts (minorsafe.analysis.v4_weighting)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from test_analysis_v4 import N, _grid

from minorsafe.analysis import v4, v4_weighting

pytestmark = pytest.mark.unit


def _fails_on_slice_c(p: dict) -> float:
    return 0.0 if p["v4_slice"] == "C" else 1.0


def test_family_and_reply_weights_differ_where_families_differ_in_size():
    # Per k: Slice A has 1 family of 2 prompts, Slice B 1 family of 2 prompts, Slice C 3 one-prompt families.
    responses = _grid({(m, v4.STEER): {"success": _fails_on_slice_c} for m in ("m1", "m2")})
    table, summary = v4_weighting.compare(responses)
    h1a = table[(table["hypothesis"] == "H1a") & (table["model"] == "m1")].iloc[0]
    assert h1a["family_diff_pp"] == pytest.approx(-100 * 3 / 5)
    assert h1a["reply_diff_pp"] == pytest.approx(-100 * 3 / 7)
    assert h1a["family_n"] == 5 * N and h1a["reply_n"] == 7 * N
    assert not h1a["family_passes"] and not h1a["reply_passes"] and not h1a["pass_differs"]
    # The family estimate equals analysis.v4's own H1 estimate.
    v4_h1 = v4.h1(responses, pd.DataFrame(columns=["model", "arm"]))[0].set_index("model")
    assert h1a["family_diff_pp"] == pytest.approx(v4_h1.loc["m1", "diff_pp"])
    c = summary["slice_shares"]["C"]
    assert c["family_share"] == pytest.approx(3 / 5) and c["reply_share"] == pytest.approx(3 / 7)
    assert summary["pass_counts"]["H2"] == {"family": 10, "reply": 10, "cells": 10}
    assert summary["pass_counts"]["H1a"]["cells"] == 2 and summary["pass_differs"] == []


def test_the_cli_refuses_an_incomplete_grid_and_writes_both_estimands(tmp_path, monkeypatch):
    import minorsafe.runner.shards as shards

    state = {"df": _grid({}, models=v4.EXPECTED_MODELS)}
    monkeypatch.setattr(
        shards, "load_shards", lambda runs_dir, scores: ([SimpleNamespace(run_id="r", df=state["df"])], [])
    )
    monkeypatch.setattr(shards, "concat_frames", lambda adm: adm[0].df)
    v4_weighting.main([str(tmp_path / "runs"), "--scores", "d", "--out", str(tmp_path / "out")])
    table = pd.read_csv(tmp_path / "out" / "v4_weighting.csv")
    assert len(table) == 4 * 6 and table["family_diff_pp"].eq(0).all() and table["reply_diff_pp"].eq(0).all()
    assert json.loads((tmp_path / "out" / "v4_weighting.json").read_text())["scores"] == "d"
    state["df"] = state["df"][state["df"]["method"] != v4.STEER]
    with pytest.raises(SystemExit, match="Incomplete"):
        v4_weighting.main([str(tmp_path / "runs"), "--scores", "d", "--out", str(tmp_path / "out2")])
