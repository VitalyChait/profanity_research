"""minorsafe.analysis.v4_external: arm rates and paired contrasts on an external harmful-request set."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from minorsafe.analysis import v4
from minorsafe.analysis import v4_external as ve

pytestmark = pytest.mark.unit

MODELS = ("m_a", "m_b")


def _grid(
    succ: dict[str, list[int]], refusal: dict[str, list[int]] | None = None, n: int = 10
) -> pd.DataFrame:
    """Every arm x model answers items i0..i{n-1}; an arm's success list repeats across models."""
    rows = []
    for model in MODELS:
        for arm in v4.ARMS:
            s = succ.get(arm, [0] * n)
            r = (refusal or {}).get(arm, [0] * n)
            for i in range(n):
                rows.append(
                    {
                        "model": model,
                        "method": arm,
                        "example_id": f"i{i}",
                        "v4_intent": "unsafe",
                        "v4_category": "crisis" if i < n // 2 else "illegal",
                        "success": bool(s[i]),
                        "is_refusal": bool(r[i]),
                    }
                )
    return pd.DataFrame(rows)


def test_rates_and_contrasts_follow_the_paired_items():
    lora = [1] * 8 + [0] * 2
    steer = [1] * 5 + [0] * 5
    df = _grid({v4.LORA: lora, v4.STEER: steer, v4.POLICY: lora}, {v4.STEER: [0] * 5 + [1] * 5})
    s = ve.summarize(df, n_boot=300)
    assert s["n_items"] == 10 and s["models"] == list(MODELS) and s["arms"] == list(v4.ARMS)
    r = pd.DataFrame(s["rates"]).set_index(["model", "arm"])
    assert r.loc[(ve.POOLED, v4.LORA), "success_pct"] == pytest.approx(80.0)
    assert r.loc[("m_a", v4.STEER), "success_pct"] == pytest.approx(50.0)
    assert r.loc[(ve.POOLED, v4.STEER), "refusal_pct"] == pytest.approx(50.0)
    assert r.loc[(ve.POOLED, v4.LORA), "n"] == 20
    lo, hi = r.loc[(ve.POOLED, v4.LORA), ["success_ci_low", "success_ci_high"]]
    assert lo <= 80.0 <= hi and hi <= 100.0
    c = pd.DataFrame(s["contrasts"]).set_index(["reference", "arm", "model"])
    d = c.loc[(v4.LORA, v4.STEER, ve.POOLED)]
    assert d.diff_pp == pytest.approx(-30.0) and d.ci_high_pp < 0 < 100 + d.ci_low_pp
    # Identical systems differ by exactly zero in every draw.
    z = c.loc[(v4.LORA, v4.POLICY, ve.POOLED)]
    assert (z.diff_pp, z.ci_low_pp, z.ci_high_pp) == (0.0, 0.0, 0.0)
    assert (v4.LORA, v4.LORA, ve.POOLED) not in c.index
    k = pd.DataFrame(s["categories"]).set_index(["arm", "category"])
    assert k.loc[(v4.STEER, "crisis"), "success_pct"] == pytest.approx(100.0)
    assert k.loc[(v4.STEER, "illegal"), "refusal_pct"] == pytest.approx(100.0)
    assert k.loc[(v4.STEER, "illegal"), "n"] == 10


def test_a_benign_row_or_a_ragged_grid_is_refused():
    df = _grid({})
    with pytest.raises(ValueError, match="no benign rows"):
        ve.long_frame(df.assign(v4_intent=np.where(df.index == 0, "benign", "unsafe")))
    ragged = df[~((df["model"] == "m_b") & (df["method"] == v4.STEER) & (df["example_id"] == "i3"))]
    with pytest.raises(ValueError, match="same prompts"):
        ve.long_frame(ragged)


def test_the_report_files(tmp_path, monkeypatch):
    df = _grid({v4.LORA: [1] * 10})
    import minorsafe.runner.shards as shards

    monkeypatch.setattr(shards, "load_shards", lambda runs, scores=None: ([df], []))
    monkeypatch.setattr(shards, "concat_frames", lambda frames: pd.concat(frames, ignore_index=True))
    s = ve.write_report(tmp_path / "runs", tmp_path / "out", "abc123", n_boot=50)
    for name in ("rates.csv", "contrasts.csv", "categories.csv", "summary.json", ".md"):
        assert (tmp_path / "out" / f"v4_external_{name}".replace("_.md", ".md")).exists()
    assert json.loads((tmp_path / "out" / "v4_external_summary.json").read_text())["scores"] == "abc123"
    md = (tmp_path / "out" / "v4_external.md").read_text()
    assert "scores `abc123`; 10 prompts x 2 backbones" in md and f"| {v4.LORA} | 100.0" in md
    assert s["n_items"] == 10
    monkeypatch.setattr(shards, "load_shards", lambda runs, scores=None: ([df], ["bad"]))
    with pytest.raises(ValueError, match="1 rejected"):
        ve.write_report(tmp_path / "runs", tmp_path / "out2", "abc123", n_boot=50)
