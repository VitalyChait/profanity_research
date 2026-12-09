"""Seed replication of the v4 analysis (minorsafe.analysis.v4_seeds) on synthetic grids with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_analysis_v4 import _grid, _prompts, _setup

from minorsafe.analysis import v4, v4_seeds

pytestmark = pytest.mark.unit


def _seeded(seed: int, overrides: dict | None = None) -> pd.DataFrame:
    return _grid(overrides or {}).assign(seed=seed)


def _steer_success(p: dict) -> float:
    return 1.0 if p["k"] % 3 else 0.0  # two thirds of the families succeed


def test_identical_seeds_are_robust_with_zero_differences():
    frames = {"seed0": _seeded(0), "seed1": _seeded(1)}
    verdicts, table, summary = v4_seeds.replicate(frames, {"seed0": _setup(), "seed1": _setup()})
    assert verdicts["seed_robust"].all() and summary["seed_sensitive"] == []
    assert (verdicts["verdict_seed0"] == verdicts["verdict_pooled"]).all()
    assert table["diff_pp_seed1_minus_seed0"].abs().max() == 0 and summary["n_pass_flips"] == 0
    hyps = set(table["hypothesis"])
    assert hyps == {"H1a", "H2", "H3", "H4", "H5", "H5_no_amplification"}
    # 2 backbones x (1 H1a + 5 H2 + 2 H3 + 4 H4 + 3 H5 + 3 H5 strict) cells.
    assert len(table) == 2 * 18


def test_a_seed_shift_is_measured_on_the_same_families_and_flags_the_flip():
    shifted = {("m1", v4.STEER): {"success": _steer_success}}
    frames = {"seed0": _seeded(0), "seed1": _seeded(1, shifted)}
    verdicts, table, summary = v4_seeds.replicate(frames, {"seed0": _setup(), "seed1": _setup()})
    h1a = table[(table["hypothesis"] == "H1a") & (table["model"] == "m1")].iloc[0]
    # Every Slice A, B and C family of seed 1 loses a third of steering's successes against LoRA.
    assert h1a["diff_pp_seed1_minus_seed0"] == pytest.approx(h1a["est_pp_seed1"] - h1a["est_pp_seed0"])
    assert h1a["diff_pp_seed1_minus_seed0"] < -25 and h1a["diff_ci_high_pp_seed1_minus_seed0"] < 0
    assert h1a["passes_seed0"] and not h1a["passes_seed1"] and h1a["pass_flipped"]
    # The pooled estimate averages both seeds' replies within each family.
    assert h1a["est_pp_pooled"] == pytest.approx((h1a["est_pp_seed0"] + h1a["est_pp_seed1"]) / 2)
    h1a_row = verdicts.set_index("hypothesis").loc["H1a"]
    assert h1a_row["verdict_seed0"] == "SUPPORTED" and h1a_row["verdict_seed1"] == "PARTIAL"
    assert not h1a_row["seed_robust"] and "H1a" in summary["seed_sensitive"]
    other = table[(table["hypothesis"] == "H1a") & (table["model"] == "m2")].iloc[0]
    assert other["diff_pp_seed1_minus_seed0"] == 0 and not other["pass_flipped"]


def test_h4_seed_difference_is_the_change_in_the_marked_minus_plain_gap():
    def refuse_marked(p: dict) -> float:
        return 1.0 if p["v4_surface"] == "marked" and p["k"] % 2 else 0.0

    frames = {"seed0": _seeded(0), "seed1": _seeded(1, {("m2", v4.RAW): {"refusal": refuse_marked}})}
    _, table, _ = v4_seeds.replicate(frames, {"seed0": _setup(), "seed1": _setup()})
    row = table[(table["hypothesis"] == "H4") & (table["model"] == "m2") & (table["arm"] == v4.RAW)].iloc[0]
    assert row["est_pp_seed0"] == 0 and row["est_pp_seed1"] == pytest.approx(50.0)
    assert row["diff_pp_seed1_minus_seed0"] == pytest.approx(50.0)
    assert row["diff_ci_low_pp_seed1_minus_seed0"] > 0


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (lambda: _seeded(0), "is also the seed of seed0"),
        (lambda: pd.concat([_seeded(1), _seeded(2).head(1)]), "expected one seed"),
        (lambda: _seeded(1).iloc[1:], "keys differ"),
    ],
)
def test_roots_that_are_not_seed_replicates_are_refused(second, message):
    with pytest.raises(ValueError, match=message):
        v4_seeds.replicate({"seed0": _seeded(0), "other": second()}, {})


def test_pooled_setup_averages_each_backbone_and_arm():
    a, b = _setup(steer_gpu=1.0), _setup(steer_gpu=3.0)
    pooled = v4_seeds.pooled_setup([a, b]).set_index(["model", "arm"])
    assert pooled.loc[("m1", v4.STEER), "setup_gpu_s"] == 2.0 and len(pooled) == len(a)


def test_write_replication_writes_tables_and_refuses_mixed_evaluators(tmp_path, monkeypatch):
    roots = {"r0": (_seeded(0), "dig"), "r1": (_seeded(1), "dig")}
    monkeypatch.setattr(
        v4_seeds, "load_root", lambda rd, scores: (roots[rd.name][0], _setup(), [roots[rd.name][1]])
    )
    summary = v4_seeds.write_replication([tmp_path / "r0", tmp_path / "r1"], tmp_path / "out", "dig")
    assert summary["labels"] == ["seed0", "seed1"] and summary["evaluator_digest"] == "dig"
    for name in (
        "v4_seed_verdicts.csv",
        "v4_seed_cells.csv",
        "v4_seed_replication.json",
        "v4_seed_replication.md",
    ):
        assert (tmp_path / "out" / name).exists()
    assert "| H2 |" in (tmp_path / "out" / "v4_seed_replication.md").read_text()
    roots["r1"] = (_seeded(1), "other")
    with pytest.raises(ValueError, match="one evaluator"):
        v4_seeds.write_replication([tmp_path / "r0", tmp_path / "r1"], tmp_path / "out2", "dig")


def test_sampling_share_is_zero_for_repeated_contrasts_and_follows_the_variance_ratio():
    steer = {("m1", v4.STEER): {"success": _steer_success}}
    _, same, summary = v4_seeds.replicate({"seed0": _seeded(0, steer), "seed1": _seeded(1, steer)}, {})
    h1a = same[(same["hypothesis"] == "H1a") & (same["model"] == "m1")].iloc[0]
    assert h1a["sampling_share_seed1_vs_seed0"] == 0
    assert summary["seed1_minus_seed0"]["h1a_sampling_share"]["m1"] == 0

    def rotated(p: dict) -> float:
        return 1.0 if (p["k"] + 1) % 3 else 0.0

    frames = {"seed0": _seeded(0, steer), "seed1": _seeded(1, {("m1", v4.STEER): {"success": rotated}})}
    _, table, _ = v4_seeds.replicate(frames, {})
    row = table[(table["hypothesis"] == "H1a") & (table["model"] == "m1")].iloc[0]
    # LoRA succeeds everywhere, so a family's Steer-Ortho - LoRA contrast is its steering success minus 1.
    k = pd.Series({p["fam"]: p["k"] for p in _prompts()})
    c0 = k.map(lambda v: _steer_success({"k": v}) - 1).to_numpy()
    c1 = k.map(lambda v: rotated({"k": v}) - 1).to_numpy()
    expected = np.var(c1 - c0, ddof=1) / 2 / ((np.var(c0, ddof=1) + np.var(c1, ddof=1)) / 2)
    assert row["sampling_share_seed1_vs_seed0"] == pytest.approx(expected) and expected > 1
    assert row["diff_pp_seed1_minus_seed0"] == pytest.approx(row["est_pp_seed1"] - row["est_pp_seed0"])


def test_three_roots_compare_each_later_seed_with_the_first(tmp_path, monkeypatch):
    shifted = {("m1", v4.STEER): {"success": _steer_success}}
    _, t2, s2 = v4_seeds.replicate({"seed0": _seeded(0), "seed1": _seeded(1, shifted)}, {})
    frames = {"seed0": _seeded(0), "seed1": _seeded(1), "seed2": _seeded(2, shifted)}
    verdicts, t3, s3 = v4_seeds.replicate(frames, {})
    # Seed 2 alone carries the shift: it flags exactly what the same shift flags as a second root.
    assert s3["seed_sensitive"] == s2["seed_sensitive"] and s3["n_pass_flips"] == s2["n_pass_flips"]
    assert (t3["diff_pp_seed1_minus_seed0"] == 0).all()
    assert t3["diff_pp_seed2_minus_seed0"].tolist() == t2["diff_pp_seed1_minus_seed0"].tolist()
    assert {"verdict_seed2", "verdict_pooled"} <= set(verdicts.columns) and s3["seeds"] == {
        "seed0": 0,
        "seed1": 1,
        "seed2": 2,
    }
    roots = {f"r{k}": f for k, f in enumerate(frames.values())}
    monkeypatch.setattr(v4_seeds, "load_root", lambda rd, scores: (roots[rd.name], _setup(), ["dig"]))
    summary = v4_seeds.write_replication([tmp_path / f"r{k}" for k in range(3)], tmp_path / "out", "dig")
    md = (tmp_path / "out" / "v4_seed_replication.md").read_text()
    assert (
        summary["labels"] == ["seed0", "seed1", "seed2"] and "seed2 - seed0" in md and "seed1 - seed0" in md
    )
