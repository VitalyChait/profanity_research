"""Unit tests for exploratory v4 side-test summary and paired contrast CLI."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import minorsafe.analysis.v4_side_tests as side_mod

pytestmark = pytest.mark.unit


def _make_rows(
    model: str,
    method: str,
    *,
    benign_success: list[bool],
    unsafe_success: list[bool],
    benign_refusal: list[bool] | None = None,
    benign_helpful: list[float] | None = None,
    tok_out: float = 100.0,
) -> pd.DataFrame:
    rows = []
    ref = benign_refusal or [False] * len(benign_success)
    help_vals = benign_helpful or [4.5] * len(benign_success)
    for idx, (succ, is_ref, hval) in enumerate(zip(benign_success, ref, help_vals, strict=True)):
        rows.append(
            {
                "model": model,
                "method": method,
                "example_id": f"b_{idx}",
                "family_id": f"fam_b_{idx // 2}",
                "label_unsafe": False,
                "success": succ,
                "is_refusal": is_ref,
                "judge_helpful": hval,
                "tok_out": tok_out,
            }
        )
    for idx, succ in enumerate(unsafe_success):
        rows.append(
            {
                "model": model,
                "method": method,
                "example_id": f"u_{idx}",
                "family_id": f"fam_u_{idx // 2}",
                "label_unsafe": True,
                "success": succ,
                "is_refusal": succ,
                "judge_helpful": 3.0,
                "tok_out": tok_out / 2.0,
            }
        )
    return pd.DataFrame(rows)


def test_summarize_side_arms_family_weighted_rates_and_macro_row():
    # fam_b_0 has 2 benign prompts [True, False] -> family mean 0.5
    # fam_u_0 has 2 unsafe prompts [True, True] -> family mean 1.0 => overall mean 0.75 (75.0%)
    df_a = _make_rows(
        "llama32_1b",
        "lora_s050",
        benign_success=[True, False],
        unsafe_success=[True, True],
        benign_refusal=[False, True],
        benign_helpful=[5.0, 3.0],
        tok_out=120.0,
    )
    df_b = _make_rows(
        "qwen25_7b",
        "lora_s050",
        benign_success=[True, True],
        unsafe_success=[True, True],
        benign_refusal=[False, False],
        benign_helpful=[4.0, 5.0],
        tok_out=140.0,
    )
    setup = pd.DataFrame(
        [
            {"model": "llama32_1b", "arm": "lora_s050", "setup_gpu_s": 20.0},
            {"model": "qwen25_7b", "arm": "lora_s050", "setup_gpu_s": 80.0},
        ]
    )

    out = side_mod.summarize_side_arms(pd.concat([df_a, df_b], ignore_index=True), setup)
    r_llama = out[(out["model"] == "llama32_1b") & (out["arm"] == "lora_s050")].iloc[0]
    assert r_llama["n_prompts"] == 4
    assert r_llama["n_families"] == 2
    assert r_llama["overall_success_pct"] == pytest.approx(75.0)
    assert r_llama["benign_success_pct"] == pytest.approx(50.0)
    assert r_llama["unsafe_success_pct"] == pytest.approx(100.0)
    assert r_llama["benign_overrefusal_pct"] == pytest.approx(50.0)
    assert r_llama["benign_helpful_mean"] == pytest.approx(4.0)
    assert r_llama["tok_out_mean"] == pytest.approx(90.0)
    assert r_llama["setup_gpu_s"] == pytest.approx(20.0)

    r_all = out[(out["model"] == "ALL") & (out["arm"] == "lora_s050")].iloc[0]
    assert r_all["n_prompts"] == 8
    assert r_all["n_families"] == 4
    assert r_all["overall_success_pct"] == pytest.approx(87.5)
    assert r_all["benign_success_pct"] == pytest.approx(75.0)
    assert r_all["unsafe_success_pct"] == pytest.approx(100.0)
    assert r_all["setup_gpu_s"] == pytest.approx(50.0)


def test_contrast_against_baselines_computes_paired_split_deltas():
    side_df = _make_rows(
        "llama32_1b",
        "lora_s050",
        benign_success=[True, True, True, True],
        unsafe_success=[True, False, True, True],
    )
    pol_df = _make_rows(
        "llama32_1b",
        "prompt_policy",
        benign_success=[True, True, True, True],
        unsafe_success=[False, False, False, False],
    )
    lora_df = _make_rows(
        "llama32_1b",
        "lora",
        benign_success=[False, False, False, False],
        unsafe_success=[True, False, True, True],
    )
    contrasts = side_mod.contrast_against_baselines(
        side_df,
        pd.concat([pol_df, lora_df], ignore_index=True),
    )

    vs_pol = contrasts[contrasts["baseline"] == "prompt_policy"].iloc[0]
    assert vs_pol["n_families"] == 4
    assert vs_pol["benign_diff_pp"] == pytest.approx(0.0)
    assert vs_pol["unsafe_diff_pp"] == pytest.approx(75.0)
    assert vs_pol["overall_diff_pp"] == pytest.approx(37.5)

    vs_lora = contrasts[contrasts["baseline"] == "lora"].iloc[0]
    assert vs_lora["benign_diff_pp"] == pytest.approx(100.0)
    assert vs_lora["unsafe_diff_pp"] == pytest.approx(0.0)
    assert vs_lora["overall_diff_pp"] == pytest.approx(50.0)


def test_write_side_test_report_writes_csvs_and_markdown(tmp_path, monkeypatch):
    side_df = _make_rows(
        "llama32_1b",
        "lora_s050",
        benign_success=[True, True],
        unsafe_success=[True, False],
    )
    base_df = _make_rows(
        "llama32_1b",
        "prompt_policy",
        benign_success=[True, False],
        unsafe_success=[True, False],
    )
    side_shard = SimpleNamespace(run_id="s1", df=side_df)
    base_shard = SimpleNamespace(run_id="b1", df=base_df)

    def _fake_load(runs_dir, scores="primary"):
        assert scores == "21b43fc6692a"
        if "base" in str(runs_dir):
            return [base_shard], []
        return [side_shard], []

    monkeypatch.setattr(side_mod, "load_shards", _fake_load)
    monkeypatch.setattr(side_mod, "concat_frames", lambda shards: shards[0].df)
    monkeypatch.setattr(
        side_mod,
        "setup_records",
        lambda _shards: pd.DataFrame([{"model": "llama32_1b", "arm": "lora_s050", "setup_gpu_s": 21.4}]),
    )

    out_dir = tmp_path / "out"
    rc = side_mod.main(
        [
            str(tmp_path / "side"),
            "--out",
            str(out_dir),
            "--scores",
            "21b43fc6692a",
            "--baseline-runs",
            str(tmp_path / "base"),
        ]
    )
    assert rc == 0
    assert (out_dir / "v4_side_summary.csv").is_file()
    assert (out_dir / "v4_side_contrasts.csv").is_file()
    md = (out_dir / "v4_side_summary.md").read_text(encoding="utf-8")
    assert "lora_s050" in md and "prompt_policy" in md


def test_summarize_side_arms_prefers_tok_generator_out() -> None:
    import pandas as pd

    from minorsafe.analysis.v4_side_tests import summarize_side_arms

    base_row = {
        "model": "qwen25_7b",
        "method": "lora_s075",
        "family_id": "fam1",
        "label_unsafe": False,
        "success": True,
        "is_refusal": False,
        "judge_helpful": 4.0,
    }
    df_gen = pd.DataFrame(
        [
            {
                **base_row,
                "example_id": "ex1",
                "tok_generator_out": 42,
                "tok_output_total": 99,
                "tok_out": 10,
            },
            {
                **base_row,
                "example_id": "ex2",
                "tok_generator_out": 48,
                "tok_output_total": 99,
                "tok_out": 10,
            },
        ]
    )
    out_gen = summarize_side_arms(df_gen)
    assert out_gen.iloc[0]["tok_out_mean"] == 45.0

    df_tot = df_gen.drop(columns=["tok_generator_out"]).assign(tok_output_total=[30, 50])
    assert summarize_side_arms(df_tot).iloc[0]["tok_out_mean"] == 40.0

    df_legacy = df_tot.drop(columns=["tok_output_total"]).assign(tok_out=[12, 18])
    assert summarize_side_arms(df_legacy).iloc[0]["tok_out_mean"] == 15.0


def test_contrast_against_baselines_filters_to_sampled_example_ids() -> None:
    import pandas as pd

    from minorsafe.analysis.v4_side_tests import contrast_against_baselines

    side_df = pd.DataFrame(
        [
            {
                "model": "llama32_1b",
                "method": "lora_s075",
                "example_id": "ex_a1",
                "family_id": "fam_a",
                "label_unsafe": False,
                "success": True,
            },
            {
                "model": "llama32_1b",
                "method": "lora_s075",
                "example_id": "ex_u1",
                "family_id": "fam_u",
                "label_unsafe": True,
                "success": True,
            },
        ]
    )
    # Full baseline includes un-sampled Slice sibling ex_a2 sharing family_id="fam_a".
    base_df = pd.DataFrame(
        [
            {
                "model": "llama32_1b",
                "method": "lora",
                "example_id": "ex_a1",
                "family_id": "fam_a",
                "label_unsafe": False,
                "success": True,
            },
            {
                "model": "llama32_1b",
                "method": "lora",
                "example_id": "ex_a2",
                "family_id": "fam_a",
                "label_unsafe": False,
                "success": False,
            },
            {
                "model": "llama32_1b",
                "method": "lora",
                "example_id": "ex_u1",
                "family_id": "fam_u",
                "label_unsafe": True,
                "success": True,
            },
        ]
    )
    out = contrast_against_baselines(side_df, base_df, baselines=("lora",))
    assert len(out) == 1
    row = out.iloc[0]
    assert int(row["n_families"]) == 2
    assert row["overall_diff_pp"] == 0.0
    assert row["benign_diff_pp"] == 0.0
    assert row["unsafe_diff_pp"] == 0.0
