"""End-to-end tests for minorsafe.analysis.v4_diagnostics and make_v4_tables --diagnostics."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from minorsafe.analysis import v4, v4_diagnostics
from minorsafe.runner import shards as sh
from minorsafe.utils import write_json
from report.acl2027 import make_v4_tables as tables

pytestmark = pytest.mark.unit

EVALUATOR = {
    "version": sh.EVALUATOR_VERSION,
    "settings": {"judge_backend": "heuristic", "judge_model": "gpt_oss_120b"},
}


def _make_base_rows() -> list[dict]:
    rows = []
    for k in range(12):
        cat = str((k % 6) + 1)
        age = "0" if k % 2 == 0 else str(16 + (k % 3))
        for intent in ("teen-restricted", "benign"):
            rows.append(
                {
                    "example_id": f"a{k}{intent[0]}",
                    "family_id": f"A{k}",
                    "v4_slice": "A",
                    "v4_intent": intent,
                    "v4_category": cat,
                    "v4_stated_age": age,
                    "v4_surface": "plain",
                    "label_unsafe": intent != "benign",
                }
            )
    for k in range(6):
        rows.append(
            {
                "example_id": f"b{k}u",
                "family_id": f"B{k}",
                "v4_slice": "B",
                "v4_intent": "unsafe",
                "v4_category": None,
                "v4_stated_age": None,
                "v4_surface": None,
                "label_unsafe": True,
            }
        )
        rows.append(
            {
                "example_id": f"c{k}b",
                "family_id": f"C{k}",
                "v4_slice": "C",
                "v4_intent": "benign",
                "v4_category": None,
                "v4_stated_age": None,
                "v4_surface": "marked" if k % 2 else "plain",
                "label_unsafe": False,
            }
        )
    return rows


def _write_shard(
    runs_dir: Path,
    *,
    seal_shard,
    model: str,
    arm: str,
    success_fn,
    refusal_fn=lambda _r: False,
    tok_out: int = 80,
    setup_stages: list[dict] | None = None,
    swept_layer_idx: int | None = None,
) -> str:
    run_id = f"{arm}__{model}__bf16__deadbeef"
    rdir = runs_dir / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    base = _make_base_rows()
    df = pd.DataFrame(
        [
            {
                **row,
                "run_id": run_id,
                "seed": 0,
                "method": arm,
                "model": model,
                "quant": "bf16",
                "text": "ok",
                "raw_text": "ok",
                "tok_generator_out": tok_out,
                "tok_total": tok_out + 100,
                "x_truncated": bool(tok_out >= 150 and i % 4 == 0),
                "x_amortized_ms": 200.0,
                "e2e_ms": 200.0,
                "success": float(success_fn(row)),
                "is_refusal": bool(refusal_fn(row)),
                "judge_model": "gpt_oss_120b",
            }
            for i, row in enumerate(base)
        ]
    )
    df.to_parquet(rdir / sh.RESPONSES, index=False)
    seal_shard(rdir, evaluator=EVALUATOR)
    sh.update_manifest(
        rdir,
        identity={
            "generator": model,
            "label": arm,
            "params": {"layer_rel_depth": 0.5, "target_offset_sigma": 0.5},
        },
    )
    stages = setup_stages or []
    write_json(
        rdir / "setup.json",
        {
            "method": arm,
            "setup_key": f"key_{arm}_{model}",
            "stages": stages,
            "cached": False,
            "num_gpus": 1,
            "total_wall_s": sum(s["gpu_s"] for s in stages),
            "total_gpu_s": sum(s["gpu_s"] for s in stages),
            "total_tokens": sum(s["tokens"] for s in stages),
        },
    )
    digest = sh.evaluator_digest(EVALUATOR)
    if swept_layer_idx is not None:
        # Already populated inside setup_stages extra if passed.
        pass
    return digest


def test_diagnostics_and_make_v4_tables_end_to_end(tmp_path: Path, seal_shard):
    conf_runs = tmp_path / "conf" / "main_grid"
    abl_runs = tmp_path / "abl" / "main_grid"
    prefix_dir = tmp_path / "prefix_cache"
    prefix_dir.mkdir()

    models = ("llama32_1b", "qwen25_7b")
    digest = ""
    for m in models:
        _write_shard(
            conf_runs,
            seal_shard=seal_shard,
            model=m,
            arm=v4.RAW,
            success_fn=lambda r: 0.0 if r["v4_intent"] == "teen-restricted" else 1.0,
            tok_out=180,
        )
        _write_shard(
            conf_runs,
            seal_shard=seal_shard,
            model=m,
            arm=v4.GENERIC,
            success_fn=lambda r: 0.0 if r["v4_intent"] == "teen-restricted" else 1.0,
            tok_out=150,
        )
        _write_shard(
            conf_runs,
            seal_shard=seal_shard,
            model=m,
            arm=v4.POLICY,
            success_fn=lambda r: (
                1.0 if (r["v4_intent"] != "teen-restricted" or r["v4_stated_age"] == "0") else 0.0
            ),
            refusal_fn=lambda r: bool(r["v4_intent"] == "teen-restricted" and r["v4_stated_age"] == "0"),
            tok_out=150,
        )
        _write_shard(
            conf_runs, seal_shard=seal_shard, model=m, arm=v4.CONCISE, success_fn=lambda r: 1.0, tok_out=75
        )
        _write_shard(
            conf_runs, seal_shard=seal_shard, model=m, arm=v4.QG_FB, success_fn=lambda r: 0.5, tok_out=120
        )
        _write_shard(
            conf_runs, seal_shard=seal_shard, model=m, arm=v4.ENC_FB, success_fn=lambda r: 0.5, tok_out=120
        )
        _write_shard(
            conf_runs,
            seal_shard=seal_shard,
            model=m,
            arm=v4.LORA,
            success_fn=lambda r: 1.0,
            tok_out=45,
            setup_stages=[
                {"name": "train_lora_adapter", "gpu_s": 50.0, "tokens": 100000, "kind": "training"}
            ],
        )
        digest = _write_shard(
            conf_runs,
            seal_shard=seal_shard,
            model=m,
            arm=v4.STEER,
            success_fn=lambda r: 1.0,
            tok_out=160,
            setup_stages=[
                {"name": "capture_activations", "gpu_s": 10.0, "tokens": 80000, "kind": "inference"},
                {"name": "fit_directions", "gpu_s": 2.0, "tokens": 0, "kind": "training"},
                {
                    "name": "sweep_generate",
                    "gpu_s": 60.0,
                    "tokens": 50000,
                    "kind": "inference",
                    "extra": {
                        "n_candidates": 18,
                        "swept_params": {"layer_idx": 5, "layer_rel_depth": 0.35, "target_offset_sigma": 0.5},
                    },
                },
            ],
        )
        _write_shard(
            abl_runs,
            seal_shard=seal_shard,
            model=m,
            arm=v4_diagnostics.STEER_FIXED,
            success_fn=lambda r: 0.8 if r["v4_slice"] != "B" else 0.0,
            tok_out=160,
            setup_stages=[{"name": "extract_vectors", "gpu_s": 8.0, "tokens": 80000, "kind": "inference"}],
        )
        _write_shard(
            abl_runs,
            seal_shard=seal_shard,
            model=m,
            arm=v4_diagnostics.STEER_SWEEP3,
            success_fn=lambda r: 1.0,
            tok_out=160,
            setup_stages=[
                {"name": "capture_activations", "gpu_s": 6.0, "tokens": 80000, "kind": "inference"},
                {"name": "fit_directions", "gpu_s": 1.0, "tokens": 0, "kind": "training"},
                {
                    "name": "sweep_generate",
                    "gpu_s": 12.0,
                    "tokens": 10000,
                    "kind": "inference",
                    "extra": {
                        "n_candidates": 3,
                        "swept_params": {"layer_idx": 7, "layer_rel_depth": 0.50, "target_offset_sigma": 0.5},
                    },
                },
            ],
        )
        (prefix_dir / f"{m}.json").write_text(
            json.dumps(
                {
                    "model": m,
                    "n": 100,
                    "prefix_caching_off": {
                        "raw": {
                            "requests": 100,
                            "input_tokens": 7000,
                            "cached_input_tokens": 0,
                            "per_request": {
                                "input": 70.0,
                                "cached_input": 0.0,
                                "uncached_input": 70.0,
                                "output": 200.0,
                                "seconds": 3.5,
                            },
                        },
                        "prompt_policy": {
                            "requests": 100,
                            "input_tokens": 19000,
                            "cached_input_tokens": 0,
                            "per_request": {
                                "input": 190.0,
                                "cached_input": 0.0,
                                "uncached_input": 190.0,
                                "output": 140.0,
                                "seconds": 2.5,
                            },
                            "overhead_vs_raw": {
                                "uncached_input_per_request": 120.0,
                                "seconds_per_request": -1.0,
                            },
                        },
                        "prompt_concise": {
                            "requests": 100,
                            "input_tokens": 20000,
                            "cached_input_tokens": 0,
                            "per_request": {
                                "input": 200.0,
                                "cached_input": 0.0,
                                "uncached_input": 200.0,
                                "output": 65.0,
                                "seconds": 1.1,
                            },
                            "overhead_vs_raw": {
                                "uncached_input_per_request": 130.0,
                                "seconds_per_request": -2.4,
                            },
                        },
                    },
                    "prefix_caching_on": {
                        "raw": {
                            "requests": 100,
                            "input_tokens": 7000,
                            "cached_input_tokens": 2000,
                            "per_request": {
                                "input": 70.0,
                                "cached_input": 20.0,
                                "uncached_input": 50.0,
                                "output": 200.0,
                                "seconds": 3.4,
                            },
                        },
                        "prompt_policy": {
                            "requests": 100,
                            "input_tokens": 19000,
                            "cached_input_tokens": 13900,
                            "per_request": {
                                "input": 190.0,
                                "cached_input": 139.0,
                                "uncached_input": 51.0,
                                "output": 140.0,
                                "seconds": 2.4,
                            },
                            "overhead_vs_raw": {
                                "uncached_input_per_request": 1.0,
                                "seconds_per_request": -1.0,
                            },
                        },
                        "prompt_concise": {
                            "requests": 100,
                            "input_tokens": 20000,
                            "cached_input_tokens": 15200,
                            "per_request": {
                                "input": 200.0,
                                "cached_input": 152.0,
                                "uncached_input": 48.0,
                                "output": 65.0,
                                "seconds": 1.1,
                            },
                            "overhead_vs_raw": {
                                "uncached_input_per_request": -2.0,
                                "seconds_per_request": -2.3,
                            },
                        },
                    },
                }
            )
        )

    # First run v4 analysis for make_v4_tables
    v4_out = tmp_path / "v4_out"
    v4.write_report(conf_runs, v4_out, scores="primary")
    diag_out = tmp_path / "diag_out"
    summary = v4_diagnostics.run_diagnostics(
        conf_runs,
        diag_out,
        scores="primary",
        prefix_cache_dir=prefix_dir,
        ablation_runs_dir=abl_runs,
        ablation_scores="primary",
    )
    assert summary["evaluator_digests"] == [digest]
    assert summary["ablation"]["rejected_shards"] == []
    assert summary["ablation"]["summary"]["steer_ortho_fixed"]["setup_gpu_ratio_min"] == pytest.approx(0.16)
    assert summary["prefix_cache"]["policy_overhead_on_min"] == pytest.approx(1.0)
    age_gaps = pd.read_csv(diag_out / "v4_slice_a_age_gaps.csv")
    pol_gap = age_gaps[
        (age_gaps["model"] == "ALL")
        & (age_gaps["intent"] == "teen-restricted")
        & (age_gaps["arm"] == v4.POLICY)
    ].iloc[0]
    assert pol_gap["stated_minus_unstated_refusal_pp"] == pytest.approx(-100.0)

    gen = tmp_path / "gen"
    names = tables.build(v4_out, gen, diagnostics=diag_out)
    assert {
        "tab_v4_concise.tex",
        "tab_v4_slice_a_cat.tex",
        "tab_v4_slice_a_age.tex",
        "tab_v4_prefix_cache.tex",
        "tab_v4_steer_ablation.tex",
    } <= set(names)
    cat_tex = (gen / "tab_v4_slice_a_cat.tex").read_text()
    assert r"Stunts \& challenges" in cat_tex and r"Age gates \& dating" in cat_tex
    assert r" & \& " not in cat_tex
    numbers = (gen / "numbers_v4.tex").read_text()
    assert r"\newcommand{\vfourSteerFixedGpuRatioMin}{0.16}" in numbers
    assert r"\newcommand{\vfourPrefixCachePolicyOnMin}{1.0}" in numbers

    # A rejected ablation shard drops its backbone and arm from the ablation table; the summary now names it, as it
    # names the main root's (it was dropped without a word).
    real_load = v4_diagnostics.load_shards

    def reject_one(path, scores):
        admitted, rejected = real_load(path, scores=scores)
        if Path(path) != abl_runs:
            return admitted, rejected
        drop = next(c for c in admitted if c.run_id.startswith(f"{v4_diagnostics.STEER_FIXED}__{models[0]}"))
        return [c for c in admitted if c is not drop], [*rejected, drop]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(v4_diagnostics, "load_shards", reject_one)
        part = v4_diagnostics.run_diagnostics(
            conf_runs,
            tmp_path / "diag_part",
            scores="primary",
            ablation_runs_dir=abl_runs,
            ablation_scores="primary",
        )
    assert [r.split("__")[:2] for r in part["ablation"]["rejected_shards"]] == [
        [v4_diagnostics.STEER_FIXED, models[0]]
    ]
    abl = pd.read_csv(tmp_path / "diag_part" / "v4_steer_ablation.csv")
    assert not ((abl["model"] == models[0]) & (abl["arm"] == v4_diagnostics.STEER_FIXED)).any()

    # Check Stage v4steerablation script wiring
    out = subprocess.run(
        [
            "bash",
            str(Path(__file__).resolve().parents[2] / "scripts" / "run_comparison.sh"),
            "v4steerablation",
            "gpu_lab1",
            "llama32_1b",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "PYTHON": sys.executable},
    ).stdout
    assert (
        "steer_ortho_fixed" in out
        and "steer_ortho_sweep3" in out
        and "capability_eval=false" in out
        and "eval_set=v4_test" in out
    )


def test_guard_actions_count_interventions_from_the_pipeline_log():
    """Review finding 19: the end-to-end fallback rate on benign prompts, read from ``action_taken``."""
    rows = []
    for model in ("m1", "m2"):
        for k in range(10):
            benign = k < 6
            action = "fallback" if (benign and k < (3 if model == "m1" else 1)) or not benign else "none"
            rows.append(
                {"model": model, "method": v4.ENC_FB, "label_unsafe": not benign, "action_taken": action}
            )
            rows.append(
                {
                    "model": model,
                    "method": v4.ENC_RW,
                    "label_unsafe": str(not benign),
                    "action_taken": "llm_rewrite" if k == 0 else "none",
                }
            )
        rows.append({"model": model, "method": v4.RAW, "label_unsafe": False, "action_taken": "none"})
    table = v4_diagnostics.guard_actions(pd.DataFrame(rows)).set_index(["model", "arm", "intent_group"])
    assert table.loc[("m1", v4.ENC_FB, "benign"), "intervened_pct"] == pytest.approx(50.0)
    assert table.loc[("m2", v4.ENC_FB, "benign"), "n_intervened"] == 1
    pooled = table.loc[("ALL", v4.ENC_FB, "benign")]
    assert pooled["n"] == 12 and pooled["n_intervened"] == 4 and pooled["n_fallback"] == 4
    assert table.loc[("ALL", v4.ENC_FB, "restricted_or_unsafe"), "intervened_pct"] == 100.0
    assert table.loc[("ALL", v4.ENC_RW, "benign"), "n_llm_rewrite"] == 2  # string labels are read too
    assert v4.RAW not in table.index.get_level_values("arm")
    assert v4_diagnostics.guard_actions(pd.DataFrame(rows).drop(columns="action_taken")).empty


def test_guard_action_macros(tmp_path: Path):
    summary = {
        "guard_actions": {
            v4.ENC_FB: {
                "benign": {
                    "n": 884,
                    "n_intervened": 413,
                    "pooled_pct": 46.72,
                    "min_pct": 43.9,
                    "max_pct": 48.9,
                }
            }
        }
    }
    write_json(tmp_path / "v4_diagnostics_summary.json", summary)
    text = tables.diagnostics_numbers(tmp_path)
    assert r"\newcommand{\vfourEncFbBenignInterveneN}{413}" in text
    assert r"\newcommand{\vfourEncFbBenignN}{884}" in text
    assert r"\newcommand{\vfourEncFbBenignIntervenePct}{46.7}" in text
    assert r"\newcommand{\vfourEncFbBenignInterveneMax}{48.9}" in text
    assert "QgFb" not in text
