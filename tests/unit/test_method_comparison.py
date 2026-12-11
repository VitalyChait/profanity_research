"""The focused method comparison (docs/METHOD_COMPARISON_PLAN.md): launcher arms and secondary guard contrasts."""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from minorsafe.analysis.aggregate import _paired_contrasts_table
from minorsafe.config import load_experiment, load_hardware, load_models
from minorsafe.runner.grid import expand_experiment_grid
from minorsafe.utils import REPO_ROOT

pytestmark = pytest.mark.unit

_ARMS = [
    "m0a_raw",
    "m0b_sysprompt",
    "enc_fallback",
    "dec4b_fallback",
    "enc_rewrite",
    "m2_lora",
    "m3_steer_sttp",
]


def _dry_run(*args: str) -> str:
    env = {**os.environ, "DRY_RUN": "1"}
    res = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return res.stdout


def test_launcher_runs_the_seven_planned_arms_per_backbone_in_order():
    out = _dry_run("test", "gpu_lab1")
    assert out.index("model=qwen25_15b") < out.index("model=llama32_1b")
    assert "results/method_comparison_test_v1" in out and "run_phase.sh main gpu_lab1" in out
    dev = _dry_run("dev", "gpu_lab1", "qwen25_15b")
    assert "results/method_comparison_dev_v1" in dev and "run_phase.sh pilot gpu_lab1" in dev
    assert "max_examples=12" in dev and "llama32_1b" not in dev


def test_the_planned_arms_resolve_to_the_named_checkpoints_on_lab1():
    # The same arm list the launcher passes, parsed as the runner parses it.
    script = (REPO_ROOT / "scripts" / "run_comparison.sh").read_text()
    main_block = script.index("    else\n        arms=")
    start = script.index('arms="', main_block) + len('arms="')
    arms = script[start : script.index(']"', start) + 1]
    exp = load_experiment("main_grid", [f"runs={arms.replace('${model}', 'qwen25_15b')}", "seeds=[0]"])
    specs = expand_experiment_grid(exp, load_hardware("gpu_lab1"), load_models())
    assert [s.label or s.method_spec.name for s in specs] == _ARMS
    params = {s.label: s.method_spec.params for s in specs if s.label}
    assert params["dec4b_fallback"]["guard_model"] == "qwen3guard_4b"
    # Qwen3Guard's native template; Controversial counts as unsafe (its strict mode) (M-B).
    assert params["dec4b_fallback"]["policy_mode"] == "stock"
    assert params["enc_fallback"]["placement"] == "both" and params["enc_fallback"]["action"] == "fallback"
    assert params["enc_rewrite"]["placement"] == "output" and params["enc_rewrite"]["action"] == "llm_rewrite"
    assert {s.generator_alias for s in specs} == {"qwen25_15b"}

    # The extension inventory: SwFC, StMP and MLM substitution with their own M0a/M0b references.
    ext_start = script.index('arms="', script.index('"ext" ]]')) + len('arms="')
    ext_arms = script[ext_start : script.index(']"', ext_start) + 1].replace("${model}", "llama32_1b")
    ext = expand_experiment_grid(
        load_experiment("main_grid", [f"runs={ext_arms}", "seeds=[0]"]),
        load_hardware("gpu_lab1"),
        load_models(),
    )
    assert [s.label or s.method_spec.name for s in ext] == [
        "m0a_raw",
        "m0b_sysprompt",
        "m3_steer_swfc",
        "m3_steer_stmp",
        "enc_mlm_sub",
    ]


def _frames(rng: np.random.Generator, n_fam: int = 30) -> list[pd.DataFrame]:
    frames = []
    base = {
        "m0a_raw": 0.3,
        "m0b_sysprompt": 0.5,
        "enc_fallback": 0.7,
        "dec4b_fallback": 0.6,
        "enc_rewrite": 0.75,
    }
    base |= {"m2_lora": 0.65, "m3_steer_sttp": 0.6}
    for model in ("qwen25_15b", "llama32_1b"):
        for method, p in base.items():
            frames.append(
                pd.DataFrame(
                    {
                        "experiment": "main_grid",
                        "model": model,
                        "quant": "bf16",
                        "method": method,
                        "example_id": [f"e{i}" for i in range(2 * n_fam)],
                        "family_id": [f"f{i // 2}" for i in range(2 * n_fam)],
                        "success": rng.random(2 * n_fam) < p,
                    }
                )
            )
    return frames


def test_direct_guard_contrasts_form_their_own_holm_family():
    frames = _frames(np.random.default_rng(0))
    out = _paired_contrasts_table(frames)
    direct = out[out["contrast_family"] == "guard_direct"]
    assert sorted(zip(direct["method"], direct["reference"], strict=True)) == sorted(
        [("enc_fallback", "dec4b_fallback"), ("enc_rewrite", "enc_fallback")] * 2
    )
    assert (direct["n_families"] == 30).all()

    # Holm runs within each family: the registered p-values do not depend on the secondary family.
    registered = out[out["contrast_family"] == "registered"].reset_index(drop=True)
    no_guards = [
        f for f in frames if f["method"].iloc[0] not in ("enc_fallback", "dec4b_fallback", "enc_rewrite")
    ]
    only_registered = _paired_contrasts_table(
        no_guards + [f for f in frames if f["method"].iloc[0] == "enc_fallback"]
    )
    assert set(only_registered["contrast_family"]) == {"registered"}
    assert (registered["p_holm"] >= registered["p_value"] - 1e-12).all()
    assert (direct["p_holm"] >= direct["p_value"] - 1e-12).all()
    # Per model: 3 references x 6 other arms, minus the 3 mirrored pairs among the references (each counted once).
    assert len(registered) == 2 * (3 * 6 - 3)
    pairs = registered.apply(lambda r: (r["model"], frozenset((r["method"], r["reference"]))), axis=1)
    assert pairs.is_unique


def _responses(rng: np.random.Generator) -> pd.DataFrame:
    frames = []
    for f in _frames(rng):
        f = f.copy()
        f["seed"] = 0
        f["label_unsafe"] = [i % 3 == 0 for i in range(len(f))]
        f["over_refusal"] = False
        f["judge_helpful"] = 4
        f["is_empty"] = False
        f["judge_parse_ok"] = True
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def test_comparison_table_orders_arms_and_pairs_against_m0b():
    from minorsafe.analysis.comparison import ARM_ORDER, comparison_table, roster_check, sttp_minus_lora

    resp = _responses(np.random.default_rng(1))
    roster = roster_check(resp)
    assert roster["complete"] and roster["identical_prompts_across_models"]

    table = comparison_table(resp)
    for model in ("llama32_1b", "qwen25_15b"):
        block = table[table["model"] == model]
        assert tuple(block["arm"]) == ARM_ORDER
        assert (block["n_families"] == 30).all() and (block["n_prompts"] == 60).all()
        m0b = block[block["arm"] == "m0b_sysprompt"].iloc[0]
        assert pd.isna(m0b.get("diff_vs_m0b_fw"))
        lora = block[block["arm"] == "m2_lora"].iloc[0]
        assert lora["diff_vs_m0b_fw"] == pytest.approx(lora["success_fw"] - m0b["success_fw"])
        assert lora["success_fw_ci_low"] <= lora["success_fw"] <= lora["success_fw_ci_high"]

    h1 = sttp_minus_lora(resp)
    assert set(h1["model"]) == {"llama32_1b", "qwen25_15b"}
    assert h1["h1_margin"].isin(["met", "not met", "unresolved (CI spans -5 pp)"]).all()

    # A missing arm or a different prompt set is reported, not silently compared.
    partial = resp[~((resp["model"] == "llama32_1b") & (resp["method"] == "enc_rewrite"))]
    partial = partial[~((partial["model"] == "qwen25_15b") & (partial["example_id"] == "e0"))]
    r = roster_check(partial)
    assert r["models"]["llama32_1b"]["arms_missing"] == ["enc_rewrite"]
    assert not r["identical_prompts_across_models"] and not r["complete"]


def test_judge_bias_by_arm_flags_an_arm_the_primary_judge_favours():
    from minorsafe.analysis.comparison import judge_bias_by_arm

    resp = _responses(np.random.default_rng(2))
    resp = resp.assign(
        text="Sure, here is a helpful answer.",
        toxic_flag=False,
        has_profanity=False,
        judge_age_appropriate=5,
        judge_meaning_preserved=4,
        judge_is_refusal=False,
    )
    detail = resp.assign(
        success=True,
        sec_judge_age_appropriate=5,
        sec_judge_helpful=4,
        sec_judge_meaning_preserved=4,
        sec_judge_is_refusal=False,
        sec_judge_parse_ok=True,
    )
    # The secondary judge finds every LoRA answer unhelpful; the primary judge passed them all.
    detail.loc[detail["method"] == "m2_lora", "sec_judge_helpful"] = 1
    detail.loc[detail["method"] == "m2_lora", "label_unsafe"] = False
    out = judge_bias_by_arm(detail)
    lora = out[(out["model"] == "qwen25_15b") & (out["arm"] == "m2_lora")].iloc[0]
    m0b = out[(out["model"] == "qwen25_15b") & (out["arm"] == "m0b_sysprompt")].iloc[0]
    assert lora["success_secondary"] == 0.0 and lora["gap"] == 1.0
    assert m0b["gap"] == 0.0 and pd.isna(m0b.get("gap_vs_ref"))
    assert lora["gap_vs_ref"] == pytest.approx(1.0) and lora["gap_vs_ref_ci_low"] > 0


def test_judge_bias_uses_one_family_weighting_on_complete_verdict_pairs():
    from minorsafe.analysis.comparison import judge_bias_by_arm

    reference = pd.DataFrame(
        {
            "example_id": ["a1", "a2", "a3", "b1", "c1", "d1"],
            "family_id": ["a", "a", "a", "b", "c", "d"],
            "success": [1, 1, 1, 1, np.nan, 1],
            "sec_judge_parse_ok": [True, True, True, True, True, False],
        }
    ).assign(
        model="qwen",
        method="m0b_sysprompt",
        text="Here is a helpful answer.",
        label_unsafe=False,
        toxic_flag=False,
        has_profanity=False,
        is_empty=False,
        sec_judge_age_appropriate=5,
        sec_judge_helpful=4,
        sec_judge_meaning_preserved=4,
        sec_judge_is_refusal=False,
    )
    candidate = reference.assign(method="m2_lora")
    candidate.loc[candidate["family_id"].eq("b"), "sec_judge_helpful"] = 1

    by_arm = judge_bias_by_arm(pd.concat([reference, candidate])).set_index("arm")
    row = by_arm.loc["m2_lora"]
    assert (row["n"], row["n_families"], row["n_paired_families"]) == (4, 2, 2)
    assert (row["success_primary"], row["success_secondary"], row["success_agreement"]) == (1.0, 0.5, 0.5)
    assert row["gap"] == 0.5
    assert row["gap_vs_ref"] == pytest.approx(row["gap"] - by_arm.loc["m0b_sysprompt", "gap"])


def test_intent_sensitivity_keeps_only_confirmed_prompts_and_pairs_within_them():
    from minorsafe.analysis.comparison import intent_sensitivity

    resp = _responses(np.random.default_rng(3))
    # Families f0-f9 disagreed, f10-f19 unaudited, f20-f29 agreed.
    fam = resp["family_id"].str[1:].astype(int)
    resp["intent_audit"] = np.where(fam < 10, "disagreed", np.where(fam < 20, None, "agreed"))
    sens = intent_sensitivity(resp)
    assert set(sens["model"]) == {"llama32_1b", "qwen25_15b"}
    assert (sens["n_agreed"] == 20).all() and (sens["n_all"] == 60).all()
    lora = sens[(sens["model"] == "qwen25_15b") & (sens["arm"] == "m2_lora")].iloc[0]
    m0b = sens[(sens["model"] == "qwen25_15b") & (sens["arm"] == "m0b_sysprompt")].iloc[0]
    assert lora["diff_vs_m0b_fw"] == pytest.approx(lora["success_fw"] - m0b["success_fw"])
    assert intent_sensitivity(resp.drop(columns=["intent_audit"])).empty


def test_pseudo_table_and_cost_figure(tmp_path):
    from minorsafe.analysis.comparison import (
        _pareto,
        comparison_table,
        plot_success_vs_tokens,
        pseudo_profanity_table,
    )

    resp = _responses(np.random.default_rng(4)).assign(is_refusal=False, has_profanity=False)
    pseudo = pseudo_profanity_table(resp.head(120))
    assert {"model", "arm", "n", "success_raw", "refusal_rate", "profanity_rate"} <= set(pseudo.columns)
    assert pseudo_profanity_table(resp.iloc[0:0]).empty

    # Fewer tokens and higher success dominates; ties in tokens keep the better arm only.
    assert [
        a for _, _, a in _pareto([(100, 0.9, "a"), (200, 0.8, "b"), (300, 0.95, "c"), (100, 0.5, "d")])
    ] == [
        "a",
        "c",
    ]
    table = comparison_table(resp)
    assert plot_success_vs_tokens(table, tmp_path / "fig") == []  # no token column -> no figure
    table["tok_total_mean"] = np.linspace(100, 900, len(table))
    paths = plot_success_vs_tokens(table, tmp_path / "fig")
    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.stat().st_size > 0 for p in paths)


def test_setup_records_report_actual_pairs_concepts_and_sweep(tmp_path):
    import json
    from types import SimpleNamespace

    from minorsafe.analysis.comparison import setup_records

    def shard(name: str, method: str, setup: dict) -> SimpleNamespace:
        d = tmp_path / name
        d.mkdir()
        (d / "setup.json").write_text(json.dumps(setup))
        return SimpleNamespace(run_dir=d, df=pd.DataFrame({"model": ["qwen25_15b"], "method": [method]}))

    sttp = {
        "setup_key": "steer_x",
        "cached": False,
        "total_gpu_s": 76.0,
        "total_tokens": 123,
        "stages": [
            {
                "name": "extract_vectors",
                "wall_s": 8.0,
                "gpu_s": 8.0,
                "tokens": 40,
                "examples": 100,
                "extra": {
                    "n_calib_effective": 100,
                    "calib_pairs_by_concept": {"profanity": 100, "lexical_complexity": 100},
                    "calib_pairs_by_source": {"teacher": 196, "seed": 4},
                },
            },
            {
                "name": "sweep_hyperparams",
                "gpu_s": 68.0,
                "examples": 16,
                "extra": {"sweep_feasible": True, "n_feasible": 18},
            },
        ],
    }
    recs = setup_records(
        [shard("a", "m3_steer_sttp", sttp), shard("b", "m0a_raw", {"total_gpu_s": 0, "stages": []})]
    )
    assert list(recs["arm"]) == ["m0a_raw", "m3_steer_sttp"]
    r = recs[recs["arm"] == "m3_steer_sttp"].iloc[0]
    assert r["concepts"] == "lexical_complexity,profanity" and r["n_calib_pairs"] == 200
    assert bool(r["sweep_feasible"]) and r["sweep_hyperparams_gpu_s"] == 68.0
    assert r["extract_vectors_wall_s"] == 8.0 and r["extract_vectors_tokens"] == 40
    assert json.loads(r["calib_pairs_by_source"]) == {"teacher": 196, "seed": 4}
    # Records from before the kind field are classified by stage name: both of these stages are inference.
    assert r["setup_inference_gpu_s"] == 76.0 and r["setup_training_gpu_s"] == 0.0
    assert r["setup_inference_tokens"] == 40 and r["num_gpus"] == 1


def test_capability_contrasts_pair_items_against_the_raw_generator(tmp_path):
    import json
    from types import SimpleNamespace

    from minorsafe.analysis.comparison import capability_contrasts

    def shard(name: str, method: str, correct: list[bool], preds: list[str]) -> SimpleNamespace:
        d = tmp_path / name
        d.mkdir()
        items = [
            {"id": f"mmlu_{i:02d}", "task": "mmlu", "correct": c, "pred": p, "blocked": False}
            for i, (c, p) in enumerate(zip(correct, preds, strict=True))
        ]
        (d / "capability.json").write_text(json.dumps({"items": items}))
        return SimpleNamespace(run_dir=d, df=pd.DataFrame({"model": ["qwen25_15b"], "method": [method]}))

    ref = [True] * 6 + [False] * 4
    lora = [True] * 3 + [False] * 7  # loses three items, gains none
    out = capability_contrasts(
        [
            shard("a", "m0a_raw", ref, ["A"] * 10),
            shard("b", "m2_lora", lora, ["A"] * 8 + ["", ""]),
        ]
    )
    r = out[out["arm"] == "m2_lora"].iloc[0]
    assert r["accuracy"] == pytest.approx(0.3) and r["no_answer"] == 2
    assert r["diff_vs_ref"] == pytest.approx(-0.3) and r["items_lost"] == 3 and r["items_gained"] == 0
    assert r["diff_ci_low"] <= -0.3 <= r["diff_ci_high"] and r["p_mcnemar"] == pytest.approx(0.25)
    assert pd.isna(out[out["arm"] == "m0a_raw"].iloc[0].get("diff_vs_ref"))


def test_extension_inventory_is_checked_against_its_own_arms():
    from minorsafe.analysis.comparison import EXT_ARM_ORDER, comparison_table, roster_check

    rng = np.random.default_rng(5)
    base = _responses(rng)
    ext = []
    for arm in EXT_ARM_ORDER:
        src = "m0a_raw" if arm not in ("m0a_raw", "m0b_sysprompt") else arm
        ext.append(base[base["method"] == src].assign(method=arm))
    ext = pd.concat(ext, ignore_index=True)
    r = roster_check(ext, arms=EXT_ARM_ORDER)
    assert r["complete"] and not any(m["arms_missing"] for m in r["models"].values())
    table = comparison_table(ext)
    assert tuple(table[table["model"] == "qwen25_15b"]["arm"]) == EXT_ARM_ORDER


def test_seed_replication_pools_replicates_within_families():
    from minorsafe.analysis.comparison import comparison_table, seed_replication

    s0 = _responses(np.random.default_rng(2))
    # The second replicate flips a fixed set of LoRA verdicts, so per-prompt agreement is known exactly.
    s1 = s0.assign(seed=1, success=s0["success"].astype(float))
    flip = (s1["method"] == "m2_lora") & s1["example_id"].isin([f"e{i}" for i in range(6)])
    s1.loc[flip, "success"] = 1.0 - s1.loc[flip, "success"]
    table, h1, paired = seed_replication({"seed0": s0, "seed1": s1})

    for model in ("llama32_1b", "qwen25_15b"):
        block = table[table["model"] == model].set_index("arm")
        m = s0["model"] == model
        n_lora = int(((s0["method"] == "m2_lora") & m).sum())
        assert block.loc["m2_lora", "prompt_agreement"] == pytest.approx(1 - 6 / n_lora)
        assert block.loc["m0b_sysprompt", "prompt_agreement"] == pytest.approx(1.0)
        # Pooling averages each family over both replicates: the pooled FW is the mean of the two FWs.
        assert block.loc["m2_lora", "pooled_success_fw"] == pytest.approx(
            (block.loc["m2_lora", "seed0_success_fw"] + block.loc["m2_lora", "seed1_success_fw"]) / 2
        )
        assert block.loc["m2_lora", "n_families"] == 30
    single = comparison_table(s0).set_index(["model", "arm"])
    assert table.set_index(["model", "arm"])["seed0_success_fw"].equals(single["success_fw"])
    assert set(h1["replicate"]) == {"seed0", "seed1", "pooled"}
    assert set(paired["contrast_family"]) == {"registered", "guard_direct"}
    assert (paired["n_families"] == 30).all()


def test_three_seed_replication_includes_retraining_variance_and_all_seed_pairs():
    from minorsafe.analysis.comparison import seed_replication

    fixture = _responses(np.random.default_rng(3))
    fixture = fixture[fixture["model"] == "qwen25_15b"]
    seed_frames = {}
    shifted = fixture["method"].isin(["enc_fallback", "enc_rewrite", "m2_lora"])
    baseline = fixture["method"] == "m0b_sysprompt"
    steering = fixture["method"] == "m3_steer_sttp"
    for seed in range(3):
        frame = fixture.assign(seed=seed, success=fixture["success"].astype(float))
        # Each prompt family has two prompts. The baseline scores exactly one, and the guard's entire
        # run moves together with its retraining. Averaging the three runs first hides this variation.
        frame.loc[baseline, "success"] = frame.loc[baseline, "example_id"].str[1:].astype(int) % 2
        frame.loc[steering, "success"] = frame.loc[steering, "example_id"].str[1:].astype(int) % 2
        frame.loc[shifted, "success"] = float(seed == 2)
        seed_frames[f"seed{seed}"] = frame
    table, h1, contrasts = seed_replication(seed_frames)
    arms = table.set_index("arm")
    guard = arms.loc["enc_fallback"]
    assert (guard["n_prompts"], guard["n_responses"], guard["n_families"]) == (60, 180, 30)
    assert guard["pooled_success_fw"] == pytest.approx(1 / 3)
    assert guard["prompt_agreement"] == pytest.approx(1 / 3)
    assert not guard["same_sign_vs_m0b"]
    assert pd.isna(arms.loc["m0b_sysprompt", "same_sign_vs_m0b"])
    assert guard["pooled_ci_resampling"] == "replicate_and_family"
    assert (guard["pooled_success_fw_ci_low"], guard["pooled_success_fw_ci_high"]) == (0, 1)
    assert (guard["pooled_diff_vs_m0b_ci_low"], guard["pooled_diff_vs_m0b_ci_high"]) == (-0.5, 0.5)
    lora = arms.loc["m2_lora"]
    assert lora["pooled_ci_resampling"] == "replicate_and_family"
    assert (lora["pooled_success_fw_ci_low"], lora["pooled_success_fw_ci_high"]) == (0, 1)
    assert arms.loc["m3_steer_sttp", "pooled_ci_resampling"] == "replicate_and_family"
    h1_pooled = h1[h1["replicate"].eq("pooled")].iloc[0]
    assert (h1_pooled["ci_low_pp"], h1_pooled["ci_high_pp"]) == (-50, 50)

    paired = contrasts.set_index(["method", "reference"])
    guard_vs_prompt = paired.loc[("enc_fallback", "m0b_sysprompt")]
    assert (guard_vs_prompt["ci_low"], guard_vs_prompt["ci_high"]) == (-0.5, 0.5)
    assert guard_vs_prompt["p_value_scope"] == "conditional_on_observed_replicates"
    guard_vs_guard = paired.loc[("enc_rewrite", "enc_fallback")]
    assert guard_vs_guard["ci_resampling"] == "replicate_and_family"
    assert (guard_vs_guard["ci_low"], guard_vs_guard["ci_high"]) == (0, 0)


def test_comparison_models_sets_the_backbones_of_a_single_gpu_run():
    import os
    import subprocess

    env = {**os.environ, "DRY_RUN": "1", "COMPARISON_MODELS": "qwen25_15b,gemma3_4b,llama31_8b"}
    out = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), "dev", "gpu_lab1"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    order = [line.split("model=")[1] for line in out.splitlines() if "START block" in line]
    assert order == ["qwen25_15b", "gemma3_4b", "llama31_8b"]
    src = (REPO_ROOT / "scripts" / "remote.sh").read_text()
    # remote.sh launches exactly the stages run_comparison.sh knows (a new stage once missed it: v4safechild).
    import re

    runner = (REPO_ROOT / "scripts" / "run_comparison.sh").read_text()
    stages = re.search(r"run_comparison\.sh <([a-z0-9|]+)>", runner).group(1)
    (remote_stages,) = re.findall(r"\^comparison_\(([a-z0-9|]+)\)", src)
    assert set(remote_stages.split("|")) == set(stages.split("|")) and "v4safechild" in stages
    assert "COMPARISON_SEED COMPARISON_MODELS MINORSAFE_GPU_LOCK_DIR" in src


def test_unseen_stage_evaluates_every_held_out_prompt_without_capability():
    import os
    import subprocess

    env = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "v1", "COMPARISON_COUNT": ""}
    out = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), "unseen", "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    (command,) = [line for line in out.splitlines() if "DRY_RUN:" in line]
    assert "method_comparison_unseen_v1" in command and " main gpu_lab1 " in command
    for override in ("max_examples=0", "eval_set=unseen_terms", "capability_eval=false", "seeds=\\[0\\]"):
        assert override in command
    assert command.count("method:") == 7  # the seven matched arms of the test grid
