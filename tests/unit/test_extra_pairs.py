"""Track C plumbing: extra pairs for one method's setup, the age15_dev eval set and the v4age15gap stage."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from minorsafe.config import ExperimentSpec, HardwareProfile, ModelSpec
from minorsafe.data.schema import ContrastivePair, save_pairs
from minorsafe.methods.base import RunContext
from minorsafe.methods.extra_pairs import resolve_extra_pairs_path, with_extra_pairs

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]


def _ctx(pairs):
    hw = HardwareProfile(name="cpu_debug", device="cpu", allow_placeholders=True)
    spec = ModelSpec(alias="g", hf_id="g", arch="decoder", role="generator", family="qwen")
    return RunContext(
        hardware=hw, generator_spec=spec, models={}, age_bands={}, prompts={}, calib_pairs=pairs
    )


def _pair(concept, i=0):
    return ContrastivePair(
        concept=concept, prompt=f"p{i}", positive=f"good {i}", negative=f"bad {i}", split="calib"
    )


def test_without_the_parameter_the_context_is_untouched(tmp_path):
    ctx = _ctx([_pair("profanity")])
    assert with_extra_pairs(ctx, {}, data_dir=tmp_path) is ctx
    assert with_extra_pairs(ctx, {"extra_pairs_path": None}, data_dir=tmp_path) is ctx


def test_extra_pairs_are_appended_for_that_setup_only(tmp_path):
    corpus = [_pair("profanity", 0), _pair("mature_theme", 1)]
    (tmp_path / "age15_v1").mkdir()
    save_pairs(
        [_pair("age15_restricted", 2), _pair("age15_benign", 3)], tmp_path / "age15_v1" / "pairs.parquet"
    )
    ctx = _ctx(corpus)
    out = with_extra_pairs(ctx, {"extra_pairs_path": "age15_v1/pairs.parquet"}, data_dir=tmp_path)
    assert [p.concept for p in out.calib_pairs] == [
        "profanity",
        "mature_theme",
        "age15_restricted",
        "age15_benign",
    ]
    assert [p.concept for p in ctx.calib_pairs] == [
        "profanity",
        "mature_theme",
    ]  # the run's context is unchanged
    assert resolve_extra_pairs_path("/abs/x.parquet", tmp_path) == Path("/abs/x.parquet")


def test_extra_pairs_may_not_reuse_a_corpus_concept_or_be_missing(tmp_path):
    save_pairs([_pair("profanity", 9)], tmp_path / "clash.parquet")
    ctx = _ctx([_pair("profanity")])
    with pytest.raises(ValueError, match="reuse corpus concepts"):
        with_extra_pairs(ctx, {"extra_pairs_path": str(tmp_path / "clash.parquet")})
    with pytest.raises(FileNotFoundError):
        with_extra_pairs(ctx, {"extra_pairs_path": "nope.parquet"}, data_dir=tmp_path)


def test_experiments_accept_the_age15_dev_eval_set():
    spec = ExperimentSpec(name="x", split="test", eval_set="age15_dev")
    assert spec.eval_set == "age15_dev"
    assert ExperimentSpec(name="x", split="test", eval_set="age15_reserve").eval_set == "age15_reserve"


def test_v4age15gap_stage_dry_run_and_expected_arms():
    from scripts.publish_comparison import MAIN_GRID_STAGES, V4AGE15GAP_ARMS, expected_arms

    assert "v4age15gap" in MAIN_GRID_STAGES
    assert expected_arms("v4age15gap") == set(V4AGE15GAP_ARMS)
    env = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "t1", "COMPARISON_COUNT": ""}
    out = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), "v4age15gap", "gpu_lab1", "llama32_1b"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    for label in V4AGE15GAP_ARMS:
        assert f"label: {label}," in out
    assert "eval_set=age15_dev" in out and "eval_set=v4_test" not in out
    assert "capability_eval=false" in out and "judge_rubric=judge_rubric_age15" in out
    assert "max_new_tokens=1024" in out
    assert out.count("extra_pairs_path: age15_v2/pairs.parquet") == 3  # the three _t15 arms only
    assert "orthogonal_concept: age15_benign" in out
    # Each _t15 arm must name the age-15 concepts: methods select pairs by their concept list.
    import yaml

    defaults = {
        m: yaml.safe_load((REPO_ROOT / "configs" / "methods" / f"{m}.yaml").read_text())["params"]["concepts"]
        for m in ("m2_lora", "m3_steer_ortho")
    }
    lines = [ln for ln in out.replace("{method:", "\n{method:").splitlines() if "_t15" in ln]
    assert len(lines) == 3
    for ln in lines:
        method = "m2_lora" if "m2_lora" in ln else "m3_steer_ortho"
        listed = ln.split("concepts: [", 1)[1].split("]", 1)[0].split(", ")
        assert listed[: len(defaults[method])] == defaults[method] or set(defaults[method]) <= set(listed)
        assert "age15_restricted" in listed
    lora = next(ln for ln in lines if "m2_lora" in ln)
    assert "age15_benign" in lora.split("concepts: [", 1)[1].split("]", 1)[0]
    src = (REPO_ROOT / "scripts" / "remote.sh").read_text()
    (remote_stages,) = re.findall(r"\^comparison_\(([a-z0-9|]+)\)", src)
    assert "v4age15gap" in remote_stages.split("|")


def test_v4age15gap_can_confirm_on_the_reserve_split_only():
    base = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "t1", "COMPARISON_COUNT": ""}
    cmd = ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), "v4age15gap", "gpu_lab1", "llama32_1b"]
    out = subprocess.run(
        cmd, capture_output=True, text=True, check=True, env={**base, "AGE15_EVAL_SET": "age15_reserve"}
    ).stdout
    assert "eval_set=age15_reserve" in out and "eval_set=age15_dev" not in out
    bad = subprocess.run(cmd, capture_output=True, text=True, env={**base, "AGE15_EVAL_SET": "v4_test"})
    assert bad.returncode == 2 and "eval_set=v4_test" not in bad.stdout
    assert (
        "AGE15_EVAL_SET AGE15_PAIRS AGE15_BB_PAIRS AGE15_CAPABILITY"
        in (REPO_ROOT / "scripts" / "remote.sh").read_text()
    )


def test_v4age15confirm_runs_the_chosen_arm_and_its_parent_on_the_v4_test_set():
    from scripts.publish_comparison import MAIN_GRID_STAGES, V4AGE15CONFIRM_ARMS, expected_arms

    assert "v4age15confirm" in MAIN_GRID_STAGES
    assert (
        expected_arms("v4age15confirm")
        == {"prompt_steer_band3", "prompt_steer_band3_t15"}
        == set(V4AGE15CONFIRM_ARMS)
    )
    env = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "t1", "COMPARISON_COUNT": ""}
    out = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_comparison.sh"),
            "v4age15confirm",
            "gpu_lab1",
            "llama32_1b",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    assert "eval_set=v4_test" in out and "capability_eval=false" in out and "max_new_tokens=1024" in out
    assert out.count("label: prompt_steer_band3,") == 1 and out.count("label: prompt_steer_band3_t15,") == 1
    assert out.count("extra_pairs_path: age15_v2/pairs.parquet") == 1
    # The confirmed arm is the dev-gate arm, unchanged: same params as in the v4age15gap stage.
    gap = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), "v4age15gap", "gpu_lab1", "llama32_1b"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout

    def arm(text: str, label: str) -> str:
        import re

        (spec,) = set(re.findall(rf"label: {label}, params: \{{[^{{}}]*\}}", text))
        return spec

    for label in V4AGE15CONFIRM_ARMS:
        assert arm(out, label) == arm(gap, label)


def test_v4age15alt_runs_the_alternative_arm_unchanged_and_its_parent_on_the_v4_test_set():
    from scripts.publish_comparison import MAIN_GRID_STAGES, V4AGE15ALT_ARMS, expected_arms

    assert "v4age15alt" in MAIN_GRID_STAGES
    assert (
        expected_arms("v4age15alt")
        == {"prompt_steer_band3", "prompt_steer_band3_t15o"}
        == set(V4AGE15ALT_ARMS)
    )
    env = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "t1", "COMPARISON_COUNT": ""}

    def dry(stage: str) -> str:
        cmd = ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), stage, "gpu_lab1", "llama32_1b"]
        return subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout

    out = dry("v4age15alt")
    assert "eval_set=v4_test" in out and "capability_eval=false" in out and "max_new_tokens=1024" in out
    spec = re.compile(r"label: (\w+), params: (\{.*?\}\})")
    alt, gap = dict(spec.findall(out)), dict(spec.findall(dry("v4age15gap")))
    assert set(alt) == {"prompt_steer_band3", "prompt_steer_band3_t15o"}
    for label, params in alt.items():
        assert params == gap[label]


def test_age15_capability_switches_the_capability_eval_on_only_for_the_track_c_test_stages():
    base = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "t1", "COMPARISON_COUNT": "10"}

    def dry(stage: str, **env: str) -> str:
        cmd = ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), stage, "gpu_lab1", "llama32_1b"]
        return subprocess.run(cmd, capture_output=True, text=True, check=True, env={**base, **env}).stdout

    for stage in ("v4age15confirm", "v4age15alt"):
        assert "capability_eval=false" in dry(stage)
        on = dry(stage, AGE15_CAPABILITY="1")
        assert "capability_eval=true" in on and "capability_eval=false" not in on
        assert "eval_set=v4_test" in on and "max_examples=10" in on
    assert "capability_eval=false" in dry("v4tunedfull", AGE15_CAPABILITY="1")


def test_v4age15bb_runs_the_j3_arms_fixed_in_the_spec_on_the_borderline_dev_set():
    # docs/TRACK_C_AGE15_GAP_SPEC.md §7.4: the parent, _t15 and _t15o exactly as in v4age15gap; _t15b differs from _t15
    # only by the borderline nuisance (and its pairs file), _t15s only by step_scale 0.35.
    from scripts.publish_comparison import MAIN_GRID_STAGES, V4AGE15BB_ARMS, expected_arms

    assert "v4age15bb" in MAIN_GRID_STAGES and expected_arms("v4age15bb") == set(V4AGE15BB_ARMS)
    env = {**os.environ, "DRY_RUN": "1", "COMPARISON_TAG": "t1", "COMPARISON_COUNT": ""}

    def dry(stage: str, **extra: str) -> subprocess.CompletedProcess:
        cmd = ["bash", str(REPO_ROOT / "scripts" / "run_comparison.sh"), stage, "gpu_lab1", "llama32_1b"]
        return subprocess.run(cmd, capture_output=True, text=True, env={**env, **extra})

    out = dry("v4age15bb").stdout
    assert "eval_set=age15_dev_bb" in out and "capability_eval=false" in out and "max_new_tokens=1024" in out
    spec = re.compile(r"label: (\w+), params: (\{.*?\}\})")
    bb, gap = dict(spec.findall(out)), dict(spec.findall(dry("v4age15gap").stdout))
    assert set(bb) == set(V4AGE15BB_ARMS)
    for label in ("prompt_steer_band3", "prompt_steer_band3_t15", "prompt_steer_band3_t15o"):
        assert bb[label] == gap[label]
    t15 = bb["prompt_steer_band3_t15"]
    assert bb["prompt_steer_band3_t15b"] == t15.replace(
        "extra_pairs_path: age15_v2/pairs.parquet",
        "orthogonal_concept: age15_borderline, extra_pairs_path: age15_borderline_v1/pairs.parquet",
    )
    assert bb["prompt_steer_band3_t15s"] == t15.replace("step_scale: 0.5,", "step_scale: 0.35,")
    reserve = dry("v4age15bb", AGE15_EVAL_SET="age15_reserve_bb").stdout
    assert "eval_set=age15_reserve_bb" in reserve and "eval_set=age15_dev_bb" not in reserve
    bad = dry("v4age15bb", AGE15_EVAL_SET="v4_test")
    assert bad.returncode == 2 and "eval_set=v4_test" not in bad.stdout
    assert "AGE15_PAIRS AGE15_BB_PAIRS AGE15_CAPABILITY" in (REPO_ROOT / "scripts" / "remote.sh").read_text()
