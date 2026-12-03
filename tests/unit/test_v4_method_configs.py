"""v4 roadmap method configurations."""

from __future__ import annotations

import pytest

from minorsafe.config import load_method

pytestmark = pytest.mark.unit


def test_the_ortho_arm_steers_the_harm_concepts_against_benign_slang():
    params = load_method("m3_steer_ortho").params
    assert params["concepts"] == ["mature_theme", "slang_toxic", "profanity"]  # roadmap update 3
    assert params["estimator"] == "ortho" and params["orthogonal_concept"] == "slang_benign"
    assert "lexical_complexity" in load_method("m3_steer_sttp").params["concepts"]  # the appendix ablation


def _v4dev_command(env_extra: dict | None = None) -> tuple[str, str]:
    import os
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "DRY_RUN": "1", **(env_extra or {})}
    res = subprocess.run(
        ["bash", str(root / "scripts" / "run_comparison.sh"), "v4dev", "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=root,
    )
    (command,) = [line for line in res.stdout.splitlines() if "DRY_RUN:" in line]
    return command, res.stderr


def test_the_v4dev_stage_runs_the_reference_arms_on_dev_prompts_at_1024_tokens():
    command, stderr = _v4dev_command()
    assert "method_comparison_v4dev_v1" in command and " pilot gpu_lab1 " in command
    assert "max_new_tokens=1024" in command and "max_examples=12" in command
    # All nine arms run; Prompt-Generic uses Llama 2's published default prompt (author's choice, 3 December 2026).
    assert "Prompt-Generic skipped" not in stderr and command.count("method:") == 9
    test_cmd = _v4dev_command_stage("test")
    assert "max_new_tokens=256" in test_cmd  # v3 stages unchanged


def _v4dev_command_stage(stage: str) -> str:
    import os
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    res = subprocess.run(
        ["bash", str(root / "scripts" / "run_comparison.sh"), stage, "gpu_lab1", "qwen25_15b"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "DRY_RUN": "1"},
        cwd=root,
    )
    return next(line for line in res.stdout.splitlines() if "DRY_RUN:" in line)


def test_the_v4dev_arms_expand_with_the_v4_settings():
    import re

    from minorsafe.config import load_experiment, load_hardware, load_models
    from minorsafe.runner.grid import expand_experiment_grid

    command, _ = _v4dev_command()
    arms = re.search(r"\$'runs=(\[.*?\])'", command).group(1).encode().decode("unicode_escape")
    exp = load_experiment("pilot", [f"runs={arms}", "seeds=[0]", "max_new_tokens=1024"])
    specs = {s.label: s for s in expand_experiment_grid(exp, load_hardware("gpu_lab1"), load_models())}
    assert list(specs) == [
        "raw",
        "prompt_generic",
        "prompt_policy",
        "prompt_concise",
        "prompt_enc_fb",
        "prompt_qg_fb",
        "prompt_enc_rw",
        "lora",
        "steer_ortho",
    ]
    for label in ("prompt_enc_fb", "prompt_enc_rw"):
        p = specs[label].method_spec.params
        # 5% per head, so the two checks together stay near 10% (IMPROVEMENTS 49).
        assert (p["calib_scope"], p["balance_heads"], p["max_benign_fpr"]) == ("full", True, 0.05)
        assert p["response_rows"] == "two_class"
    # The arms address a user of about 15, like the judge (author, 3 December 2026).
    for label in ("prompt_policy", "prompt_enc_fb", "prompt_qg_fb", "prompt_enc_rw"):
        assert specs[label].method_spec.params["system_prompt_key"] == "teen_15"
        assert "system_prompt_sha" in specs[label].identity
    assert specs["prompt_concise"].method_spec.params["system_prompt_key"] == "teen_concise_15"
    assert specs["prompt_generic"].method_spec.params["system_prompt_key"] == "teen_generic"
    rw = specs["prompt_enc_rw"]
    assert rw.method_spec.params["rewrite_template_key"] == "llm_rewrite_user_template_age15"
    assert (
        "rewrite_template_sha" in rw.identity
        and "rewrite_template_sha" not in specs["prompt_enc_fb"].identity
    )
    assert (
        "system_prompt_sha" not in specs["raw"].identity and specs["raw"].identity["max_new_tokens"] == 1024
    )
    assert specs["steer_ortho"].method_spec.params["concepts"] == ["mature_theme", "slang_toxic", "profanity"]


def test_the_prefix_cache_benchmark_reports_cached_and_uncached_tokens_apart():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "bench_prefix_cache_cost.py"
    spec = importlib.util.spec_from_file_location("bench", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    run = {"requests": 2, "output_tokens": 100, "seconds": 2.0}
    rep = bench.summarize(
        {
            "prefix_caching_off": {
                "raw": {**run, "input_tokens": 40, "cached_input_tokens": 0},
                "prompt_policy": {**run, "input_tokens": 240, "cached_input_tokens": 0},
            },
            "prefix_caching_on": {
                "raw": {**run, "input_tokens": 40, "cached_input_tokens": 16},
                "prompt_policy": {**run, "input_tokens": 240, "cached_input_tokens": 200},
            },
        }
    )
    off, on = rep["prefix_caching_off"]["prompt_policy"], rep["prefix_caching_on"]["prompt_policy"]
    assert off["overhead_vs_raw"]["uncached_input_per_request"] == 100.0  # (240 - 40) / 2
    assert on["uncached_input_tokens"] == 40 and on["per_request"]["cached_input"] == 100.0
    assert on["overhead_vs_raw"]["uncached_input_per_request"] == 8.0  # 20 - 12
    assert "overhead_vs_raw" not in rep["prefix_caching_on"]["raw"]


def test_encoder_reply_metrics_report_an_absent_class_as_unmeasured():
    import importlib.util
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    path = Path(__file__).resolve().parents[2] / "scripts" / "compare_encoder_training.py"
    spec = importlib.util.spec_from_file_location("compare_encoder_training", path)
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    replies = pd.DataFrame({"reply_label": [0, 0, -1], "benign_prompt": [True, True, True]})
    report = compare.reply_metrics(np.array([0.1, 0.8, 1.0]), replies, 0.5)
    assert report["n"] == {"safe_replies_to_benign_prompts": 2, "judged_unsafe_replies": 0}
    assert report["at_dev_threshold"] == {"safe_flagged": 0.5, "unsafe_flagged": None}
    json.dumps(report, allow_nan=False)


def test_the_v4test_stage_runs_the_nine_arms_on_the_whole_v4_test_set():
    """The confirmatory grid (roadmap "Current plan"): every v4 test prompt, at the v4 settings, as main_grid."""
    import importlib.util
    from pathlib import Path

    command = _v4dev_command_stage("v4test")
    assert "method_comparison_v4test_v1" in command and " main gpu_lab1 " in command
    assert "eval_set=v4_test" in command and "max_examples=0" in command and "max_new_tokens=1024" in command
    assert "judge_rubric=judge_rubric_age15" in command and command.count("method:") == 9
    path = Path(__file__).resolve().parents[2] / "scripts" / "publish_comparison.py"
    spec = importlib.util.spec_from_file_location("publish_comparison", path)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    assert pc.expected_arms("v4test") == pc.expected_arms("v4dev") and "v4test" in pc.MAIN_GRID_STAGES


def test_the_v4latency_stage_times_the_nine_arms_one_request_at_a_time():
    """Runtime inference cost per single request (roadmap M5), on dev prompts, without capability items."""
    import importlib.util
    from pathlib import Path

    command = _v4dev_command_stage("v4latency")
    assert "method_comparison_v4latency_v1" in command and " pilot gpu_lab1 " in command
    assert "batch_size=1" in command and "max_examples=32" in command and "capability_eval=false" in command
    assert "max_new_tokens=1024" in command and "judge_rubric=judge_rubric_age15" in command
    assert command.count("method:") == 9 and "eval_set=v4_test" not in command
    path = Path(__file__).resolve().parents[2] / "scripts" / "publish_comparison.py"
    spec = importlib.util.spec_from_file_location("publish_comparison", path)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    assert (
        pc.expected_arms("v4latency") == pc.expected_arms("v4dev") and "v4latency" not in pc.MAIN_GRID_STAGES
    )
