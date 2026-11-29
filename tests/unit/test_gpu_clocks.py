"""O13: GPU clock and thermal state per timed window, from a phase log and its GPU CSV."""

from __future__ import annotations

import pytest

from minorsafe.analysis.gpu_clocks import log_windows, window_clocks

pytestmark = pytest.mark.unit

_LOG = """\
23:59:50 INFO minorsafe.progress | Starting experiment=main_grid profile=gpu_lab1 runs=2 examples/run=4 seeds=[0]
23:59:55 INFO minorsafe.progress | [run 1/2 m2_lora__qwen25_15b__bf16__ab12cd34] method=m2_lora model=qwen25_15b quant=bf16 setup=3.1s (10 tok)
00:00:10 INFO minorsafe.progress | [run 1/2 m2_lora__qwen25_15b__bf16__ab12cd34] seed=0 2/4 (50%) | e2e=10ms
00:00:25 INFO minorsafe.progress | [run 1/2 m2_lora__qwen25_15b__bf16__ab12cd34] seed=0 4/4 (100%) | e2e=10ms
00:00:30 INFO minorsafe.progress | [run 2/2 enc_fallback__qwen25_15b__bf16__ef56ab78] method=m1_encoder_guard model=qwen25_15b quant=bf16 setup=1.0s (5 tok)
00:01:00 INFO minorsafe.progress | [run 2/2 enc_fallback__qwen25_15b__bf16__ef56ab78] seed=0 4/4 (100%) | e2e=10ms
00:01:05 INFO minorsafe.eval.staged | Evaluation chunk 1/1: 2 shards, 8 rows.
00:02:05 INFO minorsafe.eval.staged | Evaluation chunk 1/1 stage seconds: {'judge': 50.0}
"""

_HEADER = (
    "timestamp,index,utilization.gpu,memory.used,temperature.gpu,clocks.current.sm,"
    "clocks_throttle_reasons.hw_thermal_slowdown,power.draw,clocks_throttle_reasons.sw_thermal_slowdown,"
    "clocks_throttle_reasons.sw_power_cap"
)


def _row(t: str, idx: int, util: int, temp: int, clk: int, sw: str) -> str:
    return f"{t}, {idx}, {util} %, 1000 MiB, {temp}, {clk} MHz, Not Active, 100.00 W, {sw}, Not Active"


def _write(tmp_path):
    log = tmp_path / "main_20261130_235950.log"
    log.write_text(_LOG)
    rows = [_HEADER]
    # LoRA (23:59:55 - 00:00:25) runs throttled; the guard (00:00:30 - 00:01:00) at full clock; eval throttled.
    for t, clk, sw in [
        ("2026/11/30 23:59:58.000", 900, "Active"),
        ("2026/12/01 00:00:13.000", 1000, "Active"),
        ("2026/12/01 00:00:40.000", 2700, "Not Active"),
        ("2026/12/01 00:00:55.000", 2600, "Not Active"),
        ("2026/12/01 00:01:30.000", 700, "Active"),
    ]:
        rows.append(_row(t, 0, 90, 91, clk, sw))
        rows.append(_row(t, 1, 0, 30, 210, "Not Active"))  # the idle second GPU must not leak in
    (tmp_path / "main_20261130_235950.gpu.csv").write_text("\n".join(rows) + "\n")
    return log


def test_windows_cross_midnight_and_split_run_ids(tmp_path):
    w = log_windows(_write(tmp_path))
    gen = [x for x in w if x["kind"] == "generation"]
    assert [(x["arm"], x["model"]) for x in gen] == [
        ("m2_lora", "qwen25_15b"),
        ("enc_fallback", "qwen25_15b"),
    ]
    assert (gen[0]["end"] - gen[0]["start"]).total_seconds() == 30  # 23:59:55 -> 00:00:25 next day
    assert gen[1]["start"].day == 1 and gen[1]["start"].month == 12
    ev = [x for x in w if x["kind"] == "evaluation"]
    assert len(ev) == 1 and (ev[0]["end"] - ev[0]["start"]).total_seconds() == 60


def test_window_clocks_flag_throttled_windows_only(tmp_path):
    t = window_clocks([_write(tmp_path)], gpu_index=0).set_index("run_id")
    lora = t.loc["m2_lora__qwen25_15b__bf16__ab12cd34"]
    guard = t.loc["enc_fallback__qwen25_15b__bf16__ef56ab78"]
    assert lora["gpu_samples"] == 2 and lora["sm_clock_median_mhz"] == 950
    assert lora["thermal_slowdown_share"] == 1.0 and lora["timing_flag"] == "slowed"
    assert guard["sm_clock_median_mhz"] == 2650 and guard["thermal_slowdown_share"] == 0.0
    assert guard["timing_flag"] == "ok" and guard["power_cap_share"] == 0.0
    assert t.loc["evaluation chunk 1/1", "timing_flag"] == "slowed"
    # A log without its GPU CSV is skipped rather than reported with invented clocks.
    other = tmp_path / "pilot_20261201_010000.log"
    other.write_text(_LOG)
    assert len(window_clocks([other])) == 0
