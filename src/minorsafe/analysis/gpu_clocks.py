"""GPU clock and thermal state during each timed window of a phase (O13).

``scripts/run_phase.sh`` writes a phase log and, next to it, ``<log>.gpu.csv`` (nvidia-smi every 15 s). This module
joins the two: for every run in the log it takes the generation window (from the run's setup-complete line,
``[run i/N <run_id>] method=…``, to its last batch, ``seed=S n/n``) and, for each staged-evaluation chunk, the
evaluation window. Each window gets the median and minimum SM clock, temperature, power and the share of samples
with a thermal-slowdown flag. A latency or throughput comparison between windows is only like-for-like when their
clocks agree; ``timing_flag`` marks windows that ran throttled.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

_DAY_RE = re.compile(r"_(\d{8})_(\d{6})")
_RUN_RE = re.compile(
    r"^(?P<time>\d\d:\d\d:\d\d) INFO minorsafe\.progress \| \[run \d+/\d+ (?P<run_id>[^\]]+)\] (?P<rest>.*)$"
)
_BATCH_RE = re.compile(r"^seed=\S+ (?P<done>\d+)/(?P<total>\d+)\b")
_EVAL_START_RE = re.compile(
    r"^(?P<time>\d\d:\d\d:\d\d) INFO minorsafe\.eval\.staged \| Evaluation chunk (?P<chunk>\d+/\d+): "
)
_EVAL_END_RE = re.compile(
    r"^(?P<time>\d\d:\d\d:\d\d) INFO minorsafe\.eval\.staged \| Evaluation chunk (?P<chunk>\d+/\d+) stage seconds"
)
_QUANTS = ("bf16", "fp16", "fp32", "int8", "int4", "nf4", "awq", "gptq")
# A window whose median SM clock is below this share of the log's peak clock ran slowed down.
CLOCK_RATIO_FLOOR = 0.85


def _split_run_id(run_id: str) -> tuple[str, str]:
    """``<arm>__<model>__<quant>__<hash>`` -> (arm, model); unknown shapes keep the whole ID as the arm."""
    parts = run_id.split("__")
    for i, part in enumerate(parts):
        if part in _QUANTS and i >= 2:
            return "__".join(parts[: i - 1]), parts[i - 1]
    return run_id, ""


def log_windows(log_path: Path) -> list[dict]:
    """Generation and evaluation windows of one phase log, with absolute timestamps.

    The log carries clock times only; the date comes from the file name (``<phase>_YYYYMMDD_HHMMSS.log``) and a
    time earlier than the previous one means the log crossed midnight.
    """
    log_path = Path(log_path)
    m = _DAY_RE.search(log_path.name)
    if not m:
        raise ValueError(f"No _YYYYMMDD_HHMMSS stamp in {log_path.name}")
    day = datetime.strptime(m.group(1), "%Y%m%d")
    last: datetime | None = datetime.strptime(f"{m.group(1)}_{m.group(2)}", "%Y%m%d_%H%M%S")

    def stamp(hms: str) -> datetime:
        nonlocal day, last
        t = datetime.combine(day.date(), datetime.strptime(hms, "%H:%M:%S").time())
        if last is not None and t < last - timedelta(hours=1):
            day += timedelta(days=1)
            t += timedelta(days=1)
        last = t
        return t

    starts: dict[str, datetime] = {}
    ends: dict[str, datetime] = {}
    order: list[str] = []
    evals: list[dict] = []
    for line in log_path.read_text(errors="replace").splitlines():
        if r := _RUN_RE.match(line):
            t = stamp(r["time"])
            run_id, rest = r["run_id"], r["rest"]
            if rest.startswith("method=") and run_id not in starts:
                starts[run_id] = t
                order.append(run_id)
            elif (b := _BATCH_RE.match(rest)) and b["done"] == b["total"]:
                ends[run_id] = t
        elif e := _EVAL_START_RE.match(line):
            evals.append({"chunk": e["chunk"], "start": stamp(e["time"]), "end": None})
        elif e := _EVAL_END_RE.match(line):
            end_t = stamp(e["time"])
            target = next(
                (w for w in reversed(evals) if w["chunk"] == e["chunk"] and w["end"] is None),
                None,
            )
            if target is not None:
                target["end"] = end_t
            else:
                evals.append({"chunk": e["chunk"], "start": None, "end": end_t})
    windows = []
    for run_id in order:
        arm, model = _split_run_id(run_id)
        windows.append(
            {
                "log": log_path.name,
                "kind": "generation",
                "run_id": run_id,
                "arm": arm,
                "model": model,
                "start": starts[run_id],
                "end": ends.get(run_id),
            }
        )
    chunk_totals: dict[str, int] = {}
    for w in evals:
        chunk_totals[w["chunk"]] = chunk_totals.get(w["chunk"], 0) + 1
    chunk_seen: dict[str, int] = {}
    for w in evals:
        chunk = w["chunk"]
        chunk_seen[chunk] = chunk_seen.get(chunk, 0) + 1
        suffix = f" #{chunk_seen[chunk]}" if chunk_totals[chunk] > 1 else ""
        windows.append(
            {
                "log": log_path.name,
                "kind": "evaluation",
                "run_id": f"evaluation chunk {chunk}{suffix}",
                "arm": "",
                "model": "",
                "start": w.get("start"),
                "end": w.get("end"),
            }
        )
    return windows


def _flag_active(col: pd.Series) -> pd.Series:
    return col.astype(str).str.strip().str.lower().eq("active")


def gpu_samples(csv_path: Path, gpu_index: int = 0) -> pd.DataFrame:
    """One GPU's rows of a run_phase GPU CSV, with numeric clock, temperature, power and throttle columns."""
    d = pd.read_csv(csv_path, skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    d = d[pd.to_numeric(d["index"], errors="coerce") == gpu_index].copy()
    d["t"] = pd.to_datetime(
        d["timestamp"].astype(str).str.strip(), format="%Y/%m/%d %H:%M:%S.%f", errors="coerce"
    )
    num = lambda c, unit: pd.to_numeric(d[c].astype(str).str.replace(unit, "", regex=False), errors="coerce")  # noqa: E731
    d["sm_clock_mhz"] = num("clocks.current.sm", "MHz")
    d["temp_c"] = pd.to_numeric(d["temperature.gpu"], errors="coerce")
    d["power_w"] = num("power.draw", "W") if "power.draw" in d.columns else float("nan")
    d["util_pct"] = num("utilization.gpu", "%")
    thermal = [c for c in d.columns if c.endswith("_thermal_slowdown")]
    d["thermal_slowdown"] = (
        pd.concat([_flag_active(d[c]) for c in thermal], axis=1).any(axis=1) if thermal else False
    )
    if "clocks_throttle_reasons.sw_power_cap" in d.columns:
        d["power_cap"] = _flag_active(d["clocks_throttle_reasons.sw_power_cap"])
    return d.dropna(subset=["t"])


def window_clocks(log_paths: list[Path], gpu_index: int = 0) -> pd.DataFrame:
    """Per-window GPU state for each phase log that has its ``.gpu.csv`` beside it."""
    rows = []
    for log in sorted(Path(p) for p in log_paths):
        csv = log.with_name(log.name.removesuffix(".log") + ".gpu.csv")
        if not csv.exists():
            continue
        g = gpu_samples(csv, gpu_index)
        busy = g[g["util_pct"] > 0]
        peak = float(busy["sm_clock_mhz"].quantile(0.99)) if not busy.empty else float("nan")
        for w in log_windows(log):
            sel = g.iloc[0:0]
            if w["start"] is not None and w["end"] is not None:
                sel = g[(g["t"] >= w["start"]) & (g["t"] <= w["end"])]
            med = float(sel["sm_clock_mhz"].median()) if not sel.empty else float("nan")
            ratio = med / peak if peak and peak == peak and med == med else float("nan")
            slowdown = float(sel["thermal_slowdown"].mean()) if not sel.empty else float("nan")
            row = w | {
                "seconds": (w["end"] - w["start"]).total_seconds()
                if w["start"] and w["end"]
                else float("nan"),
                "gpu_index": gpu_index,
                "gpu_samples": len(sel),
                "sm_clock_median_mhz": med,
                "sm_clock_min_mhz": float(sel["sm_clock_mhz"].min()) if not sel.empty else float("nan"),
                "log_peak_sm_clock_mhz": peak,
                "sm_clock_vs_peak": ratio,
                "temp_median_c": float(sel["temp_c"].median()) if not sel.empty else float("nan"),
                "temp_max_c": float(sel["temp_c"].max()) if not sel.empty else float("nan"),
                "power_median_w": float(sel["power_w"].median()) if not sel.empty else float("nan"),
                "thermal_slowdown_share": slowdown,
            }
            if "power_cap" in sel.columns:
                row["power_cap_share"] = float(sel["power_cap"].mean()) if not sel.empty else float("nan")
            if sel.empty:
                row["timing_flag"] = "no samples"
            elif ratio == ratio and ratio < CLOCK_RATIO_FLOOR:
                row["timing_flag"] = "slowed"
            else:
                row["timing_flag"] = "ok"
            rows.append(row)
    return pd.DataFrame(rows)
