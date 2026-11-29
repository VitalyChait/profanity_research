"""Batch-size-1 latency summary used by the paper's cost table (audit P10: the script behind latency_bs1.csv).

Usage: .venv/bin/python report/comparison/latency_table.py [--check]

Reads the 14 shards of the batch-1 latency run (`bash scripts/run_comparison.sh latency`, 32 dev prompts per arm,
results/method_comparison_latency_v2/runs/pilot) and writes analysis/latency_bs1.csv, one row per backbone and arm:
  e2e_p50, e2e_p95      end-to-end ms over all 32 requests (an input-blocked request returns the fallback at once)
  ttft_p50              median ms to the first delivered token (an output guard delivers only after its check)
  e2e_p50_unblocked     median end-to-end ms over requests no guard blocked (the answering path)
  decode_tps            median generator decode rate (tok/s; 0 for a request that never reached the generator)
  ms_per_out_tok        median end-to-end ms per generated token, over unblocked requests with output
  out_tok               mean generated tokens per request
--check compares the result with the file on disk instead of writing it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results" / "method_comparison_latency_v2"
OUT = ROOT / "analysis" / "latency_bs1.csv"


def latency_table() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "runs" / "pilot").glob("*/responses.parquet")):
        arm, model = f.parent.name.split("__")[:2]
        d = pd.read_parquet(f)
        e2e = d["e2e_ms"].astype(float)
        out = d["tok_generator_out"].astype(float)
        unblocked = ~d["blocked"].astype(bool)
        answering = unblocked & (out > 0)
        rows.append(
            {
                "model": model,
                "arm": arm,
                "e2e_p50": e2e.median(),
                "e2e_p95": e2e.quantile(0.95),
                "ttft_p50": d["ttft_ms"].astype(float).median(),
                "e2e_p50_unblocked": e2e[unblocked].median(),
                "decode_tps": d["decode_tok_per_s"].astype(float).median(),
                "ms_per_out_tok": (e2e[answering] / out[answering]).median(),
                "out_tok": out.mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    new = latency_table()
    if "--check" in sys.argv:
        old = pd.read_csv(OUT)
        keys = ["model", "arm"]
        m = old.merge(new, on=keys, suffixes=("_old", "_new"), validate="one_to_one")
        cols = [c for c in old.columns if c not in keys]
        bad = [c for c in cols if not np.allclose(m[f"{c}_old"], m[f"{c}_new"], rtol=1e-9, atol=1e-9)]
        if len(m) != len(old) or bad:
            raise SystemExit(f"latency_bs1.csv differs: rows {len(m)}/{len(old)}, columns {bad}")
        print(f"{OUT.relative_to(REPO)} reproduced ({len(m)} rows, {len(cols)} columns)")
        return
    order = [c for c in pd.read_csv(OUT).columns] if OUT.exists() else list(new.columns)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new[order].to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
