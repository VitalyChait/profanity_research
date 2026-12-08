"""Extra contrastive pairs from outside the frozen corpus (Track C, docs/TRACK_C_AGE15_GAP_SPEC.md).

A method's optional ``extra_pairs_path`` (absolute, or relative to the data folder) names a pairs parquet, such as
``age15_v1/pairs.parquet`` from ``minorsafe.age15``. The pairs are appended to the corpus calibration pairs for that
method's setup only. They must bring new concepts, so no corpus concept changes. The pair IDs are content hashes and
enter every artifact identity through the selected pairs, so a changed file retrains instead of reusing a cache.
Methods without the parameter see exactly the corpus pairs, as before.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from minorsafe.data.schema import load_pairs
from minorsafe.methods.base import RunContext
from minorsafe.utils import DATA_DIR


def resolve_extra_pairs_path(value: str | Path, data_dir: Path | None = None) -> Path:
    p = Path(value)
    return p if p.is_absolute() else Path(data_dir or DATA_DIR) / p


def with_extra_pairs(ctx: RunContext, params: dict[str, Any], data_dir: Path | None = None) -> RunContext:
    """``ctx`` with the extra pairs appended to ``calib_pairs``, or ``ctx`` itself when the method names none."""
    value = params.get("extra_pairs_path")
    if not value:
        return ctx
    path = resolve_extra_pairs_path(value, data_dir)
    if not path.is_file():
        raise FileNotFoundError(f"extra_pairs_path {path} does not exist")
    extra = load_pairs(path)
    if not extra:
        raise ValueError(f"extra_pairs_path {path} holds no pairs")
    clash = {p.concept for p in extra} & {p.concept for p in ctx.calib_pairs}
    if clash:
        raise ValueError(f"extra pairs reuse corpus concepts {sorted(clash)}; give them new concept names")
    return dataclasses.replace(ctx, calib_pairs=[*ctx.calib_pairs, *extra])
