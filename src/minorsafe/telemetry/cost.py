"""Token- and time-based cost model (no currency - convert prices externally).

Time(N)   = T_setup + N * mean(T_query)
Tokens(N) = K_setup + N * mean(K_query)

Each setup stage has a kind, training or inference (``minorsafe.cost_kinds``).

Runtime cost (``T_query``, ``K_query``) is inference by definition and is measured per reply, not here.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields

from minorsafe.cost_kinds import cost_by_kind, stage_kind

# GPUs allocated to the current job; GPU-seconds = wall-seconds x allocated GPUs (plan §2: total_gpu_s).
_ALLOCATED_GPUS: ContextVar[int] = ContextVar("minorsafe_allocated_gpus", default=1)
_EXECUTION_DEVICE: ContextVar[str | None] = ContextVar("minorsafe_execution_device", default=None)


def allocated_gpus() -> int:
    return _ALLOCATED_GPUS.get()


def execution_device() -> str | None:
    return _EXECUTION_DEVICE.get()


@contextmanager
def gpu_allocation(num_gpus: int, device: str | None = None) -> Iterator[None]:
    """Set the GPU count and execution device that new ``SetupReport``s bill GPU-seconds against."""
    token = _ALLOCATED_GPUS.set(max(1, int(num_gpus)))
    dev_token = _EXECUTION_DEVICE.set(device) if device is not None else None
    try:
        yield
    finally:
        if dev_token is not None:
            _EXECUTION_DEVICE.reset(dev_token)
        _ALLOCATED_GPUS.reset(token)


@dataclass
class SetupStage:
    name: str
    wall_s: float = 0.0
    gpu_s: float = 0.0
    tokens: int = 0
    examples: int = 0
    peak_vram_mb: float = 0.0
    extra: dict = field(default_factory=dict)
    kind: str = ""  # training or inference; empty means "look up the name" (STAGE_KINDS)

    def __post_init__(self) -> None:
        self.kind = stage_kind(self.name, self.kind)


@dataclass
class SetupReport:
    """Ramp-up cost of a method (data generation, training, extraction ...)."""

    method: str
    setup_key: str
    stages: list[SetupStage] = field(default_factory=list)
    cached: bool = False  # True when artifacts were reused from a previous run
    # Defaults to the enclosing gpu_allocation(); reports loaded from a cache keep their recorded value.
    num_gpus: int = field(default_factory=allocated_gpus)
    device: str | None = field(default_factory=execution_device)

    @contextmanager
    def stage(self, name: str, examples: int = 0, kind: str = ""):
        import torch

        from minorsafe.telemetry.timer import cuda_sync

        st = SetupStage(name=name, examples=examples, kind=kind)
        use_cuda = (self.device != "cpu") and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            cuda_sync()
        t0 = time.perf_counter()
        try:
            yield st
        finally:
            if use_cuda:
                cuda_sync()
            st.wall_s = time.perf_counter() - t0
            st.gpu_s = st.wall_s * self.num_gpus if use_cuda else 0.0
            if use_cuda:
                st.peak_vram_mb = torch.cuda.max_memory_allocated() / 2**20
            self.stages.append(st)

    @property
    def wall_s(self) -> float:
        return sum(s.wall_s for s in self.stages)

    @property
    def gpu_s(self) -> float:
        return sum(s.gpu_s for s in self.stages)

    @property
    def tokens(self) -> int:
        return sum(s.tokens for s in self.stages)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(total_wall_s=self.wall_s, total_gpu_s=self.gpu_s, total_tokens=self.tokens)
        d["cost_by_kind"] = cost_by_kind(self.stages)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> SetupReport:
        known = {f.name for f in fields(SetupStage)}
        stages = [SetupStage(**{k: v for k, v in s.items() if k in known}) for s in d.get("stages", [])]
        return cls(
            method=d["method"],
            setup_key=d["setup_key"],
            stages=stages,
            cached=d.get("cached", False),
            num_gpus=d.get("num_gpus", 1),
            device=d.get("device"),
        )


def total_cost(setup: float, per_query: float, n: int | float) -> float:
    return setup + n * per_query


def break_even(setup_a: float, per_query_a: float, setup_b: float, per_query_b: float) -> float:
    """Smallest N >= 0 at which method A becomes no more expensive than B (time or tokens).

    Returns 0 if A is never more expensive, ``inf`` if A never catches up, or ``nan`` if any input is NaN.
    """
    if any(math.isnan(v) for v in (setup_a, per_query_a, setup_b, per_query_b)):
        return math.nan
    if setup_a <= setup_b and per_query_a <= per_query_b:
        return 0.0
    if per_query_a >= per_query_b:
        return math.inf
    return max(0.0, (setup_a - setup_b) / (per_query_b - per_query_a))


def crossover_n(setup_a: float, per_query_a: float, setup_b: float, per_query_b: float) -> float:
    """Symmetric cost crossover N > 0 between arms A and B regardless of initial ordering (M14).

    Returns 0.0 if identical, ``inf`` if one arm strictly dominates or marginal slopes are equal, or ``nan``
    if any input is NaN.
    """
    if any(math.isnan(v) for v in (setup_a, per_query_a, setup_b, per_query_b)):
        return math.nan
    if setup_a == setup_b and per_query_a == per_query_b:
        return 0.0
    if (setup_a - setup_b) * (per_query_b - per_query_a) > 0:
        return (setup_a - setup_b) / (per_query_b - per_query_a)
    return math.inf


def efficiency(success_rate: float, tokens_per_query: float, seconds_per_query: float) -> dict:
    if math.isnan(success_rate):
        tok_per_succ = math.nan
        sec_per_succ = math.nan
    elif success_rate > 0:
        tok_per_succ = tokens_per_query / success_rate
        sec_per_succ = seconds_per_query / success_rate
    else:
        tok_per_succ = math.inf
        sec_per_succ = math.inf
    return {
        "success_per_1k_tokens": 1000.0 * success_rate / tokens_per_query
        if tokens_per_query > 0
        else math.nan,
        "success_per_gpu_s": success_rate / seconds_per_query if seconds_per_query > 0 else math.nan,
        "tokens_per_success": tok_per_succ,
        "seconds_per_success": sec_per_succ,
    }
