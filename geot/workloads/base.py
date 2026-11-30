"""Common interface for v2 workloads.

A workload separates three things:
  * a *record*: a light, serialisable description of one kernel call taken
    from a trace or a generator (graph structure, expert counts, KV lengths);
  * an *input*: the record materialised as device tensors with fresh random
    values (regenerated every time, so no variant can key on contents);
  * *variants*: kernels that compute the same op. Each variant's `build`
    does all host-side setup (format conversion, planning) and returns a
    zero-argument callable; only that callable is timed.

Dispatcher features come from record metadata only, never from tensors.
"""
from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch


@dataclass
class Variant:
    name: str
    build: Callable[[Any], Callable[[], torch.Tensor]]
    family: str = "baseline"           # e.g. "cusparse", "geot", "vllm", "triton:csr_row"
    requires: Sequence[str] = ()       # importable modules this variant needs
    supports: Callable[[Any], bool] | None = None  # input-level applicability
    params: dict = field(default_factory=dict)

    def available(self) -> bool:
        return all(importlib.util.find_spec(m) is not None for m in self.requires)

    def applicable(self, inp: Any) -> bool:
        return self.supports is None or bool(self.supports(inp))


class Workload(ABC):
    name: str = "workload"

    @abstractmethod
    def materialize(self, record: Any, device: torch.device, seed: int = 0) -> Any:
        """Record -> device tensors with fresh random values."""

    @abstractmethod
    def reference(self, inp: Any) -> torch.Tensor:
        """FP32 (or better) reference output."""

    @abstractmethod
    def features(self, record: Any) -> dict[str, float]:
        """Cheap dispatcher features from record metadata only."""

    @abstractmethod
    def variants(self) -> list[Variant]:
        """All known variants (baselines + parameterised kernel families)."""

    def tolerance(self, inp: Any, variant: Variant) -> tuple[float | None, float | None]:
        return (None, None)

    def roofline(self, f: dict) -> dict | None:
        """Traffic model of one call, from a row of `features()`.

        Returns {"dram_bytes": minimum DRAM traffic, "flops": ..., and
        optionally "l2_bytes": traffic that must pass through L2 when the
        kernel has no on-chip reuse}. Used to express measured times as a
        fraction of the hardware ceilings; None if the workload has no model.
        """
        return None

    def record_id(self, record: Any) -> str:
        return getattr(record, "id", repr(record))

    def record_source(self, record: Any) -> str:
        return getattr(record, "source", "")
