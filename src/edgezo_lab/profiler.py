from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
import time
from typing import Iterator

import psutil


@dataclass(frozen=True)
class Measurement:
    wall_ms: float
    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float
    cuda_peak_mb: float | None


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**2)


@contextmanager
def measure() -> Iterator[dict[str, Measurement | None]]:
    box: dict[str, Measurement | None] = {"measurement": None}
    rss_before = _rss_mb()
    cuda_peak = None
    torch_mod = None
    try:
        import torch  # type: ignore

        torch_mod = torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch_mod = None

    start = time.perf_counter()
    try:
        yield box
    finally:
        wall_ms = (time.perf_counter() - start) * 1000.0
        rss_after = _rss_mb()
        if torch_mod is not None and torch_mod.cuda.is_available():
            cuda_peak = torch_mod.cuda.max_memory_allocated() / (1024**2)
        box["measurement"] = Measurement(
            wall_ms=wall_ms,
            rss_before_mb=rss_before,
            rss_after_mb=rss_after,
            rss_delta_mb=rss_after - rss_before,
            cuda_peak_mb=cuda_peak,
        )
