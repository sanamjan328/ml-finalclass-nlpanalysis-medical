"""Wall-clock timing for one call, with process RSS when psutil is installed."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class TimedCall:
    """Seconds from ``perf_counter``, and resident memory in megabytes."""

    seconds: float
    rss_before_mb: float | None
    rss_after_mb: float | None


def rss_mb() -> float | None:
    """Current process RSS in megabytes, or None when psutil is missing."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


def call_timed(func: Callable, *args, **kwargs) -> tuple[object, TimedCall]:
    """Run ``func`` and return its value together with the elapsed time."""
    before = rss_mb()
    started = time.perf_counter()
    value = func(*args, **kwargs)
    elapsed = time.perf_counter() - started
    return value, TimedCall(elapsed, before, rss_mb())
