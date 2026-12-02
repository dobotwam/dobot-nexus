"""Sliding-window inference latency tracking and control-step delay estimation."""

from __future__ import annotations

import math
from collections import deque
from threading import RLock

import numpy as np


class LatencyTracker:
    """Thread-safe sliding-window latency tracker for adaptive RTC delay estimation."""

    def __init__(self, maxlen: int = 100) -> None:
        if type(maxlen) is not int or maxlen <= 0:
            raise ValueError(f"LatencyTracker maxlen must be a positive integer, got {maxlen!r}.")
        self._maxlen = maxlen
        self._values: deque[float] = deque(maxlen=maxlen)
        self._max_latency = 0.0
        self._lock = RLock()

    def reset(self) -> None:
        with self._lock:
            self._values.clear()
            self._max_latency = 0.0

    def add(self, latency_seconds: float) -> None:
        val = float(latency_seconds)
        if not math.isfinite(val) or val < 0.0:
            return
        with self._lock:
            self._values.append(val)
            if val > self._max_latency:
                self._max_latency = val

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)

    def max(self) -> float:
        with self._lock:
            return self._max_latency

    def percentile(self, q: float = 0.95) -> float:
        quantile = float(q)
        if not 0.0 <= quantile <= 1.0:
            raise ValueError(f"Quantile q must lie in [0, 1], got {q!r}.")
        with self._lock:
            if not self._values:
                return 0.0
            if quantile <= 0.0:
                return float(min(self._values))
            if quantile >= 1.0:
                return float(max(self._values))
            arr = np.asarray(self._values, dtype=np.float64)
        return float(np.quantile(arr, quantile))

    def p95(self) -> float:
        return self.percentile(0.95)

    def estimate_delay_steps(
        self,
        control_hz: float,
        *,
        percentile: float = 0.95,
        margin_steps: int = 1,
        default_delay: int = 0,
        max_delay: int | None = None,
    ) -> int:
        """Convert tracked latency into integer robot control steps."""
        if control_hz <= 0.0 or not math.isfinite(control_hz):
            raise ValueError(f"control_hz must be positive and finite, got {control_hz!r}.")
        with self._lock:
            has_samples = bool(self._values)
        if not has_samples:
            estimated = max(0, int(default_delay))
        else:
            latency_s = self.percentile(percentile)
            estimated = max(0, int(math.ceil(latency_s * control_hz)) + int(margin_steps))
        if max_delay is not None:
            estimated = min(estimated, int(max_delay))
        return estimated
