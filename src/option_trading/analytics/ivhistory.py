"""Persistent ATM implied-volatility history, used for IV rank and percentile.

Straddle strategies live or die on whether volatility is cheap or expensive
*relative to its own recent range*. An absolute IV of 14% means nothing on its
own; 14% when the trailing range is 11-30% is cheap.

This keeps a rolling per-underlying series of ATM IV observations on disk so
those statistics survive restarts. A fresh install has no history, and the
accessors return None until `min_observations` samples exist - strategies must
treat None as "cannot evaluate" rather than as a pass.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from pathlib import Path


class IVHistory:
    def __init__(
        self,
        path: str | Path,
        lookback_days: int = 90,
        min_observations: int = 20,
        min_sample_gap_secs: int = 900,
    ) -> None:
        self.path = Path(path)
        self.lookback_days = lookback_days
        self.min_observations = min_observations
        self.min_sample_gap_secs = min_sample_gap_secs
        self._lock = threading.Lock()
        self._data: dict[str, list[list]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A corrupt history file must not stop the engine from trading.
            self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data), encoding="utf-8")
        tmp.replace(self.path)

    def record(self, underlying: str, iv: float, when: datetime | None = None) -> None:
        """Append an ATM IV observation, throttled and pruned to the lookback window."""
        if iv is None or iv <= 0:
            return
        when = when or datetime.now()

        with self._lock:
            series = self._data.setdefault(underlying, [])

            if series:
                last_ts = datetime.fromisoformat(series[-1][0])
                if (when - last_ts).total_seconds() < self.min_sample_gap_secs:
                    return

            series.append([when.isoformat(timespec="seconds"), round(float(iv), 6)])

            cutoff = when - timedelta(days=self.lookback_days)
            self._data[underlying] = [
                row for row in series if datetime.fromisoformat(row[0]) >= cutoff
            ]
            self._save()

    def series(self, underlying: str) -> list[float]:
        return [row[1] for row in self._data.get(underlying, [])]

    def rank(self, underlying: str, current_iv: float) -> float | None:
        """IV rank: where current IV sits in the trailing high-low range, 0-100."""
        values = self.series(underlying)
        if len(values) < self.min_observations:
            return None
        lo, hi = min(values), max(values)
        if hi - lo < 1e-9:
            return 50.0
        return 100.0 * (current_iv - lo) / (hi - lo)

    def percentile(self, underlying: str, current_iv: float) -> float | None:
        """IV percentile: share of trailing observations below current IV, 0-100."""
        values = self.series(underlying)
        if len(values) < self.min_observations:
            return None
        below = sum(1 for v in values if v < current_iv)
        return 100.0 * below / len(values)

    def stats(self, underlying: str) -> dict | None:
        values = self.series(underlying)
        if not values:
            return None
        ordered = sorted(values)
        mid = len(ordered) // 2
        median = (
            ordered[mid]
            if len(ordered) % 2
            else 0.5 * (ordered[mid - 1] + ordered[mid])
        )
        return {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "median": median,
            "latest": values[-1],
            "ready": len(values) >= self.min_observations,
        }
