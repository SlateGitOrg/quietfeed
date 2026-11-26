"""Clock-skew detection: hourly median ingest lag against the trained median."""

from __future__ import annotations

import numpy as np

from .alerts import Alert, AlertTracker
from .timeline import BUCKETS_PER_HOUR

SKEW_THRESHOLD_S = 300.0
SKEW_HOURS = 2


def hourly_medians(lag: np.ndarray) -> np.ndarray:
    """Median of each hour's finite samples (NaN for an hour with none). lag is (hours, k)."""
    ordered = np.sort(lag, axis=1)  # NaN sorts last
    n = np.isfinite(lag).sum(axis=1)
    out = np.full(lag.shape[0], np.nan)
    has = n > 0
    rows = np.arange(lag.shape[0])[has]
    lo = (n[has] - 1) // 2
    hi = n[has] // 2
    out[has] = (ordered[rows, lo] + ordered[rows, hi]) / 2.0
    return out


def _summarise(infos: list[dict]) -> dict:
    shifts = [i["shift"] for i in infos]
    return {"shift_s": round(float(np.median(shifts)), 1), "hours": len(shifts)}


def skew_scan(
    source: str,
    lag: np.ndarray,
    trained_median: float,
    start_bucket: int,
    threshold: float = SKEW_THRESHOLD_S,
    hours_needed: int = SKEW_HOURS,
) -> list[Alert]:
    """Alert when the hourly median shifts by more than `threshold` seconds for
    `hours_needed` consecutive hours; close after as many consecutive hours back in range.
    Hours without samples are skipped (they neither extend nor break a run).
    """
    tracker = AlertTracker(source, "skew", needed=hours_needed, summarise=_summarise)
    medians = hourly_medians(lag)
    bad_run = 0
    for hour in range(start_bucket // BUCKETS_PER_HOUR, len(medians)):
        if not np.isfinite(medians[hour]):
            continue
        shift = float(medians[hour] - trained_median)
        bad = abs(shift) > threshold
        bad_run = bad_run + 1 if bad else 0
        tracker.step(
            (hour + 1) * BUCKETS_PER_HOUR, bad_run >= hours_needed, not bad, {"shift": shift}
        )
    return tracker.finish()
