"""Silence detection: the running log-probability of a zero-run under the slot's own model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .baseline import SourceBaseline
from .nbmodel import log_p0
from .timeline import (
    BUCKETS_PER_DAY,
    BUCKETS_PER_HOUR,
    week_label,
)

DEFAULT_ALPHA = 1e-6
GAP_BUCKETS = 24 * BUCKETS_PER_HOUR
BUSINESS_FIRST_HOUR = 8
BUSINESS_LAST_HOUR = 18  # exclusive


def silence_run(counts: np.ndarray, logp0: np.ndarray) -> np.ndarray:
    """Running sum of log P(0) over the current zero-run; 0 on any bucket with events."""
    out = np.zeros(len(counts))
    total = 0.0
    for i in range(len(counts)):
        total = total + float(logp0[i]) if counts[i] == 0 else 0.0
        out[i] = total
    return out


def start_delays(bucket_logp0: np.ndarray, log_alpha: float) -> np.ndarray:
    """Buckets of silence needed before an alert, for each start bucket of one cyclic week.

    `bucket_logp0` has one entry per bucket of the week. The sum is cumulative along the
    week repeated three times; infinity means no alert within three weeks.
    """
    n = len(bucket_logp0)
    cum = np.cumsum(np.tile(bucket_logp0, 3))
    before = np.concatenate([[0.0], cum[: n - 1]])
    target = before + log_alpha
    # cum is non-increasing, so -cum is sorted ascending; find the first cum < target
    stop = np.searchsorted(-cum, -target, side="right")
    starts = np.arange(n)
    delay = (stop - starts + 1).astype(float)
    delay[stop >= len(cum)] = np.inf
    return delay


def week_logp0(src: SourceBaseline) -> np.ndarray:
    """log P(0) of every bucket of the regular week."""
    return np.repeat(log_p0(src.means, src.r), BUCKETS_PER_HOUR)


def slot_delays(means: np.ndarray, r: float, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """start_delays for a bare vector of 168 slot means."""
    return start_delays(np.repeat(log_p0(means, r), BUCKETS_PER_HOUR), math.log(alpha))


@dataclass(frozen=True)
class DelayReport:
    source: str
    business: float  # median delay (buckets) over Monday-Friday 08:00-18:00 start buckets
    median: float
    worst: float
    worst_start: int  # bucket within the week
    delays: np.ndarray

    @property
    def gap(self) -> bool:
        return self.worst > GAP_BUCKETS

    @property
    def worst_label(self) -> str:
        return week_label(self.worst_start)

    def at(self, weekday: int, hour: int, minute: int = 0) -> float:
        """Delay (buckets) for an outage starting at the given weekday (Mon=0) and time."""
        return float(self.delays[weekday * BUCKETS_PER_DAY + hour * 12 + minute // 5])


def delay_report(src: SourceBaseline, alpha: float = DEFAULT_ALPHA) -> DelayReport:
    delays = start_delays(week_logp0(src), math.log(alpha))
    business = np.concatenate(
        [
            delays[
                d * BUCKETS_PER_DAY + BUSINESS_FIRST_HOUR * 12 : d * BUCKETS_PER_DAY
                + BUSINESS_LAST_HOUR * 12
            ]
            for d in range(5)
        ]
    )
    worst_start = int(np.argmax(delays))
    return DelayReport(
        source=src.name,
        business=float(np.median(business)),
        median=float(np.median(delays)),
        worst=float(delays[worst_start]),
        worst_start=worst_start,
        delays=delays,
    )


def format_delay(buckets: float) -> str:
    if not math.isfinite(buckets):
        return "never"
    minutes = buckets * 5
    if minutes < 120:
        return f"{minutes:g} min"
    return f"{minutes / 60:.1f} h"


def render_delays(reports: list[DelayReport]) -> str:
    rows = [("source", "business hours", "median", "worst case", "worst start", "")]
    for rep in reports:
        rows.append(
            (
                rep.source,
                format_delay(rep.business),
                format_delay(rep.median),
                format_delay(rep.worst),
                rep.worst_label,
                "gap>24h" if rep.gap else "",
            )
        )
    widths = [max(len(r[c]) for r in rows) for c in range(6)]
    lines = []
    for r in rows:
        cells = [r[0].ljust(widths[0])] + [r[c].rjust(widths[c]) for c in range(1, 5)]
        lines.append("  ".join(cells + [r[5]]).rstrip())
    return "\n".join(lines)


__all__ = [
    "DEFAULT_ALPHA",
    "DelayReport",
    "delay_report",
    "render_delays",
    "silence_run",
    "slot_delays",
    "start_delays",
]
