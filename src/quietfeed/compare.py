"""Flat-threshold baselines: alert when a source has had no events for a fixed time."""

from __future__ import annotations

from .alerts import Alert, AlertTracker, sort_alerts
from .gen import Dataset
from .timeline import BUCKETS_PER_HOUR

RULES = {"flat-1h": 1 * BUCKETS_PER_HOUR, "flat-24h": 24 * BUCKETS_PER_HOUR}


def flat_silence(ds: Dataset, rule: str, start_bucket: int) -> list[Alert]:
    """Silence alerts for `rule` ('flat-1h' or 'flat-24h'). An alert opens when the zero-run
    reaches the threshold and closes on the first bucket with an event.
    """
    threshold = RULES[rule]
    alerts: list[Alert] = []
    for i, name in enumerate(ds.names):
        counts = ds.counts[i]
        tracker = AlertTracker(name, "silence", needed=1, summarise=lambda _infos: {"rule": rule})
        run = 0
        # carry the zero-run in from before the scan window so both rules see the same history
        b = start_bucket - 1
        while b >= 0 and counts[b] == 0:
            run += 1
            b -= 1
        for b in range(start_bucket, counts.shape[0]):
            run = run + 1 if counts[b] == 0 else 0
            tracker.step(b + 1, run >= threshold, counts[b] > 0)
        alerts += tracker.finish()
    return sort_alerts(alerts)


__all__ = ["RULES", "flat_silence"]
