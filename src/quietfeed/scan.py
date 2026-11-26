"""Run every detector over a dataset and return alerts through the lifecycle."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable

import numpy as np

from .alerts import Alert, AlertTracker, sort_alerts
from .baseline import Baseline, SourceBaseline
from .gen import Dataset
from .nbmodel import log_p0, q25
from .partial import WINDOW, collector_drop, volume_drop
from .silence import DEFAULT_ALPHA, silence_run
from .skew import skew_scan
from .timeline import SLOTS_PER_WEEK, bucket_slots


def _silence_summary(infos: list[dict]) -> dict:
    return {"zero_buckets": infos[0]["run"]}


def _partial_summary(infos: list[dict]) -> dict:
    collectors = sorted({c for i in infos for c in i.get("collectors", ())})
    ratios = [i["ratio"] for i in infos if i.get("ratio") is not None]
    detail: dict = {"kind": "collector" if collectors else "volume"}
    if collectors:
        detail["collectors"] = collectors
    if ratios:
        detail["min_ratio"] = round(min(ratios), 3)
    if collectors and ratios:
        detail["kind"] = "both"
    return detail


def scan_source(
    ds: Dataset,
    base: SourceBaseline,
    i: int,
    slots: np.ndarray,
    start_bucket: int,
    alpha: float = DEFAULT_ALPHA,
) -> list[Alert]:
    counts = ds.counts[i]
    total = len(counts)
    mu = base.means[slots]
    q = q25(base.means, base.r)[slots]
    alerts: list[Alert] = []

    # silence: running sum of log P(0); a zero-run already open at the scan start is carried in
    log_alpha = math.log(alpha)
    first = start_bucket
    while first > 0 and counts[first - 1] == 0:
        first -= 1
    run = silence_run(counts[first:], log_p0(mu[first:], base.r))
    sil = AlertTracker(base.name, "silence", summarise=_silence_summary)
    for b in range(start_bucket, total):
        s = run[b - first]
        sil.step(b + 1, s < log_alpha, counts[b] >= max(q[b], 1), {"run": _zero_run(counts, b)})
    alerts += sil.finish()

    # partial: volume drop and, where the source has collectors, per-collector share
    fire, ratio = volume_drop(counts, mu, base.r)
    healthy = counts >= q
    names = None
    coll_fire = None
    if base.name in ds.collector_counts and base.shares is not None:
        coll = ds.collector_counts[base.name]
        coll_fire = collector_drop(coll, base.shares)
        names = [f"c{k + 1}" for k in range(coll.shape[0])]
        for k in range(coll.shape[0]):
            q_k = q25(base.means * base.shares[k], base.r)[slots]
            healthy = healthy & (coll[k] >= np.maximum(q_k, 1))
    part = AlertTracker(base.name, "partial", summarise=_partial_summary, refractory=WINDOW)
    for b in range(start_bucket, total):
        fired_cols = [names[k] for k in range(len(names)) if coll_fire[k, b]] if names else []
        r_b = ratio[b] if fire[b] else None
        part.step(
            b + 1,
            bool(fire[b]) or bool(fired_cols),
            bool(healthy[b]),
            {
                "ratio": None if r_b is None or np.isnan(r_b) else float(r_b),
                "collectors": fired_cols,
            },
        )
    alerts += part.finish()

    alerts += skew_scan(base.name, ds.lag[i], base.lag_median, start_bucket)
    return alerts


def _zero_run(counts: np.ndarray, b: int) -> int:
    """Length of the zero-run ending at bucket b (0 if counts[b] > 0)."""
    n = 0
    while b - n >= 0 and counts[b - n] == 0:
        n += 1
    return n


def run_scan(
    ds: Dataset,
    baseline: Baseline,
    holidays: Iterable[dt.date] = (),
    start_bucket: int | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> list[Alert]:
    """Scan buckets from `start_bucket` (default: the first bucket after training)."""
    if start_bucket is None:
        start_bucket = baseline.train_buckets
    slots = bucket_slots(ds.counts.shape[1], ds.start_date, holidays)
    assert slots.max() < SLOTS_PER_WEEK
    alerts: list[Alert] = []
    for i, name in enumerate(ds.names):
        alerts += scan_source(ds, baseline.sources[name], i, slots, start_bucket, alpha)
    return sort_alerts(alerts)
