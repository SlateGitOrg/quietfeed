"""Hour-of-week negative-binomial baseline: 168 slot means and one dispersion r per source."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gen import Dataset
from .nbmodel import R_MAX, R_MIN
from .skew import hourly_medians
from .timeline import (
    BUCKETS_PER_HOUR,
    SLOTS_PER_WEEK,
    TRAIN_BUCKETS,
    bucket_slots,
)

MIN_POOL_MEAN = 1.0


@dataclass(frozen=True)
class SourceBaseline:
    name: str
    kind: str
    r: float
    means: np.ndarray  # (168,)
    lag_median: float
    shares: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Baseline:
    start_date: dt.date
    train_buckets: int
    sources: dict[str, SourceBaseline]

    def to_json(self) -> str:
        doc = {
            "version": 1,
            "start_date": self.start_date.isoformat(),
            "train_buckets": self.train_buckets,
            "sources": {
                name: {
                    "kind": s.kind,
                    "r": s.r,
                    "means": [float(m) for m in s.means],
                    "lag_median": s.lag_median,
                    "shares": list(s.shares) if s.shares else None,
                }
                for name, s in sorted(self.sources.items())
            },
        }
        return json.dumps(doc, sort_keys=True, indent=1) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Baseline:
        doc = json.loads(text)
        sources = {
            name: SourceBaseline(
                name=name,
                kind=s["kind"],
                r=float(s["r"]),
                means=np.array(s["means"], dtype=float),
                lag_median=float(s["lag_median"]),
                shares=tuple(s["shares"]) if s["shares"] else None,
            )
            for name, s in doc["sources"].items()
        }
        return cls(dt.date.fromisoformat(doc["start_date"]), int(doc["train_buckets"]), sources)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Baseline:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def fit_dispersion(means: np.ndarray, variances: np.ndarray, valid: np.ndarray) -> float:
    """Pooled method of moments, r = sum(m^2) / sum(s^2 - m), over slots with mean >= 1.

    Falls back to every slot with a positive mean, then to R_MAX (Poisson-like), and is
    clamped to [R_MIN, R_MAX].
    """
    pool = valid & (means >= MIN_POOL_MEAN)
    if not pool.any():
        pool = valid & (means > 0)
    if not pool.any():
        return R_MAX
    excess = float(np.sum(variances[pool] - means[pool]))
    if excess <= 0:
        return R_MAX
    return float(np.clip(np.sum(means[pool] ** 2) / excess, R_MIN, R_MAX))


def fit(
    ds: Dataset,
    holidays: Iterable[dt.date] = (),
    train_buckets: int = TRAIN_BUCKETS,
) -> Baseline:
    """Fit every source on the first `train_buckets` buckets (weeks 1-4 by default)."""
    slots = bucket_slots(train_buckets, ds.start_date, holidays)
    n_slot = np.bincount(slots, minlength=SLOTS_PER_WEEK).astype(float)
    seen = n_slot > 0
    safe_n = np.where(seen, n_slot, 1.0)
    train_hours = train_buckets // BUCKETS_PER_HOUR
    sources: dict[str, SourceBaseline] = {}
    for i, name in enumerate(ds.names):
        x = ds.counts[i, :train_buckets].astype(float)
        total = np.bincount(slots, weights=x, minlength=SLOTS_PER_WEEK)
        total_sq = np.bincount(slots, weights=x * x, minlength=SLOTS_PER_WEEK)
        means = total / safe_n
        denom = np.where(n_slot > 1, n_slot - 1, 1.0)
        variances = (total_sq - n_slot * means**2) / denom
        r = fit_dispersion(means, variances, n_slot > 1)
        med = hourly_medians(ds.lag[i, :train_hours])
        lag_median = float(np.median(med[np.isfinite(med)])) if np.isfinite(med).any() else 0.0
        shares = None
        if name in ds.collector_counts:
            coll = ds.collector_counts[name][:, :train_buckets].sum(axis=1).astype(float)
            shares = tuple(round(float(v), 6) for v in coll / coll.sum())
        sources[name] = SourceBaseline(
            name=name,
            kind=ds.kinds[i],
            r=round(r, 6),
            means=np.round(np.where(seen, means, 0.0), 6),
            lag_median=round(lag_median, 3),
            shares=shares,
        )
    return Baseline(ds.start_date, train_buckets, sources)
