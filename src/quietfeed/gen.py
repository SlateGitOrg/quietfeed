"""Seeded generator of 5-minute event counts, per-collector counts and ingest-lag samples.

The true mean of a source is constant within each hour-of-week slot. Counts are negative
binomial with one dispersion r per source. Holiday days use the Sunday slot means. Five
incidents are injected (see `incidents`, ids 1-3, 5 and 6); everything is a function of the seed.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .timeline import (
    BUCKETS_PER_DAY,
    BUCKETS_PER_HOUR,
    START_DATE,
    TOTAL_BUCKETS,
    bucket_slots,
    day_start,
    save_holidays,
)

LAG_SAMPLES = 20
HOURS = TOTAL_BUCKETS // BUCKETS_PER_HOUR
HOLIDAY_DAY = 31
CLOCK_SKEW_SECONDS = 7200.0
CLOCK_SKEW_FROM_HOUR = (39 - 1) * 24


@dataclass(frozen=True)
class SourceSpec:
    """Shape of one feed. `peak` is the weekday 08:00-18:00 mean per 5-minute bucket;
    `night` and `weekend` are fractions of it. `ramp` adds shoulder hours around business hours.
    """

    name: str
    kind: str
    peak: float
    r: float
    night: float
    weekend: float
    ramp: bool = True
    shares: tuple[float, ...] | None = None


def _spec(name, kind, peak, r, night, weekend, **kw) -> SourceSpec:
    return SourceSpec(name, kind, float(peak), float(r), night, weekend, **kw)


def _badge(name, peak, r, off) -> SourceSpec:
    frac = off / peak
    return SourceSpec(name, "badge", peak, r, frac, frac, ramp=False)


PROXY_SHARES = (0.4, 1 / 3, 1 - 0.4 - 1 / 3)
FW_SHARES = (0.5, 0.3, 0.2)

SOURCES: tuple[SourceSpec, ...] = (
    _spec("fw-01", "firewall", 900, 18, 0.45, 0.5, shares=FW_SHARES),
    _spec("fw-02", "firewall", 600, 22, 0.45, 0.5),
    _spec("fw-03", "firewall", 1500, 20, 0.4, 0.5),
    _spec("fw-04", "firewall", 350, 25, 0.45, 0.55),
    _spec("dc-01", "domain-controller", 220, 10, 0.15, 0.2),
    _spec("dc-02", "domain-controller", 180, 9, 0.15, 0.2),
    _spec("dc-03", "domain-controller", 90, 12, 0.15, 0.2),
    _spec("dc-04", "domain-controller", 60, 8, 0.12, 0.2),
    _spec("vpn-01", "vpn", 40, 6, 0.1, 0.3),
    _spec("vpn-02", "vpn", 25, 5, 0.1, 0.3),
    _spec("vpn-03", "vpn", 12, 4, 0.08, 0.25),
    _spec("vpn-04", "vpn", 6, 3, 0.05, 0.2),
    _spec("proxy-01", "web-proxy", 420, 15, 0.12, 0.15, shares=PROXY_SHARES),
    _spec("proxy-02", "web-proxy", 260, 14, 0.12, 0.15),
    _spec("proxy-03", "web-proxy", 140, 12, 0.12, 0.15),
    _spec("proxy-04", "web-proxy", 70, 10, 0.1, 0.15),
    _spec("edr-01", "edr", 300, 10, 0.5, 0.6),
    _spec("edr-02", "edr", 150, 8, 0.5, 0.6),
    _spec("edr-03", "edr", 80, 8, 0.45, 0.55),
    _spec("edr-04", "edr", 45, 6, 0.45, 0.55),
    _spec("edr-05", "edr", 20, 5, 0.4, 0.5),
    _spec("ehr-audit-01", "ehr-audit", 120, 5, 0.06, 0.25),
    _spec("ehr-audit-02", "ehr-audit", 120, 5, 0.05, 0.25),
    _spec("ehr-audit-03", "ehr-audit", 60, 4, 0.08, 0.25),
    _spec("ehr-audit-04", "ehr-audit", 30, 4, 0.1, 0.25),
    _spec("ehr-audit-05", "ehr-audit", 14, 3, 0.1, 0.25),
    _badge("badge-01", 2.5, 2.5, 0.05),
    _badge("badge-02", 3.5, 2.5, 0.03),
    _badge("badge-03", 1.2, 2.0, 0.05),
    _badge("badge-04", 0.8, 2.0, 0.05),
    _badge("badge-05", 2.0, 2.0, 0.04),
    _badge("badge-06", 1.5, 2.0, 0.03),
    _badge("badge-07", 3.0, 2.0, 0.02),
    _badge("badge-08", 2.2, 2.0, 0.03),
    _spec("dns-01", "dns", 3000, 40, 0.5, 0.6),
    _spec("dns-02", "dns", 1800, 50, 0.5, 0.6),
    _spec("dns-03", "dns", 800, 30, 0.5, 0.6),
    _spec("dns-04", "dns", 400, 35, 0.45, 0.55),
    _spec("dns-05", "dns", 150, 20, 0.3, 0.5),
    _spec("dns-06", "dns", 60, 12, 0.3, 0.5),
)


@dataclass(frozen=True)
class Incident:
    """One injected ground-truth event. `end` is exclusive; None means 'until the data ends'."""

    id: int
    kind: str  # outage | collector-down | clock-skew
    source: str
    start: int
    end: int | None
    label: str
    collector: str | None = None


@dataclass
class Dataset:
    seed: int
    start_date: dt.date
    names: list[str]
    kinds: list[str]
    counts: np.ndarray  # (S, T) int32
    lag: np.ndarray  # (S, hours, 20) float32; NaN where the hour received nothing
    true_means: np.ndarray  # (S, 168)
    true_r: np.ndarray  # (S,)
    collector_counts: dict[str, np.ndarray] = field(default_factory=dict)
    collector_shares: dict[str, tuple[float, ...]] = field(default_factory=dict)
    incidents: list[Incident] = field(default_factory=list)
    holidays: tuple[dt.date, ...] = ()

    def index(self, name: str) -> int:
        return self.names.index(name)


def slot_means(spec: SourceSpec) -> np.ndarray:
    """True mean per hour-of-week slot (Monday 00:00 = slot 0)."""
    hours = np.arange(24)
    weekday = np.full(24, spec.night)
    if spec.ramp:
        up = (hours >= 6) & (hours < 8)
        weekday[up] = spec.night + (1 - spec.night) * (hours[up] - 5) / 3
        down = (hours >= 18) & (hours < 22)
        weekday[down] = 1 - (1 - spec.night) * (hours[down] - 17) / 5
    weekday[(hours >= 8) & (hours < 18)] = 1.0
    weekend = np.where((hours >= 8) & (hours < 20), spec.weekend, spec.night)
    shape = np.concatenate([np.tile(weekday, 5), np.tile(weekend, 2)])
    return spec.peak * shape


def _incidents() -> list[Incident]:
    def at(day: int, hour: int) -> int:
        return day_start(day) + hour * BUCKETS_PER_HOUR

    return [
        Incident(1, "outage", "fw-03", at(30, 14), at(30, 14) + 3 * 12, "fw-03 outage, 3 h"),
        Incident(
            2, "outage", "ehr-audit-02", at(32, 1), at(32, 1) + 2 * 12, "ehr-audit-02 outage, 2 h"
        ),
        Incident(3, "outage", "badge-07", at(37, 9), at(37, 9) + 6 * 12, "badge-07 outage, 6 h"),
        Incident(
            5,
            "collector-down",
            "proxy-01",
            at(38, 8),
            at(38, 8) + 8 * 12,
            "proxy-01 collector c2 down, 8 h",
            collector="c2",
        ),
        Incident(6, "clock-skew", "dc-02", at(39, 0), None, "dc-02 clock 2 h behind"),
    ]


def _split_collectors(rng, totals: np.ndarray, shares: tuple[float, ...]) -> np.ndarray:
    """Split totals over three collectors with fixed shares (sequential binomials)."""
    first = rng.binomial(totals, shares[0])
    second = rng.binomial(totals - first, shares[1] / (1 - shares[0]))
    return np.stack([first, second, totals - first - second]).astype(np.int32)


def generate(seed: int = 7) -> Dataset:
    """Build the 6-week dataset for `seed`. Same seed, same bytes."""
    seq = np.random.SeedSequence(seed)
    rng_params, rng_counts, rng_coll, rng_lag = (np.random.default_rng(s) for s in seq.spawn(4))
    n = len(SOURCES)
    holiday = START_DATE + dt.timedelta(days=HOLIDAY_DAY - 1)
    slots = bucket_slots(TOTAL_BUCKETS, START_DATE, [holiday])

    true_means = np.stack([slot_means(s) for s in SOURCES])
    true_r = np.array([s.r for s in SOURCES])
    mu = true_means[:, slots]
    counts = rng_counts.negative_binomial(true_r[:, None], true_r[:, None] / (true_r[:, None] + mu))
    counts = counts.astype(np.int32)

    names = [s.name for s in SOURCES]
    collector_counts: dict[str, np.ndarray] = {}
    collector_shares: dict[str, tuple[float, ...]] = {}
    for i, spec in enumerate(SOURCES):
        if spec.shares is not None:
            collector_counts[spec.name] = _split_collectors(rng_coll, counts[i], spec.shares)
            collector_shares[spec.name] = spec.shares

    incidents = _incidents()
    for inc in incidents:
        i = names.index(inc.source)
        if inc.kind == "outage":
            counts[i, inc.start : inc.end] = 0
        elif inc.kind == "collector-down":
            col = collector_counts[inc.source]
            col[int(inc.collector[1:]) - 1, inc.start : inc.end] = 0
            counts[i] = col.sum(axis=0)

    base_lag = rng_params.uniform(3.0, 45.0, size=n)
    noise = np.exp(0.4 * rng_lag.standard_normal((n, HOURS, LAG_SAMPLES)))
    spikes = np.where(rng_lag.random((n, HOURS, LAG_SAMPLES)) < 0.03, 8.0, 1.0)
    lag = base_lag[:, None, None] * noise * spikes
    lag[names.index("dc-02"), CLOCK_SKEW_FROM_HOUR:, :] += CLOCK_SKEW_SECONDS
    hour_total = counts.reshape(n, HOURS, BUCKETS_PER_HOUR).sum(axis=2)
    lag = np.where(hour_total[:, :, None] > 0, lag, np.nan).astype(np.float32)

    return Dataset(
        seed=seed,
        start_date=START_DATE,
        names=names,
        kinds=[s.kind for s in SOURCES],
        counts=counts,
        lag=lag,
        true_means=true_means,
        true_r=true_r,
        collector_counts=collector_counts,
        collector_shares=collector_shares,
        incidents=incidents,
        holidays=(holiday,),
    )


def save(ds: Dataset, out: str | Path) -> None:
    """Write data.npz, meta.json and holidays.yaml into directory `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"counts": ds.counts, "lag": ds.lag, "true_means": ds.true_means, "true_r": ds.true_r}
    for name, arr in ds.collector_counts.items():
        arrays[f"collector_{name}"] = arr
    np.savez_compressed(out / "data.npz", **arrays)
    meta = {
        "seed": ds.seed,
        "start_date": ds.start_date.isoformat(),
        "names": ds.names,
        "kinds": ds.kinds,
        "collector_shares": {k: list(v) for k, v in ds.collector_shares.items()},
        "incidents": [asdict(i) for i in ds.incidents],
        "holidays": [d.isoformat() for d in ds.holidays],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    save_holidays(out / "holidays.yaml", ds.holidays)


def load(path: str | Path) -> Dataset:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    with np.load(path / "data.npz") as npz:
        collectors = {name: npz[f"collector_{name}"].copy() for name in meta["collector_shares"]}
        return Dataset(
            seed=meta["seed"],
            start_date=dt.date.fromisoformat(meta["start_date"]),
            names=meta["names"],
            kinds=meta["kinds"],
            counts=npz["counts"].copy(),
            lag=npz["lag"].copy(),
            true_means=npz["true_means"].copy(),
            true_r=npz["true_r"].copy(),
            collector_counts=collectors,
            collector_shares={k: tuple(v) for k, v in meta["collector_shares"].items()},
            incidents=[Incident(**i) for i in meta["incidents"]],
            holidays=tuple(dt.date.fromisoformat(d) for d in meta["holidays"]),
        )


def write_sample_csv(ds: Dataset, path: str | Path, day: int = 1) -> None:
    """One day of counts as CSV (rows are buckets, columns are sources)."""
    lo = day_start(day)
    block = ds.counts[:, lo : lo + BUCKETS_PER_DAY]
    lines = ["bucket," + ",".join(ds.names)]
    for b in range(BUCKETS_PER_DAY):
        lines.append(str(lo + b) + "," + ",".join(str(int(v)) for v in block[:, b]))
    Path(path).write_text("\n".join(lines) + "\n")


__all__ = [
    "Dataset",
    "Incident",
    "SOURCES",
    "generate",
    "load",
    "save",
    "slot_means",
    "write_sample_csv",
]
