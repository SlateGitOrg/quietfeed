"""Bucket arithmetic, hour-of-week slots and the holiday calendar.

Time is a count of 5-minute buckets from midnight of the dataset's first day (a Monday).
Everything here is calendar arithmetic on naive dates: no time zone, locale or wall clock.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import yaml

BUCKET_MINUTES = 5
BUCKETS_PER_HOUR = 12
BUCKETS_PER_DAY = 288
BUCKETS_PER_WEEK = 2016
SLOTS_PER_WEEK = 168
DAYS = 42
TOTAL_BUCKETS = DAYS * BUCKETS_PER_DAY
TRAIN_WEEKS = 4
TRAIN_BUCKETS = TRAIN_WEEKS * BUCKETS_PER_WEEK
EVAL_START_DAY = TRAIN_WEEKS * 7 + 1
START_DATE = dt.date(2026, 1, 5)  # a Monday
SUNDAY = 6
WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def day_start(day: int) -> int:
    """First bucket of 1-based day number `day`."""
    return (day - 1) * BUCKETS_PER_DAY


def day_of(bucket: int) -> int:
    """1-based day number containing `bucket`."""
    return bucket // BUCKETS_PER_DAY + 1


def load_holidays(path: str | Path) -> frozenset[dt.date]:
    """Read a YAML calendar: `holidays:` is a list of ISO dates that use the Sunday profile."""
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    days: list[dt.date] = []
    for item in doc.get("holidays", []) or []:
        days.append(item if isinstance(item, dt.date) else dt.date.fromisoformat(str(item)))
    return frozenset(days)


def save_holidays(path: str | Path, holidays: Iterable[dt.date]) -> None:
    lines = ["# Weekdays listed here are scored with the Sunday profile.", "holidays:"]
    lines += [f"  - {d.isoformat()}" for d in sorted(holidays)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def bucket_slots(
    n_buckets: int, start_date: dt.date, holidays: Iterable[dt.date] = ()
) -> np.ndarray:
    """Hour-of-week slot (0..167, Monday 00:00 = 0) of every bucket; holidays map to Sunday."""
    holiday_set = frozenset(holidays)
    bucket = np.arange(n_buckets)
    day = bucket // BUCKETS_PER_DAY
    hour = (bucket % BUCKETS_PER_DAY) // BUCKETS_PER_HOUR
    n_days = -(-n_buckets // BUCKETS_PER_DAY)
    is_holiday = np.array(
        [(start_date + dt.timedelta(days=d)) in holiday_set for d in range(n_days)], dtype=bool
    )
    weekday = (start_date.weekday() + day) % 7
    weekday = np.where(is_holiday[day], SUNDAY, weekday)
    return (weekday * 24 + hour).astype(np.int64)


def timestamp(start_date: dt.date, bucket: int) -> str:
    """ISO timestamp (naive) of the start of `bucket`."""
    origin = dt.datetime.combine(start_date, dt.time())
    return (origin + dt.timedelta(minutes=BUCKET_MINUTES * bucket)).isoformat()


def week_label(week_bucket: int) -> str:
    """'Fri 18:00' for a bucket index within the week."""
    day, rest = divmod(week_bucket, BUCKETS_PER_DAY)
    minutes = rest * BUCKET_MINUTES
    return f"{WEEKDAY_NAMES[day]} {minutes // 60:02d}:{minutes % 60:02d}"
