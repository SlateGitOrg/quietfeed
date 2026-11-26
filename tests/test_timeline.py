import datetime as dt

import numpy as np

from quietfeed import timeline as tl


def test_slots_follow_weekday_and_hour():
    slots = tl.bucket_slots(tl.BUCKETS_PER_WEEK * 2, tl.START_DATE)
    assert slots[0] == 0  # Monday 00:00
    assert slots[12] == 1  # Monday 01:00
    assert slots[tl.BUCKETS_PER_DAY] == 24  # Tuesday 00:00
    assert slots[tl.BUCKETS_PER_WEEK] == 0  # wraps to Monday of week 2
    assert slots.max() == 167


def test_holiday_uses_sunday_profile():
    wednesday = tl.START_DATE + dt.timedelta(days=2)
    slots = tl.bucket_slots(tl.BUCKETS_PER_WEEK, tl.START_DATE, [wednesday])
    lo = 2 * tl.BUCKETS_PER_DAY
    assert slots[lo] == 6 * 24  # Sunday 00:00 slot
    assert slots[lo + 12 * 14] == 6 * 24 + 14
    assert slots[lo + tl.BUCKETS_PER_DAY] == 3 * 24  # Thursday untouched


def test_holiday_yaml_round_trip(tmp_path):
    days = [dt.date(2026, 2, 4), dt.date(2026, 1, 20)]
    path = tmp_path / "h.yaml"
    tl.save_holidays(path, days)
    assert tl.load_holidays(path) == frozenset(days)
    path.write_text('holidays:\n  - "2026-03-01"\n')
    assert tl.load_holidays(path) == frozenset([dt.date(2026, 3, 1)])


def test_timestamp_and_labels():
    assert tl.timestamp(tl.START_DATE, 0) == "2026-01-05T00:00:00"
    assert tl.timestamp(tl.START_DATE, 289) == "2026-01-06T00:05:00"
    assert tl.week_label(4 * tl.BUCKETS_PER_DAY + 18 * 12) == "Fri 18:00"
    assert tl.day_start(31) == 30 * 288
    assert tl.day_of(30 * 288) == 31


def test_dataset_geometry():
    assert tl.TOTAL_BUCKETS == 12096
    assert tl.TRAIN_BUCKETS == 8064
    assert np.bincount(tl.bucket_slots(tl.TRAIN_BUCKETS, tl.START_DATE)).tolist() == [48] * 168
