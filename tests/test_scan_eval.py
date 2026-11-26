import datetime as dt

import numpy as np

from quietfeed.alerts import to_jsonl
from quietfeed.compare import flat_silence
from quietfeed.evaluate import evaluate, match_alerts, render
from quietfeed.nbmodel import q25
from quietfeed.scan import run_scan
from quietfeed.silence import delay_report
from quietfeed.timeline import (
    BUCKETS_PER_WEEK,
    TRAIN_BUCKETS,
    bucket_slots,
    day_start,
)
from tests.conftest import incident


def of(alerts, source, type_):
    return [a for a in alerts if a.source == source and a.type == type_]


def test_outages_are_caught_within_their_computed_delay_plus_one_bucket(ds, base, alerts):
    for inc_id in (1, 2, 3):
        inc = incident(ds, inc_id)
        computed = delay_report(base.sources[inc.source]).delays[inc.start % BUCKETS_PER_WEEK]
        (alert,) = of(alerts, inc.source, "silence")
        assert alert.opened - inc.start <= computed + 1
    assert [incident(ds, i).source for i in (1, 2, 3)] == ["fw-03", "ehr-audit-02", "badge-07"]


def test_computed_delays_match_the_brief(ds, base, alerts):
    got = {
        i: of(alerts, incident(ds, i).source, "silence")[0].opened - incident(ds, i).start
        for i in (1, 2, 3)
    }
    assert got == {1: 1, 2: 3, 3: 8}


def test_flat_24h_detects_none_of_the_outages(ds):
    flat = flat_silence(ds, "flat-24h", TRAIN_BUCKETS)
    delays, _ = match_alerts(flat, ds.incidents, ds.counts.shape[1])
    assert delays[1] is None and delays[2] is None and delays[3] is None


def test_clean_weeks_stay_quiet(ds, alerts):
    delays, false = match_alerts(alerts, ds.incidents, ds.counts.shape[1])
    assert false == []
    assert all(v is not None for v in delays.values())
    silences = [a for a in alerts if a.type == "silence"]
    assert len(silences) == 3  # the three injected outages and nothing else
    assert [a for a in alerts if a.source == "badge-07" and a.type == "silence"] == silences[2:]
    assert sum(a.type == "partial" for a in alerts if a.source != "proxy-01") == 3


def test_flat_one_hour_rule_is_noisy_on_the_same_weeks(ds):
    flat = flat_silence(ds, "flat-1h", TRAIN_BUCKETS)
    _, false = match_alerts(flat, ds.incidents, ds.counts.shape[1])
    assert len(false) == 618
    assert {a.source[:5] for a in false} >= {"badge", "vpn-0"}


def day_alerts(alerts, day):
    lo, hi = day_start(day), day_start(day + 1)
    return [a for a in alerts if lo < a.opened <= hi]


def test_holiday_calendar_silences_day_31(ds, base, holidays, alerts):
    assert day_alerts(alerts, 31) == []
    plain = run_scan(ds, base, (), TRAIN_BUCKETS)
    flagged = [a for a in day_alerts(plain, 31) if a.type in ("partial", "silence")]
    assert len(flagged) >= 5


def test_never_two_open_alerts_for_one_source_and_type(alerts):
    by_key = {}
    for a in alerts:
        by_key.setdefault((a.source, a.type), []).append(a)
    for items in by_key.values():
        items.sort(key=lambda a: a.opened)
        for first, second in zip(items, items[1:], strict=False):
            assert first.closed is not None and first.closed <= second.opened


def test_outage_alerts_close_on_three_recovered_buckets(ds, base, holidays, alerts):
    slots = bucket_slots(ds.counts.shape[1], ds.start_date, holidays)
    for inc_id in (1, 2, 3):
        inc = incident(ds, inc_id)
        i = ds.index(inc.source)
        b = base.sources[inc.source]
        floor = np.maximum(q25(b.means, b.r)[slots], 1)
        ok = ds.counts[i] >= floor
        end = inc.end
        while not ok[end : end + 3].all():
            end += 1
        assert not ok[inc.start : inc.end].any()  # no earlier recovery inside the outage
        (alert,) = of(alerts, inc.source, "silence")
        assert alert.closed == end + 3  # the first three consecutive recovered buckets
        assert alert.closed - inc.end <= 12  # and recovery itself took under an hour


def test_scan_carries_a_zero_run_in_from_before_the_start_bucket(ds, base, holidays, alerts):
    inc = incident(ds, 3)
    (full,) = of(alerts, inc.source, "silence")
    start = inc.start + 3
    assert inc.start < start < full.opened  # the scan begins inside the zero-run, before it fires
    late = [a for a in run_scan(ds, base, holidays, start) if a.source == inc.source]
    (carried,) = [a for a in late if a.type == "silence"]
    assert carried.opened == full.opened


def test_scan_twice_gives_identical_jsonl(ds, base, holidays):
    first = to_jsonl(run_scan(ds, base, holidays), ds.start_date)
    second = to_jsonl(run_scan(ds, base, holidays), ds.start_date)
    assert first == second and first.count("\n") == 8


def test_scan_start_bucket_limits_the_range(ds, base, holidays):
    late = run_scan(ds, base, holidays, day_start(38))
    assert {a.type for a in late} == {"partial", "skew"}


def test_evaluation_table(ds, base, holidays):
    ev = evaluate(ds, base, holidays)
    assert ev.delays["quietfeed"][1] == 1 and ev.delays["quietfeed"][5] <= 6
    assert ev.delays["flat-1h"][5] is None and ev.delays["flat-24h"][3] is None
    assert ev.false_count("quietfeed") == 0 and ev.false_count("flat-1h") == 618
    assert ev.source_weeks == 80
    text = render(ev)
    assert "false alerts per source-week" in text and "7.725" in text
    assert " ".join(text.splitlines()[1].split()) == "1. fw-03 outage, 3 h 5 min 60 min missed"


def test_start_date_is_a_monday(ds):
    assert ds.start_date.weekday() == 0
    assert ds.start_date + dt.timedelta(days=30) == ds.holidays[0]


def test_generator_stream_matches_the_pinned_numpy():
    # Fails first, with a clear cause, if a NumPy/SciPy bump changes the seeded streams
    # that every exact count in these tests and the README depends on.
    rng = np.random.default_rng(12345)
    assert rng.negative_binomial(5, 0.3, size=6).tolist() == [6, 4, 18, 17, 7, 28]
    assert rng.binomial(100, 0.4, size=6).tolist() == [49, 32, 36, 39, 42, 42]
