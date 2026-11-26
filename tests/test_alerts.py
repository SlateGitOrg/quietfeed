import datetime as dt
import json

from quietfeed.alerts import Alert, AlertTracker, sort_alerts, to_jsonl


def drive(tracker, series):
    for t, (fire, ok) in enumerate(series, start=1):
        tracker.step(t, fire, ok, {"t": t})
    return tracker.finish()


def test_one_open_alert_and_close_after_three_recovered_buckets():
    tr = AlertTracker("s", "silence", summarise=lambda infos: {"n": len(infos)})
    series = [
        (False, True),
        (True, False),
        (True, False),
        (True, False),
        (False, True),
        (False, True),
        (False, False),
        (False, True),
        (False, True),
        (False, True),
    ]
    out = drive(tr, series)
    assert len(out) == 1
    assert out[0].opened == 2 and out[0].closed == 10
    assert out[0].detail == {"n": 3}


def test_open_alert_is_returned_with_no_close():
    out = drive(AlertTracker("s", "silence"), [(True, False)] * 5)
    assert len(out) == 1 and out[0].closed is None


def test_fire_while_open_never_creates_a_second_alert():
    series = [(True, False)] * 4 + [(True, True)] * 2 + [(False, True)]
    out = drive(AlertTracker("s", "partial"), series)
    assert len(out) == 1 and out[0].closed == 7


def test_refractory_period_suppresses_reopen_after_close():
    series = [(True, False)] + [(False, True)] * 3 + [(True, False)] * 3 + [(False, False)] * 3
    plain = drive(AlertTracker("s", "partial"), series)
    held = drive(AlertTracker("s", "partial", refractory=4), series)
    assert len(plain) == 2 and len(held) == 1


def test_jsonl_is_sorted_and_stable():
    alerts = [
        Alert("b", "silence", 20, 30, {"x": 1}),
        Alert("a", "skew", 20, None),
        Alert("a", "partial", 20, 25),
        Alert("z", "silence", 5, 9),
    ]
    text = to_jsonl(alerts, dt.date(2026, 1, 5))
    rows = [json.loads(line) for line in text.splitlines()]
    assert [(r["opened_bucket"], r["source"], r["type"]) for r in rows] == [
        (5, "z", "silence"),
        (20, "a", "partial"),
        (20, "a", "skew"),
        (20, "b", "silence"),
    ]
    assert rows[0]["opened"] == "2026-01-05T00:25:00"
    assert rows[2]["closed"] is None
    assert text == to_jsonl(list(reversed(alerts)), dt.date(2026, 1, 5))
    assert [a.opened for a in sort_alerts(alerts)] == [5, 20, 20, 20]
