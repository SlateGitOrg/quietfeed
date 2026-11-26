import numpy as np

from quietfeed.skew import hourly_medians, skew_scan
from tests.conftest import incident


def hours(*shifts, k=20):
    return np.array([np.full(k, 10.0 + s) for s in shifts], dtype=float)


def test_hourly_medians_odd_even_and_nan():
    lag = np.array([[3, 1, 2, np.nan], [1, 2, 3, 4], [np.nan] * 4], dtype=float)
    out = hourly_medians(lag)
    assert out[0] == 2.0 and out[1] == 2.5 and np.isnan(out[2])


def test_two_consecutive_hours_are_needed():
    assert skew_scan("s", hours(0, 400, 0, 0, 400, 0), 10.0, 0) == []
    alerts = skew_scan("s", hours(0, 400, 400, 400, 0, 0, 0), 10.0, 0)
    assert len(alerts) == 1
    assert alerts[0].opened == 3 * 12  # end of the second bad hour
    assert alerts[0].closed == 6 * 12  # two good hours after the run
    assert alerts[0].detail == {"shift_s": 400.0, "hours": 2}


def test_negative_lag_shift_counts():
    alerts = skew_scan("s", hours(0, -500, -500, -500), 10.0, 0)
    assert len(alerts) == 1 and alerts[0].detail["shift_s"] == -500.0
    assert alerts[0].closed is None


def test_threshold_is_exclusive_and_gaps_are_neutral():
    assert skew_scan("s", hours(300, 300, 300), 10.0, 0) == []
    lag = hours(0, 400, 0, 400, 400)
    lag[2] = np.nan  # an empty hour neither extends nor breaks the run
    assert len(skew_scan("s", lag, 10.0, 0)) == 1


def test_scan_start_skips_earlier_hours():
    assert skew_scan("s", hours(400, 400, 400, 0), 10.0, 3 * 12) == []


def test_incident_6_one_alert_for_dc02_and_none_elsewhere(ds, alerts):
    skews = [a for a in alerts if a.type == "skew"]
    assert [a.source for a in skews] == ["dc-02"]
    assert abs(skews[0].detail["shift_s"] - 7200) <= 60
    inc = incident(ds, 6)
    assert skews[0].opened - inc.start == 24
