import numpy as np

from quietfeed.partial import collector_drop, volume_drop, window_sums
from tests.conftest import incident


def test_window_sums():
    out = window_sums(np.arange(6, dtype=float), 3)
    assert np.isnan(out[:2]).all()
    assert out[2:].tolist() == [3, 6, 9, 12]


def test_healthy_volume_does_not_fire():
    mu = np.full(200, 100.0)
    fire, ratio = volume_drop(np.full(200, 100), mu, 1000.0)
    assert not fire.any()
    assert abs(np.nanmean(ratio) - 1.0) < 1e-12


def test_deep_drop_fires_only_once_the_window_fills_with_it():
    mu = np.full(60, 100.0)
    counts = np.full(60, 100)
    counts[30:] = 20
    fire, ratio = volume_drop(counts, mu, 1000.0)
    assert not fire[:30].any()
    assert fire[-1] and abs(ratio[-1] - 0.2) < 1e-12
    assert fire[30:].argmax() >= 1  # the first dead bucket alone is not enough


def test_ratio_guard_blocks_a_small_but_significant_drop():
    mu = np.full(60, 100.0)
    fire, ratio = volume_drop(np.full(60, 65), mu, 1000.0)
    assert abs(ratio[-1] - 0.65) < 1e-12
    assert not fire.any()  # tail is far below 1e-6 but 0.65 > 0.6


def test_noisy_source_needs_a_bigger_drop():
    mu = np.full(60, 100.0)
    # r = 2 makes a 12-bucket sum very noisy: a 50% drop is not unusual
    fire, _ = volume_drop(np.full(60, 50), mu, 2.0)
    assert not fire.any()


def test_collector_share_names_the_dead_collector():
    rng = np.random.default_rng(1)
    total = np.full(120, 300)
    c1 = rng.binomial(total, 0.5)
    c2 = total - c1
    coll = np.stack([c1, c2])
    coll[1, 60:] = 0
    fire = collector_drop(coll, (0.5, 0.5))
    assert not fire[:, :60].any()
    assert fire[1, 70] and fire[1, -1]
    assert not fire[0].any()


def test_collector_test_skips_empty_windows():
    fire = collector_drop(np.zeros((3, 40), dtype=int), (0.4, 0.3, 0.3))
    assert not fire.any()


def test_incident_5_alert_names_c2_within_30_minutes(ds, alerts):
    inc = incident(ds, 5)
    hits = [a for a in alerts if a.source == "proxy-01" and a.type == "partial"]
    assert len(hits) == 1
    assert hits[0].detail["collectors"] == ["c2"]
    assert 0 < hits[0].opened - inc.start <= 6
