import datetime as dt

import numpy as np

from quietfeed import baseline as bl
from quietfeed.baseline import Baseline, fit_dispersion


def test_fitted_means_track_the_truth(ds, base):
    errors = []
    for i, name in enumerate(ds.names):
        true = ds.true_means[i]
        keep = true >= 5
        errors += list(np.abs(base.sources[name].means[keep] - true[keep]) / true[keep])
    assert len(errors) > 1000
    assert np.median(errors) <= 0.10


def test_fitted_dispersion_within_25_percent(ds, base):
    checked = 0
    for i, name in enumerate(ds.names):
        if (ds.true_means[i] >= 5).sum() >= 40:
            checked += 1
            assert abs(base.sources[name].r / ds.true_r[i] - 1) <= 0.25, name
    assert checked >= 30


def test_method_of_moments_hand_computed():
    means = np.array([10.0, 20.0, 0.5])
    # r = (10^2 + 20^2) / ((30 - 10) + (120 - 20)) = 500 / 120; the 0.5 slot is not pooled
    variances = np.array([30.0, 120.0, 9.0])
    assert abs(fit_dispersion(means, variances, np.ones(3, bool)) - 500 / 120) < 1e-12


def test_dispersion_clamps_and_fallbacks():
    ones = np.ones(2, bool)
    assert fit_dispersion(np.array([10.0, 10.0]), np.array([10.0, 10.0]), ones) == 1000.0
    assert fit_dispersion(np.array([10.0, 10.0]), np.array([1e6, 1e6]), ones) == 0.5
    # no slot reaches mean 1: pool the positive ones instead
    assert abs(fit_dispersion(np.array([0.5, 0.0]), np.array([1.0, 0.0]), ones) - 0.5) < 1e-12
    assert fit_dispersion(np.zeros(2), np.zeros(2), ones) == 1000.0


def test_slot_mean_is_the_plain_mean_of_48_observations(ds, base):
    i = ds.index("fw-03")
    training = ds.counts[i, :8064].reshape(4, 7, 24, 12)  # week, day, hour, bucket
    assert abs(base.sources["fw-03"].means[1 * 24 + 14] - training[:, 1, 14, :].mean()) < 1e-5


def test_json_round_trip_is_exact(base):
    again = Baseline.from_json(base.to_json())
    assert again.to_json() == base.to_json()
    assert np.array_equal(again.sources["badge-07"].means, base.sources["badge-07"].means)
    assert again.sources["proxy-01"].shares == base.sources["proxy-01"].shares
    assert again.sources["fw-03"].shares is None


def test_collector_shares_and_lag_median_are_trained(base, ds):
    shares = base.sources["fw-01"].shares
    assert shares is not None and abs(sum(shares) - 1) < 1e-5
    assert np.allclose(shares, (0.5, 0.3, 0.2), atol=0.01)
    assert 3 <= base.sources["dc-02"].lag_median <= 45


def test_holiday_in_training_moves_to_sunday_slots(ds):
    plain = bl.fit(ds)
    # declare a training-week Wednesday a holiday: its buckets feed Sunday slots instead
    day = dt.date(2026, 1, 14)
    shifted = bl.fit(ds, [day])
    sun_noon = 6 * 24 + 12
    assert shifted.sources["dc-01"].means[sun_noon] != plain.sources["dc-01"].means[sun_noon]
    assert shifted.sources["dc-01"].means[sun_noon] > plain.sources["dc-01"].means[sun_noon]
