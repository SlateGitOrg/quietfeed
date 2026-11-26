import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from quietfeed.nbmodel import log_p0, q25
from quietfeed.silence import (
    DEFAULT_ALPHA,
    delay_report,
    format_delay,
    render_delays,
    silence_run,
    slot_delays,
    start_delays,
)


def test_log_p0_hand_computed():
    assert abs(float(log_p0(3.0, 2.0)) - 2 * math.log(0.4)) < 1e-12
    assert float(log_p0(0.0, 5.0)) == 0.0
    assert float(log_p0(1500.0, 20.0)) < -80


def test_q25_known_values():
    # NB(mean 3, r 2): P(0)=0.16, P(<=1)=0.352 so the 25th percentile is 1
    assert int(q25(np.array([3.0]), 2.0)[0]) == 1
    assert int(q25(np.array([0.0]), 2.0)[0]) == 0


def test_constant_mean_delay_is_the_smallest_window_below_alpha():
    delays = slot_delays(np.full(168, 3.0), 2.0)
    per_bucket = 2 * math.log(0.4)
    expected = math.ceil(math.log(DEFAULT_ALPHA) / per_bucket)
    assert expected == 8
    assert set(delays) == {8.0}
    # a looser threshold shortens it
    assert slot_delays(np.full(168, 3.0), 2.0, 1e-3)[0] == 4.0


def test_chatty_source_alarms_after_one_bucket(base):
    rep = delay_report(base.sources["fw-03"])
    assert rep.business == 1.0 and rep.worst == 1.0 and not rep.gap


def test_night_delay_of_ehr_audit(base):
    rep = delay_report(base.sources["ehr-audit-02"])
    assert 3 <= rep.at(3, 1) <= 6  # Thursday 01:00


def test_badge_delays_and_gap_marker(base):
    rep = delay_report(base.sources["badge-07"])
    assert 6 <= rep.business <= 12
    assert rep.worst > 288 and rep.gap
    assert rep.worst_label.startswith("Fri")
    table = render_delays([rep, delay_report(base.sources["fw-03"])])
    lines = table.splitlines()
    assert lines[1].endswith("gap>24h") and "gap>24h" not in lines[2]


def test_silence_run_matches_start_delays():
    rng = np.random.default_rng(3)
    logp0 = -rng.uniform(0.01, 0.5, size=2016)
    log_alpha = math.log(1e-6)
    delays = start_delays(logp0, log_alpha)
    for start in (0, 17, 500, 2000):
        counts = np.zeros(2016 - start)
        run = silence_run(counts, logp0[start:])
        first = int(np.argmax(run < log_alpha)) + 1 if (run < log_alpha).any() else None
        if first is not None:
            assert first == delays[start]


def test_silence_run_resets_on_events():
    counts = np.array([0, 0, 3, 0, 0, 0])
    logp0 = np.full(6, -1.0)
    assert silence_run(counts, logp0).tolist() == [-1, -2, 0, -1, -2, -3]


def test_zero_mean_never_alerts():
    assert np.isinf(slot_delays(np.zeros(168), 5.0)).all()
    assert format_delay(float("inf")) == "never"


def test_format_delay():
    assert format_delay(1) == "5 min"
    assert format_delay(8) == "40 min"
    assert format_delay(24) == "2.0 h"


@settings(derandomize=True)
@given(
    means=st.lists(st.floats(0.01, 200), min_size=168, max_size=168),
    factors=st.lists(st.floats(1.0, 5.0), min_size=168, max_size=168),
    r=st.floats(0.5, 100),
)
def test_delay_is_non_increasing_as_the_mean_grows(means, factors, r):
    low = np.array(means)
    high = low * np.array(factors)
    assert (slot_delays(high, r) <= slot_delays(low, r)).all()


@settings(derandomize=True)
@given(mu=st.floats(0.05, 500), bump=st.floats(0.0, 500), r=st.floats(0.5, 100))
def test_constant_mean_delay_monotone(mu, bump, r):
    a = slot_delays(np.full(168, mu), r)[0]
    b = slot_delays(np.full(168, mu + bump), r)[0]
    assert b <= a
