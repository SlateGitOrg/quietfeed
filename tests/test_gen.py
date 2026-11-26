import hashlib

import numpy as np

from quietfeed import gen
from quietfeed.timeline import TOTAL_BUCKETS, bucket_slots, day_start
from tests.conftest import incident


def digest(ds):
    return hashlib.sha256(ds.counts.tobytes()).hexdigest()


def test_same_seed_is_byte_identical_and_other_seed_differs(ds):
    again = gen.generate(7)
    assert digest(again) == digest(ds)
    assert digest(gen.generate(8)) != digest(ds)


def test_dataset_shape_and_sources(ds):
    assert ds.counts.shape == (40, TOTAL_BUCKETS)
    assert ds.counts.size == 483_840
    assert len(set(ds.names)) == 40
    assert len(set(ds.kinds)) == 8
    assert ds.lag.shape == (40, 42 * 24, 20)


def test_true_means_span_the_documented_range(ds):
    assert ds.true_means.min() == 0.02
    assert ds.true_means.max() == 3000.0
    assert ds.true_r.min() >= 2 and ds.true_r.max() <= 50


def test_named_sources_have_the_brief_parameters(ds):
    fw = ds.index("fw-03")
    assert ds.true_means[fw, 1 * 24 + 14] == 1500 and ds.true_r[fw] == 20
    ehr = ds.index("ehr-audit-02")
    assert ds.true_means[ehr, 3 * 24 + 1] == 6 and ds.true_r[ehr] == 5
    badge = ds.index("badge-07")
    assert ds.true_means[badge, 1 * 24 + 10] == 3 and ds.true_r[badge] == 2
    assert ds.true_means[badge, 1 * 24 + 22] == 0.02 and ds.true_means[badge, 5 * 24 + 12] == 0.02


def test_holiday_volume_is_sunday_like(ds):
    holiday = ds.holidays[0]
    assert holiday.weekday() == 2  # a Wednesday
    slots = bucket_slots(TOTAL_BUCKETS, ds.start_date, ds.holidays)
    noon = day_start(31) + 12 * 12
    assert slots[noon] == 6 * 24 + 12
    dc = ds.index("dc-01")
    wed = ds.counts[dc, day_start(24) + 9 * 12 : day_start(24) + 17 * 12].mean()
    hol = ds.counts[dc, day_start(31) + 9 * 12 : day_start(31) + 17 * 12].mean()
    assert hol < 0.4 * wed


def test_incidents_zero_the_counts(ds):
    for inc_id in (1, 2, 3):
        inc = incident(ds, inc_id)
        i = ds.index(inc.source)
        assert ds.counts[i, inc.start : inc.end].sum() == 0
    fw = incident(ds, 1)
    assert fw.end - fw.start == 36
    assert ds.counts[ds.index("fw-03"), fw.start - 12 : fw.start].min() > 0


def test_collector_counts_sum_to_total_and_c2_dies(ds):
    inc = incident(ds, 5)
    for name, coll in ds.collector_counts.items():
        assert np.array_equal(coll.sum(axis=0), ds.counts[ds.index(name)])
    c = ds.collector_counts["proxy-01"]
    assert c[1, inc.start : inc.end].sum() == 0
    assert c[1, inc.start - 288 : inc.start].sum() > 0
    shares = c[:, :8064].sum(axis=1) / c[:, :8064].sum()
    assert np.allclose(shares, ds.collector_shares["proxy-01"], atol=0.01)


def test_lag_samples_shift_and_gaps(ds):
    dc = ds.index("dc-02")
    before = np.nanmedian(ds.lag[dc, : 38 * 24])
    after = np.nanmedian(ds.lag[dc, 38 * 24 :])
    assert 7100 < after - before < 7300
    inc = incident(ds, 3)
    hour = inc.start // 12 + 1
    assert np.isnan(ds.lag[ds.index("badge-07"), hour]).all()


def test_save_and_load_round_trip(ds, tmp_path):
    gen.save(ds, tmp_path)
    back = gen.load(tmp_path)
    assert digest(back) == digest(ds)
    assert back.incidents == ds.incidents
    assert back.holidays == ds.holidays
    assert np.array_equal(back.collector_counts["fw-01"], ds.collector_counts["fw-01"])
    assert np.array_equal(back.lag, ds.lag, equal_nan=True)
    assert (tmp_path / "holidays.yaml").read_text().count("2026-02-04") == 1


def test_sample_csv(ds, tmp_path):
    path = tmp_path / "day1.csv"
    gen.write_sample_csv(ds, path, 1)
    lines = path.read_text().splitlines()
    assert len(lines) == 289
    assert lines[0].startswith("bucket,fw-01,fw-02")
    assert lines[1].split(",")[1] == str(ds.counts[0, 0])
