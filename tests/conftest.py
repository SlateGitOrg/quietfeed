from __future__ import annotations

import pytest
from hypothesis import settings

from quietfeed import baseline as baseline_mod
from quietfeed import gen
from quietfeed.scan import run_scan
from quietfeed.timeline import TRAIN_BUCKETS

settings.register_profile("quietfeed", deadline=None, max_examples=60)
settings.load_profile("quietfeed")


@pytest.fixture(scope="session")
def ds() -> gen.Dataset:
    return gen.generate(7)


@pytest.fixture(scope="session")
def holidays(ds):
    return frozenset(ds.holidays)


@pytest.fixture(scope="session")
def base(ds, holidays):
    return baseline_mod.fit(ds, holidays)


@pytest.fixture(scope="session")
def alerts(ds, base, holidays):
    return run_scan(ds, base, holidays, TRAIN_BUCKETS)


def incident(ds, incident_id):
    return next(i for i in ds.incidents if i.id == incident_id)
