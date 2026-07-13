"""Session-scoped fixture fits shared across the oracle tests.

Fits are cached at session scope so each model is fit ONCE per fixture; the
wall-clock cost of the O1/O2 fits is recorded here and asserted by O5
(tests/test_repro.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from gpalmm.synth import load_fixture
from gpalmm.models.ols import fit_ols
from gpalmm.models.mixed import fit_mixed
from gpalmm.models.bayes import fit_bayes

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"

DURATIONS: dict[str, float] = {}


def _timed(key: str, fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    DURATIONS[key] = time.perf_counter() - t0
    return out


@pytest.fixture(scope="session")
def connected():
    return load_fixture(FIXTURES / "connected_world")


@pytest.fixture(scope="session")
def confounded():
    return load_fixture(FIXTURES / "confounded_2x2")


@pytest.fixture(scope="session")
def planted():
    return load_fixture(FIXTURES / "planted_hard")


@pytest.fixture(scope="session")
def ols_fit_connected(connected):
    df, _ = connected
    return fit_ols(df)


@pytest.fixture(scope="session")
def mixed_fit_connected(connected):
    df, _ = connected
    return _timed("o1_mixed_fit", fit_mixed, df)


@pytest.fixture(scope="session")
def bayes_fit_connected(connected):
    df, _ = connected
    return _timed("o2_bayes_fit", fit_bayes, df)


@pytest.fixture(scope="session")
def bayes_fit_confounded_forced(confounded):
    df, _ = confounded
    return fit_bayes(df, force=True)


@pytest.fixture(scope="session")
def mixed_fit_planted(planted):
    df, _ = planted
    return fit_mixed(df)


@pytest.fixture(scope="session")
def bayes_fit_planted(planted):
    df, _ = planted
    return fit_bayes(df)


@pytest.fixture(scope="session")
def durations():
    return DURATIONS
