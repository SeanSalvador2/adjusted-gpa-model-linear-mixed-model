"""O4 — adjusted-GPA calibration, invariance, monotonicity, intervals."""
import dataclasses
import itertools

import numpy as np
import pytest

from gpalmm.adjust import AdjustedGPA, DifficultyModel, adjusted_gpa
from gpalmm.models.mixed import fit_mixed


def _avg_difficulty_portfolio(dm: DifficultyModel, grade: float = 3.3):
    """Portfolio whose mean difficulty is as close as possible to the campus
    mean Dbar: best single course, else best complementary pair."""
    dbar = dm.dbar
    best_single = min(dm.courses, key=lambda c: abs(dm.difficulty[c] - dbar))
    if abs(dm.difficulty[best_single] - dbar) < 1e-6:
        return [(best_single, grade)]
    best_pair, best_gap = None, np.inf
    for a, b in itertools.combinations(dm.courses, 2):
        gap = abs((dm.difficulty[a] + dm.difficulty[b]) / 2 - dbar)
        if gap < best_gap:
            best_pair, best_gap = (a, b), gap
    assert best_gap < 0.05, "fixture should contain a near-average pair"
    return [(best_pair[0], grade), (best_pair[1], grade)]


@pytest.fixture(scope="module")
def dm_truth(connected):
    df, truth = connected
    return DifficultyModel.from_truth(truth, df)


@pytest.fixture(scope="module")
def dm_fitted(mixed_fit_connected):
    return DifficultyModel.from_fit(mixed_fit_connected)


def test_o4a_average_courses_no_adjustment(dm_truth, dm_fitted):
    for dm in (dm_truth, dm_fitted):
        pf = _avg_difficulty_portfolio(dm)
        out = adjusted_gpa(pf, dm)
        assert abs(out.value - out.raw) <= 0.05
    # exact algebraic case: an artificial course at exactly Dbar
    dm = dm_truth
    dbar = dm.dbar
    dm2 = DifficultyModel(
        courses=dm.courses + ["FAKE 100"],
        course_dept={**dm.course_dept, "FAKE 100": "CHEM"},
        difficulty={**dm.difficulty, "FAKE 100": dbar},
        draws=np.hstack([dm.draws, np.full((dm.draws.shape[0], 1), dbar)]),
        enroll_weight={**{c: 0.0 for c in dm.enroll_weight}, "FAKE 100": 0.0,
                       **dm.enroll_weight},
        identified=True,
        source="truth+fake",
    )
    out = adjusted_gpa([("FAKE 100", 3.3)], dm2)
    assert abs(out.value - out.raw) < 1e-9


def test_o4b_location_invariance(dm_truth, dm_fitted, connected):
    pf1 = [("CHEM 101", 3.0), ("MATH 105", 3.7)]
    pf2 = [("ECON 103", 2.7), ("CHEM 108", 4.0)]
    for dm in (dm_truth, dm_fitted):
        shifted = dm.shifted(0.3)  # global grade inflation of +0.3 easiness
        # difficulty CONTRASTS unchanged
        for a, b in [("CHEM 101", "MATH 105"), ("ECON 103", "CHEM 108")]:
            c0 = dm.difficulty[a] - dm.difficulty[b]
            c1 = shifted.difficulty[a] - shifted.difficulty[b]
            assert abs(c0 - c1) <= 0.05 and abs(c0 - c1) < 1e-9
        # adjusted-GPA DIFFERENCES between portfolios unchanged
        d0 = adjusted_gpa(pf1, dm).value - adjusted_gpa(pf2, dm).value
        d1 = adjusted_gpa(pf1, shifted).value - adjusted_gpa(pf2, shifted).value
        assert abs(d0 - d1) <= 0.05 and abs(d0 - d1) < 1e-9
    # end-to-end: refit on globally inflated data, contrasts survive within 0.05
    df, _ = connected
    df_inflated = df.assign(mean_gpa=df["mean_gpa"] + 0.3)
    fit_infl = fit_mixed(df_inflated)
    dm_infl = DifficultyModel.from_fit(fit_infl)
    for a, b in [("CHEM 101", "MATH 105"), ("ECON 103", "CHEM 108")]:
        c0 = dm_fitted.difficulty[a] - dm_fitted.difficulty[b]
        c1 = dm_infl.difficulty[a] - dm_infl.difficulty[b]
        assert abs(c0 - c1) <= 0.05


def test_o4c_monotonicity(dm_truth, dm_fitted):
    """Holding raw grades fixed, swapping one course for a strictly harder
    one never decreases adjusted GPA."""
    for dm in (dm_truth, dm_fitted):
        base_other = [(dm.courses[0], 3.0)]
        ordered = sorted(dm.courses, key=lambda c: dm.difficulty[c])
        for easy, hard in zip(ordered[:-1], ordered[1:]):
            v_easy = adjusted_gpa(base_other + [(easy, 3.3)], dm).value
            v_hard = adjusted_gpa(base_other + [(hard, 3.3)], dm).value
            assert v_hard >= v_easy - 1e-12


def test_o4d_no_interval_free_output(dm_fitted):
    out = adjusted_gpa([("CHEM 101", 3.0)], dm_fitted)
    assert isinstance(out, AdjustedGPA)
    assert out.lo90 <= out.value <= out.hi90
    assert out.hi90 > out.lo90, "fitted adjustment must carry real uncertainty"
    # the API has no interval-free path: the return type ALWAYS carries the
    # interval fields, and they are not optional
    fields = {f.name for f in dataclasses.fields(AdjustedGPA)}
    assert {"value", "lo90", "hi90"} <= fields


def test_o4d_difficulty_table_has_intervals(mixed_fit_connected):
    tab = mixed_fit_connected.difficulty_table()
    assert {"difficulty", "lo90", "hi90"} <= set(tab.columns)
    assert (tab["hi90"] >= tab["lo90"]).all()
