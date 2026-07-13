"""O6b — real-data anchors (marker `realdata`, gated on the UIUC parquet).

For each real anchor present — UIUC CHEM 232 (organic chemistry) and MATH 447
(real analysis); anchors may be ADDED, never removed — assert on the real fit,
restricted to courses with >= 100 total enrolled grades:
(i) rank in the top 25% of estimated campus difficulty,
(ii) exceed its own department's median estimated difficulty with >= 90%
    posterior probability (Bayesian fit).

If any anchor fails, the model is presumed broken or mis-identified: do not
ship adjusted GPAs (PLAN Part 2 / Part 8).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "processed" / "uiuc.parquet"

ANCHORS = ["CHEM 232", "MATH 447"]

pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(not PARQUET.exists(), reason="data/processed/uiuc.parquet missing (desktop-gated)"),
]


@pytest.fixture(scope="module")
def uiuc_fits():
    """Fits the documented analysis slice ONCE; the same run records
    reports/real_metrics.json so the oracle run and the reported numbers are
    the same computation."""
    from gpalmm.data.real_analysis import run_real_analysis

    return run_real_analysis(PARQUET)


def _campus_rank(fit, course):
    diff = fit.difficulty
    ranked = sorted(diff, key=diff.get, reverse=True)
    return ranked.index(course) + 1, len(ranked)


def test_o6b_anchor_rank_frequentist(uiuc_fits):
    mixed, _ = uiuc_fits
    for course in ANCHORS:
        assert course in mixed.courses, f"anchor {course} missing from real fit"
        rank, n = _campus_rank(mixed, course)
        assert rank <= math.ceil(0.25 * n), f"{course} rank {rank}/{n} (mixed, real)"


def test_o6b_anchor_above_dept_median_posterior(uiuc_fits):
    _, bayes = uiuc_fits
    D = bayes.difficulty_draws
    for course in ANCHORS:
        assert course in bayes.courses, f"anchor {course} missing from real fit"
        j = bayes.courses.index(course)
        dept = bayes.course_dept[course]
        cols = [i for i, c in enumerate(bayes.courses) if bayes.course_dept[c] == dept]
        prob = float(np.mean(D[:, j] > np.median(D[:, cols], axis=1)))
        assert prob >= 0.90, f"P({course} > dept median) = {prob:.3f} < 0.90 (real)"
