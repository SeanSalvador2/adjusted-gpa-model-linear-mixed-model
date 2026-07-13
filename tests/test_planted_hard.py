"""O6a — planted known-hard-course sanity (synthetic, always runs).

CHEM 232 (organic chemistry) and MATH 447 (real analysis) are planted with
true difficulty in the top decile; after fitting each must
(i) rank in the top 25% of estimated campus difficulty, and
(ii) exceed its own department's median estimated difficulty with >= 90%
    posterior probability (Bayesian fit).
"""
import math

import numpy as np

from gpalmm.synth import PLANTED_HARD

ANCHORS = list(PLANTED_HARD)  # anchors may be added, never removed


def _campus_rank(fit, course):
    diff = fit.difficulty
    ranked = sorted(diff, key=diff.get, reverse=True)
    return ranked.index(course) + 1, len(ranked)


def test_o6a_top_quartile_rank_frequentist(mixed_fit_planted):
    for course in ANCHORS:
        rank, n = _campus_rank(mixed_fit_planted, course)
        assert rank <= math.ceil(0.25 * n), f"{course} rank {rank}/{n} (mixed)"


def test_o6a_top_quartile_rank_bayes(bayes_fit_planted):
    for course in ANCHORS:
        rank, n = _campus_rank(bayes_fit_planted, course)
        assert rank <= math.ceil(0.25 * n), f"{course} rank {rank}/{n} (bayes)"


def test_o6a_above_dept_median_posterior(bayes_fit_planted):
    fit = bayes_fit_planted
    D = fit.difficulty_draws  # (S, C)
    for course in ANCHORS:
        dept = fit.course_dept[course]
        j = fit.courses.index(course)
        dept_cols = [i for i, c in enumerate(fit.courses) if fit.course_dept[c] == dept]
        dept_median = np.median(D[:, dept_cols], axis=1)  # per draw
        prob = float(np.mean(D[:, j] > dept_median))
        assert prob >= 0.90, f"P({course} > dept median) = {prob:.3f} < 0.90"
