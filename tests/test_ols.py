"""Step 1 gate: pass-1 OLS/WLS recovers course effects; the naive full-dummy
fit on the confounded 2x2 exposes the aliased column as software behavior."""
import numpy as np
from scipy.stats import spearmanr

from gpalmm.models.ols import demo_aliased_formula


def test_ols_course_recovery(ols_fit_connected, connected):
    _, truth = connected
    fit = ols_fit_connected
    true_c = np.array([truth["course_effects"][c] for c in fit.courses])
    est_c = np.array([fit.course_effects[c] for c in fit.courses])
    assert spearmanr(true_c, est_c).statistic >= 0.85


def test_ols_sigma_estimate(ols_fit_connected, connected):
    _, truth = connected
    assert abs(ols_fit_connected.sigma - truth["sigma"]) / truth["sigma"] <= 0.25


def test_naive_ols_on_confounded_is_rank_deficient(confounded):
    df, _ = confounded
    demo = demo_aliased_formula(df)
    assert demo["design_rank"].iloc[0] < demo["n_columns"].iloc[0]
