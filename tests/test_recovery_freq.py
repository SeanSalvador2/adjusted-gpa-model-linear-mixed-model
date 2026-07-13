"""O1 — synthetic recovery, frequentist mixed model (PLAN Part 2)."""
import numpy as np
from scipy.stats import spearmanr


def test_o1_course_effect_rank_correlation(mixed_fit_connected, connected):
    _, truth = connected
    fit = mixed_fit_connected
    true_c = np.array([truth["course_effects"][c] for c in fit.courses])
    est_c = np.array([fit.course_effects[c] for c in fit.courses])
    rho = spearmanr(true_c, est_c).statistic
    assert rho >= 0.90, f"course-effect Spearman {rho:.4f} < 0.90"


def test_o1_course_effect_ci_coverage(mixed_fit_connected, connected):
    _, truth = connected
    fit = mixed_fit_connected
    ci = fit.course_eff_ci()
    inside = [
        ci[c][0] <= truth["course_effects"][c] <= ci[c][1] for c in fit.courses
    ]
    cover = float(np.mean(inside))
    assert cover >= 0.85, f"90% CI coverage {cover:.3f} < 0.85"


def test_o1_term_effect_recovery(mixed_fit_connected, connected):
    _, truth = connected
    fit = mixed_fit_connected
    true_t = np.array([truth["term_effects"][t] for t in fit.terms])
    est_t = np.array([fit.term_effects[t] for t in fit.terms])
    rho = spearmanr(true_t, est_t).statistic
    assert rho >= 0.80, f"term-effect Spearman {rho:.3f} < 0.80"


def test_o1_residual_sd(mixed_fit_connected, connected):
    _, truth = connected
    fit = mixed_fit_connected
    rel = abs(fit.sigma - truth["sigma"]) / truth["sigma"]
    assert rel <= 0.25, f"residual SD {fit.sigma:.3f} off truth {truth['sigma']} by {rel:.1%}"
