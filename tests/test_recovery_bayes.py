"""O2 — synthetic recovery, Bayesian (PyMC), same fixture, same model."""
import numpy as np
from scipy.stats import spearmanr


def test_o2_credible_interval_coverage(bayes_fit_connected, connected):
    _, truth = connected
    fit = bayes_fit_connected
    ci = fit.course_eff_ci()
    inside = [
        ci[c][0] <= truth["course_effects"][c] <= ci[c][1] for c in fit.courses
    ]
    cover = float(np.mean(inside))
    assert cover >= 0.85, f"90% credible-interval coverage {cover:.3f} < 0.85"


def test_o2_posterior_mean_rank_correlation(bayes_fit_connected, connected):
    _, truth = connected
    fit = bayes_fit_connected
    true_c = np.array([truth["course_effects"][c] for c in fit.courses])
    est_c = np.array([fit.course_effects[c] for c in fit.courses])
    rho = spearmanr(true_c, est_c).statistic
    assert rho >= 0.90, f"posterior-mean Spearman {rho:.4f} < 0.90"


def test_o2_convergence(bayes_fit_connected):
    fit = bayes_fit_connected
    assert fit.extras["rhat_max"] <= 1.01, f"max R-hat {fit.extras['rhat_max']:.4f}"
    assert fit.extras["ess_min"] >= 400, f"min ESS {fit.extras['ess_min']:.0f}"
    assert fit.extras["divergences"] == 0, f"{fit.extras['divergences']} divergences"


def test_o2_frequentist_agreement(bayes_fit_connected, mixed_fit_connected):
    bay, frq = bayes_fit_connected, mixed_fit_connected
    b = np.array([bay.course_effects[c] for c in bay.courses])
    f = np.array([frq.course_effects[c] for c in bay.courses])
    rho = spearmanr(b, f).statistic
    assert rho >= 0.95, f"Bayes-vs-frequentist Spearman {rho:.4f} < 0.95"
