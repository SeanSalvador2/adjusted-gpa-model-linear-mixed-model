"""Run every synthetic experiment once; write reports/metrics.json and all
figures/*.png.  Deterministic (fixed seeds throughout).  Usage:

    OMP_NUM_THREADS=2 .venv/bin/python scripts/run_experiments.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from gpalmm.adjust import DifficultyModel, adjusted_gpa
from gpalmm.identify import build_design, check_identification
from gpalmm.models.bayes import fit_bayes
from gpalmm.models.mixed import fit_mixed
from gpalmm.models.ols import fit_ols
from gpalmm.synth import PLANTED_HARD, load_fixture

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
REPORTS = ROOT / "reports"
FIG.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

# dataviz reference palette (light mode)
BLUE, VIOLET, ORANGE, RED, AQUA = "#2a78d6", "#4a3aa7", "#eb6834", "#e34948", "#1baf7a"
INK, INK2 = "#0b0b0b", "#52514e"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e5e0",
        "grid.linewidth": 0.6,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "font.size": 9,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def spear(a, b):
    return float(spearmanr(a, b).statistic)


def main() -> None:
    metrics: dict = {"timings_s": {}}

    # ------------------------------------------------------------------ fits
    df, truth = load_fixture(ROOT / "data/fixtures/connected_world")
    t0 = time.perf_counter(); ols = fit_ols(df); metrics["timings_s"]["ols_connected"] = time.perf_counter() - t0
    t0 = time.perf_counter(); mix = fit_mixed(df); metrics["timings_s"]["mixed_connected"] = time.perf_counter() - t0
    t0 = time.perf_counter(); bay = fit_bayes(df); metrics["timings_s"]["bayes_connected"] = time.perf_counter() - t0

    dfp, truthp = load_fixture(ROOT / "data/fixtures/planted_hard")
    mixp = fit_mixed(dfp)
    bayp = fit_bayes(dfp)

    dfc, _ = load_fixture(ROOT / "data/fixtures/confounded_2x2")
    bayc = fit_bayes(dfc, force=True)

    courses = mix.courses
    true_c = np.array([truth["course_effects"][c] for c in courses])
    true_t = np.array([truth["term_effects"][t] for t in mix.terms])

    def recovery_block(fit):
        est = np.array([fit.course_effects[c] for c in courses])
        ci = fit.course_eff_ci()
        cover = float(np.mean([ci[c][0] <= truth["course_effects"][c] <= ci[c][1] for c in courses]))
        est_t = np.array([fit.term_effects[t] for t in fit.terms])
        return {
            "course_spearman": spear(true_c, est),
            "ci90_coverage": cover,
            "term_spearman": spear(true_t, est_t),
            "sigma_hat": fit.sigma,
            "sigma_true": truth["sigma"],
            "sigma_rel_err": abs(fit.sigma - truth["sigma"]) / truth["sigma"],
        }

    metrics["O1_mixed"] = recovery_block(mix)
    metrics["O1_mixed"]["tau_course_hat"] = mix.extras["tau_course"]
    metrics["O2_bayes"] = recovery_block(bay)
    metrics["O2_bayes"].update(
        rhat_max=bay.extras["rhat_max"],
        ess_min=bay.extras["ess_min"],
        divergences=bay.extras["divergences"],
        agreement_spearman_vs_mixed=spear(
            [bay.course_effects[c] for c in courses],
            [mix.course_effects[c] for c in courses],
        ),
    )
    metrics["step1_ols"] = recovery_block(ols)

    # ------------------------------------------------- O3 numbers
    X, names = build_design(dfc)
    rep = check_identification(dfc)
    i, j = bayc.courses.index("PHYS 101"), bayc.courses.index("PHYS 102")
    contrast = bayc.difficulty_draws[:, i] - bayc.difficulty_draws[:, j]
    w_conf = float(np.percentile(contrast, 95) - np.percentile(contrast, 5))
    D = bay.difficulty_draws
    widths = [
        float(np.percentile(D[:, a] - D[:, b], 95) - np.percentile(D[:, a] - D[:, b], 5))
        for a in range(len(courses)) for b in range(a + 1, len(courses))
    ]
    metrics["O3"] = {
        "confounded_rank": rep.rank,
        "confounded_ncols": rep.n_cols,
        "aliased_columns": rep.aliased_columns,
        "n_components": rep.n_components,
        "forced_contrast_width90": w_conf,
        "connected_contrast_width90_median": float(np.median(widths)),
        "width_ratio": w_conf / float(np.median(widths)),
    }

    # ------------------------------------------------- O4 numbers
    dm_t = DifficultyModel.from_truth(truth, df)
    dm_f = DifficultyModel.from_fit(mix)
    pf1 = [("CHEM 101", 3.0), ("MATH 105", 3.7)]
    pf2 = [("ECON 103", 2.7), ("CHEM 108", 4.0)]
    sh = dm_f.shifted(0.3)
    metrics["O4"] = {
        "example_portfolio": {
            "courses": pf1,
            "raw": adjusted_gpa(pf1, dm_f).raw,
            "adjusted": adjusted_gpa(pf1, dm_f).value,
            "lo90": adjusted_gpa(pf1, dm_f).lo90,
            "hi90": adjusted_gpa(pf1, dm_f).hi90,
        },
        "location_shift_contrast_change": abs(
            (dm_f.difficulty["CHEM 101"] - dm_f.difficulty["MATH 105"])
            - (sh.difficulty["CHEM 101"] - sh.difficulty["MATH 105"])
        ),
        "portfolio_diff_change_under_shift": abs(
            (adjusted_gpa(pf1, dm_f).value - adjusted_gpa(pf2, dm_f).value)
            - (adjusted_gpa(pf1, sh).value - adjusted_gpa(pf2, sh).value)
        ),
    }

    # ------------------------------------------------- O6a numbers
    def rank_of(fit, course):
        d = fit.difficulty
        ranked = sorted(d, key=d.get, reverse=True)
        return ranked.index(course) + 1

    Dp = bayp.difficulty_draws
    o6 = {}
    for course in PLANTED_HARD:
        jj = bayp.courses.index(course)
        dept = bayp.course_dept[course]
        cols = [k for k, c in enumerate(bayp.courses) if bayp.course_dept[c] == dept]
        prob = float(np.mean(Dp[:, jj] > np.median(Dp[:, cols], axis=1)))
        o6[course] = {
            "true_difficulty": -(truthp["dept_effects"][dept] + truthp["course_effects"][course]),
            "rank_mixed": rank_of(mixp, course),
            "rank_bayes": rank_of(bayp, course),
            "n_courses": len(bayp.courses),
            "p_above_dept_median": prob,
        }
    metrics["O6a"] = o6

    # ================================================================ figures
    # fig 1 — frequentist recovery with 90% CIs
    est = np.array([mix.course_effects[c] for c in courses])
    ci = mix.course_eff_ci()
    lo = est - np.array([ci[c][0] for c in courses])
    hi = np.array([ci[c][1] for c in courses]) - est
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lim = 1.05 * max(np.abs(true_c).max(), np.abs(est).max() + hi.max())
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls="--", zorder=1)
    ax.errorbar(true_c, est, yerr=[lo, hi], fmt="o", ms=3.5, lw=0, elinewidth=1.2,
                color=BLUE, ecolor=BLUE, alpha=0.85, capsize=0, zorder=2)
    ax.set_xlabel("true course effect (easiness, grade points)")
    ax.set_ylabel("MixedLM estimate with 90% CI")
    ax.set_title("O1 — frequentist recovery on the connected fixture\n"
                 f"Spearman {metrics['O1_mixed']['course_spearman']:.3f}, "
                 f"coverage {metrics['O1_mixed']['ci90_coverage']:.0%}", fontsize=9)
    fig.savefig(FIG / "fig1_recovery_freq.png"); plt.close(fig)

    # fig 2 — Bayes vs frequentist agreement
    bay_est = np.array([bay.course_effects[c] for c in courses])
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    lim = 1.1 * max(np.abs(bay_est).max(), np.abs(est).max())
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls="--")
    ax.scatter(est, bay_est, s=18, color=VIOLET, alpha=0.85)
    ax.set_xlabel("MixedLM shrunken estimate (BLUP)")
    ax.set_ylabel("PyMC posterior mean")
    ax.set_title("O2 — partial pooling is one idea wearing two hats\n"
                 f"Spearman {metrics['O2_bayes']['agreement_spearman_vs_mixed']:.3f}",
                 fontsize=9)
    fig.savefig(FIG / "fig2_agreement.png"); plt.close(fig)

    # fig 3 — shrinkage: OLS (no pooling) -> MixedLM (partial pooling).
    # On the oracle fixture sections are large, so shrinkage factors are ~1 and
    # invisible; this DEMO world (tiny seminars, noisy grades) makes the same
    # mechanism visible.  Labeled as such — oracle numbers come from the
    # connected fixture, not this world.
    from gpalmm.synth import WorldConfig, simulate_world

    demo = simulate_world(WorldConfig(sigma=1.4, n_min=3, n_max=28,
                                      p_second_section=0.0, seed=20260711))
    ols_demo = fit_ols(demo.sections)
    mix_demo = fit_mixed(demo.sections)
    dcourses = ols_demo.courses
    ols_est_d = np.array([ols_demo.course_effects[c] for c in dcourses])
    mix_est_d = np.array([mix_demo.course_effects[c] for c in dcourses])
    order = np.argsort(ols_est_d)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    xs = np.arange(len(dcourses))
    ax.axhline(0, color=INK2, lw=0.8)
    for x, k in zip(xs, order):
        ax.plot([x, x], [ols_est_d[k], mix_est_d[k]], color=INK2, lw=0.7, alpha=0.6, zorder=1)
    ax.scatter(xs, ols_est_d[order], s=14, color=ORANGE, label="OLS dummies (no pooling)", zorder=2)
    ax.scatter(xs, mix_est_d[order], s=14, color=BLUE, label="MixedLM (partial pooling)", zorder=3)
    ax.set_xticks([])
    ax.set_xlabel("courses, sorted by unpooled estimate (demo world: 3-28 students/section)")
    ax.set_ylabel("course effect (grade points)")
    ax.set_title("Shrinkage: noisy small-course estimates are pulled toward the mean\n"
                 "by the factor tau^2/(tau^2 + sigma^2/n)  (EXPLAINER s5)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "fig3_shrinkage.png"); plt.close(fig)

    # fig 4 — identification: forced-fit interval vs identified intervals
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    md = float(np.median(widths))
    bars = [
        ("connected fixture\nmedian course contrast", md, BLUE),
        ("confounded 2x2, forced fit\ncourse A - course B", w_conf, RED),
    ]
    for y, (label, w, color) in enumerate(bars):
        ax.barh(y, w, height=0.5, color=color, alpha=0.9)
        ax.text(w + 0.02, y, f"{w:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
    ax.set_xlabel("width of 90% interval on difficulty contrast (grade points)")
    ax.set_title("O3(d) — the forced fit may run, but may not invent precision\n"
                 f"width ratio {w_conf/md:.1f}x (floor: 3x)", fontsize=9)
    fig.savefig(FIG / "fig4_identification.png"); plt.close(fig)

    # fig 5 — difficulty league table, planted fixture (Bayes)
    tab = bayp.difficulty_table().head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    ys = np.arange(len(tab))
    colors = [ORANGE if c in PLANTED_HARD else BLUE for c in tab["course"]]
    ax.hlines(ys, tab["lo90"], tab["hi90"], color=colors, lw=2.2, alpha=0.9)
    ax.scatter(tab["difficulty"], ys, s=22, color=colors, zorder=3)
    ax.set_yticks(ys, [f"{c}  ({d})" for c, d in zip(tab["course"], tab["dept"])], fontsize=8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("campus difficulty (grade points below average grading)")
    ax.set_title("O6a — planted CHEM 232 / MATH 447 (orange) surface at the top\n"
                 "posterior mean and 90% credible interval", fontsize=9)
    fig.savefig(FIG / "fig5_league_planted.png"); plt.close(fig)

    # fig 6 — term-effect recovery (cohort waves)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ts = np.arange(len(mix.terms))
    est_t = np.array([mix.term_effects[t] for t in mix.terms])
    tci = np.percentile(mix.term_eff_draws, [5, 95], axis=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.vlines(ts, tci[0], tci[1], color=BLUE, lw=2, alpha=0.8)
    ax.scatter(ts, est_t, s=20, color=BLUE, zorder=3, label="estimated (90% CI)")
    ax.scatter(ts, true_t, s=36, facecolors="none", edgecolors=INK, zorder=4, label="truth")
    ax.set_xticks(ts, mix.terms)
    ax.set_ylabel("term effect (grade points)")
    ax.set_title("O1 — term (cohort/inflation) effects recovered", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "fig6_term_effects.png"); plt.close(fig)

    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True))
    print(json.dumps(metrics, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
