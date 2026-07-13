"""Pass 2 — frequentist mixed model via statsmodels MixedLM (PLAN Part 4).

Same mean structure as pass 1, but course effects become RANDOM:
course_c ~ N(0, tau_course^2), while dept and term stay fixed-effect dummies.

Enrollment weighting: MixedLM has no `weights` argument, so we use the exact
sqrt(n) transform.  The model

    ybar_s = x_s' beta + u_{c(s)} + e_s,   e_s ~ N(0, sigma^2 / n_s)

multiplied through by sqrt(n_s) becomes

    sqrt(n_s) ybar_s = (sqrt(n_s) x_s)' beta + u_{c(s)} * sqrt(n_s) + ee_s,
    ee_s ~ N(0, sigma^2)  (homoskedastic),

i.e. a MixedLM with endog sqrt(n)*ybar, exog sqrt(n)*X, and a random SLOPE on
the covariate sqrt(n) grouped by course.  The BLUPs of that slope ARE the u_c.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ..identify import require_identified
from ..results import FitResult, course_dept_map, enrollment_weights, standardize
from ..synth import course_of

N_FREQ_DRAWS = 4000


def _fixed_design(df: pd.DataFrame, depts: list[str], terms: list[str]) -> tuple[np.ndarray, list[str]]:
    """Fixed part: intercept + dept dummies (drop first) + term dummies (drop first)."""
    cols = [np.ones(len(df))]
    names = ["intercept"]
    dept = df["dept"].astype(str) if "dept" in df.columns else course_of(df).str.split().str[0]
    for d in depts[1:]:
        cols.append((dept == d).to_numpy(float))
        names.append(f"dept[{d}]")
    for t in terms[1:]:
        cols.append((df["term"].astype(str) == t).to_numpy(float))
        names.append(f"term[{t}]")
    return np.column_stack(cols), names


def fit_mixed(df: pd.DataFrame, force: bool = False, seed: int = 0) -> FitResult:
    report = require_identified(df, force=force)
    courses = sorted(course_of(df).unique())
    terms = sorted(df["term"].astype(str).unique())
    cdept = course_dept_map(df)
    depts = sorted(set(cdept.values()))

    X, names = _fixed_design(df, depts, terms)
    y = df["mean_gpa"].to_numpy(float)
    n = df["n_gpa"].to_numpy(float)
    rootn = np.sqrt(n)

    endog = rootn * y
    exog = rootn[:, None] * X
    exog_re = rootn[:, None]              # random slope on sqrt(n) == random intercept u_c
    groups = course_of(df).to_numpy()

    model = sm.MixedLM(endog, exog, groups=groups, exog_re=exog_re)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        try:
            res = model.fit(reml=True)
            converged = bool(res.converged) and np.asarray(res.cov_re)[0, 0] > 1e-10
        except Exception:
            converged = False
        if not converged:
            # PLAN Part 8 "MixedLM convergence warnings": legitimate fallback is
            # reml=False / another optimizer — never suppress-and-ship a boundary fit.
            res = model.fit(reml=False, method="powell")

    sigma = float(np.sqrt(res.scale))
    tau = float(np.sqrt(np.asarray(res.cov_re)[0, 0]))

    # BLUPs and conditional variances of u_c
    re = res.random_effects
    re_cov = res.random_effects_cov
    blup = np.array([float(re[c].iloc[0]) for c in courses])
    cond_var = np.array([float(np.asarray(re_cov[c])[0, 0]) for c in courses])

    # fixed-effect estimates and covariance (fe block of cov_params)
    fe = np.asarray(res.fe_params)
    fe_cov = np.asarray(res.cov_params())[: len(fe), : len(fe)]

    dept_col = {d: names.index(f"dept[{d}]") for d in depts[1:]}
    term_col = {t: names.index(f"term[{t}]") for t in terms[1:]}

    def assemble(fe_rows: np.ndarray, u_rows: np.ndarray):
        """(intercept, E_full, raw term effects); vectorized over draws axis."""
        fe_rows = np.atleast_2d(fe_rows)
        u_rows = np.atleast_2d(u_rows)
        icpt = fe_rows[:, 0]
        e_full = u_rows.copy()
        for j, c in enumerate(courses):
            d = cdept[c]
            if d in dept_col:
                e_full[:, j] = e_full[:, j] + fe_rows[:, dept_col[d]]
        term_raw = np.zeros((fe_rows.shape[0], len(terms)))
        for t, j in term_col.items():
            term_raw[:, terms.index(t)] = fe_rows[:, j]
        return icpt, e_full, term_raw

    icpt, e_full, term_raw = assemble(fe, blup)
    std_pt = standardize(e_full, term_raw, icpt, courses, cdept)

    # sampling-distribution draws: fe ~ N(fe_hat, fe_cov); u_c ~ N(BLUP_c, condvar_c)
    rng = np.random.default_rng(seed or 12345)
    fe_draws = rng.multivariate_normal(fe, fe_cov, size=N_FREQ_DRAWS, method="svd")
    u_draws = blup[None, :] + rng.standard_normal((N_FREQ_DRAWS, len(courses))) * np.sqrt(cond_var)[None, :]
    icpt_d, e_full_d, term_raw_d = assemble(fe_draws, u_draws)
    std_dr = standardize(e_full_d, term_raw_d, icpt_d, courses, cdept)

    return FitResult(
        method="mixed",
        courses=courses,
        depts=depts,
        terms=terms,
        course_dept=cdept,
        mu=float(std_pt["mu"][0]),
        sigma=sigma,
        dept_effects=dict(zip(depts, std_pt["dept_eff"][0])),
        course_effects=dict(zip(courses, std_pt["course_eff"][0])),
        term_effects=dict(zip(terms, std_pt["term_eff"][0])),
        course_eff_draws=std_dr["course_eff"],
        difficulty_draws=-std_dr["easiness"],
        term_eff_draws=std_dr["term_eff"],
        enroll_weight=enrollment_weights(df),
        ident_report=report,
        forced=force and not report.identified,
        extras={
            "sm_result": res,
            "tau_course": tau,
            "blup": dict(zip(courses, blup)),
            "cond_var": dict(zip(courses, cond_var)),
            "converged": bool(res.converged),
        },
    )
