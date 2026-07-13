"""Pass 1 — OLS/WLS with dummy variables (PLAN Part 4).

`ybar_s ~ intercept + C(course) + C(term)`, reference coding, weighted by
enrollment n_s (WLS with weights n_s, i.e. Var(noise_s) = sigma^2 / n_s).

Department dummies are not separate regressors: courses nest departments, so
dept indicators are exact linear combinations of course indicators.  Dept
effects are recovered afterwards as within-dept means of course easiness.

`demo_aliased_formula` reproduces the pedagogical failure on the confounded
2x2 fixture: statsmodels quietly handles the aliased column with a pinv
instead of erroring — the reason check_identification runs BEFORE any fit
(PLAN Part 8, "silently dropped aliased dummies").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ..identify import build_design, require_identified
from ..results import FitResult, course_dept_map, enrollment_weights, standardize
from ..synth import course_of

N_FREQ_DRAWS = 4000


def fit_ols(df: pd.DataFrame, force: bool = False, seed: int = 0) -> FitResult:
    report = require_identified(df, force=force)
    X, names = build_design(df)
    y = df["mean_gpa"].to_numpy(float)
    w = df["n_gpa"].to_numpy(float)
    res = sm.WLS(y, X, weights=w).fit()

    courses = sorted(course_of(df).unique())
    terms = sorted(df["term"].astype(str).unique())
    cdept = course_dept_map(df)

    beta = res.params
    cov = np.asarray(res.cov_params())
    rng = np.random.default_rng(seed or 12345)
    draws = rng.multivariate_normal(beta, cov, size=N_FREQ_DRAWS, method="svd")

    def unpack(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(intercept, E_full over courses, raw term effects) from beta rows."""
        b = np.atleast_2d(b)
        icpt = b[:, 0]
        e_full = np.zeros((b.shape[0], len(courses)))
        term_raw = np.zeros((b.shape[0], len(terms)))
        for j, name in enumerate(names):
            if name.startswith("course["):
                e_full[:, courses.index(name[7:-1])] = b[:, j]
            elif name.startswith("term["):
                term_raw[:, terms.index(name[5:-1])] = b[:, j]
        return icpt, e_full, term_raw

    icpt, e_full, term_raw = unpack(beta)
    std_pt = standardize(e_full, term_raw, icpt, courses, cdept)
    icpt_d, e_full_d, term_raw_d = unpack(draws)
    std_dr = standardize(e_full_d, term_raw_d, icpt_d, courses, cdept)

    sigma = float(np.sqrt(res.scale))  # WLS scale estimates sigma^2 (per-student var)
    return FitResult(
        method="ols",
        courses=courses,
        depts=std_pt["depts"],
        terms=terms,
        course_dept=cdept,
        mu=float(std_pt["mu"][0]),
        sigma=sigma,
        dept_effects=dict(zip(std_pt["depts"], std_pt["dept_eff"][0])),
        course_effects=dict(zip(courses, std_pt["course_eff"][0])),
        term_effects=dict(zip(terms, std_pt["term_eff"][0])),
        course_eff_draws=std_dr["course_eff"],
        difficulty_draws=-std_dr["easiness"],
        term_eff_draws=std_dr["term_eff"],
        enroll_weight=enrollment_weights(df),
        ident_report=report,
        forced=force and not report.identified,
        extras={"sm_result": res, "design_names": names},
    )


def demo_aliased_formula(df: pd.DataFrame) -> pd.DataFrame:
    """Fit the naive full-dummy OLS WITHOUT the identification gate, to show
    what statsmodels does with an aliased column (EXPLAINER s4 demo only —
    never a user-facing estimation path)."""
    X, names = build_design(df)
    y = df["mean_gpa"].to_numpy(float)
    w = df["n_gpa"].to_numpy(float)
    res = sm.WLS(y, X, weights=w).fit()
    rank = int(np.linalg.matrix_rank(X))
    return pd.DataFrame(
        {
            "column": names,
            "coef": res.params,
            "se": res.bse,
        }
    ).assign(design_rank=rank, n_columns=X.shape[1])
