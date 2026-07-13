"""Pass 3 — the same model, Bayesian, in PyMC (PLAN Part 4).

    mu        ~ Normal(3.0, 1.0)
    dept_d    ~ Normal(0, 1)                      # fixed-effect-like, weak prior
    tau_c     ~ HalfNormal(0.5)
    course_c  = tau_c * z_c,  z_c ~ Normal(0, 1)  # NON-CENTERED (PLAN Part 8: funnel)
    tau_t     ~ HalfNormal(0.3)
    term_t    ~ ZeroSumNormal(tau_t)              # sum-to-zero constraint
    sigma     ~ HalfNormal(1)
    ybar_s    ~ Normal(mu + dept + course + term, sigma / sqrt(n_s))

NUTS, fixed random_seed, pinned chains/draws (O5).
"""
from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from ..identify import require_identified
from ..results import FitResult, course_dept_map, enrollment_weights, standardize
from ..synth import course_of

DEFAULT_SAMPLER = dict(draws=1000, tune=1000, chains=4, cores=2, target_accept=0.92)
QUICK_SAMPLER = dict(draws=300, tune=300, chains=2, cores=1, target_accept=0.92)


def fit_bayes(
    df: pd.DataFrame,
    force: bool = False,
    seed: int = 20260708,
    sampler: dict | None = None,
) -> FitResult:
    report = require_identified(df, force=force)
    smp = dict(DEFAULT_SAMPLER if sampler is None else sampler)

    courses = sorted(course_of(df).unique())
    terms = sorted(df["term"].astype(str).unique())
    cdept = course_dept_map(df)
    depts = sorted(set(cdept.values()))

    course_idx = pd.Categorical(course_of(df), categories=courses).codes
    term_idx = pd.Categorical(df["term"].astype(str), categories=terms).codes
    dept_of_course = np.array([depts.index(cdept[c]) for c in courses])
    y = df["mean_gpa"].to_numpy(float)
    n = df["n_gpa"].to_numpy(float)

    coords = {"dept": depts, "course": courses, "term": terms}
    with pm.Model(coords=coords) as model:
        mu = pm.Normal("mu", 3.0, 1.0)
        # dept: weak Normal(0,1) prior WITH the same sum-to-zero constraint the
        # reporting parameterization uses (PLAN Part 4 re-centering).  Without
        # the constraint, mu and mean(dept) form a likelihood-flat ridge that
        # blows NUTS tree depth; the constrained model is the identical
        # likelihood in the identified parameterization.
        dept = pm.ZeroSumNormal("dept_eff", sigma=1.0, dims="dept")
        tau_c = pm.HalfNormal("tau_course", 0.5)
        z = pm.Normal("z_course", 0.0, 1.0, dims="course")
        course = pm.Deterministic("course_eff_raw", tau_c * z, dims="course")
        tau_t = pm.HalfNormal("tau_term", 0.3)
        term = pm.ZeroSumNormal("term_eff", sigma=tau_t, dims="term")
        sigma = pm.HalfNormal("sigma", 1.0)
        mean = mu + dept[dept_of_course][course_idx] + course[course_idx] + term[term_idx]
        pm.Normal("ybar", mu=mean, sigma=sigma / np.sqrt(n), observed=y)
        idata = pm.sample(
            **smp,
            random_seed=seed,
            progressbar=False,
            compute_convergence_checks=False,
            idata_kwargs={"log_likelihood": False},
        )

    post = idata.posterior
    n_div = int(idata.sample_stats["diverging"].sum())

    # flatten draws: (S,)
    mu_d = post["mu"].values.reshape(-1)
    dept_d = post["dept_eff"].values.reshape(-1, len(depts))
    course_d = post["course_eff_raw"].values.reshape(-1, len(courses))
    term_d = post["term_eff"].values.reshape(-1, len(terms))
    sigma_d = post["sigma"].values.reshape(-1)

    e_full = course_d + dept_d[:, dept_of_course]      # easiness incl. dept part
    # intercept passed as mu draws, so std["mu"] = mu + grand + mean(term_raw)
    std = standardize(e_full, term_d, mu_d, courses, cdept)
    mu_std = std["mu"]

    # convergence diagnostics on the course-effect block (O2), unrounded
    rhat_max = float(az.rhat(idata, var_names=["course_eff_raw"])["course_eff_raw"].max())
    ess_bulk = az.ess(idata, var_names=["course_eff_raw"], method="bulk")["course_eff_raw"]
    ess_tail = az.ess(idata, var_names=["course_eff_raw"], method="tail")["course_eff_raw"]
    ess_min = float(min(ess_bulk.min(), ess_tail.min()))

    return FitResult(
        method="bayes",
        courses=courses,
        depts=depts,
        terms=terms,
        course_dept=cdept,
        mu=float(np.mean(mu_std)),
        sigma=float(np.mean(sigma_d)),
        dept_effects=dict(zip(depts, std["dept_eff"].mean(axis=0))),
        course_effects=dict(zip(courses, std["course_eff"].mean(axis=0))),
        term_effects=dict(zip(terms, std["term_eff"].mean(axis=0))),
        course_eff_draws=std["course_eff"],
        difficulty_draws=-std["easiness"],
        term_eff_draws=std["term_eff"],
        enroll_weight=enrollment_weights(df),
        ident_report=report,
        forced=force and not report.identified,
        extras={
            "idata": idata,
            "rhat_max": rhat_max,
            "ess_min": ess_min,
            "divergences": n_div,
            "sigma_draws": sigma_d,
            "tau_course_mean": float(post["tau_course"].values.mean()),
            "sampler": smp,
            "seed": seed,
        },
    )
