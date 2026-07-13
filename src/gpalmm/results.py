"""Shared fit-result container + the sum-to-zero standardization all three
fitters (OLS -> MixedLM -> PyMC) map into, so estimates are directly
comparable to truth.json and to each other (PLAN Part 4).

Conventions (identical to synth.py's truth):
  * term effects sum to zero (unweighted over terms),
  * dept effects sum to zero (unweighted over depts),
  * course effects sum to zero within each dept (unweighted),
  * mu absorbs the folded means.

Uncertainty is carried as DRAWS in every path:
  * Bayesian: posterior draws.
  * Frequentist: draws from the fitted sampling distribution
    N(estimate, fitted covariance) — the simulation form of the
    delta-method/linear-combination SE (linear combinations of Gaussian
    draws reproduce the analytic SEs up to Monte-Carlo error).
All intervals everywhere are 90% (5th-95th percentile), stated once here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .identify import IdentReport
from .synth import course_of

INTERVAL_LEVEL = 0.90
_QLO, _QHI = 50 * (1 - INTERVAL_LEVEL), 100 - 50 * (1 - INTERVAL_LEVEL)


def standardize(
    e_full: np.ndarray,           # (C,) or (S, C): easiness incl. dept part, arbitrary location
    term_raw: np.ndarray,         # (T,) or (S, T): term effects, arbitrary location
    intercept: np.ndarray,        # scalar or (S,)
    courses: list[str],
    course_dept: dict[str, str],
) -> dict[str, np.ndarray]:
    """Map raw (reference-coded / unconstrained) effects into the sum-to-zero
    parameterization.  Works vectorized over a leading draws axis."""
    e_full = np.atleast_2d(e_full)          # (S, C)
    term_raw = np.atleast_2d(term_raw)      # (S, T)
    intercept = np.atleast_1d(intercept)    # (S,)
    depts = sorted({course_dept[c] for c in courses})
    dept_idx = {d: [i for i, c in enumerate(courses) if course_dept[c] == d] for d in depts}

    dept_raw = np.stack([e_full[:, idx].mean(axis=1) for idx in (dept_idx[d] for d in depts)], axis=1)
    grand = dept_raw.mean(axis=1)                     # (S,)
    dept_eff = dept_raw - grand[:, None]              # (S, D) sum-to-zero
    course_eff = e_full.copy()
    for j, d in enumerate(depts):
        course_eff[:, dept_idx[d]] -= dept_raw[:, [j]]
    term_eff = term_raw - term_raw.mean(axis=1, keepdims=True)
    mu = intercept + grand + term_raw.mean(axis=1)
    return {
        "depts": depts,
        "mu": mu,                    # (S,)
        "dept_eff": dept_eff,        # (S, D)
        "course_eff": course_eff,    # (S, C) sum-to-zero within dept
        "term_eff": term_eff,        # (S, T)
        "easiness": dept_eff[:, [depts.index(course_dept[c]) for c in courses]] + course_eff,
    }


@dataclass
class FitResult:
    method: str                       # "ols" | "mixed" | "bayes"
    courses: list[str]
    depts: list[str]
    terms: list[str]
    course_dept: dict[str, str]
    mu: float
    sigma: float                      # residual per-student SD estimate
    dept_effects: dict[str, float]
    course_effects: dict[str, float]  # sum-to-zero within dept
    term_effects: dict[str, float]
    course_eff_draws: np.ndarray      # (S, C)
    difficulty_draws: np.ndarray      # (S, C), D_c = -(dept_eff + course_eff)
    term_eff_draws: np.ndarray        # (S, T)
    enroll_weight: dict[str, float]   # enrollment share per course (sums to 1)
    ident_report: IdentReport
    forced: bool = False
    extras: dict = field(default_factory=dict)

    @property
    def difficulty(self) -> dict[str, float]:
        d = {
            c: -(self.dept_effects[self.course_dept[c]] + self.course_effects[c])
            for c in self.courses
        }
        return d

    def course_eff_ci(self) -> dict[str, tuple[float, float]]:
        lo = np.percentile(self.course_eff_draws, _QLO, axis=0)
        hi = np.percentile(self.course_eff_draws, _QHI, axis=0)
        return {c: (float(a), float(b)) for c, a, b in zip(self.courses, lo, hi)}

    def difficulty_ci(self) -> dict[str, tuple[float, float]]:
        lo = np.percentile(self.difficulty_draws, _QLO, axis=0)
        hi = np.percentile(self.difficulty_draws, _QHI, axis=0)
        return {c: (float(a), float(b)) for c, a, b in zip(self.courses, lo, hi)}

    def difficulty_table(self) -> pd.DataFrame:
        """League table: difficulty (campus scale) with 90% intervals.
        Cross-department rows carry the PLAN Part 3 caveat via the `caveat`
        column; within-department contrasts are the headline numbers."""
        ci = self.difficulty_ci()
        diff = self.difficulty
        rows = [
            {
                "course": c,
                "dept": self.course_dept[c],
                "difficulty": diff[c],
                "lo90": ci[c][0],
                "hi90": ci[c][1],
                "enroll_share": self.enroll_weight[c],
            }
            for c in self.courses
        ]
        df = pd.DataFrame(rows).sort_values("difficulty", ascending=False).reset_index(drop=True)
        df["campus_rank"] = np.arange(1, len(df) + 1)
        return df


def enrollment_weights(df: pd.DataFrame) -> dict[str, float]:
    course = course_of(df)
    tot = df.groupby(course)["n_gpa"].sum()
    return (tot / tot.sum()).to_dict()


def course_dept_map(df: pd.DataFrame) -> dict[str, str]:
    course = course_of(df)
    if "dept" in df.columns:
        return dict(zip(course, df["dept"].astype(str)))
    return {c: c.split()[0] for c in course.unique()}
