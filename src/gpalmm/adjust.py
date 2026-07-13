"""Difficulty tables + adjusted GPA with intervals (PLAN Part 4, O4).

Adjusted GPA of a portfolio {(c_i, g_i)}:

    adj = mean_i ( g_i + (D_{c_i} - Dbar) )

where D_c is campus difficulty and Dbar the enrollment-weighted campus mean
difficulty.  Linear in the parameters, so O4's calibration / location
invariance / monotonicity properties are theorems of the formula; the tests
verify the implementation matches the formula.

Intervals: the adjustment term is evaluated per draw (posterior draws for the
Bayesian fit; fitted-covariance draws — the simulation form of the
delta-method SE — for the frequentist fits) and the 5th/95th percentiles are
taken.  There is NO interval-free output path (O4d).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .identify import IdentificationError
from .results import FitResult, _QHI, _QLO
from .synth import course_of


@dataclass(frozen=True)
class AdjustedGPA:
    value: float
    lo90: float
    hi90: float
    raw: float
    level: float = 0.90

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.lo90:.3f}, {self.hi90:.3f}] (raw {self.raw:.3f})"


@dataclass
class DifficultyModel:
    """Campus difficulty per course, point + draws, with enrollment weights."""

    courses: list[str]
    course_dept: dict[str, str]
    difficulty: dict[str, float]
    draws: np.ndarray                # (S, C); a single row for exact/true params
    enroll_weight: dict[str, float]
    identified: bool
    forced: bool = False
    source: str = "fit"

    @classmethod
    def from_fit(cls, fit: FitResult) -> "DifficultyModel":
        return cls(
            courses=list(fit.courses),
            course_dept=dict(fit.course_dept),
            difficulty=dict(fit.difficulty),
            draws=fit.difficulty_draws,
            enroll_weight=dict(fit.enroll_weight),
            identified=fit.ident_report.identified,
            forced=fit.forced,
            source=f"fit:{fit.method}",
        )

    @classmethod
    def from_truth(cls, truth: dict, sections: pd.DataFrame) -> "DifficultyModel":
        courses = sorted(truth["course_effects"])
        diff = {
            c: -(truth["dept_effects"][truth["course_dept"][c]] + truth["course_effects"][c])
            for c in courses
        }
        course = course_of(sections)
        tot = sections.groupby(course)["n_gpa"].sum()
        w = (tot / tot.sum()).to_dict()
        draws = np.array([[diff[c] for c in courses]])   # one exact draw -> 0-width interval
        return cls(
            courses=courses,
            course_dept=dict(truth["course_dept"]),
            difficulty=diff,
            draws=draws,
            enroll_weight=w,
            identified=True,
            source="truth",
        )

    @property
    def dbar(self) -> float:
        return float(sum(self.enroll_weight[c] * self.difficulty[c] for c in self.courses))

    def _dbar_draws(self) -> np.ndarray:
        w = np.array([self.enroll_weight[c] for c in self.courses])
        return self.draws @ w

    def shifted(self, delta: float) -> "DifficultyModel":
        """Global grade inflation: every course's easiness += delta, i.e.
        every difficulty -= delta (O4b location-invariance probe)."""
        return DifficultyModel(
            courses=list(self.courses),
            course_dept=dict(self.course_dept),
            difficulty={c: d - delta for c, d in self.difficulty.items()},
            draws=self.draws - delta,
            enroll_weight=dict(self.enroll_weight),
            identified=self.identified,
            forced=self.forced,
            source=self.source + f"+shift({delta})",
        )


def adjusted_gpa(
    portfolio: list[tuple[str, float]],
    dm: DifficultyModel,
    force: bool = False,
) -> AdjustedGPA:
    """Adjusted GPA with a 90% interval.  Refuses on unidentified fits (O3d)."""
    if not dm.identified and not (force or dm.forced):
        raise IdentificationError(
            "refusing to adjust: insufficient overlap to separate difficulty from cohort"
        )
    if not portfolio:
        raise ValueError("empty portfolio")
    unknown = [c for c, _ in portfolio if c not in dm.difficulty]
    if unknown:
        raise KeyError(f"courses not in difficulty model: {unknown}")

    grades = np.array([g for _, g in portfolio], float)
    raw = float(grades.mean())
    idx = [dm.courses.index(c) for c, _ in portfolio]
    dbar_pt = dm.dbar
    value = float(np.mean(grades + np.array([dm.difficulty[c] for c, _ in portfolio]) - dbar_pt))

    d_draws = dm.draws[:, idx]                     # (S, k)
    adj_draws = (grades[None, :] + d_draws - dm._dbar_draws()[:, None]).mean(axis=1)
    lo, hi = np.percentile(adj_draws, [_QLO, _QHI])
    return AdjustedGPA(value=value, lo90=float(min(lo, value)), hi90=float(max(hi, value)), raw=raw)


def difficulty_league_table(fit: FitResult, min_enroll_share: float = 0.0) -> pd.DataFrame:
    """League table with intervals; cross-department comparison caveat is the
    caller's to render (PLAN Part 3) — cli.render_report includes it verbatim."""
    if not fit.ident_report.identified and not fit.forced:
        raise IdentificationError(
            "refusing to tabulate: insufficient overlap to separate difficulty from cohort"
        )
    tab = fit.difficulty_table()
    return tab[tab["enroll_share"] >= min_enroll_share].reset_index(drop=True)
