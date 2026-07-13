"""Identification checker (PLAN Part 4, O3).

`check_identification(df) -> IdentReport` inspects the data BEFORE any fit:

1. Rank check: build the constrained dummy design matrix X in the same coding
   the fitters use (intercept + course dummies (reference coding, one dropped)
   + term dummies (reference coding, one dropped)) and test
   `matrix_rank(X) == X.shape[1]`.  Rank deficiency <=> multiple parameter
   vectors produce identical fitted means <=> "hard course" and "weak cohort"
   cannot be separated.
2. Connectivity diagnostic: connected components of the bipartite course-term
   graph.  More than one component <=> course-vs-term contrasts ACROSS
   components are not identified; the report lists the components.
3. Warnings (identified but fragile): courses observed in only one term,
   terms containing only one course.

The fitters and `adjusted_gpa` consult this report and refuse per O3(d).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .synth import course_of


class IdentificationError(RuntimeError):
    """Raised when a fit or adjustment is requested on unidentified data."""


@dataclass
class IdentReport:
    identified: bool                      # everything below OK
    blocks: dict[str, bool]               # per-parameter-block verdicts
    rank: int
    n_cols: int
    aliased_columns: list[str]
    n_components: int
    components: list[dict[str, list[str]]]   # [{"courses": [...], "terms": [...]}, ...]
    warnings: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"identified: {self.identified}",
            f"design-matrix rank: {self.rank}/{self.n_cols}",
            f"course-term components: {self.n_components}",
        ]
        for name, ok in self.blocks.items():
            lines.append(f"  block {name}: {'identified' if ok else 'NOT identified'}")
        lines += [f"  ! {m}" for m in self.messages]
        lines += [f"  warn: {w}" for w in self.warnings]
        return "\n".join(lines)


def build_design(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Constrained dummy design matrix: intercept + C(course) + C(term),
    reference coding (first level of each block dropped).

    Department dummies are intentionally NOT separate columns: each course
    belongs to exactly one department, so dept indicators are exact linear
    combinations of course indicators (structural aliasing).  Department
    effects are recovered afterwards as within-dept means of course easiness
    (PLAN Part 4).  This is the same coding the OLS fitter uses.
    """
    course = course_of(df)
    course_levels = sorted(course.unique())
    term_levels = sorted(df["term"].astype(str).unique())
    cols: list[np.ndarray] = [np.ones(len(df))]
    names: list[str] = ["intercept"]
    for lev in course_levels[1:]:
        cols.append((course == lev).to_numpy(float))
        names.append(f"course[{lev}]")
    for lev in term_levels[1:]:
        cols.append((df["term"].astype(str) == lev).to_numpy(float))
        names.append(f"term[{lev}]")
    return np.column_stack(cols), names


def _aliased_columns(X: np.ndarray, names: list[str], tol: float = 1e-8) -> list[str]:
    """Columns involved in the null space of X (i.e. in an aliasing relation)."""
    _, s, vt = np.linalg.svd(X, full_matrices=True)
    null_mask = np.zeros(X.shape[1], dtype=bool)
    n_null = X.shape[1] - int((s > tol * s.max()).sum())
    if n_null > 0:
        null_vecs = vt[-n_null:]           # rows spanning the null space
        null_mask = (np.abs(null_vecs) > 1e-6).any(axis=0)
    return [n for n, m in zip(names, null_mask) if m]


def _course_term_components(df: pd.DataFrame) -> list[dict[str, list[str]]]:
    course = course_of(df)
    course_levels = sorted(course.unique())
    term_levels = sorted(df["term"].astype(str).unique())
    ci = {c: i for i, c in enumerate(course_levels)}
    ti = {t: i + len(course_levels) for i, t in enumerate(term_levels)}
    n = len(course_levels) + len(term_levels)
    rows = [ci[c] for c in course] + [ti[t] for t in df["term"].astype(str)]
    cols = [ti[t] for t in df["term"].astype(str)] + [ci[c] for c in course]
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=False)
    comps = []
    for k in range(n_comp):
        comps.append(
            {
                "courses": [c for c in course_levels if labels[ci[c]] == k],
                "terms": [t for t in term_levels if labels[ti[t]] == k],
            }
        )
    return comps


def check_identification(df: pd.DataFrame) -> IdentReport:
    """Inspect a canonical-schema section table for identifiability (O3)."""
    X, names = build_design(df)
    rank = int(np.linalg.matrix_rank(X))
    full_rank = rank == X.shape[1]
    aliased = [] if full_rank else _aliased_columns(X, names)

    comps = _course_term_components(df)
    connected = len(comps) == 1

    messages = []
    if not full_rank:
        messages.append(
            "design matrix is rank-deficient: columns "
            + ", ".join(aliased)
            + " are aliased — 'hard course' and 'weak cohort' cannot be separated"
        )
    if not connected:
        for k, comp in enumerate(comps):
            messages.append(
                f"course-term component {k}: courses={comp['courses']} terms={comp['terms']}"
            )
        messages.append(
            "more than one course-term component: course-vs-term contrasts across "
            "components are not identified"
        )

    warnings = []
    course = course_of(df)
    terms_per_course = df.assign(course=course).groupby("course")["term"].nunique()
    for c, k in terms_per_course.items():
        if k == 1:
            warnings.append(f"course {c} observed in only one term (identified but fragile)")
    courses_per_term = df.assign(course=course).groupby("term")["course"].nunique()
    for t, k in courses_per_term.items():
        if k == 1:
            warnings.append(f"term {t} contains only one course (identified but fragile)")

    blocks = {
        "course_vs_term": full_rank and connected,
        "course_within_dept": full_rank,
        "term": full_rank and connected,
    }
    return IdentReport(
        identified=all(blocks.values()),
        blocks=blocks,
        rank=rank,
        n_cols=X.shape[1],
        aliased_columns=aliased,
        n_components=len(comps),
        components=comps,
        warnings=warnings,
        messages=messages,
    )


def require_identified(df: pd.DataFrame, force: bool = False) -> IdentReport:
    """Single enforcement code path (CLAUDE.md invariant): every fit and every
    adjusted-GPA computation calls this before touching the data."""
    report = check_identification(df)
    if not report.identified and not force:
        raise IdentificationError(
            "refusing to fit/adjust: insufficient overlap to separate difficulty "
            "from cohort.\n" + report.summary()
        )
    return report
