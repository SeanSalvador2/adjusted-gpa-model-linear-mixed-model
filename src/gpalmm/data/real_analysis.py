"""Real-data (UIUC) analysis: one function that fits the documented analysis
slice with both estimators, writes reports/real_metrics.json plus the raw
inputs for the real-data figure, and returns the fits.

Called by tests/test_real_anchors.py (O6b) — the oracle run itself produces
the recorded artifacts — and by scripts/run_real.py for standalone use.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.bayes import fit_bayes
from ..models.mixed import fit_mixed
from ..results import FitResult
from .ingest import analysis_slice

ROOT = Path(__file__).resolve().parents[3]
PARQUET = ROOT / "data" / "processed" / "uiuc.parquet"
ANCHORS = ["CHEM 232", "MATH 447"]  # anchors may be added, never removed

# 2000 posterior draws: enough for the O6b probability criterion; the full
# oracle convergence bar (O2) applies to the synthetic fixture fits.
REAL_SAMPLER = dict(draws=500, tune=1000, chains=4, cores=2, target_accept=0.9)


def anchor_stats(fit: FitResult, course: str) -> dict:
    d = fit.difficulty
    ranked = sorted(d, key=d.get, reverse=True)
    out = {
        "difficulty": d[course],
        "campus_rank": ranked.index(course) + 1,
        "n_courses": len(ranked),
        "top25_cutoff": int(np.ceil(0.25 * len(ranked))),
    }
    dept = fit.course_dept[course]
    cols = [i for i, c in enumerate(fit.courses) if fit.course_dept[c] == dept]
    j = fit.courses.index(course)
    D = fit.difficulty_draws
    out["dept"] = dept
    out["dept_median_difficulty"] = float(np.median([d[c] for c in fit.courses if fit.course_dept[c] == dept]))
    out["p_above_dept_median"] = float(np.mean(D[:, j] > np.median(D[:, cols], axis=1)))
    ci = fit.difficulty_ci()[course]
    out["lo90"], out["hi90"] = ci
    return out


def run_real_analysis(parquet: Path = PARQUET, min_course_grades: int = 100) -> tuple[FitResult, FitResult]:
    df = pd.read_parquet(parquet)
    sl = analysis_slice(df, min_course_grades=min_course_grades)

    mixed = fit_mixed(sl)
    bayes = fit_bayes(sl, sampler=REAL_SAMPLER)

    metrics = {
        "slice": {
            "rows_course_term": int(len(sl)),
            "n_courses": int(len(mixed.courses)),
            "n_terms": int(sl["term"].nunique()),
            "min_course_grades": min_course_grades,
            "covid_terms_included": False,
            "identified": bool(mixed.ident_report.identified),
            "design_rank": mixed.ident_report.rank,
            "design_cols": mixed.ident_report.n_cols,
        },
        "mixed": {
            "tau_course": mixed.extras["tau_course"],
            "sigma": mixed.sigma,
            "anchors": {a: anchor_stats(mixed, a) for a in ANCHORS if a in mixed.courses},
        },
        "bayes": {
            "sigma": bayes.sigma,
            "divergences": bayes.extras["divergences"],
            "rhat_max": bayes.extras["rhat_max"],
            "ess_min": bayes.extras["ess_min"],
            "sampler": {k: v for k, v in bayes.extras["sampler"].items()},
            "anchors": {a: anchor_stats(bayes, a) for a in ANCHORS if a in bayes.courses},
        },
    }
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "real_metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True))

    # compact figure inputs: bayes difficulty table (point + CI) for all courses
    tab = bayes.difficulty_table()
    tab.to_csv(reports / "uiuc-difficulty-bayes.csv", index=False, float_format="%.6g")
    return mixed, bayes
