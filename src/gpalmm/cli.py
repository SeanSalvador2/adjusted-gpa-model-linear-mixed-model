"""CLI: `gpalmm fit`, `gpalmm adjust`, `gpalmm report` (PLAN Part 4/6 step 8).

All commands are deterministic given the seed; identification-failed queries
render as a refusal ("insufficient overlap to separate difficulty from
cohort") — never a bare point estimate.  `force=True` never appears in these
code paths (CLAUDE.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .adjust import DifficultyModel, adjusted_gpa, difficulty_league_table
from .identify import IdentificationError, check_identification
from .models.bayes import QUICK_SAMPLER, fit_bayes
from .models.mixed import fit_mixed
from .models.ols import fit_ols
from .results import FitResult
from .synth import load_fixture

CROSS_DEPT_CAVEAT = (
    "Cross-department rows assume departments enroll comparable students; "
    "with aggregate data, department-level difficulty and department-level "
    "student strength are NOT separable (PLAN Part 3). Within-department "
    "contrasts are the headline numbers."
)

REFUSAL_TEXT = "insufficient overlap to separate difficulty from cohort"


def fit_dataset(df: pd.DataFrame, method: str = "mixed", seed: int = 20260708,
                quick: bool = False) -> FitResult:
    if method == "ols":
        return fit_ols(df, seed=seed)
    if method == "mixed":
        return fit_mixed(df, seed=seed)
    if method == "bayes":
        return fit_bayes(df, seed=seed, sampler=QUICK_SAMPLER if quick else None)
    raise ValueError(f"unknown method {method!r}")


def summary_frame(fit: FitResult) -> pd.DataFrame:
    """Deterministic summary table used by O5's bitwise check."""
    ci = fit.difficulty_ci()
    ce = fit.course_eff_ci()
    rows = []
    for c in fit.courses:
        rows.append(
            {
                "course": c,
                "dept": fit.course_dept[c],
                "course_effect": fit.course_effects[c],
                "course_eff_lo90": ce[c][0],
                "course_eff_hi90": ce[c][1],
                "difficulty": fit.difficulty[c],
                "difficulty_lo90": ci[c][0],
                "difficulty_hi90": ci[c][1],
                "enroll_share": fit.enroll_weight[c],
            }
        )
    return pd.DataFrame(rows)


def write_summary_csv(fit: FitResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary_frame(fit).to_csv(path, index=False, float_format="%.12g")
    return path


def render_report(fixture_dir: str | Path, out_dir: str | Path,
                  method: str = "mixed", seed: int = 20260708) -> Path:
    """Markdown difficulty league table (+ per-fit summary CSV).  Refuses
    unidentified fixtures with the mandated wording."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, _ = load_fixture(fixture_dir)
    name = Path(fixture_dir).name
    md = out / f"difficulty-{name}.md"
    rep = check_identification(df)
    if not rep.identified:
        md.write_text(
            f"# Difficulty report: {name}\n\n"
            f"**REFUSED — {REFUSAL_TEXT}.**\n\n"
            "No difficulty estimates or adjusted GPAs are emitted for this "
            "dataset.\n\n```\n" + rep.summary() + "\n```\n"
        )
        return md
    fit = fit_dataset(df, method=method, seed=seed)
    tab = difficulty_league_table(fit)
    write_summary_csv(fit, out / f"summary-{name}-{method}.csv")
    lines = [
        f"# Difficulty report: {name} ({method} fit)",
        "",
        f"> {CROSS_DEPT_CAVEAT}",
        "",
        "| rank | course | dept | difficulty | 90% interval | enroll share |",
        "|---:|---|---|---:|---|---:|",
    ]
    for _, r in tab.iterrows():
        lines.append(
            f"| {int(r.campus_rank)} | {r.course} | {r.dept} | {r.difficulty:+.3f} "
            f"| [{r.lo90:+.3f}, {r.hi90:+.3f}] | {r.enroll_share:.3f} |"
        )
    md.write_text("\n".join(lines) + "\n")
    return md


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gpalmm")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fit", help="fit a fixture and write a summary CSV")
    pf.add_argument("fixture")
    pf.add_argument("--method", default="mixed", choices=["ols", "mixed", "bayes"])
    pf.add_argument("--seed", type=int, default=20260708)
    pf.add_argument("--out", default="reports")

    pa = sub.add_parser("adjust", help="adjusted GPA for a portfolio JSON")
    pa.add_argument("fixture")
    pa.add_argument("portfolio", help='JSON: [["CHEM 101", 3.3], ...]')
    pa.add_argument("--method", default="mixed", choices=["ols", "mixed", "bayes"])
    pa.add_argument("--seed", type=int, default=20260708)

    pr = sub.add_parser("report", help="markdown difficulty league table")
    pr.add_argument("fixture")
    pr.add_argument("--method", default="mixed", choices=["ols", "mixed", "bayes"])
    pr.add_argument("--seed", type=int, default=20260708)
    pr.add_argument("--out", default="reports")

    a = p.parse_args(argv)
    try:
        if a.cmd == "fit":
            df, _ = load_fixture(a.fixture)
            fit = fit_dataset(df, a.method, a.seed)
            path = write_summary_csv(fit, Path(a.out) / f"summary-{Path(a.fixture).name}-{a.method}.csv")
            print(f"wrote {path}")
        elif a.cmd == "adjust":
            df, _ = load_fixture(a.fixture)
            fit = fit_dataset(df, a.method, a.seed)
            dm = DifficultyModel.from_fit(fit)
            out = adjusted_gpa([(c, float(g)) for c, g in json.loads(a.portfolio)], dm)
            print(out)
        elif a.cmd == "report":
            path = render_report(a.fixture, a.out, a.method, a.seed)
            print(f"wrote {path}")
    except IdentificationError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
