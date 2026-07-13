"""UIUC grade-disclosure CSV -> canonical parquet (PLAN Part 3; desktop-gated).

Source: github.com/wadefagen/datasets -> gpa/uiuc-gpa-dataset.csv
(FOIA-sourced mirror; the university registrar hosts are blocked from the
cloud box, the GitHub mirror may be reachable — try once, then document).

Rules (PLAN Part 3):
- per-section mean GPA from letter-grade counts, standard 4.0 map with UIUC
  +/- convention (A+ = 4.0, A = 4.0, A- = 3.67, B+ = 3.33, ...);
- W and other non-GPA categories excluded from the mean, retained as columns;
- canonical schema (term, subject, course_number, section_id, n_gpa, mean_gpa),
  validated by a hand-rolled checker;
- source URL, retrieval date, SHA256 recorded in data/raw/MANIFEST.json;
- COVID terms (Spring 2020 - Spring 2021) flagged boolean.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

UIUC_URL = (
    "https://raw.githubusercontent.com/wadefagen/datasets/master/gpa/uiuc-gpa-dataset.csv"
)

# UIUC 4.0 grade-point map (+/- at 0.33/0.34 steps, A+ capped at 4.0)
GRADE_POINTS = {
    "A+": 4.00, "A": 4.00, "A-": 3.67,
    "B+": 3.33, "B": 3.00, "B-": 2.67,
    "C+": 2.33, "C": 2.00, "C-": 1.67,
    "D+": 1.33, "D": 1.00, "D-": 0.67,
    "F": 0.00,
}
NON_GPA = ["W"]

COVID_TERMS = {("2020", "Spring"), ("2020", "Summer"), ("2020", "Fall"),
               ("2021", "Spring")}


def fetch_uiuc(dest: str | Path, timeout: int = 60) -> Path:
    """One-shot fetch of the GitHub mirror.  Failure is an expected state in
    the cloud box, not an error (PLAN Part 5) — callers document and move on."""
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(UIUC_URL, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)
    manifest = {
        "source_url": UIUC_URL,
        "retrieval_date": date.today().isoformat(),
        "sha256": hashlib.sha256(r.content).hexdigest(),
        "bytes": len(r.content),
    }
    (dest.parent / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return dest


def validate_canonical(df: pd.DataFrame) -> None:
    """Hand-rolled schema checker (no schema library, PLAN Part 3)."""
    required = ["term", "subject", "course_number", "section_id", "n_gpa", "mean_gpa"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"canonical schema violation: missing columns {missing}")
    if df["n_gpa"].isna().any() or (df["n_gpa"] <= 0).any():
        raise ValueError("n_gpa must be positive")
    if df["mean_gpa"].isna().any():
        raise ValueError("mean_gpa contains NaN")
    if ((df["mean_gpa"] < 0) | (df["mean_gpa"] > 4.0 + 1e-9)).any():
        raise ValueError("mean_gpa outside [0, 4]")
    if df["section_id"].duplicated().any():
        raise ValueError("duplicate section_id")


def ingest_uiuc(raw_csv: str | Path, out_parquet: str | Path | None = None) -> pd.DataFrame:
    raw = pd.read_csv(raw_csv)
    grade_cols = [g for g in GRADE_POINTS if g in raw.columns]
    counts = raw[grade_cols].fillna(0).to_numpy(float)
    points = np.array([GRADE_POINTS[g] for g in grade_cols])
    n_gpa = counts.sum(axis=1)
    with np.errstate(invalid="ignore"):
        mean_gpa = (counts @ points) / n_gpa

    df = pd.DataFrame(
        {
            "term": raw["YearTerm"].astype(str),
            "subject": raw["Subject"].astype(str),
            "course_number": raw["Number"].astype(str),
            "n_gpa": n_gpa.astype(int),
            "mean_gpa": mean_gpa,
            "w_count": raw["W"].fillna(0).astype(int) if "W" in raw.columns else 0,
            "year": raw["Year"].astype(str),
            "term_name": raw["Term"].astype(str),
            "instructor": raw.get("Primary Instructor", pd.Series([""] * len(raw))).astype(str),
        }
    )
    df = df[df["n_gpa"] > 0].reset_index(drop=True)
    df["section_id"] = (
        df["subject"] + df["course_number"] + "-" + df["term"] + "-" + df.groupby(
            ["subject", "course_number", "term"]
        ).cumcount().astype(str)
    )
    df["covid_term"] = [
        (y, t) in COVID_TERMS for y, t in zip(df["year"], df["term_name"])
    ]
    df["dept"] = df["subject"]
    validate_canonical(df)
    if out_parquet is not None:
        out = Path(out_parquet)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
    return df


def analysis_slice(
    df: pd.DataFrame,
    subjects: list[str] | None = None,
    min_course_grades: int = 100,
    include_covid: bool = False,
    aggregate_to_course_term: bool = True,
) -> pd.DataFrame:
    """The documented real-data analysis slice (RESULTS.md records choices):
    optionally restrict to subjects, drop COVID terms by default, drop courses
    with < min_course_grades total enrolled grades, and aggregate sections to
    course-term rows (enrollment-weighted mean; the model is on means, so this
    is lossless for the likelihood up to the shared-term noise)."""
    out = df.copy()
    if subjects is not None:
        out = out[out["subject"].isin(subjects)]
    if not include_covid:
        out = out[~out["covid_term"]]
    course = out["subject"] + " " + out["course_number"]
    tot = out.groupby(course)["n_gpa"].transform("sum")
    out = out[tot >= min_course_grades]
    if aggregate_to_course_term:
        course = out["subject"] + " " + out["course_number"]
        g = out.assign(course=course, wsum=out["mean_gpa"] * out["n_gpa"]).groupby(
            ["course", "term", "subject", "course_number", "dept"], as_index=False
        ).agg(n_gpa=("n_gpa", "sum"), wsum=("wsum", "sum"))
        g["mean_gpa"] = g["wsum"] / g["n_gpa"]
        g["section_id"] = g["course"].str.replace(" ", "") + "-" + g["term"]
        out = g.drop(columns=["wsum", "course"])
    validate_canonical(out)
    return out.reset_index(drop=True)
