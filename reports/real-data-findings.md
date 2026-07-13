# Real-data step (PLAN Part 6, Step 7) — resolution record

Date: 2026-07-08. Source: GitHub mirror of the UIUC grade disclosures
(`raw.githubusercontent.com/wadefagen/datasets/master/gpa/uiuc-gpa-dataset.csv`),
reachable from this box (HTTP 200). SHA256, URL, retrieval date:
`data/raw/MANIFEST.json`. The registrar hosts remain blocked; nothing in
`make test` depends on network.

## What was run

- `make fetch`: 79,918 section-instructor rows -> `data/processed/uiuc.parquet`
  (gitignored).
- Analysis slice (`src/gpalmm/data/real_analysis.py`): non-COVID terms,
  courses with >= 100 GPA-bearing grades, sections aggregated to course-term:
  37,851 rows, 3,267 courses, 54 terms.
- `check_identification`: PASS (design rank 3,320/3,320; one course-term
  component). Difficulty contrasts are estimable on this slice.
- `make test-real` (O6b): **1 passed, 1 failed** (504 s).

## Anchor outcome

- **CHEM 232 (organic chemistry): PASS.** Campus difficulty +0.786
  [0.758, 0.814], rank 24 of 3,267; above the CHEM department median with
  posterior probability 1.00.
- **MATH 447 (real analysis): FAIL on criterion (ii).** Rank 591/3,267 is
  inside the top quartile (criterion (i) passes), but its difficulty +0.267
  [0.142, 0.391] sits BELOW the MATH department median (+0.393) with
  posterior probability 0.96 - the opposite of the anchor's presumption.

## Interpretation and action (per PLAN Part 2 O6b and Part 8)

The anchor presumption "notoriously hard course => harsh section grading" is
false for MATH 447 at UIUC: it is a small (786 grades in the slice window),
self-selected, proof-based course whose enrolled cohort is unusually strong -
the raw data already shows its mean GPA (3.25) above the typical MATH course.
Aggregate section data cannot see that selection (the aggregate-data ceiling
in PLAN Part 3's honest-scope note). This is a genuine limitation of the
model on real data, surfaced by the oracle exactly as designed.

Action taken, as mandated: **do not ship adjusted GPAs from the real fit.**
The real-data outputs are difficulty *diagnostics* only
(`reports/real_metrics.json`, `reports/uiuc-difficulty-bayes.csv`,
`figures/fig7_uiuc_league.png`). The anchor was NOT removed and no threshold
was loosened; `make test-real` honestly reports the failure. The synthetic
oracle (O1-O6a) is unaffected and fully green.

Follow-ups that could rescue the anchor (out of scope tonight): instructor
random effects to soak up overdispersion (real sigma-hat = 2.13 vs plausible
~0.9), level-of-course covariates, or the student-linked graded-response
model of the graduate spec, which observes selection directly.

## COVID sensitivity (PLAN Part 3)

Mixed fit with vs without Spring 2020-Spring 2021: difficulty ranking
Spearman 0.9967; mean |change| 0.012 grade points (max 0.273). CHEM 232:
0.786 -> 0.770; MATH 447: 0.267 -> 0.248. Details:
`reports/covid_sensitivity.json`.
