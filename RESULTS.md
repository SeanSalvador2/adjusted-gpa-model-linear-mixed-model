# RESULTS — raw-numbers ledger

All synthetic numbers below are produced by `make test` (oracle) and
`scripts/run_experiments.py` (which writes `reports/metrics.json` and the
figures). Fixed seeds throughout; O5 asserts bitwise reproducibility.

Environment: CPU-only, 4 cores (OMP_NUM_THREADS=2), Python 3.11.15,
statsmodels 0.14.6, PyMC 5.28.5, arviz 0.23.4.

## Oracle verdicts

| Check | Command | Verdict |
|---|---|---|
| O1 frequentist recovery | `make test` (`tests/test_recovery_freq.py`) | **PASS** |
| O2 Bayesian recovery + agreement | `make test` (`tests/test_recovery_bayes.py`) | **PASS** |
| O3 identification flag + refusal | `make test` (`tests/test_identification.py`) | **PASS** |
| O4 adjusted-GPA calibration | `make test` (`tests/test_adjusted_gpa.py`) | **PASS** |
| O5 determinism + budget | `make test` (`tests/test_repro.py`) | **PASS** |
| O6a planted hard courses | `make test` (`tests/test_planted_hard.py`) | **PASS** |
| Step-0/1 gates (generator, OLS) | `make test` (`tests/test_synth.py`, `tests/test_ols.py`) | **PASS** |
| Full synthetic suite | `make test` | **36 passed, 2 deselected, 242 s** |
| O6b real-data anchors | `make test-real` | see "Real data" below |

## O1 — synthetic recovery, frequentist MixedLM (floors in parentheses)

- Spearman(true, estimated course effect): **0.9947** (>= 0.90)
- 90% CI coverage of true course effects: **28/30 = 93.3%** (>= 85%)
- Spearman(true, estimated term effect): **1.000** (>= 0.80)
- Residual SD: sigma_hat **0.6106** vs truth 0.60 -> rel. err. **1.8%** (<= 25%)
- tau_course_hat = 0.2924 (REML, converged; boundary fallback not triggered)

## O2 — synthetic recovery, Bayesian PyMC (same fixture, same model)

- 90% credible-interval coverage: **28/30 = 93.3%** (>= 85%)
- Spearman(true, posterior-mean course effect): **0.9947** (>= 0.90)
- max R-hat over course effects: **1.0065** (<= 1.01)
- min ESS (bulk & tail) over course effects: **1080** (>= 400)
- divergences: **0** (== 0)
- Agreement Spearman(posterior means, MixedLM BLUPs): **1.000** (>= 0.95)
- sigma_hat 0.6151 vs truth 0.60 (rel. err. 2.5%)
- Sampler: NUTS, 4 chains x (1000 tune + 1000 draws), target_accept 0.92, seed 20260708

## O3 — identification flag and refusal

- Confounded 2x2 fixture: design rank **2 / 3 columns**; aliased columns named:
  `course[PHYS 102]`, `term[T2]`; course-term components: **2**
  (`{PHYS 101, T1}`, `{PHYS 102, T2}`) -> `identified == False`.
- Connected fixture: rank 35/35, 1 component -> `identified == True`.
- Verdict is derived (O3c): adding one bridging section flips rank to full and
  verdict to identified (asserted in test).
- Refusal (O3d): `fit_ols`, `fit_mixed`, `fit_bayes`, `adjusted_gpa` all raise
  `IdentificationError` on the 2x2 unless `force=True`.
- Forced-fit backstop: 90% interval width on confounded contrast **1.162**
  grade points vs median identified contrast width **0.1045**
  -> ratio **11.12x** (floor 3x).

## O4 — adjusted-GPA calibration

- (a) near-average-difficulty portfolio: |adj - raw| <= 0.05 (truth and fitted);
  exact-average artificial course: |adj - raw| < 1e-9.
- (b) location invariance under +0.3 global easiness shift: contrast change
  **5.6e-17**, portfolio-difference change **0.0** (<= 0.05); end-to-end refit
  on inflated data: contrasts within 0.05.
- (c) monotonicity: harder-course swaps never decrease adjusted GPA (all
  adjacent pairs, truth and fitted).
- (d) no interval-free path: every output is `AdjustedGPA(value, lo90, hi90)`.
- Example (fitted, connected fixture): raw 3.350 -> adjusted **3.058 [2.988, 3.129]**.

## O5 — determinism & compute budget

- Frequentist summary CSVs: byte-identical across runs (mixed and OLS).
- PyMC summary CSVs: byte-identical across runs (fixed seed, pinned
  chains/draws, quick sampler 2x300).
- `make report`: byte-identical markdown across runs; confounded fixture
  renders the refusal ("insufficient overlap to separate difficulty from
  cohort"), no table.
- O1 + O2 fit wall time: **~0.1 s + ~69 s = ~70 s** (< 600 s).
- Full `make test`: **242 s** (< 600 s budget for the suite).

## O6a — planted known-hard courses (32-course fixture, top decile planted)

| Course | true difficulty | campus rank (mixed) | campus rank (Bayes) | P(D > dept median) |
|---|---:|---:|---:|---:|
| CHEM 232 | +1.036 | **1**/32 | **1**/32 | **1.00** |
| MATH 447 | +0.854 | **2**/32 | **2**/32 | **1.00** |

Floors: rank within top 25% (<= 8/32); posterior probability >= 0.90.

## Real data (UIUC; gated step, source reachable)

- Fetch: GitHub mirror HTTP 200; 8,563,298 bytes; SHA256 + retrieval date in
  `data/raw/MANIFEST.json`. Ingested 79,918 section rows, 5,031 courses,
  58 terms -> `data/processed/uiuc.parquet` (gitignored).
- Analysis slice (documented in `src/gpalmm/data/real_analysis.py`): COVID
  terms excluded, courses with >= 100 GPA-bearing grades, sections aggregated
  to course-term rows: **37,851 rows, 3,267 courses, 54 terms**.
- Identification on slice: rank **3,320/3,320**, **1** course-term component
  -> identified.
- COVID sensitivity (mixed fit, with vs without pandemic terms): difficulty
  Spearman **0.9967**, mean |change| **0.012**, max **0.273** grade points
  (`reports/covid_sensitivity.json`).

### O6b anchor ledger (`make test-real`: 1 passed, 1 FAILED, 504 s)

| Anchor | difficulty | 90% CrI | campus rank | top-25% cutoff | dept median D | P(D > dept med) | floors | verdict |
|---|---:|---|---:|---:|---:|---:|---|---|
| CHEM 232 | +0.786 | [0.758, 0.814] | 24/3267 | 817 | +0.189 | 1.000 | rank <= 817; P >= 0.90 | **PASS** |
| MATH 447 | +0.267 | [0.142, 0.391] | 591/3267 | 817 | +0.393 | 0.039 | rank <= 817; P >= 0.90 | rank PASS; **P FAIL** |

- Real Bayes fit: NUTS 4 chains x (1000 tune + 500 draws), seed 20260708,
  366 s sampling; divergences 0; max R-hat 1.028; min ESS 135 (adequate for
  the decisive anchor probabilities; the <=1.01 / >=400 oracle bar is O2's,
  on the synthetic fixture).
- Frequentist/Bayes agreement on anchors: identical difficulty to 3 decimals.
- Consequence (per PLAN Part 2 O6b): anchors not all green => the real fit is
  presumed mis-specified for ranking "hardness" (selection effects; see
  REPORT.md Discussion) => **no adjusted GPAs shipped from the real fit**;
  difficulty diagnostics only (`reports/real-data-findings.md`).
- Anchor thresholds were NOT altered; the failure is recorded, not suppressed.

## Gated / not run

- UW-Madison and Texas A&M replication: **gated** (hosts blocked / out of
  scope; loaders not built - stretch item).
- Instructor random effects, ordered-logit IRT, equity mini-analysis,
  Streamlit app: **stretch items, not run** (PLAN Part 9).
