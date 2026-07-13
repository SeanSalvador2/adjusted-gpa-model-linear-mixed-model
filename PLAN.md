# PLAN.md — Difficulty-Adjusted GPA via a Hierarchical Linear Mixed Model (undergrad edition)

Status: specification (no code yet). This is the complete, standalone build spec.
Implementer: follow the build sequence in Part 6; every step is gated by the checks named in it.

This is the undergraduate redesign of the graduate spec at
`projects/adjusted-gpa-irt/PLAN.md`. Part 0 records what changed and why. The falsifiability
core — synthetic-truth recovery, an identification check that refuses to lie, and a
known-hard-course sanity check — is preserved intact, just on a simpler model.

---

## 0. Changes from the graduate spec (and why)

| Grad spec | This plan | Why |
|---|---|---|
| Bayesian graded-response / ordered-logit IRT on grade *counts* (NumPyro/JAX, Gauss–Hermite quadrature) | Hierarchical **linear** model on section-level **mean GPA**: OLS-with-dummies first, then `statsmodels` MixedLM, then the identical model in **PyMC** | Ordered-logit IRT + NumPyro is two or three new tools at once. Linear regression with dummy variables is intro-stats material; a mixed model is one step past it ("let the course dummies share a distribution"); PyMC hierarchical Normals are exactly the student's Bayesian Statistics course. IRT becomes stretch (Part 9) with an explicit bridge. |
| Two model branches (student-linked A / aggregate B), bridge graphs across departments, instructor leniency, equity paper, Streamlit app | ONE model on aggregate section means: `dept + course + term/cohort + noise`. Instructor leniency, equity analysis, and the app move to stretch | The scientific core (difficulty vs. cohort confounding, identification, shrinkage, honest intervals) survives in the one-model version; the rest is engineering surface area that doubles build time without teaching new statistics. |
| Three universities, network fetchers, PDF parsing, recon step 0 | Synthetic fixtures are primary; ONE real dataset (UIUC CSV) as a gated, desktop-only step | The grade-distribution hosts are blocked from the cloud box; some GitHub mirrors (e.g. `wadefagen/datasets`) may work and can be tried, but nothing in "done" depends on network. UW-Madison/TAMU replication is stretch. |
| Identification via bipartite student–course graphs and department bridge graphs | Identification via a **design-matrix rank check** plus a course–term connectivity check, taught through a hand-workable 2-course/2-cohort impossible example | Rank of a dummy design matrix is linear-algebra-from-regression the student already owns; it is also the exactly correct condition for a linear model. |
| O1–O6 oracle on the IRT posterior | O1–O6 oracle, same three pillars (recovery / identification refusal / known-hard sanity), restated for the linear model | Oracle is load-bearing and was NOT weakened: every grad-spec pillar has a direct counterpart below, and the planted-truth hard-course check is now runnable offline (the grad version needed real data). |
| No explainer requirement | **EXPLAINER.md is a required build deliverable** (Part 11) | The point of the undergrad edition is understanding you can defend; the explainer is where that is demonstrated. |

Nothing here loosens falsifiability or hides the compute/data reality.

---

## 1. Project statement

Public universities publish grade distributions per section (course, term, counts of each letter
grade) — but no student identities. A raw GPA therefore mixes two things: how well a student
performed and how leniently their courses grade. This project fits a hierarchical linear mixed
model to section-level mean GPAs:

```
mean_GPA(section s) = mu + dept(d(s)) + course(c(s)) + term(t(s)) + noise_s
```

and produces:

1. **Course difficulty estimates** (how far a course's grading sits below its department and
   campus average) with confidence intervals (frequentist fit) and credible intervals
   (Bayesian fit) — both, on the same model.
2. **Difficulty-adjusted GPAs**: what a portfolio of (course, grade) pairs would look like if
   every course graded at average difficulty, with an interval, never a bare point estimate.
3. An **identification check** that inspects the data before fitting and warns or refuses when
   the design cannot separate "this course is hard" from "this cohort was weak."

The scientific core is that last item. A course seen in only one term with one cohort is
observationally identical to a weak cohort; separation is only possible when the data has
overlap — the same cohorts appearing across courses, the same courses recurring across terms.
The model must know when it doesn't know.

Everything runs CPU-only in minutes. Synthetic data with known truth is the primary dataset;
real UIUC data is a gated final step (Part 3).

---

## 2. Correctness oracle — runnable acceptance checks (LOAD-BEARING; may NOT be weakened)

All checks are pytest tests. `make test` runs O1–O6a (synthetic, no network, CPU, < 10 min
total). `make test-real` additionally runs O6b (requires the real UIUC file; desktop-only).
Thresholds are floors/ceilings: an implementation that only passes with looser thresholds is
WRONG — fix the model, not the test.

**O1 — Synthetic recovery, frequentist** (`tests/test_recovery_freq.py`)
Simulate from the generator (Part 4, `synth.py`) with known parameters: 3 departments,
30 courses, 6 terms, 200–300 sections, connected course–term structure, fixed seed. Fit the
mixed model (Part 4, frequentist path). Assert:
- Spearman rank correlation between true and estimated course-difficulty effects ≥ 0.90.
- ≥ 85% of true course effects fall inside their 90% confidence intervals (checked across
  the 30 courses; expected ~90%, floor 85% allows sampling noise).
- Estimated term effects correlate with truth, Spearman ≥ 0.80.
- Residual SD estimate within 25% of the true noise SD.

**O2 — Synthetic recovery, Bayesian** (`tests/test_recovery_bayes.py`)
Same fixture, same model in PyMC (Part 4). Assert:
- ≥ 85% of true course effects inside their 90% posterior credible intervals.
- Spearman(true, posterior-mean course effect) ≥ 0.90.
- Convergence: max R-hat ≤ 1.01, min ESS ≥ 400 across course effects.
- Agreement: posterior means and the O1 frequentist estimates have Spearman ≥ 0.95
  (same model, same data — they must broadly agree; if not, one fit is wrong).

**O3 — Identification flag and refusal** (`tests/test_identification.py`)
The library must expose `check_identification(dataset) -> IdentReport` with a boolean
`identified` per parameter block plus human-readable diagnostics. Assert:
- (a) The committed **confounded 2×2 fixture** (course A appears only in term 1, course B only
  in term 2 — the impossible example from Part 11's explainer, `fixtures/confounded_2x2/`)
  ⇒ `identified == False` for course-vs-term separation, and the report names the aliased
  columns/components.
- (b) The connected fixture from O1 ⇒ `identified == True` for all blocks.
- (c) The rank diagnostic is real: on fixture (a), the dummy design matrix has
  `rank(X) < X.shape[1]` after the intended sum-to-zero/reference constraints; the checker's
  verdict must be derived from this rank computation (or the equivalent course–term
  connectivity test), not hard-coded.
- (d) *Behavioral backstop*: `fit()` and `adjusted_gpa()` called on fixture (a) must refuse
  (raise or return a refusal object) unless `force=True`; and if forced, the Bayesian fit's
  90% intervals on the confounded contrasts must be at least 3× wider than the same contrasts
  on the O1 fixture — the model may be forced to run, but it may not invent precision.

**O4 — Adjusted-GPA calibration** (`tests/test_adjusted_gpa.py`)
On the O1 synthetic world, using true parameters and using fitted ones:
- (a) A portfolio composed of exactly-average-difficulty courses has adjusted GPA equal to
  raw GPA within 0.05 grade points.
- (b) Adding a constant to every section's latent easiness (global grade inflation) leaves all
  difficulty *contrasts* and all adjusted-GPA *differences between portfolios* unchanged
  within 0.05 (location invariance).
- (c) Monotonicity: holding raw grades fixed, swapping one course for a strictly harder one
  never decreases adjusted GPA.
- (d) Every adjusted GPA is emitted with an interval; the API has no interval-free output path.

**O5 — Determinism & compute budget** (`tests/test_repro.py`)
Same seed ⇒ identical summary CSVs (bitwise). Full `make test` completes in < 10 minutes on
4 CPU cores (wall-clock assertion < 600 s for the combined O1+O2 fits; small fixtures, not
real-data scale). PyMC sampling uses fixed `random_seed` and a pinned number of chains/draws.

**O6 — Known-hard-course sanity**
- **O6a, planted truth (synthetic, always runs)** (`tests/test_planted_hard.py`): the
  generator plants named courses styled after notorious real ones — `CHEM 232` (organic
  chemistry) and `MATH 447` (real analysis) — with true difficulty in the top decile of the
  fixture (`fixtures/planted_hard/`). After fitting, each planted course must (i) rank in the
  top 25% of estimated campus difficulty and (ii) exceed its own department's median estimated
  difficulty with ≥ 90% posterior probability (Bayesian fit).
- **O6b, real data (marker `realdata`, desktop-gated)** (`tests/test_real_anchors.py`): gated
  on `data/processed/uiuc.parquet` existing. For each real anchor present — UIUC `CHEM 232`
  and `MATH 447` (anchors may be *added*, never removed) — assert the same two properties on
  the real fit, restricted to courses with ≥ 100 total enrolled grades. If any anchor fails,
  the model is presumed broken or mis-identified: do not ship adjusted GPAs; investigate
  (Part 8 lists the usual causes).

Non-negotiables: thresholds may be *tightened*, never loosened; anchors may be added, never
removed; O3(d)'s refusal may not be bypassed by default in any user-facing path.

---

## 3. Data plan

**Synthetic fixtures are the primary dataset** (committed, small, seeded, with `truth.json`):

| Fixture | Contents | Used by |
|---|---|---|
| `data/fixtures/connected_world/` | 3 depts × 30 courses × 6 terms, ~250 sections, connected course–term structure, known parameters | O1, O2, O3b, O4, O5 |
| `data/fixtures/confounded_2x2/` | 2 courses, 2 terms, zero overlap — the hand-workable impossible example | O3a/c/d, EXPLAINER.md |
| `data/fixtures/planted_hard/` | connected world + planted top-decile-difficulty `CHEM 232`, `MATH 447` | O6a |

**Real data (gated; desktop-only by default).** One source, the cleanest:

| Source | What | Reality check |
|---|---|---|
| UIUC grade disclosures: `github.com/wadefagen/datasets` → `gpa/uiuc-gpa-dataset.csv` | per section-term counts of each letter grade (A+…F, W); aggregate, no student IDs | The university hosts are blocked from the cloud box. This GitHub mirror MAY be reachable through the proxy — try once; if it fails, do the download on the desktop and drop the CSV into `data/raw/`. Nothing in `make test` needs it. |

Ingestion rules (`src/gpalmm/data/ingest.py`):
- Compute per-section mean GPA and enrollment `n_s` from the letter-grade counts using the
  standard 4.0 map (+/− grades at ±0.33/0.34 per UIUC convention); W and other non-GPA
  categories are excluded from the mean but retained as columns.
- Canonical schema: `(term, subject, course_number, section_id, n_gpa, mean_gpa)` — validated
  by a hand-rolled checker (no new schema library).
- Record source URL, retrieval date, and SHA256 in `data/raw/MANIFEST.json`; `data/raw/` and
  `data/processed/` are gitignored, fixtures are the only committed data.
- COVID terms (Spring 2020–Spring 2021) get a boolean flag; the real-data fit is run with and
  without them and the difference is reported (Part 8).
- Honest scope note, inherited from the grad spec: with aggregate data, department-level
  difficulty vs. department-level student-strength is NOT separable. Within-department course
  contrasts and term effects are the identified quantities; any cross-department statement in
  outputs must carry an explicit "assumes departments enroll comparable students" caveat.

---

## 4. Architecture

### The model, built up in three passes (this ordering is pedagogical and mandatory)

Response: `ybar_s` = mean GPA of section `s`, computed from `n_s` grades, so
`Var(noise_s) = sigma² / n_s` ⇒ all fits are **enrollment-weighted** (weights `n_s`). This is
weighted least squares — one step from the OLS the student knows, and Part 11 derives it.

**Pass 1 — OLS with dummy variables** (`models/ols.py`). Fit
`ybar_s ~ C(dept) + C(course) + C(term)` with `statsmodels` OLS/WLS, reference-category coding.
Purpose: this is intro-stats regression, verbatim; it establishes the estimand and exposes the
identification problem concretely (on the 2×2 fixture, `statsmodels` drops or NaNs an aliased
column — the student sees non-identifiability as software behavior before theory).

**Pass 2 — Frequentist mixed model** (`models/mixed.py`). Same mean structure, but course
effects become random: `course_c ~ N(0, tau_course²)` grouped within department, via
`statsmodels MixedLM` (random intercept per course; dept and term stay fixed-effect dummies).
Bridge (one step): "instead of 30 free dummy coefficients, assume the 30 course effects are
draws from one Normal and estimate its variance — the data on other courses now stabilizes
each course's estimate." This is shrinkage/partial pooling, and Part 11 §5 derives the
shrinkage factor `tau²/(tau² + sigma²/n)` with no skipped steps.

**Pass 3 — The same model, Bayesian** (`models/bayes.py`). Identical likelihood in PyMC:
```
mu        ~ Normal(3.0, 1.0)
dept_d    ~ Normal(0, 1)                        # fixed-effect-like, weak prior
tau_c     ~ HalfNormal(0.5)
course_c  = tau_c * z_c,  z_c ~ Normal(0, 1)    # non-centered (Part 8)
term_t    ~ Normal(0, tau_t), tau_t ~ HalfNormal(0.3), sum-to-zero constraint
ybar_s    ~ Normal(mu + dept + course + term, sigma / sqrt(n_s)), sigma ~ HalfNormal(1)
```
Sampled with `pm.sample` (NUTS), fixed seed, 4 chains. Bridge: hierarchical Normal–Normal
models are the centerpiece of the student's Bayesian Statistics course; PyMC is the same
math with a sampler attached. Deliverable insight (goes in EXPLAINER.md): MixedLM's shrunken
random effects and the Bayesian posterior means nearly coincide — partial pooling is one idea
wearing two hats. O2's agreement assertion enforces this.

**Difficulty and adjusted GPA** (`adjust.py`).
- Easiness of course `c`: `E_c = dept_{d(c)} + course_c` (term-averaged). Difficulty
  `D_c = -E_c`. Both reported relative to the campus mean; within-department contrasts are the
  headline numbers (see the scope note in Part 3).
- Adjusted GPA of portfolio `{(c_i, g_i)}`: `adj = mean_i ( g_i + (D_{c_i} - D̄) )` where `D̄`
  is the enrollment-weighted campus mean difficulty. Because this is linear in the parameters,
  O4's three properties are theorems of the formula, not accidents — the tests verify the
  implementation matches the formula.
- Intervals: frequentist — delta-method/linear-combination SE from the fit's covariance
  matrix (one step from the regression-SE formulas the student knows); Bayesian — evaluate
  the formula per posterior draw and take the 5th/95th percentiles. Both paths must exist.

**Identification checker** (`identify.py`). `check_identification(df) -> IdentReport`:
1. Build the constrained dummy design matrix X (same coding the fitters use);
   `identified_all = (matrix_rank(X) == X.shape[1])`.
2. Interpretable diagnostic: connected components of the bipartite course–term graph
   (`scipy.sparse.csgraph.connected_components` on the incidence matrix — no new dependency).
   More than one component ⇒ course-vs-term contrasts across components are not identified;
   the report lists the components.
3. Warn (not refuse) on weak overlap: courses observed in only one term, terms containing
   only one course — identified but fragile, intervals will be wide.
4. `fit()` / `adjusted_gpa()` consult the report and refuse per O3(d).

### File layout

```
adjusted-gpa-lmm/            # package: gpalmm
├── PLAN.md, CLAUDE.md, README.md, EXPLAINER.md   # EXPLAINER.md is a build deliverable (Part 11)
├── pyproject.toml, Makefile # setup / test / test-real / fetch / fit / report
├── src/gpalmm/
│   ├── synth.py             # synthetic world generator + fixture writer (truth.json)
│   ├── identify.py          # check_identification -> IdentReport
│   ├── models/ols.py        # pass 1: OLS/WLS with dummies
│   ├── models/mixed.py      # pass 2: statsmodels MixedLM
│   ├── models/bayes.py      # pass 3: PyMC
│   ├── adjust.py            # difficulty tables + adjusted GPA with intervals
│   ├── data/ingest.py       # UIUC CSV -> canonical parquet (desktop-gated)
│   └── cli.py               # `gpalmm fit`, `gpalmm adjust`, `gpalmm report` (markdown + png output)
├── tests/                   # O1–O6 as named in Part 2, plus unit tests
├── data/{fixtures/, raw/, processed/}   # only fixtures committed
└── reports/                 # generated difficulty tables + figures
```

(No Streamlit app in scope — the CLI `report` command emits a markdown table + matplotlib
figures with intervals; the app is stretch #4.)

---

## 5. Dependency list

Compute tier: CPU-only, ≤ 4 cores, ≤ 8 GB RAM; every fit in this plan runs in minutes.
Python ≥ 3.11. Each row lists the bridge from the student's coursework.

| Package | Purpose | Bridge / gotchas |
|---|---|---|
| numpy, pandas, pyarrow | data | known from coursework; store categories as strings in parquet |
| scipy | `sparse.csgraph.connected_components`, distributions | known; used instead of adding networkx |
| statsmodels | OLS/WLS (pass 1), MixedLM (pass 2) | OLS is intro-stats verbatim; MixedLM is the one-step bridge described in Part 4. Gotcha: MixedLM convergence warnings — see Part 8 |
| pymc, arviz | pass 3, diagnostics | direct from Bayesian Statistics course; use `az.summary` for R-hat/ESS, 90% HDI everywhere, say so once |
| matplotlib | report figures | known |
| pytest, pytest-timeout | oracle | timeout enforces O5 |
| requests | one-shot UIUC mirror fetch (desktop path) | never disable TLS; failure is expected in the cloud box and is not an error state |

Explicit non-dependencies: no JAX/NumPyro (grad spec's engine — needless second PPL here), no
Stan, no networkx, no scraping frameworks, no pandera, no Streamlit in core (stretch only), no GPU.

---

## 6. Build sequence (each step gated; do not proceed past a red gate)

**Step 0 — Synthetic generator + fixtures.** `synth.py`: simulate the world of Part 4 (draw
dept/course/term effects, section enrollments, noisy section means), write the three fixtures
of Part 3 with `truth.json`. *Gate:* generator determinism unit test green; fixtures < 2 MB
total; a notebook-free sanity script prints the planted-hard courses' true ranks.

**Step 1 — Pass 1 OLS + the confounding demo.** `models/ols.py`; fit the connected fixture
(estimates near truth) and the 2×2 fixture (observe the aliased column). Write the tiny
worked 2×2 example into EXPLAINER.md §4 now, while it is fresh. *Gate:* OLS unit test green:
on connected fixture, course-effect Spearman vs truth ≥ 0.85.

**Step 2 — Identification checker.** `identify.py` + O3(a–c). *Gate:* O3(a–c) green.

**Step 3 — Mixed model (frequentist).** `models/mixed.py` + O1; wire the refusal (O3d refusal
half). *Gate:* O1 green.

**Step 4 — Bayesian model.** `models/bayes.py` + O2, then the O3(d) interval-width backstop.
*Gate:* O2 and full O3 green.

**Step 5 — Adjusted GPA.** `adjust.py` (both interval paths) + O4; O5 wired into CI; O6a.
*Gate:* O1–O6a green via `make test` in < 10 min.

**Step 6 — EXPLAINER.md.** Complete per Part 11 spec. *Gate:* every section of the Part 11
outline present; every derivation-step rule satisfied (self-audit against the checklist in
Part 11); a peer or the CLAUDE.md reviewer pass finds no term used before its two definitions.

**Step 7 — Real data (desktop-gated).** Try the GitHub mirror once from this box; otherwise
ingest on the desktop. `data/ingest.py`, refit, O6b, COVID-term sensitivity note in
`reports/`. *Gate:* O6b green on UIUC, or an explicit `reports/data-blocked.md` recording that
the source was unreachable and the project is complete on synthetic + whatever was obtained.

**Step 8 — CLI + report.** `cli.py`, `make report` regenerates difficulty tables and figures
deterministically; identification-failed queries render as "insufficient overlap to separate
difficulty from cohort" — never a bare point estimate. *Gate:* `make report` deterministic;
a unit test asserts the refusal rendering.

---

## 7. Verification plan — what "done" means

1. `make test` green (O1–O6a) on a clean CPU-only checkout with no network, < 10 min.
2. `check_identification` provably drives refusal: grep-able single code path + the O3(d) test.
3. EXPLAINER.md complete against the Part 11 outline and rules.
4. `make report` regenerates all tables/figures deterministically from committed fixtures.
5. Real-data step resolved either way: O6b green, or `reports/data-blocked.md` documents the
   attempt honestly.
6. Independent re-verification: fresh clone + `make setup test` reproduces (1) exactly
   (determinism from O5).

---

## 8. Known traps & failure modes

- **The aggregation confound (the big one).** Within a single section, "hard course" and
  "weak cohort" are observationally identical. Separation comes ONLY from overlap structure.
  If overlap is weak, intervals will be honestly huge — report them; never tighten priors or
  drop the term effect to fake precision.
- **Silently dropped aliased dummies.** `statsmodels` may silently drop collinear columns or
  return NaN coefficients instead of erroring; that is why `check_identification` runs BEFORE
  any fit and why O3(c) demands the verdict come from an actual rank computation.
- **Reference-category confusion.** Drop-one dummy coding makes every coefficient a contrast
  against an arbitrary baseline course/term; difficulty tables must re-center to sum-to-zero
  (or campus-mean) before reporting, or courses get ranked by their distance from an
  arbitrary anchor. O4(b) catches the symptom.
- **Forgetting enrollment weights.** Unweighted OLS lets a 5-student section count as much as
  a 300-student lecture; the noise model `sigma²/n_s` is the whole justification for WLS.
  O1's residual-SD assertion fails if weights are dropped.
- **MixedLM convergence warnings.** Small tau estimates can hit the boundary
  (`tau → 0`, "singular" warnings). Legitimate responses: rescale, try `reml=False`, or note
  that boundary tau means the data can't distinguish course spread from noise — never
  suppress the warning and ship.
- **PyMC divergences.** Hierarchical scale + centered parameterization ⇒ funnel. Use the
  non-centered form given in Part 4 (`course = tau * z`) from the start; check divergence
  count is 0 in O2's fixture fit.
- **Sign conventions.** Easiness vs difficulty is one minus sign; pick `D_c = -E_c` once,
  test it with the planted-hard fixture (O6a would flag a global sign flip immediately).
- **Small sections in real data.** Sections with n < 10 are fine in the likelihood (their
  weight is tiny) but terrible for per-section reporting; reports aggregate to course level
  and hide any per-section estimate below n = 20.
- **COVID terms.** 2020–21 pass/fail-optional terms distort real means; flag them, fit with
  and without, report the difference (Part 3).
- **Cross-department overreach.** Aggregate data cannot separate department difficulty from
  department student-strength; cross-department difficulty tables must carry the Part 3
  caveat verbatim. (Inherited from the grad spec's bridge-graph analysis, reduced to an
  honest labeled assumption.)
- **Oracle gaming.** The temptation under time pressure is to loosen O1/O2 thresholds, skip
  the O3(d) refusal, or delete the planted-hard fixture. Forbidden — see CLAUDE.md.

---

## 9. Stretch extensions (optional, in priority order — each with its bridge)

1. **Instructor leniency.** Add instructor random effects. Bridge: it is one more grouping
   factor in the exact model you built; the new content is the identification condition
   (needs instructors crossing courses), which your `check_identification` rank test already
   detects if you add the column. Port the grad spec's crossing diagnostics.
2. **Ordered-logit / graded-response IRT (the grad spec's model).** Bridge: logistic
   regression (Intro ML) → ordered logit is K−1 stacked logistic regressions with shared
   coefficients and ordered intercepts → IRT is that model with a latent ability as the
   covariate. Fit in PyMC on the linked synthetic world only; compare recovered difficulties
   with the linear model's.
3. **Equity mini-analysis.** Hand-curate 5 majors' required-course lists (YAML), compare raw
   vs adjusted GPA per major with intervals, with the cross-department caveat front and
   center.
4. **Streamlit course-planning tool** over precomputed results (every number with its
   interval; refusals rendered, never bare points). Bridge: Streamlit is plain Python
   functions over the dataframes you already produce.
5. **Replication**: UW-Madison (Madgrades dump) and/or TAMU — desktop-gated like UIUC.

---

## 10. Lean CLAUDE.md

Written at `CLAUDE.md` beside this file: test commands, the identification invariant, the
EXPLAINER.md requirement, and the never-do list.

---

## 11. EXPLAINER.md specification (REQUIRED build deliverable — Step 6 gate)

Purpose: proof of understanding, not documentation. Voice: a strong undergraduate explaining
to a classmate from their own understanding — first person allowed, no textbook pastiche, no
"it can be shown that."

Binding rules:
- **Every technical term is defined twice at first use**: once precisely (technical), once in
  plain English a non-statistics friend could follow. Applies at minimum to: mixed model,
  fixed effect, random effect, identification, aliasing/collinearity, design matrix, rank,
  shrinkage, partial pooling, prior, posterior, credible interval, confidence interval,
  weighted least squares, REML, non-centered parameterization, confounding.
- **Derivations skip NO steps**, and between every pair of adjacent equations there is one
  line naming exactly what changed and why ("multiplied both sides by n_s", "completed the
  square in course_c", "took expectation over the prior"). If a step feels too obvious to
  write, write it anyway.
- Every claim about the code points at the oracle test that checks it.

Exact section outline (all sections required, this order):

1. **The question** — difficulty-adjusted GPA in one paragraph; who would use it and why
   intervals must come attached (a course-planning decision made on a bare point estimate
   from 12 students is the failure mode this project exists to prevent).
2. **The confounding problem, plainly** — "is the course hard, or are the students weak?"
   stated with a concrete two-course story before any notation; why section-level aggregates
   make this worse than student-level data (what the grad version of this project had to
   handle, one paragraph, no machinery).
3. **From the regression I know to a mixed model, term by term** — start from
   `ybar = mu + noise`; add dept dummies (what changed, why); add course dummies; add term
   effects; derive the `sigma²/n_s` noise variance from "a mean of n independent grades" with
   no skipped steps (this is the WLS justification); then convert course dummies from fixed
   to random and say precisely what assumption was added and what was bought with it.
4. **What "identified" means — the impossible example, by hand** — the 2×2 fixture worked out
   on paper: write the 2-equation system, show two different (course, term) parameter pairs
   producing identical data, exhibit the design matrix, compute its rank by hand, connect
   rank deficiency ⇔ multiple indistinguishable truths ⇔ the checker's refusal (O3). Then
   show the minimal fix: one course observed in both terms, redo the rank, watch it become
   identified.
5. **Shrinkage and partial pooling, both ways** — derive the Normal–Normal shrinkage factor
   `tau²/(tau² + sigma²/n)` with every algebra step named; explain it twice: frequentist hat
   (random effects / BLUP: borrowing strength across courses stabilizes noisy small-course
   estimates) and Bayesian hat (posterior mean under a hierarchical prior); show they are the
   same formula and point at O2's agreement assertion as the code-level receipt.
6. **The Bayesian version** — priors chosen and why each is weak-but-proper; what NUTS is in
   two sentences (plain + technical); what R-hat and ESS certify; why non-centered
   parameterization exists (the funnel, drawn or described concretely).
7. **Credible vs confidence intervals, and why a course planner needs either** — both
   defined twice, the interpretation difference stated honestly, and the product rule this
   project enforces: no adjusted GPA without an interval (O4d), no estimate at all without
   identification (O3d).
8. **What the tests prove and what they don't** — one paragraph per oracle O1–O6 in plain
   English; then the honest limits: descriptive not causal, department-vs-cohort still
   confounded across departments, selection effects, aggregate-data ceiling.
9. **Glossary** — every term from the twice-defined list above, both definitions again, one
   place.
10. **What I would do next** — the stretch list in the student's own words, each with its
    one-step bridge.

Self-audit checklist (run before calling Step 6 done): every outline section present; every
listed term has both definitions at first use AND in the glossary; every displayed derivation
has a named change between each adjacent pair of lines; every code claim cites an O-test;
the 2×2 example is fully worked, not summarized.
