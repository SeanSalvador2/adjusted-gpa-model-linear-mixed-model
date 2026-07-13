# Is the Course Hard, or Was the Cohort Weak? Difficulty-Adjusted GPA from Aggregate Grade Disclosures via a Hierarchical Linear Mixed Model

## Introduction

Two students graduate with a 3.4. One earned it in courses whose sections average a B−;
the other in courses whose sections average an A−. Employers, graduate programs, and
scholarship committees read these two numbers as identical, and students know it: the
predictable response is enrollment drift toward leniently graded courses, documented
repeatedly in the grade-inflation literature (Sabot and Wakeman-Linn, 1991; Bar, Kadiyali,
and Zussman, 2009). Public universities now disclose per-section grade distributions —
counts of each letter grade by course, term, and section, with no student identities —
which makes a statistical correction feasible in principle: estimate how far each course's
grading sits below its department and campus average, then restate any transcript at
average difficulty.

The catch is a confound that no amount of data volume fixes. Within a single section,
"this course grades harshly" and "this cohort was weak" are observationally identical;
they can be separated only by *overlap structure* — the same courses recurring across
terms, each term containing many courses. When a course is observed in only one term with
one cohort, the honest answer is "cannot tell." This project therefore builds three things:

1. a hierarchical linear mixed model on section-level mean GPAs, fit twice — by restricted
   maximum likelihood (`statsmodels` MixedLM) and by MCMC (PyMC) — producing course
   difficulty estimates with 90% confidence and credible intervals;
2. a difficulty-adjusted GPA for any portfolio of (course, grade) pairs, defined so that
   its calibration, location-invariance, and monotonicity properties are algebraic theorems,
   and emitted only with an interval;
3. an identification check, run before any fit, that computes the rank of the actual dummy
   design matrix and the connectivity of the course–term graph, and *refuses to estimate*
   when difficulty and cohort cannot be separated.

Correctness is established on synthetic worlds with known truth (a fixed-seed generator
plants every parameter), and the fitted machinery is then demonstrated on 15 years of real
grade disclosures from the University of Illinois at Urbana-Champaign (UIUC). The synthetic
oracle passes in full. The real-data anchor check — notoriously hard courses must surface
as hard — passes for organic chemistry (CHEM 232) and *fails honestly* for real analysis
(MATH 447), an instructive selection-effects failure discussed in Section "Discussion".

## Literature Review

**Grade inflation and cross-course incomparability.** Johnson (2003) is the book-length
treatment of collegiate grade inflation and its measurement problems, growing out of the
Duke "achievement index" episode: Johnson (1997) proposed a Bayesian latent-trait adjustment
of GPA and documented the faculty politics that killed it. Rojstaczer and Healy (2012)
assembled the long-run national picture — mean grades rising roughly 0.1 points per decade
since the 1960s with striking dispersion across fields — while Sabot and Wakeman-Linn (1991)
showed the incentive consequences: students respond to grading differentials by switching
enrollment toward high-grading departments. Bar, Kadiyali, and Zussman (2009) demonstrated
the converse at Cornell, where publishing median grades *increased* enrollment in leniently
graded courses. Young (1993) surveys the older grade-adjustment literature; Caulkins, Larkey,
and Wei (1996) frame GPA adjustment explicitly as a linear-model estimation problem, the
lineage this project sits in.

**Mixed models and partial pooling.** The random-effects machinery is classical: Laird and
Ware (1982) for the linear mixed model, Robinson (1991) for BLUP estimation of random
effects, and Efron and Morris (1975) for the shrinkage/empirical-Bayes view that motivates
treating course effects as draws from a common distribution. Gelman and Hill (2007) is the
canonical modern treatment of multilevel models with the dual frequentist/Bayesian reading
used throughout this project, including the equivalence of BLUPs and hierarchical posterior
means that our oracle asserts computationally. On the computational side, Hoffman and Gelman
(2014) introduced the No-U-Turn Sampler used here via PyMC (Salvatier, Wiecki, and
Fonnesbeck, 2016); the frequentist fits use statsmodels (Seabold and Perktold, 2010).
Betancourt and Girolami (2015) analyze the funnel pathology of hierarchical posteriors that
motivates our non-centered parameterization.

**Data.** The UIUC grade disclosures are FOIA-sourced and maintained as a public dataset by
Fagen-Ulmschneider (2024); comparable disclosures exist for UW-Madison (Madgrades) and Texas
A&M, left as replication targets.

## Methodology

### Data model

For section $s$ with $n_s$ GPA-bearing grades, the observed response is the section mean
$\bar y_s$. Since $\bar y_s$ is an average of $n_s$ grades with per-student variance
$\sigma^2$,

$$\operatorname{Var}(\bar y_s) = \sigma^2 / n_s,$$

so all fits are enrollment-weighted (weighted least squares with $w_s = n_s$); a 300-seat
lecture is $\sqrt{20}$ times more informative than a 15-seat seminar. The mean structure is

$$\bar y_s = \mu + \text{dept}_{d(s)} + \text{course}_{c(s)} + \text{term}_{t(s)} + \varepsilon_s,
\qquad \varepsilon_s \sim \mathcal N(0, \sigma^2/n_s),$$

with sum-to-zero conventions (terms across terms, departments across departments, courses
within departments) so every effect is a contrast against the relevant average. Course
**easiness** is $E_c = \text{dept}_{d(c)} + \text{course}_c$ and **difficulty** is
$D_c = -E_c$.

### Estimation ladder (three fits, one model)

1. **OLS/WLS with dummy variables** (`models/ols.py`): reference-coded course and term
   dummies. Department indicators are exact sums of course indicators (courses nest
   departments), so departments are recovered post hoc as within-department means.
2. **Frequentist mixed model** (`models/mixed.py`): course effects become random,
   $\text{course}_c \sim \mathcal N(0, \tau^2)$, estimated by REML. This buys shrinkage: the
   BLUP of a course effect is its unpooled estimate multiplied by
   $\tau^2 / (\tau^2 + \sigma^2/n)$, stabilizing small courses. Because MixedLM lacks a
   weights argument, the model is fit in the exact $\sqrt{n_s}$-transformed form (a random
   slope on $\sqrt{n_s}$ is a weighted random intercept).
3. **The same model in PyMC** (`models/bayes.py`): $\mu \sim \mathcal N(3,1)$; sum-to-zero
   $\text{dept} \sim \mathcal N(0,1)$; $\tau_c \sim \text{HalfNormal}(0.5)$ with
   non-centered $\text{course}_c = \tau_c z_c$; sum-to-zero
   $\text{term} \sim \mathcal N(0, \tau_t)$, $\tau_t \sim \text{HalfNormal}(0.3)$;
   $\sigma \sim \text{HalfNormal}(1)$. NUTS, 4 chains, fixed seed.

The **adjusted GPA** of a portfolio $\{(c_i, g_i)\}_{i=1}^k$ is

$$\text{adj} = \frac{1}{k} \sum_{i=1}^{k} \left( g_i + (D_{c_i} - \bar D) \right),$$

with $\bar D$ the enrollment-weighted campus mean difficulty. Intervals come from evaluating
this formula per draw — posterior draws (Bayes) or draws from the fitted sampling
distribution (frequentist; the simulation form of the delta method) — and taking 5th/95th
percentiles. There is no interval-free output path.

### Identification

Before any fit, `check_identification` builds the same constrained design matrix the fitters
use and computes its rank; it also computes connected components of the bipartite
course–term graph. Rank deficiency or multiple components $\Rightarrow$ course-vs-term
contrasts are not identified $\Rightarrow$ `fit()` and `adjusted_gpa()` raise, unless forced
for debugging — and a forced fit must confess through its interval widths (oracle O3d). The
canonical failure is the committed 2×2 fixture (course A only in term 1, course B only in
term 2): its design matrix has rank 2 with 3 columns because the `course[B]` and `term[T2]`
columns are equal, so $(A, T_1) \mapsto (A+\delta,\ T_1-\delta)$ generates identical data for
every $\delta$. EXPLAINER.md §4 works this by hand.

### Correctness oracle

All claims below are enforced by pytest (`make test`, CPU-only, no network, < 10 min):
synthetic recovery frequentist (O1) and Bayesian (O2, including R-hat ≤ 1.01, ESS ≥ 400,
zero divergences, and ≥ 0.95 agreement between the two fits), identification refusal with a
real rank computation and a 3× interval-width backstop (O3), adjusted-GPA calibration /
location invariance / monotonicity / intervals-always (O4), bitwise determinism and compute
budget (O5), and planted known-hard courses surfacing (O6a). Thresholds are floors/ceilings
and were not adjusted at any point during development.

## Results

### Synthetic oracle (numbers from `reports/metrics.json`; `make test`: 36 passed)

On the connected fixture (3 departments × 10 courses × 6 terms, 206 sections, true
$\sigma = 0.6$):

| Quantity | O1 MixedLM | O2 PyMC | Oracle floor |
|---|---:|---:|---|
| Spearman(true, estimated course effect) | 0.995 | 0.995 | ≥ 0.90 |
| 90% interval coverage of true course effects | 93.3% | 93.3% | ≥ 85% |
| Spearman(true, estimated term effect) | 1.00 | 1.00 | ≥ 0.80 |
| $\hat\sigma$ (truth 0.60) | 0.611 | 0.615 | within 25% |
| max $\hat R$ / min ESS / divergences | — | 1.007 / 1080 / 0 | ≤ 1.01 / ≥ 400 / 0 |
| Spearman(Bayes vs frequentist course effects) | 1.00 | 1.00 | ≥ 0.95 |

![O1 frequentist recovery](figures/fig1_recovery_freq.png)

*Figure 1 — MixedLM estimates vs planted truth with 90% CIs on the connected fixture.*

![Bayes-frequentist agreement](figures/fig2_agreement.png)

*Figure 2 — MixedLM BLUPs vs PyMC posterior means: partial pooling is one idea wearing two
hats (Spearman 1.00).*

![Shrinkage](figures/fig3_shrinkage.png)

*Figure 3 — Unpooled OLS estimates (orange) vs mixed-model estimates (blue): every course is
pulled toward its department mean by $\tau^2/(\tau^2+\sigma^2/n)$.*

![Term effects](figures/fig6_term_effects.png)

*Figure 4 — Term (cohort/inflation) effects recovered within intervals.*

**Identification (O3).** On the confounded 2×2 fixture the checker reports rank 2/3 and two
course–term components, names the aliased columns (`course[PHYS 102]`, `term[T2]`), and all
fitters refuse. Forced past the refusal, the Bayesian 90% interval on the confounded
difficulty contrast is 1.16 grade points wide, versus a median of 0.104 for the same
contrast on identified data — a ratio of **11.1×** (oracle floor 3×): the model can be made
to run, but not to invent precision.

![Identification widths](figures/fig4_identification.png)

*Figure 5 — Forced-fit interval width vs identified interval width (O3d).*

**Adjusted GPA (O4).** A two-course portfolio with raw GPA 3.350 taken in relatively easy
courses adjusts down to 3.058 [2.988, 3.129]. Location invariance holds to machine precision
($5.6 \times 10^{-17}$ contrast change under a global +0.3 inflation shift), and monotonicity
holds across all adjacent course pairs.

**Planted known-hard courses (O6a).** CHEM 232 (organic chemistry) and MATH 447 (real
analysis), planted with top-decile true difficulty among 32 courses, are recovered as the
top two courses by estimated campus difficulty in both fits (ranks 1 and 2; oracle requires
top 25%), each above its department median difficulty with posterior probability 1.00
(oracle floor 0.90).

![Planted league table](figures/fig5_league_planted.png)

*Figure 6 — Difficulty league table on the planted fixture; planted courses in orange.*

**Determinism and budget (O5).** Identical seeds reproduce byte-identical summary CSVs for
all three fitters; the O1+O2 oracle fits complete in ≈ 70 s against a 600 s ceiling, and the
full synthetic suite in ≈ 4 minutes against a 10-minute ceiling.

### Real data: UIUC grade disclosures

The GitHub mirror of the UIUC dataset (Fagen-Ulmschneider, 2024) was reachable (HTTP 200;
SHA256 and retrieval date in `data/raw/MANIFEST.json`): 79,918 section-instructor rows,
5,031 courses, 58 terms, years 2010–2026. The documented analysis slice excludes COVID terms
(Spring 2020 – Spring 2021, flagged per PLAN Part 3), keeps courses with ≥ 100 total
GPA-bearing grades, and aggregates sections to course–term rows: 37,851 rows, 3,267 courses,
54 terms. The identification check passes on this slice — design rank 3,320/3,320, a single
course–term component — which is why difficulty contrasts are estimable at all.

The mixed-model fit (REML: $\hat\tau_{\text{course}} = 0.216$, $\hat\sigma = 2.13$) and the
PyMC fit (NUTS, 4 chains, 1000 tune + 500 draws, 0 divergences) agree closely; the Bayesian
anchor numbers below come from the run recorded by `make test-real`
(`reports/real_metrics.json`).

The hardest-graded end of the league table has strong face validity: it is dominated by
remedial and gateway STEM courses — MATH 12 (difficulty $+1.13$ [1.01, 1.25]), MATH 115
($+1.01$), general chemistry CHEM 102 ($+0.97$ [0.95, 0.99]) and CHEM 104, and the calculus
sequence MATH 220 ($+0.96$) — i.e., sections graded a full letter grade below the
enrollment-weighted campus average, holding term effects fixed.

**Anchor results (O6b).**

| Anchor | difficulty (90% CrI) | campus rank / 3267 (top 25% = 817) | dept median | $P(D > \text{dept median})$ | verdict |
|---|---|---:|---:|---:|---|
| CHEM 232 (organic chemistry) | $+0.786$ [0.758, 0.814] | **24** | $+0.189$ | **1.00** | PASS |
| MATH 447 (real analysis) | $+0.267$ [0.142, 0.391] | **591** | $+0.393$ | **0.04** | **FAIL** (criterion ii) |

`make test-real`: **1 passed, 1 failed** — the frequentist top-quartile rank test passes for
both anchors; the Bayesian department-median test fails for MATH 447, whose grading sits
*below* the MATH department median with posterior probability 0.96. Per the oracle's own
rule, the real-data fit is treated as not validated for downstream use: **no adjusted GPAs
are shipped from the real fit** (difficulty diagnostics only), and the failure is analyzed
in the Discussion. Sampler diagnostics on the real fit: 0 divergences, max $\hat R = 1.03$,
min ESS $= 135$ over 2,000 draws — adequate for the decisive anchor probabilities (0.04 vs
1.00) though short of the synthetic oracle's convergence bar, which applies to O2.

![UIUC league table](figures/fig7_uiuc_league.png)

*Figure 7 — UIUC campus difficulty, top 12 courses plus the two anchors; the black tick
marks each anchor's department median difficulty.*

**COVID sensitivity.** Refitting with the pandemic terms included changes course difficulty
estimates by 0.012 grade points on average (max 0.27); the difficulty ranking is essentially
unchanged (Spearman 0.997). CHEM 232 moves from 0.786 to 0.770, MATH 447 from 0.267 to 0.248
(`reports/covid_sensitivity.json`).

## Discussion

**What the model can honestly claim.** Within a department, course-difficulty contrasts are
identified by course–term overlap and recovered accurately when planted (O1/O2/O6a); the
UIUC slice has the overlap structure to support them (full-rank design, one component). The
league-table extremes on real data behave as domain knowledge predicts, and the pipeline
refuses — by construction, with a test asserting the refusal rendering — whenever a query
would require separating what the data cannot separate.

**The MATH 447 failure is the point, not an embarrassment.** The anchor test presumes
"notoriously hard course ⇒ harsh section grading." That presumption is false for small,
self-selected, proof-based courses: students who enroll in real analysis are already strong,
and UIUC's disclosed grades for MATH 447 average *above* the MATH department's median course
(3.25 vs a department median course mean near 3.12 in the raw data). Aggregate data cannot
see this selection — that is precisely the aggregate-data ceiling stated in the scope notes —
so the oracle does what it was designed to do: it fails, and per PLAN the real-data fit
ships **difficulty diagnostics, not adjusted GPAs**. A student-linked model (the graduate
version of this project) could separate cohort strength from grading standards at the
individual level; an aggregate model cannot, and pretending otherwise is exactly the failure
mode the oracle exists to catch.

**Equity implications, honestly scoped.** Difficulty adjustment is often pitched as an
equity intervention: students in harshly graded fields (frequently STEM gateway courses) are
penalized in GPA-ranked competitions relative to peers in leniently graded fields. Our
estimates confirm large, stable grading differentials — of the same order as the GPA gaps
that decide scholarships and honors. But two cautions bind any deployment. First,
cross-department adjustments assume departments enroll comparable students; that assumption
is not testable from aggregate data (the department effect and department-level student
strength are aliased), so any cross-department use must carry that caveat visibly — in this
codebase the caveat is emitted with every cross-department table. Second, adjustment changes
incentives: publishing difficulty scores could accelerate enrollment drift (Bar et al.,
2009) or pressure harsh-grading departments to inflate. These are descriptive grading
differentials, not causal statements about what any student's GPA would have been under
different enrollment — selection effects like MATH 447's are the standing counterexample.

**Limitations.** (i) Aggregate data: no student linkage, so ability and leniency are
separable only through overlap assumptions. (ii) The Gaussian model treats section means as
exchangeable given course/term/department; instructor effects are absorbed into residual
noise (the real-data $\hat\sigma \approx 2.1$ per-student SD is inflated relative to the
plausible ≈ 0.9, evidence of overdispersion from unmodeled instructor and section-type
variation — a documented direction: add instructor random effects). (iii) Term effects are
campus-wide; department-specific inflation trends are absorbed into noise. (iv) "Difficulty"
here means *grading standards conditional on the enrolled cohort*, not cognitive load,
workload, or instructional quality.

## Conclusion

A hierarchical linear mixed model on section-level mean GPAs, fit identically by REML and by
NUTS, recovers planted course-difficulty structure from realistic aggregate data (rank
correlation 0.995, interval coverage 93%, frequentist–Bayesian agreement 1.00), refuses
unidentifiable queries via a real rank computation with an 11× interval-width confession
when forced, and produces difficulty-adjusted GPAs whose calibration properties are theorems
enforced by tests. On real UIUC disclosures the machinery identifies, fits, and surfaces
organic chemistry near the top of campus difficulty — and its second sanity anchor fails for
exactly the reason the honest-scope notes predicted, so no adjusted GPAs are shipped from
the real fit. The model knows when it doesn't know; that property, more than any point
estimate, is the deliverable.

## References

- Bar, T., Kadiyali, V., & Zussman, A. (2009). Grade information and grade inflation: The
  Cornell experiment. *Journal of Economic Perspectives*, 23(3), 93–108.
- Betancourt, M., & Girolami, M. (2015). Hamiltonian Monte Carlo for hierarchical models.
  In *Current Trends in Bayesian Methodology with Applications*. CRC Press.
- Caulkins, J. P., Larkey, P. D., & Wei, J. (1996). Adjusting GPA to reflect course
  difficulty. Heinz School of Public Policy working paper, Carnegie Mellon University.
- Efron, B., & Morris, C. (1975). Data analysis using Stein's estimator and its
  generalizations. *Journal of the American Statistical Association*, 70(350), 311–319.
- Fagen-Ulmschneider, W. (2024). *University of Illinois GPA dataset*.
  github.com/wadefagen/datasets (gpa/uiuc-gpa-dataset.csv).
- Gelman, A., & Hill, J. (2007). *Data Analysis Using Regression and
  Multilevel/Hierarchical Models*. Cambridge University Press.
- Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively setting path
  lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15, 1593–1623.
- Johnson, V. E. (1997). An alternative to traditional GPA for evaluating student
  performance. *Statistical Science*, 12(4), 251–278.
- Johnson, V. E. (2003). *Grade Inflation: A Crisis in College Education*. Springer.
- Laird, N. M., & Ware, J. H. (1982). Random-effects models for longitudinal data.
  *Biometrics*, 38(4), 963–974.
- Robinson, G. K. (1991). That BLUP is a good thing: The estimation of random effects.
  *Statistical Science*, 6(1), 15–32.
- Rojstaczer, S., & Healy, C. (2012). Where A is ordinary: The evolution of American
  college and university grading, 1940–2009. *Teachers College Record*, 114(7), 1–23.
- Sabot, R., & Wakeman-Linn, J. (1991). Grade inflation and course choice. *Journal of
  Economic Perspectives*, 5(1), 159–170.
- Salvatier, J., Wiecki, T. V., & Fonnesbeck, C. (2016). Probabilistic programming in
  Python using PyMC3. *PeerJ Computer Science*, 2, e55.
- Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling
  with Python. *Proceedings of the 9th Python in Science Conference*.
- Young, J. W. (1993). Grade adjustment methods. *Review of Educational Research*, 63(2),
  151–165.
