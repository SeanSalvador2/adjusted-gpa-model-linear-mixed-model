# EXPLAINER — Difficulty-adjusted GPA, explained from scratch

*This is me explaining the project to a classmate, from my own understanding. Every technical
term gets two definitions at first use: a precise one (**tech**) and one in plain English
(**plain**). Derivations skip no steps, and between every pair of adjacent equations I say
what changed. Every claim about the code points at the oracle test that checks it.*

---

## 1. The question

Universities publish, for every course section, how many students got each letter grade — but
nothing about which students. So when two transcripts both say 3.4, one might be a 3.4 earned
in courses where the average grade is a B-, and the other a 3.4 earned in courses where the
average grade is an A-. A raw GPA mixes together *how well you did* and *how leniently your
courses grade*. This project fits a statistical model to section-level average GPAs and
produces (1) a **difficulty estimate for every course** with an uncertainty interval, and
(2) a **difficulty-adjusted GPA** for any portfolio of (course, grade) pairs — also always
with an interval.

Who would use it? A student deciding between two sections, an advisor comparing applicants
from different majors, a scholarship committee. And that is exactly why the intervals are
non-negotiable: a course that has only ever been taken by 12 students has a difficulty
estimate that is mostly noise, and a planning decision made on that bare point estimate is
the failure mode this project exists to prevent. The code enforces this: there is no
interval-free output path (test `test_adjusted_gpa.py::test_o4d_no_interval_free_output`),
and no estimate at all when the data cannot support one (`tests/test_identification.py`).

## 2. The confounding problem, plainly

Here is the whole scientific problem in one story. Suppose PHYS 101 was offered only in Fall
term and averaged 2.6, while PHYS 102 was offered only in Spring and averaged 3.2. Two
completely different explanations fit these numbers *perfectly*:

- PHYS 101 is a hard course and PHYS 102 is easy, and the two semesters' students were equally strong; or
- the two courses grade identically, but the Fall cohort was much weaker than the Spring cohort.

**Confounding** (**tech**: two explanatory variables whose effects on the outcome cannot be
separately estimated because they vary together in the data; **plain**: two possible causes
that always show up together, so you can never tell which one did it). With section-level
aggregates it is worse than with student-level data: if I could follow individual students,
I would see the *same person* getting a B+ in one course and an A- in another, and those
within-student comparisons separate course difficulty from student strength. That linkage is
what the graduate version of this project leans on. Aggregate data has no students at all —
the only thing that can save us is *overlap structure*: the same courses recurring across
terms, and each term containing many courses. When that overlap is missing, the honest answer
is "cannot tell," and the software must say so (Section 4).

## 3. From the regression I know to a mixed model, term by term

Write $\bar y_s$ for the mean GPA of section $s$, computed from $n_s$ letter grades.

**Step 0 — the trivial model.** Every section is campus average plus noise:

$$\bar y_s = \mu + \varepsilon_s$$

$\mu$ is one number: the campus-wide average grade level.

**Step 1 — add department dummies.** Departments grade differently (music juries are not
organic chemistry exams). A **dummy variable** (**tech**: an indicator regressor equal to 1
when an observation belongs to a category and 0 otherwise; **plain**: a switch column that
turns a category's effect on or off for each row) per department gives

$$\bar y_s = \mu + \text{dept}_{d(s)} + \varepsilon_s$$

What changed: we added one parameter per department, so sections in lenient departments no
longer look like noise.

**Step 2 — add course dummies.** Within a department, courses differ (CHEM 232 vs CHEM 101):

$$\bar y_s = \mu + \text{dept}_{d(s)} + \text{course}_{c(s)} + \varepsilon_s$$

What changed: one parameter per course. Note a wrinkle the code has to respect: every course
belongs to exactly one department, so the department dummy columns are *sums* of course dummy
columns — putting both blocks in the design matrix makes it automatically collinear. The
fitters therefore regress on course and term dummies only and recover department effects
afterwards as within-department averages of course easiness (`src/gpalmm/models/ols.py`,
`build_design` in `src/gpalmm/identify.py`).

**Step 3 — add term effects.** Cohorts and grading climates drift across semesters (grade
inflation, COVID terms):

$$\bar y_s = \mu + \text{dept}_{d(s)} + \text{course}_{c(s)} + \text{term}_{t(s)} + \varepsilon_s$$

What changed: one parameter per term. This is the parameter block that *competes* with course
difficulty for explanation — Section 4 is about when the competition has no winner.

**Step 4 — derive the noise variance (why weighted least squares).** Section $s$'s mean is an
average of $n_s$ individual grades $g_{1},\dots,g_{n_s}$, each with variance $\sigma^2$
around the section's latent mean $m_s$:

$$\bar y_s = \frac{1}{n_s}\sum_{i=1}^{n_s} g_i$$

Take the variance of both sides:

$$\operatorname{Var}(\bar y_s) = \operatorname{Var}\!\Big(\frac{1}{n_s}\sum_{i=1}^{n_s} g_i\Big)$$

Pull the constant $1/n_s$ out of the variance (variance of $aX$ is $a^2$ times variance of $X$):

$$\operatorname{Var}(\bar y_s) = \frac{1}{n_s^2}\operatorname{Var}\!\Big(\sum_{i=1}^{n_s} g_i\Big)$$

Use independence of the grades, so the variance of the sum is the sum of the variances
($n_s$ copies of $\sigma^2$):

$$\operatorname{Var}(\bar y_s) = \frac{1}{n_s^2}\, n_s \sigma^2$$

Cancel one factor of $n_s$:

$$\operatorname{Var}(\bar y_s) = \frac{\sigma^2}{n_s}$$

So a 300-seat lecture's mean is $\sqrt{300/15}\approx 4.5$ times more precise than a 15-seat
seminar's. **Weighted least squares (WLS)** (**tech**: least squares where each squared
residual is multiplied by a weight proportional to the inverse of that observation's error
variance, here $w_s = n_s$; **plain**: big sections get a big vote and tiny sections get a
tiny vote) is not an option here; it is forced by the arithmetic above. Dropping the weights
is one of PLAN's named traps; O1's residual-SD assertion fails if you do
(`tests/test_recovery_freq.py::test_o1_residual_sd`).

**Step 5 — let the course effects share a distribution (the mixed model).** So far the 30
course effects are 30 free numbers — a **fixed effect** for each course (**tech**: a
regression coefficient treated as an unknown constant, estimated only from the data rows in
its own category; **plain**: each course gets its own number, learned only from that course's
sections). Now change exactly one assumption: treat the course effects as draws from a common
Normal distribution,

$$\text{course}_c \sim \mathcal N(0, \tau^2),$$

making them **random effects** (**tech**: category effects modeled as random draws from a
shared distribution whose variance is estimated; **plain**: assume courses within a
department are mostly similar, so what we learn about the crowd steadies our guess about each
member). The model as a whole is now a **mixed model** (**tech**: a regression containing
both fixed effects — here dept and term — and random effects — here course; **plain**: a
regression where some categories get free-standing numbers and others share strength through
a common distribution).

What was assumed: course effects look like draws from one bell curve with unknown spread
$\tau$. What was bought: an estimate of $\tau$ itself (how much courses really differ), and
**shrinkage** of noisy course estimates toward the department mean — derived with no skipped
steps in Section 5. The same-model-fits chain is the mandatory ladder in the code: OLS
(`models/ols.py`, gate test `tests/test_ols.py`), MixedLM (`models/mixed.py`, oracle O1
`tests/test_recovery_freq.py`), PyMC (`models/bayes.py`, oracle O2
`tests/test_recovery_bayes.py`).

One implementation footnote so nothing is hidden: `statsmodels MixedLM` has no weights
argument, so the code multiplies the whole regression equation by $\sqrt{n_s}$ — then the
noise term $\sqrt{n_s}\,\varepsilon_s$ has constant variance $\sigma^2$ (that is the Step 4
formula run backwards), and the random course intercept becomes a random slope on the
covariate $\sqrt{n_s}$. Same model, different bookkeeping (`models/mixed.py` docstring).

## 4. What "identified" means — the impossible example, by hand

**Identification** (**tech**: a parameter is identified when no two different parameter
values produce the same probability distribution for the observable data; **plain**: the data
is capable, at least in principle, of telling the possibilities apart). The confounded story
of Section 2 is committed as a fixture (`data/fixtures/confounded_2x2/`) and it is small
enough to work by hand. Drop $\mu$ and noise for clarity and write $A, B$ for the two course
effects and $T_1, T_2$ for the two term effects. PHYS 101 runs only in term 1, PHYS 102 only
in term 2, so the expected section means are just two equations:

$$\bar y_{101} = A + T_1$$
$$\bar y_{102} = B + T_2$$

Two equations, four unknowns. Take any solution and shift it: replace $(A, T_1)$ by
$(A+\delta,\ T_1-\delta)$. Substitute into the first equation:

$$(A+\delta) + (T_1-\delta) = A + T_1 + \delta - \delta = A + T_1 = \bar y_{101}$$

What changed: I added and subtracted the same $\delta$, and it cancelled. The data cannot
notice ANY value of $\delta$: "PHYS 101 is one grade point harder" and "the term-1 cohort was
one grade point weaker" produce identical data forever. That is non-identification, worked by hand.

**The same fact as linear algebra.** The **design matrix** (**tech**: the matrix $X$ whose
rows are observations and whose columns are the regressors, so the model is
$y = X\beta + \varepsilon$; **plain**: the big 0/1 spreadsheet that says which effects are
switched on in which section). With reference coding (drop the first course and the first
term as baselines — see Section "traps" below), the columns are: intercept, `course[PHYS 102]`,
`term[T2]`. Every term-2 section is exactly the PHYS 102 sections, so those two columns are
*equal*:

$$X = \begin{pmatrix} 1 & 0 & 0 \\ 1 & 0 & 0 \\ 1 & 0 & 0 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{pmatrix}
\quad\text{(3 sections of each course; columns: intercept, course[102], term[T2])}$$

**Rank** (**tech**: the number of linearly independent columns of a matrix; **plain**: how
many genuinely different directions of information the spreadsheet actually contains).
Compute it by hand: column 2 and column 3 are identical, so at most 2 independent columns;
columns 1 and 2 are visibly not multiples of each other, so exactly 2. Rank 2 < 3 columns.
**Aliasing / collinearity** (**tech**: an exact linear dependence among design-matrix
columns, making the coefficients of the involved columns jointly unidentifiable; **plain**:
two switch columns that always flip together, so their effects can never be told apart).
Rank deficiency $\Leftrightarrow$ some direction $\delta$ with $X\delta = 0$
$\Leftrightarrow$ multiple indistinguishable truths — the algebra and the story are the same
fact. The checker computes this rank *for real* on the actual matrix and refuses on it
(O3(c), `tests/test_identification.py::test_o3c_rank_diagnostic_is_real` — the test also
recomputes the rank independently so the verdict cannot be hard-coded).

**The minimal fix.** Offer PHYS 101 in term 2 as well — one bridging section. The new row is
$(1,\ 0,\ 1)$: intercept on, course[102] off, term[T2] on. Now column 2 and column 3 differ
in that row, the three columns are independent, rank = 3 = number of columns, identified.
The same test adds exactly this row and watches the verdict flip. Graph version of the same
condition: courses and terms are nodes, each section is an edge; parameters are comparable
exactly within a connected component. The 2×2 fixture has two components
({PHYS 101, T1} and {PHYS 102, T2}); the bridge merges them into one
(`identify.py` uses `scipy.sparse.csgraph.connected_components`).

And the behavioral rule the whole library obeys: `fit()` and `adjusted_gpa()` refuse on
unidentified data unless you explicitly pass `force=True` for debugging, and even then the
Bayesian intervals on the confounded contrast come out ≥ 3× wider than the identified ones —
the model may be forced to run, but it may not invent precision (O3(d),
`tests/test_identification.py::test_o3d_forced_intervals_honestly_wide`; measured ratio in
`reports/metrics.json`).

## 5. Shrinkage and partial pooling, both ways

Simplest case that contains the whole idea: one course, prior spread $\tau$, and $n$ grades
with average deviation $\bar y$ from its department mean, noise variance $\sigma^2/n$ from
Step 4. Two facts:

$$\text{course effect } u \sim \mathcal N(0, \tau^2), \qquad \bar y \mid u \sim \mathcal N(u, \sigma^2/n)$$

I want the best guess of $u$ after seeing $\bar y$. Bayes' rule says the posterior density is
proportional to prior times likelihood:

$$p(u \mid \bar y) \propto \exp\!\Big(-\frac{u^2}{2\tau^2}\Big)\cdot \exp\!\Big(-\frac{(\bar y-u)^2}{2\sigma^2/n}\Big)$$

Multiply the exponentials by adding their exponents:

$$p(u \mid \bar y) \propto \exp\!\Big(-\frac{1}{2}\Big[\frac{u^2}{\tau^2} + \frac{(\bar y-u)^2}{\sigma^2/n}\Big]\Big)$$

Expand the square $(\bar y - u)^2 = \bar y^2 - 2u\bar y + u^2$ inside the bracket:

$$\frac{u^2}{\tau^2} + \frac{\bar y^2 - 2u\bar y + u^2}{\sigma^2/n}$$

Collect the $u^2$ terms and the $u$ terms (the $\bar y^2$ term is a constant in $u$ and gets
absorbed by $\propto$):

$$u^2\Big(\frac{1}{\tau^2} + \frac{n}{\sigma^2}\Big) - 2u\,\frac{n\bar y}{\sigma^2} + \text{const}$$

Complete the square in $u$: write $a = \frac{1}{\tau^2} + \frac{n}{\sigma^2}$ and
$b = \frac{n\bar y}{\sigma^2}$, so the expression is $a u^2 - 2bu = a(u - b/a)^2 - b^2/a$:

$$a\Big(u - \frac{b}{a}\Big)^2 + \text{const}$$

A Gaussian in $u$ with mean $b/a$. Substitute $a$ and $b$ back:

$$\mathbb E[u \mid \bar y] = \frac{n\bar y/\sigma^2}{1/\tau^2 + n/\sigma^2}$$

Multiply numerator and denominator by $\tau^2\sigma^2/n$ (same nonzero quantity top and
bottom, value unchanged):

$$\mathbb E[u \mid \bar y] = \frac{\tau^2}{\tau^2 + \sigma^2/n}\; \bar y$$

That fraction is the **shrinkage factor** (**tech**: the multiplier
$\tau^2/(\tau^2+\sigma^2/n) \in (0,1)$ applied to the raw category mean by the
posterior/BLUP; **plain**: how much of the course's own raw signal we keep — the rest is
pulled back toward the department average). Read it like an engineer: big course
($\sigma^2/n$ tiny) ⇒ factor ≈ 1, trust the data; tiny course or small true spread ⇒ factor
≈ 0, trust the crowd. This is **partial pooling** (**tech**: estimating category effects
under a shared prior/random-effects distribution so each estimate combines its own data with
the pooled data; **plain**: a compromise between "every course for itself" and "all courses
are the same").

Same formula, two hats. **Frequentist hat**: with $u$ a random effect, the Best Linear
Unbiased Predictor (BLUP) of $u$ is exactly the expression above with $(\tau, \sigma)$
replaced by their REML estimates — **REML** (**tech**: restricted maximum likelihood, which
estimates variance components from residual contrasts after projecting out fixed effects,
correcting ML's downward bias; **plain**: a way of measuring spread that doesn't get fooled
by having already used the data to fit the averages). **Bayesian hat**: it is the posterior
mean under the hierarchical prior. One idea wearing two hats — and the code-level receipt is
O2's agreement assertion: the MixedLM shrunken estimates and the PyMC posterior means must
rank-correlate at ≥ 0.95 on the same data
(`tests/test_recovery_bayes.py::test_o2_frequentist_agreement`; observed ≈ 1.00,
`reports/metrics.json`). Shrinkage in action is `figures/fig3_shrinkage.png`: the unpooled
OLS estimates (orange) versus the pulled-in mixed-model estimates (blue).

## 6. The Bayesian version

The identical likelihood, plus priors (in `models/bayes.py`):

- $\mu \sim \mathcal N(3.0, 1.0)$ — a **prior** (**tech**: the probability distribution
  assigned to a parameter before seeing the data; **plain**: what I'd bet before looking).
  Campus means live near 3; SD 1 makes it weak.
- dept effects $\sim \mathcal N(0,1)$ with a sum-to-zero constraint — deviations of whole
  departments beyond ±1 grade point are implausible; the constraint just pins the same
  arbitrary location the reporting convention pins (Section "traps").
- $\tau_{\text{course}} \sim \text{HalfNormal}(0.5)$, $\tau_{\text{term}} \sim \text{HalfNormal}(0.3)$ —
  positive scales, weak but proper: they keep mass on realistic spreads without excluding anything.
- $\sigma \sim \text{HalfNormal}(1)$ — per-student grade SD; empirically ≈ 0.6.

The **posterior** (**tech**: the conditional distribution of the parameters given the
observed data, $\propto$ prior × likelihood; **plain**: what I should bet after looking) has
no closed form, so PyMC samples it with **NUTS** (**tech**: the No-U-Turn Sampler, an
adaptive Hamiltonian Monte Carlo method that simulates frictionless motion on the
log-posterior surface and stops trajectories when they start to double back; **plain**: a
smart random walk that rolls a marble around the probability landscape instead of stumbling
blindly). Two certificates that the sampling worked, both asserted in O2: **R-hat**
(**tech**: the ratio of between-chain to within-chain variance, → 1 when independent chains
agree on the distribution; **plain**: four separate explorers drew the same map) must be
≤ 1.01, and **ESS** (**tech**: effective sample size, the number of independent draws the
autocorrelated chain is worth; **plain**: how many *fresh* opinions the sampler really
collected) must be ≥ 400 (`tests/test_recovery_bayes.py::test_o2_convergence`).

**Non-centered parameterization** (**tech**: writing $u_c = \tau z_c$ with
$z_c \sim \mathcal N(0,1)$ instead of sampling $u_c \sim \mathcal N(0,\tau^2)$ directly;
**plain**: sample "how weird each course is in standard units" separately from "how much
weirdness there is"): when $\tau$ is small, the joint distribution of $(\tau, u_c)$ is a
funnel — a wide mouth where $\tau$ is large and a needle-thin throat where $\tau$ is small.
A sampler tuned for the mouth crashes into the throat's walls (divergences). In $(\tau, z_c)$
coordinates the funnel unrolls into a friendly blob. The oracle demands zero divergences on
the fixture fit (same O2 test), which the centered form would not reliably deliver.

## 7. Credible vs confidence intervals, and why a course planner needs either

**Confidence interval** (**tech**: a procedure that, over hypothetical repetitions of the
experiment, traps the true fixed parameter 90% of the time; **plain**: "if we reran history
many times, nets built this way catch the truth 9 times in 10 — this is one such net").
**Credible interval** (**tech**: an interval containing 90% of the posterior probability
mass for the parameter; **plain**: "given this data and these priors, I'd bet 9-to-1 the
truth is in here"). The honest difference: the confidence statement is about the *procedure*,
the credible statement is about *this interval* — and the credible one only means what it
says if you accept the priors. On this model and this much data they nearly coincide (both
are checked against truth: O1 demands ≥ 85% coverage of the frequentist CIs, O2 the same for
the credible intervals).

For the course planner the philosophical difference matters less than the product rule this
project enforces: **no adjusted GPA without an interval** — the return type has no
interval-free variant (O4(d)) — and **no estimate at all without identification** (O3(d)).
A number without a width is how a 12-student seminar ends up steering a scholarship decision.

The adjusted GPA itself (`adjust.py`): course difficulty is $D_c = -(\text{dept}_{d(c)} +
\text{course}_c)$, sign flipped so *harder = bigger*, and a portfolio $\{(c_i, g_i)\}$ gets

$$\text{adj} = \frac{1}{k}\sum_{i=1}^{k} \big(g_i + (D_{c_i} - \bar D)\big)$$

with $\bar D$ the enrollment-weighted campus mean difficulty. Because this is linear in the
parameters, three properties are theorems, not luck: average-difficulty portfolios are left
alone (O4a), global grade inflation cancels out of every contrast (O4b), and swapping in a
strictly harder course never lowers your adjusted GPA (O4c) — all in
`tests/test_adjusted_gpa.py`, which checks the *implementation* against the formula using
both true and fitted parameters. Intervals come from evaluating the formula per draw
(posterior draws in the Bayesian path; draws from the fitted covariance — the simulation form
of the delta-method SE — in the frequentist path) and taking the 5th/95th percentiles.

## 8. What the tests prove and what they don't

- **O1 (frequentist recovery).** On a synthetic world where I *know* every course's true
  difficulty because I generated it, the MixedLM fit must rank-correlate with truth at ≥ 0.90,
  its 90% CIs must cover ≥ 85% of true course effects, term effects must correlate at ≥ 0.80,
  and the noise SD must land within 25%. Proves the estimator recovers planted truth from
  realistic aggregate data; doesn't prove anything about data whose generating process
  violates the model.
- **O2 (Bayesian recovery + agreement).** Same bar for the PyMC posterior, plus convergence
  certificates (R-hat ≤ 1.01, ESS ≥ 400, zero divergences) and ≥ 0.95 agreement with O1's
  estimates — same model, same data, so disagreement would mean one fit is simply wrong.
- **O3 (identification refusal).** The confounded fixture is flagged `identified == False`
  by an actual rank computation (not a lookup table — the test flips the verdict by adding
  one bridging row), fits refuse it, and a forced fit's intervals are ≥ 3× wider. Proves the
  model knows when it doesn't know; doesn't detect *weak* (fragile but technically present)
  overlap beyond emitting warnings.
- **O4 (adjusted-GPA calibration).** The three algebraic theorems above hold in code, and
  every output carries an interval. Proves the arithmetic; doesn't prove the adjustment is
  *fair* in any causal sense (see limits below).
- **O5 (determinism & budget).** Same seed ⇒ byte-identical summary CSVs, and the oracle fits
  finish inside the compute budget. Proves reproducibility, not correctness.
- **O6 (known-hard-course sanity).** Synthetic O6a: planted CHEM 232 / MATH 447 with
  top-decile true difficulty must surface in the top quartile of estimates and above their
  department median with ≥ 90% posterior probability. Real-data O6b (gated): the same check
  on actual UIUC data — and if a real anchor fails, the rule is *do not ship adjusted GPAs;
  investigate*, not "quietly delete the anchor."

**Honest limits.** Everything here is descriptive, not causal: "CHEM 232 sections average
0.6 points below CHEM's department level, holding term effects fixed" — not "CHEM 232 would
lower *your* GPA by 0.6." Department-level difficulty and department-level student strength
are *not separable* with aggregate data — any cross-department comparison assumes departments
enroll comparable students, and every cross-department table in this project carries that
caveat. Selection effects are invisible: if only the strongest students dare take real
analysis, its grades can look mild while the course is brutal (this is exactly what the real
UIUC data shows for MATH 447 — see REPORT.md). And the aggregate-data ceiling is permanent:
no amount of modeling recovers student-level linkage that was never published.

## 9. Glossary

- **Mixed model** — tech: regression with both fixed and random effects. plain: some
  categories get their own free number, others share strength through a common distribution.
- **Fixed effect** — tech: coefficient treated as an unknown constant. plain: a category's
  own number, learned only from its own rows.
- **Random effect** — tech: category effect modeled as a draw from a shared distribution
  with estimated variance. plain: assume members of a family are similar, let the family
  steady each member's estimate.
- **Identification** — tech: no two parameter values imply the same data distribution.
  plain: the data can, in principle, tell the candidate explanations apart.
- **Aliasing / collinearity** — tech: exact linear dependence among design columns. plain:
  two switch columns that always flip together, indistinguishable forever.
- **Design matrix** — tech: the matrix $X$ in $y = X\beta + \varepsilon$. plain: the 0/1
  spreadsheet of which effects are on in which row.
- **Rank** — tech: number of linearly independent columns. plain: how many truly different
  pieces of information the spreadsheet holds.
- **Shrinkage** — tech: multiplication of raw category deviations by
  $\tau^2/(\tau^2+\sigma^2/n)$. plain: pulling noisy estimates toward the group average.
- **Partial pooling** — tech: estimation under a shared prior across categories. plain: the
  compromise between "every course for itself" and "all courses identical."
- **Prior** — tech: parameter distribution before data. plain: what I'd bet before looking.
- **Posterior** — tech: parameter distribution given data, ∝ prior × likelihood. plain:
  what I should bet after looking.
- **Credible interval** — tech: interval holding 90% posterior mass. plain: "I'd bet 9-to-1
  it's in here."
- **Confidence interval** — tech: procedure trapping the truth in 90% of repetitions.
  plain: "nets built this way catch the truth 9 times in 10."
- **Weighted least squares** — tech: least squares with inverse-variance weights
  ($w_s = n_s$ here). plain: big sections get big votes.
- **REML** — tech: variance estimation on residual contrasts after projecting out fixed
  effects. plain: measuring spread without being fooled by the averages you already fit.
- **Non-centered parameterization** — tech: $u = \tau z$, $z \sim \mathcal N(0,1)$. plain:
  sample "how weird" separately from "how much weirdness exists," so the sampler doesn't
  crash in the funnel.
- **Confounding** — tech: co-varying explanatory variables whose effects can't be separately
  estimated. plain: two suspects who are always in the room together.

## 10. What I would do next

- **Instructor leniency**: one more random-effect block in the exact model I already have;
  the genuinely new content is the identification condition (instructors must cross courses),
  and my rank checker would detect its failure automatically if I add the column.
- **Ordered-logit IRT** (the graduate version): logistic regression, which I know, stacked
  $K-1$ times with ordered intercepts, then let a latent ability be the covariate — that's
  the graded-response model; fit it in PyMC on a student-linked synthetic world and compare
  difficulty rankings with this linear model's.
- **Equity mini-analysis**: hand-curate five majors' required course lists and compare raw vs
  adjusted GPA per major — with the cross-department caveat in the headline, since that's
  where it bites hardest.
- **A course-planning app**: Streamlit over the precomputed difficulty tables — plain Python
  functions on dataframes I already produce, every number with its interval, refusals
  rendered as refusals.
- **Replication**: UW-Madison (Madgrades) and Texas A&M publish comparable aggregates;
  same pipeline, new ingest functions, and O6b-style anchors per campus.

---

*Self-audit (Part 11 checklist): all ten sections present in order; every listed term defined
twice at first use and again in the glossary; every displayed derivation names the change
between adjacent lines (Steps 4 and 5 of §3, the cancellation in §4, six named steps in §5);
every code claim cites its O-test; the 2×2 example is fully worked (equations, the $\delta$
shift, the matrix, the by-hand rank, the minimal fix), not summarized.*
