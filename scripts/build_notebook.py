"""Build notebooks/demo.ipynb programmatically, then execute it in place."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s))


def code(s):
    cells.append(nbf.v4.new_code_cell(s))


md("""# Difficulty-adjusted GPA — demo notebook

Is the course hard, or was the cohort weak? This notebook demos the whole project on the
committed synthetic fixtures: **simulate** a world with known truth, **fit** the hierarchical
linear mixed model (frequentist and Bayesian), check **recovery** against truth, watch the
**identification check refuse** the impossible 2×2 example, and read the **difficulty league
table** with the planted known-hard courses (CHEM 232, MATH 447) surfacing at the top.

Model (PLAN Part 4): $\\bar y_s = \\mu + \\text{dept}_{d(s)} + \\text{course}_{c(s)} + \\text{term}_{t(s)} + \\varepsilon_s$, with $\\varepsilon_s \\sim \\mathcal N(0, \\sigma^2/n_s)$.

*Bayesian cells use the QUICK sampler (2 chains × 300 draws) so the notebook runs in ~2 min;
the oracle tests (`make test`) use the full settings.*""")

code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from gpalmm.synth import load_fixture, simulate_world, PLANTED_HARD
from gpalmm.identify import check_identification, IdentificationError
from gpalmm.models.ols import fit_ols, demo_aliased_formula
from gpalmm.models.mixed import fit_mixed
from gpalmm.models.bayes import fit_bayes, QUICK_SAMPLER
from gpalmm.adjust import DifficultyModel, adjusted_gpa, difficulty_league_table

BLUE, VIOLET, ORANGE, RED = "#2a78d6", "#4a3aa7", "#eb6834", "#e34948"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
ROOT = ".." """)

md("""## 1. Simulate a synthetic world with known truth

3 departments × 10 courses × 6 terms, ~200–300 sections. Every parameter is known, so we can
grade our own homework. (This regenerates exactly the committed fixture — same seed.)""")

code("""world = simulate_world()
df, truth = load_fixture(f"{ROOT}/data/fixtures/connected_world")
print(f"{len(df)} sections, {df.subject.nunique()} depts, 30 courses, {df.term.nunique()} terms")
df.head()""")

md("""## 2. The identification check runs BEFORE any fit

Connected world: one course–term component, full-rank design → identified. The confounded
2×2 fixture (course A only in term 1, course B only in term 2): rank-deficient → refused.""")

code("""print(check_identification(df).summary())""")

code("""df2x2, truth2x2 = load_fixture(f"{ROOT}/data/fixtures/confounded_2x2")
print(check_identification(df2x2).summary())""")

md("""What does naive software do here? `statsmodels` fits the aliased design anyway via a
pseudoinverse — no error, just a silently arbitrary split between course and term (PLAN Part 8's
"silently dropped aliased dummies" trap). That is why the checker exists:""")

code("""demo_aliased_formula(df2x2)  # note design_rank < n_columns; coef split is arbitrary""")

code("""try:
    fit_mixed(df2x2)
except IdentificationError as e:
    print("REFUSED:\\n", e)""")

md("""## 3. Fit the model ladder on the connected world: OLS → MixedLM → PyMC""")

code("""fit_o = fit_ols(df)
fit_m = fit_mixed(df)
fit_b = fit_bayes(df, sampler=QUICK_SAMPLER)  # quick demo settings
print("divergences:", fit_b.extras["divergences"], "| max R-hat:", round(fit_b.extras["rhat_max"], 4))""")

md("""### Recovery against truth (this is oracle O1/O2 with the full sampler)""")

code("""courses = fit_m.courses
true_c = np.array([truth["course_effects"][c] for c in courses])
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, fit, color, name in [(axes[0], fit_m, BLUE, "MixedLM (freq)"), (axes[1], fit_b, VIOLET, "PyMC (Bayes)")]:
    est = np.array([fit.course_effects[c] for c in courses])
    ci = fit.course_eff_ci()
    lo = est - np.array([ci[c][0] for c in courses]); hi = np.array([ci[c][1] for c in courses]) - est
    cover = np.mean([(ci[c][0] <= truth["course_effects"][c] <= ci[c][1]) for c in courses])
    ax.plot([-0.6, 0.6], [-0.6, 0.6], "--", color="#52514e", lw=0.8)
    ax.errorbar(true_c, est, yerr=[lo, hi], fmt="o", ms=4, lw=0, elinewidth=1.2, color=color)
    rho = spearmanr(true_c, est).statistic
    ax.set_title(f"{name}\\nSpearman {rho:.3f}, 90% coverage {cover:.0%}", fontsize=10)
    ax.set_xlabel("true course effect")
axes[0].set_ylabel("estimate with 90% interval")
plt.tight_layout()""")

md("""### Shrinkage: unpooled OLS vs partially-pooled MixedLM

Every course estimate is pulled toward its department mean by the factor
$\\tau^2/(\\tau^2 + \\sigma^2/n)$ (derived step-by-step in EXPLAINER §5). Small/noisy courses
move the most.""")

code("""est_o = np.array([fit_o.course_effects[c] for c in courses])
est_m = np.array([fit_m.course_effects[c] for c in courses])
order = np.argsort(est_o); xs = np.arange(len(courses))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.axhline(0, color="#52514e", lw=0.8)
for x, k in zip(xs, order):
    ax.plot([x, x], [est_o[k], est_m[k]], color="#52514e", lw=0.7, alpha=0.6)
ax.scatter(xs, est_o[order], s=16, color=ORANGE, label="OLS dummies (no pooling)")
ax.scatter(xs, est_m[order], s=16, color=BLUE, label="MixedLM (partial pooling)")
ax.set_xticks([]); ax.set_xlabel("courses, sorted"); ax.set_ylabel("course effect")
ax.legend(frameon=False); plt.tight_layout()""")

md("""## 4. Identification failure, quantified: force the fit, watch the intervals confess

O3(d): the forced Bayesian fit on the 2×2 must produce intervals on the confounded contrast
at least **3×** wider than the same contrast on identified data. It cannot invent precision —
the width comes straight from the prior, because the data says nothing.""")

code("""fit_forced = fit_bayes(df2x2, force=True, sampler=QUICK_SAMPLER)
i, j = fit_forced.courses.index("PHYS 101"), fit_forced.courses.index("PHYS 102")
contrast = fit_forced.difficulty_draws[:, i] - fit_forced.difficulty_draws[:, j]
w_conf = np.percentile(contrast, 95) - np.percentile(contrast, 5)
D = fit_b.difficulty_draws
widths = [np.percentile(D[:, a] - D[:, b], 95) - np.percentile(D[:, a] - D[:, b], 5)
          for a in range(len(courses)) for b in range(a + 1, len(courses))]
print(f"forced confounded contrast width: {w_conf:.2f} grade points")
print(f"median identified contrast width: {np.median(widths):.2f} grade points")
print(f"ratio: {w_conf / np.median(widths):.1f}x  (oracle floor: 3x)")""")

md("""## 5. Difficulty league table + adjusted GPAs (planted-hard fixture)

CHEM 232 (organic chemistry) and MATH 447 (real analysis) were planted with top-decile true
difficulty. Oracle O6a demands they surface in the top quartile of *estimated* difficulty —
here they take ranks 1–2. Every number carries its interval.""")

code("""dfp, truthp = load_fixture(f"{ROOT}/data/fixtures/planted_hard")
fitp = fit_bayes(dfp, sampler=QUICK_SAMPLER)
tab = difficulty_league_table(fitp)
tab.insert(1, "planted", tab["course"].isin(PLANTED_HARD))
tab.head(8).round(3)""")

code("""dm = DifficultyModel.from_fit(fitp)
hard = [("CHEM 232", 3.0), ("MATH 447", 3.3), ("MATH 103", 3.7)]
easy = [("ECON 109", 3.0), ("ECON 105", 3.3), ("CHEM 110", 3.7)]
for name, pf in [("hard-course portfolio", hard), ("easy-course portfolio", easy)]:
    print(f"{name}: adjusted GPA = {adjusted_gpa(pf, dm)}")""")

md("""Same raw 3.33 GPA — but the difficulty-adjusted GPAs (with 90% intervals) tell the two
transcripts apart. That's the product: **no adjusted GPA without an interval (O4d), no
estimate at all without identification (O3d).**

Real UIUC data (gated step): see `REPORT.md` — CHEM 232 passes the real-data anchor check;
MATH 447 does not (selection effects on a small proof-based course), so per PLAN the
real-data fit ships difficulty *diagnostics*, not adjusted GPAs.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = ROOT / "notebooks" / "demo.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
