# Difficulty-adjusted GPA via a hierarchical linear mixed model

Is the course hard, or was the cohort weak? This project fits

$$\bar y_s = \mu + \text{dept}_{d(s)} + \text{course}_{c(s)} + \text{term}_{t(s)} + \varepsilon_s,\qquad \varepsilon_s \sim \mathcal N(0,\, \sigma^2/n_s)$$

to section-level mean GPAs and produces course-difficulty estimates and
difficulty-adjusted GPAs — always with intervals, and only when the data can
actually separate difficulty from cohort (an identification check runs before
every fit and refuses otherwise).

Built per `PLAN.md` (spec) and `CLAUDE.md` (invariants). Three fitters, one
model: OLS-with-dummies → `statsmodels` MixedLM → the same model in PyMC.

## Quick start

```bash
make setup          # venv + pip install -e ".[dev]"
make test           # oracle O1-O6a on committed synthetic fixtures (<10 min, no network)
make report         # deterministic difficulty tables from fixtures
make fetch          # (optional) UIUC GitHub mirror -> data/processed/uiuc.parquet
make test-real      # (gated) O6b real-data anchors; writes reports/real_metrics.json
```

## What's here

- `src/gpalmm/` — generator (`synth.py`), identification checker (`identify.py`),
  the three fitters (`models/`), adjusted GPA with intervals (`adjust.py`),
  UIUC ingest (`data/`), CLI (`cli.py`).
- `tests/` — the correctness oracle O1–O6 (see `PLAN.md` Part 2; thresholds may
  be tightened, never loosened).
- `EXPLAINER.md` — the model built term-by-term from ordinary regression, the
  identification impossibility worked by hand, shrinkage derived both ways.
- `REPORT.md` — paper-style report with the synthetic-oracle and real-UIUC results.
- `RESULTS.md` — raw-numbers ledger.
- `notebooks/demo.ipynb` — executed demo (simulate → fit → recovery → refusal → league table).
- `data/fixtures/` — the only committed data: three seeded synthetic fixtures with `truth.json`.
