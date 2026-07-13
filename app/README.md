# Course Difficulty & Adjusted-GPA Explorer

A self-contained React + TypeScript + Vite app for the `adjusted-gpa-irt`
project. It renders the model's **real exported output**:

1. **Difficulty league table** — searchable, sortable (native `<table>` with
   `aria-sort`), every course shown as a point estimate and its 90% credible
   interval on a shared _harder / easier_ measurement axis. Switch between the
   real **UIUC** Bayesian fit (3,267 courses), the synthetic **connected** world,
   and the **planted-hard** world.
2. **Adjusted-GPA calculator** — build a transcript, compare raw GPA vs the
   difficulty-adjusted GPA side by side, with the adjustment's 90% uncertainty
   band. The adjustment arithmetic is a faithful TypeScript port of
   `gpalmm.adjust.adjusted_gpa` (see `src/lib/gpa.ts`).
3. **When the model refuses** — the project's honesty rule, surfaced in-UI: the
   identification check refuses on the confounded 2×2 fixture, and adjusted GPAs
   were **withheld** from the real UIUC fit because the MATH 447 anchor failed.

Because the real fit does not ship adjusted GPAs, the calculator runs on the
project's _identified_ synthetic world (where the identification check passes).

## Run locally

```bash
cd app
npm install
npm run dev          # http://localhost:5173
```

Production build (static, deployable `dist/`):

```bash
npm run build        # tsc -b && vite build  ->  dist/
npm run preview      # serve the built dist/
```

## Tests

```bash
npm test             # vitest: TS adjusted-GPA parity vs the Python reference
```

The Playwright smoke/interaction test drives the **built** app (search + sort the
league table, add a course and watch raw vs adjusted GPA update, assert the
identification caveat is visible) and writes screenshots to `screenshots/`:

```bash
python3 /workspace/ui-skills/skills/skills/webapp-testing/scripts/with_server.py \
  --server "npm run preview -- --port 4199" --port 4199 \
  -- python3 tests-e2e/playwright_smoke.py
```

## Data export (re-generating `src/data/*.json`)

All JSON under `src/data/` is produced from the project's own code — no numbers
are hand-authored. From the **project root**, with the project venv active and
`src` on the path:

```bash
# minimal deps for the fast frequentist fit + export (no PyMC needed):
python3 -m venv .venv-export
. .venv-export/bin/activate
pip install "numpy>=1.26" "pandas>=2.1" "scipy>=1.11" "statsmodels>=0.14"

PYTHONPATH=src python app/scripts/export_app_data.py
```

This writes:

| file | source |
|---|---|
| `calculator.json` | connected synthetic world, MixedLM fit: difficulty + 90% CI + enrollment weights + Dbar |
| `difficulty_draws.json` | the joint (course-correlated) difficulty draws for the calculator's uncertainty band |
| `league_synth.json` / `league_planted.json` | synthetic difficulty league tables |
| `league_uiuc.json` | the committed real UIUC Bayesian league table (`reports/uiuc-difficulty-bayes.csv`) |
| `parity_reference.json` | Python `adjusted_gpa` outputs for the example transcripts (asserted by vitest) |
| `identification.json` | confounded-refusal facts + real-data anchor outcomes |

The parity reference is computed on the same thinned+rounded draws that ship, so
the vitest test asserts an exact match (to 1e-4), not merely Monte-Carlo
agreement.

## Accessibility

WCAG 2.1 AA. Native sortable table semantics (`aria-sort`, real `<button>`
sort controls, `<th scope>`), labelled inputs, visible focus rings, a skip link,
`aria-live` result announcements, reduced-motion support, and light/dark themes
each verified for contrast. AccessLint scan of the built app: **0 violations**.

## Stack

React 18 · TypeScript · Vite · Vitest · IBM Plex (bundled via `@fontsource`,
no network at runtime). No chart library — the interval bars are plain
CSS/DOM, so the app is fully static and self-contained.
