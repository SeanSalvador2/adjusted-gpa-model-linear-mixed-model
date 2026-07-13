"""Export the model's real outputs into app/src/data/*.json for the web app.

Run from the project root with the export venv active and src on the path:

    PYTHONPATH=src python app/scripts/export_app_data.py

Everything below is derived from the project's own code (no fabricated numbers):
  * the synthetic CONNECTED world (deterministic `simulate_world()`), fitted with
    the frequentist MixedLM, is the identified world the adjusted-GPA CALCULATOR
    uses (difficulty point + 90% interval + enrollment weights + posterior-style
    draws for the joint uncertainty band);
  * the PLANTED-hard synthetic world (CHEM 232 / MATH 447) is exported as a
    second league table;
  * the real UIUC-mirror difficulty league table is copied from the committed
    reports/uiuc-difficulty-bayes.csv (difficulty diagnostics only — adjusted
    GPAs were WITHHELD from the real fit, see reports/real-data-findings.md);
  * a parity reference block records Python `adjusted_gpa` outputs for a few
    transcripts so the TS reimplementation can be asserted against it (vitest).

This script does NOT run the long real-data fit; it uses fast synthetic fits and
already-produced real outputs only.
"""
from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np

# The mixed fitter lives in gpalmm.models, whose __init__ eagerly imports the
# Bayesian fitter (pymc/arviz). We only use the fast frequentist MixedLM here,
# so stub the heavy Bayesian deps to avoid installing the whole PyMC stack.
for _mod in ("pymc", "arviz"):
    if _mod not in sys.modules:
        sys.modules[_mod] = types.ModuleType(_mod)

from gpalmm.adjust import DifficultyModel, adjusted_gpa, difficulty_league_table
from gpalmm.models.mixed import fit_mixed
from gpalmm.synth import make_planted_world, simulate_world

ROOT = Path(__file__).resolve().parents[2]  # app/scripts/ -> project root
OUT = ROOT / "app" / "src" / "data"
OUT.mkdir(parents=True, exist_ok=True)

# Thin the 4000 frequentist draws to keep the shipped JSON small while the joint
# (course-correlated) uncertainty band stays faithful. The parity reference is
# computed on the SAME thinned draws, so TS == Python exactly.
N_DRAWS_KEEP = 1000


def round_list(xs, nd=6):
    return [round(float(x), nd) for x in xs]


def league_from_fit(fit, world_label):
    tab = difficulty_league_table(fit)
    rows = []
    for _, r in tab.iterrows():
        rows.append(
            {
                "course": r["course"],
                "dept": r["dept"],
                "difficulty": round(float(r["difficulty"]), 5),
                "lo90": round(float(r["lo90"]), 5),
                "hi90": round(float(r["hi90"]), 5),
                "enrollShare": round(float(r["enroll_share"]), 8),
                "rank": int(r["campus_rank"]),
            }
        )
    return {"world": world_label, "n": len(rows), "rows": rows}


def main() -> None:
    # ---- CONNECTED world: the identified calculator world -------------------
    df, _ = simulate_world(), None
    sections = df.sections
    fit = fit_mixed(sections)
    dm = DifficultyModel.from_fit(fit)

    draws = np.asarray(dm.draws)  # (4000, 30)
    if draws.shape[0] > N_DRAWS_KEEP:
        draws = draws[:N_DRAWS_KEEP]
    # Round to the precision the JSON ships at, then compute the Python parity
    # reference on these SAME rounded draws so the TS reimplementation matches
    # exactly (not merely within Monte-Carlo noise).
    draws = np.round(draws, 5)
    dm.draws = draws

    ci = fit.difficulty_ci()
    diff = fit.difficulty
    courses = list(dm.courses)
    calc = {
        "world": "connected_world (synthetic, identified)",
        "identified": bool(dm.identified),
        "dbar": round(float(dm.dbar), 8),
        "courses": [
            {
                "course": c,
                "dept": dm.course_dept[c],
                "difficulty": round(float(diff[c]), 6),
                "lo90": round(float(ci[c][0]), 6),
                "hi90": round(float(ci[c][1]), 6),
                "enrollWeight": round(float(dm.enroll_weight[c]), 8),
            }
            for c in courses
        ],
    }
    (OUT / "calculator.json").write_text(json.dumps(calc, indent=1))

    # joint draws matrix (rows = draws, cols = courses in `courses` order)
    draws_payload = {
        "courses": courses,
        "nDraws": int(draws.shape[0]),
        "qlo": 5.0,
        "qhi": 95.0,
        "draws": [round_list(row, 5) for row in draws],
    }
    (OUT / "difficulty_draws.json").write_text(json.dumps(draws_payload))

    # ---- league tables ------------------------------------------------------
    league_synth = league_from_fit(fit, "Synthetic connected world (30 courses)")
    (OUT / "league_synth.json").write_text(json.dumps(league_synth, indent=1))

    planted_fit = fit_mixed(make_planted_world().sections)
    league_planted = league_from_fit(
        planted_fit, "Synthetic planted-hard world (32 courses)"
    )
    (OUT / "league_planted.json").write_text(json.dumps(league_planted, indent=1))

    # ---- real UIUC league table (diagnostics only) --------------------------
    uiuc_csv = ROOT / "reports" / "uiuc-difficulty-bayes.csv"
    rows = []
    with uiuc_csv.open() as fh:
        for r in csv.DictReader(fh):
            rows.append(
                {
                    "course": r["course"],
                    "dept": r["dept"],
                    "difficulty": round(float(r["difficulty"]), 5),
                    "lo90": round(float(r["lo90"]), 5),
                    "hi90": round(float(r["hi90"]), 5),
                    "enrollShare": round(float(r["enroll_share"]), 8),
                    "rank": int(r["campus_rank"]),
                }
            )
    league_uiuc = {
        "world": "UIUC (real GitHub mirror, Bayesian fit) — difficulty diagnostics only",
        "n": len(rows),
        "adjustedGpaShipped": False,
        "rows": rows,
    }
    (OUT / "league_uiuc.json").write_text(json.dumps(league_uiuc))

    # ---- parity reference: Python adjusted_gpa on the thinned draws ----------
    example_transcripts = [
        {
            "name": "Balanced STEM year",
            "courses": [
                ["CHEM 104", 3.7],
                ["MATH 105", 3.3],
                ["ECON 103", 3.0],
                ["CHEM 101", 4.0],
            ],
        },
        {
            "name": "All-hard schedule",
            "courses": [
                ["CHEM 104", 3.0],
                ["ECON 107", 2.7],
                ["ECON 104", 3.3],
            ],
        },
        {
            "name": "Single easy course",
            "courses": [["CHEM 107", 3.7]],
        },
    ]
    parity = []
    for t in example_transcripts:
        pf = [(c, float(g)) for c, g in t["courses"]]
        out = adjusted_gpa(pf, dm)
        parity.append(
            {
                "name": t["name"],
                "transcript": t["courses"],
                "raw": round(float(out.raw), 10),
                "adjusted": round(float(out.value), 10),
                "lo90": round(float(out.lo90), 10),
                "hi90": round(float(out.hi90), 10),
            }
        )
    (OUT / "parity_reference.json").write_text(json.dumps(parity, indent=1))

    # ---- identification / honesty caveat facts ------------------------------
    ident = {
        "confounded": {
            "title": "Confounded 2x2 (PHYS 101 in T1 only, PHYS 102 in T2 only)",
            "designRank": "2 / 3 columns",
            "aliasedColumns": ["course[PHYS 102]", "term[T2]"],
            "components": 2,
            "identified": False,
            "forcedContrastWidth": 1.162,
            "medianIdentifiedWidth": 0.1045,
            "widthRatio": 11.12,
            "message": "insufficient overlap to separate difficulty from cohort",
        },
        "real": {
            "title": "Real UIUC fit — adjusted GPAs withheld",
            "slice": "37,851 course-term rows, 3,267 courses, 54 terms (non-COVID)",
            "identified": True,
            "anchors": [
                {
                    "course": "CHEM 232",
                    "label": "organic chemistry",
                    "difficulty": 0.786,
                    "lo90": 0.758,
                    "hi90": 0.814,
                    "rank": 24,
                    "of": 3267,
                    "pAboveDeptMedian": 1.00,
                    "verdict": "PASS",
                },
                {
                    "course": "MATH 447",
                    "label": "real analysis",
                    "difficulty": 0.267,
                    "lo90": 0.142,
                    "hi90": 0.391,
                    "rank": 591,
                    "of": 3267,
                    "deptMedian": 0.393,
                    "pAboveDeptMedian": 0.039,
                    "verdict": "FAIL (below dept median)",
                },
            ],
            "consequence": (
                "One anchor failed, so the real fit is presumed mis-specified for "
                "ranking hardness (selection effects). Per the project's rule, NO "
                "adjusted GPAs are shipped from the real fit — difficulty "
                "diagnostics only. The failing anchor was recorded, not suppressed."
            ),
        },
    }
    (OUT / "identification.json").write_text(json.dumps(ident, indent=1))

    print("Wrote:")
    for p in sorted(OUT.glob("*.json")):
        print(f"  {p.relative_to(ROOT)}  ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
