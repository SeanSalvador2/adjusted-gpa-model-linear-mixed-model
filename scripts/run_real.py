"""Standalone real-data analysis (same computation as `make test-real`'s
fixture): fits the documented UIUC slice, writes reports/real_metrics.json and
reports/uiuc-difficulty-bayes.csv, prints anchor stats.

    OMP_NUM_THREADS=2 .venv/bin/python scripts/run_real.py
"""
import json

from gpalmm.data.real_analysis import ANCHORS, PARQUET, run_real_analysis

if __name__ == "__main__":
    if not PARQUET.exists():
        raise SystemExit(f"{PARQUET} missing — run `make fetch` first (desktop-gated)")
    mixed, bayes = run_real_analysis(PARQUET)
    metrics = json.loads((PARQUET.parents[2] / "reports" / "real_metrics.json").read_text())
    print(json.dumps(metrics, indent=1, sort_keys=True))
