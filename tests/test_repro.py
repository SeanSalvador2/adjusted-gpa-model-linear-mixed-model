"""O5 — determinism & compute budget."""
from pathlib import Path

import pytest

from gpalmm.cli import REFUSAL_TEXT, fit_dataset, render_report, write_summary_csv

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"


def _summary_bytes(tmp_path, df, method, tag, quick=False):
    fit = fit_dataset(df, method=method, seed=20260708, quick=quick)
    p = write_summary_csv(fit, tmp_path / f"summary-{tag}.csv")
    return p.read_bytes()


def test_o5_frequentist_bitwise_determinism(tmp_path, connected):
    df, _ = connected
    b1 = _summary_bytes(tmp_path, df, "mixed", "m1")
    b2 = _summary_bytes(tmp_path, df, "mixed", "m2")
    assert b1 == b2, "mixed-fit summary CSVs differ between identical runs"
    o1 = _summary_bytes(tmp_path, df, "ols", "o1")
    o2 = _summary_bytes(tmp_path, df, "ols", "o2")
    assert o1 == o2


def test_o5_bayes_bitwise_determinism(tmp_path, connected):
    df, _ = connected
    b1 = _summary_bytes(tmp_path, df, "bayes", "b1", quick=True)
    b2 = _summary_bytes(tmp_path, df, "bayes", "b2", quick=True)
    assert b1 == b2, "PyMC summary CSVs differ despite fixed random_seed"


def test_o5_report_deterministic_and_refusal_rendering(tmp_path):
    p1 = render_report(FIXTURES / "connected_world", tmp_path / "r1")
    p2 = render_report(FIXTURES / "connected_world", tmp_path / "r2")
    assert p1.read_bytes() == p2.read_bytes()
    # identification-failed queries render the refusal, never a point estimate
    r = render_report(FIXTURES / "confounded_2x2", tmp_path / "r3")
    text = r.read_text()
    assert REFUSAL_TEXT in text
    assert "| rank |" not in text, "refused report must not tabulate estimates"


def test_o5_compute_budget(mixed_fit_connected, bayes_fit_connected, durations):
    total = durations["o1_mixed_fit"] + durations["o2_bayes_fit"]
    assert total < 600, f"O1+O2 fits took {total:.0f}s >= 600s"
