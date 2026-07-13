"""Step 0 gate: generator determinism, fixture size, connectivity, planted ranks."""
from pathlib import Path

import numpy as np
import pandas as pd

from gpalmm.synth import (
    CANONICAL_COLUMNS,
    PLANTED_HARD,
    make_confounded_2x2,
    make_planted_world,
    simulate_world,
)
from gpalmm.identify import check_identification

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"


def test_generator_deterministic():
    w1, w2 = simulate_world(), simulate_world()
    pd.testing.assert_frame_equal(w1.sections, w2.sections)
    assert w1.course_effects == w2.course_effects
    assert w1.term_effects == w2.term_effects


def test_canonical_schema():
    for w in [simulate_world(), make_confounded_2x2(), make_planted_world()]:
        for col in CANONICAL_COLUMNS:
            assert col in w.sections.columns
        assert (w.sections["n_gpa"] > 0).all()


def test_connected_world_shape_and_connectivity():
    w = simulate_world()
    assert 200 <= len(w.sections) <= 300
    assert len(w.course_effects) == 30
    assert w.sections["term"].nunique() == 6
    rep = check_identification(w.sections)
    assert rep.n_components == 1 and rep.identified


def test_truth_is_sum_to_zero():
    w = simulate_world()
    assert abs(sum(w.dept_effects.values())) < 1e-4
    assert abs(sum(w.term_effects.values())) < 1e-4
    for d in w.dept_effects:
        within = [e for c, e in w.course_effects.items() if w.course_dept[c] == d]
        assert abs(sum(within)) < 1e-3


def test_planted_courses_in_true_top_decile():
    w = make_planted_world()
    diff = w.course_difficulty
    ranked = sorted(diff, key=diff.get, reverse=True)
    top = max(1, int(len(ranked) * 0.10))
    for name in PLANTED_HARD:
        assert ranked.index(name) + 1 <= top, f"{name} not in true top decile"


def test_fixtures_small_and_committed():
    total = sum(f.stat().st_size for f in FIXTURES.rglob("*") if f.is_file())
    assert total < 2 * 1024 * 1024, "fixtures exceed 2 MB"
    for name in ["connected_world", "confounded_2x2", "planted_hard"]:
        assert (FIXTURES / name / "sections.csv").exists()
        assert (FIXTURES / name / "truth.json").exists()


def test_committed_fixture_matches_generator():
    """The committed connected_world fixture is exactly simulate_world()'s output."""
    w = simulate_world()
    committed = pd.read_csv(
        FIXTURES / "connected_world" / "sections.csv",
        dtype={"term": str, "subject": str, "course_number": str, "dept": str},
    )
    pd.testing.assert_frame_equal(
        w.sections.reset_index(drop=True), committed, check_dtype=False, atol=1e-9
    )
