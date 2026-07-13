"""O3 — identification flag and refusal (PLAN Part 2).

(a) confounded 2x2 fixture => identified == False for course-vs-term, report
    names the aliased columns/components.
(b) connected fixture => identified == True for all blocks.
(c) the verdict is derived from a real rank computation: rank(X) < ncols on
    the 2x2, matches an independent rank computation, and FLIPS when one
    bridging section is added (the minimal fix from EXPLAINER s4).
(d) behavioral backstop: fit() and adjusted_gpa() refuse unless force=True;
    forced Bayesian intervals on the confounded contrast are >= 3x wider than
    the same contrasts on the connected fixture.
"""
import numpy as np
import pytest

from gpalmm.adjust import DifficultyModel, adjusted_gpa
from gpalmm.identify import (
    IdentificationError,
    build_design,
    check_identification,
)
from gpalmm.models.bayes import fit_bayes
from gpalmm.models.mixed import fit_mixed
from gpalmm.models.ols import fit_ols


def test_o3a_confounded_flagged(confounded):
    df, _ = confounded
    rep = check_identification(df)
    assert rep.identified is False
    assert rep.blocks["course_vs_term"] is False
    # report names the aliased columns and the components
    assert rep.aliased_columns, "aliased columns must be named"
    joined = " ".join(rep.aliased_columns) + " ".join(rep.messages)
    assert "PHYS 102" in joined or "course[PHYS 102]" in joined
    assert rep.n_components == 2
    comp_courses = sorted(tuple(sorted(c["courses"])) for c in rep.components)
    assert comp_courses == [("PHYS 101",), ("PHYS 102",)]


def test_o3b_connected_identified(connected):
    df, _ = connected
    rep = check_identification(df)
    assert rep.identified is True
    assert all(rep.blocks.values())
    assert rep.n_components == 1


def test_o3c_rank_diagnostic_is_real(confounded):
    df, _ = confounded
    X, names = build_design(df)
    rank = int(np.linalg.matrix_rank(X))
    assert rank < X.shape[1], "2x2 design must be rank-deficient"
    rep = check_identification(df)
    assert rep.rank == rank and rep.n_cols == X.shape[1]

    # the verdict is DERIVED, not hard-coded: one bridging section (PHYS 101
    # offered in T2 as well) restores full rank and flips the verdict
    bridge = df.iloc[[0]].assign(term="T2", section_id="bridge-00")
    df2 = __import__("pandas").concat([df, bridge], ignore_index=True)
    X2, _ = build_design(df2)
    assert int(np.linalg.matrix_rank(X2)) == X2.shape[1]
    rep2 = check_identification(df2)
    assert rep2.identified is True and rep2.n_components == 1


def test_o3d_fit_refusal(confounded):
    df, _ = confounded
    for fitter in (fit_ols, fit_mixed):
        with pytest.raises(IdentificationError):
            fitter(df)
    with pytest.raises(IdentificationError):
        fit_bayes(df)  # refusal happens before any sampling


def test_o3d_adjusted_gpa_refusal(bayes_fit_confounded_forced):
    dm = DifficultyModel.from_fit(bayes_fit_confounded_forced)
    dm.forced = False  # simulate a user-facing (non-debug) path
    with pytest.raises(IdentificationError):
        adjusted_gpa([("PHYS 101", 3.3)], dm)
    # force=True is allowed for interactive debugging, and still has intervals
    out = adjusted_gpa([("PHYS 101", 3.3)], dm, force=True)
    assert out.lo90 <= out.value <= out.hi90


def test_o3d_forced_intervals_honestly_wide(
    bayes_fit_confounded_forced, bayes_fit_connected
):
    """The model may be forced to run, but it may not invent precision."""
    conf = bayes_fit_confounded_forced
    i, j = conf.courses.index("PHYS 101"), conf.courses.index("PHYS 102")
    contrast = conf.difficulty_draws[:, i] - conf.difficulty_draws[:, j]
    w_conf = np.percentile(contrast, 95) - np.percentile(contrast, 5)

    conn = bayes_fit_connected
    D = conn.difficulty_draws
    widths = []
    for a in range(len(conn.courses)):
        for b in range(a + 1, len(conn.courses)):
            d = D[:, a] - D[:, b]
            widths.append(np.percentile(d, 95) - np.percentile(d, 5))
    assert w_conf >= 3.0 * float(np.median(widths)), (
        f"forced confounded width {w_conf:.3f} vs connected median {np.median(widths):.3f}"
    )
