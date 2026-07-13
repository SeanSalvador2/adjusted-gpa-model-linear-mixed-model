"""Synthetic world generator + fixture writer (PLAN Part 4 / Part 3).

The generative model (PLAN Part 4):

    mean_gpa(section s) = mu + dept_{d(s)} + course_{c(s)} + term_{t(s)} + eps_s
    eps_s ~ Normal(0, sigma / sqrt(n_s))

where n_s is the section enrollment.  All effect blocks are stored in the
identified (sum-to-zero) parameterization:

  * dept effects sum to zero across departments (their mean is folded into mu),
  * course effects sum to zero *within each department* (dept-wise means are
    folded into the dept effects),
  * term effects sum to zero across terms.

This makes truth.json directly comparable to re-centered estimates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = ["term", "subject", "course_number", "section_id", "n_gpa", "mean_gpa"]


@dataclass
class WorldConfig:
    """Configuration for the connected synthetic world (O1/O2 fixture)."""

    depts: tuple[str, ...] = ("CHEM", "MATH", "ECON")
    courses_per_dept: int = 10
    terms: tuple[str, ...] = ("F21", "S22", "F22", "S23", "F23", "S24")
    mu: float = 3.05
    sigma: float = 0.60            # per-student grade SD -> section noise sigma/sqrt(n)
    dept_sd: float = 0.18
    course_sd: float = 0.35
    term_sd: float = 0.12
    min_terms_per_course: int = 4  # each course offered in >= this many terms (connectivity)
    max_terms_per_course: int = 6
    p_second_section: float = 0.35
    n_min: int = 15
    n_max: int = 240
    seed: int = 20260708
    # planted notorious courses: name -> true course effect (easiness, i.e. NEGATIVE = hard)
    planted: dict[str, float] = field(default_factory=dict)


@dataclass
class World:
    """A simulated world: section table + ground-truth parameters."""

    sections: pd.DataFrame        # canonical schema + dept column
    mu: float
    sigma: float
    dept_effects: dict[str, float]
    course_effects: dict[str, float]   # sum-to-zero within dept (easiness scale)
    course_dept: dict[str, str]
    term_effects: dict[str, float]
    config: WorldConfig

    @property
    def course_difficulty(self) -> dict[str, float]:
        """True campus difficulty D_c = -(dept_{d(c)} + course_c) (PLAN Part 4)."""
        return {
            c: -(self.dept_effects[self.course_dept[c]] + e)
            for c, e in self.course_effects.items()
        }


def _course_name(dept: str, i: int) -> str:
    return f"{dept} {100 + i}"


def simulate_world(config: WorldConfig | None = None) -> World:
    """Simulate the connected world of PLAN Part 4 with known parameters."""
    cfg = config or WorldConfig()
    rng = np.random.default_rng(cfg.seed)

    # --- draw effects -----------------------------------------------------
    dept_eff = rng.normal(0.0, cfg.dept_sd, size=len(cfg.depts))
    dept_eff -= dept_eff.mean()  # sum-to-zero; mean folded into mu conceptually
    dept_effects = dict(zip(cfg.depts, dept_eff.round(6)))

    course_dept: dict[str, str] = {}
    course_effects: dict[str, float] = {}
    for dept in cfg.depts:
        names = [_course_name(dept, i) for i in range(1, cfg.courses_per_dept + 1)]
        eff = rng.normal(0.0, cfg.course_sd, size=len(names))
        for name, e in zip(names, eff):
            course_dept[name] = dept
            course_effects[name] = float(e)

    # planted notorious courses override the drawn effect (O6a fixture)
    for name, eff_val in cfg.planted.items():
        dept = name.split()[0]
        if dept not in cfg.depts:
            raise ValueError(f"planted course {name!r} has unknown dept {dept!r}")
        course_dept[name] = dept
        course_effects[name] = float(eff_val)

    # re-center course effects within dept (sum-to-zero), folding means into dept
    for dept in cfg.depts:
        names = [c for c, d in course_dept.items() if d == dept]
        m = float(np.mean([course_effects[c] for c in names]))
        for c in names:
            course_effects[c] = round(course_effects[c] - m, 6)
        dept_effects[dept] = round(dept_effects[dept] + m, 6)
    # re-center dept effects (fold overall mean into mu)
    dm = float(np.mean(list(dept_effects.values())))
    dept_effects = {d: round(v - dm, 6) for d, v in dept_effects.items()}
    mu = round(cfg.mu + dm, 6)

    term_eff = rng.normal(0.0, cfg.term_sd, size=len(cfg.terms))
    term_eff -= term_eff.mean()
    term_effects = dict(zip(cfg.terms, np.round(term_eff, 6)))

    # --- lay out sections --------------------------------------------------
    rows = []
    for course in course_dept:
        k = int(rng.integers(cfg.min_terms_per_course, cfg.max_terms_per_course + 1))
        offered = rng.choice(len(cfg.terms), size=k, replace=False)
        for ti in sorted(offered):
            term = cfg.terms[ti]
            n_sections = 1 + int(rng.random() < cfg.p_second_section)
            for sec in range(n_sections):
                n_s = int(rng.integers(cfg.n_min, cfg.n_max + 1))
                subject, number = course.split()
                dept = course_dept[course]
                latent = (
                    mu
                    + dept_effects[dept]
                    + course_effects[course]
                    + term_effects[term]
                )
                ybar = latent + rng.normal(0.0, cfg.sigma / np.sqrt(n_s))
                rows.append(
                    {
                        "term": term,
                        "subject": subject,
                        "course_number": number,
                        "section_id": f"{course.replace(' ', '')}-{term}-{sec:02d}",
                        "n_gpa": n_s,
                        "mean_gpa": round(float(ybar), 6),
                        "dept": dept,
                    }
                )
    sections = pd.DataFrame(rows)
    return World(
        sections=sections,
        mu=mu,
        sigma=cfg.sigma,
        dept_effects=dept_effects,
        course_effects=course_effects,
        course_dept=course_dept,
        term_effects=term_effects,
        config=cfg,
    )


def make_confounded_2x2(seed: int = 7, n_sections_each: int = 3) -> World:
    """The hand-workable impossible example (PLAN Part 3, EXPLAINER Part 11 s4).

    Course PHYS 101 appears ONLY in term T1; PHYS 102 ONLY in term T2.
    Course-vs-term contrasts are not identified: (course, term) pairs
    (a, b) and (a + delta, b - delta) generate identical data.
    """
    rng = np.random.default_rng(seed)
    mu, sigma = 3.0, 0.6
    course_effects = {"PHYS 101": -0.25, "PHYS 102": 0.25}
    term_effects = {"T1": -0.10, "T2": 0.10}
    dept_effects = {"PHYS": 0.0}
    rows = []
    for course, term in [("PHYS 101", "T1"), ("PHYS 102", "T2")]:
        for sec in range(n_sections_each):
            n_s = int(rng.integers(30, 120))
            latent = mu + course_effects[course] + term_effects[term]
            ybar = latent + rng.normal(0.0, sigma / np.sqrt(n_s))
            subject, number = course.split()
            rows.append(
                {
                    "term": term,
                    "subject": subject,
                    "course_number": number,
                    "section_id": f"{course.replace(' ', '')}-{term}-{sec:02d}",
                    "n_gpa": n_s,
                    "mean_gpa": round(float(ybar), 6),
                    "dept": "PHYS",
                }
            )
    cfg = WorldConfig(depts=("PHYS",), courses_per_dept=2, terms=("T1", "T2"), seed=seed)
    return World(
        sections=pd.DataFrame(rows),
        mu=mu,
        sigma=sigma,
        dept_effects=dept_effects,
        course_effects=course_effects,
        course_dept={"PHYS 101": "PHYS", "PHYS 102": "PHYS"},
        term_effects=term_effects,
        config=cfg,
    )


# planted notorious courses (O6a): true difficulty in the TOP DECILE of the
# fixture => course effect (easiness) strongly negative.  With course_sd=0.35
# the drawn effects live in roughly [-0.8, 0.8]; -1.0 sits in the top decile
# of |difficulty| with margin, verified by scripts/sanity_planted.py.
PLANTED_HARD = {"CHEM 232": -1.00, "MATH 447": -0.95}


def make_planted_world(seed: int = 20260709) -> World:
    """Connected world + planted top-decile-difficulty CHEM 232 / MATH 447."""
    cfg = WorldConfig(seed=seed, planted=dict(PLANTED_HARD))
    return simulate_world(cfg)


# ---------------------------------------------------------------------------
# fixture I/O
# ---------------------------------------------------------------------------

def write_fixture(world: World, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    world.sections.to_csv(out / "sections.csv", index=False)
    truth = {
        "mu": world.mu,
        "sigma": world.sigma,
        "dept_effects": world.dept_effects,
        "course_effects": world.course_effects,
        "course_dept": world.course_dept,
        "term_effects": world.term_effects,
        "seed": world.config.seed,
        "planted": dict(world.config.planted),
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1, sort_keys=True))


def load_fixture(fixture_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    fixture_dir = Path(fixture_dir)
    df = pd.read_csv(
        fixture_dir / "sections.csv",
        dtype={"term": str, "subject": str, "course_number": str, "dept": str},
    )
    truth = json.loads((fixture_dir / "truth.json").read_text())
    return df, truth


def course_of(df: pd.DataFrame) -> pd.Series:
    """Canonical course key 'SUBJ NUM' for a canonical-schema frame."""
    return df["subject"].astype(str) + " " + df["course_number"].astype(str)


def fixtures_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "fixtures"


def build_all_fixtures(root: str | Path | None = None) -> dict[str, Path]:
    root = Path(root) if root is not None else fixtures_root()
    made = {}
    for name, world in [
        ("connected_world", simulate_world()),
        ("confounded_2x2", make_confounded_2x2()),
        ("planted_hard", make_planted_world()),
    ]:
        write_fixture(world, root / name)
        made[name] = root / name
    return made


if __name__ == "__main__":
    for name, path in build_all_fixtures().items():
        df, truth = load_fixture(path)
        print(f"{name}: {len(df)} sections, {df.pipe(course_of).nunique()} courses -> {path}")
