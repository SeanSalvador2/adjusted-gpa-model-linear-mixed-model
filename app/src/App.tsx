import { useEffect, useState } from "react";
import { LeagueTable } from "./components/LeagueTable";
import { Calculator } from "./components/Calculator";
import { Honesty } from "./components/Honesty";
import { IconGauge, IconMoon, IconSun } from "./components/icons";

type Theme = "light" | "dark";
type Tab = "league" | "calculator";

function initialTheme(): Theme | null {
  const saved = localStorage.getItem("theme");
  return saved === "light" || saved === "dark" ? saved : null;
}

function useTheme() {
  const [theme, setTheme] = useState<Theme | null>(initialTheme);

  useEffect(() => {
    const root = document.documentElement;
    if (theme) root.setAttribute("data-theme", theme);
    else root.removeAttribute("data-theme");
  }, [theme]);

  const resolved: Theme =
    theme ??
    (window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light");

  const toggle = () => {
    const next: Theme = resolved === "dark" ? "light" : "dark";
    setTheme(next);
    localStorage.setItem("theme", next);
  };

  return { resolved, toggle };
}

export default function App() {
  const { resolved, toggle } = useTheme();
  const [tab, setTab] = useState<Tab>("league");

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to main content
      </a>

      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-mark" style={{ color: "var(--easier)" }}>
              <IconGauge size={22} />
            </span>
            <div style={{ minWidth: 0 }}>
              <div className="brand-name">Course Difficulty &amp; Adjusted-GPA Explorer</div>
              <div className="brand-sub">
                hierarchical mixed model · 90% intervals · refuses when unidentified
              </div>
            </div>
          </div>
          <button
            type="button"
            className="theme-toggle"
            onClick={toggle}
            aria-label={`Switch to ${resolved === "dark" ? "light" : "dark"} theme`}
          >
            {resolved === "dark" ? <IconSun /> : <IconMoon />}
            {resolved === "dark" ? "Light" : "Dark"}
          </button>
        </div>
      </header>

      <div className="shell">
        <section className="hero" aria-labelledby="hero-title" style={{ borderBottom: "none" }}>
          <p className="hero-eyebrow">Difficulty-adjusted GPA · hierarchical linear mixed model</p>
          <h1 id="hero-title">
            Is the course <span className="em">hard</span>,<br />
            or was the cohort <span className="em cool">weak</span>?
          </h1>
          <p className="hero-lede">
            A hierarchical mixed model reads section-level mean GPAs and estimates
            each course&rsquo;s difficulty — always with a 90% credible interval,
            and only when the data can actually separate a hard course from a weak
            cohort. When it can&rsquo;t, it refuses.
          </p>
          <div className="hero-formula">
            ȳ = μ + dept + <span style={{ color: "var(--easier)" }}>course</span> +{" "}
            term + ε &nbsp;·&nbsp; D<sub>c</sub> = −(dept + course)
          </div>

          <div className="axis-legend" aria-hidden="true">
            <div className="axis-legend-track">
              <span className="axis-legend-zero" />
            </div>
            <div className="axis-legend-labels">
              <span className="easier">← easier than dept</span>
              <span>0 · dept average</span>
              <span className="harder">harder than dept →</span>
            </div>
          </div>

          <div className="banner" role="note">
            <span className="banner-icon" aria-hidden="true">
              <IconGauge size={22} />
            </span>
            <div>
              <div className="banner-title">The honesty rule, up front</div>
              <div className="banner-body">
                On the real UIUC data the model ships difficulty diagnostics but{" "}
                <strong>withholds adjusted GPAs</strong> — one anchor course
                (MATH&nbsp;447) failed its check, so the fit is presumed
                mis-specified for ranking hardness. The calculator below therefore
                runs on the identified <em>synthetic</em> world.
              </div>
            </div>
          </div>
        </section>

        <main id="main">
          <section aria-labelledby="explore-title">
            <div className="section-head">
              <p className="section-kicker">Explore</p>
              <h2 id="explore-title">
                {tab === "league"
                  ? "Difficulty league table"
                  : "Adjusted-GPA calculator"}
              </h2>
              <p>
                {tab === "league"
                  ? "Every course as a point estimate and a 90% credible interval on the shared harder/easier axis. Search, then sort by any column."
                  : "Build a transcript and compare raw GPA against the difficulty-adjusted GPA, with the adjustment’s 90% uncertainty band."}
              </p>
            </div>

            <div className="tabs" role="tablist" aria-label="Explorer tools">
              <button
                role="tab"
                id="tab-league"
                aria-selected={tab === "league"}
                aria-controls="panel-league"
                className="tab"
                onClick={() => setTab("league")}
              >
                Difficulty league table
              </button>
              <button
                role="tab"
                id="tab-calc"
                aria-selected={tab === "calculator"}
                aria-controls="panel-calc"
                className="tab"
                onClick={() => setTab("calculator")}
              >
                Adjusted-GPA calculator
              </button>
            </div>

            {tab === "league" ? (
              <div id="panel-league" role="tabpanel" aria-labelledby="tab-league">
                <LeagueTable />
              </div>
            ) : (
              <div id="panel-calc" role="tabpanel" aria-labelledby="tab-calc">
                <Calculator />
              </div>
            )}
          </section>

          <section aria-labelledby="honesty-title">
            <div className="section-head">
              <p className="section-kicker">Identification</p>
              <h2 id="honesty-title">When the model refuses</h2>
              <p>
                The method&rsquo;s defining feature is knowing its own limits: it
                declines to answer when difficulty can&rsquo;t be separated from
                cohort, and it withholds adjusted GPAs when its anchors fail.
              </p>
            </div>
            <Honesty />
          </section>
        </main>

        <footer className="footer">
          <p>
            Built on the <code>adjusted-gpa-irt</code> project. Numbers are the
            model&rsquo;s real exported output: the synthetic worlds come from the
            deterministic <code>simulate_world()</code> fixtures fitted with{" "}
            <code>statsmodels</code> MixedLM; the UIUC league table is the
            committed Bayesian fit (<code>reports/uiuc-difficulty-bayes.csv</code>
            ). Adjusted GPAs are computed client-side and asserted against the
            Python reference in <code>vitest</code>.
          </p>
        </footer>
      </div>
    </>
  );
}
