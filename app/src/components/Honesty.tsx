import identData from "../data/identification.json";
import { IntervalBar } from "./IntervalBar";
import { IconWarn } from "./icons";

interface Anchor {
  course: string;
  label: string;
  difficulty: number;
  lo90: number;
  hi90: number;
  rank: number;
  of: number;
  deptMedian?: number;
  pAboveDeptMedian: number;
  verdict: string;
}
interface Ident {
  confounded: {
    title: string;
    designRank: string;
    aliasedColumns: string[];
    components: number;
    forcedContrastWidth: number;
    medianIdentifiedWidth: number;
    widthRatio: number;
    message: string;
  };
  real: {
    title: string;
    slice: string;
    anchors: Anchor[];
    consequence: string;
  };
}

const ident = identData as Ident;

export function Honesty() {
  const anchorDomain =
    Math.max(...ident.real.anchors.map((a) => a.hi90)) * 1.1;

  return (
    <div className="honesty-grid">
      <div className="panel hcard">
        <span className="hcard-tag refuse">
          <IconWarn size={14} /> Refused before fitting
        </span>
        <h3>Hard course, or weak cohort? Sometimes the data can&rsquo;t say.</h3>
        <p>
          If a course is only ever offered in one term, its difficulty is
          perfectly tangled with that term&rsquo;s cohort. The identification
          check runs before every fit and refuses rather than inventing a number.
        </p>
        <p className="quote">&ldquo;{ident.confounded.message}.&rdquo;</p>
        <p style={{ fontSize: 13.5 }}>
          Example — <strong>{ident.confounded.title}</strong>. The design matrix
          is rank-deficient, so course and term effects are aliased and every
          fitter raises an <code>IdentificationError</code>.
        </p>
        <dl>
          <dt>Design rank</dt>
          <dd>{ident.confounded.designRank}</dd>
          <dt>Aliased columns</dt>
          <dd>{ident.confounded.aliasedColumns.join(", ")}</dd>
          <dt>Course–term components</dt>
          <dd>{ident.confounded.components}</dd>
          <dt>Forced-fit CI width</dt>
          <dd>{ident.confounded.forcedContrastWidth.toFixed(3)}</dd>
          <dt>vs. median identified</dt>
          <dd>{ident.confounded.medianIdentifiedWidth.toFixed(3)}</dd>
          <dt>Width blow-up</dt>
          <dd>{ident.confounded.widthRatio.toFixed(2)}×</dd>
        </dl>
      </div>

      <div className="panel hcard">
        <span className="hcard-tag withheld">
          <IconWarn size={14} /> Withheld on real data
        </span>
        <h3>{ident.real.title}</h3>
        <p>
          The real UIUC slice ({ident.real.slice}) <em>is</em> identified, and
          difficulty diagnostics ship. But the honesty check goes further: two
          notoriously hard anchor courses must land where theory expects.
        </p>

        {ident.real.anchors.map((a) => {
          const pass = a.verdict.startsWith("PASS");
          return (
            <div className="anchor-row" key={a.course}>
              <div className="anchor-name">
                {a.course}
                <small>{a.label}</small>
              </div>
              <div>
                <IntervalBar
                  point={a.difficulty}
                  lo={a.lo90}
                  hi={a.hi90}
                  domain={anchorDomain}
                />
                <div
                  className="mono"
                  style={{ fontSize: 12, color: "var(--ink-2)", marginTop: 4 }}
                >
                  D {a.difficulty > 0 ? "+" : ""}
                  {a.difficulty.toFixed(3)} · rank {a.rank}/{a.of} · P(&gt; dept
                  median) {a.pAboveDeptMedian.toFixed(2)}
                </div>
              </div>
              <span className={`verdict ${pass ? "pass" : "fail"}`}>
                {pass ? "PASS" : "FAIL"}
              </span>
            </div>
          );
        })}

        <p style={{ fontSize: 13.5, marginTop: 16 }}>{ident.real.consequence}</p>
      </div>
    </div>
  );
}
