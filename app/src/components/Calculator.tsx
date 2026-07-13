import { useMemo, useState } from "react";
import { adjustedGpa, letterToPoints, LETTER_GRADES } from "../lib/gpa";
import type {
  CalculatorData,
  DrawsData,
  TranscriptEntry,
} from "../lib/types";
import { IntervalBar } from "./IntervalBar";
import { IconPlus, IconTrash } from "./icons";
import calcData from "../data/calculator.json";
import drawsData from "../data/difficulty_draws.json";

const calc = calcData as CalculatorData;
const draws = drawsData as DrawsData;

const COURSES = [...calc.courses].sort((a, b) =>
  a.course.localeCompare(b.course),
);
const diffByCourse = new Map(calc.courses.map((c) => [c.course, c.difficulty]));

// Contribution axis domain: max |difficulty − Dbar| across the catalogue.
const CONTRIB_DOMAIN =
  COURSES.reduce(
    (m, c) => Math.max(m, Math.abs(c.difficulty - calc.dbar)),
    0,
  ) * 1.05;

let uid = 0;
const seed = (course: string, letter: string): TranscriptEntry => ({
  id: `t${uid++}`,
  course,
  letter,
});

// A GPA scale bar (0–4) with the raw point, the adjusted point, and its 90% band.
function GpaBand({
  raw,
  adjusted,
  lo,
  hi,
}: {
  raw: number;
  adjusted: number;
  lo: number;
  hi: number;
}) {
  const pct = (v: number) => (Math.max(0, Math.min(4, v)) / 4) * 100;
  return (
    <div className="band-wrap" aria-hidden="true">
      <div
        style={{
          position: "relative",
          height: 40,
          borderRadius: 8,
          background: "var(--surface-sunk)",
          border: "1px solid var(--hairline)",
        }}
      >
        {/* 90% band */}
        <span
          style={{
            position: "absolute",
            top: 6,
            bottom: 6,
            left: `${pct(lo)}%`,
            width: `${Math.max(pct(hi) - pct(lo), 0.6)}%`,
            background: "var(--easier-soft)",
            borderRadius: 5,
          }}
        />
        {/* raw marker */}
        <span
          style={{
            position: "absolute",
            top: 2,
            bottom: 2,
            left: `${pct(raw)}%`,
            width: 2,
            background: "var(--ink-3)",
            transform: "translateX(-1px)",
          }}
          title="raw"
        />
        {/* adjusted marker */}
        <span
          style={{
            position: "absolute",
            top: "50%",
            left: `${pct(adjusted)}%`,
            width: 13,
            height: 13,
            borderRadius: "50%",
            background: "var(--easier)",
            border: "2px solid var(--surface)",
            boxShadow: "0 0 0 1px var(--easier)",
            transform: "translate(-50%, -50%)",
          }}
        />
      </div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 11,
          color: "var(--ink-3)",
          fontFamily: "var(--font-mono)",
          marginTop: 4,
        }}
      >
        <span>0.0</span>
        <span>2.0</span>
        <span>4.0</span>
      </div>
    </div>
  );
}

export function Calculator() {
  const [entries, setEntries] = useState<TranscriptEntry[]>(() => [
    seed("CHEM 104", "A-"),
    seed("MATH 105", "B+"),
    seed("ECON 103", "B"),
    seed("CHEM 101", "A"),
  ]);
  const [course, setCourse] = useState(COURSES[0].course);
  const [letter, setLetter] = useState("A");

  const result = useMemo(() => {
    if (entries.length === 0) return null;
    const transcript = entries.map(
      (e) => [e.course, letterToPoints(e.letter)] as [string, number],
    );
    return adjustedGpa(transcript, calc, draws);
  }, [entries]);

  const add = () => {
    setEntries((prev) => [...prev, seed(course, letter)]);
  };
  const remove = (id: string) =>
    setEntries((prev) => prev.filter((e) => e.id !== id));

  const delta = result ? result.adjusted - result.raw : 0;

  return (
    <div className="calc-grid">
      <div className="panel calc-build">
        <h3 style={{ fontSize: "1.05rem", marginBottom: 4 }}>Build a transcript</h3>
        <p style={{ color: "var(--ink-2)", fontSize: 14, margin: "0 0 18px" }}>
          Add courses from the identified synthetic world and pick a letter grade
          for each.
        </p>

        <div className="add-row">
          <div className="field">
            <label htmlFor="course-select">Course</label>
            <select
              id="course-select"
              value={course}
              onChange={(e) => setCourse(e.target.value)}
            >
              {COURSES.map((c) => (
                <option key={c.course} value={c.course}>
                  {c.course} · {c.dept}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="grade-select">Grade</label>
            <select
              id="grade-select"
              value={letter}
              onChange={(e) => setLetter(e.target.value)}
            >
              {LETTER_GRADES.map((g) => (
                <option key={g.letter} value={g.letter}>
                  {g.letter} ({g.points.toFixed(1)})
                </option>
              ))}
            </select>
          </div>
          <button type="button" className="btn btn-primary" onClick={add}>
            <IconPlus /> Add
          </button>
        </div>

        {entries.length === 0 ? (
          <p className="empty">
            Your transcript is empty. Add a course above to compute a GPA.
          </p>
        ) : (
          <ul className="transcript">
            {entries.map((e) => {
              const d = (diffByCourse.get(e.course) ?? 0) - calc.dbar;
              return (
                <li key={e.id} className="t-item">
                  <span className="t-course">{e.course}</span>
                  <span className="t-grade">
                    {e.letter} · {letterToPoints(e.letter).toFixed(1)}
                  </span>
                  <span className="t-contrib">
                    <IntervalBar
                      point={d}
                      lo={d}
                      hi={d}
                      domain={CONTRIB_DOMAIN}
                    />
                  </span>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => remove(e.id)}
                    aria-label={`Remove ${e.course} from transcript`}
                  >
                    <IconTrash />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="panel calc-result">
        <h3 style={{ fontSize: "1.05rem", marginBottom: 16 }}>
          Raw vs difficulty-adjusted
        </h3>

        <div aria-live="polite" aria-atomic="true">
          {result ? (
            <>
              <div className="gpa-pair">
                <div className="gpa-box">
                  <div className="gpa-label">Raw GPA</div>
                  <div className="gpa-value">{result.raw.toFixed(3)}</div>
                </div>
                <div className="gpa-box adjusted">
                  <div className="gpa-label">Adjusted GPA</div>
                  <div className="gpa-value">{result.adjusted.toFixed(3)}</div>
                  <div className="gpa-ci">
                    90% CI [{result.lo90.toFixed(3)}, {result.hi90.toFixed(3)}]
                  </div>
                </div>
              </div>

              <span className={`delta ${delta >= 0 ? "up" : "down"}`}>
                {delta >= 0 ? "+" : ""}
                {delta.toFixed(3)} vs raw{" "}
                {delta >= 0
                  ? "— your courses were harder than average"
                  : "— your courses were easier than average"}
              </span>

              <div style={{ marginTop: 18 }}>
                <GpaBand
                  raw={result.raw}
                  adjusted={result.adjusted}
                  lo={result.lo90}
                  hi={result.hi90}
                />
                <p className="band-caption">
                  The teal dot is the adjusted GPA; the shaded region is its 90%
                  credible interval; the grey tick is the raw GPA. The band is the
                  5th–95th percentile of the adjustment across the model&rsquo;s
                  posterior-style draws.
                </p>
              </div>
            </>
          ) : (
            <p className="empty" style={{ padding: "24px 0" }}>
              Add at least one course to see the adjusted GPA.
            </p>
          )}
        </div>

        <p className="calc-note">
          This calculator runs on the project&rsquo;s <em>identified</em> synthetic
          world, where the identification check passes. On the real UIUC data,{" "}
          <strong>adjusted GPAs were withheld</strong>: one difficulty anchor
          failed, so the fit is presumed mis-specified for ranking hardness. See
          &ldquo;When the model refuses&rdquo; below.
        </p>
      </div>
    </div>
  );
}
