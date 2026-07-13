// Difficulty-adjusted GPA — a faithful TypeScript port of gpalmm.adjust.adjusted_gpa.
//
// Adjusted GPA of a transcript {(c_i, g_i)}:
//     adj = mean_i ( g_i + (D_{c_i} - Dbar) )
// where D_c is the campus difficulty of course c and Dbar the enrollment-weighted
// campus mean difficulty. The 90% band is the 5th/95th percentile of the same
// expression evaluated per posterior-style draw (the model ships joint draws so
// the per-course uncertainties stay correlated). The point estimate is clamped
// inside the band exactly as the Python reference does.

import type { CalculatorData, DrawsData, AdjustedGpaResult } from "./types";

// Standard US 4.0 letter-grade → grade-point map.
export const LETTER_GRADES: { letter: string; points: number }[] = [
  { letter: "A", points: 4.0 },
  { letter: "A-", points: 3.7 },
  { letter: "B+", points: 3.3 },
  { letter: "B", points: 3.0 },
  { letter: "B-", points: 2.7 },
  { letter: "C+", points: 2.3 },
  { letter: "C", points: 2.0 },
  { letter: "C-", points: 1.7 },
  { letter: "D+", points: 1.3 },
  { letter: "D", points: 1.0 },
  { letter: "D-", points: 0.7 },
  { letter: "F", points: 0.0 },
];

const POINTS = new Map(LETTER_GRADES.map((g) => [g.letter, g.points]));

export function letterToPoints(letter: string): number {
  const p = POINTS.get(letter);
  if (p === undefined) throw new Error(`unknown letter grade: ${letter}`);
  return p;
}

// numpy.percentile with the default "linear" interpolation, on a copy of `values`.
export function percentileLinear(values: number[], q: number): number {
  if (values.length === 0) throw new Error("percentile of empty array");
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 1) return sorted[0];
  const rank = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return sorted[lo];
  const frac = rank - lo;
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

export function mean(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

/**
 * Adjusted GPA with a 90% interval.
 * @param transcript array of [courseCode, gradePoints]
 * @param calc       point difficulties + enrollment weights + Dbar
 * @param draws      joint difficulty draws (rows = draws, cols = draws.courses)
 */
export function adjustedGpa(
  transcript: [string, number][],
  calc: CalculatorData,
  draws: DrawsData,
): AdjustedGpaResult {
  if (transcript.length === 0) throw new Error("empty transcript");

  const diffByCourse = new Map(calc.courses.map((c) => [c.course, c.difficulty]));
  for (const [course] of transcript) {
    if (!diffByCourse.has(course)) throw new Error(`unknown course: ${course}`);
  }

  const grades = transcript.map(([, g]) => g);
  const raw = mean(grades);

  // Point estimate: mean_i(g_i + D_ci - Dbar), using the shipped Dbar.
  const dbar = calc.dbar;
  const value = mean(
    transcript.map(([c, g]) => g + (diffByCourse.get(c) as number) - dbar),
  );

  // Interval: evaluate per draw. Dbar_draws = draws · enrollmentWeights.
  const colIndex = new Map(draws.courses.map((c, i) => [c, i]));
  const weights = draws.courses.map((c) => {
    const cd = calc.courses.find((x) => x.course === c);
    return cd ? cd.enrollWeight : 0;
  });
  const idx = transcript.map(([c]) => colIndex.get(c) as number);

  const adjDraws = draws.draws.map((row) => {
    let dbarDraw = 0;
    for (let j = 0; j < row.length; j++) dbarDraw += row[j] * weights[j];
    let acc = 0;
    for (let k = 0; k < transcript.length; k++) {
      acc += grades[k] + row[idx[k]] - dbarDraw;
    }
    return acc / transcript.length;
  });

  const lo = percentileLinear(adjDraws, draws.qlo);
  const hi = percentileLinear(adjDraws, draws.qhi);

  return {
    raw,
    adjusted: value,
    lo90: Math.min(lo, value),
    hi90: Math.max(hi, value),
  };
}
