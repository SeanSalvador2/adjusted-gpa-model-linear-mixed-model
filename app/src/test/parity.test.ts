import { describe, it, expect } from "vitest";
import { adjustedGpa } from "../lib/gpa";
import calc from "../data/calculator.json";
import draws from "../data/difficulty_draws.json";
import parity from "../data/parity_reference.json";
import type { CalculatorData, DrawsData, ParityCase } from "../lib/types";

// The TS adjusted-GPA computation must match the Python reference
// (gpalmm.adjust.adjusted_gpa) that produced parity_reference.json, for every
// example transcript — point estimate AND the 90% band endpoints.
describe("adjusted-GPA parity with the Python reference", () => {
  const cases = parity as ParityCase[];

  it("reproduces every reference transcript to 1e-4", () => {
    for (const c of cases) {
      const out = adjustedGpa(
        c.transcript,
        calc as CalculatorData,
        draws as DrawsData,
      );
      expect(out.raw, `${c.name} raw`).toBeCloseTo(c.raw, 4);
      expect(out.adjusted, `${c.name} adjusted`).toBeCloseTo(c.adjusted, 4);
      expect(out.lo90, `${c.name} lo90`).toBeCloseTo(c.lo90, 4);
      expect(out.hi90, `${c.name} hi90`).toBeCloseTo(c.hi90, 4);
    }
  });

  it("keeps the point estimate inside the 90% band", () => {
    for (const c of cases) {
      const out = adjustedGpa(
        c.transcript,
        calc as CalculatorData,
        draws as DrawsData,
      );
      expect(out.lo90).toBeLessThanOrEqual(out.adjusted + 1e-12);
      expect(out.hi90).toBeGreaterThanOrEqual(out.adjusted - 1e-12);
    }
  });
});
