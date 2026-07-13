export interface CourseDifficulty {
  course: string;
  dept: string;
  difficulty: number;
  lo90: number;
  hi90: number;
  enrollWeight: number;
}

export interface CalculatorData {
  world: string;
  identified: boolean;
  dbar: number;
  courses: CourseDifficulty[];
}

export interface DrawsData {
  courses: string[];
  nDraws: number;
  qlo: number;
  qhi: number;
  draws: number[][];
}

export interface LeagueRow {
  course: string;
  dept: string;
  difficulty: number;
  lo90: number;
  hi90: number;
  enrollShare: number;
  rank: number;
}

export interface LeagueTableData {
  world: string;
  n: number;
  rows: LeagueRow[];
  adjustedGpaShipped?: boolean;
}

export interface ParityCase {
  name: string;
  transcript: [string, number][];
  raw: number;
  adjusted: number;
  lo90: number;
  hi90: number;
}

export interface TranscriptEntry {
  id: string;
  course: string;
  letter: string;
}

export interface AdjustedGpaResult {
  raw: number;
  adjusted: number;
  lo90: number;
  hi90: number;
}
