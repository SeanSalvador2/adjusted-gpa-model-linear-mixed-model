import {
  useDeferredValue,
  useMemo,
  useState,
} from "react";
import type { LeagueRow, LeagueTableData } from "../lib/types";
import { IntervalBar } from "./IntervalBar";
import uiuc from "../data/league_uiuc.json";
import synth from "../data/league_synth.json";
import planted from "../data/league_planted.json";

const WORLDS: { id: string; label: string; data: LeagueTableData }[] = [
  { id: "uiuc", label: "UIUC (real)", data: uiuc as LeagueTableData },
  { id: "synth", label: "Synthetic", data: synth as LeagueTableData },
  { id: "planted", label: "Planted-hard", data: planted as LeagueTableData },
];

type SortKey = "rank" | "course" | "difficulty" | "ciWidth" | "enrollShare";
type Dir = "asc" | "desc";

const PAGE = 50;
const ciWidth = (r: LeagueRow) => r.hi90 - r.lo90;

function compare(a: LeagueRow, b: LeagueRow, key: SortKey): number {
  switch (key) {
    case "course":
      return a.course.localeCompare(b.course);
    case "difficulty":
      return a.difficulty - b.difficulty;
    case "ciWidth":
      return ciWidth(a) - ciWidth(b);
    case "enrollShare":
      return a.enrollShare - b.enrollShare;
    case "rank":
    default:
      return a.rank - b.rank;
  }
}

export function LeagueTable() {
  const [worldId, setWorldId] = useState("uiuc");
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("difficulty");
  const [dir, setDir] = useState<Dir>("desc");
  const [page, setPage] = useState(0);

  const world = WORLDS.find((w) => w.id === worldId)!;
  const deferredQuery = useDeferredValue(query);

  const domain = useMemo(() => {
    const m = world.data.rows.reduce(
      (acc, r) => Math.max(acc, Math.abs(r.lo90), Math.abs(r.hi90)),
      0,
    );
    return m * 1.02 || 1;
  }, [world]);

  const rows = useMemo(() => {
    const q = deferredQuery.trim().toLowerCase();
    const filtered = q
      ? world.data.rows.filter(
          (r) =>
            r.course.toLowerCase().includes(q) ||
            r.dept.toLowerCase().includes(q),
        )
      : world.data.rows;
    const sorted = filtered
      .slice()
      .sort((a, b) => (dir === "asc" ? 1 : -1) * compare(a, b, sortKey));
    return sorted;
  }, [world, deferredQuery, sortKey, dir]);

  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE));
  const safePage = Math.min(page, pageCount - 1);
  const shown = rows.slice(safePage * PAGE, safePage * PAGE + PAGE);

  function onSort(key: SortKey, defaultDir: Dir) {
    if (key === sortKey) {
      setDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setDir(defaultDir);
    }
    setPage(0);
  }

  function ariaSort(key: SortKey): "ascending" | "descending" | "none" {
    if (key !== sortKey) return "none";
    return dir === "asc" ? "ascending" : "descending";
  }

  const caret = (key: SortKey) =>
    key !== sortKey ? "↕" : dir === "asc" ? "↑" : "↓";

  const changeWorld = (id: string) => {
    setWorldId(id);
    setPage(0);
  };

  return (
    <div>
      <div className="controls-row">
        <div className="field">
          <span className="field-label" id="world-label">
            World
          </span>
          <div className="seg" role="group" aria-labelledby="world-label">
            {WORLDS.map((w) => (
              <button
                key={w.id}
                type="button"
                aria-pressed={w.id === worldId}
                onClick={() => changeWorld(w.id)}
              >
                {w.label}
              </button>
            ))}
          </div>
        </div>
        <div className="field" style={{ flex: "1 1 240px", minWidth: 200 }}>
          <label htmlFor="league-search">Search course or department</label>
          <input
            id="league-search"
            type="search"
            placeholder="e.g. CHEM 232, MATH, PHYS…"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setPage(0);
            }}
            autoComplete="off"
          />
        </div>
      </div>

      <div className="table-meta">
        <span>
          {rows.length === world.data.rows.length ? (
            <>
              <strong className="mono">{world.data.rows.length}</strong> courses
            </>
          ) : (
            <>
              <strong className="mono">{rows.length}</strong> of{" "}
              <span className="mono">{world.data.rows.length}</span> courses match
            </>
          )}
          {" · positive = harder than its department, negative = easier"}
        </span>
        {pageCount > 1 && (
          <span className="mono">
            page {safePage + 1}/{pageCount}
          </span>
        )}
      </div>

      <div className="table-scroll" tabIndex={0} role="region" aria-label="Difficulty league table (scrollable)">
        <table className="league">
          <caption className="sr-only">
            Estimated course difficulty for {world.data.world}. Positive
            difficulty means the course grades harder than typical for its
            department. Each row shows the point estimate and its 90% credible
            interval.
          </caption>
          <thead>
            <tr>
              <th
                className="sortable col-right"
                aria-sort={ariaSort("rank")}
                scope="col"
              >
                <button type="button" onClick={() => onSort("rank", "asc")}>
                  Rank <span className="sort-caret">{caret("rank")}</span>
                </button>
              </th>
              <th className="sortable" aria-sort={ariaSort("course")} scope="col">
                <button type="button" onClick={() => onSort("course", "asc")}>
                  Course <span className="sort-caret">{caret("course")}</span>
                </button>
              </th>
              <th className="plain" scope="col">
                Dept
              </th>
              <th
                className="sortable"
                aria-sort={ariaSort("difficulty")}
                scope="col"
                style={{ minWidth: 200 }}
              >
                <button
                  type="button"
                  onClick={() => onSort("difficulty", "desc")}
                >
                  Difficulty (harder → )
                  <span className="sort-caret">{caret("difficulty")}</span>
                </button>
              </th>
              <th
                className="sortable col-right"
                aria-sort={ariaSort("ciWidth")}
                scope="col"
              >
                <button type="button" onClick={() => onSort("ciWidth", "asc")}>
                  90% interval{" "}
                  <span className="sort-caret">{caret("ciWidth")}</span>
                </button>
              </th>
              <th
                className="sortable col-right"
                aria-sort={ariaSort("enrollShare")}
                scope="col"
              >
                <button
                  type="button"
                  onClick={() => onSort("enrollShare", "desc")}
                >
                  Enroll. share{" "}
                  <span className="sort-caret">{caret("enrollShare")}</span>
                </button>
              </th>
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.course}>
                <td className="num">
                  <span className="rank-badge">{r.rank}</span>
                </td>
                <th scope="row" className="course-cell">
                  {r.course}
                </th>
                <td>
                  <span className="dept-tag">{r.dept}</span>
                </td>
                <td>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 12,
                    }}
                  >
                    <IntervalBar
                      point={r.difficulty}
                      lo={r.lo90}
                      hi={r.hi90}
                      domain={domain}
                    />
                    <span
                      className="num"
                      style={{
                        color:
                          r.difficulty >= 0
                            ? "var(--harder)"
                            : "var(--easier)",
                        fontWeight: 500,
                        minWidth: 54,
                      }}
                    >
                      {r.difficulty > 0 ? "+" : ""}
                      {r.difficulty.toFixed(3)}
                    </span>
                  </div>
                </td>
                <td className="num ci-text">
                  [{r.lo90.toFixed(3)}, {r.hi90.toFixed(3)}]
                </td>
                <td className="num ci-text">
                  {(r.enrollShare * 100).toFixed(2)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {shown.length === 0 && (
          <p className="empty">
            No course matches “{query}”. Try a subject code like MATH or a course
            like CHEM 232.
          </p>
        )}
      </div>

      {pageCount > 1 && (
        <div className="pager">
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setPage(safePage - 1)}
            disabled={safePage === 0}
          >
            ← Prev
          </button>
          <span className="mono">
            {safePage * PAGE + 1}–{safePage * PAGE + shown.length} of{" "}
            {rows.length}
          </span>
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setPage(safePage + 1)}
            disabled={safePage >= pageCount - 1}
          >
            Next →
          </button>
        </div>
      )}
    </div>
  );
}
