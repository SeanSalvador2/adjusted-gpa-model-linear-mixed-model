// The signature motif: a value drawn as a 90% interval on a shared, centered
// harder/easier axis. Decorative (aria-hidden) — the numeric value and CI are
// always shown as adjacent text, so nothing here is screen-reader-only content.

interface Props {
  point: number;
  lo: number;
  hi: number;
  domain: number; // symmetric half-range; axis spans [-domain, +domain]
  withheld?: boolean;
}

function toPct(v: number, domain: number): number {
  const clamped = Math.max(-domain, Math.min(domain, v));
  return 50 + (clamped / domain) * 50;
}

export function IntervalBar({ point, lo, hi, domain, withheld }: Props) {
  if (withheld) {
    return (
      <div className="ibar withheld" aria-hidden="true">
        <span className="ibar-axis" />
        <span className="ibar-zero" style={{ left: "50%" }} />
        <span className="ibar-range" />
      </div>
    );
  }
  const loPct = toPct(lo, domain);
  const hiPct = toPct(hi, domain);
  const pPct = toPct(point, domain);
  const tone = point >= 0 ? "harder" : "easier";
  const origin = pPct.toFixed(1) + "%";
  return (
    <div className={`ibar ${tone}`} aria-hidden="true">
      <span className="ibar-axis" />
      <span className="ibar-zero" style={{ left: "50%" }} />
      <span
        className="ibar-range"
        style={
          {
            left: `${loPct}%`,
            width: `${Math.max(hiPct - loPct, 0.6)}%`,
            "--origin": origin,
          } as React.CSSProperties
        }
      />
      <span className="ibar-point" style={{ left: `${pPct}%` }} />
    </div>
  );
}
