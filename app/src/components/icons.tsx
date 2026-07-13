// One icon family: 1.75px stroke, 20px grid, currentColor. No emoji, no mixing.
interface P {
  size?: number;
}
const base = (size: number) => ({
  width: size,
  height: size,
  viewBox: "0 0 20 20",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.75,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
  focusable: false as const,
});

export const IconGauge = ({ size = 20 }: P) => (
  <svg {...base(size)}>
    <path d="M3.5 14a7 7 0 1 1 13 0" />
    <path d="M10 12l3.2-3.6" />
    <circle cx="10" cy="12" r="0.9" fill="currentColor" stroke="none" />
  </svg>
);

export const IconWarn = ({ size = 20 }: P) => (
  <svg {...base(size)}>
    <path d="M10 3.2L2.7 16h14.6L10 3.2Z" />
    <path d="M10 8v3.4" />
    <circle cx="10" cy="13.8" r="0.9" fill="currentColor" stroke="none" />
  </svg>
);

export const IconPlus = ({ size = 18 }: P) => (
  <svg {...base(size)}>
    <path d="M10 4.5v11M4.5 10h11" />
  </svg>
);

export const IconTrash = ({ size = 18 }: P) => (
  <svg {...base(size)}>
    <path d="M4 6h12M8 6V4.5h4V6M6.5 6l.6 9h5.8l.6-9" />
  </svg>
);

export const IconSun = ({ size = 18 }: P) => (
  <svg {...base(size)}>
    <circle cx="10" cy="10" r="3.4" />
    <path d="M10 2.5v2M10 15.5v2M2.5 10h2M15.5 10h2M4.8 4.8l1.4 1.4M13.8 13.8l1.4 1.4M15.2 4.8l-1.4 1.4M6.2 13.8l-1.4 1.4" />
  </svg>
);

export const IconMoon = ({ size = 18 }: P) => (
  <svg {...base(size)}>
    <path d="M16 11.3A6.3 6.3 0 1 1 8.7 4a5 5 0 0 0 7.3 7.3Z" />
  </svg>
);
