const RADIUS = 78;

// Target graphic: the gold ring fills up with the confidence (0 to 1).
export default function ConfidenceTarget({ value = 0, active = false }) {
  return (
    <svg
      viewBox="0 0 170 170"
      className="h-28 w-28 shrink-0"
      fill="none"
      aria-hidden="true"
    >
      <g className="stroke-line">
        <circle cx="85" cy="85" r="30" />
        <circle cx="85" cy="85" r="55" />
        <circle cx="85" cy="85" r={RADIUS} strokeWidth="10" opacity={active ? 0.5 : 0.8} />
      </g>
      {active && (
        <circle
          cx="85"
          cy="85"
          r={RADIUS}
          className="stroke-gold"
          strokeWidth="10"
          pathLength="100"
          strokeDasharray={`${value * 100} 100`}
          transform="rotate(-90 85 85)"
          data-testid="confidence-ring"
        />
      )}
      <path d="M85 7v156M7 85h156" className="stroke-line" />
      <circle cx="85" cy="85" r="9" className={active ? "fill-gold" : "fill-line"} />
    </svg>
  );
}
