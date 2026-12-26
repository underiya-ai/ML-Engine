import { useId } from "react";

// ML Engine mark: a small neural network drawn as an "M" (ML), on a brand tile.
// The nodes use the brand colors: data comes in (sun), is learned (berry), becomes a model (leaf).
export function LogoMark({ size = 36 }) {
  const id = useId().replace(/:/g, "");
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" aria-hidden="true" className="flex-none">
      <defs>
        <linearGradient id={`mle-tile-${id}`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--color-brand-500)" />
          <stop offset="1" stopColor="var(--color-grape)" />
        </linearGradient>
      </defs>
      <rect width="40" height="40" rx="11" fill={`url(#mle-tile-${id})`} />
      <path d="M4 33 Q20 26 36 33 V40 H4 Z" fill="#fff" opacity="0.08" />
      <path
        d="M10.5 28 V13 L20 22.5 L29.5 13 V28"
        fill="none"
        stroke="#fff"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path d="M10.5 13 L29.5 13" stroke="#fff" strokeWidth="1.2" strokeDasharray="1.5 2.5" opacity="0.55" />
      <circle cx="10.5" cy="28" r="3.2" fill="var(--color-sun)" stroke="#fff" strokeWidth="1.6" />
      <circle cx="10.5" cy="13" r="2.4" fill="#fff" />
      <circle cx="20" cy="22.5" r="3.6" fill="var(--color-berry)" stroke="#fff" strokeWidth="1.6" />
      <circle cx="29.5" cy="13" r="2.4" fill="#fff" />
      <circle cx="29.5" cy="28" r="3.2" fill="var(--color-leaf)" stroke="#fff" strokeWidth="1.6" />
    </svg>
  );
}

// The name as a wordmark: a heavy, tight "ML", a gradient "Engine" and a small dot of the brand colors
export function Wordmark({ className = "text-[17px]" }) {
  return (
    <span className={`wordmark inline-flex items-baseline ${className}`}>
      <span className="font-black tracking-[-0.06em] text-ink">ML</span>
      <span className="wordmark-engine ml-[0.22em] font-semibold tracking-[-0.02em]">Engine</span>
      <span className="wordmark-dot ml-[0.12em]" aria-hidden="true" />
    </span>
  );
}

export function Brand({ subtitle = "Data in, models out", size = 40 }) {
  return (
    <div className="flex items-center gap-2.5">
      <LogoMark size={size} />
      <div className="leading-tight">
        <strong className="block">
          <Wordmark />
        </strong>
        {subtitle && <small className="text-xs text-ink-2">{subtitle}</small>}
      </div>
    </div>
  );
}
