// ML Engine mark: data climbs the steps (blue -> yellow -> green) and becomes a model (the red ball).
export function LogoMark({ size = 36 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" aria-hidden="true" className="flex-none">
      <rect x="4" y="27" width="32" height="9" rx="3" fill="var(--color-brand-500)" />
      <rect x="10" y="19.5" width="22" height="7.5" rx="2.5" fill="var(--color-sun)" />
      <rect x="16" y="12" width="16" height="7.5" rx="2.5" fill="var(--color-leaf)" />
      <circle cx="10.5" cy="12" r="5" fill="var(--color-berry)" />
      <circle cx="8.9" cy="10.4" r="1.5" fill="#fff" opacity="0.6" />
      <circle cx="31" cy="5.5" r="2.4" fill="var(--color-grape)" />
      <circle cx="24.5" cy="5" r="1.7" fill="var(--color-rose)" />
    </svg>
  );
}

// The name: a bold "ML" and "Engine" in the brand blue
export function Wordmark({ className = "text-[17px]" }) {
  return (
    <span className={`inline-flex items-baseline leading-tight ${className}`}>
      <span className="font-extrabold tracking-[-0.03em] text-ink">ML</span>
      <span className="ml-[0.25em] font-semibold tracking-[-0.01em] text-brand-500">Engine</span>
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
