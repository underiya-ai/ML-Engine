// ML Engine mark: data climbs the steps (blue -> yellow -> green) and becomes a model (the red ball).
export function LogoMark({ size = 36 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" aria-hidden="true" className="flex-none">
      <rect x="4" y="27" width="32" height="9" rx="3" fill="var(--color-brand-500)" />
      <rect x="10" y="19.5" width="21" height="7.5" rx="2.5" fill="var(--color-sun)" />
      <rect x="17" y="12" width="14" height="7.5" rx="2.5" fill="var(--color-leaf)" />
      <circle cx="11" cy="10.5" r="5" fill="var(--color-berry)" />
      <circle cx="9.4" cy="8.9" r="1.4" fill="#fff" opacity="0.55" />
      <circle cx="31" cy="5.5" r="2.4" fill="var(--color-grape)" />
      <circle cx="24.5" cy="5" r="1.7" fill="var(--color-rose)" />
    </svg>
  );
}

export function Brand({ subtitle = "Data in, models out", size = 40 }) {
  return (
    <div className="flex items-center gap-2.5">
      <LogoMark size={size} />
      <div className="leading-tight">
        <strong className="block text-[16px] tracking-tight text-ink">
          ML <span className="text-brand-500">Engine</span>
        </strong>
        {subtitle && <small className="text-xs text-ink-2">{subtitle}</small>}
      </div>
    </div>
  );
}
