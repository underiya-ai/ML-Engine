import { isValidElement, useState } from "react";

export function PageHeader({ title, subtitle, actions }) {
  return (
    <header className="page-header">
      <div>
        <h1>{title}</h1>
        {subtitle && <p>{subtitle}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  );
}

export function Card({ title, subtitle, children, actions, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <div className="card-head">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p className="muted">{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, note }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
      {note && <span className="stat-note">{note}</span>}
    </div>
  );
}

export function Badge({ children, tone = "neutral" }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

// Status always comes with an icon and a label, never color alone
const LEVEL_ICON = { critical: "✖", warning: "▲", info: "ℹ", good: "✔" };

export function Level({ level }) {
  return (
    <span className={`level level-${level}`}>
      <span aria-hidden="true">{LEVEL_ICON[level]}</span> {level}
    </span>
  );
}

export function Loader({ text = "Loading..." }) {
  return (
    <div className="loader">
      <span className="spinner" /> {text}
    </div>
  );
}

export function ErrorBox({ error }) {
  if (!error) return null;
  return <div className="error-box">⚠ {error}</div>;
}

export function Empty({ children }) {
  return <div className="empty">{children}</div>;
}

// 0.46153846153846156 -> 0.4615 (the exact value is in the downloads)
function cellText(cell) {
  if (typeof cell === "number" && !Number.isInteger(cell)) return String(Number(cell.toFixed(4)));
  return String(cell);
}

export function DataTable({ columns, rows, maxHeight = 420 }) {
  return (
    <div className="table-wrap" style={{ maxHeight }}>
      <table>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j} className={cell === null ? "null-cell" : ""}>
                  {cell === null || cell === undefined ? "—" : isValidElement(cell) ? cell : cellText(cell)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Tabs({ tabs, active, onChange }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button
          key={t.id}
          role="tab"
          aria-selected={active === t.id}
          className={active === t.id ? "tab active" : "tab"}
          onClick={() => onChange(t.id)}
        >
          {t.label}
          {t.count !== undefined && <span className="tab-count">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function JsonView({ data, label = "Raw JSON" }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="json-view">
      <button className="link-button" onClick={() => setOpen(!open)}>
        {open ? "Hide" : "Show"} {label}
      </button>
      {open && <pre>{JSON.stringify(data, null, 2)}</pre>}
    </div>
  );
}

export function BulletList({ items }) {
  if (!items?.length) return <p className="muted">Nothing reported.</p>;
  return (
    <ul className="bullets">
      {items.map((item, i) => (
        <li key={i}>{item}</li>
      ))}
    </ul>
  );
}

export const fmt = (value, digits = 2) => {
  if (value === null || value === undefined) return "—";
  if (typeof value !== "number") return String(value);
  if (Number.isInteger(value)) return value.toLocaleString();
  const abs = Math.abs(value);
  if (abs !== 0 && (abs >= 1e6 || abs < 1e-3)) return value.toExponential(2);
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
};

// Thin multicolor line (brand colors), used under the logo
export function AccentBar({ className = "" }) {
  return (
    <div className={`accent-bar ${className}`} aria-hidden="true">
      <span className="bg-brand-500" />
      <span className="bg-berry" />
      <span className="bg-sun" />
      <span className="bg-leaf" />
      <span className="bg-grape" />
    </div>
  );
}
