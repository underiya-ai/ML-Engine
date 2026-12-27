import { Badge, fmt } from "./ui";

// Imbalanced classes: the choice at the training approval, and the per-class / threshold results.
// Every number comes from the server; nothing is computed here.

const BAR = ["#2d6be4", "#e8333c", "#22a447", "#f5b400", "#8b5cf6", "#d6478a"];

export function ClassBalance({ info }) {
  const shown = info.classes.slice(0, 6);
  return (
    <div className="flex flex-col gap-1.5">
      {shown.map((c, i) => (
        <div key={c.value} className="grid grid-cols-[10rem_1fr_7rem] items-center gap-3 text-sm">
          <span className="truncate" title={c.value}>
            {c.value}
          </span>
          <div className="h-3 rounded-full bg-gray-100">
            <div className="h-3 rounded-full" style={{ width: `${Math.max(1.5, c.share * 100)}%`, background: BAR[i % 6] }} />
          </div>
          <span className="text-right">
            {fmt(c.count)} <span className="muted">({(c.share * 100).toFixed(1)}%)</span>
          </span>
        </div>
      ))}
      {info.classes.length > shown.length && <p className="muted m-0 text-xs">+{info.classes.length - shown.length} more classes</p>}
    </div>
  );
}

export function ImbalanceChoice({ info, value, onChange }) {
  if (!info) return null;
  const set = (patch) => onChange({ ...value, ...patch });
  return (
    <>
      <h3>
        Class balance{" "}
        {info.imbalanced ? <Badge tone="amber">▲ imbalanced</Badge> : <Badge tone="aqua">✔ balanced enough</Badge>}
      </h3>
      {info.warning && <div className="info-box">▲ {info.warning}</div>}
      <ClassBalance info={info} />
      {info.imbalanced && (
        <p className="muted text-sm">
          The rarest class, '{info.rare_class}', is {(info.rare_share * 100).toFixed(1)}% of the rows. A model can look
          accurate by always guessing the common class, so choose how to handle it.
        </p>
      )}
      <div className="mt-2 flex flex-wrap items-center gap-4">
        <label className="flex items-center gap-2 text-sm">
          Handle imbalance
          <select value={value.strategy} onChange={(e) => set({ strategy: e.target.value })} aria-label="Imbalance strategy">
            {info.strategies.map((s) => (
              <option key={s.value} value={s.value}>
                {s.label}
                {s.value === info.recommended.strategy ? " (suggested)" : ""}
              </option>
            ))}
          </select>
        </label>
        {info.binary && (
          <label className="flex items-center gap-2 text-sm" title="The probability above which the model says the rare class">
            <input type="checkbox" checked={!!value.threshold} onChange={(e) => set({ threshold: e.target.checked })} />
            Tune the decision threshold{info.recommended.threshold ? " (suggested)" : ""}
          </label>
        )}
      </div>
      <p className="muted text-xs">{info.note}</p>
    </>
  );
}

export function PerClass({ metrics }) {
  const rows = metrics?.per_class;
  const t = metrics?.threshold;
  if (!rows?.length && !t) return null;
  return (
    <>
      {rows?.length > 0 && (
        <>
          <h3>Every class on the holdout</h3>
          <div className="table-wrap">
            <table className="w-auto">
              <thead>
                <tr>
                  <th>Class</th>
                  <th title="Of the rows of this class, how many the model found">Found (recall)</th>
                  <th title="When the model says this class, how often it is right">Right when said (precision)</th>
                  <th>F1</th>
                  <th>Rows</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td className={r.recall < 0.1 && r.support >= 5 ? "font-semibold text-red-700" : ""}>
                      {(r.recall * 100).toFixed(1)}%
                    </td>
                    <td>{(r.precision * 100).toFixed(1)}%</td>
                    <td>{r.f1.toFixed(3)}</td>
                    <td>{fmt(r.support)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {t && (
        <p className="muted text-sm">
          Decision threshold: <strong>{t.threshold.toFixed(2)}</strong>
          {t.tuned
            ? ` (instead of 0.50). On cross-validated predictions of the training rows it raised ${t.metric} from ${t.at_default.toFixed(3)} to ${t.at_threshold.toFixed(3)}; the holdout scores above use it.`
            : ` kept: no cut-off beat 0.50 on the training rows (${t.metric} ${t.at_default.toFixed(3)}).`}
        </p>
      )}
    </>
  );
}
