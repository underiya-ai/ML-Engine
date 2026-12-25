import { useEffect, useState } from "react";
import { Badge } from "./ui";

// Phase 7H: the user sets hyperparameters per model (Auto by default). The specs come from the
// server (read from each model's own search space); the server checks every value again.

const show = (v) => (v === null || v === undefined ? "None" : typeof v === "number" ? String(+v.toPrecision(6)) : String(v));
const nice = (name) => name.replace(/^m_/, "").replace(/_/g, " ");

export function useHyperparams(payload) {
  const [hp, setHp] = useState({});
  useEffect(() => setHp({}), [payload]);
  return [hp, setHp];
}

// Only finished choices of chosen models in Manual mode; empty object = Auto everywhere.
export function cleanHyperparams(hp, models) {
  const out = {};
  for (const [model, entry] of Object.entries(hp || {})) {
    if (!entry?.manual || !models.has(model)) continue;
    const params = {};
    for (const [name, c] of Object.entries(entry.params || {})) {
      if (c.mode === "fixed" && c.value !== undefined && c.value !== "") params[name] = { mode: "fixed", value: c.value };
      if (c.mode === "range" && c.low !== "" && c.high !== "" && c.low != null && c.high != null)
        params[name] = { mode: "range", low: Number(c.low), high: Number(c.high) };
      if (c.mode === "choices" && c.values?.length) params[name] = { mode: "choices", values: c.values };
    }
    if (Object.keys(params).length) out[model] = params;
  }
  return out;
}

export function withHyperparams(plan, hp, models) {
  const clean = cleanHyperparams(hp, models);
  return Object.keys(clean).length ? { ...plan, hyperparams: clean } : plan;
}

function ParamRow({ spec, choice, onChange }) {
  const c = choice || { mode: "auto" };
  const isChoice = spec.kind === "choice";
  const tunable = spec.tunable !== false;
  const modes = isChoice
    ? [["auto", "Auto"], ["fixed", "Fixed"], ["choices", "Pick options"]]
    : tunable
      ? [["auto", "Auto"], ["fixed", "Fixed"], ["range", "Range"]]
      : [["auto", "Default"], ["fixed", "Fixed"]];
  const num = (v) => (v === "" ? "" : spec.kind === "int" ? parseInt(v, 10) : parseFloat(v));
  const step = spec.kind === "int" ? 1 : "any";
  const agentRange = isChoice
    ? spec.choices.map(show).join(" / ")
    : tunable
      ? `${show(spec.low)} – ${show(spec.high)}${spec.log ? " (log)" : ""}`
      : `default ${show(spec.default)}`;
  const allowed = !isChoice && `allowed ${show(spec.allowed_low)} – ${show(spec.allowed_high)}`;

  return (
    <tr>
      <td>
        <strong>{nice(spec.name)}</strong>
        {spec.note && <div className="text-xs text-ink-2">{spec.note}</div>}
      </td>
      <td className="text-xs text-ink-2">
        {agentRange}
        {allowed && <div>{allowed}</div>}
      </td>
      <td>
        <select value={c.mode} onChange={(e) => onChange({ mode: e.target.value })}>
          {modes.map(([v, l]) => (
            <option key={v} value={v}>
              {l}
            </option>
          ))}
        </select>
      </td>
      <td>
        {c.mode === "fixed" && isChoice && (
          <select
            value={c.value === undefined ? "" : JSON.stringify(c.value)}
            onChange={(e) => onChange({ ...c, value: e.target.value === "" ? undefined : JSON.parse(e.target.value) })}
          >
            <option value="">choose…</option>
            {spec.choices.map((o) => (
              <option key={JSON.stringify(o)} value={JSON.stringify(o)}>
                {show(o)}
              </option>
            ))}
          </select>
        )}
        {c.mode === "fixed" && !isChoice && (
          <input
            type="number"
            step={step}
            className="w-28"
            placeholder={show(spec.default ?? spec.low)}
            value={c.value ?? ""}
            onChange={(e) => onChange({ ...c, value: num(e.target.value) })}
          />
        )}
        {c.mode === "range" && (
          <span className="inline-flex items-center gap-1.5">
            <input type="number" step={step} className="w-24" placeholder={show(spec.low)} value={c.low ?? ""}
              onChange={(e) => onChange({ ...c, low: num(e.target.value) })} />
            <span className="text-ink-2">to</span>
            <input type="number" step={step} className="w-24" placeholder={show(spec.high)} value={c.high ?? ""}
              onChange={(e) => onChange({ ...c, high: num(e.target.value) })} />
          </span>
        )}
        {c.mode === "choices" && (
          <span className="flex flex-wrap gap-2">
            {spec.choices.map((o) => {
              const on = (c.values || []).some((v) => JSON.stringify(v) === JSON.stringify(o));
              return (
                <label key={JSON.stringify(o)} className="inline-flex items-center gap-1 text-sm">
                  <input
                    type="checkbox"
                    checked={on}
                    onChange={() =>
                      onChange({
                        ...c,
                        values: on
                          ? c.values.filter((v) => JSON.stringify(v) !== JSON.stringify(o))
                          : [...(c.values || []), o],
                      })
                    }
                  />
                  {show(o)}
                </label>
              );
            })}
          </span>
        )}
        {c.mode === "auto" && <span className="text-xs text-ink-2">{tunable ? "the agent tunes it" : "our default"}</span>}
      </td>
    </tr>
  );
}

export function HyperparamPanel({ options, models, value, onChange }) {
  const chosen = (options || []).filter((o) => models.has(o.algorithm) && o.param_specs?.length);
  if (!chosen.length) return null;
  const manualCount = chosen.filter((o) => value[o.algorithm]?.manual).length;
  const set = (model, entry) => onChange({ ...value, [model]: { ...(value[model] || {}), ...entry } });

  return (
    <details className="hp-panel" open={manualCount > 0}>
      <summary>
        <span className="font-semibold">Hyperparameters</span>{" "}
        <span className="text-ink-2 text-sm">
          {manualCount ? `${manualCount} model(s) set by you, the rest Auto` : "Auto: the agent tunes every model. Open to set your own values."}
        </span>
      </summary>
      <div className="mt-3 flex flex-col gap-3">
        {chosen.map((o) => {
          const entry = value[o.algorithm] || {};
          return (
            <div key={o.algorithm} className="hp-model">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <strong>{o.label}</strong>
                <div className="segmented" role="group" aria-label={`Hyperparameters of ${o.label}`}>
                  <button type="button" className={!entry.manual ? "on" : ""} onClick={() => set(o.algorithm, { manual: false })}>
                    Auto
                  </button>
                  <button type="button" className={entry.manual ? "on" : ""} onClick={() => set(o.algorithm, { manual: true })}>
                    Manual
                  </button>
                </div>
              </div>
              {entry.manual && (
                <div className="table-wrap mt-2">
                  <table>
                    <thead>
                      <tr>
                        <th>Parameter</th>
                        <th>Agent's range · limits</th>
                        <th>Who sets it</th>
                        <th>Your value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {o.param_specs.map((spec) => (
                        <ParamRow
                          key={spec.name}
                          spec={spec}
                          choice={entry.params?.[spec.name]}
                          onChange={(c) => set(o.algorithm, { params: { ...(entry.params || {}), [spec.name]: c } })}
                        />
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          );
        })}
        <p className="muted text-xs">
          Values outside the limits are refused before training starts. A model whose every value is fixed is trained once, without tuning.
        </p>
      </div>
    </details>
  );
}

export function SourceBadge({ source }) {
  if (source === "user") return <Badge tone="violet">set by you</Badge>;
  if (source === "agent_in_your_range") return <Badge tone="blue">tuned in your range</Badge>;
  if (source === "agent") return <Badge tone="neutral">tuned by agent</Badge>;
  return null;
}
