import { useEffect, useState } from "react";
import { HyperparamPanel, useHyperparams, withHyperparams } from "./hyperparams";
import { RemoteCell, RemoteHeader, RemoteNotes, useRemoteChoice } from "./remoteChoice";
import { Badge, Card } from "./ui";

// Phase 7a: the three Time-Series approvals. Same rules as every gate: the server validates the
// edit with the agent's own rules and lists its reasons; nothing runs until the person approves.

const SOURCE_TONE = { llm: "blue", fallback: "amber", rules: "neutral", user: "aqua" };

export function Source({ payload }) {
  return (
    <p className="muted m-0 mb-2 text-sm">
      Proposed by <Badge tone={SOURCE_TONE[payload.plan_source] || "neutral"}>{payload.plan_source || "rules"}</Badge>
      {payload.agent_reason ? ` · ${payload.agent_reason}` : ""}
    </p>
  );
}

// Only the fields the person changed are sent; the server keeps the rest as proposed
export function changes(plan, proposed) {
  const out = {};
  Object.entries(plan).forEach(([k, v]) => {
    if (v !== proposed[k]) out[k] = v;
  });
  return out;
}

export function TsReviewEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const set = (patch) => setPlan({ ...plan, ...patch });
  const series = (payload.series_options || []).find((s) => s.column === plan.series_column);
  const several = (payload.series_options || []).length > 0;
  const [low, high] = payload.horizon_range || [1, 365];
  const edits = changes(plan, proposed);

  return (
    <Card
      title="What should be forecast?"
      subtitle="The agents found a timeline in this data. Confirm the value to forecast and how far ahead; nothing is changed until you approve."
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="grid gap-3 md:grid-cols-2">
        <label className="field">
          <span>Timeline (date / time column)</span>
          <select value={plan.timestamp_column || ""} onChange={(e) => set({ timestamp_column: e.target.value })}>
            {(payload.timestamp_options || []).map((t) => (
              <option key={t.column} value={t.column}>
                {t.column} · {t.frequency}, {t.points} points
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Value to forecast</span>
          <select value={plan.target_column || ""} onChange={(e) => set({ target_column: e.target.value })}>
            {(payload.target_options || []).map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>
            Forecast horizon (steps ahead, {low}-{high})
          </span>
          <input
            type="number"
            min={low}
            max={high}
            value={plan.horizon ?? ""}
            onChange={(e) => set({ horizon: e.target.value === "" ? null : Number(e.target.value) })}
          />
        </label>
        {several && (
          <label className="field">
            <span>Several series share this timeline</span>
            <select
              value={plan.series_column || ""}
              onChange={(e) => set({ series_column: e.target.value || null, series_value: null })}
            >
              <option value="">Combine all series</option>
              {payload.series_options.map((s) => (
                <option key={s.column} value={s.column}>
                  One series, chosen by {s.column} ({s.values} values)
                </option>
              ))}
            </select>
          </label>
        )}
        {several && !plan.series_column && (
          <label className="field">
            <span>Combine rows of one timestamp by</span>
            <select value={plan.aggregation || "sum"} onChange={(e) => set({ aggregation: e.target.value })}>
              {(payload.aggregation_options || []).map((a) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>
          </label>
        )}
        {series && (
          <label className="field">
            <span>Which {series.column}?</span>
            <select value={plan.series_value || ""} onChange={(e) => set({ series_value: e.target.value || null })}>
              <option value="">Choose…</option>
              {series.top_values.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <p className="muted text-sm">
        Only the history of <strong>{plan.target_column}</strong> is used to forecast it. Other columns are not used, because
        their future values are not known.
      </p>
      {footer(
        Object.keys(edits).length ? "Approve with my changes" : "Approve",
        () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }),
        `${plan.horizon ?? "?"} step(s) ahead`
      )}
    </Card>
  );
}

const FILL_HELP = {
  linear: "Draw a straight line between the neighbours (smooth measurements)",
  ffill: "Repeat the last known value (levels that stay until they change)",
  zero: "No record means nothing happened (sales, counts)",
};
const OUTLIER_HELP = {
  keep: "Keep unusual values (real spikes such as holidays carry information)",
  smooth: "Replace them with the local median (recording errors)",
};

export function TsCleaningEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const edits = changes(plan, proposed);
  const outliers = payload.outliers || {};

  const choice = (name, options, help) => (
    <div className="grid gap-1.5">
      {options.map((o) => (
        <label key={o} className="flex items-start gap-2 text-sm">
          <input type="radio" name={name} checked={plan[name] === o} onChange={() => setPlan({ ...plan, [name]: o })} />
          <span>
            <strong>{o}</strong>
            {o === proposed[name] && <Badge tone="blue">proposed</Badge>} <span className="muted">{help[o]}</span>
          </span>
        </label>
      ))}
    </div>
  );

  return (
    <Card
      title="Approve the time-series cleaning"
      subtitle={`The series becomes a regular ${payload.frequency || ""} timeline and is saved as a new dataset version. The original file is not changed.`}
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <h3 className="mt-0">
            Missing points: {payload.missing_values ?? 0}
            <span className="muted text-sm font-normal"> of {payload.points ?? "?"}</span>
          </h3>
          {choice("fill_method", payload.fill_options || [], FILL_HELP)}
        </div>
        <div>
          <h3 className="mt-0">Unusual values: {outliers.count ?? 0}</h3>
          {choice("outliers", payload.outlier_options || [], OUTLIER_HELP)}
          {outliers.examples?.length > 0 && <p className="muted text-xs">For example at: {outliers.examples.join(", ")}</p>}
        </div>
      </div>
      {footer(
        Object.keys(edits).length ? "Approve with my changes" : "Approve",
        () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }),
        `fill: ${plan.fill_method} · outliers: ${plan.outliers}`
      )}
    </Card>
  );
}

const FAMILY_TONE = { baseline: "neutral", statistical: "aqua", linear: "blue", boosting: "violet" };

export function TsTrainingEditor({ payload, decide, footer }) {
  const options = payload.model_options || [];
  const [hp, setHp] = useHyperparams(payload);
  const [models, setModels] = useState(() => new Set(payload.models || []));
  const [metric, setMetric] = useState(payload.metric);
  const [budget, setBudget] = useState(payload.budget_minutes);
  const [windows, setWindows] = useState(payload.backtest_windows);
  const choice = useRemoteChoice(payload, models);
  useEffect(() => {
    setModels(new Set(payload.models || []));
    setMetric(payload.metric);
    setBudget(payload.budget_minutes);
    setWindows(payload.backtest_windows);
  }, [payload]);

  const toggle = (key) => {
    const next = new Set(models);
    next.has(key) ? next.delete(key) : next.add(key);
    setModels(next);
  };
  const plan = { models: [...models], metric, budget_minutes: budget, backtest_windows: windows };
  if (choice.away.length) Object.assign(plan, choice.plan);
  const [low, high] = payload.budget_range || [1, 60];

  return (
    <Card
      title="Choose the forecasting models"
      subtitle={`Each model is tested on the past: it forecasts ${payload.horizon} steps from ${windows} earlier points in time, without seeing what came after. The last ${payload.horizon} points stay hidden for the final check.`}
      className="approval-card"
    >
      <Source payload={{ ...payload, agent_reason: payload.selection_reason }} />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Train</th>
              <th>Model</th>
              <th>Type</th>
              <th>Why</th>
              <th>Est. time</th>
              <RemoteHeader choice={choice} />
            </tr>
          </thead>
          <tbody>
            {options.map((m) => (
              <tr key={m.algorithm} className={m.disabled ? "opacity-50" : ""}>
                <td>
                  <input
                    type="checkbox"
                    aria-label={m.label}
                    disabled={m.disabled}
                    checked={models.has(m.algorithm)}
                    onChange={() => toggle(m.algorithm)}
                  />
                </td>
                <td>
                  <strong>{m.label}</strong> {m.suggested && <Badge tone="blue">suggested</Badge>}
                  {m.warning && <div className="text-xs text-warning">▲ {m.warning}</div>}
                </td>
                <td>
                  <Badge tone={FAMILY_TONE[m.family] || "neutral"}>{m.family}</Badge>
                </td>
                <td className="text-ink-2 text-sm">{m.agent_reason || m.reasons?.join("; ") || "-"}</td>
                <td className="text-ink-2">{m.estimate_seconds < 1 ? "< 1 s" : `~${Math.round(m.estimate_seconds)} s`}</td>
                <RemoteCell choice={choice} model={m} models={models} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <RemoteNotes choice={choice} what="this series" />
      <HyperparamPanel options={options} models={models} value={hp} onChange={setHp} />
      <div className="mt-3 grid gap-3 md:grid-cols-3">
        <label className="field">
          <span>Metric (lower is better)</span>
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {(payload.metrics || []).map((m) => (
              <option key={m} value={m}>
                {m === "mase" ? "MASE (vs. a naive forecast)" : m.toUpperCase()}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>
            Time budget (minutes, {low}-{high})
          </span>
          <input type="number" min={low} max={high} value={budget ?? ""} onChange={(e) => setBudget(Number(e.target.value))} />
        </label>
        <label className="field">
          <span>Backtest windows</span>
          <select value={windows} onChange={(e) => setWindows(Number(e.target.value))}>
            {(payload.window_options || []).map((w) => (
              <option key={w} value={w}>
                {w}
              </option>
            ))}
          </select>
        </label>
      </div>
      {payload.notes?.length > 0 && <p className="muted text-sm">{payload.notes.join(" · ")}</p>}
      {footer("Start training", () => decide({ action: "approve", plan: withHyperparams(plan, hp, models) }), `${models.size} model(s) · ${budget} min${choice.summary}`)}
    </Card>
  );
}
