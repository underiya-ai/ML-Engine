import { useEffect, useState } from "react";
import { HyperparamPanel, useHyperparams, withHyperparams } from "./hyperparams";
import { Badge, Card, DataTable } from "./ui";
import { ScoreHistogram } from "./charts";
import { changes, Source } from "./tsApprovals";

// Phase 7b: the four Anomaly Detection approvals. As everywhere, the server checks every edit with
// the agent's own rules and explains what it refused; nothing runs until the person approves.

const pct = (v) => (v == null ? "?" : `${(v * 100).toFixed(v < 0.01 ? 2 : 1)}%`);

export function AnomalyReviewEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const features = new Set(plan.features || []);
  const labels = payload.label_options || [];
  const toggle = (name) => {
    const next = new Set(features);
    next.has(name) ? next.delete(name) : next.add(name);
    setPlan({ ...plan, features: [...next] });
  };
  const pickLabel = (column) => {
    const next = new Set(features);
    if (column) next.delete(column); // the label is never a feature
    const label = labels.find((l) => l.column === column);
    setPlan({ ...plan, label_column: column || null, features: [...next], ...(label ? { expected_share: label.share } : {}) });
  };
  const edits = changes({ ...plan, features: [...features].sort() }, { ...proposed, features: [...(proposed.features || [])].sort() });
  if (edits.features) edits.features = plan.features;
  const [low, high] = payload.share_range || [0.001, 0.2];
  const excluded = Object.entries(payload.excluded || {});

  return (
    <Card
      title="Find unusual rows: what should the models look at?"
      subtitle="The models learn what a normal row looks like and score how far each row is from it. Nothing is changed until you approve."
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <h3 className="mt-0">Columns that describe a row ({features.size})</h3>
          <div className="grid gap-1.5">
            {(payload.feature_options || []).map((f) => (
              <label key={f.name} className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={features.has(f.name)}
                  disabled={f.name === plan.label_column}
                  onChange={() => toggle(f.name)}
                />
                <strong>{f.name}</strong>
                <Badge tone={f.kind === "numeric" ? "blue" : "violet"}>{f.kind === "numeric" ? "number" : "category"}</Badge>
                {f.name === plan.label_column && <span className="muted text-xs">used as the label</span>}
              </label>
            ))}
          </div>
          {excluded.length > 0 && (
            <details className="mt-2">
              <summary className="muted text-sm">{excluded.length} column(s) left out</summary>
              <ul className="muted m-0 mt-1 pl-4.5 text-sm">
                {excluded.map(([c, why]) => (
                  <li key={c}>
                    <strong>{c}</strong>: {why}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
        <div className="grid content-start gap-3">
          <label className="field">
            <span>Known anomalies (label, optional)</span>
            <select value={plan.label_column || ""} onChange={(e) => pickLabel(e.target.value)}>
              <option value="">None: the data has no answers</option>
              {labels.map((l) => (
                <option key={l.column} value={l.column}>
                  {l.column} ('{l.positive_value}' = {pct(l.share)} of rows)
                </option>
              ))}
            </select>
          </label>
          <p className="muted m-0 text-sm">
            {plan.label_column
              ? `${plan.label_column} is used only to check the results (precision, recall). The models never see it.`
              : "Without a label no accuracy can be measured. Models are compared by how stable their scores are."}
          </p>
          <label className="field">
            <span>
              Expected share of unusual rows ({pct(low)}-{pct(high)})
            </span>
            <input
              type="number"
              step="0.001"
              min={low}
              max={high}
              value={plan.expected_share ?? ""}
              onChange={(e) => setPlan({ ...plan, expected_share: e.target.value === "" ? null : Number(e.target.value) })}
            />
          </label>
          <p className="muted m-0 text-sm">A first guess; you choose the final cut-off after training, on the real scores.</p>
        </div>
      </div>
      {footer(
        Object.keys(edits).length ? "Approve with my changes" : "Approve",
        () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }),
        `${features.size} column(s) · ${plan.label_column ? `label ${plan.label_column}` : "no label"}`
      )}
    </Card>
  );
}

const PREP_HELP = {
  median: "Fill gaps with the middle value (not pulled by extremes)",
  mean: "Fill gaps with the average",
  auto: "One column per value for few values, otherwise how common the value is",
  onehot: "One column per value",
  frequency: "How common the value is (rare values stand out)",
  robust: "Scale by median and spread (extremes do not squash the rest)",
  standard: "Scale by mean and standard deviation",
};

export function AnomalyPrepEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const logs = new Set(plan.log_columns || []);
  const edits = changes(
    { ...plan, log_columns: [...logs].sort().join() },
    { ...proposed, log_columns: [...(proposed.log_columns || [])].sort().join() }
  );
  if (edits.log_columns !== undefined) edits.log_columns = [...logs];
  const toggleLog = (name) => {
    const next = new Set(logs);
    next.has(name) ? next.delete(name) : next.add(name);
    setPlan({ ...plan, log_columns: [...next] });
  };
  const choice = (name, options) => (
    <div className="grid gap-1.5">
      {options.map((o) => (
        <label key={o} className="flex items-start gap-2 text-sm">
          <input type="radio" name={name} checked={plan[name] === o} onChange={() => setPlan({ ...plan, [name]: o })} />
          <span>
            <strong>{o}</strong> {o === proposed[name] && <Badge tone="blue">proposed</Badge>} <span className="muted">{PREP_HELP[o]}</span>
          </span>
        </label>
      ))}
    </div>
  );
  const numeric = Object.entries(payload.numeric || {});

  return (
    <Card
      title="Approve how rows are prepared"
      subtitle="These steps become part of the saved model: they are learned from the training rows and applied the same way to new rows."
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="grid gap-4 md:grid-cols-3">
        <div>
          <h3 className="mt-0">Missing numbers</h3>
          {choice("numeric_missing", payload.numeric_missing_options || [])}
        </div>
        <div>
          <h3 className="mt-0">Categories</h3>
          {choice("categorical_encoding", payload.encoding_options || [])}
        </div>
        <div>
          <h3 className="mt-0">Scaling</h3>
          {choice("scaling", payload.scaling_options || [])}
        </div>
      </div>
      {numeric.length > 0 && (
        <>
          <h3>Log transform (for long-tailed, non-negative columns)</h3>
          <DataTable
            columns={["Log", "Column", "Skewness", "Missing"]}
            rows={numeric.map(([name, f]) => [
              <input
                key={name}
                type="checkbox"
                aria-label={`log ${name}`}
                disabled={!f.log_ok}
                checked={logs.has(name)}
                onChange={() => toggleLog(name)}
              />,
              <span key="n">
                <strong>{name}</strong> {payload.skewed?.includes(name) && <Badge tone="amber">skewed</Badge>}
              </span>,
              f.skewness,
              pct(f.missing_share),
            ])}
            maxHeight={240}
          />
        </>
      )}
      {footer(
        Object.keys(edits).length ? "Approve with my changes" : "Approve",
        () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }),
        `${plan.numeric_missing} · ${plan.categorical_encoding} · ${plan.scaling}${logs.size ? ` · log ${[...logs].join(", ")}` : ""}`
      )}
    </Card>
  );
}

const FAMILY_TONE = { tree: "aqua", neighbors: "amber", kernel: "violet", statistical: "blue" };
const METRIC_LABEL = {
  pr_auc: "PR-AUC (best for rare anomalies)",
  roc_auc: "ROC-AUC",
  precision_at_k: "Precision in the top rows",
  stability: "Stability (no label)",
};

export function AnomalyTrainingEditor({ payload, decide, footer }) {
  const options = payload.model_options || [];
  const [hp, setHp] = useHyperparams(payload);
  const [models, setModels] = useState(() => new Set(payload.models || []));
  const [metric, setMetric] = useState(payload.metric);
  const [budget, setBudget] = useState(payload.budget_minutes);
  useEffect(() => {
    setModels(new Set(payload.models || []));
    setMetric(payload.metric);
    setBudget(payload.budget_minutes);
  }, [payload]);
  const toggle = (key) => {
    const next = new Set(models);
    next.has(key) ? next.delete(key) : next.add(key);
    setModels(next);
  };
  const [low, high] = payload.budget_range || [1, 60];

  return (
    <Card
      title="Choose the anomaly detectors"
      subtitle={
        payload.labelled
          ? "Each model learns from rows without the label; the label then shows how many real anomalies it ranks on top. 30% of rows stay hidden for the final check."
          : "There is no label, so no accuracy exists. Each model is trained on three different samples: a good model ranks rows the same way every time."
      }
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
              <th>How it works</th>
              <th>Est. time</th>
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
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <HyperparamPanel options={options} models={models} value={hp} onChange={setHp} />
      <div className="mt-3 grid gap-3 md:grid-cols-2">
        <label className="field">
          <span>Metric (higher is better)</span>
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {(payload.metrics || []).map((m) => (
              <option key={m} value={m}>
                {METRIC_LABEL[m] || m}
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
      </div>
      {payload.notes?.length > 0 && <p className="muted text-sm">{payload.notes.join(" · ")}</p>}
      {footer(
        "Start training",
        () => decide({ action: "approve", plan: withHyperparams({ models: [...models], metric, budget_minutes: budget }, hp, models) }),
        `${models.size} model(s) · ${budget} min`
      )}
    </Card>
  );
}

export function AnomalyThresholdEditor({ payload, decide, footer }) {
  const table = payload.share_table || [];
  const proposedShare = payload.proposed?.share;
  const [share, setShare] = useState(proposedShare);
  useEffect(() => setShare(payload.proposed?.share), [payload]);
  // the slider moves over the shares the server measured, plus the suggested one
  const steps = [...new Set([...table.map((t) => t.share), proposedShare].filter((s) => s != null))].sort((a, b) => a - b);
  const atStep = (s) => table.find((t) => t.share === s);
  const index = Math.max(steps.indexOf(share), 0);
  const row = atStep(share);
  const threshold = row?.threshold ?? (share === proposedShare ? payload.suggested?.threshold : null);
  const rows = Math.round((payload.rows || 0) * (share || 0));

  return (
    <Card
      title="How many rows should be flagged?"
      subtitle={`${payload.label} gave every row a score (higher = more unusual). Pick where "unusual" starts; the rows past the line are flagged in the new dataset version.`}
      className="approval-card"
    >
      <p className="muted m-0 mb-2 text-sm">
        Suggested by <Badge tone="neutral">rules</Badge> · {payload.suggested?.reason}
      </p>
      <ScoreHistogram histogram={payload.histogram} threshold={threshold} />
      <div className="mt-3 grid gap-3 md:grid-cols-[2fr_1fr] md:items-end">
        <label className="field">
          <span>
            Flag the top <strong>{pct(share)}</strong> of rows: about <strong>{rows.toLocaleString()}</strong> of{" "}
            {(payload.rows || 0).toLocaleString()}
          </span>
          <input
            type="range"
            min={0}
            max={steps.length - 1}
            value={index}
            onChange={(e) => setShare(steps[Number(e.target.value)])}
            aria-label="Share of rows to flag"
          />
        </label>
        <div className="flex flex-wrap gap-2">
          {(payload.options || []).map((o) => (
            <button key={o.rule} className="button secondary" type="button" onClick={() => setShare(o.share)} title={o.reason}>
              {o.rule}: {pct(o.share)}
            </button>
          ))}
        </div>
      </div>
      {payload.labelled && row?.positives != null && (
        <p className="m-0 mt-2 text-sm">
          At this cut-off the flagged rows contain <strong>{row.caught}</strong> of the <strong>{row.positives}</strong> rows
          your label marks as anomalies.
        </p>
      )}
      {footer(
        share !== proposedShare ? "Approve with my cut-off" : "Approve",
        () => decide({ action: "approve", ...(share !== proposedShare ? { plan: { share } } : {}) }),
        `top ${pct(share)} flagged`
      )}
    </Card>
  );
}
