import { useEffect, useMemo, useState } from "react";
import { HyperparamPanel, useHyperparams, withHyperparams } from "./hyperparams";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Badge, Card } from "./ui";
import { Source } from "./tsApprovals";

// Phase 7d: the four graph approvals. The server checks every edit with the agent's own rules
// (label never a feature, node table only from this workspace, merged repeats for link prediction)
// and explains what it refused; nothing runs until the person approves.

const TASKS = {
  node_prediction: { label: "Predict a node label", help: "A node table knows the answer for some nodes (fraud, role, topic): predict it for the rest." },
  link_prediction: { label: "Predict new links", help: "Who will connect next: recommendations, 'people you may know', products bought together." },
  insights: { label: "Find groups & key nodes", help: "No answers needed: communities, the most important nodes and the bridges between groups." },
};
const KIND_TONE = { baseline: "neutral", heuristic: "neutral", features: "blue", gnn: "violet" };
const KIND_LABEL = { baseline: "no training", heuristic: "no training", features: "graph features", gnn: "neural network" };
const METRIC_LABEL = {
  f1_macro: "F1 (macro): fair to every class",
  accuracy: "Accuracy",
  balanced_accuracy: "Balanced accuracy",
  roc_auc: "ROC-AUC",
  rmse: "RMSE (lower is better)",
  mae: "MAE (lower is better)",
  r2: "R²",
  average_precision: "Average precision: real links ranked first",
  hits_at_20: "Hits@20: real links above the 20th best non-link",
};
const pct = (v) => `${Math.round((v || 0) * 100)}%`;

function toggled(list, name) {
  const next = new Set(list || []);
  next.has(name) ? next.delete(name) : next.add(name);
  return [...next];
}

const REVIEW_KEYS = ["task", "source", "target", "weight", "time", "directed", "node_table", "label_column", "node_features"];

function reviewEdits(plan, proposed) {
  const out = {};
  REVIEW_KEYS.forEach((k) => {
    if (JSON.stringify(plan[k] ?? null) !== JSON.stringify(proposed[k] ?? null)) out[k] = plan[k] ?? null;
  });
  return out;
}

export function GraphReviewEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const set = (patch) => setPlan({ ...plan, ...patch });
  const tables = payload.node_tables || [];
  const table = tables.find((t) => t.dataset_id === plan.node_table?.dataset_id);
  const edits = reviewEdits(plan, proposed);
  const facts = payload.facts || {};
  const pairKey = `${plan.source}|${plan.target}`;
  const tooBig = payload.too_many_edges;

  const pickTable = (id) => {
    const t = tables.find((x) => x.dataset_id === id);
    set({
      node_table: t ? { dataset_id: t.dataset_id, version: t.version, id_column: t.id_column } : null,
      label_column: null,
      node_features: t ? Object.keys(t.feature_columns) : [],
      ...(t ? {} : { task: plan.task === "node_prediction" ? "insights" : plan.task }),
    });
  };

  return (
    <Card title="Graph: what should the agent do?" subtitle="Each row of this file links two nodes. Choose the task and check the columns. Nothing changes until you approve." className="approval-card">
      <Source payload={payload} />
      {tooBig && <div className="error-box">▲ {payload.edges.toLocaleString()} links are more than this server handles (GRAPH_MAX_EDGES).</div>}
      <div className="choice-grid">
        {(payload.tasks || []).map((t) => {
          const disabled = (t === "node_prediction" && !tables.some((x) => x.labels.length)) || (t === "link_prediction" && payload.edges < payload.min_link_edges);
          return (
            <label key={t} className={`choice ${plan.task === t ? "choice-on" : ""} ${disabled ? "opacity-50" : ""}`}>
              <input type="radio" name="graph-task" checked={plan.task === t} disabled={disabled} onChange={() => set({ task: t, ...(t !== "node_prediction" ? { label_column: null } : {}) })} />
              <strong>{TASKS[t]?.label || t}</strong>
              <span className="muted text-xs">
                {disabled ? (t === "node_prediction" ? "Needs a node table with a label (upload one to this workspace)." : `Needs at least ${payload.min_link_edges} links.`) : TASKS[t]?.help}
              </span>
            </label>
          );
        })}
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="grid content-start gap-3">
          <h3 className="m-0">Links</h3>
          <label className="field">
            <span>The two ends of each link</span>
            <select
              value={pairKey}
              onChange={(e) => {
                const [source, target] = e.target.value.split("|");
                set({ source, target });
              }}
            >
              {(payload.edge_pairs || []).map((p) => (
                <option key={`${p.source}|${p.target}`} value={`${p.source}|${p.target}`}>
                  {p.source} → {p.target} ({pct(p.overlap)} shared ids)
                </option>
              ))}
            </select>
          </label>
          <div className="grid grid-cols-2 gap-3">
            <label className="field">
              <span>Link strength (optional)</span>
              <select value={plan.weight || ""} onChange={(e) => set({ weight: e.target.value || null })}>
                <option value="">none</option>
                {(payload.weight_options || []).map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>When it happened (optional)</span>
              <select value={plan.time || ""} onChange={(e) => set({ time: e.target.value || null })}>
                <option value="">none</option>
                {(payload.time_options || []).map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={!!plan.directed} onChange={(e) => set({ directed: e.target.checked })} />
            Links have a direction (A → B is not B → A)
            <span className="muted text-xs">· {pct(payload.reciprocity)} of links also go back</span>
          </label>
          {plan.task === "link_prediction" && plan.time && <p className="muted m-0 text-xs">With a date, the newest 10% of links become the test: the model never sees the future.</p>}
          <p className="muted m-0 text-xs">
            {payload.nodes?.toLocaleString()} nodes · {payload.edges?.toLocaleString()} rows · {facts.self_loops ?? 0} self-links · {facts.duplicates ?? 0} repeats ·{" "}
            {facts.missing_ends ?? 0} with a missing end
          </p>
        </div>

        <div className="grid content-start gap-3">
          <h3 className="m-0">Node table (optional)</h3>
          <label className="field">
            <span>Another dataset in this workspace with one row per node</span>
            <select value={plan.node_table?.dataset_id || ""} onChange={(e) => pickTable(e.target.value)}>
              <option value="">none</option>
              {tables.map((t) => (
                <option key={t.dataset_id} value={t.dataset_id}>
                  {t.name} v{t.version} · {t.id_column} matches {pct(t.overlap)} of nodes
                </option>
              ))}
            </select>
          </label>
          {!tables.length && <p className="muted m-0 text-xs">No dataset in this workspace has a column matching the node ids.</p>}
          {table && plan.task === "node_prediction" && (
            <label className="field">
              <span>Label to predict</span>
              <select
                value={plan.label_column || ""}
                onChange={(e) => set({ label_column: e.target.value || null, node_features: (plan.node_features || []).filter((f) => f !== e.target.value) })}
              >
                <option value="">Choose…</option>
                {table.labels.map((l) => (
                  <option key={l.column} value={l.column}>
                    {l.column} ({l.kind === "classification" ? `${l.classes} classes` : "number"}, known for {pct(l.labelled_share)})
                  </option>
                ))}
              </select>
            </label>
          )}
          {table && (
            <div>
              <span className="muted text-xs">Node information the models may use</span>
              <div className="mt-1 grid gap-1">
                {Object.entries(table.feature_columns)
                  .filter(([c]) => c !== plan.label_column)
                  .map(([c, kind]) => (
                    <label key={c} className="flex items-center gap-2 text-sm">
                      <input type="checkbox" checked={(plan.node_features || []).includes(c)} onChange={() => set({ node_features: toggled(plan.node_features, c) })} />
                      {c} <span className="muted text-xs">{kind}</span>
                    </label>
                  ))}
              </div>
              {plan.label_column && <p className="muted m-0 mt-1 text-xs">The label ({plan.label_column}) is never used as an input.</p>}
            </div>
          )}
        </div>
      </div>
      {footer(Object.keys(edits).length ? "Approve with my changes" : "Approve", () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }), TASKS[plan.task]?.label)}
    </Card>
  );
}

export function GraphPrepEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const f = payload.facts || {};
  const edits = Object.fromEntries(Object.entries(plan).filter(([k, v]) => v !== proposed[k]));
  const row = (key, label, note) => (
    <label className="flex items-start gap-2 text-sm">
      <input type="checkbox" checked={!!plan[key]} onChange={(e) => setPlan({ ...plan, [key]: e.target.checked })} />
      <span>
        <strong>{label}</strong>
        <span className="muted block text-xs">{note}</span>
      </span>
    </label>
  );
  return (
    <Card title="Clean the graph" subtitle="The original file is never changed: the result is a new dataset version (graph_prepared)." className="approval-card">
      <Source payload={payload} />
      <div className="grid gap-3 md:grid-cols-2">
        {row("remove_self_loops", "Remove self-links", `${f.self_loops ?? 0} rows link a node to itself`)}
        {row("merge_duplicates", "Merge repeated links", `${f.duplicates ?? 0} repeats of the same pair (needed so a link is never in both training and test)`)}
        {row("keep_isolated", "Keep nodes without links", `${f.isolated_in_node_table ?? 0} node-table rows have no link (they still have information)`)}
        {row("largest_component_only", "Only the largest connected part", `${f.components ?? 1} parts; the largest holds ${pct(f.largest_component_share)} of nodes`)}
      </div>
      {plan.merge_duplicates && (
        <label className="field mt-3 max-w-xs">
          <span>Strength of a merged link</span>
          <select value={plan.weight_rule} onChange={(e) => setPlan({ ...plan, weight_rule: e.target.value })}>
            {(payload.weight_rules || []).map((r) => (
              <option key={r} value={r} disabled={!f.has_weight && r !== "count"}>
                {r === "sum" ? "sum of the strengths" : r === "max" ? "the largest strength" : "number of repeats"}
              </option>
            ))}
          </select>
        </label>
      )}
      <p className="muted mt-2 text-xs">{f.missing_ends ?? 0} rows with a missing end are always dropped (a link needs two nodes).</p>
      {footer(Object.keys(edits).length ? "Approve with my changes" : "Approve", () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }), `${f.edges?.toLocaleString() ?? 0} rows`)}
    </Card>
  );
}

export function GraphTrainingEditor({ payload, decide, footer }) {
  const options = payload.model_options || [];
  const [hp, setHp] = useHyperparams(payload);
  const [models, setModels] = useState(() => new Set(payload.models || []));
  const [metric, setMetric] = useState(payload.metric);
  const [budget, setBudget] = useState(payload.budget_minutes);
  // Phase 7R: where each neural network trains (this server's CPU or the approver's Kaggle GPU)
  const remote = payload.remote || {};
  const [where, setWhere] = useState(payload.where || {});
  const [consent, setConsent] = useState(false);
  const connections = useQuery({ queryKey: ["connections"], queryFn: api.connections, enabled: !!remote.capable?.length });
  const kaggle = connections.data?.find((c) => c.provider === "kaggle");
  useEffect(() => {
    setModels(new Set(payload.models || []));
    setMetric(payload.metric);
    setBudget(payload.budget_minutes);
    setWhere(payload.where || {});
    setConsent(false);
  }, [payload]);
  const onKaggle = [...models].filter((m) => where[m] === "kaggle");
  const remoteReady = remote.workspace_enabled && kaggle?.connected;
  const total = useMemo(() => options.filter((m) => models.has(m.algorithm)).reduce((s, m) => s + (m.estimate_seconds || 0), 0), [options, models]);
  const [low, high] = payload.budget_range || [1, 60];
  const link = payload.problem_type === "link_prediction";

  return (
    <Card
      title={link ? "Choose the link models" : "Choose the node models"}
      subtitle={
        link
          ? "Scores without training (shared neighbours) are the bar to beat; learned models combine them. All are judged on links hidden before training."
          : "Label propagation (no training) is the bar to beat. 20% of the labelled nodes stay hidden for the final check."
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
              <th>Why</th>
              <th>Est. time</th>
              {remote.capable?.length > 0 && <th>Run on</th>}
            </tr>
          </thead>
          <tbody>
            {options.map((m) => (
              <tr key={m.algorithm} className={m.disabled ? "opacity-50" : ""}>
                <td>
                  <input type="checkbox" aria-label={m.label} disabled={m.disabled} checked={models.has(m.algorithm)} onChange={() => setModels(new Set(toggled([...models], m.algorithm)))} />
                </td>
                <td>
                  <strong>{m.label}</strong> {m.selected && <Badge tone="blue">agent pick</Badge>}
                  {m.warning && <div className="text-warning text-xs">▲ {m.warning}</div>}
                </td>
                <td>
                  <Badge tone={KIND_TONE[m.kind] || "neutral"}>{KIND_LABEL[m.kind] || m.kind}</Badge>
                </td>
                <td className="text-ink-2 text-sm">{m.agent_reason || m.reasons?.join("; ") || "-"}</td>
                <td className="text-ink-2">{m.estimate_seconds < 1 ? "< 1 s" : `~${Math.round(m.estimate_seconds)} s`}</td>
                {remote.capable?.length > 0 && (
                  <td>
                    {remote.capable.includes(m.algorithm) ? (
                      <select
                        className="min-w-32"
                        aria-label={`Where to train ${m.label}`}
                        value={where[m.algorithm] || "cpu"}
                        disabled={!models.has(m.algorithm)}
                        onChange={(e) => setWhere({ ...where, [m.algorithm]: e.target.value })}
                      >
                        <option value="cpu">CPU</option>
                        <option value="kaggle" disabled={!remoteReady}>
                          Kaggle GPU{remoteReady ? "" : " (off)"}
                        </option>
                      </select>
                    ) : (
                      <span className="text-ink-2 text-sm">CPU</span>
                    )}
                    {remote.suggested?.includes(m.algorithm) && where[m.algorithm] !== "kaggle" && <div className="text-xs text-brand-700">GPU suggested: slow on CPU</div>}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <HyperparamPanel options={options} models={models} value={hp} onChange={setHp} />
      <div className="mt-3 grid gap-3 md:grid-cols-2">
        <label className="field">
          <span>Metric</span>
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
            Time budget (minutes, {low}-{high}) · chosen models need about {Math.max(1, Math.round(total / 60))} min
          </span>
          <input type="number" min={low} max={high} value={budget ?? ""} onChange={(e) => setBudget(Number(e.target.value))} />
        </label>
      </div>
      {remote.capable?.length > 0 && !remoteReady && (
        <p className="muted mt-2 text-sm">
          Free GPU:{" "}
          {!remote.workspace_enabled
            ? "an admin can turn on Remote GPU under the workspace name."
            : <>connect your own Kaggle account on the <Link className="link" to="/accounts">Free GPU</Link> page.</>}
        </p>
      )}
      {onKaggle.length > 0 && (
        <label className="consent-box">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          <span>
            Upload the training part of this graph to a <strong>private</strong> dataset in my Kaggle account ({kaggle?.username}) and train there.{" "}
            <span className="text-ink-2">{remote.note}</span>
          </span>
        </label>
      )}
      {payload.notes?.length > 0 && <p className="muted text-sm">{payload.notes.join(" · ")}</p>}
      {footer(
        "Start training",
        () =>
          decide({
            action: "approve",
            plan: withHyperparams({
              models: [...models], metric, budget_minutes: budget,
              where: Object.fromEntries(onKaggle.map((m) => [m, "kaggle"])),
              remote_consent: onKaggle.length > 0 && consent,
            }, hp, models),
          }),
        `${models.size} model(s) · ${budget} min${onKaggle.length ? ` · ${onKaggle.length} on Kaggle GPU` : ""}`,
      )}
    </Card>
  );
}

export function GraphCommunitiesEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [resolution, setResolution] = useState(proposed.resolution);
  const [names, setNames] = useState(proposed.names || {});
  useEffect(() => {
    setResolution(payload.proposed?.resolution);
    setNames(payload.proposed?.names || {});
  }, [payload]);
  const scan = payload.scan || [];
  const cards = payload.by_resolution?.[String(resolution)] || [];
  const best = Math.max(...scan.map((s) => s.modularity), 0.0001);
  const pick = (value) => {
    setResolution(value);
    setNames(value === proposed.resolution ? proposed.names || {} : Object.fromEntries((payload.by_resolution?.[String(value)] || []).map((c) => [String(c.community), c.default_name])));
  };
  const edited = resolution !== proposed.resolution || JSON.stringify(names) !== JSON.stringify(proposed.names || {});

  return (
    <Card
      title="How many communities?"
      subtitle="The agent split the graph at several levels of detail and measured how cleanly the groups separate (modularity, higher = cleaner). Pick a split and name the groups."
      className="approval-card"
    >
      <div className="topic-scan" role="radiogroup" aria-label="Level of detail">
        {scan.map((s) => (
          <button
            key={s.resolution}
            type="button"
            role="radio"
            aria-checked={s.resolution === resolution}
            className={`topic-scan-bar ${s.resolution === resolution ? "on" : ""}`}
            onClick={() => pick(s.resolution)}
            title={`detail ${s.resolution}: ${s.communities} communities, modularity ${s.modularity}`}
          >
            <span className="bar" style={{ height: `${Math.max(8, (Math.max(s.modularity, 0) / best) * 100)}%` }} />
            <span className="label">{s.communities}</span>
          </button>
        ))}
      </div>
      <p className="muted m-0 mt-1 text-sm">
        Bars: modularity per split, label = number of communities. Suggested: <strong>{scan.find((s) => s.resolution === payload.suggested_resolution)?.communities}</strong> communities. {payload.note}
      </p>
      <div className="mt-3 grid gap-3 md:grid-cols-2">
        {cards.slice(0, 24).map((c) => (
          <div key={c.community} className="topic-card">
            <div className="flex items-center gap-2">
              <input
                aria-label={`name of community ${c.community}`}
                className="topic-name"
                value={names[String(c.community)] ?? ""}
                placeholder={c.default_name}
                maxLength={60}
                onChange={(e) => setNames({ ...names, [String(c.community)]: e.target.value })}
              />
              <Badge tone="neutral">{c.size.toLocaleString()}</Badge>
            </div>
            <p className="muted m-0 mt-1 text-xs">{pct(c.internal_share)} of links stay inside</p>
            {c.traits?.length > 0 && <p className="m-0 mt-1 text-xs">{c.traits.join(" · ")}</p>}
          </div>
        ))}
      </div>
      {cards.length > 24 && <p className="muted text-xs">… and {cards.length - 24} smaller communities (default names).</p>}
      {footer(edited ? "Approve with my changes" : "Approve", () => decide({ action: "approve", ...(edited ? { plan: { resolution, names } } : {}) }), `${cards.length} communities`)}
    </Card>
  );
}
