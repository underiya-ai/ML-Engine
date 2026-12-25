import { useEffect, useMemo, useState } from "react";
import { HyperparamPanel, useHyperparams, withHyperparams } from "./hyperparams";
import { RemoteCell, RemoteHeader, RemoteNotes, useRemoteChoice } from "./remoteChoice";
import { Badge, Card } from "./ui";
import { changes, Source } from "./tsApprovals";

// Phase 7c: the five NLP (text) approvals. The server checks every edit with the agent's own
// rules and explains what it refused; nothing runs until the person approves.

const TASKS = {
  classification: { label: "Predict a label", help: "A column already holds the answer (sentiment, category, priority...)." },
  regression: { label: "Predict a number", help: "A number column holds the answer (rating, score...)." },
  llm_labeling: {
    label: "Label with AI help",
    help: "No answers yet: you name the classes, the AI suggests labels for ~200 texts, you check them.",
  },
  topics: { label: "Find topics", help: "No answers and no classes: group similar texts and show what each group is about." },
};

const approveWith = (decide, edits) => () =>
  decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) });
const approveLabel = (edits) => (Object.keys(edits).length ? "Approve with my changes" : "Approve");

function toggled(list, name) {
  const next = new Set(list || []);
  next.has(name) ? next.delete(name) : next.add(name);
  return [...next];
}

function sameList(a, b) {
  return JSON.stringify([...(a || [])].sort()) === JSON.stringify([...(b || [])].sort());
}

export function NlpReviewEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  const [classText, setClassText] = useState((proposed.class_names || []).join(", "));
  useEffect(() => {
    setPlan(payload.proposed || {});
    setClassText((payload.proposed?.class_names || []).join(", "));
  }, [payload]);
  const set = (patch) => setPlan({ ...plan, ...patch });
  const targets = (payload.target_options || []).filter((t) => plan.task !== "regression" || t.kind === "regression");
  const supervised = plan.task === "classification" || plan.task === "regression";
  const classes = classText.split(",").map((c) => c.trim()).filter(Boolean);
  const current = { ...plan, class_names: plan.task === "llm_labeling" ? classes : [] };
  const edits = changes(current, proposed);
  for (const key of ["text_columns", "extra_features", "class_names"]) {
    if (key in edits && sameList(current[key], proposed[key])) delete edits[key];
  }
  const language = payload.language || {};
  const excluded = Object.entries(payload.excluded || {});

  return (
    <Card
      title="Text: what should the agent do?"
      subtitle="Choose the task and the columns. Nothing is changed until you approve."
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="choice-grid">
        {(payload.tasks || []).map((t) => (
          <label key={t.task} className={`choice ${plan.task === t.task ? "choice-on" : ""} ${t.disabled ? "opacity-50" : ""}`}>
            <input
              type="radio"
              name="nlp-task"
              checked={plan.task === t.task}
              disabled={t.disabled}
              onChange={() => set({ task: t.task, ...(t.task === "topics" || t.task === "llm_labeling" ? { target_column: null } : {}) })}
            />
            <strong>{TASKS[t.task]?.label || t.task}</strong>
            <span className="muted text-xs">{t.disabled ? t.reason : TASKS[t.task]?.help}</span>
          </label>
        ))}
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div>
          <h3 className="mt-0">Text to read</h3>
          <div className="grid gap-1.5">
            {(payload.text_options || []).map((c) => (
              <label key={c.name} className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={(plan.text_columns || []).includes(c.name)}
                  onChange={() => set({ text_columns: toggled(plan.text_columns, c.name) })}
                />
                <strong>{c.name}</strong>
                <span className="muted text-xs">
                  ~{Math.round(c.avg_chars)} characters · {c.duplicates} duplicate(s)
                </span>
              </label>
            ))}
          </div>
          <p className="muted mt-2 text-sm">
            Language guess: <strong>{language.language === "en" ? "English" : "not English (or mixed, e.g. Hinglish)"}</strong>
          </p>
          <label className="field mt-2">
            <span>Language model (understands meaning)</span>
            <select value={plan.embed_model || ""} onChange={(e) => set({ embed_model: e.target.value })}>
              {(payload.embed_models || []).map((m) => (
                <option key={m.key} value={m.key} disabled={!m.installed && (payload.embed_models || []).some((x) => x.installed)}>
                  {m.label} · {m.size_mb} MB{m.installed ? "" : " · not installed"}
                </option>
              ))}
            </select>
          </label>
          {!(payload.embed_models || []).some((m) => m.installed) && (
            <p className="text-warning m-0 mt-1 text-xs">
              ▲ No language model is installed on this server: only word-based (TF-IDF) models can run.
            </p>
          )}
        </div>

        <div className="grid content-start gap-3">
          {supervised && (
            <label className="field">
              <span>Column to predict</span>
              <select
                value={plan.target_column || ""}
                onChange={(e) =>
                  set({ target_column: e.target.value || null, extra_features: (plan.extra_features || []).filter((x) => x !== e.target.value) })
                }
              >
                <option value="">Choose…</option>
                {targets.map((t) => (
                  <option key={t.column} value={t.column}>
                    {t.column} ({t.kind === "classification" ? `${t.classes} labels` : "number"})
                  </option>
                ))}
              </select>
            </label>
          )}
          {plan.task === "llm_labeling" && (
            <label className="field">
              <span>
                Classes, separated by commas ({payload.class_limits?.[0]}-{payload.class_limits?.[1]})
              </span>
              <input value={classText} placeholder="refund, delivery, quality" onChange={(e) => setClassText(e.target.value)} />
            </label>
          )}
          {plan.task !== "topics" && (payload.extra_options || []).length > 0 && (
            <div>
              <h3 className="mt-0">Other columns that can help</h3>
              <div className="flex flex-wrap gap-x-4 gap-y-1.5">
                {payload.extra_options.map((c) => (
                  <label key={c} className="flex items-center gap-1.5 text-sm">
                    <input
                      type="checkbox"
                      disabled={c === plan.target_column}
                      checked={(plan.extra_features || []).includes(c)}
                      onChange={() => set({ extra_features: toggled(plan.extra_features, c) })}
                    />
                    {c}
                  </label>
                ))}
              </div>
            </div>
          )}
          <p className="muted m-0 text-sm">
            {payload.data_sharing
              ? "AI data sharing is on: masked text samples may be sent to the AI provider."
              : "AI data sharing is off: no text rows are sent to the AI provider, only column facts."}
          </p>
          {excluded.length > 0 && (
            <details>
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
      </div>
      {footer(
        approveLabel(edits),
        approveWith(decide, edits),
        `${TASKS[plan.task]?.label || plan.task} · ${(plan.text_columns || []).join(", ")}${plan.target_column ? ` → ${plan.target_column}` : ""}`
      )}
    </Card>
  );
}

const PREP_SWITCHES = [
  ["strip_html", "Remove HTML tags", "html_rows"],
  ["mask_urls", "Replace links with <url>", "url_rows"],
  ["mask_emails", "Replace emails with <email>", "email_rows"],
  ["mask_phones", "Replace phone numbers with <phone>", "phone_like_rows"],
  ["mask_names", "Replace people's names with <person>", null],
  ["drop_duplicates", "Remove duplicate texts", "duplicates"],
];

export function NlpPrepEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const counts = payload.counts || {};
  const edits = changes(plan, proposed);

  return (
    <Card
      title="Clean the text"
      subtitle="Masking keeps personal data out of the models and the AI provider. A new dataset version is written; the original file stays as it is."
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="grid gap-2">
        {PREP_SWITCHES.map(([key, label, count]) => {
          const locked = (key === "mask_names" && !payload.ner_available) || (key === "drop_duplicates" && payload.supervised);
          return (
            <label key={key} className={`flex items-start gap-2 text-sm ${locked && key === "mask_names" ? "opacity-50" : ""}`}>
              <input
                type="checkbox"
                className="mt-0.5"
                checked={!!plan[key]}
                disabled={locked}
                onChange={() => setPlan({ ...plan, [key]: !plan[key] })}
              />
              <span>
                <strong>{label}</strong>
                {count && <span className="muted"> · {(counts[count] || 0).toLocaleString()} row(s) in a sample of {(counts.sampled || counts.rows || 0).toLocaleString()}</span>}
                {key === "mask_names" && (
                  <span className="muted block text-xs">{payload.ner_available ? payload.names_note : "The name model is not installed on this server."}</span>
                )}
                {key === "drop_duplicates" && payload.supervised && (
                  <span className="muted block text-xs">Always on for prediction: the same text in training and test data would make the score look better than it is.</span>
                )}
              </span>
            </label>
          );
        })}
        <label className="field max-w-xs">
          <span>Drop texts shorter than (characters)</span>
          <input
            type="number"
            min={0}
            max={200}
            value={plan.min_chars ?? 0}
            onChange={(e) => setPlan({ ...plan, min_chars: Number(e.target.value) })}
          />
        </label>
        <p className="muted m-0 text-sm">{(counts.short_rows || 0).toLocaleString()} text(s) are shorter than 3 characters.</p>
      </div>
      {footer(approveLabel(edits), approveWith(decide, edits), `${Object.values(plan).filter((v) => v === true).length} cleaning step(s)`)}
    </Card>
  );
}

export function NlpLabelingEditor({ payload, decide, footer }) {
  const proposed = useMemo(() => payload.proposed?.labels || {}, [payload]);
  const [labels, setLabels] = useState(proposed);
  const [filter, setFilter] = useState("all");
  useEffect(() => setLabels(payload.proposed?.labels || {}), [payload]);
  const rows = payload.rows || [];
  const given = Object.values(labels).filter(Boolean).length;
  const changed = rows.filter((r) => (labels[r.row] || null) !== (proposed[r.row] || null)).length;
  const shown = rows.filter((r) =>
    filter === "unsure" ? !labels[r.row] : filter === "changed" ? (labels[r.row] || null) !== (proposed[r.row] || null) : true
  );
  const enough = given >= (payload.min_labelled || 30);

  return (
    <Card
      title="Check the AI's labels"
      subtitle={payload.message}
      className="approval-card"
    >
      <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
        <Badge tone="blue">{given} labelled</Badge>
        <Badge tone="amber">{rows.length - given} empty</Badge>
        <Badge tone="violet">{changed} changed by you</Badge>
        <span className="muted">Show:</span>
        {["all", "unsure", "changed"].map((f) => (
          <button key={f} type="button" className={`button ${filter === f ? "" : "secondary"} px-2 py-1 text-xs`} onClick={() => setFilter(f)}>
            {f}
          </button>
        ))}
      </div>
      <div className="table-wrap max-h-[420px] overflow-y-auto">
        <table>
          <thead>
            <tr>
              <th>Text</th>
              <th className="w-44">Label</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.row}>
                <td className="text-sm">{r.text}</td>
                <td>
                  <select
                    aria-label={`label for row ${r.row}`}
                    value={labels[r.row] || ""}
                    onChange={(e) => setLabels({ ...labels, [r.row]: e.target.value || null })}
                  >
                    <option value="">(skip)</option>
                    {(payload.classes || []).map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  {r.suggested && r.suggested !== labels[r.row] && (
                    <div className="muted text-xs">AI: {r.suggested}</div>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!enough && <p className="text-warning m-0 mt-2 text-sm">▲ Label at least {payload.min_labelled} rows.</p>}
      {footer(
        changed ? "Approve my labels" : "Approve",
        () => decide({ action: "approve", ...(changed ? { plan: { labels } } : {}) }),
        `${given} of ${rows.length} rows labelled`
      )}
    </Card>
  );
}

const REP_TONE = { tfidf: "blue", embedding: "violet", setfit: "aqua" };
const REP_LABEL = { tfidf: "words", embedding: "meaning", setfit: "fine-tuned" };
const METRIC_LABEL = { f1_macro: "F1 (macro): fair to every class", accuracy: "Accuracy", balanced_accuracy: "Balanced accuracy", roc_auc: "ROC-AUC", rmse: "RMSE (lower is better)", mae: "MAE (lower is better)", r2: "R²" };

export function NlpTrainingEditor({ payload, decide, footer }) {
  const options = payload.model_options || [];
  const [hp, setHp] = useHyperparams(payload);
  const [models, setModels] = useState(() => new Set(payload.models || []));
  const [metric, setMetric] = useState(payload.metric);
  const [budget, setBudget] = useState(payload.budget_minutes);
  const choice = useRemoteChoice(payload, models);
  useEffect(() => {
    setModels(new Set(payload.models || []));
    setMetric(payload.metric);
    setBudget(payload.budget_minutes);
  }, [payload]);
  const total = useMemo(
    () => options.filter((m) => models.has(m.algorithm)).reduce((s, m) => s + (m.estimate_seconds || 0), 0),
    [options, models]
  );
  const [low, high] = payload.budget_range || [1, 60];
  const toggle = (key) => setModels(new Set(toggled([...models], key)));

  return (
    <Card
      title="Choose the text models"
      subtitle="Each model reads the text in its own way: by words (TF-IDF), by meaning (a language model), or by fine-tuning the language model on your labels. 20% of rows stay hidden for the final check."
      className="approval-card"
    >
      <Source payload={{ ...payload, agent_reason: payload.selection_reason }} />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Train</th>
              <th>Model</th>
              <th>Reads text by</th>
              <th>Why</th>
              <th>Est. time</th>
              <RemoteHeader choice={choice} />
            </tr>
          </thead>
          <tbody>
            {options.map((m) => (
              <tr key={m.algorithm} className={m.disabled ? "opacity-50" : ""}>
                <td>
                  <input type="checkbox" aria-label={m.label} disabled={m.disabled} checked={models.has(m.algorithm)} onChange={() => toggle(m.algorithm)} />
                </td>
                <td>
                  <strong>{m.label}</strong> {m.selected && <Badge tone="blue">agent pick</Badge>}
                  {m.warning && <div className="text-warning text-xs">▲ {m.warning}</div>}
                </td>
                <td>
                  <Badge tone={REP_TONE[m.representation] || "neutral"}>{REP_LABEL[m.representation] || m.representation}</Badge>
                </td>
                <td className="text-ink-2 text-sm">{m.agent_reason || m.reasons?.join("; ") || "-"}</td>
                <td className="text-ink-2">{m.estimate_seconds < 1 ? "< 1 s" : `~${Math.round(m.estimate_seconds)} s`}</td>
                <RemoteCell choice={choice} model={m} models={models} />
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
      <RemoteNotes choice={choice} what="these texts" />
      {payload.notes?.length > 0 && <p className="muted text-sm">{payload.notes.join(" · ")}</p>}
      {footer(
        "Start training",
        () => decide({ action: "approve", plan: withHyperparams({ models: [...models], metric, budget_minutes: budget, ...choice.plan }, hp, models) }),
        `${models.size} model(s) · ${budget} min${choice.summary}`
      )}
    </Card>
  );
}

export function NlpTopicsEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [k, setK] = useState(proposed.k);
  const [names, setNames] = useState(proposed.names || {});
  useEffect(() => {
    setK(payload.proposed?.k);
    setNames(payload.proposed?.names || {});
  }, [payload]);
  const cards = payload.by_k?.[String(k)] || [];
  const pickK = (value) => {
    setK(value);
    const defaults = Object.fromEntries((payload.by_k?.[String(value)] || []).map((c) => [String(c.topic), value === proposed.k ? proposed.names?.[c.topic] ?? c.default_name : c.default_name]));
    setNames(defaults);
  };
  const scan = payload.scan || [];
  const best = Math.max(...scan.map((s) => s.silhouette), 0.0001);
  const edited = k !== proposed.k || JSON.stringify(names) !== JSON.stringify(proposed.names || {});

  return (
    <Card
      title="How many topics?"
      subtitle="The agent tried several topic counts and measured how clearly the texts separate (silhouette, higher = clearer). Pick a count and name the topics."
      className="approval-card"
    >
      <div className="topic-scan" role="radiogroup" aria-label="Number of topics">
        {scan.map((s) => (
          <button
            key={s.k}
            type="button"
            role="radio"
            aria-checked={s.k === k}
            className={`topic-scan-bar ${s.k === k ? "on" : ""}`}
            onClick={() => pickK(s.k)}
            title={`k = ${s.k}: silhouette ${s.silhouette}`}
          >
            <span className="bar" style={{ height: `${Math.max(8, (Math.max(s.silhouette, 0) / best) * 100)}%` }} />
            <span className="label">{s.k}</span>
          </button>
        ))}
      </div>
      <p className="muted m-0 mt-1 text-sm">
        Suggested: <strong>{payload.suggested_k}</strong> topics (clearest separation; among near-ties the smaller count is easier to read).
        Names are {payload.names_source === "llm" ? <Badge tone="violet">AI-suggested</Badge> : <Badge tone="neutral">top words</Badge>} and you can edit them.
      </p>
      <div className="mt-3 grid gap-3 md:grid-cols-2">
        {cards.map((c) => (
          <div key={c.topic} className="topic-card">
            <div className="flex items-center gap-2">
              <input
                aria-label={`name of topic ${c.topic}`}
                className="topic-name"
                value={names[String(c.topic)] ?? ""}
                maxLength={60}
                onChange={(e) => setNames({ ...names, [String(c.topic)]: e.target.value })}
              />
              <Badge tone="blue">{(c.share * 100).toFixed(0)}%</Badge>
            </div>
            <p className="muted m-0 mt-1 text-xs">{c.size.toLocaleString()} texts · {c.top_words.slice(0, 8).join(", ")}</p>
            {c.examples?.[0] && <p className="m-0 mt-1 text-sm">“{c.examples[0]}”</p>}
            {payload.summaries?.[String(c.topic)] && k === proposed.k && (
              <p className="m-0 mt-1 text-xs"><Badge tone="violet">AI summary</Badge> {payload.summaries[String(c.topic)]}</p>
            )}
          </div>
        ))}
      </div>
      {footer(
        edited ? "Approve with my changes" : "Approve",
        () => decide({ action: "approve", ...(edited ? { plan: { k, names } } : {}) }),
        `${k} topics`
      )}
    </Card>
  );
}
