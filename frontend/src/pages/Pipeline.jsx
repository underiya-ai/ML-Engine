import { Fragment, useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api";
import { useCan, useDatasets, useVersions } from "../hooks";
import { useAppStore } from "../store";
import {
  Badge,
  BulletList,
  Card,
  DataTable,
  Empty,
  ErrorBox,
  JsonView,
  Level,
  Loader,
  PageHeader,
  Stat,
  Tabs,
} from "../components/ui";

// Phase 3 orchestrator: each step lists the agents / executors that belong to it
const ML_STEPS = [
  { id: "analyse", label: "Route & analyse", agents: ["modality_router", "data_profiler", "data_quality", "column_roles", "problem_identification"], note: "Router → Profiler → Quality → Roles → Problem" },
  { id: "review", label: "Your review", agents: ["human_review"], note: "Target + columns to remove" },
  { id: "plan", label: "Missing & outliers", agents: ["missing_values", "outliers"], note: "Two agents in parallel" },
  { id: "clean", label: "Cleaning", agents: ["data_cleaning", "cleaning_executor"], note: "Composed plan → pandas" },
  { id: "encode", label: "Encoding", agents: ["encoding", "encoding_executor"], note: "Encoding agent → sklearn" },
  { id: "scale", label: "Scaling", agents: ["scaling", "scaling_executor", "final_report"], note: "Scaling agent → sklearn" },
];

// Phase 1-2 runs (type tabular_prep) keep their original steps
const LEGACY_STEPS = [
  { id: "analyse", label: "Profile & roles", note: "Profile Extractor → Summary → Column Identifier" },
  { id: "approve", label: "Your approval", note: "Human column selection" },
  { id: "clean", label: "Cleaning", note: "Cleaning Plan → Cleaning Executor" },
  { id: "encode", label: "Encoding", note: "Categorical Plan → Categorical Handling" },
  { id: "scale", label: "Scaling", note: "Scaling Plan → Scaling Executor" },
];

function legacyStepIndex(run) {
  const done = run.artifacts || [];
  if (done.includes("scaled")) return 5;
  if (done.includes("encoded")) return 4;
  if (done.includes("cleaned")) return 3;
  if (run.selected_columns_to_remove) return 2;
  if (run.column_identifier) return 1;
  return 0;
}

function mlStepIndex(run) {
  const finished = new Set((run.agent_runs || []).filter((r) => r.status === "succeeded").map((r) => r.agent));
  const index = ML_STEPS.findIndex((step) => !step.agents.every((a) => finished.has(a)));
  return index === -1 ? ML_STEPS.length : index;
}

export default function Pipeline() {
  const { selected } = useDatasets();
  const { number: version, current: versionInfo } = useVersions(selected);
  const queryClient = useQueryClient();
  const canRun = useCan("workflow:write");
  const canApprove = useCan("workflow:approve");
  const workflowId = useAppStore((s) => (selected ? s.workflowByDataset[selected.id] : null));
  const setWorkflow = useAppStore((s) => s.setWorkflow);
  const [target, setTarget] = useState("");

  useEffect(() => setTarget(""), [selected?.id, version]);

  // Workflows are stored on the server (Postgres): they survive a reload or a server restart
  const latest = useQuery({
    queryKey: ["workflows", selected?.id],
    queryFn: () => api.listWorkflows(selected.id),
    enabled: !!selected && !workflowId,
  });
  const activeId = workflowId || latest.data?.items?.[0]?.id;

  const run = useQuery({
    queryKey: ["workflow", activeId],
    queryFn: () => api.getWorkflow(activeId),
    enabled: !!activeId,
    retry: false,
    refetchInterval: (query) => (query.state.data?.status === "running" ? 3000 : false),
  });

  const onRun = (data) => {
    setWorkflow(selected.id, data.id);
    queryClient.setQueryData(["workflow", data.id], data);
    queryClient.invalidateQueries({ queryKey: ["workflows", selected.id] });
    // Finished stages are new dataset versions: refresh the dataset list and version picker
    if (data.output_versions?.length) {
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
      queryClient.invalidateQueries({ queryKey: ["versions", selected.id] });
    }
  };

  const start = useMutation({
    mutationFn: () => api.startWorkflow(selected.id, version, target || null),
    onSuccess: onRun,
  });
  const resume = useMutation({ mutationFn: (review) => api.resumeWorkflow(activeId, review), onSuccess: onRun });

  if (!selected) {
    return (
      <>
        <PageHeader title="ML Pipeline" />
        <Empty>Upload or select a dataset first.</Empty>
      </>
    );
  }

  const data = run.data;
  const legacy = data?.type === "tabular_prep";
  const busy = start.isPending || resume.isPending;
  const steps = legacy ? LEGACY_STEPS : ML_STEPS;
  const index = data ? (legacy ? legacyStepIndex(data) : mlStepIndex(data)) : -1;
  const current = busy ? (start.isPending ? 0 : index) : index;
  const columns = (versionInfo?.schema || []).map((c) => c.name);

  return (
    <>
      <PageHeader
        title="ML Pipeline"
        subtitle={`The orchestrator routes ${selected.name} to a specialist agent team. Agents only plan (validated output); pandas / sklearn executors do the work. Nothing is removed without your review, every stage becomes a new dataset version, and the original never changes.`}
        actions={
          canRun && (
            <div className="flex flex-wrap items-end gap-2.5">
              <label className="field inline">
                <span>Target column (optional)</span>
                <select value={target} onChange={(e) => setTarget(e.target.value)} disabled={busy}>
                  <option value="">Auto-detect (agent proposes)</option>
                  {columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>
              <button className="button" disabled={busy || !version} onClick={() => start.mutate()}>
                {data ? `Start new run on v${version}` : `Start pipeline on v${version}`}
              </button>
            </div>
          )
        }
      />

      <ol className="stepper">
        {steps.map((s, i) => {
          const state = i < current ? "done" : i === current ? (busy ? "running" : "current") : "todo";
          return (
            <li key={s.id} className={`step step-${state}`}>
              <span className="step-dot">{state === "done" ? "✔" : i + 1}</span>
              <div>
                <strong>{s.label}</strong>
                <small>{s.note}</small>
              </div>
            </li>
          );
        })}
      </ol>

      {start.isPending && <Loader text="Routing the dataset, profiling it and identifying column roles and the target..." />}
      {resume.isPending && <Loader text="Missing values + outliers (parallel), cleaning, encoding and scaling..." />}
      <ErrorBox error={start.error?.message || resume.error?.message} />
      <ErrorBox error={run.error?.message} />
      {data?.status === "failed" && <ErrorBox error={`Pipeline failed: ${data.error}`} />}

      {!activeId && !busy && !latest.isLoading && (
        <Empty>Start the pipeline to let the agents analyse this dataset.</Empty>
      )}

      {data && !busy && (
        <>
          {data.input_version && (
            <p className="muted text-sm">
              This run uses <strong>v{data.input_version}</strong>
              {data.output_versions?.length
                ? ` and created ${data.output_versions.map((o) => `v${o.version} (${o.stage})`).join(", ")}.`
                : "."}
            </p>
          )}
          {data.interrupt && !canApprove && (
            <div className="info-box">ℹ This run is waiting for a review by a member with approval rights.</div>
          )}
          {legacy ? (
            <>
              {data.interrupt && canApprove && (
                <ColumnApproval key={data.id} interrupt={data.interrupt} onSubmit={(cols) => resume.mutate({ columns: cols })} />
              )}
              {data.cleaning_state && <Results run={data} />}
              {data.column_identifier && !data.interrupt && <RolesCard identifier={data.column_identifier} />}
            </>
          ) : (
            <MLRun run={data} canApprove={canApprove} onReview={(review) => resume.mutate(review)} />
          )}
        </>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------
// Phase 3 orchestrator run
// ---------------------------------------------------------------------------

function MLRun({ run, canApprove, onReview }) {
  const [tab, setTab] = useState("overview");
  const report = run.report;
  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "agents", label: `Agents (${run.agent_runs?.length || 0})` },
    ...(run.stages?.cleaned ? [{ id: "clean", label: "Cleaning" }] : []),
    ...(run.stages?.encoded ? [{ id: "encode", label: "Encoding" }] : []),
    ...(run.stages?.scaled ? [{ id: "scale", label: "Scaling" }] : []),
    ...(run.artifacts?.length ? [{ id: "downloads", label: "Downloads" }] : []),
  ];

  return (
    <>
      {run.status === "unsupported" && <div className="info-box">ℹ {report?.message}</div>}
      {run.interrupt?.type === "review" && canApprove && (
        <ReviewCard key={run.id} interrupt={run.interrupt} onSubmit={onReview} />
      )}
      <Tabs tabs={tabs} active={tab} onChange={setTab} />
      {tab === "overview" && <Overview run={run} />}
      {tab === "agents" && <AgentTimeline runs={run.agent_runs || []} />}
      {tab === "clean" && (
        <MLStage
          title="Cleaning"
          plan={run.agents?.data_cleaning}
          extra={[run.agents?.missing_values, run.agents?.outliers]}
          state={run.stages.cleaned}
          withAction
        />
      )}
      {tab === "encode" && <MLStage title="Encoding" plan={run.agents?.encoding} state={run.stages.encoded} />}
      {tab === "scale" && <MLStage title="Scaling" plan={run.agents?.scaling} state={run.stages.scaled} />}
      {tab === "downloads" && <Downloads run={run} />}
    </>
  );
}

const SOURCE_BADGE = {
  llm: { tone: "blue", label: "LLM" },
  rules: { tone: "neutral", label: "rules" },
  fallback: { tone: "amber", label: "▲ fallback" },
};

function SourceBadge({ source }) {
  const badge = SOURCE_BADGE[source];
  return badge ? <Badge tone={badge.tone}>{badge.label}</Badge> : <span className="muted">-</span>;
}

function Overview({ run }) {
  const routing = run.routing;
  const profile = run.agents?.data_profiler?.output;
  const quality = run.agents?.data_quality?.output;
  const problem = run.review || run.agents?.problem_identification?.output;
  const report = run.report;

  return (
    <>
      <div className="stat-grid">
        <Stat label="Data type (modality)" value={routing?.modality ?? "-"} note={routing?.reason} />
        <Stat label="Target" value={run.target_column ?? "none"} note={run.target_source ? `source: ${run.target_source}` : undefined} />
        <Stat label="Problem type" value={problem?.problem_type ?? "-"} />
        {quality && <Stat label="Quality score" value={`${quality.score}/100`} note={`${quality.critical} critical · ${quality.warning} warnings`} />}
        {report?.agents && (
          <Stat
            label="LLM / fallback agents"
            value={`${report.llm_agents.length} / ${report.fallback_agents.length}`}
            note={`${report.rejected_items} LLM item(s) rejected by validation`}
          />
        )}
      </div>

      {routing && (
        <Card title="Routing" subtitle="Deterministic signals from the saved EDA profile and a data sample (no LLM).">
          <DataTable
            columns={["Modality", "Score", "Evidence"]}
            rows={Object.entries(routing.scores).map(([name, score]) => [
              name === routing.modality ? `${name} (chosen)` : name,
              score.toFixed(2),
              (routing.evidence?.[name] || []).join("; ") || "-",
            ])}
            maxHeight={260}
          />
          {routing.suggestions?.length > 0 && (
            <p className="muted text-sm">
              Also looks like: <strong>{routing.suggestions.join(", ")}</strong>. Those specialist agents arrive in a later phase.
            </p>
          )}
        </Card>
      )}

      {profile && (
        <Card title="Data Profiler" subtitle={profile.summary}>
          <BulletList items={profile.key_findings} />
        </Card>
      )}
    </>
  );
}

function ReviewCard({ interrupt, onSubmit }) {
  const columns = interrupt.columns || [];
  const info = interrupt.target || {};
  const [target, setTarget] = useState(info.current ?? "");
  const [chosen, setChosen] = useState(() => new Set());

  useEffect(() => {
    setTarget(info.current ?? "");
    setChosen(new Set());
  }, [interrupt]);

  const toggle = (name) => {
    const next = new Set(chosen);
    next.has(name) ? next.delete(name) : next.add(name);
    setChosen(next);
  };
  const suggested = (interrupt.suggested_removals || []).filter((s) => s.column !== target);
  const candidates = info.candidates || [];
  const submit = () =>
    onSubmit({ columns: [...chosen].filter((c) => c !== target), target: target === "" ? null : target });

  return (
    <Card
      title="Review needed: target column and columns to remove"
      subtitle="The agents proposed a target and column roles. Nothing changes until you approve; the target column is never altered by an agent."
      className="approval-card"
    >
      <div className="target-pick">
        <label className="field">
          <span>Target column (what the model will predict)</span>
          <select value={target} onChange={(e) => setTarget(e.target.value)}>
            <option value="">No target (unsupervised / clustering)</option>
            {(info.allowed || []).map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <div className="text-sm">
          {info.current ? (
            <p className="m-0">
              Proposed: <strong>{info.current}</strong> ({info.problem_type}, source: {info.source})
            </p>
          ) : (
            <p className="m-0 muted">No target was proposed.</p>
          )}
          {candidates.length > 0 && (
            <ul className="m-0 mt-1 pl-4.5">
              {candidates.map((c) => (
                <li key={c.column}>
                  <button className="link-button" onClick={() => setTarget(c.column)}>
                    {c.column}
                  </button>{" "}
                  <span className="muted">
                    {c.problem_type} · {c.reason}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {suggested.length > 0 && (
        <div className="info-box">
          ℹ Suggested removals:{" "}
          <strong>{suggested.map((s) => `${s.column} (${s.reason})`).join(", ")}</strong>.{" "}
          <button className="link-button" onClick={() => setChosen(new Set([...chosen, ...suggested.map((s) => s.column)]))}>
            Tick these
          </button>
        </div>
      )}

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Remove</th>
              <th>Column</th>
              <th>Role</th>
              <th>Confidence</th>
              <th>Reason</th>
            </tr>
          </thead>
          <tbody>
            {columns.map((c) => {
              const isTarget = c.column === target;
              return (
                <tr key={c.column} className={chosen.has(c.column) && !isTarget ? "row-selected" : ""}>
                  <td>
                    <input
                      type="checkbox"
                      checked={chosen.has(c.column) && !isTarget}
                      disabled={isTarget}
                      onChange={() => toggle(c.column)}
                      aria-label={`Remove ${c.column}`}
                    />
                  </td>
                  <td>
                    <strong>{c.column}</strong>
                  </td>
                  <td>
                    <Badge tone={isTarget ? "aqua" : ROLE_TONE[c.role]}>{isTarget ? "target" : c.role}</Badge>
                  </td>
                  <td>{c.confidence}</td>
                  <td className="muted">{c.reason}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="approval-actions">
        <span className="muted">
          {target ? `Target: ${target} · ` : "No target · "}
          {chosen.size ? `${[...chosen].filter((c) => c !== target).length} column(s) will be removed` : "No columns will be removed"}
        </span>
        <button className="button" onClick={submit}>
          Approve & continue
        </button>
      </div>
    </Card>
  );
}

const RUN_LEVEL = { succeeded: "good", failed: "critical", running: "info" };

function AgentTimeline({ runs }) {
  const [open, setOpen] = useState(null);
  if (!runs.length) return <Empty>No agent has run yet.</Empty>;

  return (
    <Card
      title="Agent timeline"
      subtitle="Recorded in the database as each agent ran: source, model, attempts and duration are real values. Click a row for its validated output."
    >
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Agent</th>
              <th>Status</th>
              <th>Source</th>
              <th>Model</th>
              <th>Attempts</th>
              <th>Duration</th>
              <th>Rejected</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <Fragment key={r.id}>
                <tr className="timeline-row" onClick={() => setOpen(open === r.id ? null : r.id)}>
                  <td>
                    <strong>{r.agent}</strong>
                  </td>
                  <td>
                    <Level level={RUN_LEVEL[r.status] || "info"} />
                  </td>
                  <td>
                    <SourceBadge source={r.source} />
                  </td>
                  <td className="muted">{r.model || "-"}</td>
                  <td>{r.attempts || "-"}</td>
                  <td>{r.duration_ms != null ? `${(r.duration_ms / 1000).toFixed(1)} s` : "-"}</td>
                  <td>{r.rejected?.length || 0}</td>
                </tr>
                {open === r.id && (
                  <tr className="timeline-detail">
                    <td colSpan={7}>
                      {r.error && <ErrorBox error={r.error} />}
                      {r.fallback_reason && <p className="m-0 text-sm">Fallback used: {r.fallback_reason}</p>}
                      {r.rejected?.length > 0 && (
                        <>
                          <h3>Rejected by validation</h3>
                          <BulletList items={r.rejected.map((x) => `${JSON.stringify(x.item)}: ${x.reason}`)} />
                        </>
                      )}
                      <JsonView data={r.output} label="Validated output" />
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function MLStage({ title, plan, extra = [], state, withAction }) {
  if (!state) return <Empty>This stage has not run yet.</Empty>;
  const columnsAfter = state.cleaned_columns ?? state.encoded_columns ?? state.scaled_columns;
  const rejected = [plan, ...extra].flatMap((p) => p?.rejected || []);
  const fallbacks = [plan, ...extra].filter((p) => p?.source === "fallback");

  return (
    <>
      <div className="stat-grid">
        {state.original_rows !== undefined && (
          <Stat label="Rows" value={`${state.original_rows} → ${state.cleaned_rows}`} note={`${state.rows_removed} removed`} />
        )}
        <Stat label="Columns" value={`${state.original_columns} → ${columnsAfter}`} />
        <Stat label="Changes applied" value={state.changes.length} />
        <Stat label="Rejected LLM items" value={rejected.length} />
      </div>
      <Card title={`${title} plan`} actions={<SourceBadge source={plan?.source} />}>
        {fallbacks.length > 0 && (
          <div className="info-box">▲ Deterministic fallback policy used: {fallbacks.map((p) => p.fallback_reason).join("; ")}</div>
        )}
        <PlanTable actions={plan?.output?.actions} withAction={withAction} />
        {rejected.length > 0 && (
          <>
            <h3>Rejected by validation</h3>
            <BulletList items={rejected.map((x) => `${JSON.stringify(x.item)}: ${x.reason}`)} />
          </>
        )}
      </Card>
      <ExecutionCard state={state} />
    </>
  );
}

// ---------------------------------------------------------------------------
// Shared + legacy (Phase 1-2 runs)
// ---------------------------------------------------------------------------

const ROLE_TONE = {
  identifier: "neutral",
  entity_identifier: "neutral",
  numerical_feature: "blue",
  categorical_feature: "violet",
  datetime: "aqua",
  text: "neutral",
  boolean: "neutral",
  constant: "neutral",
};

function ColumnApproval({ interrupt, onSubmit }) {
  const columns = interrupt.columns || [];
  const [chosen, setChosen] = useState(() => new Set());

  useEffect(() => setChosen(new Set()), [interrupt]);

  const toggle = (name) => {
    const next = new Set(chosen);
    next.has(name) ? next.delete(name) : next.add(name);
    setChosen(next);
  };

  const suggested = columns.filter((c) => ["identifier", "constant"].includes(c.role)).map((c) => c.column);

  return (
    <Card
      title="Approval needed: which columns should be removed?"
      subtitle="The Column Identifier Agent classified every column. Only the columns you tick will be dropped; everything else is kept."
      className="approval-card"
    >
      {suggested.length > 0 && (
        <div className="info-box">
          ℹ Columns that usually carry no predictive signal: <strong>{suggested.join(", ")}</strong>.{" "}
          <button className="link-button" onClick={() => setChosen(new Set([...chosen, ...suggested]))}>
            Tick these
          </button>
        </div>
      )}

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Remove</th>
              <th>Column</th>
              <th>Role</th>
              <th>Confidence</th>
              <th>Reason</th>
            </tr>
          </thead>
          <tbody>
            {columns.map((c) => (
              <tr key={c.column} className={chosen.has(c.column) ? "row-selected" : ""}>
                <td>
                  <input
                    type="checkbox"
                    checked={chosen.has(c.column)}
                    onChange={() => toggle(c.column)}
                    aria-label={`Remove ${c.column}`}
                  />
                </td>
                <td>
                  <strong>{c.column}</strong>
                </td>
                <td>
                  <Badge tone={ROLE_TONE[c.role]}>{c.role}</Badge>
                </td>
                <td>{c.confidence}</td>
                <td className="muted">{c.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="approval-actions">
        <span className="muted">
          {chosen.size ? `${chosen.size} column(s) will be removed` : "No columns will be removed"}
        </span>
        <button className="button" onClick={() => onSubmit([...chosen])}>
          Approve & continue
        </button>
      </div>
    </Card>
  );
}

function RolesCard({ identifier }) {
  return (
    <Card title="Column roles" subtitle={identifier.summary}>
      <DataTable
        columns={["Column", "Role", "Confidence", "Reason"]}
        rows={identifier.columns.map((c) => [c.column, c.role, c.confidence, c.reason])}
        maxHeight={300}
      />
      <BulletList items={identifier.important_warnings} />
    </Card>
  );
}

function Results({ run }) {
  const [tab, setTab] = useState("clean");
  const tabs = [
    { id: "clean", label: "Cleaning" },
    { id: "encode", label: "Encoding" },
    { id: "scale", label: "Scaling" },
    { id: "downloads", label: "Downloads" },
  ];

  return (
    <>
      <Tabs tabs={tabs} active={tab} onChange={setTab} />
      {tab === "clean" && <CleaningResult plan={run.cleaning_plan} state={run.cleaning_state} removed={run.selected_columns_to_remove} />}
      {tab === "encode" && (
        <StageResult
          title="Categorical encoding"
          plan={run.categorical_encoding_plan}
          state={run.categorical_handling_state}
          columnsLabel="encoded_columns"
        />
      )}
      {tab === "scale" && (
        <StageResult title="Scaling" plan={run.scaling_plan} state={run.scaling_state} columnsLabel="scaled_columns" />
      )}
      {tab === "downloads" && <Downloads run={run} />}
    </>
  );
}

function PlanTable({ actions, withAction }) {
  if (!actions?.length) return <p className="muted">No actions planned.</p>;
  return (
    <DataTable
      columns={withAction ? ["Column", "Action", "Method", "Reason"] : ["Column", "Method", "Reason"]}
      rows={actions.map((a) =>
        withAction ? [a.column, a.action, a.method, a.reason] : [a.column, a.method, a.reason]
      )}
      maxHeight={360}
    />
  );
}

function CleaningResult({ plan, state, removed }) {
  return (
    <>
      <div className="stat-grid">
        <Stat label="Rows" value={`${state.original_rows} → ${state.cleaned_rows}`} note={`${state.rows_removed} removed`} />
        <Stat
          label="Columns"
          value={`${state.original_columns} → ${state.cleaned_columns}`}
          note={`${state.columns_removed} removed`}
        />
        <Stat label="Changes applied" value={state.changes.length} />
        <Stat label="Warnings" value={state.warnings.length} />
      </div>
      <Card title="Cleaning plan" subtitle={plan?.summary}>
        {removed?.length > 0 && (
          <p>
            Columns removed with your approval: <strong>{removed.join(", ")}</strong>
          </p>
        )}
        <PlanTable actions={plan?.actions} withAction />
      </Card>
      <ExecutionCard state={state} />
    </>
  );
}

function StageResult({ title, plan, state, columnsLabel }) {
  if (!state) return <Empty>This stage has not run yet.</Empty>;
  return (
    <>
      <div className="stat-grid">
        <Stat label="Columns" value={`${state.original_columns} → ${state[columnsLabel]}`} />
        <Stat label="Changes applied" value={state.changes.length} />
        <Stat label="Warnings" value={state.warnings.length} />
      </div>
      <Card title={`${title} plan`} subtitle={plan?.summary}>
        <PlanTable actions={plan?.actions} />
        <BulletList items={plan?.warnings} />
      </Card>
      <ExecutionCard state={state} />
    </>
  );
}

function ExecutionCard({ state }) {
  return (
    <Card title="What the executor actually did">
      {state.changes.length ? (
        <DataTable
          columns={["Column", "Change", "Details"]}
          rows={state.changes.map((c) => [
            c.column ?? "(all rows)",
            c.action ?? c.method,
            [
              c.method && c.action ? `method: ${c.method}` : null,
              c.rows_removed !== undefined ? `rows removed: ${c.rows_removed}` : null,
              c.new_columns ? `new columns: ${c.new_columns.length}` : null,
            ]
              .filter(Boolean)
              .join(" · "),
          ])}
          maxHeight={320}
        />
      ) : (
        <p className="muted">No changes were applied.</p>
      )}
      {state.warnings.length > 0 && (
        <>
          <h3>Warnings</h3>
          <BulletList items={state.warnings} />
        </>
      )}
      <JsonView data={state} />
    </Card>
  );
}

const ARTIFACT_LABELS = {
  cleaned: "After cleaning",
  encoded: "After categorical encoding",
  scaled: "After scaling (model-ready)",
};

function Downloads({ run }) {
  return (
    <Card
      title="Processed datasets"
      subtitle="Every stage is a new dataset version (see Datasets → Versions). The original upload is never changed."
    >
      <div className="grid grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-2.5">
        {run.artifacts.map((stage) => {
          const output = run.output_versions?.find((o) => o.stage === stage);
          return (
            <div key={stage} className="tile">
              <strong>
                {stage}
                {output ? ` · v${output.version}` : ""}
              </strong>
              <span className="muted text-xs">{ARTIFACT_LABELS[stage]}</span>
              <span className="flex gap-3 text-sm">
                <button className="link" onClick={() => api.downloadArtifact(run.id, stage, "csv")}>
                  CSV
                </button>
                {output && (
                  <button className="link" onClick={() => api.downloadArtifact(run.id, stage, "parquet")}>
                    Parquet
                  </button>
                )}
              </span>
            </div>
          );
        })}
      </div>
    </Card>
  );
}
