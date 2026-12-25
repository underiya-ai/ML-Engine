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
import { ApprovalPanel, KIND_LABEL, ROLE_TONE } from "../components/approvals";
import { LivePanel, TrainingResults } from "../components/training";

// Phase 3 orchestrator: each step lists the agents / executors that belong to it
const ML_STEPS = [
  { id: "analyse", label: "Route & analyse", agents: ["modality_router", "data_profiler", "data_quality", "column_roles", "problem_identification"], note: "Agents read the data and find the target" },
  { id: "review", label: "Your review", agents: ["human_review"], note: "You confirm target & columns" },
  { id: "plan", label: "Missing & outliers", agents: ["missing_values", "outliers"], note: "Gaps and extreme values" },
  { id: "clean", label: "Cleaning", agents: ["data_cleaning", "approve_cleaning", "cleaning_executor"], note: "Fix missing values & outliers" },
  { id: "encode", label: "Encoding", agents: ["encoding", "approve_encoding", "encoding_executor"], note: "Turn text into numbers" },
  { id: "scale", label: "Scaling", agents: ["scaling", "approve_scaling", "scaling_executor"], note: "Put numbers on one scale" },
  { id: "select", label: "Models", agents: ["feature_engineering", "model_selection", "approve_training"], note: "You pick which models to try" },
  { id: "train", label: "Training", agents: ["training", "evaluation"], note: "Train, tune and test" },
  { id: "recommend", label: "Recommendation", agents: ["recommendation", "final_report"], note: "The best model, explained" },
];

// Phase 7a: the Time-Series Lead Agent's steps (chosen when the router finds a timeline)
const TS_STEPS = [
  { id: "analyse", label: "Find the timeline", agents: ["modality_router", "ts_profiler", "forecast_problem"], note: "Date column and value to forecast" },
  { id: "review", label: "Your review", agents: ["approve_ts_review"], note: "What to forecast, how far ahead" },
  { id: "study", label: "Study the series", agents: ["ts_analysis"], note: "Gaps, trend, seasons" },
  { id: "clean", label: "Clean timeline", agents: ["ts_cleaning", "approve_ts_cleaning", "ts_cleaning_executor"], note: "Fill gaps, one regular step" },
  { id: "select", label: "Models", agents: ["forecast_model_selection", "approve_ts_training"], note: "You pick which models to try" },
  { id: "train", label: "Backtest & train", agents: ["ts_training", "ts_evaluation"], note: "Tested on the past, never the future" },
  { id: "recommend", label: "Forecast", agents: ["recommendation", "final_report"], note: "The best model and its forecast" },
];

// Phase 7b: the Anomaly Detection Lead Agent's steps (only when the user picks "Find unusual rows")
const AD_STEPS = [
  { id: "analyse", label: "Read the rows", agents: ["modality_router", "anomaly_profiler", "anomaly_problem"], note: "Columns and an optional label" },
  { id: "review", label: "Your review", agents: ["approve_anomaly_review"], note: "What the models look at" },
  { id: "prep", label: "Preparation", agents: ["anomaly_preparation", "approve_anomaly_prep"], note: "Gaps, categories, scale" },
  { id: "select", label: "Models", agents: ["anomaly_model_selection", "approve_anomaly_training"], note: "You pick which detectors to try" },
  { id: "train", label: "Training", agents: ["anomaly_training", "anomaly_threshold"], note: "Score every row" },
  { id: "cut", label: "Cut-off", agents: ["approve_anomaly_threshold"], note: "You choose how many to flag" },
  { id: "recommend", label: "Unusual rows", agents: ["anomaly_evaluation", "recommendation", "final_report"], note: "Flagged rows and why" },
];

// Phase 7c: the NLP Lead Agent's steps (free text is the main content)
const NLP_STEPS = [
  { id: "analyse", label: "Read the text", agents: ["modality_router", "nlp_profiler", "nlp_problem"], note: "Text columns and what to learn" },
  { id: "review", label: "Your review", agents: ["approve_nlp_review"], note: "Task, text and label" },
  { id: "prep", label: "Clean & mask", agents: ["nlp_preparation", "approve_nlp_prep", "nlp_prep_executor"], note: "Links, emails, phones, names" },
  { id: "label", label: "Labels / topics", agents: ["nlp_labeling", "approve_nlp_labeling", "nlp_topics", "nlp_topic_namer", "approve_nlp_topics"], note: "AI labels or topics, you check" },
  { id: "select", label: "Models", agents: ["nlp_model_selection", "approve_nlp_training"], note: "Words, meaning or fine-tuned" },
  { id: "train", label: "Training", agents: ["nlp_training", "nlp_evaluation", "nlp_topic_output"], note: "Tested on hidden texts" },
  { id: "recommend", label: "Results", agents: ["recommendation", "final_report"], note: "Best model and why" },
];

// Phase 7d: the Graph Lead Agent's steps (an edge list: each row links two nodes)
const GRAPH_STEPS = [
  { id: "analyse", label: "Read the links", agents: ["modality_router", "graph_profiler", "graph_problem"], note: "Edge columns and node table" },
  { id: "review", label: "Your review", agents: ["approve_graph_review"], note: "Predict nodes, links or find groups" },
  { id: "prep", label: "Clean the graph", agents: ["graph_preparation", "approve_graph_prep", "graph_prep_executor"], note: "Loops, repeats, lonely nodes" },
  { id: "select", label: "Models / groups", agents: ["graph_model_selection", "approve_graph_training", "graph_insights", "graph_community_namer", "approve_graph_communities"], note: "You pick models or the grouping" },
  { id: "train", label: "Training", agents: ["graph_training", "graph_evaluation", "graph_insight_output"], note: "Tested on hidden nodes / links" },
  { id: "recommend", label: "Results", agents: ["recommendation", "final_report"], note: "Best model and the graph" },
];

// Phase 7e: the Vision Lead Agent's steps (a ZIP of images)
const VISION_STEPS = [
  { id: "analyse", label: "Look at the images", agents: ["modality_router", "vision_profiler", "vision_problem"], note: "Classes, broken files, copies" },
  { id: "review", label: "Your review", agents: ["approve_vision_review", "approve_vision_prepare"], note: "Classes, then copies, sizes and the test split" },
  { id: "prep", label: "Prepare & features", agents: ["vision_prepare", "vision_features"], note: "Pretrained models read every image once" },
  { id: "select", label: "Models / groups", agents: ["vision_model_selection", "approve_vision_training", "vision_explore", "approve_vision_clusters"], note: "You pick models or the grouping" },
  { id: "train", label: "Training", agents: ["vision_training", "vision_evaluation", "vision_explore_output"], note: "Tested on hidden images" },
  { id: "recommend", label: "Results", agents: ["recommendation", "final_report"], note: "Best model and its mistakes" },
];

const MODALITIES = [
  { id: "", label: "Auto-detect" },
  { id: "tabular", label: "Table (predict a column)" },
  { id: "time_series", label: "Time series (forecast)" },
  { id: "anomaly", label: "Find unusual rows (anomalies)" },
  { id: "text", label: "Text (reviews, tickets, emails)" },
  { id: "graph", label: "Graph (links between things)" },
  { id: "image", label: "Images (a ZIP of pictures)" },
];

const modalityOf = (run) => run?.modality || run?.routing?.modality;
const isTimeSeries = (run) => modalityOf(run) === "time_series";
const isAnomaly = (run) => modalityOf(run) === "anomaly";
const isText = (run) => modalityOf(run) === "text";
const isGraph = (run) => modalityOf(run) === "graph";
const isVision = (run) => modalityOf(run) === "image";

const ACTIVE = ["queued", "running"];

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

// A step may hold agents of different branches (NLP: labelling OR topics OR training), so a step
// is done once a later step has started, or when the whole run has completed.
function mlStepIndex(run, steps) {
  if (run.status === "completed") return steps.length;
  const finished = new Set((run.agent_runs || []).filter((r) => r.status === "succeeded").map((r) => r.agent));
  const last = steps.reduce((found, step, i) => (step.agents.some((a) => finished.has(a)) ? i : found), -1);
  if (last === -1) return 0;
  return steps[last].agents.every((a) => finished.has(a)) ? last + 1 : last;
}

// Result tables of a graph run (one row per node / per suggested link) are not edge lists
const RESULT_STAGES = ["graph_nodes", "graph_links"];

// Following "latest": a new run starts on the nearest version that is an input, not a graph result
function inputVersion(versions, current, followsLatest) {
  let found = current;
  while (followsLatest && found && RESULT_STAGES.includes(found.label) && found.parent_version_id) {
    found = versions.find((v) => v.id === found.parent_version_id);
  }
  return found || current;
}

export default function Pipeline() {
  const { selected } = useDatasets();
  const picked = useVersions(selected);
  const versionInfo = inputVersion(picked.versions, picked.current, picked.followsLatest);
  const version = versionInfo?.version ?? picked.number;
  const queryClient = useQueryClient();
  const canRun = useCan("workflow:write");
  const canApprove = useCan("workflow:approve");
  const workflowId = useAppStore((s) => (selected ? s.workflowByDataset[selected.id] : null));
  const setWorkflow = useAppStore((s) => s.setWorkflow);
  const [target, setTarget] = useState("");
  const [modality, setModality] = useState("");

  useEffect(() => {
    setTarget("");
    setModality("");
  }, [selected?.id, version]);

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
    // The run continues in a background worker: poll while it is queued or running
    refetchInterval: (query) => (ACTIVE.includes(query.state.data?.status) ? 2000 : false),
  });

  const onRun = (data) => {
    setWorkflow(selected.id, data.id);
    queryClient.invalidateQueries({ queryKey: ["models", data.id] });
    queryClient.setQueryData(["workflow", data.id], data);
    queryClient.invalidateQueries({ queryKey: ["workflows", selected.id] });
    // Finished stages are new dataset versions: refresh the dataset list and version picker
    if (data.output_versions?.length) {
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
      queryClient.invalidateQueries({ queryKey: ["versions", selected.id] });
    }
  };

  const start = useMutation({
    mutationFn: () => api.startWorkflow(selected.id, version, target || null, modality || null),
    onSuccess: onRun,
  });
  // Every pause (review or plan gate) is an approval record; the decision is validated before the run continues
  const decide = useMutation({
    mutationFn: (decision) => api.decideApproval(run.data.approval_id, decision),
    onSuccess: (result) => onRun(result.workflow),
  });
  const retry = useMutation({ mutationFn: () => api.retryWorkflow(activeId), onSuccess: onRun });
  const cancel = useMutation({
    mutationFn: () => api.cancelWorkflow(activeId, null),
    onSuccess: onRun,
  });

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
  const busy = start.isPending || decide.isPending || retry.isPending || cancel.isPending;
  const steps = legacy ? LEGACY_STEPS : isTimeSeries(data) ? TS_STEPS : isAnomaly(data) ? AD_STEPS : isText(data) ? NLP_STEPS : isGraph(data) ? GRAPH_STEPS : isVision(data) ? VISION_STEPS : ML_STEPS;
  const index = data ? (legacy ? legacyStepIndex(data) : mlStepIndex(data, steps)) : -1;
  const current = busy ? (start.isPending ? 0 : index) : index;
  const working = busy || ACTIVE.includes(data?.status);
  const columns = (versionInfo?.schema || []).map((c) => c.name);

  return (
    <>
      <PageHeader
        title="ML Pipeline"
        subtitle={`Build a model from ${selected.name}. AI agents propose each step; you approve before anything happens. Data with dates becomes a forecast, free text (reviews, tickets) goes to the text agent, links between things (who pays whom) go to the graph agent, and "Find unusual rows" spots anomalies. The original file never changes.`}
        actions={
          canRun && (
            <div className="flex flex-wrap items-end gap-2.5">
              <label className="field inline">
                <span>Data type</span>
                <select value={modality} onChange={(e) => setModality(e.target.value)} disabled={busy}>
                  {MODALITIES.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </label>
              {modality !== "graph" && <label className="field inline">
                <span>{modality === "time_series" ? "Value to forecast (optional)" : modality === "anomaly" ? "Known-anomaly label (optional)" : modality === "text" ? "Label column (optional)" : "Target column (optional)"}</span>
                <select value={target} onChange={(e) => setTarget(e.target.value)} disabled={busy}>
                  <option value="">Auto-detect (agent proposes)</option>
                  {columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>}
              <button className="button" disabled={working || !version} onClick={() => start.mutate()}>
                {data ? `Start new run on v${version}` : `Start pipeline on v${version}`}
              </button>
            </div>
          )
        }
      />

      <ol className="stepper">
        {steps.map((s, i) => {
          const state = i < current ? "done" : i === current ? (working ? "running" : "current") : "todo";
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

      {start.isPending && <Loader text="Queuing the run..." />}
      {decide.isPending && <Loader text="Saving your decision..." />}
      {retry.isPending && <Loader text="Queuing a retry from the last checkpoint (finished agents do not run again)..." />}
      <ErrorBox error={start.error?.message || retry.error?.message || cancel.error?.message} />
      {decide.error && !decide.error.details?.length && <ErrorBox error={decide.error.message} />}
      <ErrorBox error={run.error?.message} />
      {data?.status === "failed" && !busy && (
        <div className="error-box flex flex-wrap items-center justify-between gap-2">
          <span>
            Pipeline failed: {data.error}
            {data.retry_count ? ` (retried ${data.retry_count}×)` : ""}
          </span>
          {canRun && (
            <span className="flex gap-2">
              <button className="button danger" onClick={() => cancel.mutate()}>
                Cancel run
              </button>
              <button className="button" onClick={() => retry.mutate()}>
                Retry from checkpoint
              </button>
            </span>
          )}
        </div>
      )}
      {data?.status === "cancelled" && !busy && (
        <div className="info-box">
          ℹ This run was cancelled
          {data.report?.cancelled_at ? ` at the ${KIND_LABEL[data.report.cancelled_at] || data.report.cancelled_at} approval` : ""}
          {data.report?.comment ? `: “${data.report.comment}”` : "."} Versions created before that stay available.
        </div>
      )}
      {data?.status === "awaiting_approval" && canRun && !busy && (
        <div className="flex justify-end">
          <button className="link-button text-sm" onClick={() => window.confirm("Cancel this run?") && cancel.mutate()}>
            Cancel this run
          </button>
        </div>
      )}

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
                <ColumnApproval
                  key={data.id}
                  interrupt={data.interrupt}
                  onSubmit={(cols) => decide.mutate({ action: "approve", columns_to_remove: cols })}
                />
              )}
              {data.cleaning_state && <Results run={data} />}
              {data.column_identifier && !data.interrupt && <RolesCard identifier={data.column_identifier} />}
            </>
          ) : (
            <MLRun
              run={data}
              canApprove={canApprove}
              onDecide={(d) => decide.mutate(d)}
              decideError={decide.error}
              canStop={canRun}
              onStop={() => window.confirm("Stop this run? Models already trained are kept.") && cancel.mutate()}
              stopping={cancel.isPending}
            />
          )}
        </>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------
// Phase 3 orchestrator run
// ---------------------------------------------------------------------------

function MLRun({ run, canApprove, onDecide, decideError, canStop, onStop, stopping }) {
  const report = run.report;
  const active = ACTIVE.includes(run.status);
  const trainingStarted = !!(run.agents?.training || run.agents?.evaluation || report?.training ||
    run.agent_runs?.some((r) => r.agent === "ts_training" || r.agent === "anomaly_training" || r.agent === "nlp_training" || r.agent === "nlp_topic_output" || r.agent === "graph_training" || r.agent === "graph_insight_output"));
  const [tab, setTab] = useState(trainingStarted ? "models" : "overview");
  // When training finishes, show its results
  useEffect(() => {
    if (run.status === "completed" && trainingStarted) setTab("models");
  }, [run.status, trainingStarted]);
  const tabs = [
    { id: "overview", label: "Overview" },
    ...(trainingStarted ? [{ id: "models", label: "Models" }] : []),
    { id: "log", label: "Live log" },
    { id: "agents", label: `Agents (${run.agent_runs?.length || 0})` },
    ...(run.agents?.ts_analysis ? [{ id: "series", label: "Series" }] : []),
    ...(run.stages?.cleaned ? [{ id: "clean", label: "Cleaning" }] : []),
    ...(run.stages?.encoded ? [{ id: "encode", label: "Encoding" }] : []),
    ...(run.stages?.scaled ? [{ id: "scale", label: "Scaling" }] : []),
    ...(run.artifacts?.length ? [{ id: "downloads", label: "Downloads" }] : []),
  ];

  return (
    <>
      {run.status === "unsupported" && <div className="info-box">ℹ {report?.message}</div>}
      {run.interrupt && run.status === "awaiting_approval" && canApprove && (
        <ApprovalPanel key={run.approval_id} payload={run.interrupt} onDecide={onDecide} error={decideError} />
      )}
      {active && <LivePanel run={run} canStop={canStop} onStop={onStop} stopping={stopping} />}
      <Tabs tabs={tabs} active={tab} onChange={setTab} />
      {tab === "overview" && <Overview run={run} />}
      {tab === "models" && (active ? <Empty>Results appear here when the run finishes.</Empty> : <TrainingResults run={run} />)}
      {tab === "log" && !active && <LivePanel run={run} />}
      {tab === "log" && active && <Empty>The live log is shown above while the run is working.</Empty>}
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
      {tab === "series" && <SeriesView run={run} />}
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
        <Stat label="Target" value={run.target_column ?? (run.review?.task === "llm_labeling" ? "label (you + AI)" : "none")} note={run.target_source ? `source: ${run.target_source}` : undefined} />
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
              Also looks like: <strong>{routing.suggestions.map((s) => SUGGESTION_LABEL[s] || s).join(", ")}</strong>. To use
              another one, start a new run and choose its data type.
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

// Phase 7a: what the time-series agents found and what the cleaning changed
function SeriesView({ run }) {
  const analysis = run.agents?.ts_analysis;
  const evidence = analysis?.evidence || {};
  const out = analysis?.output || {};
  const stage = run.stages?.ts_cleaned;
  const season = evidence.seasonality || {};
  const stat = evidence.stationarity || {};
  return (
    <>
      <div className="stat-grid">
        <Stat label="Frequency" value={out.frequency ?? "-"} note={`${out.points ?? "?"} points`} />
        <Stat label="Season" value={out.season_period ? `every ${out.season_period} steps` : "none found"} note={season.strength != null ? `strength ${season.strength}` : undefined} />
        <Stat label="Trend" value={out.trend ?? "-"} note={evidence.trend ? `strength ${evidence.trend.strength}` : undefined} />
        <Stat label="Stationary" value={out.stationary == null ? "n/a" : out.stationary ? "yes" : "no"} note={stat.adf_p != null ? `ADF p ${stat.adf_p} · KPSS p ${stat.kpss_p}` : stat.reason} />
        <Stat label="Missing timestamps" value={out.missing_timestamps ?? 0} />
      </div>
      <Card title="What the agents found" subtitle="Every number is computed from the data (statsmodels); no LLM is involved in this step.">
        <BulletList items={out.findings} />
      </Card>
      {stage && (
        <Card title="Cleaned timeline" subtitle="Saved as a new dataset version. The original upload is not changed.">
          <div className="stat-grid">
            <Stat label="Points" value={stage.points} note={`${stage.start?.slice(0, 10)} → ${stage.end?.slice(0, 10)}`} />
            <Stat label="Gaps filled" value={stage.gaps_filled} note={`method: ${stage.fill_method}`} />
            <Stat label="Values smoothed" value={stage.outliers_smoothed} />
          </div>
        </Card>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------
// Shared + legacy (Phase 1-2 runs)
// ---------------------------------------------------------------------------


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

const SUGGESTION_LABEL = { graph: "links between things (graph)", text: "free text (NLP)", anomaly: "unusual rows to find (anomaly detection)", time_series: "a time series", tabular: "a table" };

const ARTIFACT_LABELS = {
  anomaly_scored: "Every row with its anomaly score",
  cleaned: "After cleaning",
  encoded: "After categorical encoding",
  scaled: "After scaling (model-ready)",
  ts_cleaned: "Regular timeline, gaps filled",
  text_prepared: "Cleaned and masked text",
  text_labeled: "Every row labelled (yours + the model's)",
  text_topics: "Every row with its topic",
  graph_prepared: "Clean edge list (source, target, weight)",
  graph_nodes: "Every node: importance, community, prediction",
  graph_links: "Suggested new links for the most active nodes",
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
