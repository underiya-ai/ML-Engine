import { useEffect, useState } from "react";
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
  Loader,
  PageHeader,
  Stat,
  Tabs,
} from "../components/ui";

const STEPS = [
  { id: "analyse", label: "Profile & roles", agents: "Profile Extractor → Summary → Column Identifier" },
  { id: "approve", label: "Your approval", agents: "Human column selection" },
  { id: "clean", label: "Cleaning", agents: "Cleaning Plan → Cleaning Executor" },
  { id: "encode", label: "Encoding", agents: "Categorical Plan → Categorical Handling" },
  { id: "scale", label: "Scaling", agents: "Scaling Plan → Scaling Executor" },
];

function stepIndex(run) {
  if (!run) return -1;
  const done = run.artifacts || [];
  if (done.includes("scaled")) return 5;
  if (done.includes("encoded")) return 4;
  if (done.includes("cleaned")) return 3;
  if (run.selected_columns_to_remove) return 2;
  if (run.column_identifier) return 1;
  return 0;
}

export default function Pipeline() {
  const { selected } = useDatasets();
  const { number: version } = useVersions(selected);
  const queryClient = useQueryClient();
  const canRun = useCan("workflow:write");
  const canApprove = useCan("workflow:approve");
  const workflowId = useAppStore((s) => (selected ? s.workflowByDataset[selected.id] : null));
  const setWorkflow = useAppStore((s) => s.setWorkflow);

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

  const start = useMutation({ mutationFn: () => api.startWorkflow(selected.id, version), onSuccess: onRun });
  const resume = useMutation({
    mutationFn: (columns) => api.resumeWorkflow(activeId, columns),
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
  const busy = start.isPending || resume.isPending;
  const current = busy ? stepIndex(data) + (resume.isPending ? 1 : 0) : stepIndex(data);

  return (
    <>
      <PageHeader
        title="ML Pipeline"
        subtitle={`LangGraph agents prepare ${selected.name} for training. Nothing is removed without your approval; every stage is saved as a new dataset version and the original is never changed.`}
        actions={
          canRun && (
            <button className="button" disabled={busy || !version} onClick={() => start.mutate()}>
              {data ? `Start new run on v${version}` : `Start pipeline on v${version}`}
            </button>
          )
        }
      />

      <ol className="stepper">
        {STEPS.map((s, i) => {
          const state = i < current ? "done" : i === current ? (busy ? "running" : "current") : "todo";
          return (
            <li key={s.id} className={`step step-${state}`}>
              <span className="step-dot">{state === "done" ? "✔" : i + 1}</span>
              <div>
                <strong>{s.label}</strong>
                <small>{s.agents}</small>
              </div>
            </li>
          );
        })}
      </ol>

      {start.isPending && <Loader text="Profiling the data and identifying column roles (LLM agents, ~20–60 s)..." />}
      {resume.isPending && <Loader text="Cleaning, encoding and scaling (LLM agents, ~30–90 s)..." />}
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
            <div className="info-box">ℹ This run is waiting for column approval by a member with approval rights.</div>
          )}
          {data.interrupt && canApprove && (
            <ColumnApproval
              key={data.id}
              interrupt={data.interrupt}
              onSubmit={(cols) => resume.mutate(cols)}
            />
          )}
          {data.cleaning_state && <Results run={data} />}
          {data.column_identifier && !data.interrupt && <RolesCard identifier={data.column_identifier} />}
        </>
      )}
    </>
  );
}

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
