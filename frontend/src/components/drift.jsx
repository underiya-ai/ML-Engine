import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api";
import { useDatasets } from "../hooks";
import { DriftBars } from "./charts";
import { Badge, Empty, ErrorBox, Level, fmt } from "./ui";

function chartData(column) {
  if (column.histogram) {
    const { edges, reference, current } = column.histogram;
    return reference.map((r, i) => ({ label: fmt((edges[i] + edges[i + 1]) / 2, 3), reference: r, current: current[i] }));
  }
  return (column.categories || []).map((c) => ({ label: c.value, reference: c.reference, current: c.current }));
}

function psiText(psi) {
  if (psi === undefined || psi === null) return "—";
  return `${fmt(psi, 3)} ${psi > 0.25 ? "(large)" : psi > 0.1 ? "(moderate)" : "(small)"}`;
}

function ColumnRow({ column }) {
  const [open, setOpen] = useState(false);
  const tested = column.test !== "none";
  return (
    <>
      <tr>
        <td>
          <button className="link" onClick={() => setOpen(!open)} aria-expanded={open}>
            {open ? "▾" : "▸"} {column.column}
          </button>
        </td>
        <td>{column.kind === "number" ? "number" : "category"}</td>
        <td>{tested ? <Level level={column.drift ? "warning" : "good"} /> : <span className="muted">{column.note}</span>}</td>
        <td>{tested ? `${column.test}: ${fmt(column.score, 4)} (limit ${column.threshold})` : "—"}</td>
        <td>{psiText(column.psi)}</td>
        <td>{(column.missing_reference * 100).toFixed(1)}% → {(column.missing_current * 100).toFixed(1)}%</td>
      </tr>
      {open && tested && (
        <tr>
          <td colSpan={6}>
            {column.reference && (
              <p className="muted m-0 mb-2 text-xs">
                Mean {fmt(column.reference.mean)} → {fmt(column.current.mean)} · median {fmt(column.reference.median)} →{" "}
                {fmt(column.current.median)} · spread {fmt(column.reference.std)} → {fmt(column.current.std)}
              </p>
            )}
            {column.new_categories?.length > 0 && (
              <p className="m-0 mb-2 text-xs">
                New values never seen in training: <strong>{column.new_categories.join(", ")}</strong>
              </p>
            )}
            <DriftBars data={chartData(column)} />
          </td>
        </tr>
      )}
    </>
  );
}

// Model page: compare new data with what the model was trained on (Phase 9)
export function DriftReport({ modelId, version }) {
  const { datasets } = useDatasets();
  const [source, setSource] = useState("dataset");
  const [datasetId, setDatasetId] = useState("");
  const [datasetVersion, setDatasetVersion] = useState("");
  const run = useMutation({
    mutationFn: () =>
      api.modelDrift(modelId, {
        version,
        source,
        dataset_id: source === "dataset" ? datasetId : null,
        dataset_version: source === "dataset" && datasetVersion ? Number(datasetVersion) : null,
      }),
  });
  const r = run.data;
  return (
    <div className="flex flex-col gap-4 text-sm">
      <p className="m-0">
        Has the data changed since training? Pick new data and compare it with the data this model learned from, column
        by column. Big changes mean the model may be less accurate now: check it, and retrain on newer data if needed.
      </p>
      <form
        className="flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          run.mutate();
        }}
      >
        <label className="field">
          <span>New data</span>
          <select className="input" value={source} onChange={(e) => setSource(e.target.value)}>
            <option value="dataset">A dataset in this workspace</option>
            <option value="predictions">Rows sent to this model</option>
          </select>
        </label>
        {source === "dataset" && (
          <>
            <label className="field">
              <span>Dataset</span>
              <select className="input" value={datasetId} onChange={(e) => setDatasetId(e.target.value)} required>
                <option value="">Choose...</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="field w-28">
              <span>Version</span>
              <input className="input" type="number" min="1" placeholder="latest" value={datasetVersion}
                     onChange={(e) => setDatasetVersion(e.target.value)} />
            </label>
          </>
        )}
        <button className="button" disabled={run.isPending || (source === "dataset" && !datasetId)}>
          {run.isPending ? "Comparing..." : "Compare"}
        </button>
      </form>
      {source === "predictions" && (
        <p className="muted m-0 text-xs">
          Rows are kept only when an admin turns on "Keep prediction inputs" for this workspace (sidebar). The newest 5,000
          per model are kept.
        </p>
      )}
      {run.error && <ErrorBox error={run.error.message} />}
      {r && (
        <>
          <div className={`callout ${r.dataset_drift ? "warning" : ""}`}>
            <Level level={r.dataset_drift ? "warning" : "good"} />{" "}
            <strong>{r.dataset_drift ? "The data has drifted." : "No big change."}</strong> {r.drifted_columns} of{" "}
            {r.compared_columns} columns changed ({Math.round(r.drift_share * 100)}%; drift is reported from{" "}
            {Math.round(r.share_threshold * 100)}%). {fmt(r.reference_rows)} training rows against {fmt(r.current_rows)} new
            rows{r.current.kind === "dataset" ? ` from ${r.current.name} v${r.current.version}` : " sent to the model"}.
          </div>
          {r.columns.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Column</th><th>Type</th><th>Changed?</th><th>Test</th><th>PSI</th><th>Missing</th></tr>
                </thead>
                <tbody>
                  {r.columns.map((c) => <ColumnRow key={c.column} column={c} />)}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty>No column could be compared.</Empty>
          )}
          {r.skipped.length > 0 && (
            <p className="muted m-0 text-xs">
              Not compared: {r.skipped.map((s) => `${s.column} (${s.reason})`).join(", ")}.
            </p>
          )}
          <p className="muted m-0 text-xs">
            <Badge>method</Badge> {r.method}. PSI (population stability index) is shown for reading: under 0.1 small, 0.1 to
            0.25 moderate, above 0.25 large.
          </p>
        </>
      )}
    </div>
  );
}
