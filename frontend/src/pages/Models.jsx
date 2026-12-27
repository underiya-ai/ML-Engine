import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { api } from "../api";
import { useCan } from "../hooks";
import { Badge, Card, DataTable, Empty, ErrorBox, JsonView, Loader, PageHeader, Stat, Tabs, fmt } from "../components/ui";
import { ForecastChart } from "../components/charts";
import { ApiSnippets, inputKind } from "../components/modelApi";
import { DriftReport } from "../components/drift";
import NotebookButton from "../components/NotebookButton";

// The same folder name the server gives the ZIP
const safeName = (name) => name.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 60) || "model";

const STAGE_TONE = { production: "aqua", staging: "blue", none: "neutral", archived: "amber" };
const score = (v) => (v == null ? "-" : Number(v).toFixed(4));

export default function Models() {
  const [params, setParams] = useSearchParams();
  const selectedId = params.get("model");
  const models = useQuery({ queryKey: ["registry-models"], queryFn: api.registryModels });
  const tracking = useQuery({ queryKey: ["tracking"], queryFn: api.trackingStatus });
  const canKeys = useCan("apikey:manage");
  const [tab, setTab] = useState("models");

  useEffect(() => {
    if (!selectedId && models.data?.length) setParams({ model: models.data[0].id }, { replace: true });
  }, [selectedId, models.data, setParams]);

  return (
    <>
      <PageHeader
        title="Models"
        subtitle="Your saved models. Try a prediction here, upload a CSV for many predictions, or connect your own app with an API key."
        actions={
          tracking.data && (
            <span className="muted text-sm">
              MLflow:{" "}
              {tracking.data.enabled ? (
                tracking.data.ui_url ? (
                  <a className="link" href={tracking.data.ui_url} target="_blank" rel="noreferrer">
                    on (open UI)
                  </a>
                ) : (
                  "on"
                )
              ) : (
                "not configured"
              )}
            </span>
          )
        }
      />
      <Tabs
        tabs={[
          { id: "models", label: "Registry" },
          ...(canKeys ? [{ id: "keys", label: "API keys" }] : []),
        ]}
        active={tab}
        onChange={setTab}
      />
      {tab === "keys" ? (
        <ApiKeys />
      ) : models.isLoading ? (
        <Loader text="Loading models..." />
      ) : models.error ? (
        <ErrorBox error={models.error} />
      ) : !models.data.length ? (
        <Empty>
          <strong className="block text-ink">No models yet</strong>
          Run the ML Pipeline on a dataset. When training finishes, press <strong>Register</strong> next to a model in
          its leaderboard, and it appears here.
        </Empty>
      ) : (
        <div className="grid gap-4 lg:grid-cols-[260px_1fr]">
          <div className="flex flex-col gap-2">
            {models.data.map((m) => (
              <button
                key={m.id}
                className={`tile text-left ${m.id === selectedId ? "active" : ""}`}
                onClick={() => setParams({ model: m.id })}
              >
                <strong className="truncate">{m.name}</strong>
                <span className="muted text-xs">
                  {m.problem_type} · {m.version_count} version{m.version_count === 1 ? "" : "s"}
                </span>
                <span className="text-xs">
                  {m.production_version ? (
                    <Badge tone="aqua">production v{m.production_version}</Badge>
                  ) : (
                    <span className="muted">no production version</span>
                  )}
                </span>
              </button>
            ))}
          </div>
          {selectedId && <ModelDetail key={selectedId} modelId={selectedId} />}
        </div>
      )}
    </>
  );
}

function ModelDetail({ modelId }) {
  const queryClient = useQueryClient();
  const canWrite = useCan("model:write");
  const canDeploy = useCan("model:deploy");
  const model = useQuery({ queryKey: ["model", modelId], queryFn: () => api.model(modelId) });
  const usage = useQuery({ queryKey: ["model-usage", modelId], queryFn: () => api.modelUsage(modelId) });
  const [selected, setSelected] = useState(null);
  const stage = useMutation({
    mutationFn: ({ version, value }) => api.setStage(modelId, version, value),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["model", modelId] });
      queryClient.invalidateQueries({ queryKey: ["registry-models"] });
    },
  });

  if (model.isLoading) return <Loader text="Loading model..." />;
  if (model.error) return <ErrorBox error={model.error} />;
  const m = model.data;
  const version = selected ?? m.production_version ?? m.latest_version;
  const usageBy = Object.fromEntries((usage.data?.versions || []).map((u) => [u.version, u]));

  const stageButton = (v, value, label, needsDeploy) =>
    v.stage !== value &&
    (needsDeploy ? canDeploy : canWrite) && (
      <button
        className="link"
        disabled={stage.isPending}
        onClick={() => stage.mutate({ version: v.version, value })}
      >
        {label}
      </button>
    );

  return (
    <div className="flex flex-col gap-4">
      <Card title={m.name} subtitle={m.description || `${m.problem_type} model`}>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Version</th>
                <th>Model</th>
                <th>Stage</th>
                <th>{m.problem_type === "forecasting" ? "Backtest" : m.problem_type === "anomaly_detection" ? "Score" : "CV score"}</th>
                <th>Holdout</th>
                <th>Requests</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {m.versions.map((v) => (
                <tr key={v.version} className={v.version === version ? "row-selected" : ""}>
                  <td>
                    <button className="link" onClick={() => setSelected(v.version)}>
                      v{v.version}
                    </button>
                  </td>
                  <td>{v.label}</td>
                  <td>
                    <Badge tone={STAGE_TONE[v.stage]}>{v.stage}</Badge>
                  </td>
                  <td>
                    {score(v.cv_mean)} <span className="muted text-xs">{v.metric}</span>
                  </td>
                  <td>{score(v.test_metrics?.[v.metric])}</td>
                  <td>{usageBy[v.version]?.requests ?? 0}</td>
                  <td>
                    <span className="flex flex-wrap gap-3">
                      {stageButton(v, "staging", "Staging", false)}
                      {stageButton(v, "production", "Production", true)}
                      {stageButton(v, "archived", "Archive", true)}
                      <button
                        className="link"
                        onClick={() => api.downloadModelVersion(modelId, v.version, `${m.name}-v${v.version}.joblib`)}
                      >
                        Download
                      </button>
                      <NotebookButton
                        download={() =>
                          api.exportModelVersion(modelId, v.version, `${safeName(m.name)}-v${v.version}.zip`)
                        }
                      />
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {stage.error && <ErrorBox error={stage.error} />}
        {!canDeploy && <p className="muted text-xs">Only admins can move a version to production or archive it.</p>}
      </Card>
      {version && <VersionPanel key={version} modelId={modelId} version={version} />}
    </div>
  );
}

function VersionPanel({ modelId, version }) {
  const [tab, setTab] = useState("try");
  const card = useQuery({ queryKey: ["model-card", modelId, version], queryFn: () => api.modelCard(modelId, version) });
  if (card.isLoading) return <Loader text="Loading model card..." />;
  if (card.error) return <ErrorBox error={card.error} />;
  const c = card.data;
  const forecasting = c.problem_type === "forecasting";
  const image = (c.input_schema || []).some((col) => col.kind === "image");
  return (
    <Card
      title={`Version ${version} · ${c.version.label}`}
      subtitle={forecasting ? "See its forecast, read its card, or call it from your own code." : "Try it, run a CSV, read its card, or call it from your own code."}
      actions={<Badge tone={STAGE_TONE[c.version.stage]}>{c.version.stage}</Badge>}
    >
      <Tabs
        tabs={[
          { id: "try", label: forecasting ? "Forecast" : "Try it" },
          ...(forecasting || image ? [] : [{ id: "batch", label: "Batch CSV" }]),
          { id: "card", label: "Model card" },
          ...(forecasting || image || c.problem_type?.startsWith("graph_") ? [] : [{ id: "drift", label: "Drift" }]),
          { id: "api", label: "Use from code" },
        ]}
        active={tab}
        onChange={setTab}
      />
      {c.warnings?.length > 0 && (
        <div className="callout warning text-sm">
          {c.warnings.map((w) => (
            <div key={w}>▲ {w}</div>
          ))}
        </div>
      )}
      {tab === "try" &&
        (forecasting ? (
          <ForecastIt modelId={modelId} version={version} card={c} />
        ) : image ? (
          <ImageTryIt modelId={modelId} version={version} card={c} />
        ) : (
          <TryIt modelId={modelId} version={version} card={c} />
        ))}
      {tab === "batch" && <BatchPredict modelId={modelId} version={version} card={c} />}
      {tab === "card" && <ModelCard card={c} />}
      {tab === "drift" && <DriftReport modelId={modelId} version={version} />}
      {tab === "api" && <UseFromCode modelId={modelId} card={c} />}
    </Card>
  );
}

// Phase 7a: a forecasting model needs no input rows, only how many steps ahead
function ForecastIt({ modelId, version, card }) {
  const info = card.forecast || {};
  const [horizon, setHorizon] = useState(info.horizon || 7);
  const canPredict = useCan("model:predict");
  const run = useMutation({ mutationFn: () => api.forecast(modelId, version, Number(horizon)) });
  const rows = run.data?.forecast || [];

  return (
    <div className="mt-4 flex flex-col gap-4">
      <form
        className="flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          run.mutate();
        }}
      >
        <label className="field inline">
          <span>
            Steps ahead (1-{info.max_horizon ?? "?"}, {info.frequency})
          </span>
          <input className="input w-32" type="number" min={1} max={info.max_horizon} value={horizon} onChange={(e) => setHorizon(e.target.value)} />
        </label>
        <button className="button" disabled={!canPredict || run.isPending}>
          {run.isPending ? "Forecasting..." : "Show forecast"}
        </button>
        <span className="muted text-sm">
          Starts after {String(info.last_timestamp || "").replace("T00:00:00", "")}, the last point the model was trained on.
        </span>
      </form>
      {run.error && <ErrorBox error={run.error} />}
      {rows.length > 0 && (
        <>
          <ForecastChart history={info.history || { timestamps: [], values: [] }} future={rows} height={280} />
          <DataTable
            columns={["Date", `Forecast ${card.target}`, "80% range", "95% range"]}
            rows={rows.map((f) => [
              f.timestamp.replace("T00:00:00", ""),
              fmt(f.forecast),
              `${fmt(f.lower_80)} to ${fmt(f.upper_80)}`,
              `${fmt(f.lower_95)} to ${fmt(f.upper_95)}`,
            ])}
            maxHeight={260}
          />
          <p className="muted m-0 text-xs">
            {run.data.model} v{run.data.version} · {run.data.latency_ms} ms · {run.data.interval_note}
          </p>
        </>
      )}
    </div>
  );
}

function TryIt({ modelId, version, card }) {
  const initial = useMemo(
    () => Object.fromEntries(card.input_schema.map((col) => [col.name, col.example ?? ""])),
    [card],
  );
  const [values, setValues] = useState(initial);
  const canPredict = useCan("model:predict");
  const predict = useMutation({
    mutationFn: () => {
      const record = {};
      for (const col of card.input_schema) {
        const value = values[col.name];
        record[col.name] = value === "" || value === null ? null : value;
      }
      return api.predict(modelId, version, [record]);
    },
  });
  const row = predict.data?.predictions?.[0];

  return (
    <div className="mt-4 grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
      <form
        className="grid content-start gap-3 sm:grid-cols-2"
        onSubmit={(e) => {
          e.preventDefault();
          predict.mutate();
        }}
      >
        {card.input_schema.map((col) => (
          <label key={col.name} className={`field ${col.free_text ? "sm:col-span-2" : ""}`}>
            <span>
              {col.name} <span className="muted">({col.kind}{col.used_for ? `, ${col.used_for}` : ""}{col.optional ? ", optional" : ""})</span>
            </span>
            {col.free_text ? (
              <textarea
                className="input min-h-24"
                value={values[col.name] ?? ""}
                onChange={(e) => setValues({ ...values, [col.name]: e.target.value })}
              />
            ) : col.categories ? (
              <select
                className="input"
                value={values[col.name] ?? ""}
                onChange={(e) => setValues({ ...values, [col.name]: e.target.value })}
              >
                <option value="">(missing)</option>
                {col.categories.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            ) : (
              <input
                className="input"
                type={col.kind === "number" ? "number" : col.kind === "datetime" ? "date" : "text"}
                step="any"
                value={values[col.name] ?? ""}
                onChange={(e) => setValues({ ...values, [col.name]: e.target.value })}
              />
            )}
          </label>
        ))}
        <div className="sm:col-span-2">
          <button className="button" disabled={!canPredict || predict.isPending}>
            {predict.isPending ? "Predicting..." : "Predict"}
          </button>
        </div>
      </form>
      <div className="rounded-xl bg-canvas p-4">
        {!row && !predict.error && (
          <p className="muted m-0 text-sm">
            The form is filled with a real example row. Change any value and press <strong>Predict</strong> to see what
            the model says.
          </p>
        )}
        {predict.error && <ErrorBox error={predict.error} />}
        {row && (
          <div className="flex flex-col gap-3">
            {row.links ? (
              <>
                <Stat label={`Top ${row.k} new links for ${row.source}`} value={row.links.length} note={`${predict.data.model} v${predict.data.version} · ${predict.data.latency_ms} ms`} />
                {row.links.length ? (
                  <table>
                    <thead>
                      <tr>
                        <th>Node</th>
                        <th>Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {row.links.map((l) => (
                        <tr key={l.target}>
                          <td>{l.target}</td>
                          <td>{l.score}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <p className="muted m-0 text-sm">No candidate: this node has no neighbours of neighbours yet.</p>
                )}
              </>
            ) : row.score !== undefined ? (
              <>
                <Stat label={`Link score ${row.source} → ${row.target}`} value={row.score} note={`${predict.data.model} v${predict.data.version} · ${predict.data.latency_ms} ms`} />
                <div>
                  <Badge tone={row.already_linked ? "neutral" : "aqua"}>{row.already_linked ? "Already linked" : "Not linked yet"}</Badge>
                </div>
                <p className="muted m-0 text-xs">Higher = more likely. Compare scores between pairs; one score alone is not a probability.</p>
              </>
            ) : row.anomaly_score !== undefined ? (
              <>
                <Stat
                  label="Anomaly score (0 = typical, 1 = most unusual)"
                  value={row.anomaly_score.toFixed(4)}
                  note={`${predict.data.model} v${predict.data.version} · ${predict.data.latency_ms} ms`}
                />
                <div>
                  <Badge tone={row.is_anomaly ? "amber" : "aqua"}>{row.is_anomaly ? "▲ Flagged as unusual" : "✔ Looks normal"}</Badge>
                </div>
                {row.reasons?.length > 0 && (
                  <div>
                    {row.reasons.map((text) => (
                      <span key={text} className="reason-chip">
                        {text}
                      </span>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <Stat
                label={card.problem_type === "clustering" ? "Cluster" : `Predicted ${card.target}`}
                value={row.topic ?? String(row.cluster ?? row.prediction)}
                note={`${predict.data.model} v${predict.data.version} · ${predict.data.latency_ms} ms`}
              />
            )}
            {row.label_source && (
              <div>
                <Badge tone={row.label_source === "known" ? "blue" : "aqua"}>
                  {row.label_source === "known" ? `Known label: ${row.known_label}` : "Predicted by the model (no known label)"}
                </Badge>
              </div>
            )}
            {row.top_words?.length > 0 && (
              <div>
                <p className="muted m-0 mb-1 text-xs">Words that pushed this answer</p>
                {row.top_words.map((w) => (
                  <span key={w} className="reason-chip">
                    {w}
                  </span>
                ))}
              </div>
            )}
            {row.probabilities && (
              <table>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Probability</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(row.probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .map(([label, p]) => (
                      <tr key={label}>
                        <td>{label}</td>
                        <td>{(p * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function BatchPredict({ modelId, version, card }) {
  const [file, setFile] = useState(null);
  const run = useMutation({
    mutationFn: () => api.predictFile(modelId, version, file, `predictions-v${version}.csv`),
  });
  return (
    <div className="flex flex-col gap-3">
      <p className="muted text-sm">
        Upload a CSV with these columns: {card.input_schema.map((c) => c.name).join(", ")}. You get the same file back
        with prediction columns added.
      </p>
      <input type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0] || null)} />
      <div>
        <button className="button" disabled={!file || run.isPending} onClick={() => run.mutate()}>
          {run.isPending ? "Predicting..." : "Predict and download"}
        </button>
      </div>
      {run.error && <ErrorBox error={run.error} />}
      {run.isSuccess && <p className="text-sm">Done: the predictions file was downloaded.</p>}
    </div>
  );
}

function ModelCard({ card }) {
  const metrics = Object.entries(card.version.test_metrics || {}).filter(([, v]) => typeof v === "number");
  return (
    <div className="flex flex-col gap-4">
      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="Problem" value={card.problem_type} note={card.target ? `target: ${card.target}` : undefined} />
        <Stat label={`${card.problem_type === "forecasting" ? "Backtest" : card.problem_type === "anomaly_detection" ? "Measured" : "CV"} ${card.version.metric}`} value={score(card.version.cv_mean)} note={`± ${score(card.version.cv_std)}`} />
        <Stat label="Trials" value={card.training?.trials ?? "-"} note={`rank ${card.training?.rank ?? "-"} in its run`} />
      </div>
      {metrics.length > 0 && (
        <>
          <h3>
            {card.problem_type === "forecasting"
              ? "Holdout metrics (the last points of the series, never used for tuning)"
              : card.problem_type === "anomaly_detection"
                ? "Results (with a label: the 30% of rows never used for tuning)"
                : "Holdout metrics (20% never used for tuning)"}
          </h3>
          <div className="grid gap-2 sm:grid-cols-4">
            {metrics.map(([k, v]) => (
              <Stat key={k} label={k} value={score(v)} />
            ))}
          </div>
        </>
      )}
      <h3>Input columns</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Column</th>
              <th>Type</th>
              <th>Example</th>
            </tr>
          </thead>
          <tbody>
            {card.input_schema.map((c) => (
              <tr key={c.name}>
                <td>{c.name}</td>
                <td>{c.kind}</td>
                <td className="muted">{c.example == null ? "-" : String(c.example)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {card.engineered_features?.length > 0 && (
        <p className="muted text-sm">
          Engineered features are recomputed from these columns at prediction time:{" "}
          {card.engineered_features.map((f) => f.name || `${f.columns[0]} date parts`).join(", ")}.
        </p>
      )}
      <p className="muted text-xs">
        SHA-256 {card.sha256.slice(0, 16)}… · libraries:{" "}
        {Object.entries(card.library_versions || {})
          .map(([k, v]) => `${k} ${v}`)
          .join(", ")}
        {card.version.mlflow_run_id && ` · MLflow run ${card.version.mlflow_run_id.slice(0, 8)}`}
      </p>
      <JsonView data={card} label="Full model card (JSON)" />
    </div>
  );
}

// Phase 7e: an image model takes picture files (up to 10), not rows
function ImageTryIt({ modelId, version, card }) {
  const [files, setFiles] = useState([]);
  const [previews, setPreviews] = useState([]);
  const canPredict = useCan("model:predict");
  const predict = useMutation({ mutationFn: () => api.predictImage(modelId, version, files) });
  useEffect(() => {
    const urls = files.map((f) => URL.createObjectURL(f));
    setPreviews(urls);
    return () => urls.forEach((u) => URL.revokeObjectURL(u));
  }, [files]);
  const rows = predict.data?.predictions || [];
  return (
    <div className="flex flex-col gap-3">
      <label className="field">
        <span>Choose up to 10 images (jpg, png, webp, bmp, gif, tiff; at most 10 MB each)</span>
        <input
          type="file"
          multiple
          accept=".jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff"
          onChange={(e) => {
            setFiles([...e.target.files].slice(0, 10));
            predict.reset();
          }}
        />
      </label>
      <div>
        <button className="button" disabled={!files.length || !canPredict || predict.isPending} onClick={() => predict.mutate()}>
          {predict.isPending ? "Predicting..." : `Predict ${files.length || ""} image${files.length === 1 ? "" : "s"}`}
        </button>
      </div>
      {predict.error && <ErrorBox error={predict.error.message} />}
      {files.length > 0 && (
        <div className="thumb-row">
          {files.map((f, i) => {
            const row = rows[i];
            const top = row?.probabilities ? Math.max(...Object.values(row.probabilities)) : null;
            return (
              <figure key={f.name + i} className="thumb" style={{ width: 120 }}>
                <div className="thumb-box" style={{ width: 120, height: 120 }}>
                  {previews[i] && <img src={previews[i]} alt={f.name} />}
                </div>
                <figcaption className="text-xs">
                  {row ? (
                    <>
                      <Badge tone="blue">{String(row.prediction)}</Badge> {top !== null && `${(top * 100).toFixed(1)}%`}
                    </>
                  ) : (
                    f.name
                  )}
                </figcaption>
              </figure>
            );
          })}
        </div>
      )}
      {predict.data && (
        <p className="muted m-0 text-xs">
          {predict.data.model} v{predict.data.version} · {predict.data.latency_ms} ms · classes: {(card.classes || []).join(", ")}
        </p>
      )}
    </div>
  );
}

function UseFromCode({ modelId, card }) {
  const kind = inputKind(card);
  const action = { forecast: "forecast", image: "predict-image", records: "predict" }[kind];
  const url = `${window.location.origin}/api/v1/models/${modelId}/${action}`;
  return (
    <div className="flex flex-col gap-3 text-sm">
      <p className="m-0">
        Create a key in the <strong>API keys</strong> tab (admins), ideally one for <strong>this model only</strong>, or
        press <strong>Use as API</strong> on the training leaderboard to do everything in one step. This URL always uses
        the production version; add <code>?version=N</code> to pin one.
      </p>
      {kind === "image" && (
        <p className="m-0">
          Image models take picture files (multipart form, field <code>files</code>, up to 10 per request).
        </p>
      )}
      <ApiSnippets url={url} kind={kind} example={card.example_record} horizon={card.forecast?.horizon} />
      {card.usage?.note && <p className="muted m-0">{card.usage.note}</p>}
    </div>
  );
}

function ApiKeys() {
  const queryClient = useQueryClient();
  const keys = useQuery({ queryKey: ["api-keys"], queryFn: api.apiKeys });
  const models = useQuery({ queryKey: ["registry-models"], queryFn: api.registryModels });
  const [name, setName] = useState("");
  const [modelId, setModelId] = useState("");
  const [days, setDays] = useState("");
  const [created, setCreated] = useState(null);
  const create = useMutation({
    mutationFn: () => api.createApiKey({ name: name.trim(), expires_days: days ? Number(days) : null, model_id: modelId || null }),
    onSuccess: (data) => {
      setCreated(data);
      setName("");
      queryClient.invalidateQueries({ queryKey: ["api-keys"] });
    },
  });
  const revoke = useMutation({
    mutationFn: (id) => api.revokeApiKey(id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["api-keys"] }),
  });

  return (
    <div className="flex flex-col gap-4">
      <Card title="New API key" subtitle="A key can only call predict endpoints: of one model, or of every model in this workspace.">
        <form
          className="flex flex-wrap items-end gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            if (name.trim()) create.mutate();
          }}
        >
          <label className="field inline">
            <span>Name</span>
            <input className="input" value={name} maxLength={120} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="field">
            <span>Can call</span>
            <select className="input" value={modelId} onChange={(e) => setModelId(e.target.value)}>
              <option value="">All models in this workspace</option>
              {(models.data || []).map((m) => (
                <option key={m.id} value={m.id}>
                  Only {m.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Expires after (days, optional)</span>
            <input className="input" type="number" min="1" max="730" value={days} onChange={(e) => setDays(e.target.value)} />
          </label>
          <button className="button" disabled={!name.trim() || create.isPending}>
            Create key
          </button>
        </form>
        {create.error && <ErrorBox error={create.error} />}
        {created && (
          <div className="callout warning mt-3 text-sm">
            <strong>{created.note}</strong>
            <pre className="log-box mt-2 select-all">{created.key}</pre>
          </div>
        )}
      </Card>
      <Card title="Keys">
        {keys.isLoading ? (
          <Loader />
        ) : keys.error ? (
          <ErrorBox error={keys.error} />
        ) : !keys.data.length ? (
          <Empty>No keys yet.</Empty>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Key</th>
                  <th>Can call</th>
                  <th>Status</th>
                  <th>Last used</th>
                  <th>Expires</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {keys.data.map((k) => (
                  <tr key={k.id}>
                    <td>{k.name}</td>
                    <td className="font-mono">{k.prefix}…</td>
                    <td>{k.model_id ? <Badge tone="violet">{k.model_name}</Badge> : <span className="muted">all models</span>}</td>
                    <td>
                      <Badge tone={k.active ? "aqua" : "amber"}>{k.active ? "active" : k.revoked_at ? "revoked" : "expired"}</Badge>
                    </td>
                    <td>{k.last_used_at ? new Date(k.last_used_at).toLocaleString() : "never"}</td>
                    <td>{k.expires_at ? new Date(k.expires_at).toLocaleDateString() : "never"}</td>
                    <td>
                      {!k.revoked_at && (
                        <button className="link" onClick={() => revoke.mutate(k.id)} disabled={revoke.isPending}>
                          Revoke
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
