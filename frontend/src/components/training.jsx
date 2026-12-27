import { useEffect, useRef, useState } from "react";
import { HyperparamPanel, SourceBadge, useHyperparams, withHyperparams } from "./hyperparams";
import { RemoteCell, RemoteHeader, RemoteNotes, useRemoteChoice } from "./remoteChoice";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { useCan } from "../hooks";
import { api } from "../api";
import { Badge, BulletList, Card, DataTable, Empty, Stat, fmt } from "./ui";
import { ForecastChart, HBars, ScoreHistogram } from "./charts";
import { TextFindings } from "./textFindings";
import { GraphFindings } from "./graphFindings";
import { VisionFindings } from "./visionFindings";
import { UseAsApiButton } from "./modelApi";
import NotebookButton from "./NotebookButton";
import { FitBadge, FitCheckCard, FixOfCard } from "./fitCheck";
import { ImbalanceChoice, PerClass } from "./imbalance";

// Phase 5: the training approval (the user picks the models), the live training panel and the results.
// Every number shown here comes from the server (model_candidates / workflow events); nothing is estimated in the UI.

const LEVEL_TONE = { simple: "aqua", moderate: "amber", complex: "violet" };
const STATUS_TONE = { trained: "aqua", training: "blue", pending: "neutral", failed: "violet", stopped: "amber" };

// Remote GPU run steps (model_candidates.details.remote.progress.phase), in plain words.
const GPU_PHASE = {
  uploading: "Uploading the training data",
  preparing: "Kaggle is preparing the data",
  starting: "Starting a GPU",
  queued: "Waiting for a free GPU (Kaggle queue)",
  running: "Training on the GPU",
  downloading: "Downloading the trained model",
};

const elapsed = (since) => {
  if (!since) return "";
  const s = Math.max(0, Math.round(Date.now() / 1000 - since));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
};

// Re-renders every second while something is live, so elapsed times keep moving between polls.
function useTicker(active) {
  const [, setNow] = useState(0);
  useEffect(() => {
    if (!active) return undefined;
    const id = setInterval(() => setNow((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [active]);
}

// Phase 10: a tabular search on the approver's own computer (model_candidates.details.away)
const AWAY_PHASE = { waiting: "Waiting for your computer", running: "Searching on your computer" };

function StatusCell({ row }) {
  const progress = row.details?.remote?.progress;
  const away = row.details?.away;
  const cpu = row.details?.remote?.where === "kaggle_cpu";
  if (row.status === "training" && away?.where === "local" && away.phase !== "done") {
    return (
      <div className="flex flex-col gap-1">
        <span className="gpu-live" title="The hyperparameter search runs on the approver's own computer (ML Engine runner).">
          <span className="live-dot" /> {AWAY_PHASE[away.phase] || "Your computer"}
        </span>
        {away.since && <span className="text-xs text-ink-2">{elapsed(away.since)}</span>}
      </div>
    );
  }
  if (row.status === "training" && progress) {
    return (
      <div className="flex flex-col gap-1">
        <span className="gpu-live" title={`Running on the approver's Kaggle ${cpu ? "CPU" : "GPU"}. The status is checked every few seconds.`}>
          <span className="live-dot" /> {cpu ? "Searching on Kaggle CPU" : "Training on Kaggle GPU"}
        </span>
        <span className="text-xs text-ink-2">
          {cpu && progress.phase === "running" ? "Searching on Kaggle CPU" : cpu && progress.phase === "starting" ? "Starting a CPU run" : cpu && progress.phase === "downloading" ? "Downloading the results" : GPU_PHASE[progress.phase] || progress.phase}
          {progress.since ? ` · ${elapsed(progress.since)}` : ""}
        </span>
        {progress.started_at && progress.phase !== "starting" && (
          <span className="text-xs text-ink-2">Total {elapsed(progress.started_at)}</span>
        )}
      </div>
    );
  }
  if (row.status === "training") {
    return (
      <Badge tone="blue">
        <span className="inline-flex items-center gap-1.5">
          <span className="live-dot" /> training
        </span>
      </Badge>
    );
  }
  return <Badge tone={STATUS_TONE[row.status]}>{row.status}</Badge>;
}

const seconds = (s) => (s == null ? "-" : s < 90 ? `${Math.round(s)} s` : `${(s / 60).toFixed(1)} min`);
const score = (v) => (v == null ? "-" : Number(v).toFixed(4));

// --- training approval ------------------------------------------------------------

export function TrainingEditor({ payload, decide, footer }) {
  const options = payload.model_options || [];
  const [hp, setHp] = useHyperparams(payload);
  const [models, setModels] = useState(() => new Set(payload.models || []));
  const [metric, setMetric] = useState(payload.metric);
  const [budget, setBudget] = useState(payload.budget_minutes);
  const [folds, setFolds] = useState(payload.cv_folds);
  const [features, setFeatures] = useState(() => new Set(payload.features || []));
  const [exclude, setExclude] = useState(() => new Set(payload.exclude_columns || []));
  const choice = useRemoteChoice(payload, models);
  const noImbalance = { strategy: "auto", threshold: false };
  const [imb, setImb] = useState(() => payload.imbalance || noImbalance);

  useEffect(() => {
    setImb(payload.imbalance || noImbalance);
    setModels(new Set(payload.models || []));
    setMetric(payload.metric);
    setBudget(payload.budget_minutes);
    setFolds(payload.cv_folds);
    setFeatures(new Set(payload.features || []));
    setExclude(new Set(payload.exclude_columns || []));
  }, [payload]);

  const toggle = (set, setter, key) => {
    const next = new Set(set);
    next.has(key) ? next.delete(key) : next.add(key);
    setter(next);
  };
  const sameSet = (a, b) => a.size === b.length && b.every((x) => a.has(x));

  const edits = {};
  if (!sameSet(models, payload.models || [])) edits.models = [...models];
  if (metric !== payload.metric) edits.metric = metric;
  if (Number(budget) !== payload.budget_minutes) edits.budget_minutes = Number(budget);
  if (Number(folds) !== payload.cv_folds) edits.cv_folds = Number(folds);
  if (!sameSet(features, payload.features || [])) edits.features = [...features];
  if (!sameSet(exclude, payload.exclude_columns || [])) edits.exclude_columns = [...exclude];
  const proposedImb = payload.imbalance || noImbalance;
  if (imb.strategy !== proposedImb.strategy || !!imb.threshold !== !!proposedImb.threshold) edits.imbalance = imb;
  Object.assign(edits, withHyperparams({}, hp, models));
  if (choice.away.length) Object.assign(edits, choice.plan);
  const changed = Object.keys(edits).filter((k) => k !== "remote_consent");

  const chosen = options.filter((o) => models.has(o.algorithm));
  const risky = chosen.filter((o) => o.warning);
  const profile = payload.profile;
  const [minBudget, maxBudget] = payload.budget_range || [1, 60];
  const supervised = payload.problem_type !== "clustering";

  return (
    <Card
      title="Approve training: which models should be trained?"
      subtitle="The agent suggested models from the dataset's complexity. You decide: tick or untick any model. Nothing is trained until you approve."
      className="approval-card"
    >
      {payload.warning && <div className="info-box">▲ {payload.warning}</div>}

      <div className="stat-grid">
        <Stat label="Problem type" value={payload.problem_type ?? "-"} />
        {profile && (
          <Stat
            label="Dataset complexity"
            value={<Badge tone={LEVEL_TONE[profile.level]}>{profile.level}</Badge>}
            note={profile.reasons?.slice(0, 2).join("; ")}
          />
        )}
        {profile?.signals?.rows != null && (
          <Stat label="Training rows" value={fmt(profile.signals.rows)} note={`${profile.signals.features ?? "?"} features`} />
        )}
        {profile?.signals?.nonlinearity_gap != null && (
          <Stat
            label="Linear vs tree gap"
            value={profile.signals.nonlinearity_gap.toFixed(3)}
            note="Quick 3-fold test on the training split; a big gap means non-linear data"
          />
        )}
      </div>
      {profile?.reasons?.length > 2 && <BulletList items={profile.reasons} />}
      {payload.selection_reason && (
        <p className="muted text-sm">
          <strong>Agent:</strong> {payload.selection_reason}
        </p>
      )}

      <h3>Models</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Train</th>
              <th>Model</th>
              <th>Suggested</th>
              <th>Est. time (1 CV pass)</th>
              <RemoteHeader choice={choice} />
              <th>Why</th>
            </tr>
          </thead>
          <tbody>
            {options.map((o) => (
              <tr key={o.algorithm} className={models.has(o.algorithm) ? "row-selected" : ""}>
                <td>
                  <input
                    type="checkbox"
                    checked={models.has(o.algorithm)}
                    onChange={() => toggle(models, setModels, o.algorithm)}
                    aria-label={`Train ${o.label}`}
                  />
                </td>
                <td>
                  <strong>{o.label}</strong>
                  <div className="muted text-xs">{o.family}</div>
                </td>
                <td>{o.suggested ? <Badge tone="aqua">yes</Badge> : <Badge tone="amber">no</Badge>}</td>
                <td>{seconds(o.estimate_seconds)}</td>
                <RemoteCell choice={choice} model={o} models={models} />
                <td className="muted text-sm">
                  {o.agent_reason || o.reasons?.join("; ") || "-"}
                  {o.warning && <div className="text-warning">▲ {o.warning}</div>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <RemoteNotes choice={choice} what="this dataset" />
      <HyperparamPanel options={options} models={models} value={hp} onChange={setHp} />
      {risky.length > 0 && (
        <div className="info-box">
          ▲ You picked {risky.map((o) => o.label).join(", ")} although the rules left {risky.length > 1 ? "them" : "it"} out.
          The time budget still applies: a model that runs out of time is shown as “stopped”.
        </div>
      )}

      <div className="mt-3 flex flex-wrap gap-4">
        <label className="field inline">
          <span>Metric</span>
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {(payload.metrics || []).map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </label>
        <label className="field inline">
          <span>
            Time budget (minutes, {minBudget}-{maxBudget})
          </span>
          <input type="number" min={minBudget} max={maxBudget} value={budget} onChange={(e) => setBudget(e.target.value)} />
        </label>
        {supervised && (
          <label className="field inline">
            <span>Cross-validation folds</span>
            <select value={folds} onChange={(e) => setFolds(e.target.value)}>
              {(payload.fold_options || []).map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {payload.feature_options?.length > 0 && (
        <>
          <h3>New features (Feature Engineering agent)</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Use</th>
                  <th>Feature</th>
                  <th>From</th>
                  <th>Why</th>
                </tr>
              </thead>
              <tbody>
                {payload.feature_options.flatMap((f) =>
                  f.names.map((name) => (
                    <tr key={name}>
                      <td>
                        <input
                          type="checkbox"
                          checked={features.has(name)}
                          onChange={() => toggle(features, setFeatures, name)}
                          aria-label={`Use ${name}`}
                        />
                      </td>
                      <td>
                        <strong>{name}</strong> <span className="muted text-xs">{f.op}</span>
                      </td>
                      <td className="muted text-sm">{f.columns.join(", ")}</td>
                      <td className="muted text-sm">{f.reason || "-"}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </>
      )}

      <ImbalanceChoice info={payload.imbalance_info} value={imb} onChange={setImb} />

      {payload.columns?.length > 0 && (
        <details className="mt-3">
          <summary className="cursor-pointer text-sm font-medium">
            Leave columns out of training ({exclude.size} chosen)
          </summary>
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
            {payload.columns.map((c) => (
              <label key={c} className="flex items-center gap-1.5 text-sm">
                <input type="checkbox" checked={exclude.has(c)} onChange={() => toggle(exclude, setExclude, c)} />
                {c}
              </label>
            ))}
          </div>
        </details>
      )}
      {Object.keys(payload.auto_excluded_columns || {}).length > 0 && (
        <p className="muted text-sm">
          Left out automatically:{" "}
          {Object.entries(payload.auto_excluded_columns)
            .map(([c, why]) => `${c} (${why})`)
            .join("; ")}
        </p>
      )}
      <BulletList items={payload.notes} />

      {footer(
        changed.length ? "Approve with my changes & train" : "Approve & train",
        () => decide({ action: "approve", ...(changed.length ? { plan: edits } : {}) }),
        `${chosen.length} model(s) · ${budget} min budget${choice.summary}${changed.length ? ` · you changed: ${changed.join(", ")}` : ""}`
      )}
    </Card>
  );
}

// --- live training panel ------------------------------------------------------------

const EVENT_TONE = { warning: "text-warning", error: "text-critical" };

/** Live log (new lines only, by seq cursor) + the leaderboard as it fills in. */
export function LivePanel({ run, canStop, onStop, stopping }) {
  const active = run.status === "running" || run.status === "queued";
  const [events, setEvents] = useState([]);
  const cursor = useRef(0);
  const box = useRef(null);

  useEffect(() => {
    setEvents([]);
    cursor.current = 0;
  }, [run.id]);

  useEffect(() => {
    let stopped = false;
    const load = async () => {
      try {
        const rows = await api.events(run.id, cursor.current);
        if (stopped || !rows.length) return;
        cursor.current = rows[rows.length - 1].seq;
        setEvents((old) => [...old, ...rows].slice(-400));
      } catch {
        /* the next poll tries again */
      }
    };
    load();
    if (!active) return () => (stopped = true);
    const timer = setInterval(load, 2000);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [run.id, active]);

  useEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [events]);

  const models = useQuery({
    queryKey: ["models", run.id],
    queryFn: () => api.models(run.id),
    refetchInterval: active ? 2000 : false,
  });
  const job = run.job;
  const waiting = run.status === "queued";

  return (
    <Card
      title={waiting ? "Waiting for a worker" : active ? "Running" : "Run log"}
      subtitle={
        waiting
          ? "The run is in the queue. A worker process (python -m app.worker) picks it up; you can close this page."
          : active
          ? "Runs in a background worker. You can leave this page; a notification arrives when it finishes."
          : "Everything the run did, in order."
      }
      actions={
        active &&
        canStop && (
          <button className="button danger" disabled={stopping || job?.cancel_requested} onClick={onStop}>
            {job?.cancel_requested || stopping ? "Stopping…" : "Stop"}
          </button>
        )
      }
    >
      {job?.cancel_requested && active && (
        <div className="info-box">
          ℹ Stop requested: the current step finishes, then the run stops. Models already trained are kept.
        </div>
      )}
      {job && (
        <p className="muted m-0 mb-2 text-xs">
          Job {job.status}
          {job.worker ? ` · worker ${job.worker}` : ""}
          {job.attempts > 1 ? ` · attempt ${job.attempts}` : ""}
        </p>
      )}
      <div ref={box} className="log-box" role="log" aria-live="polite">
        {events.length === 0 && <span className="muted">No log lines yet.</span>}
        {events.map((e) => (
          <div key={e.seq} className={EVENT_TONE[e.level] || ""}>
            <span className="muted">{new Date(e.ts).toLocaleTimeString()} </span>
            {e.step && <span className="muted">[{e.step}] </span>}
            {e.message}
          </div>
        ))}
      </div>
      {models.data?.length > 0 && <Leaderboard rows={models.data} live={active} />}
    </Card>
  );
}

// --- results ------------------------------------------------------------------------

export function Leaderboard({ rows, live, runId }) {
  const forecasting = rows.some((r) => r.algorithm.startsWith("ts_"));
  const anomaly = rows.some((r) => r.algorithm.startsWith("ad_"));
  const metric = rows.find((r) => r.metric)?.metric;
  const lower = rows.find((r) => r.metric)?.lower_is_better;
  const basis = forecasting ? "backtest" : anomaly ? "measured" : "cross-validated";
  const stabilityOnly = metric === "stability";
  useTicker(live && rows.some((r) => r.status === "training"));
  return (
    <>
      <h3>
        Leaderboard {metric && <span className="muted text-sm font-normal">· {basis} {metric}{lower ? " (lower is better)" : ""}</span>}
      </h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Model</th>
              <th>Status</th>
              <th>{forecasting ? "Backtest" : anomaly ? (stabilityOnly ? "Stability" : "Score") : "CV score"}</th>
              <th>± std</th>
              <th>Baseline</th>
              <th>Trials</th>
              <th>Time</th>
              {!live && <th>{stabilityOnly ? "Agreement" : "Holdout"}</th>}
              {!live && <th title="Overfitting: learned the training rows by heart. Underfitting: too simple.">Fit</th>}
              {runId && <th>File</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.algorithm} className={r.rank === 1 ? "row-selected" : ""}>
                <td>{r.rank ?? "-"}</td>
                <td>
                  <strong>{r.label}</strong>
                  {r.params?.where === "kaggle" && (
                    <div title="Trained on the approver's Kaggle GPU; every score here was computed on this server, on data Kaggle never saw">
                      <Badge tone="violet">Kaggle GPU{r.params.device && r.params.device !== "unknown" ? ` · ${r.params.device}` : ""} · re-scored here</Badge>
                    </div>
                  )}
                  {r.details?.away?.where === "local" && (
                    <div title="The hyperparameter search ran on the approver's own computer; this server checked the settings, fitted the model and computed the holdout score">
                      <Badge tone="violet">Searched on your computer · scored here</Badge>
                    </div>
                  )}
                  {r.details?.remote?.where === "kaggle_cpu" && (
                    <div title="The hyperparameter search ran on the approver's Kaggle CPU; this server checked the settings, fitted the model and computed the holdout score">
                      <Badge tone="violet">Searched on Kaggle CPU · scored here</Badge>
                    </div>
                  )}
                  {r.reason && <div className="muted text-xs">{r.reason}</div>}
                </td>
                <td>
                  <StatusCell row={r} />
                </td>
                <td>{score(r.cv_mean)}</td>
                <td className="text-ink-2">{score(r.cv_std)}</td>
                <td className="text-ink-2">{score(r.baseline_score)}</td>
                <td>{r.trials ?? "-"}</td>
                <td>{seconds(r.fit_seconds)}</td>
                {!live && <td>{score(stabilityOnly ? r.test_metrics?.consensus : r.test_metrics?.[r.metric])}</td>}
                {!live && (
                  <td>
                    <FitBadge fit={r.details?.fit} />
                  </td>
                )}
                {runId && (
                  <td>
                    {r.download_available ? (
                      <span className="flex gap-3">
                        <button className="link" onClick={() => api.downloadModel(runId, r.algorithm)}>
                          .joblib
                        </button>
                        <NotebookButton download={() => api.exportModel(runId, r.algorithm)} label="Notebook" />
                        <RegisterButton runId={runId} algorithm={r.algorithm} label={r.label} />
                        <UseAsApiButton runId={runId} algorithm={r.algorithm} label={r.label} />
                      </span>
                    ) : (
                      "-"
                    )}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export function TrainingResults({ run }) {
  const models = useQuery({ queryKey: ["models", run.id], queryFn: () => api.models(run.id) });
  const report = run.report || {};
  const evaluation = report.evaluation || {};
  const recommendation = report.recommendation;
  const recAgent = run.agents?.recommendation;
  const rows = models.data || [];
  const best = rows.find((r) => r.rank === 1);
  const [picked, setPicked] = useState(null);
  const shown = rows.find((r) => r.algorithm === picked) || best;
  const forecast = evaluation.forecast;
  const problem = evaluation.problem_type || run.review?.problem_type; // known before evaluation finishes
  const forecasting = problem === "forecasting";
  const anomaly = problem === "anomaly_detection";

  if (report.training?.skipped) return <div className="info-box">ℹ Training skipped: {report.training.skipped}</div>;
  if (evaluation.graph?.task === "insights") return <GraphFindings graph={evaluation.graph} />;
  if (evaluation.vision?.task === "explore") return <VisionFindings vision={evaluation.vision} />;
  if (!rows.length) return <Empty>No model has been trained in this run yet.</Empty>;

  return (
    <>
      <FixOfCard fix={run.fix_of && { ...run.fix_of, dataset_id: run.dataset_id }} />
      {recommendation?.algorithm && (
        <Card
          title={`Recommended: ${rows.find((r) => r.algorithm === recommendation.algorithm)?.label || recommendation.algorithm}`}
          subtitle="Chosen from the real results: it scores as well as the best model, and every number below comes from training."
          actions={recAgent && <Badge tone={recAgent.source === "llm" ? "blue" : "amber"}>{recAgent.source}</Badge>}
          className="approval-card"
        >
          <p className="m-0">{recommendation.summary}</p>
          <BulletList items={recommendation.reasons} />
          {recommendation.tradeoffs?.length > 0 && (
            <>
              <h3>Trade-offs</h3>
              <BulletList items={recommendation.tradeoffs} />
            </>
          )}
          {recAgent?.rejected?.length > 0 && (
            <p className="muted text-sm">
              ▲ The LLM answer was rejected ({recAgent.rejected.map((x) => x.reason).join("; ")}); the rules answer is shown.
            </p>
          )}
        </Card>
      )}

      {forecast && shown && forecast.models[shown.algorithm] && (
        <Card
          title={`Forecast: ${shown.label}`}
          subtitle={`The dashed line is what the model forecast for the last ${evaluation.horizon} points, which it never saw: compare it with the actual line. After the data ends comes the real forecast, with 80% and 95% ranges from its backtest errors.`}
          actions={
            <select value={shown.algorithm} onChange={(e) => setPicked(e.target.value)} aria-label="Model">
              {rows
                .filter((r) => r.rank)
                .map((r) => (
                  <option key={r.algorithm} value={r.algorithm}>
                    {r.label}
                  </option>
                ))}
            </select>
          }
        >
          <ForecastChart
            history={forecast.history}
            holdoutStart={forecast.holdout_start}
            holdout={forecast.models[shown.algorithm].holdout}
            future={forecast.models[shown.algorithm].future}
          />
          <DataTable
            columns={["Date", "Forecast", "80% range", "95% range"]}
            rows={forecast.models[shown.algorithm].future.map((f) => [
              f.timestamp.replace("T00:00:00", ""),
              fmt(f.forecast),
              `${fmt(f.lower_80)} to ${fmt(f.upper_80)}`,
              `${fmt(f.lower_95)} to ${fmt(f.upper_95)}`,
            ])}
            maxHeight={240}
          />
        </Card>
      )}

      {anomaly && evaluation.anomaly && <AnomalyFindings result={evaluation.anomaly} labelled={evaluation.labelled} />}
      {evaluation.text && <TextFindings text={evaluation.text} />}
      {evaluation.graph && <GraphFindings graph={evaluation.graph} />}
      {evaluation.vision && <VisionFindings vision={evaluation.vision} />}

      <Card
        title="Models"
        subtitle={
          forecasting
            ? "Scores come from backtesting on the past (each window trains only on earlier data); the holdout column is the last part of the series, never used for tuning."
            : anomaly
              ? (evaluation.labelled ?? !!run.review?.label_column)
                ? "Scores use your label on 3 folds of 70% of the rows (the models never see it); the holdout column is the other 30%, never used for tuning."
                : "No label, so there is no accuracy. Stability: do the scores agree when a model learns from different samples? Agreement: does it rank rows like the other models?"
              : problem === "graph_link_prediction"
                ? "Validation scores: real links hidden from the graph vs pairs never linked (same pairs for every model). The test column uses other hidden links, never used for choosing."
                : problem?.startsWith("graph_node")
                  ? "Scores from the training nodes (feature models: 3-fold CV; neural networks: 20% of training nodes). The holdout column is 20% of the labelled nodes, never used for tuning."
                  : problem === "clustering"
                ? "Groups have no right answer to test against, so there is no test split: the silhouette (how clearly the groups separate, -1 to 1) is measured on all rows."
                : "CV scores come from the training split; the holdout column is the 20% test split, never used for tuning."
        }
      >
        <Leaderboard rows={rows} runId={run.id} />
      </Card>

      {shown && (
        <Card
          title={`Holdout results: ${shown.label}`}
          actions={
            <select value={shown.algorithm} onChange={(e) => setPicked(e.target.value)} aria-label="Model">
              {rows
                .filter((r) => r.rank)
                .map((r) => (
                  <option key={r.algorithm} value={r.algorithm}>
                    {r.label}
                  </option>
                ))}
            </select>
          }
        >
          <HoldoutMetrics metrics={shown.test_metrics} />
          {Object.keys(shown.params || {}).length > 0 && (
            <>
              <h3>Best hyperparameters</h3>
              <div className="table-wrap max-h-60 overflow-auto">
                <table>
                  <thead>
                    <tr>
                      <th>Parameter</th>
                      <th>Value</th>
                      <th>Set by</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(shown.params).map(([k, v]) => (
                      <tr key={k}>
                        <td>{k.replace(/^m_/, "")}</td>
                        <td>{v === null ? "default" : String(v)}</td>
                        <td>
                          <SourceBadge source={shown.params_source?.[k]} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </Card>
      )}

      {shown && <FitCheckCard runId={run.id} model={shown} isBest={shown.rank === 1} />}

      {evaluation.importance?.length > 0 && (
        <Card
          title={`What drives the best model (${best?.label})`}
          subtitle={`Permutation importance on the holdout set: how much ${evaluation.metric} drops when a column is shuffled.`}
        >
          {(() => {
            const zero = evaluation.importance.filter((d) => !(d.importance > 0));
            return zero.length > 0 ? (
              <p className="muted m-0 mb-2 text-xs">
                {zero.length === evaluation.importance.length
                  ? "Shuffling any single column did not change the score: the model relies on several columns together."
                  : `${zero.length} other column(s) had no measurable effect and are not shown: ${zero
                      .slice(0, 8)
                      .map((d) => d.feature)
                      .join(", ")}${zero.length > 8 ? ", ..." : ""}.`}
              </p>
            ) : null;
          })()}
          {evaluation.importance.some((d) => d.importance > 0) && (
          <HBars
            data={evaluation.importance.filter((d) => d.importance > 0)}
            labelKey="feature"
            valueKey="importance"
            render={(d) => (
              <>
                <strong>{d.feature}</strong>
                <div>
                  {d.importance.toFixed(4)} ± {d.std.toFixed(4)}
                </div>
              </>
            )}
          />
          )}
        </Card>
      )}

      {(evaluation.notes?.length > 0 || Object.keys(evaluation.excluded_columns || {}).length > 0) && (
        <Card title="Data notes">
          <BulletList
            items={[
              ...(evaluation.notes || []),
              ...Object.entries(evaluation.excluded_columns || {}).map(([c, why]) => `${c} left out: ${why}`),
            ]}
          />
        </Card>
      )}
    </>
  );
}

function AnomalyFindings({ result, labelled }) {
  const label = result.label_summary;
  const columns = result.columns || [];
  return (
    <>
      <Card
        title={`Unusual rows: ${result.flagged.toLocaleString()} of ${result.rows.toLocaleString()} flagged`}
        subtitle="Every row got a score; the rows past your cut-off are flagged. The new dataset version has both columns for every row."
      >
        <div className="stat-grid">
          <Stat label="Rows scored" value={result.rows.toLocaleString()} />
          <Stat label="Flagged" value={result.flagged.toLocaleString()} />
          <Stat label="Cut-off" value={`top ${(result.share * 100).toFixed(1)}%`} />
          {labelled && label && <Stat label={`Caught (of ${label.positives} labelled)`} value={label.caught} />}
          {labelled && label?.precision != null && <Stat label="Flagged that are labelled" value={`${(label.precision * 100).toFixed(1)}%`} />}
        </div>
        <ScoreHistogram histogram={result.histogram} threshold={result.threshold} />
      </Card>
      <Card
        title="Most unusual rows"
        subtitle="Why: values far from what is typical in the training rows (rules, not AI guesses). Row numbers start at 1, as in the file."
      >
        <DataTable
          columns={["Row", "Score", ...(result.label_column ? [result.label_column] : []), "Why it stands out", ...columns]}
          rows={result.top_rows.map((r) => [
            r.row,
            r.anomaly_score.toFixed(4),
            ...(result.label_column ? [String(r.label)] : []),
            r.reasons.length ? (
              <span key="why" className="block min-w-72 whitespace-normal">
                {r.reasons.map((text) => (
                  <span key={text} className="reason-chip">
                    {text}
                  </span>
                ))}
              </span>
            ) : (
              <span key="why" className="muted">an unusual combination of values</span>
            ),
            ...columns.map((c) => (r.values[c] == null ? "" : String(r.values[c]))),
          ])}
          maxHeight={420}
        />
      </Card>
    </>
  );
}

function HoldoutMetrics({ metrics }) {
  if (!metrics || !Object.keys(metrics).length) return <p className="muted">Not evaluated.</p>;
  const plain = Object.entries(metrics).filter(([, v]) => typeof v === "number" || v === null);
  const cm = metrics.confusion_matrix;
  const res = metrics.residuals;
  return (
    <>
      <div className="stat-grid">
        {plain.map(([k, v]) => (
          <Stat key={k} label={k} value={v == null ? "n/a" : Number.isInteger(v) ? v : v.toFixed(4)} />
        ))}
      </div>
      {cm && (
        <>
          <h3>Confusion matrix (rows: actual, columns: predicted)</h3>
          <div className="table-wrap">
            <table className="w-auto">
              <thead>
                <tr>
                  <th />
                  {cm.labels.map((l) => (
                    <th key={l}>{l}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.matrix.map((row, i) => (
                  <tr key={i}>
                    <th>{cm.labels[i]}</th>
                    {row.map((v, j) => (
                      <td key={j} className={i === j ? "font-semibold" : "muted"}>
                        {v}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <PerClass metrics={metrics} />
      {res && (
        <p className="muted text-sm">
          Residuals (actual − predicted): mean {res.mean.toFixed(3)}, std {res.std.toFixed(3)}, 95% of errors within ±{res.p95_abs.toFixed(3)}.
        </p>
      )}
    </>
  );
}

// Register a trained model in the registry (an existing name gets a new version)
function RegisterButton({ runId, algorithm, label }) {
  const canWrite = useCan("model:write");
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const mutation = useMutation({
    mutationFn: () => api.registerModel({ workflow_id: runId, algorithm, name: name.trim() }),
    onSuccess: (data) => {
      queryClient.invalidateQueries({ queryKey: ["registry-models"] });
      setOpen(false);
      navigate(`/models?model=${data.model.id}`);
    },
  });
  if (!canWrite) return null;
  if (!open) {
    return (
      <button className="link" onClick={() => setOpen(true)} title={`Register ${label} in the model registry`}>
        Register
      </button>
    );
  }
  return (
    <form
      className="flex items-center gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (name.trim()) mutation.mutate();
      }}
    >
      <input
        className="input py-1"
        autoFocus
        placeholder="model name"
        value={name}
        maxLength={120}
        onChange={(e) => setName(e.target.value)}
        aria-label="Model name"
      />
      <button className="button py-1" disabled={!name.trim() || mutation.isPending}>
        {mutation.isPending ? "..." : "Save"}
      </button>
      <button type="button" className="link" onClick={() => setOpen(false)}>
        Cancel
      </button>
      {mutation.error && <span className="text-xs text-red-700">{mutation.error.message}</span>}
    </form>
  );
}
