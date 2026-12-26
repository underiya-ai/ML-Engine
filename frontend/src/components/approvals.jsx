import { useEffect, useState } from "react";
import { Badge, Card } from "./ui";
import { TrainingEditor } from "./training";
import { TsCleaningEditor, TsReviewEditor, TsTrainingEditor } from "./tsApprovals";
import { AnomalyPrepEditor, AnomalyReviewEditor, AnomalyThresholdEditor, AnomalyTrainingEditor } from "./adApprovals";
import { NlpLabelingEditor, NlpPrepEditor, NlpReviewEditor, NlpTopicsEditor, NlpTrainingEditor } from "./nlpApprovals";
import { GraphCommunitiesEditor, GraphPrepEditor, GraphReviewEditor, GraphTrainingEditor } from "./graphApprovals";
import { VisionClustersEditor, VisionPrepareEditor, VisionReviewEditor, VisionTrainingEditor } from "./visionApprovals";

// Phase 4: one editor per approval kind, shared by the Pipeline page and the Approval Center.
// The server validates every edit with the same rules as an agent's plan; its reasons are shown here.

export const KIND_LABEL = {
  review: "Review: target & columns",
  cleaning_plan: "Cleaning plan",
  encoding_plan: "Encoding plan",
  scaling_plan: "Scaling plan",
  training_plan: "Training: models & budget",
  ts_review: "Forecast: value & horizon",
  ts_cleaning_plan: "Time-series cleaning",
  ts_training_plan: "Forecast models & budget",
  anomaly_review: "Anomalies: columns & label",
  anomaly_prep_plan: "Anomalies: preparation",
  anomaly_training_plan: "Anomaly models & budget",
  anomaly_threshold: "Anomalies: cut-off",
  nlp_review: "Text: task & columns",
  nlp_prep_plan: "Text: cleaning & privacy",
  nlp_labeling: "Text: check AI labels",
  nlp_training_plan: "Text models & budget",
  nlp_topics: "Text: topics",
  graph_review: "Graph: task & columns",
  graph_prep_plan: "Graph: cleaning",
  graph_training_plan: "Graph models & budget",
  graph_communities: "Graph: communities",
  vision_review: "Images: task & classes",
  vision_prepare_plan: "Images: preparation",
  vision_training_plan: "Image models & budget",
  vision_clusters: "Images: groups",
};

export const STATUS_TONE = {
  pending: "amber",
  approved: "aqua",
  rejected: "violet",
  cancelled: "neutral",
  expired: "neutral",
};

export const ROLE_TONE = {
  identifier: "neutral",
  entity_identifier: "neutral",
  numerical_feature: "blue",
  categorical_feature: "violet",
  datetime: "aqua",
  text: "neutral",
  boolean: "neutral",
  constant: "neutral",
};

const SOURCE_TONE = { llm: "blue", fallback: "amber", rules: "neutral", user: "aqua" };

/**
 * payload: the interrupt payload (what the workflow asks)
 * onDecide({action, plan?, columns_to_remove?, target_column?, comment?}) -> Promise
 * error: the last ApiError (its details are listed next to the plan)
 */
export function ApprovalPanel({ payload, onDecide, busy, error }) {
  const kind = payload?.kind || "review";
  const [comment, setComment] = useState("");
  const [rejecting, setRejecting] = useState(false);
  useEffect(() => {
    setComment("");
    setRejecting(false);
  }, [payload]);

  const decide = (decision) => onDecide({ ...decision, comment: comment.trim() || null });
  const reject = () => {
    if (!rejecting) return setRejecting(true);
    decide({ action: "reject" });
  };

  const footer = (approveLabel, onApprove, summary) => (
    <>
      <label className="field mt-3">
        <span>Comment (optional, saved with the decision)</span>
        <input value={comment} maxLength={2000} onChange={(e) => setComment(e.target.value)} placeholder="Why?" />
      </label>
      {error?.details?.length > 0 && (
        <div className="error-box mt-2">
          <strong>The edit breaks a platform rule; nothing was run.</strong>
          <ul className="m-0 mt-1 pl-4.5">
            {error.details.map((d, i) => (
              <li key={i}>
                {d.column ?? (d.index !== undefined ? `Step ${d.index + 1}` : "Plan")}: {d.reason ?? d.message}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div className="approval-actions">
        <span className="muted">{summary}</span>
        <div className="flex gap-2">
          <button className="button danger" disabled={busy} onClick={reject}>
            {rejecting ? "Confirm reject (cancels the run)" : "Reject"}
          </button>
          <button className="button" disabled={busy} onClick={onApprove}>
            {approveLabel}
          </button>
        </div>
      </div>
    </>
  );

  if (kind === "ts_review") return <TsReviewEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "anomaly_review") return <AnomalyReviewEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "anomaly_prep_plan") return <AnomalyPrepEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "anomaly_training_plan") return <AnomalyTrainingEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "anomaly_threshold") return <AnomalyThresholdEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "vision_review") return <VisionReviewEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "vision_prepare_plan") return <VisionPrepareEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "vision_training_plan") return <VisionTrainingEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "vision_clusters") return <VisionClustersEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "graph_review") return <GraphReviewEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "graph_prep_plan") return <GraphPrepEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "graph_training_plan") return <GraphTrainingEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "graph_communities") return <GraphCommunitiesEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "nlp_review") return <NlpReviewEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "nlp_prep_plan") return <NlpPrepEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "nlp_labeling") return <NlpLabelingEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "nlp_training_plan") return <NlpTrainingEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "nlp_topics") return <NlpTopicsEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "ts_cleaning_plan") return <TsCleaningEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "ts_training_plan") return <TsTrainingEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "training_plan") return <TrainingEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "cleaning_plan") return <CleaningEditor payload={payload} decide={decide} footer={footer} />;
  if (kind === "encoding_plan" || kind === "scaling_plan")
    return <MethodEditor payload={payload} decide={decide} footer={footer} />;
  return <ReviewEditor payload={payload} decide={decide} footer={footer} />;
}

function PlanHeader({ payload }) {
  return (
    <p className="muted m-0 mb-2 text-sm">
      Proposed by <Badge tone={SOURCE_TONE[payload.plan_source] || "neutral"}>{payload.plan_source || "rules"}</Badge>
      {payload.target_column ? (
        <>
          {" "}
          · target <strong>{payload.target_column}</strong> is protected: no edit can change it
        </>
      ) : null}
    </p>
  );
}

// --- review --------------------------------------------------------------------

function ReviewEditor({ payload, decide, footer }) {
  const columns = payload.columns || [];
  const info = payload.target || {};
  const [target, setTarget] = useState(info.current ?? "");
  const [chosen, setChosen] = useState(() => new Set());

  useEffect(() => {
    setTarget(info.current ?? "");
    setChosen(new Set());
  }, [payload]);

  const toggle = (name) => {
    const next = new Set(chosen);
    next.has(name) ? next.delete(name) : next.add(name);
    setChosen(next);
  };
  const suggested = (payload.suggested_removals || []).filter((s) => s.column !== target);
  const candidates = info.candidates || [];
  const removing = [...chosen].filter((c) => c !== target);
  const legacy = payload.target === undefined; // Phase 1 runs only choose columns

  const approve = () =>
    decide({
      action: "approve",
      columns_to_remove: removing,
      ...(legacy ? {} : { target_column: target === "" ? null : target }),
    });

  return (
    <Card
      title="Review needed: target column and columns to remove"
      subtitle="The agents proposed a target and column roles. Nothing changes until you approve; the target column is never altered by an agent."
      className="approval-card"
    >
      {!legacy && (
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
      )}

      {suggested.length > 0 && (
        <div className="info-box">
          ℹ Suggested removals: <strong>{suggested.map((s) => `${s.column} (${s.reason})`).join(", ")}</strong>.{" "}
          <button
            className="link-button"
            onClick={() => setChosen(new Set([...chosen, ...suggested.map((s) => s.column)]))}
          >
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

      {footer(
        "Approve & continue",
        approve,
        `${!legacy ? (target ? `Target: ${target} · ` : "No target · ") : ""}${
          removing.length ? `${removing.length} column(s) will be removed` : "No columns will be removed"
        }`
      )}
    </Card>
  );
}

// --- cleaning ------------------------------------------------------------------

const ACTION_LABEL = {
  fill_missing: "Fill missing",
  drop_missing_rows: "Drop rows with missing",
  drop_duplicates: "Drop duplicate rows",
  handle_outliers: "Outliers",
  transform_skewness: "Skewness",
  drop_column: "Drop column",
};
const METHOD_LABEL = { iqr_clip: "clip to IQR fences", log1p: "log(1 + x)", drop_column: "drop the column" };

function CleaningEditor({ payload, decide, footer }) {
  const steps = payload.steps || [];
  const [edits, setEdits] = useState({});
  useEffect(() => setEdits({}), [payload]);

  const current = (step) => {
    const e = edits[step.index] || {};
    return { enabled: e.enabled ?? true, method: e.method ?? step.method, value: e.value ?? step.value ?? "" };
  };
  const change = (index, patch) => setEdits({ ...edits, [index]: { ...edits[index], ...patch } });
  const changed = Object.keys(edits).length;

  const approve = () => {
    // Only what the user touched is sent; the server keeps every other step as proposed
    const plan = {
      steps: Object.keys(edits).map((index) => {
        const now = current(steps[Number(index)]);
        return {
          index: Number(index),
          enabled: now.enabled,
          method: now.method,
          ...(now.method === "constant" ? { value: now.value } : {}),
        };
      }),
    };
    decide({ action: "approve", ...(changed ? { plan } : {}) });
  };

  return (
    <Card
      title="Approve the cleaning plan"
      subtitle={`Nothing is cleaned until you approve. Change a method, choose "drop the column" to remove a column instead of fixing it, or switch a step off. Data: ${payload.rows ?? "?"} rows × ${payload.columns ?? "?"} columns.`}
      className="approval-card"
    >
      <PlanHeader payload={payload} />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Run</th>
              <th>Step</th>
              <th>Column</th>
              <th>Method</th>
              <th>Impact</th>
              <th>Why</th>
            </tr>
          </thead>
          <tbody>
            {steps.map((step) => {
              const now = current(step);
              return (
                <tr key={step.index} className={!now.enabled ? "row-disabled" : now.method === "drop_column" && step.action !== "drop_column" ? "row-dropped" : ""}>
                  <td>
                    <input
                      type="checkbox"
                      checked={now.enabled}
                      disabled={step.locked}
                      title={step.locked ? "Decided at review" : undefined}
                      onChange={(e) => change(step.index, { enabled: e.target.checked })}
                      aria-label={`Run step ${step.index + 1}`}
                    />
                  </td>
                  <td>{ACTION_LABEL[step.action] || step.action}</td>
                  <td>
                    <strong>{step.column || "all rows"}</strong>
                  </td>
                  <td>
                    {step.options?.length ? (
                      <div className="flex items-center gap-1.5">
                        <select
                          value={now.method}
                          disabled={!now.enabled}
                          onChange={(e) => change(step.index, { method: e.target.value })}
                        >
                          {step.options.map((o) => (
                            <option key={o} value={o}>
                              {METHOD_LABEL[o] || o}
                            </option>
                          ))}
                        </select>
                        {now.method === "constant" && (
                          <input
                            className="w-24"
                            value={now.value}
                            placeholder="value"
                            onChange={(e) => change(step.index, { value: e.target.value })}
                          />
                        )}
                      </div>
                    ) : (
                      <span className="muted">{step.method || "—"}</span>
                    )}
                  </td>
                  <td className="text-sm">
                    {now.method === "drop_column" && step.action !== "drop_column" ? (
                      <span className="font-medium">✕ column removed (with its other steps)</span>
                    ) : (
                      step.impact
                    )}
                  </td>
                  <td className="muted text-sm">{step.reason}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {footer(
        changed ? "Approve with my changes" : "Approve as proposed",
        approve,
        changed ? `${changed} step(s) changed by you` : "No changes"
      )}
    </Card>
  );
}

// --- encoding / scaling --------------------------------------------------------

const METHOD_HELP = {
  one_hot: "one column per category",
  ordinal: "categories → 0,1,2 (order kept)",
  label: "categories → integers",
  frequency: "category → its frequency",
  binary: "category id in binary columns",
  standard: "mean 0, std 1",
  robust: "median / IQR (outlier-safe)",
  minmax: "range 0..1",
  maxabs: "range -1..1, keeps zeros",
  keep: "leave as is",
  drop: "remove the column",
};

function MethodEditor({ payload, decide, footer }) {
  const actions = payload.actions || [];
  const [methods, setMethods] = useState({});
  useEffect(() => setMethods({}), [payload]);
  const isEncoding = payload.kind === "encoding_plan";
  const changed = Object.entries(methods).filter(([col, m]) => actions.find((a) => a.column === col)?.method !== m);
  const dropped = changed.filter(([, m]) => m === "drop").length;
  const newColumns = actions.reduce((sum, a) => {
    const method = methods[a.column] ?? a.method;
    const unique = a.evidence?.unique || 0;
    if (!isEncoding) return sum;
    if (method === "one_hot") return sum + unique;
    if (method === "binary") return sum + (unique ? Math.ceil(Math.log2(unique + 1)) : 0);
    return sum;
  }, 0);

  const approve = () =>
    decide({
      action: "approve",
      ...(changed.length ? { plan: { actions: changed.map(([column, method]) => ({ column, method })) } } : {}),
    });

  return (
    <Card
      title={isEncoding ? "Approve the encoding plan" : "Approve the scaling plan"}
      subtitle={
        isEncoding
          ? "Each categorical column gets one method, or choose drop to remove a column you do not need. Nothing is encoded until you approve."
          : "Each numeric column gets one scaler (fitted on this data), or choose drop to remove a column you do not need. Nothing is scaled until you approve."
      }
      className="approval-card"
    >
      <PlanHeader payload={payload} />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Column</th>
              <th>Method</th>
              <th>Evidence</th>
              <th>Why</th>
            </tr>
          </thead>
          <tbody>
            {actions.map((a) => {
              const method = methods[a.column] ?? a.method;
              const e = a.evidence || {};
              return (
                <tr key={a.column} className={method === "drop" ? "row-dropped" : method !== a.method ? "row-selected" : ""}>
                  <td>
                    <strong>{a.column}</strong>
                  </td>
                  <td>
                    <select value={method} onChange={(ev) => setMethods({ ...methods, [a.column]: ev.target.value })}>
                      {(a.options || []).map((o) => (
                        <option key={o} value={o}>
                          {o} · {METHOD_HELP[o] || ""}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="muted text-sm">
                    {isEncoding
                      ? `${e.unique ?? "?"} categories`
                      : [e.skewness !== undefined && `skew ${e.skewness}`, e.outlier_pct !== undefined && `${e.outlier_pct}% outliers`]
                          .filter(Boolean)
                          .join(" · ") || "—"}
                  </td>
                  <td className="muted text-sm">{a.reason}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {footer(
        changed.length ? "Approve with my changes" : "Approve as proposed",
        approve,
        `${changed.length ? `${changed.length} column(s) changed by you` : "No changes"}${dropped ? ` · ${dropped} dropped` : ""}${
          isEncoding ? ` · about ${newColumns} new column(s) from one-hot / binary` : ""
        }`
      )}
    </Card>
  );
}
