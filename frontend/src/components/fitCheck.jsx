import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { useCan } from "../hooks";
import { useAppStore } from "../store";
import { Badge, BulletList, Card, fmt } from "./ui";

// Fit check: is a model overfitting (learned its training rows by heart) or underfitting (too simple)?
// Every number comes from the server (model_candidates.details.fit); nothing is computed here.

const VERDICT = {
  overfitting: { tone: "amber", icon: "▲", label: "Overfitting" },
  underfitting: { tone: "amber", icon: "▲", label: "Underfitting" },
  good: { tone: "aqua", icon: "✔", label: "Good fit" },
  ignores_small_class: { tone: "amber", icon: "▲", label: "Ignores the rare class" },
  baseline: { tone: "neutral", icon: "ℹ", label: "Baseline" },
  not_measurable: { tone: "neutral", icon: "ℹ", label: "Not measurable" },
  unknown: { tone: "neutral", icon: "ℹ", label: "Unknown" },
};

const TRAIN = "#2d6be4"; // brand blue: the score on rows the model learned from
const CV = "#e8333c"; // berry: the score on rows it did not see
const GRID = "#e7e7e7";
const AXIS = "#c2c2c2";
const INK_2 = "#666666";

export function FitBadge({ fit }) {
  if (!fit?.verdict) return <span className="muted">-</span>;
  const v = VERDICT[fit.verdict] || VERDICT.unknown;
  return (
    <span title={fit.message || ""}>
      <Badge tone={v.tone}>
        <span aria-hidden="true">{v.icon}</span> {v.label}
        {fit.severity === "strong" ? " (strong)" : ""}
      </Badge>
    </span>
  );
}

function ScoreRow({ label, value, max, color, note }) {
  const width = max > 0 && value != null ? Math.max(2, Math.min(100, (Math.abs(value) / max) * 100)) : 0;
  return (
    <div className="grid grid-cols-[9rem_1fr_4.5rem] items-center gap-3 text-sm">
      <div>
        {label}
        {note && <div className="muted text-xs">{note}</div>}
      </div>
      <div className="h-3 rounded-full bg-gray-100">
        <div className="h-3 rounded-full" style={{ width: `${width}%`, background: color }} />
      </div>
      <strong className="text-right">{value == null ? "-" : fmt(value)}</strong>
    </div>
  );
}

function ScoreBars({ fit }) {
  const values = [fit.train, fit.cv, fit.test, fit.baseline].filter((v) => v != null).map(Math.abs);
  const max = Math.max(...values, 0);
  return (
    <div className="flex flex-col gap-2">
      <ScoreRow label="Training rows" note={fit.seen} value={fit.train} max={max} color={TRAIN} />
      <ScoreRow label="Unseen rows (CV)" note={fit.unseen} value={fit.cv} max={max} color={CV} />
      {fit.test != null && <ScoreRow label="Holdout" note="the test split" value={fit.test} max={max} color="#5b6474" />}
      {fit.baseline != null && <ScoreRow label="Simple guess" note="no learning" value={fit.baseline} max={max} color={AXIS} />}
      {fit.lower_is_better && <p className="muted m-0 text-xs">{fit.metric}: lower is better.</p>}
    </div>
  );
}

export function LearningCurve({ curve, metric, lowerIsBetter }) {
  if (!curve?.points?.length) return curve?.note ? <p className="muted text-sm">{curve.note}</p> : null;
  const tooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    const d = payload[0].payload;
    return (
      <div className="chart-tooltip">
        <strong>{d.rows} training rows</strong>
        <div>Training rows: <strong>{fmt(d.train)}</strong></div>
        <div>Unseen rows: <strong>{fmt(d.cv)}</strong></div>
      </div>
    );
  };
  return (
    <>
      <ResponsiveContainer width="100%" height={240}>
        <LineChart data={curve.points} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="rows" stroke={AXIS} tick={{ fill: INK_2, fontSize: 11 }} tickLine={false}
                 label={{ value: "training rows", position: "insideBottomRight", offset: -2, fill: INK_2, fontSize: 11 }} />
          <YAxis stroke={AXIS} tick={{ fill: INK_2, fontSize: 11 }} tickLine={false} axisLine={false} width={56}
                 tickFormatter={fmt} domain={["auto", "auto"]} />
          <Tooltip content={tooltip} cursor={{ stroke: AXIS, strokeDasharray: "3 3" }} />
          <Legend iconType="plainline" wrapperStyle={{ fontSize: 12, color: INK_2 }} />
          <Line dataKey="train" name="Training rows" stroke={TRAIN} strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
          <Line dataKey="cv" name="Unseen rows" stroke={CV} strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      <p className="muted m-0 text-xs">
        How to read it ({metric}{lowerIsBetter ? ", lower is better" : ""}): lines far apart = overfitting; both lines
        poor and flat = underfitting; lines close and good = a good fit. If the unseen line still climbs at the right,
        more data would help.
      </p>
    </>
  );
}

function FixButton({ runId, model }) {
  const canApprove = useCan("workflow:approve");
  const queryClient = useQueryClient();
  const setWorkflow = useAppStore((s) => s.setWorkflow);
  const [open, setOpen] = useState(false);
  const preview = useQuery({
    queryKey: ["fix-preview", runId, model.algorithm],
    queryFn: () => api.fixPreview(runId, model.algorithm),
    enabled: open,
    retry: false,
  });
  const start = useMutation({
    mutationFn: () => api.fixAndRetrain(runId, model.algorithm),
    onSuccess: (child) => {
      queryClient.invalidateQueries({ queryKey: ["workflows"] });
      setWorkflow(child.dataset_id, child.id);
    },
  });
  if (!canApprove) return null;
  if (!open) {
    return (
      <button className="button" onClick={() => setOpen(true)}>
        Fix &amp; retrain
      </button>
    );
  }
  const p = preview.data;
  return (
    <div className="info-box mt-3">
      {preview.isLoading && <p className="m-0">Working out the new settings...</p>}
      {preview.error && <p className="m-0 text-red-700">{preview.error.message}</p>}
      {p && (
        <>
          <p className="m-0">
            <strong>{p.label}.</strong> A new run starts on the same data, repeats every answer you gave in this run
            and trains only {model.label}, with these settings:
          </p>
          <div className="table-wrap mt-2 max-h-56 overflow-auto">
            <table>
              <thead>
                <tr>
                  <th>Setting</th>
                  <th>Before</th>
                  <th>New</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(p.overrides).map(([k, o]) => (
                  <tr key={k}>
                    <td>{k.replace(/^m_/, "")}</td>
                    <td>{p.before_params?.[k] == null ? "default" : String(p.before_params[k])}</td>
                    <td>{o.mode === "fixed" ? String(o.value) : `search ${fmt(o.low)} to ${fmt(o.high)}`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted text-xs">This run and its models stay as they are, so you can compare the two.</p>
        </>
      )}
      <div className="mt-2 flex gap-3">
        <button className="button" disabled={!p || start.isPending} onClick={() => start.mutate()}>
          {start.isPending ? "Starting..." : "Start the new run"}
        </button>
        <button className="link" onClick={() => setOpen(false)}>
          Cancel
        </button>
      </div>
      {start.error && <p className="m-0 mt-2 text-sm text-red-700">{start.error.message}</p>}
    </div>
  );
}

export function FitCheckCard({ runId, model, isBest }) {
  const fit = model?.details?.fit;
  if (!fit) return null;
  const v = VERDICT[fit.verdict] || VERDICT.unknown;
  const measured = fit.train != null && fit.cv != null;
  return (
    <Card
      title={`Fit check: ${model.label}`}
      subtitle="Does the model only remember its training rows (overfitting), or is it too simple to learn the pattern (underfitting)?"
      actions={<FitBadge fit={fit} />}
    >
      <p className="m-0">
        <span aria-hidden="true">{v.icon}</span> {fit.message}
      </p>
      {measured && (
        <div className="mt-3">
          <ScoreBars fit={fit} />
        </div>
      )}
      {fit.advice?.length > 0 && (
        <>
          <h3>What to do</h3>
          <BulletList items={fit.advice} />
        </>
      )}
      {fit.fix && runId && <FixButton runId={runId} model={model} />}
      {isBest && fit.curve && (
        <>
          <h3>Learning curve</h3>
          <LearningCurve curve={fit.curve} metric={fit.metric} lowerIsBetter={fit.lower_is_better} />
        </>
      )}
    </Card>
  );
}

// On a Fix & retrain run: what was changed, and the model's fit before and after.
export function FixOfCard({ fix }) {
  const setWorkflow = useAppStore((s) => s.setWorkflow);
  if (!fix) return null;
  const before = fix.before || {};
  const after = fix.after;
  const row = (label, a, b) => (
    <tr>
      <td>{label}</td>
      <td>{a == null ? "-" : fmt(a)}</td>
      <td>{b == null ? "-" : fmt(b)}</td>
    </tr>
  );
  return (
    <Card
      title={`Fix & retrain: ${fix.algorithm}`}
      subtitle={`${fix.label}. Same data and the same answers as the original run; only this model's settings changed.`}
      className="approval-card"
    >
      {fix.state === "stopped" && (
        <div className="info-box">▲ The automatic answers stopped: {fix.stopped_reason}. Answer the open question yourself to go on.</div>
      )}
      {fix.state === "running" && !after && <p className="muted m-0">Repeating the original answers and training...</p>}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>{before.metric}</th>
              <th>Before</th>
              <th>After</th>
            </tr>
          </thead>
          <tbody>
            {row("Training rows", before.train, after?.train)}
            {row("Unseen rows (CV)", before.cv, after?.cv)}
            {row("Holdout", before.test, after?.test)}
            {row("Gap", before.gap, after?.gap)}
            <tr>
              <td>Verdict</td>
              <td><FitBadge fit={before} /></td>
              <td>{after ? <FitBadge fit={after} /> : "-"}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <button className="link mt-2" onClick={() => setWorkflow(fix.dataset_id, fix.parent_id)}>
        Open the original run
      </button>
    </Card>
  );
}
