import { useEffect, useMemo, useState } from "react";
import { RemoteCell, RemoteHeader, RemoteNotes, useRemoteChoice } from "./remoteChoice";
import { api } from "../api";
import { HyperparamPanel, useHyperparams, withHyperparams } from "./hyperparams";
import { Badge, Card } from "./ui";
import { changes, Source } from "./tsApprovals";

// Phase 7e: the three Vision (images) approvals. Every image is shown as a small thumbnail made by
// the server (re-encoded, never the uploaded file). The server checks each edit with the agent's rules.

const TASKS = {
  classification: { label: "Classify images", help: "Folders are the labels: learn to tell the classes apart." },
  explore: { label: "Explore images", help: "No labels: find groups of similar images, copies and odd ones out." },
};

const METRIC_LABEL = {
  accuracy: "Accuracy",
  f1_macro: "F1 (macro)",
  f1_weighted: "F1 (weighted)",
  precision_macro: "Precision (macro)",
  recall_macro: "Recall (macro)",
  roc_auc: "ROC AUC",
  log_loss: "Log loss",
};

function toggled(list, name) {
  const next = new Set(list || []);
  next.has(name) ? next.delete(name) : next.add(name);
  return [...next];
}

const sameList = (a, b) => JSON.stringify([...(a || [])].sort()) === JSON.stringify([...(b || [])].sort());

/** One image of the run's dataset, by manifest row. */
export function Thumb({ source, row, size = 96, label, tone }) {
  const [url, setUrl] = useState(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!source?.dataset_id || row === undefined || row === null) return undefined;
    let alive = true;
    let made = null;
    api
      .thumbnail(source.dataset_id, source.version, row, Math.min(512, size * 2))
      .then((u) => {
        made = u;
        if (alive) setUrl(u);
        else URL.revokeObjectURL(u);
      })
      .catch(() => alive && setFailed(true));
    return () => {
      alive = false;
      if (made) URL.revokeObjectURL(made);
    };
  }, [source?.dataset_id, source?.version, row, size]);
  return (
    <figure className="thumb" style={{ width: size }}>
      <div className="thumb-box" style={{ width: size, height: size }}>
        {url ? <img src={url} alt={label || `image ${row}`} loading="lazy" /> : <span className="muted text-xs">{failed ? "cannot show" : "..."}</span>}
      </div>
      {label && (
        <figcaption className="text-xs">
          {tone ? <Badge tone={tone}>{label}</Badge> : label}
        </figcaption>
      )}
    </figure>
  );
}

export function ThumbRow({ source, rows, size = 72 }) {
  if (!rows?.length) return null;
  return (
    <div className="thumb-row">
      {rows.map((r) => (
        <Thumb key={r} source={source} row={r} size={size} />
      ))}
    </div>
  );
}

export function VisionReviewEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const set = (patch) => setPlan({ ...plan, ...patch });
  const facts = payload.facts || {};
  const classify = plan.task === "classification";
  const edits = changes(plan, proposed);
  for (const key of ["classes", "backbones"]) if (key in edits && sameList(plan[key], proposed[key])) delete edits[key];

  return (
    <Card
      title="Images: what should the agent do?"
      subtitle="Check the classes and the pretrained models. Nothing is changed until you approve; the uploaded ZIP is never changed."
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="stat-strip">
        <span><strong>{facts.images?.toLocaleString()}</strong> images</span>
        <span><strong>{facts.labelled?.toLocaleString()}</strong> in class folders</span>
        <span className={facts.broken ? "text-warning" : ""}><strong>{facts.broken}</strong> broken</span>
        <span><strong>{facts.exact_duplicates}</strong> exact copies</span>
        <span className={facts.conflicting_duplicates ? "text-warning" : ""}>
          <strong>{facts.conflicting_duplicates}</strong> under two labels
        </span>
        {facts.median_size?.width && (
          <span>
            typical size <strong>{facts.median_size.width}×{facts.median_size.height}</strong>
          </span>
        )}
      </div>

      <div className="choice-grid mt-3">
        {(payload.tasks || []).map((t) => (
          <label key={t.task} className={`choice ${plan.task === t.task ? "choice-on" : ""} ${t.disabled ? "opacity-50" : ""}`}>
            <input type="radio" name="vision-task" checked={plan.task === t.task} disabled={t.disabled} onChange={() => set({ task: t.task })} />
            <strong>{TASKS[t.task]?.label || t.task}</strong>
            <span className="muted text-xs">{t.disabled ? t.reason : TASKS[t.task]?.help}</span>
          </label>
        ))}
      </div>

      {classify && (
        <>
          <h3>Classes (from the folder names)</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Use</th>
                  <th>Class</th>
                  <th>Images</th>
                  <th>Examples</th>
                </tr>
              </thead>
              <tbody>
                {(payload.classes || []).map((c) => (
                  <tr key={c.name} className={c.enough ? "" : "opacity-50"}>
                    <td>
                      <input
                        type="checkbox"
                        aria-label={`Use class ${c.name}`}
                        disabled={!c.enough}
                        checked={(plan.classes || []).includes(c.name)}
                        onChange={() => set({ classes: toggled(plan.classes, c.name) })}
                      />
                    </td>
                    <td>
                      <strong>{c.name}</strong>
                      {!c.enough && <div className="text-xs text-warning">needs {payload.min_per_class}+ images</div>}
                    </td>
                    <td>{c.images}</td>
                    <td>
                      <ThumbRow source={payload.source} rows={c.examples} size={56} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {!classify && payload.unlabelled_examples?.length > 0 && (
        <>
          <h3>A few of the images</h3>
          <ThumbRow source={payload.source} rows={payload.unlabelled_examples} size={72} />
        </>
      )}

      <h3>Pretrained models (they stay frozen; only a small classifier learns on top)</h3>
      <div className="choice-grid">
        {(payload.backbones || []).map((b) => (
          <label key={b.key} className={`choice ${(plan.backbones || []).includes(b.key) ? "choice-on" : ""} ${b.installed ? "" : "opacity-50"}`}>
            <input
              type="checkbox"
              disabled={!b.installed}
              checked={(plan.backbones || []).includes(b.key)}
              onChange={() => set({ backbones: toggled(plan.backbones, b.key) })}
            />
            <strong>{b.label}</strong>
            <span className="muted text-xs">
              {b.installed ? `${b.size_mb} MB · ${b.dim} features · ${b.license}` : "not installed: an admin runs python -m scripts.download_models"}
            </span>
          </label>
        ))}
      </div>

      <label className="mt-3 flex items-center gap-2 text-sm">
        <input type="checkbox" checked={!!plan.drop_duplicates} onChange={(e) => set({ drop_duplicates: e.target.checked })} />
        Remove exact copies (and pictures that sit under two labels)
        {classify && <span className="muted text-xs">· required: copies in train and test would inflate the score</span>}
      </label>
      {payload.broken_examples?.length > 0 && (
        <p className="muted text-sm">
          Broken files are always left out: {payload.broken_examples.map((b) => `${b.name} (${b.reason})`).join("; ")}
        </p>
      )}
      {footer(
        Object.keys(edits).length ? "Approve with my changes" : "Approve",
        () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }),
        classify ? `${(plan.classes || []).length} classes · ${(plan.backbones || []).length} model(s)` : "explore",
      )}
    </Card>
  );
}

// Phase 7e3: how the images are prepared (augmented copies, shrinking, which images are the hidden test)
const SIDES = [null, 512, 768, 1024, 2048];

export function VisionPrepareEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [plan, setPlan] = useState(proposed);
  useEffect(() => setPlan(payload.proposed || {}), [payload]);
  const set = (patch) => setPlan({ ...plan, ...patch });
  const facts = payload.facts || {};
  const splits = facts.splits || {};
  const edits = changes(plan, proposed);
  const dataset = (payload.test_options || []).find((o) => o.value === "dataset") || {};
  const keepAugmentedRisky = facts.augmented > 0 && !plan.drop_augmented && plan.test_split !== "dataset";

  return (
    <Card
      title="Images: preparation plan"
      subtitle="How the images are cleaned before the models see them. The uploaded ZIP and version 1 never change; the result is a new version."
      className="approval-card"
    >
      <Source payload={payload} />
      <div className="stat-strip">
        <span><strong>{facts.usable?.toLocaleString()}</strong> usable images</span>
        {Object.keys(splits).length > 0 && (
          <span>
            dataset splits:{" "}
            <strong>{Object.entries(splits).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(" · ")}</strong>
          </span>
        )}
        <span className={facts.augmented ? "text-warning" : ""}><strong>{facts.augmented || 0}</strong> augmented copies</span>
        <span><strong>{facts.large_images || 0}</strong> over {payload.large_side} px{facts.largest_side ? ` (largest ${facts.largest_side} px)` : ""}</span>
      </div>

      <h3>Augmented copies</h3>
      {facts.augmented ? (
        <>
          <p className="muted m-0 text-sm">
            These were marked as augmented (rotated, cropped or recoloured copies) by the upload&apos;s CSV or their file names.
            Copies of one picture on both sides of the split make the score look better than it is.
          </p>
          <ThumbRow source={payload.source} rows={payload.augmented_examples} size={56} />
          <label className="mt-2 flex items-center gap-2 text-sm">
            <input type="checkbox" checked={!!plan.drop_augmented} onChange={(e) => set({ drop_augmented: e.target.checked })} />
            Drop the {facts.augmented.toLocaleString()} augmented copies <span className="muted text-xs">· recommended; fine-tuning makes its own variations</span>
          </label>
          {keepAugmentedRisky && <div className="text-warning text-xs">▲ Keeping them is only allowed with the dataset&apos;s own test split.</div>}
        </>
      ) : (
        <p className="muted m-0 text-sm">None found.</p>
      )}

      <h3>Shrink large images</h3>
      <label className="field max-w-sm">
        <span>Longest side at most</span>
        <select value={plan.max_side ?? ""} onChange={(e) => set({ max_side: e.target.value ? Number(e.target.value) : null })}>
          {SIDES.map((v) => (
            <option key={v ?? "off"} value={v ?? ""}>
              {v ? `${v} px` : "keep the sizes"}
            </option>
          ))}
        </select>
      </label>
      <p className="muted m-0 text-xs">
        The models look at 224 px, so this changes nothing for them and saves space and time
        {facts.large_images ? ` (${facts.large_images.toLocaleString()} images, ${facts.large_mb} MB today)` : ""}.
      </p>

      <h3>Hidden test images</h3>
      <div className="choice-grid">
        <label className={`choice ${plan.test_split === "own" ? "choice-on" : ""}`}>
          <input type="radio" name="vision-test" checked={plan.test_split === "own"} onChange={() => set({ test_split: "own" })} />
          <strong>The platform&apos;s own split</strong>
          <span className="muted text-xs">20% of the images, by duplicate group: copies never sit on both sides</span>
        </label>
        <label className={`choice ${plan.test_split === "dataset" ? "choice-on" : ""} ${dataset.disabled ? "opacity-50" : ""}`}>
          <input type="radio" name="vision-test" disabled={dataset.disabled} checked={plan.test_split === "dataset"} onChange={() => set({ test_split: "dataset" })} />
          <strong>The dataset&apos;s own test split</strong>
          <span className="muted text-xs">{dataset.disabled ? dataset.reason : `${(splits.test || 0).toLocaleString()} images; training images that look like a test image are left out`}</span>
        </label>
      </div>

      {footer(
        Object.keys(edits).length ? "Approve with my changes" : "Approve",
        () => decide({ action: "approve", ...(Object.keys(edits).length ? { plan: edits } : {}) }),
        `${plan.drop_augmented ? "drop augmented" : "keep augmented"} · ${plan.max_side ? `max ${plan.max_side} px` : "sizes kept"} · test: ${plan.test_split === "dataset" ? "dataset" : "own split"}`,
      )}
    </Card>
  );
}

export function VisionTrainingEditor({ payload, decide, footer }) {
  const options = payload.model_options || [];
  const [hp, setHp] = useHyperparams(payload);
  const [models, setModels] = useState(() => new Set(payload.models || []));
  const [metric, setMetric] = useState(payload.metric);
  const [budget, setBudget] = useState(payload.budget_minutes);
  useEffect(() => {
    setModels(new Set(payload.models || []));
    setMetric(payload.metric);
    setBudget(payload.budget_minutes);
  }, [payload]);
  const choice = useRemoteChoice(payload, models);
  const total = useMemo(() => options.filter((m) => models.has(m.algorithm)).reduce((s, m) => s + (m.estimate_seconds || 0), 0), [options, models]);
  const [low, high] = payload.budget_range || [1, 60];
  const features = payload.features || {};
  // A fine-tuned model runs only on the Kaggle GPU: ticking it also chooses Kaggle for it
  const toggle = (m) => {
    const next = new Set(toggled([...models], m.algorithm));
    if (m.remote_only && next.has(m.algorithm)) choice.setWhere({ ...choice.where, [m.algorithm]: "kaggle" });
    setModels(next);
  };

  return (
    <Card
      title="Choose the image models"
      subtitle="The pretrained features are already computed. Each model only learns the last step on top of them. 20% of the images stay hidden for the final check, and copies of one picture never sit on both sides."
      className="approval-card"
    >
      <Source payload={{ ...payload, agent_reason: payload.selection_reason }} />
      {features.images && (
        <p className="muted m-0 mb-2 text-sm">
          {features.images.toLocaleString()} images · {features.groups?.toLocaleString()} distinct pictures
          {features.near_copies ? ` · ${features.near_copies} near-copy pair(s) kept together` : ""}
        </p>
      )}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Train</th>
              <th>Model</th>
              <th>Why</th>
              <th>Est. time</th>
              <RemoteHeader choice={choice} />
            </tr>
          </thead>
          <tbody>
            {options.map((m) => (
              <tr key={m.algorithm} className={m.disabled ? "opacity-50" : ""}>
                <td>
                  <input
                    type="checkbox"
                    aria-label={m.label}
                    disabled={m.disabled || (m.remote_only && !choice.ready && !models.has(m.algorithm))}
                    checked={models.has(m.algorithm)}
                    onChange={() => toggle(m)}
                  />
                </td>
                <td>
                  <strong>{m.label}</strong> {m.selected && <Badge tone="blue">agent pick</Badge>}
                  {m.warning && <div className="text-warning text-xs">▲ {m.warning}</div>}
                </td>
                <td className="text-ink-2 text-sm">{m.agent_reason || m.reasons?.join("; ") || "-"}</td>
                <td className="text-ink-2">
                  {m.estimate_seconds < 1 ? "< 1 s" : m.estimate_seconds >= 120 ? `~${Math.round(m.estimate_seconds / 60)} min` : `~${Math.round(m.estimate_seconds)} s`}
                  {m.remote_only && <div className="text-xs">on the GPU</div>}
                </td>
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
      {payload.notes?.length > 0 && <p className="muted text-sm">{payload.notes.join(" · ")}</p>}
      <RemoteNotes choice={choice} what="these images" />
      {footer(
        "Start training",
        () => decide({ action: "approve", plan: withHyperparams({ models: [...models], metric, budget_minutes: budget, ...choice.plan }, hp, models) }),
        `${models.size} model(s) · ${budget} min${choice.summary}`,
      )}
    </Card>
  );
}

export function VisionClustersEditor({ payload, decide, footer }) {
  const proposed = payload.proposed || {};
  const [k, setK] = useState(proposed.k);
  const [names, setNames] = useState({});
  const [share, setShare] = useState(proposed.outlier_share ?? 0.02);
  useEffect(() => {
    setK(payload.proposed?.k);
    setNames({});
    setShare(payload.proposed?.outlier_share ?? 0.02);
  }, [payload]);
  const groups = payload.by_k?.[String(k)] || [];
  const odd = Math.round((payload.images || 0) * share);

  return (
    <Card
      title="Groups of similar images"
      subtitle="Silhouette shows how clearly the images fall into groups (higher is clearer). Choose a number of groups, name them if you like, and how many odd images to flag."
      className="approval-card"
    >
      <div className="segmented" role="group" aria-label="Number of groups">
        {(payload.scan || []).map((r) => (
          <button
            key={r.k}
            type="button"
            className={r.k === k ? "on" : ""}
            onClick={() => {
              setK(r.k);
              setNames({});
            }}
            title={`silhouette ${r.silhouette}`}
          >
            {r.k}
            {r.k === payload.suggested_k ? " ★" : ""}
            <span className="muted text-xs"> {r.silhouette.toFixed(2)}</span>
          </button>
        ))}
      </div>
      <div className="mt-3 grid gap-3 md:grid-cols-2">
        {groups.map((g) => (
          <div key={g.group} className="group-card">
            <div className="flex items-center gap-2">
              <input
                className="min-w-0 flex-1"
                placeholder={`Group ${g.group + 1}`}
                aria-label={`Name of group ${g.group + 1}`}
                value={names[g.group] ?? ""}
                maxLength={60}
                onChange={(e) => setNames({ ...names, [g.group]: e.target.value })}
              />
              <Badge tone="blue">{g.size} images</Badge>
            </div>
            <ThumbRow source={payload.source} rows={g.examples} size={64} />
          </div>
        ))}
      </div>
      <label className="field mt-3">
        <span>
          Flag the most unusual images: {(share * 100).toFixed(0)}% ({odd} image{odd === 1 ? "" : "s"})
        </span>
        <input type="range" min={0} max={0.2} step={0.01} value={share} onChange={(e) => setShare(Number(e.target.value))} />
      </label>
      {payload.odd_images?.length > 0 && (
        <>
          <h3>The most unusual images</h3>
          <ThumbRow source={payload.source} rows={payload.odd_images.slice(0, Math.max(odd, 6)).map((o) => o.row)} size={64} />
        </>
      )}
      {footer(
        "Approve",
        () =>
          decide({
            action: "approve",
            plan: { k, outlier_share: share, names: Object.fromEntries(Object.entries(names).filter(([, v]) => v.trim())) },
          }),
        `${k} groups · ${odd} odd`,
      )}
    </Card>
  );
}
