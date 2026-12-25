import { Badge, Card, DataTable, Stat, fmt } from "./ui";
import { Thumb, ThumbRow } from "./visionApprovals";

// Phase 7e: what an image run found. Every number comes from the training run; every picture is a
// server-made thumbnail of the run's own dataset.

const pct = (v) => (v === null || v === undefined ? "-" : `${(v * 100).toFixed(1)}%`);

function Prepared({ report, features }) {
  if (!report) return null;
  return (
    <p className="muted m-0 text-sm">
      Prepared: {report.images?.toLocaleString()} of {report.images_before?.toLocaleString()} images kept · {report.dropped_broken} broken ·{" "}
      {report.dropped_copies} exact copies · {report.dropped_conflicting} under two labels · {report.dropped_classes} in classes left out
      {features?.near_copies ? ` · ${features.near_copies} near-copy pair(s) kept on one side of every split` : ""}
    </p>
  );
}

function Explore({ vision }) {
  return (
    <>
      <Card
        title={`${vision.k} groups of similar images`}
        subtitle={`Silhouette ${fmt(vision.silhouette, 3)} (how clearly the images fall into groups; above 0.25 is a clear split). Each group shows its most typical images.`}
      >
        <div className="grid gap-3 md:grid-cols-2">
          {vision.groups.map((g) => (
            <div key={g.group} className="group-card">
              <div className="flex items-center justify-between gap-2">
                <strong>{g.name}</strong>
                <Badge tone="blue">{g.size} images</Badge>
              </div>
              <ThumbRow source={vision.source} rows={g.examples} size={72} />
            </div>
          ))}
        </div>
        <Prepared report={vision.prepared} features={vision.features} />
      </Card>
      <Card
        title={`${vision.odd_count} odd image${vision.odd_count === 1 ? "" : "s"}`}
        subtitle="Far from every other image to the pretrained model: often a wrong file, a blurry shot, or something rare worth a look."
      >
        <div className="thumb-row">
          {vision.odd_images.map((o) => (
            <Thumb key={o.row} source={vision.source} row={o.row} size={88} label={`oddness ${o.score.toFixed(2)}`} />
          ))}
        </div>
      </Card>
    </>
  );
}

export function VisionFindings({ vision }) {
  if (!vision) return null;
  if (vision.task === "explore") return <Explore vision={vision} />;
  const majority = vision.majority_baseline || {};
  return (
    <>
      <Card
        title="What the image model learned"
        subtitle="Scores on the hidden 20% of images, which no model saw during training."
      >
        <div className="stat-grid">
          <Stat label="Images (train / hidden test)" value={`${vision.images_train} / ${vision.images_test}`} />
          <Stat label="Classes" value={vision.classes.length} note={vision.classes.join(", ")} />
          <Stat label="Guessing the biggest class" value={pct(majority.accuracy)} note={`always '${majority.class}': the bar to beat`} />
          <Stat label="Beats that guess?" value={vision.beats_baseline ? "Yes" : "No"} note={vision.best_model} />
        </div>
        {vision.per_class?.length > 0 && (
          <DataTable
            columns={["Class", "Hidden images", "Found (recall)", "Right when it says so (precision)"]}
            rows={vision.per_class.map((c) => [c.class, c.images, pct(c.recall), pct(c.precision)])}
            maxHeight={260}
          />
        )}
        <Prepared report={vision.prepared} features={vision.features} />
      </Card>
      {vision.mistakes?.length > 0 && (
        <Card title="Images the best model got wrong" subtitle="Most confident mistakes first: often a wrong label in the data, or a picture that really looks like the other class.">
          <div className="thumb-row">
            {vision.mistakes.map((m) => (
              <Thumb key={m.row} source={vision.source} row={m.row} size={96} label={`${m.actual} → ${m.predicted} (${pct(m.confidence)})`} />
            ))}
          </div>
        </Card>
      )}
    </>
  );
}
