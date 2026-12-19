import { useState } from "react";
import { Badge, Card, DataTable, Stat } from "./ui";

// Phase 7c: what a text (NLP) run found, besides the leaderboard. Every value comes from the server.

const pct = (x) => (x == null ? "-" : `${(x * 100).toFixed(0)}%`);

function Words({ items, tone }) {
  if (!items?.length) return <span className="muted text-sm">No words stand out.</span>;
  return (
    <div className="flex flex-wrap gap-1.5">
      {items.slice(0, 15).map((w) => (
        <Badge key={w.term} tone={tone}>
          {w.term}
        </Badge>
      ))}
    </div>
  );
}

function TopWords({ terms, model }) {
  const classes = Object.keys(terms?.by_class || {});
  const [picked, setPicked] = useState(classes[0]);
  if (!terms) return null;
  return (
    <Card
      title="Words the model relies on"
      subtitle={`From ${model ? `${model.label} (rank ${model.rank})` : "the best word-based model"}: these words push its answer the most. Models that read meaning (embeddings) cannot list words. If a word gives the answer away (a code, a name), check the data for leakage.`}
      actions={
        classes.length > 0 && (
          <select value={picked} onChange={(e) => setPicked(e.target.value)} aria-label="Class">
            {classes.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        )
      }
    >
      {terms.by_class ? (
        <Words items={terms.by_class[picked]} tone="blue" />
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          <div>
            <h3 className="mt-0">Push the number up</h3>
            <Words items={terms.raises} tone="aqua" />
          </div>
          <div>
            <h3 className="mt-0">Push the number down</h3>
            <Words items={terms.lowers} tone="violet" />
          </div>
        </div>
      )}
    </Card>
  );
}

function Prepared({ report }) {
  if (!report) return null;
  const masked = Object.entries(report.masked || {}).filter(([, n]) => n > 0);
  const top = Object.entries(report.entities?.top || {});
  return (
    <Card title="Text preparation" subtitle="What happened before any model saw the text. The original file is unchanged.">
      <div className="stat-grid">
        <Stat label="Rows kept" value={`${report.rows?.toLocaleString()} of ${report.rows_before?.toLocaleString()}`} />
        <Stat label="Duplicates removed" value={report.dropped_duplicates?.toLocaleString() ?? "0"}
          note={report.duplicate_label_conflicts ? `${report.duplicate_label_conflicts} text(s) had different labels` : undefined} />
        <Stat label="Too short" value={report.dropped_short?.toLocaleString() ?? "0"} />
      </div>
      {masked.length > 0 && (
        <p className="m-0 mt-3 text-sm">
          Masked: {masked.map(([tag, n]) => `${n.toLocaleString()} × ${tag}`).join(" · ")}
        </p>
      )}
      {report.names_note && <p className="muted m-0 mt-1 text-xs">{report.names_note}</p>}
      {top.length > 0 && (
        <>
          <h3>Most mentioned (from a sample of {report.entities.sampled_texts.toLocaleString()} texts)</h3>
          <div className="grid gap-3 md:grid-cols-2">
            {top.map(([label, items]) => (
              <div key={label}>
                <strong className="text-sm">{ENTITY_LABEL[label] || label}</strong>
                <div className="mt-1 flex flex-wrap gap-1.5">
                  {items.map((e) => (
                    <Badge key={e.text} tone="neutral">
                      {e.text} · {e.count}
                    </Badge>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </Card>
  );
}

const ENTITY_LABEL = { ORG: "Companies & organisations", GPE: "Countries & cities", LOC: "Places", PRODUCT: "Products", EVENT: "Events" };

function Topics({ text }) {
  return (
    <Card
      title={`${text.k} topics found`}
      subtitle={`Silhouette ${text.silhouette?.toFixed(3)} (how clearly the topics separate, -1 to 1). Every row got a topic in the new dataset version.`}
    >
      <div className="grid gap-3 md:grid-cols-2">
        {(text.topics || []).map((c) => (
          <div key={c.topic} className="topic-card">
            <div className="flex items-center justify-between gap-2">
              <strong>{c.name || c.default_name}</strong>
              <Badge tone="blue">{pct(c.share)}</Badge>
            </div>
            <p className="muted m-0 mt-1 text-xs">
              {c.size.toLocaleString()} texts · {c.top_words.slice(0, 8).join(", ")}
            </p>
            {(c.examples || []).slice(0, 2).map((x, i) => (
              <p key={i} className="m-0 mt-1 text-sm">
                “{x}”
              </p>
            ))}
            {text.summaries?.[String(c.topic)] && (
              <p className="m-0 mt-1 text-xs">
                <Badge tone="violet">AI summary</Badge> {text.summaries[String(c.topic)]}
              </p>
            )}
          </div>
        ))}
      </div>
    </Card>
  );
}

export function TextFindings({ text }) {
  if (!text) return null;
  if (text.task === "topics") {
    return (
      <>
        <Topics text={text} />
        <Prepared report={text.prepared} />
      </>
    );
  }
  const balance = Object.entries(text.class_balance || {});
  const typical = Object.entries(text.typical_texts || {});
  const labeling = text.labeling;
  return (
    <>
      {labeling && (
        <Card
          title="AI labelling"
          subtitle="The model learned only from the labels you approved. Agreement: how often you kept the AI's suggestion (rows it was unsure about don't count)."
        >
          <div className="stat-grid">
            <Stat label="You kept the AI label" value={pct(labeling.agreement)} note={`${labeling.kept} of ${labeling.compared} rows`} />
            <Stat label="AI was unsure" value={labeling.unsure} />
            {text.labeled && <Stat label="Rows labelled" value={text.labeled.rows?.toLocaleString()} note={`${text.labeled.human} by you, ${text.labeled.model} by the model`} />}
          </div>
        </Card>
      )}
      <TopWords terms={text.top_terms} model={text.top_terms_model} />
      {text.mistakes?.length > 0 && (
        <Card title="Where the best model is wrong" subtitle="Texts from the hidden 20% test split; for labels, the most confident mistakes come first. Wrong labels in the data often show up here.">
          <DataTable
            columns={["Text", "Actual", "Predicted", ...(text.mistakes[0].confidence != null ? ["Confidence"] : [])]}
            rows={text.mistakes.map((m) => [m.text, String(m.actual), String(m.predicted), ...(m.confidence != null ? [pct(m.confidence)] : [])])}
            maxHeight={300}
          />
        </Card>
      )}
      {(typical.length > 0 || balance.length > 0) && (
        <Card title="Each label at a glance" subtitle="Training rows per label, and the texts closest to the middle of each label (real texts, nothing generated).">
          <div className="grid gap-3 md:grid-cols-2">
            {balance.map(([label, n]) => (
              <div key={label} className="topic-card">
                <div className="flex items-center justify-between">
                  <strong>{label}</strong>
                  <Badge tone="blue">{n.toLocaleString()} rows</Badge>
                </div>
                {(text.typical_texts?.[label] || []).slice(0, 2).map((x, i) => (
                  <p key={i} className="m-0 mt-1 text-sm">
                    “{x}”
                  </p>
                ))}
              </div>
            ))}
          </div>
        </Card>
      )}
      <Prepared report={text.prepared} />
    </>
  );
}
