import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api";
import { RETRY_DELAY_MS, retryWhileComputing, useDatasets, useVersions } from "../hooks";
import {
  Badge,
  Card,
  DataTable,
  Empty,
  ErrorBox,
  Level,
  Loader,
  PageHeader,
  Stat,
  Tabs,
  fmt,
} from "../components/ui";
import { CorrelationHeatmap, HBars, Histogram, SignedBars, Timeline } from "../components/charts";

const KIND_TONE = {
  numeric: "blue",
  categorical: "violet",
  datetime: "aqua",
  boolean: "neutral",
  identifier: "neutral",
  text: "neutral",
  constant: "neutral",
};

export default function EDA() {
  const { selected } = useDatasets();
  const { number: version } = useVersions(selected);
  const [tab, setTab] = useState("overview");
  const [target, setTarget] = useState("");

  // Saved per version: the first open computes it, later opens read it from the database
  const eda = useQuery({
    queryKey: ["eda", selected?.id, version, target],
    queryFn: () => api.eda(selected.id, version, target).then((profile) => profile.result),
    enabled: !!selected && !!version,
    staleTime: Infinity,
    retry: retryWhileComputing,
    retryDelay: RETRY_DELAY_MS,
  });

  if (!selected) {
    return (
      <>
        <PageHeader title="Automatic EDA" />
        <Empty>Upload or select a dataset first.</Empty>
      </>
    );
  }

  const data = eda.data;

  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "insights", label: "Insights", count: data?.insights.length },
    { id: "columns", label: "Columns", count: data?.columns.length },
    { id: "missing", label: "Missing values", count: data?.missing.length },
    { id: "correlation", label: "Correlation" },
    { id: "target", label: "Target analysis" },
  ];

  return (
    <>
      <PageHeader
        title="Automatic EDA"
        subtitle={`Charts and numbers that describe ${selected.name} (v${version ?? "?"}): what each column looks like and how columns relate. Calculated, not guessed by AI.`}
        actions={
          data && (
            <label className="field inline">
              <span>Target column</span>
              <select value={target} onChange={(e) => setTarget(e.target.value)}>
                <option value="">None</option>
                {data.columns.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>
          )
        }
      />

      {eda.isLoading && (
        <Loader
          text={
            eda.failureReason?.code === "profile_in_progress"
              ? "Another request is analysing this version; waiting for its result..."
              : "Analysing dataset (first time for this version; large files take longer)..."
          }
        />
      )}
      <ErrorBox error={eda.error?.message} />

      {data && (
        <>
          {data.overview.sampled_for_charts && (
            <div className="info-box">
              ℹ Large dataset: charts and statistics use a random sample of{" "}
              {data.overview.sample_size.toLocaleString()} rows. Row, missing and duplicate counts use
              all rows.
            </div>
          )}

          <Tabs tabs={tabs} active={tab} onChange={setTab} />

          {tab === "overview" && <Overview data={data} />}
          {tab === "insights" && <InsightsTab insights={data.insights} />}
          {tab === "columns" && <ColumnsTab columns={data.columns} />}
          {tab === "missing" && <MissingTab missing={data.missing} />}
          {tab === "correlation" && <CorrelationTab correlation={data.correlation} />}
          {tab === "target" && <TargetTab target={data.target} />}
        </>
      )}
    </>
  );
}

function Overview({ data }) {
  const o = data.overview;
  const kinds = Object.entries(o.kind_counts).map(([kind, count]) => ({ kind, count }));

  return (
    <>
      <div className="stat-grid">
        <Stat label="Rows" value={fmt(o.rows)} />
        <Stat label="Columns" value={fmt(o.columns)} />
        <Stat label="Missing cells" value={`${o.missing_percentage}%`} note={`${fmt(o.missing_cells)} cells`} />
        <Stat label="Duplicate rows" value={fmt(o.duplicate_rows)} note={`${o.duplicate_percentage}%`} />
        <Stat label="Complete rows" value={fmt(o.complete_rows)} note="no missing values" />
        <Stat label="Memory" value={`${o.memory_mb} MB`} />
      </div>

      <div className="grid-2">
        <Card title="Column types" subtitle="Detected from values, not only dtype">
          <HBars data={kinds} labelKey="kind" valueKey="count" />
        </Card>
        <Card title="Top issues" subtitle="See the Insights tab for the full list">
          <InsightList insights={data.insights.slice(0, 6)} />
        </Card>
      </div>
    </>
  );
}

function InsightList({ insights }) {
  if (!insights.length) return <p className="muted">No issues detected.</p>;
  return (
    <ul className="insight-list">
      {insights.map((i, idx) => (
        <li key={idx}>
          <Level level={i.level} />
          <div>
            <strong>{i.title}</strong>
            <p>{i.detail}</p>
          </div>
        </li>
      ))}
    </ul>
  );
}

function InsightsTab({ insights }) {
  return (
    <Card title="Automatic insights" subtitle="Rule-based checks on missing values, outliers, skewness, cardinality and correlation">
      <InsightList insights={insights} />
    </Card>
  );
}

function ColumnsTab({ columns }) {
  const [filter, setFilter] = useState("all");
  const [active, setActive] = useState(columns[0]?.name);
  const kinds = ["all", ...new Set(columns.map((c) => c.kind))];
  const visible = columns.filter((c) => filter === "all" || c.kind === filter);
  const column = columns.find((c) => c.name === active) || visible[0];

  return (
    <div className="columns-layout">
      <Card className="column-list-card">
        <select value={filter} onChange={(e) => setFilter(e.target.value)} className="full">
          {kinds.map((k) => (
            <option key={k} value={k}>
              {k === "all" ? "All column types" : k}
            </option>
          ))}
        </select>
        <div className="column-list">
          {visible.map((c) => (
            <button
              key={c.name}
              className={`column-item ${column?.name === c.name ? "active" : ""}`}
              onClick={() => setActive(c.name)}
            >
              <span>{c.name}</span>
              <Badge tone={KIND_TONE[c.kind]}>{c.kind}</Badge>
            </button>
          ))}
        </div>
      </Card>

      {column && <ColumnDetail column={column} />}
    </div>
  );
}

function ColumnDetail({ column: c }) {
  return (
    <Card
      title={c.name}
      subtitle={`${c.kind} · dtype ${c.dtype}`}
      actions={<Badge tone={KIND_TONE[c.kind]}>{c.kind}</Badge>}
    >
      <div className="stat-grid compact">
        <Stat label="Missing" value={`${c.missing_percentage}%`} note={`${fmt(c.missing)} rows`} />
        <Stat label="Unique" value={fmt(c.unique)} note={`${c.unique_percentage}%`} />
        {c.outliers && (
          <Stat label="Outliers (IQR)" value={`${c.outliers.percentage}%`} note={`${fmt(c.outliers.count)} rows`} />
        )}
        {c.stats && <Stat label="Skewness" value={fmt(c.stats.skewness)} />}
      </div>

      {c.histogram && (
        <>
          <h3>Distribution</h3>
          <Histogram bins={c.histogram} />
          <h3>Statistics</h3>
          <DataTable
            columns={["mean", "median", "std", "min", "q1", "q3", "max", "kurtosis", "zeros", "negatives"]}
            rows={[
              ["mean", "median", "std", "min", "q1", "q3", "max", "kurtosis", "zeros", "negatives"].map((k) =>
                fmt(c.stats[k])
              ),
            ]}
            maxHeight={100}
          />
        </>
      )}

      {c.top_values && (
        <>
          <h3>Top values</h3>
          <HBars
            data={c.top_values}
            labelKey="value"
            valueKey="count"
            render={(d) => (
              <>
                <strong>{d.value}</strong>
                <span>
                  {fmt(d.count)} rows · {d.percentage}%
                </span>
              </>
            )}
          />
          {c.other_count > 0 && <p className="muted">+ {fmt(c.other_count)} rows in other categories</p>}
        </>
      )}

      {c.timeline && (
        <>
          <h3>
            Rows per {c.timeline_unit} ({c.min} → {c.max})
          </h3>
          <Timeline data={c.timeline} />
        </>
      )}

      {!c.histogram && !c.top_values && !c.timeline && (
        <>
          <h3>Sample values</h3>
          <ul className="bullets">
            {c.sample_values.map((v, i) => (
              <li key={i}>{v}</li>
            ))}
          </ul>
        </>
      )}
    </Card>
  );
}

function MissingTab({ missing }) {
  if (!missing.length) return <Card><Empty>✔ No missing values in this dataset.</Empty></Card>;
  return (
    <Card title="Missing values by column" subtitle="Percentage of rows with no value">
      <HBars
        data={missing}
        labelKey="column"
        valueKey="percentage"
        valueSuffix="%"
        domain={[0, 100]}
        render={(d) => (
          <>
            <strong>{d.column}</strong>
            <span>
              {d.percentage}% · {fmt(d.missing)} rows
            </span>
          </>
        )}
      />
    </Card>
  );
}

function CorrelationTab({ correlation }) {
  const pairs = useMemo(
    () =>
      correlation.top_pairs.map((p) => ({
        pair: `${p.feature_1} × ${p.feature_2}`,
        correlation: p.correlation,
      })),
    [correlation]
  );

  if (correlation.columns.length < 2) {
    return <Card><Empty>Correlation needs at least two numeric columns.</Empty></Card>;
  }

  return (
    <>
      <Card title="Correlation matrix" subtitle="Pearson correlation between numeric columns (blue = positive, red = negative)">
        <CorrelationHeatmap columns={correlation.columns} matrix={correlation.matrix} />
      </Card>
      <Card title="Strongest pairs" subtitle="Correlation does not imply causation">
        <SignedBars data={pairs} labelKey="pair" valueKey="correlation" />
      </Card>
    </>
  );
}

function TargetTab({ target }) {
  if (!target) {
    return (
      <Card>
        <Empty>Choose a target column (top right) to see class balance and feature relations.</Empty>
      </Card>
    );
  }

  return (
    <div className="grid-2">
      <Card title={`Target: ${target.target}`} subtitle={`Detected problem type: ${target.problem_type}`}>
        {target.class_balance ? (
          <>
            <HBars
              data={target.class_balance}
              labelKey="value"
              valueKey="percentage"
              valueSuffix="%"
              render={(d) => (
                <>
                  <strong>{d.value}</strong>
                  <span>
                    {fmt(d.count)} rows · {d.percentage}%
                  </span>
                </>
              )}
            />
            <p className="muted">Imbalance ratio (largest / smallest class): {target.imbalance_ratio}</p>
          </>
        ) : (
          <p className="muted">Regression target: see its distribution in the Columns tab.</p>
        )}
      </Card>
      <Card title="Numeric features vs target" subtitle="Pearson correlation with the target">
        {target.feature_relations.length ? (
          <SignedBars data={target.feature_relations} labelKey="feature" valueKey="correlation" />
        ) : (
          <p className="muted">No numeric features to compare.</p>
        )}
      </Card>
    </div>
  );
}
