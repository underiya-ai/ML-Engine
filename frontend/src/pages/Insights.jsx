import { useMutation, useQueryClient, useQuery } from "@tanstack/react-query";
import { api } from "../api";
import { RETRY_DELAY_MS, retryWhileComputing, useDatasets, useVersions } from "../hooks";
import { Badge, BulletList, Card, Empty, ErrorBox, JsonView, Loader, PageHeader } from "../components/ui";

const KIND_TONE = { graph: "violet", time_series: "blue", text: "aqua", tabular: "neutral", anomaly: "amber" };

// "average_links_per_node" -> "Average links per node"
const words = (key) => key.charAt(0).toUpperCase() + key.slice(1).replaceAll("_", " ");
const show = (value) =>
  Array.isArray(value) ? value.join(", ") || "none"
  : typeof value === "number" && !Number.isInteger(value) ? (value < 1 ? `${(value * 100).toFixed(1)}%` : value.toFixed(2))
  : String(value);
const hasItems = (list) => Array.isArray(list) && list.length > 0;

function DataKind({ kind, summary }) {
  const groups = Object.entries(kind.facts || {});
  return (
    <Card
      title="What this data is"
      subtitle="Detected by fixed rules from the columns, then explained by the AI"
      actions={<Badge tone={KIND_TONE[kind.kind] || "neutral"}>{kind.label}</Badge>}
    >
      {summary.data_kind_summary && <p className="mb-3">{summary.data_kind_summary}</p>}
      <p className="text-sm text-slate-600 mb-2">Why: {kind.reason}.</p>
      <BulletList items={kind.evidence} />
      {hasItems(kind.also_looks_like) && (
        <p className="text-sm text-slate-600 mt-2 flex flex-wrap items-center gap-1">
          Can also be used as: {kind.also_looks_like.map((label) => <Badge key={label}>{label}</Badge>)}
        </p>
      )}
      {groups.length > 0 && (
        <div className="grid-2 mt-3">
          {groups.map(([group, values]) => (
            <div key={group} className="rounded-lg border border-slate-200 p-3">
              <p className="font-semibold text-sm mb-1">{words(group)}</p>
              <dl className="text-sm grid grid-cols-2 gap-x-3 gap-y-1">
                {Object.entries(values).map(([key, value]) => (
                  <div key={key} className="contents">
                    <dt className="text-slate-500">{words(key)}</dt>
                    <dd className="font-medium break-words">{show(value)}</dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

const SUMMARIES = [
  ["dataset_summary", "Dataset summary"],
  ["data_quality_summary", "Data quality"],
  ["numerical_features_summary", "Number columns"],
  ["categorical_features_summary", "Category columns"],
];

const SECTIONS = [
  ["missing_value_insights", "Missing values"],
  ["outlier_insights", "Outliers"],
  ["distribution_insights", "Distributions"],
  ["correlation_insights", "Correlations"],
  ["important_findings", "Important findings"],
  ["cleaning_recommendations", "Cleaning recommendations"],
];

export default function Insights() {
  const { selected } = useDatasets();
  const { number: version } = useVersions(selected);
  const queryClient = useQueryClient();
  const key = ["insights", selected?.id, version];

  // AI calls are expensive: they run only on a button press. The result is saved on the
  // server per version, so it is still there after a reload.
  const cached = useQuery({ queryKey: key, queryFn: () => null, enabled: false, staleTime: Infinity });

  const generate = useMutation({
    mutationFn: (refresh) =>
      (refresh ? api.refreshProfile(selected.id, version, "insights") : api.insights(selected.id, version)).then(
        (profile) => profile.result
      ),
    onSuccess: (data) => queryClient.setQueryData(key, data),
    retry: retryWhileComputing,
    retryDelay: RETRY_DELAY_MS,
  });

  if (!selected) {
    return (
      <>
        <PageHeader title="AI Insights" />
        <Empty>Upload or select a dataset first.</Empty>
      </>
    );
  }

  const data = cached.data;
  const summary = data?.summary;

  return (
    <>
      <PageHeader
        title="AI Insights"
        subtitle={`An AI agent explains ${selected.name} (v${version ?? "?"}) in plain words: what is in it, what looks wrong, what to clean. Your data is not changed.`}
        actions={
          <button
            className="button"
            disabled={generate.isPending}
            onClick={() => generate.mutate(!!data)}
          >
            {data ? "Regenerate" : "Generate insights"}
          </button>
        }
      />

      {generate.isPending && <Loader text="Agents are analysing the dataset (can take 10–30 s)..." />}
      <ErrorBox error={generate.error?.message} />

      {!data && !generate.isPending && (
        <Empty>Click “Generate insights” to get a short, plain-language summary of this dataset.</Empty>
      )}

      {summary && !data.data_kind && (
        <p className="text-sm text-slate-600">These insights were made before data-type detection. Click Regenerate for insights that fit this data.</p>
      )}

      {summary && (
        <>
          {data.data_kind && <DataKind kind={data.data_kind} summary={summary} />}

          {(hasItems(summary.kind_insights) || hasItems(summary.next_steps)) && (
            <div className="grid-2">
              {hasItems(summary.kind_insights) && (
                <Card title={`Insights for ${data.data_kind?.label?.split(" (")[0].toLowerCase() || "this"} data`}>
                  <BulletList items={summary.kind_insights} />
                </Card>
              )}
              {hasItems(summary.next_steps) && (
                <Card title="What you can do next">
                  <BulletList items={summary.next_steps} />
                </Card>
              )}
            </div>
          )}

          <div className="grid-2">
            {SUMMARIES.filter(([key]) => summary[key]).map(([key, label]) => (
              <Card key={key} title={label}>
                <p>{summary[key]}</p>
              </Card>
            ))}
          </div>

          <div className="grid-2">
            {SECTIONS.filter(([key]) => hasItems(summary[key])).map(([key, label]) => (
              <Card key={key} title={label}>
                <BulletList items={summary[key]} />
              </Card>
            ))}
          </div>

          <Card title="Profile alerts" subtitle="Deterministic alerts from the Profile Extractor">
            <BulletList items={data.profile.alerts} />
            <JsonView data={data.profile} label="full profile JSON" />
          </Card>
        </>
      )}
    </>
  );
}
