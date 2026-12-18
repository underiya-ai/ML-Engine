import { useMutation, useQueryClient, useQuery } from "@tanstack/react-query";
import { api } from "../api";
import { RETRY_DELAY_MS, retryWhileComputing, useDatasets, useVersions } from "../hooks";
import { BulletList, Card, Empty, ErrorBox, JsonView, Loader, PageHeader } from "../components/ui";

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
        subtitle={`Profile Extractor + Summary Agent (Gemini) explain ${selected.name} (v${version ?? "?"}) in plain language. Does not change the data; the result is saved per version.`}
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
        <Empty>Click “Generate insights” to run the Summary Agent on this dataset.</Empty>
      )}

      {summary && (
        <>
          <div className="grid-2">
            <Card title="Dataset summary">
              <p>{summary.dataset_summary}</p>
            </Card>
            <Card title="Data quality">
              <p>{summary.data_quality_summary}</p>
            </Card>
            <Card title="Numerical features">
              <p>{summary.numerical_features_summary}</p>
            </Card>
            <Card title="Categorical features">
              <p>{summary.categorical_features_summary}</p>
            </Card>
          </div>

          <div className="grid-2">
            {SECTIONS.map(([key, label]) => (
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
