import { useMutation, useQueryClient, useQuery } from "@tanstack/react-query";
import { api } from "../api";
import { useDatasets } from "../hooks";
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
  const queryClient = useQueryClient();

  // AI call mehnga hai: sirf button dabane pe chalao, result cache me rakho
  const cached = useQuery({
    queryKey: ["insights", selected?.id],
    queryFn: () => null,
    enabled: false,
    staleTime: Infinity,
  });

  const generate = useMutation({
    mutationFn: (refresh) => api.insights(selected.id, refresh),
    onSuccess: (data) => queryClient.setQueryData(["insights", selected.id], data),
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
        subtitle={`Profile Extractor + Summary Agent (Gemini) explain ${selected.name} in plain language. Does not change the data.`}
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
