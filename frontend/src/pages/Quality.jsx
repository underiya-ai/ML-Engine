import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api";
import { RETRY_DELAY_MS, retryWhileComputing, useCan, useDatasets, useVersions } from "../hooks";
import { Card, Empty, ErrorBox, Level, Loader, PageHeader, Stat, fmt } from "../components/ui";

const RULE_LABELS = {
  missing_values: "Missing values",
  duplicate_rows: "Duplicate rows",
  constant_column: "Constant column",
  near_constant_column: "Near-constant column",
  identifier_column: "ID-like column",
  high_cardinality: "High cardinality",
  mixed_types: "Mixed types",
  category_variants: "Category spelling variants",
  extreme_outliers: "Extreme outliers",
  strong_skew: "Strong skew",
  datetime_parse_failures: "Unreadable dates",
  target_missing: "Target missing",
  class_imbalance: "Class imbalance",
  target_leakage: "Possible target leakage",
};

const SEVERITIES = ["critical", "warning", "info"];

// The score is a plain formula, so its label says what it means instead of a colour alone
function scoreLabel(score) {
  if (score >= 85) return "Good";
  if (score >= 60) return "Needs attention";
  return "Poor";
}

export default function Quality() {
  const { selected } = useDatasets();
  const { number: version, current } = useVersions(selected);
  const canRefresh = useCan("dataset:write");
  const queryClient = useQueryClient();
  const [target, setTarget] = useState("");
  const [severity, setSeverity] = useState("all");
  const [column, setColumn] = useState("");

  const key = ["quality", selected?.id, version, target];
  const quality = useQuery({
    queryKey: key,
    queryFn: () => api.quality(selected.id, version, target),
    enabled: !!selected && !!version,
    staleTime: Infinity,
    retry: retryWhileComputing,
    retryDelay: RETRY_DELAY_MS,
  });

  const refresh = useMutation({
    mutationFn: () => api.refreshProfile(selected.id, version, "quality", target),
    onSuccess: (profile) => queryClient.setQueryData(key, profile),
  });

  const report = quality.data?.result;
  const columns = current?.schema?.map((c) => c.name) ?? [];

  const findings = useMemo(
    () =>
      (report?.findings ?? []).filter(
        (f) => (severity === "all" || f.severity === severity) && (!column || f.column === column)
      ),
    [report, severity, column]
  );

  if (!selected) {
    return (
      <>
        <PageHeader title="Data Quality" />
        <Empty>Upload or select a dataset first.</Empty>
      </>
    );
  }

  return (
    <>
      <PageHeader
        title="Data Quality"
        subtitle={`Rule-based checks for ${selected.name} (v${version ?? "?"}). No AI: every issue shows how many rows it affects and a suggested fix. Nothing is changed in your data.`}
        actions={
          <>
            <label className="field inline">
              <span>Target column</span>
              <select value={target} onChange={(e) => setTarget(e.target.value)}>
                <option value="">None</option>
                {columns.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
            {canRefresh && report && (
              <button className="button secondary" disabled={refresh.isPending} onClick={() => refresh.mutate()}>
                Re-run checks
              </button>
            )}
          </>
        }
      />

      {(quality.isLoading || refresh.isPending) && (
        <Loader
          text={
            quality.failureReason?.code === "profile_in_progress"
              ? "Another request is checking this version; waiting for its result..."
              : "Running quality checks..."
          }
        />
      )}
      <ErrorBox error={quality.error?.message || refresh.error?.message} />

      {report && (
        <>
          <div className="stat-grid">
            <Stat label="Quality score" value={`${report.score} / 100`} note={scoreLabel(report.score)} />
            <Stat label="Critical" value={fmt(report.summary.critical)} note="−15 points each" />
            <Stat label="Warnings" value={fmt(report.summary.warning)} note="−5 points each" />
            <Stat label="Info" value={fmt(report.summary.info)} note="no penalty" />
            <Stat label="Rows checked" value={fmt(report.rows)} note={`${report.columns} columns`} />
          </div>
          <p className="muted text-sm">
            Score formula: {report.score_formula}. Checked {report.rules_checked.length} rules
            {report.target ? ` with target "${report.target}"` : "; choose a target column to also check leakage and class balance"}.
          </p>

          <Card
            title={`Findings (${findings.length})`}
            actions={
              <div className="flex flex-wrap gap-2">
                <label className="field inline">
                  <span>Severity</span>
                  <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
                    <option value="all">All</option>
                    {SEVERITIES.map((s) => (
                      <option key={s} value={s}>
                        {s} ({report.summary[s]})
                      </option>
                    ))}
                  </select>
                </label>
                <label className="field inline">
                  <span>Column</span>
                  <select value={column} onChange={(e) => setColumn(e.target.value)}>
                    <option value="">All</option>
                    {[...new Set(report.findings.map((f) => f.column).filter(Boolean))].map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            }
          >
            {!report.findings.length ? (
              <div className="success-box">✔ No issues found by any rule.</div>
            ) : !findings.length ? (
              <Empty>No findings match these filters.</Empty>
            ) : (
              <ul className="flex flex-col divide-y divide-slate-200">
                {findings.map((f, i) => (
                  <Finding key={`${f.rule}-${f.column}-${i}`} finding={f} />
                ))}
              </ul>
            )}
          </Card>
        </>
      )}
    </>
  );
}

function Finding({ finding: f }) {
  return (
    <li className="grid gap-1 py-3 md:grid-cols-[120px_1fr]">
      <div>
        <Level level={f.severity} />
      </div>
      <div className="flex flex-col gap-1">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <strong>{RULE_LABELS[f.rule] ?? f.rule}</strong>
          {f.column && <code className="text-sm">{f.column}</code>}
          {f.affected_rows > 0 && (
            <span className="muted text-sm">
              {fmt(f.affected_rows)} rows ({fmt(f.affected_pct)}%)
            </span>
          )}
        </div>
        <p>{f.message}</p>
        <p className="text-sm">
          <span className="font-medium">Suggested fix:</span> {f.recommendation}
        </p>
        {f.examples?.length > 0 && (
          <p className="muted text-sm">
            {f.examples_kind === "row_index" ? "Example rows (0-based): " : "Examples: "}
            {f.examples.map((e) => String(e)).join(", ")}
          </p>
        )}
      </div>
    </li>
  );
}
