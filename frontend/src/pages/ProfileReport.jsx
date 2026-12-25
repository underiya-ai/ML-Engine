import { useEffect, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api";
import { RETRY_DELAY_MS, retryWhileComputing, useDatasets, useVersions } from "../hooks";
import { Empty, ErrorBox, Loader, PageHeader } from "../components/ui";

export default function ProfileReport() {
  const { selected } = useDatasets();
  const { number: version } = useVersions(selected);
  const [url, setUrl] = useState(null);

  // The report is fetched with the auth header, then shown in an iframe via a blob URL
  const load = useMutation({
    mutationFn: async (refresh) => {
      if (refresh) await api.refreshProfile(selected.id, version, "report");
      return api.reportHtml(selected.id, version);
    },
    retry: retryWhileComputing,
    retryDelay: RETRY_DELAY_MS,
    onSuccess: (html) => setUrl(URL.createObjectURL(new Blob([html], { type: "text/html" }))),
  });

  useEffect(() => {
    setUrl(null);
    load.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.id, version]);

  useEffect(() => () => url && URL.revokeObjectURL(url), [url]);

  if (!selected) {
    return (
      <>
        <PageHeader title="Profile Report" />
        <Empty>Upload or select a dataset first.</Empty>
      </>
    );
  }

  return (
    <>
      <PageHeader
        title="Profile Report"
        subtitle={`The complete, detailed report for ${selected.name} (v${version ?? "?"}). The first time can take a while on big files; after that it opens instantly.`}
        actions={
          url && (
            <>
              <button className="button secondary" disabled={load.isPending} onClick={() => load.mutate(true)}>
                Rebuild
              </button>
              <a className="button secondary" href={url} target="_blank" rel="noreferrer">
                Open in new tab
              </a>
            </>
          )
        }
      />

      <ErrorBox error={load.error?.message} />
      {load.isPending && <Loader text="Building the profiling report..." />}

      {!url && !load.isPending && (
        <Empty>
          <button className="button" onClick={() => load.mutate(false)}>
            Generate / open report
          </button>
        </Empty>
      )}

      {url && !load.isPending && (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
          <iframe title="Profile report" src={url} sandbox="allow-scripts allow-popups"
                  className="h-[80vh] w-full border-0" />
        </div>
      )}
    </>
  );
}
