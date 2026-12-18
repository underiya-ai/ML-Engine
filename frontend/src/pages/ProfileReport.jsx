import { useEffect, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api";
import { useDatasets } from "../hooks";
import { Empty, ErrorBox, Loader, PageHeader } from "../components/ui";

export default function ProfileReport() {
  const { selected } = useDatasets();
  const [url, setUrl] = useState(null);

  // Report auth header ke saath fetch hoti hai, phir blob URL se iframe me
  const load = useMutation({
    mutationFn: (refresh) => api.reportHtml(selected.id, refresh),
    onSuccess: (html) => setUrl(URL.createObjectURL(new Blob([html], { type: "text/html" }))),
  });

  useEffect(() => {
    setUrl(null);
    load.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.id]);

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
        subtitle={`Full YData profiling report for ${selected.name}. The first run can take a while on large files; later runs open the saved report.`}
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
          <iframe title="Profile report" src={url} className="h-[80vh] w-full border-0" />
        </div>
      )}
    </>
  );
}
