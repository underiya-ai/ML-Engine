import { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { useCan, useDatasets } from "../hooks";
import { Card, DataTable, Empty, ErrorBox, Loader, PageHeader } from "../components/ui";

const formatSize = (bytes) =>
  bytes > 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${(bytes / 1024).toFixed(1)} KB`;

export default function Datasets() {
  const { datasets, selected, setSelected, isLoading, error } = useDatasets();
  const canWrite = useCan("dataset:write");
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const upload = useMutation({
    mutationFn: api.uploadDataset,
    onSuccess: (dataset) => {
      setSelected(dataset.id);
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
    },
  });

  const remove = useMutation({
    mutationFn: (id) => api.deleteDataset(id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["datasets"] }),
  });

  const preview = useQuery({
    queryKey: ["preview", selected?.id],
    queryFn: () => api.preview(selected.id, 20),
    enabled: !!selected,
  });

  const onFiles = (files) => {
    const file = files?.[0];
    if (file) upload.mutate(file);
  };

  return (
    <>
      <PageHeader
        title="Datasets"
        subtitle="Upload a CSV once, then explore it in any section: EDA, AI Insights, Profile Report or the ML Pipeline. Original files are never modified."
      />

      {canWrite && (
        <Card>
          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              onFiles(e.dataTransfer.files);
            }}
            onClick={() => inputRef.current?.click()}
          >
            <input ref={inputRef} type="file" accept=".csv" hidden onChange={(e) => onFiles(e.target.files)} />
            {upload.isPending ? (
              <Loader text="Uploading..." />
            ) : (
              <>
                <strong>Drop a CSV file here</strong>
                <span className="muted">or click to browse</span>
              </>
            )}
          </div>
          <ErrorBox error={upload.error?.message} />
          {upload.isSuccess && (
            <div className="success-box">
              ✔ Uploaded <strong>{upload.data.name}</strong>.{" "}
              <button className="link" onClick={() => navigate("/eda")}>
                Open Automatic EDA →
              </button>
            </div>
          )}
        </Card>
      )}

      <Card title="Datasets in this workspace">
        <ErrorBox error={error?.message} />
        {isLoading ? (
          <Loader />
        ) : !datasets.length ? (
          <Empty>No datasets yet.{canWrite ? " Upload a CSV to begin." : ""}</Empty>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-2.5">
            {datasets.map((d) => (
              <button
                key={d.id}
                className={`tile text-left ${d.id === selected?.id ? "active" : ""}`}
                onClick={() => setSelected(d.id)}
              >
                <strong className="truncate">{d.name}</strong>
                <span className="muted text-xs">
                  {formatSize(d.size_bytes)}
                  {d.rows ? ` · ${d.rows.toLocaleString()} rows` : ""}
                  {d.columns ? ` · ${d.columns} cols` : ""}
                </span>
                <span className="muted text-xs">{new Date(d.created_at).toLocaleString()}</span>
              </button>
            ))}
          </div>
        )}
      </Card>

      {selected && (
        <Card
          title={`Preview: ${selected.name}`}
          subtitle="First 20 rows"
          actions={
            <div className="flex gap-2">
              <button className="button secondary" onClick={() => api.downloadDataset(selected.id, selected.name)}>
                Download CSV
              </button>
              {canWrite && (
                <button
                  className="button danger"
                  disabled={remove.isPending}
                  onClick={() => {
                    if (window.confirm(`Delete "${selected.name}" and all its pipeline outputs? This cannot be undone.`)) {
                      remove.mutate(selected.id);
                    }
                  }}
                >
                  Delete
                </button>
              )}
            </div>
          }
        >
          {preview.isLoading && <Loader />}
          <ErrorBox error={preview.error?.message || remove.error?.message} />
          {preview.data && <DataTable columns={preview.data.columns} rows={preview.data.rows} />}
        </Card>
      )}
    </>
  );
}
