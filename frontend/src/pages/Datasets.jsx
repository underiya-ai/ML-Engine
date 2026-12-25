import { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { useCan, useDatasets, useVersions } from "../hooks";
import { Badge, Card, DataTable, Empty, ErrorBox, Loader, PageHeader } from "../components/ui";
import { Icon } from "../components/icons";

const formatSize = (bytes) =>
  bytes > 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${(bytes / 1024).toFixed(1)} KB`;

export default function Datasets() {
  const { datasets, selected, setSelected, isLoading, error } = useDatasets();
  const { versions, number: version, setVersion } = useVersions(selected);
  const canWrite = useCan("dataset:write");
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [confirming, setConfirming] = useState(null); // id of the dataset whose delete is being confirmed

  const upload = useMutation({
    mutationFn: api.uploadDataset,
    onSuccess: async (dataset) => {
      // the new dataset becomes the active one in every section
      await queryClient.invalidateQueries({ queryKey: ["datasets"] });
      setSelected(dataset.id);
    },
  });

  const remove = useMutation({
    mutationFn: (id) => api.deleteDataset(id),
    onSuccess: () => {
      setConfirming(null);
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
    },
  });

  const preview = useQuery({
    queryKey: ["preview", selected?.id, version],
    queryFn: () => api.versionPreview(selected.id, version, 20),
    enabled: !!selected && !!version,
  });

  const onFiles = (files) => {
    const file = files?.[0];
    if (file) upload.mutate(file);
  };

  return (
    <>
      <PageHeader
        title="Datasets"
        subtitle="Start here: upload a CSV file or a ZIP of images. Then explore it in any section on the left. Your original file is never changed."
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
            <input ref={inputRef} type="file" accept=".csv,.zip" hidden onChange={(e) => onFiles(e.target.files)} />
            {upload.isPending ? (
              <Loader text="Uploading..." />
            ) : (
              <>
                <strong>Drop a CSV file, or a ZIP of images, here</strong>
                <span className="muted">or click to browse · CSV up to 500 MB · images: a ZIP up to 2 GB with one folder per class (cats/1.jpg), train/val/test folders or a labels CSV</span>
              </>
            )}
          </div>
          <ErrorBox error={upload.error?.message} />
          {upload.isSuccess && (
            <div className="success-box">
              ✔ Uploaded <strong>{upload.data.name}</strong> as v1{upload.data.version.encoding ? ` (encoding ${upload.data.version.encoding})` : ` (${upload.data.rows} images)`}.{" "}
              <button className="link" onClick={() => navigate("/eda")}>
                Open Automatic EDA →
              </button>
            </div>
          )}
          {upload.data?.duplicate_of && (
            <div className="info-box">
              ℹ This file is identical (same SHA-256) to{" "}
              <strong>
                {datasets.find((d) => d.id === upload.data.duplicate_of.dataset_id)?.name ?? "another dataset"} v
                {upload.data.duplicate_of.version}
              </strong>{" "}
              in this workspace. It was still uploaded; delete one if you do not need both.
            </div>
          )}
        </Card>
      )}

      <Card title="Datasets in this workspace">
        <ErrorBox error={error?.message || remove.error?.message} />
        {isLoading ? (
          <Loader />
        ) : !datasets.length ? (
          <Empty>No datasets yet.{canWrite ? " Upload a CSV to begin." : ""}</Empty>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-2.5">
            {datasets.map((d) =>
              confirming === d.id ? (
                <div key={d.id} className="tile tile-danger">
                  <strong className="truncate">Delete {d.name}?</strong>
                  <span className="text-xs text-ink-2">
                    All {d.latest_version} version{d.latest_version > 1 ? "s" : ""}, saved analyses and pipeline runs
                    of this dataset are removed. This cannot be undone.
                  </span>
                  <span className="mt-1.5 flex gap-2">
                    <button className="button danger-solid" disabled={remove.isPending} onClick={() => remove.mutate(d.id)}>
                      {remove.isPending ? "Deleting…" : "Delete"}
                    </button>
                    <button className="button secondary" disabled={remove.isPending} onClick={() => { remove.reset(); setConfirming(null); }}>
                      Cancel
                    </button>
                  </span>
                </div>
              ) : (
                <div
                  key={d.id}
                  role="button"
                  tabIndex={0}
                  className={`tile relative pr-11 text-left ${d.id === selected?.id ? "active" : ""}`}
                  onClick={() => setSelected(d.id)}
                  onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && setSelected(d.id)}
                >
                  <strong className="truncate">{d.name}</strong>
                  <span className="muted text-xs">
                    {d.latest_version > 1 ? `${d.latest_version} versions · ` : ""}
                    {formatSize(d.size_bytes)}
                    {d.rows ? ` · ${d.rows.toLocaleString()} rows` : ""}
                    {d.columns ? ` · ${d.columns} cols` : ""}
                  </span>
                  <span className="muted text-xs">{new Date(d.created_at).toLocaleString()}</span>
                  {canWrite && (
                    <button
                      className="tile-delete"
                      title={`Delete ${d.name}`}
                      aria-label={`Delete ${d.name}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        remove.reset();
                        setConfirming(d.id);
                      }}
                    >
                      <Icon name="trash" size={16} />
                    </button>
                  )}
                </div>
              ),
            )}
          </div>
        )}
      </Card>

      {selected && versions.length > 0 && (
        <Versions dataset={selected} versions={versions} active={version} onUse={setVersion} />
      )}

      {selected && (
        <Card
          title={`Preview: ${selected.name} (v${version ?? "?"})`}
          subtitle="First 20 rows"
          actions={
            <div className="flex gap-2">
              {canWrite && (
                <button
                  className="button danger"
                  disabled={remove.isPending}
                  onClick={() => {
                    remove.reset();
                    setConfirming(selected.id);
                    window.scrollTo({ top: 0, behavior: "smooth" });
                  }}
                >
                  Delete
                </button>
              )}
            </div>
          }
        >
          {preview.isLoading && <Loader />}
          <ErrorBox error={preview.error?.message} />
          {preview.data && <DataTable columns={preview.data.columns} rows={preview.data.rows} />}
        </Card>
      )}
    </>
  );
}

const SOURCE_TONE = { upload: "blue", workflow: "violet" };

function Versions({ dataset, versions, active, onUse }) {
  const [a, setA] = useState(1);
  const [b, setB] = useState(dataset.latest_version);
  const compare = useMutation({ mutationFn: () => api.compareVersions(dataset.id, a, b) });
  const stem = dataset.name.replace(/\.[^.]+$/, "");
  const byId = Object.fromEntries(versions.map((v) => [v.id, v]));

  return (
    <Card
      title={`Versions of ${dataset.name}`}
      subtitle="Every version is an immutable snapshot. v1 is your original file; pipeline stages add new versions."
    >
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Version</th>
              <th>Made from</th>
              <th>Source</th>
              <th>Rows × cols</th>
              <th>Size</th>
              <th>Created</th>
              <th>Download</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {[...versions].reverse().map((v) => (
              <tr key={v.id} className={v.version === active ? "row-selected" : ""}>
                <td>
                  <strong>v{v.version}</strong> · {v.label}
                </td>
                <td>{v.parent_version_id ? `v${byId[v.parent_version_id]?.version ?? "?"}` : "—"}</td>
                <td>
                  <Badge tone={SOURCE_TONE[v.source]}>{v.source}</Badge> <span className="muted">{v.format}</span>
                </td>
                <td>
                  {v.rows === null ? "?" : v.rows.toLocaleString()} × {v.columns ?? "?"}
                </td>
                <td>{formatSize(v.size_bytes)}</td>
                <td className="muted">{new Date(v.created_at).toLocaleString()}</td>
                <td className="whitespace-nowrap">
                  {["csv", "parquet"].map((format) => (
                    <button
                      key={format}
                      className="link mr-2"
                      onClick={() =>
                        api.downloadVersion(dataset.id, v.version, format, `${stem}_v${v.version}_${v.label}.${format}`)
                      }
                    >
                      {format.toUpperCase()}
                    </button>
                  ))}
                </td>
                <td>
                  {v.version === active ? (
                    <span className="muted text-xs">in use</span>
                  ) : (
                    <button className="link" onClick={() => onUse(v.version)}>
                      Use
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {versions.length > 1 && (
        <div className="mt-4 flex flex-wrap items-end gap-2">
          {[["Compare", a, setA], ["with", b, setB]].map(([label, value, set]) => (
            <label key={label} className="field inline">
              <span>{label}</span>
              <select value={value} onChange={(e) => set(Number(e.target.value))}>
                {versions.map((v) => (
                  <option key={v.version} value={v.version}>
                    v{v.version} · {v.label}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <button className="button secondary" disabled={a === b || compare.isPending} onClick={() => compare.mutate()}>
            Compare
          </button>
        </div>
      )}
      <ErrorBox error={compare.error?.message} />
      {compare.data && <VersionDiff diff={compare.data} />}
    </Card>
  );
}

function VersionDiff({ diff }) {
  const rows = diff.rows.change;
  return (
    <div className="mt-3 grid gap-1 text-sm">
      {diff.same_content && <div className="info-box">ℹ v{diff.a} and v{diff.b} have identical content.</div>}
      <p>
        <strong>Rows:</strong> {diff.rows.a ?? "?"} → {diff.rows.b ?? "?"}
        {rows !== null && rows !== 0 ? ` (${rows > 0 ? "+" : ""}${rows})` : ""} · <strong>Columns:</strong>{" "}
        {diff.columns.a} → {diff.columns.b}
      </p>
      <p>
        <strong>Added columns:</strong> {diff.added_columns.length ? diff.added_columns.join(", ") : "none"}
      </p>
      <p>
        <strong>Removed columns:</strong> {diff.removed_columns.length ? diff.removed_columns.join(", ") : "none"}
      </p>
      <p>
        <strong>Type changes:</strong>{" "}
        {diff.type_changes.length
          ? diff.type_changes.map((t) => `${t.column} (${t.from} → ${t.to})`).join(", ")
          : "none"}
      </p>
    </div>
  );
}
