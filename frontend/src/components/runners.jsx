import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api";
import { CopyButton } from "./modelApi";
import { Badge, Card, Empty, ErrorBox, Loader } from "./ui";

const ago = (t) => {
  if (!t) return "never";
  const s = Math.max(0, Math.round((Date.now() - new Date(t).getTime()) / 1000));
  if (s < 60) return `${s} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  return new Date(t).toLocaleString();
};

// Phase 10: the user's own computers that run hyperparameter searches ("Run on: My computer").
export function RunnersCard({ canAdd }) {
  const queryClient = useQueryClient();
  const list = useQuery({ queryKey: ["runners"], queryFn: api.runners, refetchInterval: 10000 });
  const [name, setName] = useState("");
  const [created, setCreated] = useState(null);
  const refresh = () => queryClient.invalidateQueries({ queryKey: ["runners"] });
  const add = useMutation({
    mutationFn: () => api.createRunner(name.trim()),
    onSuccess: (data) => {
      setCreated(data);
      setName("");
      refresh();
    },
  });
  const remove = useMutation({ mutationFn: api.deleteRunner, onSuccess: refresh });
  const download = useMutation({ mutationFn: api.downloadRunner });
  const runners = list.data || [];

  return (
    <Card
      title="Your computer"
      subtitle="Run the heavy part of tabular training (the hyperparameter search) on your own computer. Only the training rows go there; the final model is fitted and scored on this server."
      actions={
        runners.some((r) => r.online) ? <Badge tone="aqua">● Online</Badge> : runners.length ? <Badge>Offline</Badge> : null
      }
    >
      {list.isLoading && <Loader />}
      <ErrorBox error={list.error?.message} />
      {runners.length > 0 ? (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Status</th>
                <th>Computer</th>
                <th>Last seen</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {runners.map((r) => (
                <tr key={r.id}>
                  <td>
                    <strong>{r.name}</strong>
                    <div className="muted text-xs">{r.token_prefix}…</div>
                  </td>
                  <td>{r.online ? <Badge tone="aqua">● online</Badge> : <Badge>offline</Badge>}</td>
                  <td className="muted text-sm">
                    {r.info?.cpus ? `${r.info.cpus} CPU threads` : "-"}
                    {r.info?.python ? ` · Python ${r.info.python}` : ""}
                  </td>
                  <td className="muted text-sm">{ago(r.last_seen_at)}</td>
                  <td>
                    <button
                      className="link text-sm text-critical"
                      onClick={() => window.confirm(`Remove the runner "${r.name}"? Its token stops working at once.`) && remove.mutate(r.id)}
                      disabled={remove.isPending}
                    >
                      Remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        !list.isLoading && <Empty>No runner yet. Add one below, then start it on your computer.</Empty>
      )}

      {created && (
        <div className="callout warning mt-4">
          <div className="flex items-center justify-between gap-2">
            <strong>Runner token for “{created.runner.name}”: copy it now, it is not shown again.</strong>
            <CopyButton text={created.token} label="Copy token" />
          </div>
          <pre className="log-box mt-2 select-all">{created.token}</pre>
          <p className="muted m-0 text-xs">Paste it when <code>run.cmd connect</code> asks. It is saved encrypted on your computer only.</p>
        </div>
      )}

      {canAdd && (
        <>
          <h3>Set up a computer</h3>
          <ol className="steps-list">
            <li>
              <button className="link" onClick={() => download.mutate()} disabled={download.isPending}>
                {download.isPending ? "Preparing the download..." : "Download the runner (ZIP)"}
              </button>{" "}
              and unzip it. It needs Python 3.12 on that computer.
            </li>
            <li>
              In the unzipped folder, in PowerShell: <code>powershell -ExecutionPolicy Bypass -File .\setup.ps1</code>
            </li>
            <li>Add the runner here and copy its token:</li>
          </ol>
          <form
            className="flex flex-wrap items-end gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              add.mutate();
            }}
          >
            <label className="field inline">
              <span>Computer name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Home laptop" maxLength={80} />
            </label>
            <button className="button" type="submit" disabled={add.isPending || !name.trim()}>
              {add.isPending ? "Adding..." : "Add runner"}
            </button>
          </form>
          <ol className="steps-list" start={4}>
            <li>
              <code>.\run.cmd connect</code> (paste the token), then <code>.\run.cmd run</code> and keep the window open.
            </li>
            <li>
              On a training approval, choose <strong>Run on: My computer</strong> for a model.
            </li>
          </ol>
          <ErrorBox error={add.error?.message || remove.error?.message || download.error?.message} />
        </>
      )}
    </Card>
  );
}
