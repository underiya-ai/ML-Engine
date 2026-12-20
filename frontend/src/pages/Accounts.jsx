import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api";
import { useCan } from "../hooks";
import { Badge, Card, ErrorBox, Loader, PageHeader, Stat } from "../components/ui";

// Phase 7R: the user's own Kaggle account, for free GPU training. The token goes to our server
// once (checked with Kaggle, stored encrypted) and is never shown again.
export default function Accounts() {
  const queryClient = useQueryClient();
  const canConnect = useCan("workflow:approve");
  const list = useQuery({ queryKey: ["connections"], queryFn: api.connections });
  const kaggle = list.data?.find((c) => c.provider === "kaggle");
  const refresh = (data) => {
    queryClient.setQueryData(["connections"], (old) => (old || []).map((c) => (c.provider === "kaggle" ? data || { ...c, connected: false } : c)));
    queryClient.invalidateQueries({ queryKey: ["connections"] });
  };
  const check = useMutation({ mutationFn: api.checkKaggle, onSuccess: refresh });
  const disconnect = useMutation({ mutationFn: api.disconnectKaggle, onSuccess: () => refresh(null) });

  return (
    <>
      <PageHeader
        title="Connected accounts"
        subtitle="Train big models on a free GPU with your own Kaggle account. Your token stays on this server, encrypted, and is never shown again."
      />
      {list.isLoading && <Loader />}
      <ErrorBox error={list.error?.message} />
      {kaggle && (
        <Card
          title="Kaggle GPU"
          subtitle="Free NVIDIA T4 GPU time from Kaggle (about 30 hours a week). Each person connects their own account."
          actions={kaggle.connected ? <Badge tone="aqua">✔ Connected</Badge> : <Badge>Not connected</Badge>}
        >
          {kaggle.connected ? (
            <>
              <div className="grid gap-3 sm:grid-cols-3">
                <Stat label="Kaggle user" value={kaggle.username} note={kaggle.token_kind === "legacy_key" ? "legacy key" : "API token"} />
                <Stat
                  label="GPU hours left"
                  value={kaggle.gpu_hours_left != null ? `${kaggle.gpu_hours_left.toFixed(1)} h` : "-"}
                  note={kaggle.gpu_hours_allowed != null ? `of ${kaggle.gpu_hours_allowed} h this week` : "press Check to read it"}
                />
                <Stat label="Last checked" value={kaggle.verified_at ? new Date(kaggle.verified_at).toLocaleString() : "-"} />
              </div>
              {kaggle.last_error && <ErrorBox error={kaggle.last_error} />}
              <div className="mt-4 flex flex-wrap gap-2">
                <button className="button secondary" onClick={() => check.mutate()} disabled={check.isPending}>
                  {check.isPending ? "Checking..." : "Check again"}
                </button>
                <button
                  className="button danger"
                  onClick={() => window.confirm("Disconnect your Kaggle account? Runs that have not started yet will not be able to use it.") && disconnect.mutate()}
                  disabled={disconnect.isPending}
                >
                  Disconnect
                </button>
              </div>
              <ErrorBox error={check.error?.message || disconnect.error?.message} />
            </>
          ) : canConnect ? (
            <ConnectForm onDone={refresh} />
          ) : (
            <p className="muted">Viewers cannot run training, so there is nothing to connect.</p>
          )}
        </Card>
      )}
      <Card title="How it works">
        <ol className="steps-list">
          <li>An admin turns on <strong>Remote GPU</strong> for the workspace (under the workspace name in the sidebar).</li>
          <li>On the training step of a graph pipeline, choose <strong>Kaggle GPU</strong> for a neural network and tick the consent box.</li>
          <li>Only the training part of the data goes to a <strong>private</strong> Kaggle dataset; node names become row numbers. The test data never leaves this server.</li>
          <li>Kaggle trains on its GPU; the model comes back and is <strong>scored here</strong>, on data Kaggle never saw. Then the dataset and the notebook are deleted from your account.</li>
        </ol>
      </Card>
    </>
  );
}

function ConnectForm({ onDone }) {
  const [legacy, setLegacy] = useState(false);
  const [token, setToken] = useState("");
  const [username, setUsername] = useState("");
  const connect = useMutation({
    mutationFn: () => api.connectKaggle(legacy ? { username: username.trim(), key: token.trim() } : { token: token.trim() }),
    onSuccess: (data) => {
      setToken("");
      onDone(data);
    },
  });
  return (
    <form
      className="flex flex-col gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        connect.mutate();
      }}
    >
      <ol className="steps-list">
        <li>
          Open{" "}
          <a className="link" href="https://www.kaggle.com/settings" target="_blank" rel="noreferrer">
            kaggle.com → Settings
          </a>{" "}
          and verify your phone number (Kaggle gives GPU time only to verified accounts).
        </li>
        <li>Under <strong>API</strong>, create a new token and paste it below.</li>
      </ol>
      {legacy && (
        <label className="field">
          <span>Kaggle username</span>
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="off" required />
        </label>
      )}
      <label className="field">
        <span>{legacy ? "Key (from kaggle.json)" : "API token"}</span>
        <input type="password" value={token} onChange={(e) => setToken(e.target.value)} autoComplete="off" placeholder={legacy ? "" : "KGAT_..."} required />
      </label>
      <div className="flex flex-wrap items-center gap-3">
        <button className="button" type="submit" disabled={connect.isPending || !token.trim()}>
          {connect.isPending ? "Checking with Kaggle..." : "Connect"}
        </button>
        <button type="button" className="link text-sm" onClick={() => setLegacy(!legacy)}>
          {legacy ? "I have a new API token" : "I have an older kaggle.json key"}
        </button>
      </div>
      <ErrorBox error={connect.error?.message} />
    </form>
  );
}
