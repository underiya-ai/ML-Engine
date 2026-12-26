import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api";
import { Badge, Card, Empty, ErrorBox, Level, Loader, PageHeader, Stat, Tabs, fmt } from "../components/ui";
import { Meter, bytes } from "../components/usage";

const STATUS_TONE = { pending: "amber", approved: "aqua", rejected: "neutral" };

function Accounts() {
  const queryClient = useQueryClient();
  const [status, setStatus] = useState("pending");
  const accounts = useQuery({ queryKey: ["admin-accounts", status], queryFn: () => api.adminAccounts(status || null) });
  const decide = useMutation({
    mutationFn: ({ id, approve }) => (approve ? api.approveAccount(id) : api.rejectAccount(id)),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["admin-accounts"] }),
  });
  const filters = [
    { id: "pending", label: "Waiting" },
    { id: "approved", label: "Approved" },
    { id: "rejected", label: "Rejected" },
    { id: "", label: "All" },
  ];
  return (
    <Card
      title="Accounts"
      subtitle="New sign-ups wait here until you approve them. They get an email either way."
      actions={
        <div className="flex gap-1">
          {filters.map((f) => (
            <button key={f.id} className={`button ${status === f.id ? "" : "secondary"} py-1 text-xs`} onClick={() => setStatus(f.id)}>
              {f.label}
            </button>
          ))}
        </div>
      }
    >
      {decide.error && <ErrorBox error={decide.error.message} />}
      {accounts.isLoading ? (
        <Loader />
      ) : accounts.error ? (
        <ErrorBox error={accounts.error.message} />
      ) : !accounts.data.length ? (
        <Empty>{status === "pending" ? "Nobody is waiting." : "No accounts here."}</Empty>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Name</th><th>Email</th><th>Status</th><th>Signed up</th><th>Last login</th><th /></tr>
            </thead>
            <tbody>
              {accounts.data.map((a) => (
                <tr key={a.id}>
                  <td>
                    {a.full_name} {a.is_platform_admin && <Badge tone="violet">platform admin</Badge>}
                  </td>
                  <td>{a.email}</td>
                  <td><Badge tone={STATUS_TONE[a.approval_status]}>{a.approval_status}</Badge></td>
                  <td>{new Date(a.created_at).toLocaleString()}</td>
                  <td>{a.last_login_at ? new Date(a.last_login_at).toLocaleString() : "never"}</td>
                  <td className="whitespace-nowrap">
                    {a.approval_status !== "approved" && (
                      <button className="link mr-3" disabled={decide.isPending} onClick={() => decide.mutate({ id: a.id, approve: true })}>
                        Approve
                      </button>
                    )}
                    {a.approval_status !== "rejected" && !a.is_platform_admin && (
                      <button
                        className="link"
                        disabled={decide.isPending}
                        onClick={() => window.confirm(`Reject ${a.email}? They are logged out and cannot log in.`) && decide.mutate({ id: a.id, approve: false })}
                      >
                        Reject
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

function ago(iso) {
  if (!iso) return "—";
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 90) return `${Math.round(seconds)} s ago`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 172800) return `${Math.round(seconds / 3600)} h ago`;
  return `${Math.round(seconds / 86400)} days ago`;
}

function backupLevel(backup) {
  if (!backup.configured) return ["warning", "No nightly backup is set up (install.ps1 -BackupDir)."];
  if (backup.status === "never") return ["warning", "The backup task has not run yet."];
  if (backup.status === "unreadable") return ["warning", `The backup status file could not be read (${backup.error}). Check that the API service account can read the backup folder.`];
  if (backup.status !== "ok") return ["critical", `The last backup failed${backup.error ? `: ${backup.error}` : ""}.`];
  const hours = (Date.now() - new Date(backup.finished_at).getTime()) / 3600000;
  if (hours > 36) return ["warning", `The last good backup is ${Math.round(hours)} hours old.`];
  return ["good", `Last backup ${ago(backup.finished_at)} (${fmt(backup.dump_mb)} MB database, kept ${backup.keep_days} days).`];
}

function System() {
  const status = useQuery({ queryKey: ["admin-system"], queryFn: api.systemStatus, refetchInterval: 15000 });
  if (status.isLoading) return <Loader />;
  if (status.error) return <ErrorBox error={status.error.message} />;
  const s = status.data;
  const alive = s.workers.filter((w) => w.alive);
  const queued = s.queue.filter((q) => q.status === "queued").reduce((n, q) => n + q.count, 0);
  const running = s.queue.filter((q) => q.status === "running").reduce((n, q) => n + q.count, 0);
  const [backupLvl, backupText] = backupLevel(s.backup);
  const diskLow = s.disk.free_share !== null && s.disk.free_share < 0.1;
  return (
    <div className="flex flex-col gap-5">
      <div className="stat-grid">
        <Stat label="Workers alive" value={`${alive.length} / ${s.workers.length}`} note={alive.length ? "taking jobs" : "no worker is running"} />
        <Stat label="Jobs running" value={running} note={`${queued} waiting`} />
        <Stat label="Failed jobs (24 h)" value={s.failed_jobs_24h} />
        <Stat label="Free disk" value={bytes(s.disk.free_bytes)} note={`of ${bytes(s.disk.total_bytes)}`} />
        <Stat label="Database" value={bytes(s.database_bytes)} />
        <Stat label="Accounts waiting" value={s.accounts.pending || 0} note={`${s.accounts.approved || 0} approved`} />
      </div>
      <Card title="Health">
        <ul className="flex flex-col gap-2 text-sm">
          <li><Level level={alive.length ? "good" : "critical"} /> {alive.length ? `${alive.length} worker(s) sent a heartbeat in the last 45 s.` : "No worker is alive: runs and big analyses will not start. Start the MLEngine-Worker service."}</li>
          <li><Level level={diskLow ? "critical" : "good"} /> {diskLow ? `Less than 10% disk left on ${s.disk.path}.` : `Disk space is fine on ${s.disk.path}.`}</li>
          <li><Level level={backupLvl} /> {backupText}</li>
          <li><Level level={s.settings.signup_mode === "open" && s.settings.environment === "production" ? "warning" : "info"} /> Sign-up: {s.settings.signup_mode}. Virus scan: {s.settings.malware_scan}.</li>
        </ul>
      </Card>
      <Card title="Workers">
        {!s.workers.length ? (
          <Empty>No worker has started yet.</Empty>
        ) : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Worker</th><th>Takes</th><th>Status</th><th>Started</th><th>Last heartbeat</th><th>Job</th></tr></thead>
              <tbody>
                {s.workers.map((w) => (
                  <tr key={w.worker_id}>
                    <td className="font-mono text-xs">{w.worker_id}</td>
                    <td>{w.queue === "remote" ? "remote GPU runs" : w.queue === "default" ? "CPU work" : "all jobs"}</td>
                    <td><Level level={w.alive ? "good" : "critical"} /></td>
                    <td>{ago(w.started_at)}</td>
                    <td>{ago(w.seen_at)}</td>
                    <td>{w.job_id ? <span className="font-mono text-xs">{w.job_id.slice(0, 8)}</span> : "idle"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      <Card title="Organizations" subtitle="What each organization uses, next to its limits.">
        <div className="flex flex-col gap-5">
          {s.organizations.map((o) => (
            <div key={o.id} className="flex flex-col gap-2">
              <strong className="text-sm">{o.name}</strong>
              <div className="grid gap-4 md:grid-cols-3">
                <Meter label="Storage" used={o.storage.used_bytes} limit={o.storage.limit_bytes} format={bytes} />
                <Meter label="Runs (24 h)" used={o.runs_today.used} limit={o.runs_today.limit} />
                <Meter label="Running now" used={o.jobs.running} limit={o.jobs.limit} note={o.jobs.queued ? `${o.jobs.queued} waiting` : null} />
              </div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

export default function Admin() {
  const [tab, setTab] = useState("accounts");
  return (
    <>
      <PageHeader title="Platform admin" subtitle="Approve new accounts and keep an eye on the server." />
      <Tabs tabs={[{ id: "accounts", label: "Accounts" }, { id: "system", label: "System" }]} active={tab} onChange={setTab} />
      {tab === "accounts" ? <Accounts /> : <System />}
    </>
  );
}
