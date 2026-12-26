import { fmt } from "./ui";

const GB = 1024 ** 3;
const MB = 1024 ** 2;

export function bytes(n) {
  if (n === null || n === undefined) return "—";
  if (n >= GB) return `${fmt(n / GB, 2)} GB`;
  if (n >= MB) return `${fmt(n / MB, 1)} MB`;
  return `${fmt(Math.round(n / 1024))} KB`;
}

// One limit: a labelled bar with the numbers next to it (never color alone)
export function Meter({ label, used, limit, format = fmt, note }) {
  const share = limit ? Math.min(1, used / limit) : 0;
  const level = !limit ? "none" : share >= 0.9 ? "high" : share >= 0.7 ? "mid" : "low";
  return (
    <div className="meter">
      <div className="flex items-baseline justify-between gap-2 text-sm">
        <span className="font-medium text-ink">{label}</span>
        <span className="text-ink-2">
          {format(used)} {limit ? `of ${format(limit)}` : "(no limit)"}
          {level === "high" && <strong className="ml-1 text-ink">· almost full</strong>}
        </span>
      </div>
      <div className="meter-track" role="progressbar" aria-label={label} aria-valuemin={0}
           aria-valuemax={limit || 0} aria-valuenow={used}>
        <div className={`meter-fill meter-${level}`} style={{ width: `${Math.round(share * 100)}%` }} />
      </div>
      {note && <p className="muted m-0 text-xs">{note}</p>}
    </div>
  );
}

export function UsageMeters({ usage }) {
  if (!usage) return null;
  const { storage, runs_today: runs, jobs, api_key_limits: api } = usage;
  return (
    <div className="flex flex-col gap-4">
      <Meter label="Storage" used={storage.used_bytes} limit={storage.limit_bytes} format={bytes}
             note="Uploaded files, new dataset versions and saved models." />
      <Meter label="Runs in the last 24 hours" used={runs.used} limit={runs.limit} />
      <Meter label="Trainings running now" used={jobs.running} limit={jobs.limit}
             note={jobs.queued ? `${jobs.queued} more waiting their turn.` : "Others wait in line until one finishes."} />
      <p className="muted m-0 text-xs">
        API keys: up to {fmt(api.per_minute) || "any"} calls a minute and {fmt(api.per_day) || "any"} a day per key.
        {" "}{fmt(usage.predictions_today)} predictions in the last 24 hours.
      </p>
    </div>
  );
}
