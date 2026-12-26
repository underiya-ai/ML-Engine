import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api";

// Where each capable model trains: this server, or away from it. The gate's `remote` block says
// where a model can go: the approver's Kaggle GPU (Phase 7R) or, for tabular models, the approver's
// own computer and Kaggle CPU (Phase 10). Shared by every training editor.
const KAGGLE_GPU = [{ value: "kaggle", label: "Kaggle GPU" }];

export function useRemoteChoice(payload, models) {
  const remote = payload.remote || {};
  const capable = remote.capable || [];
  const options = remote.options || KAGGLE_GPU;
  const hasLocal = options.some((o) => o.value === "local");
  const hasKaggle = options.some((o) => o.value === "kaggle");
  const [where, setWhere] = useState(payload.where || {});
  const [consent, setConsent] = useState(false);
  const connections = useQuery({ queryKey: ["connections"], queryFn: api.connections, enabled: capable.length > 0 && hasKaggle });
  const runners = useQuery({ queryKey: ["runners"], queryFn: api.runners, enabled: capable.length > 0 && hasLocal, refetchInterval: 15000 });
  const kaggle = connections.data?.find((c) => c.provider === "kaggle");
  useEffect(() => {
    setWhere(payload.where || {});
    setConsent(false);
  }, [payload]);
  const ready = {
    kaggle: !!(remote.workspace_enabled && kaggle?.connected),
    local: !!(remote.workspace_enabled && runners.data?.length),
  };
  const away = [...models].filter((m) => options.some((o) => o.value === where[m]));
  const onKaggle = away.filter((m) => where[m] === "kaggle");
  const counts = options
    .map((o) => [o.label, away.filter((m) => where[m] === o.value).length])
    .filter(([, n]) => n > 0)
    .map(([label, n]) => ` · ${n} on ${label}`)
    .join("");
  return {
    remote, capable, options, where, setWhere, consent, setConsent, kaggle, runners: runners.data || [], onKaggle, away,
    ready, cpuLabel: hasLocal ? "Server" : "CPU",
    // Fields the gate expects in the approved plan
    plan: { where: Object.fromEntries(away.map((m) => [m, where[m]])), remote_consent: onKaggle.length > 0 && consent },
    summary: counts,
  };
}

export function RemoteHeader({ choice }) {
  return choice.capable.length > 0 ? <th>Run on</th> : null;
}

export function RemoteCell({ choice, model, models }) {
  if (!choice.capable.length) return null;
  const { where, setWhere, ready, remote, options, cpuLabel } = choice;
  const key = model.algorithm;
  return (
    <td>
      {choice.capable.includes(key) ? (
        <select
          className="min-w-32"
          aria-label={`Where to train ${model.label}`}
          value={where[key] || "cpu"}
          disabled={!models.has(key)}
          onChange={(e) => setWhere({ ...where, [key]: e.target.value })}
        >
          {/* A model that only runs on a GPU (Phase 7e2 fine-tuning) has no CPU choice */}
          <option value="cpu" disabled={model.remote_only}>
            {cpuLabel}
            {model.remote_only ? " (needs a GPU)" : ""}
          </option>
          {options.map((o) => (
            <option key={o.value} value={o.value} disabled={!ready[o.value]}>
              {o.label}
              {ready[o.value] ? "" : " (off)"}
            </option>
          ))}
        </select>
      ) : (
        <span className="text-ink-2 text-sm">{cpuLabel}</span>
      )}
      {remote.suggested?.includes(key) && where[key] !== "kaggle" && !model.remote_only && (
        <div className="text-xs text-brand-700">GPU suggested: slow on CPU</div>
      )}
      {model.remote_only && !ready.kaggle && <div className="text-xs text-ink-2">needs the free Kaggle GPU</div>}
    </td>
  );
}

export function RemoteNotes({ choice, what }) {
  const { remote, ready, options, onKaggle, away, where, consent, setConsent, kaggle, runners } = choice;
  if (!choice.capable.length) return null;
  const hasLocal = options.some((o) => o.value === "local");
  const hasKaggle = options.some((o) => o.value === "kaggle");
  const onLocal = away.filter((m) => where[m] === "local");
  const online = runners.filter((r) => r.online);
  const kaggleLabel = options.find((o) => o.value === "kaggle")?.label || "Kaggle";
  return (
    <>
      {!remote.workspace_enabled && (
        <p className="muted mt-2 text-sm">
          Training away from this server is off for this workspace: an admin can turn on <strong>Remote GPU</strong> under the
          workspace name.
        </p>
      )}
      {remote.workspace_enabled && ((hasKaggle && !ready.kaggle) || (hasLocal && !ready.local)) && (
        <p className="muted mt-2 text-sm">
          {hasLocal && !ready.local && <>To use your own computer, add a runner on the <Link className="link" to="/compute">Compute</Link> page. </>}
          {hasKaggle && !ready.kaggle && (
            <>
              For {kaggleLabel}, connect your own Kaggle account on the <Link className="link" to="/compute">Compute</Link> page.
            </>
          )}
        </p>
      )}
      {onLocal.length > 0 && (
        <div className={online.length ? "info-box mt-3" : "callout warning mt-3"}>
          {online.length
            ? `Your computer (${online.map((r) => r.name).join(", ")}) will run the search of ${onLocal.length} model(s). Only the training rows go there.`
            : "None of your runners is online right now. Start it on your computer (run.cmd run) before approving; the training waits up to 10 minutes for it."}
          {remote.note && <span className="text-ink-2"> {remote.note}</span>}
        </div>
      )}
      {onKaggle.length > 0 && (
        <label className="consent-box">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          <span>
            Upload the training part of {what} to a <strong>private</strong> dataset in my Kaggle account ({kaggle?.username}) and train there.{" "}
            <span className="text-ink-2">{remote.note}</span>
          </span>
        </label>
      )}
    </>
  );
}
