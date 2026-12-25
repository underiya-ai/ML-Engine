import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api";

// Phase 7R: where each capable model trains (this server's CPU or the approver's own Kaggle GPU).
// Shared by every training editor whose gate sends a `remote` block.
export function useRemoteChoice(payload, models) {
  const remote = payload.remote || {};
  const capable = remote.capable || [];
  const [where, setWhere] = useState(payload.where || {});
  const [consent, setConsent] = useState(false);
  const connections = useQuery({ queryKey: ["connections"], queryFn: api.connections, enabled: capable.length > 0 });
  const kaggle = connections.data?.find((c) => c.provider === "kaggle");
  useEffect(() => {
    setWhere(payload.where || {});
    setConsent(false);
  }, [payload]);
  const onKaggle = [...models].filter((m) => where[m] === "kaggle");
  return {
    remote, capable, where, setWhere, consent, setConsent, kaggle, onKaggle,
    ready: !!(remote.workspace_enabled && kaggle?.connected),
    // Fields the gate expects in the approved plan
    plan: { where: Object.fromEntries(onKaggle.map((m) => [m, "kaggle"])), remote_consent: onKaggle.length > 0 && consent },
    summary: onKaggle.length ? ` · ${onKaggle.length} on Kaggle GPU` : "",
  };
}

export function RemoteHeader({ choice }) {
  return choice.capable.length > 0 ? <th>Run on</th> : null;
}

export function RemoteCell({ choice, model, models }) {
  if (!choice.capable.length) return null;
  const { where, setWhere, ready, remote } = choice;
  return (
    <td>
      {choice.capable.includes(model.algorithm) ? (
        <select
          className="min-w-32"
          aria-label={`Where to train ${model.label}`}
          value={where[model.algorithm] || "cpu"}
          disabled={!models.has(model.algorithm)}
          onChange={(e) => setWhere({ ...where, [model.algorithm]: e.target.value })}
        >
          {/* A model that only runs on a GPU (Phase 7e2 fine-tuning) has no CPU choice */}
          <option value="cpu" disabled={model.remote_only}>
            CPU{model.remote_only ? " (needs a GPU)" : ""}
          </option>
          <option value="kaggle" disabled={!ready}>
            Kaggle GPU{ready ? "" : " (off)"}
          </option>
        </select>
      ) : (
        <span className="text-ink-2 text-sm">CPU</span>
      )}
      {remote.suggested?.includes(model.algorithm) && where[model.algorithm] !== "kaggle" && !model.remote_only && (
        <div className="text-xs text-brand-700">GPU suggested: slow on CPU</div>
      )}
      {model.remote_only && !ready && <div className="text-xs text-ink-2">needs the free Kaggle GPU</div>}
    </td>
  );
}

export function RemoteNotes({ choice, what }) {
  const { remote, ready, onKaggle, consent, setConsent, kaggle } = choice;
  return (
    <>
      {choice.capable.length > 0 && !ready && (
        <p className="muted mt-2 text-sm">
          Free GPU:{" "}
          {!remote.workspace_enabled ? (
            "an admin can turn on Remote GPU under the workspace name."
          ) : (
            <>
              connect your own Kaggle account on the <Link className="link" to="/accounts">Free GPU</Link> page.
            </>
          )}
        </p>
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
