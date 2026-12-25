import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api";
import { useCan } from "../hooks";
import { Badge, Tabs } from "./ui";

// Which endpoint a model takes, from its card: JSON rows, a forecast horizon, or image files
export function inputKind(card) {
  if (card?.problem_type === "forecasting") return "forecast";
  if ((card?.input_schema || []).some((col) => col.kind === "image")) return "image";
  return "records";
}

// JSON value -> Python literal (null/true/false become None/True/False)
function pythonLiteral(value, indent = 8) {
  const pad = " ".repeat(indent);
  if (value === null || value === undefined) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "None";
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map((v) => pythonLiteral(v, indent)).join(", ")}]`;
  const items = Object.entries(value).map(([k, v]) => `${pad}    ${JSON.stringify(k)}: ${pythonLiteral(v, indent + 4)},`);
  return `{\n${items.join("\n")}\n${pad}}`;
}

export function buildSnippets({ url, kind, example, horizon, apiKey }) {
  const key = apiKey || "<your key>";
  if (kind === "image") {
    return {
      curl: `curl -X POST "${url}" \\\n  -H "X-API-Key: ${key}" \\\n  -F "files=@photo1.jpg" -F "files=@photo2.png"`,
      python: `import requests

with open("photo1.jpg", "rb") as photo:
    response = requests.post(
        "${url}",
        headers={"X-API-Key": "${key}"},
        files=[("files", photo)],
        timeout=60,
    )
response.raise_for_status()
print(response.json()["predictions"])`,
      javascript: `// file: a File from <input type="file">, or a Blob
const form = new FormData();
form.append("files", file);

const response = await fetch("${url}", {
  method: "POST",
  headers: { "X-API-Key": "${key}" },
  body: form,
});
const data = await response.json();
console.log(data.predictions);`,
    };
  }
  const body = kind === "forecast" ? { horizon: horizon || 7 } : { records: [example || {}] };
  const pyBody = kind === "forecast" ? `{"horizon": ${horizon || 7}}` : `{"records": [${pythonLiteral(example || {})}]}`;
  const result = kind === "forecast" ? "" : '["predictions"]';
  return {
    curl: `curl -X POST "${url}" \\\n  -H "X-API-Key: ${key}" -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(body)}'`,
    python: `import requests

response = requests.post(
    "${url}",
    headers={"X-API-Key": "${key}"},
    json=${pyBody},
    timeout=30,
)
response.raise_for_status()
print(response.json()${result})`,
    javascript: `const response = await fetch("${url}", {
  method: "POST",
  headers: { "X-API-Key": "${key}", "Content-Type": "application/json" },
  body: JSON.stringify(${JSON.stringify(body, null, 2).replace(/\n/g, "\n  ")}),
});
const data = await response.json();
console.log(data${kind === "forecast" ? "" : ".predictions"});`,
  };
}

export function CopyButton({ text, label = "Copy" }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="button secondary py-1 text-xs"
      onClick={() => {
        navigator.clipboard?.writeText(text).then(() => {
          setDone(true);
          setTimeout(() => setDone(false), 1500);
        });
      }}
    >
      {done ? "Copied" : label}
    </button>
  );
}

const SNIPPET_TABS = [
  { id: "curl", label: "curl" },
  { id: "python", label: "Python" },
  { id: "javascript", label: "JavaScript" },
];

export function ApiSnippets(props) {
  const [tab, setTab] = useState("python");
  const snippets = buildSnippets(props);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-2">
        <Tabs tabs={SNIPPET_TABS} active={tab} onChange={setTab} />
        <CopyButton text={snippets[tab]} />
      </div>
      <pre className="log-box whitespace-pre-wrap">{snippets[tab]}</pre>
    </div>
  );
}

function Modal({ title, onClose, children }) {
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-slate-900/40 p-4 sm:p-10"
         role="dialog" aria-modal="true" aria-label={title} onClick={onClose}>
      <div className="w-full max-w-2xl rounded-2xl bg-white p-6 shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-start justify-between gap-4">
          <h2 className="m-0 text-lg">{title}</h2>
          <button type="button" className="link text-xl leading-none" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

function ApiReady({ result }) {
  const url = window.location.origin + result.endpoint;
  return (
    <div className="flex flex-col gap-4 text-sm">
      <p className="m-0">
        <Badge tone="aqua">ready</Badge> <strong>{result.model.name}</strong> version {result.version} is now the production
        version{result.reused_registration ? " (it was already registered)" : ""}.
      </p>
      <div className="callout warning">
        <div className="flex items-center justify-between gap-2">
          <strong>Your API key: copy it now, it is not shown again.</strong>
          <CopyButton text={result.key.key} label="Copy key" />
        </div>
        <pre className="log-box mt-2 select-all">{result.key.key}</pre>
        <p className="muted m-0 text-xs">
          This key can call <strong>{result.model.name}</strong> only. Revoke it any time under Models → API keys.
          {result.key.expires_at && ` It expires on ${new Date(result.key.expires_at).toLocaleDateString()}.`}
        </p>
      </div>
      <div>
        <h3 className="mt-0">Endpoint</h3>
        <div className="flex items-center gap-2">
          <pre className="log-box m-0 flex-1 select-all">POST {url}</pre>
          <CopyButton text={url} />
        </div>
        <p className="muted mt-1 text-xs">
          It always uses the production version: promote a better model later and callers get it without any change.
        </p>
      </div>
      <div>
        <h3 className="mt-0">Call it from your code</h3>
        <ApiSnippets url={url} kind={result.input_kind} example={result.example_record}
                     horizon={result.forecast_horizon} apiKey={result.key.key} />
      </div>
      <Link className="link" to={`/models?model=${result.model.id}`}>
        Open the model page (test it, usage, model card) →
      </Link>
    </div>
  );
}

// Registry names allow letters, digits, spaces, dot, dash and underscore
const cleanName = (text) => text.replace(/[^\w .-]+/g, " ").replace(/\s+/g, " ").trim().slice(0, 120);

// Leaderboard: register this model, make it the production version and create a key for it, in one go
export function UseAsApiButton({ runId, algorithm, label }) {
  const canKeys = useCan("apikey:manage");
  const queryClient = useQueryClient();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState(cleanName(label || algorithm));
  const [days, setDays] = useState("");
  const mutation = useMutation({
    mutationFn: () => api.quickApi({ workflow_id: runId, algorithm, name: name.trim(),
                                     expires_days: days ? Number(days) : null }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["registry-models"] });
      queryClient.invalidateQueries({ queryKey: ["api-keys"] });
    },
  });
  if (!canKeys) return null;
  const close = () => {
    setOpen(false);
    mutation.reset();
  };
  return (
    <>
      <button className="link" onClick={() => setOpen(true)} title={`Get an API for ${label}`}>
        Use as API
      </button>
      {open && (
        <Modal title={mutation.data ? "Your model API is ready" : `Use ${label} as an API`} onClose={close}>
          {mutation.data ? (
            <ApiReady result={mutation.data} />
          ) : (
            <form
              className="flex flex-col gap-4 text-sm"
              onSubmit={(e) => {
                e.preventDefault();
                if (name.trim()) mutation.mutate();
              }}
            >
              <p className="m-0">
                One step: the model is registered (an existing name gets a new version), becomes the{" "}
                <strong>production</strong> version, and you get an <strong>API key for this model only</strong>, with
                ready-to-paste code.
              </p>
              <label className="field">
                <span>Model name</span>
                <input className="input" autoFocus value={name} maxLength={120}
                       onChange={(e) => setName(cleanName(e.target.value))} />
              </label>
              <label className="field">
                <span>Key expires after (days, optional)</span>
                <input className="input" type="number" min="1" max="730" value={days}
                       onChange={(e) => setDays(e.target.value)} />
              </label>
              {mutation.error && <div className="callout text-red-700">{mutation.error.message}</div>}
              <div className="flex gap-2">
                <button className="button" disabled={!name.trim() || mutation.isPending}>
                  {mutation.isPending ? "Creating..." : "Create API"}
                </button>
                <button type="button" className="button secondary" onClick={close}>
                  Cancel
                </button>
              </div>
            </form>
          )}
        </Modal>
      )}
    </>
  );
}
