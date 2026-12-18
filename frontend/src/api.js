import { useAppStore, useAuthStore } from "./store";

const BASE = "/api/v1";

export class ApiError extends Error {
  constructor(status, code, message, requestId) {
    super(message);
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

async function parseError(response) {
  const data = await response.json().catch(() => ({}));
  const err = data.error || {};
  let message = err.message || `Request failed (${response.status})`;
  if (err.details?.length) message += `: ${err.details.map((d) => `${d.field} ${d.message}`).join("; ")}`;
  return new ApiError(response.status, err.code, message, err.request_id);
}

// Ek hi refresh request chale, chahe 5 calls ek saath 401 payein
let refreshing = null;

export async function refreshSession() {
  if (!refreshing) {
    refreshing = fetch(`${BASE}/auth/refresh`, { method: "POST", credentials: "same-origin" })
      .then(async (response) => {
        if (!response.ok) throw await parseError(response);
        const data = await response.json();
        useAuthStore.getState().setToken(data.access_token);
        return data;
      })
      .finally(() => {
        refreshing = null;
      });
  }
  return refreshing;
}

function headers(extra = {}) {
  const { accessToken } = useAuthStore.getState();
  const { organizationId, workspaceId } = useAppStore.getState();
  return {
    ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
    ...(organizationId ? { "X-Organization-ID": organizationId } : {}),
    ...(workspaceId ? { "X-Workspace-ID": workspaceId } : {}),
    ...extra,
  };
}

async function raw(path, options = {}, retry = true) {
  const response = await fetch(`${BASE}${path}`, {
    credentials: "same-origin",
    ...options,
    headers: headers(options.headers),
  });

  if (response.status === 401 && retry && !path.startsWith("/auth/")) {
    try {
      await refreshSession();
    } catch {
      useAuthStore.getState().clear();
      throw await parseError(response);
    }
    return raw(path, options, false);
  }

  if (!response.ok) throw await parseError(response);
  return response;
}

async function request(path, options) {
  const response = await raw(path, options);
  return response.status === 204 ? null : response.json();
}

const json = (method, body) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// Auth header ke saath file download (plain <a href> bearer token nahi bhej sakta)
async function downloadFile(path, filename) {
  const blob = await (await raw(path)).blob();
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const api = {
  // auth
  register: (body) => request("/auth/register", json("POST", body)),
  login: (body) => request("/auth/login", json("POST", body)),
  logout: () => request("/auth/logout", { method: "POST" }),
  me: () => request("/auth/me"),

  // tenancy
  workspaces: () => request("/workspaces?limit=200"),
  createWorkspace: (name) => request("/workspaces", json("POST", { name })),

  // datasets
  listDatasets: () => request("/datasets?limit=200"),
  uploadDataset: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/datasets/upload", { method: "POST", body: form });
  },
  deleteDataset: (id) => request(`/datasets/${id}`, { method: "DELETE" }),
  preview: (id, rows = 20) => request(`/datasets/${id}/preview?rows=${rows}`),
  downloadDataset: (id, name) => downloadFile(`/datasets/${id}/download`, name),
  eda: (id, target) =>
    request(`/datasets/${id}/eda${target ? `?target=${encodeURIComponent(target)}` : ""}`),
  insights: (id, refresh = false) => request(`/datasets/${id}/insights?refresh=${refresh}`, { method: "POST" }),
  reportHtml: async (id, refresh = false) => (await raw(`/datasets/${id}/report?refresh=${refresh}`)).text(),

  // workflows
  startWorkflow: (dataset_id) => request("/workflows", json("POST", { dataset_id })),
  resumeWorkflow: (id, selected_columns_to_remove) =>
    request(`/workflows/${id}/resume`, json("POST", { selected_columns_to_remove })),
  getWorkflow: (id) => request(`/workflows/${id}`),
  listWorkflows: (datasetId) => request(`/workflows?limit=50${datasetId ? `&dataset_id=${datasetId}` : ""}`),
  downloadArtifact: (id, stage) => downloadFile(`/workflows/${id}/artifacts/${stage}`, `${stage}.csv`),
};
