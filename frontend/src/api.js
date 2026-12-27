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

// Validation details: {field, message} (request schema) or {column / index, reason} (plan rules)
function detailText(d) {
  if (d.reason) return `${d.column ?? (d.index !== undefined ? `step ${d.index + 1}` : "plan")}: ${d.reason}`;
  return `${d.field} ${d.message}`;
}

async function parseError(response) {
  const data = await response.json().catch(() => ({}));
  const err = data.error || {};
  let message = err.message || `Request failed (${response.status})`;
  if (err.details?.length) message += `: ${err.details.map(detailText).join("; ")}`;
  const error = new ApiError(response.status, err.code, message, err.request_id);
  error.details = err.details || [];
  return error;
}

// Only one refresh request runs, even if 5 calls get a 401 at the same time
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

// Builds "?a=1&b=2", skipping empty values
function query(params) {
  const entries = Object.entries(params).filter(([, v]) => v !== null && v !== undefined && v !== "");
  return entries.length ? `?${new URLSearchParams(entries)}` : "";
}

// Big datasets are analysed by a worker (Phase 9): the profile says "running" until it is done
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const POLL_MS = 2000;
const POLL_LIMIT_MS = 60 * 60 * 1000;

async function untilComputed(call) {
  const started = Date.now();
  for (;;) {
    const profile = await call();
    if (profile?.status !== "running") return profile;
    if (Date.now() - started > POLL_LIMIT_MS) throw new ApiError(504, "profile_slow", "The analysis is taking very long; try again later");
    await sleep(POLL_MS);
  }
}

const json = (method, body) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// File download with the auth header (a plain <a href> cannot send a bearer token)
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
  authConfig: () => request("/auth/config"),
  forgotPassword: (email) => request("/auth/forgot-password", json("POST", { email })),
  resetPassword: (token, password) => request("/auth/reset-password", json("POST", { token, password })),
  inviteInfo: (token) => request(`/auth/invites/${encodeURIComponent(token)}`),
  acceptInvite: (body) => request("/auth/invites/accept", json("POST", body)),

  // Phase 9: usage and limits of the active organization; the platform admin's pages
  usage: () => request("/usage"),
  adminAccounts: (status) => request(`/admin/accounts${query({ status })}`),
  approveAccount: (id) => request(`/admin/accounts/${id}/approve`, { method: "POST" }),
  rejectAccount: (id) => request(`/admin/accounts/${id}/reject`, { method: "POST" }),
  systemStatus: () => request("/admin/system"),
  invites: (orgId) => request(`/organizations/${orgId}/invites`),
  invite: (orgId, body) => request(`/organizations/${orgId}/invites`, json("POST", body)),
  cancelInvite: (orgId, id) => request(`/organizations/${orgId}/invites/${id}`, { method: "DELETE" }),
  members: (orgId) => request(`/organizations/${orgId}/members`),
  login: (body) => request("/auth/login", json("POST", body)),
  logout: () => request("/auth/logout", { method: "POST" }),
  me: () => request("/auth/me"),

  // tenancy
  workspaces: () => request("/workspaces?limit=200"),
  createWorkspace: (name) => request("/workspaces", json("POST", { name })),
  updateWorkspace: (id, changes) => request(`/workspaces/${id}`, json("PATCH", changes)),

  // the user's own remote GPU account (Phase 7R); the token is sent once and never returned
  connections: () => request("/me/connections"),
  connectKaggle: (body) => request("/me/connections/kaggle", json("PUT", body)),
  checkKaggle: () => request("/me/connections/kaggle/check", { method: "POST" }),
  disconnectKaggle: () => request("/me/connections/kaggle", { method: "DELETE" }),
  // Phase 10: your own computers that run hyperparameter searches
  runners: () => request("/runners"),
  createRunner: (name) => request("/runners", json("POST", { name })),
  deleteRunner: (id) => request(`/runners/${id}`, { method: "DELETE" }),
  downloadRunner: () => downloadFile("/runners/download", "MLEngineRunner.zip"),

  // datasets
  listDatasets: () => request("/datasets?limit=200"),
  uploadDataset: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/datasets/upload", { method: "POST", body: form });
  },
  deleteDataset: (id) => request(`/datasets/${id}`, { method: "DELETE" }),
  // versions
  versions: (id) => request(`/datasets/${id}/versions`),
  versionPreview: (id, version, rows = 20) => request(`/datasets/${id}/versions/${version}/preview?rows=${rows}`),
  downloadVersion: (id, version, format, filename) =>
    downloadFile(`/datasets/${id}/versions/${version}/download?format=${format}`, filename),
  compareVersions: (id, a, b) => request(`/datasets/${id}/versions/compare?a=${a}&b=${b}`),

  // saved profiles (computed once per version, then served from the database)
  eda: (id, version, target) => untilComputed(() => request(`/datasets/${id}/profile${query({ version, target })}`)),
  quality: (id, version, target) => untilComputed(() => request(`/datasets/${id}/quality${query({ version, target })}`)),
  insights: (id, version) => request(`/datasets/${id}/insights${query({ version })}`, { method: "POST" }),
  refreshProfile: async (id, version, kind, target) => {
    const first = await request(`/datasets/${id}/versions/${version}/refresh`, json("POST", { kind, target: target || null }));
    if (first?.status !== "running") return first;
    const read = kind === "quality" ? "quality" : "profile";
    return untilComputed(() => request(`/datasets/${id}/${read}${query({ version, target })}`));
  },
  reportHtml: async (id, version) => {
    const started = Date.now();
    for (;;) {
      const response = await raw(`/datasets/${id}/report${query({ version })}`);
      if (response.status !== 202) return response.text();
      if (Date.now() - started > POLL_LIMIT_MS) throw new ApiError(504, "profile_slow", "The report is taking very long; try again later");
      await sleep(POLL_MS);
    }
  },

  // workflows
  // target_column: optional; omit it to let the problem identification agent propose one
  startWorkflow: (dataset_id, version, target_column, modality) =>
    request(
      "/workflows",
      json("POST", { dataset_id, version, ...(target_column ? { target_column } : {}), ...(modality ? { modality } : {}) })
    ),
  // review: { columns, target } (target undefined = keep the proposal, null = no target)
  resumeWorkflow: (id, { columns, target }) =>
    request(
      `/workflows/${id}/resume`,
      json("POST", { selected_columns_to_remove: columns, ...(target !== undefined ? { target_column: target } : {}) })
    ),
  retryWorkflow: (id) => request(`/workflows/${id}/retry`, json("POST", {})),
  cancelWorkflow: (id, comment) => request(`/workflows/${id}/cancel`, json("POST", { comment: comment || null })),
  agentRuns: (id) => request(`/workflows/${id}/agents`),

  // approvals (Phase 4)
  listApprovals: (status = "pending") => request(`/approvals${query({ status, limit: 100 })}`),
  getApproval: (id) => request(`/approvals/${id}`),
  decideApproval: (id, decision) => request(`/approvals/${id}/decision`, json("POST", decision)),
  getWorkflow: (id) => request(`/workflows/${id}`),
  listWorkflows: (datasetId) => request(`/workflows?limit=50${datasetId ? `&dataset_id=${datasetId}` : ""}`),
  downloadArtifact: (id, stage, format = "csv") =>
    downloadFile(`/workflows/${id}/artifacts/${stage}?format=${format}`, `${stage}.${format}`),

  // training (Phase 5): live log, leaderboard, model files
  events: (id, after = 0) => request(`/workflows/${id}/events?after=${after}`),
  models: (id) => request(`/workflows/${id}/models`),
  downloadModel: (id, algorithm) => downloadFile(`/workflows/${id}/models/${algorithm}/download`, `${algorithm}.joblib`),
  exportModel: (id, algorithm) =>
    downloadFile(`/workflows/${id}/models/${algorithm}/export`, `${algorithm}-${String(id).slice(0, 8)}.zip`),
  // fit check: preview, then a new run with corrected settings
  fixPreview: (id, algorithm) => request(`/workflows/${id}/models/${algorithm}/fix`),
  fixAndRetrain: (id, algorithm) => request(`/workflows/${id}/models/${algorithm}/fix`, { method: "POST" }),

  // model registry and inference (Phase 6)
  registryModels: () => request("/models"),
  model: (id) => request(`/models/${id}`),
  registerModel: (body) => request("/models", json("POST", body)),
  quickApi: (body) => request("/models/quick-api", json("POST", body)),
  setStage: (id, version, stage) => request(`/models/${id}/versions/${version}/stage`, json("POST", { stage })),
  modelCard: (id, version) => request(`/models/${id}/versions/${version}/card`),
  modelUsage: (id) => request(`/models/${id}/usage`),
  modelDrift: (id, params) => request(`/models/${id}/drift${query(params)}`),
  downloadModelVersion: (id, version, filename) => downloadFile(`/models/${id}/versions/${version}/download`, filename),
  exportModelVersion: (id, version, filename) => downloadFile(`/models/${id}/versions/${version}/export`, filename),
  forecast: (id, version, horizon) => request(`/models/${id}/forecast${query({ version })}`, json("POST", { horizon })),
  predict: (id, version, records) => request(`/models/${id}/predict${query({ version })}`, json("POST", { records })),
  predictFile: async (id, version, file, filename) => {
    const form = new FormData();
    form.append("file", file);
    const blob = await (await raw(`/models/${id}/predict-file${query({ version })}`, { method: "POST", body: form })).blob();
    const url = URL.createObjectURL(blob);
    Object.assign(document.createElement("a"), { href: url, download: filename }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
  // Phase 7e: image datasets. A thumbnail needs the auth header, so it is fetched as a blob URL
  thumbnail: async (datasetId, version, row, size = 160) => {
    const blob = await (await raw(`/datasets/${datasetId}/versions/${version}/images/${row}/thumbnail${query({ size })}`)).blob();
    return URL.createObjectURL(blob);
  },
  predictImage: (id, version, files) => {
    const form = new FormData();
    [...files].forEach((f) => form.append("files", f));
    return request(`/models/${id}/predict-image${query({ version })}`, { method: "POST", body: form });
  },
  trackingStatus: () => request("/tracking/status"),
  apiKeys: () => request("/api-keys"),
  createApiKey: (body) => request("/api-keys", json("POST", body)),
  revokeApiKey: (id) => request(`/api-keys/${id}`, { method: "DELETE" }),

  // notifications
  notifications: () => request("/notifications?limit=30"),
  markNotificationsRead: (ids) => request("/notifications/read", json("POST", { ids: ids || null })),
};
