import { useEffect, useState } from "react";
import { NavLink, Navigate, Outlet, Route, Routes, useLocation } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { bootstrapSession, logout } from "./auth";
import { api } from "./api";
import { useActiveMembership, useCan, useDatasets, useVersions, useWorkspaces } from "./hooks";
import { useAppStore, useAuthStore } from "./store";
import { Loader } from "./components/ui";
import { AcceptInvite, ForgotPassword, Login, Register, ResetPassword } from "./pages/Auth";
import Team from "./pages/Team";
import Admin from "./pages/Admin";
import Datasets from "./pages/Datasets";
import EDA from "./pages/EDA";
import Quality from "./pages/Quality";
import Insights from "./pages/Insights";
import ProfileReport from "./pages/ProfileReport";
import Pipeline from "./pages/Pipeline";
import Approvals from "./pages/Approvals";
import Models from "./pages/Models";
import Accounts from "./pages/Accounts";
import { useNotifications } from "./components/notifications";
import { Icon } from "./components/icons";
import { AccentBar } from "./components/ui";
import { Brand } from "./components/Logo";

// Every feature has its own section, grouped in the order people use them
const GROUPS = [
  {
    step: 1,
    title: "Understand your data",
    items: [
      { to: "/datasets", label: "Datasets", hint: "Upload, versions & preview", icon: "database" },
      { to: "/eda", label: "Automatic EDA", hint: "Charts & statistics", icon: "chart" },
      { to: "/quality", label: "Data Quality", hint: "Problems & fixes", icon: "shield" },
      { to: "/insights", label: "AI Insights", hint: "Summary in plain words", icon: "sparkles" },
      { to: "/report", label: "Profile Report", hint: "Full detailed report", icon: "report" },
    ],
  },
  {
    step: 2,
    title: "Build a model",
    items: [
      { to: "/pipeline", label: "ML Pipeline", hint: "Agents plan, you approve", icon: "flow" },
      { to: "/approvals", label: "Approvals", hint: "Decisions & notifications", icon: "check", badge: "approvals" },
    ],
  },
  {
    step: 3,
    title: "Use your model",
    items: [
      { to: "/models", label: "Models", hint: "Predict, deploy & API keys", icon: "cube" },
      { to: "/compute", label: "Compute", hint: "Your computer & Kaggle", icon: "chip" },
      { to: "/team", label: "Team & usage", hint: "Invite people, see limits", icon: "users" },
    ],
  },
];

// Only for the platform admin (approves accounts, watches the server)
const ADMIN_ITEM = { to: "/admin", label: "Platform admin", hint: "Accounts & system", icon: "server" };

export default function App() {
  const status = useAuthStore((s) => s.status);

  useEffect(() => {
    bootstrapSession();
  }, []);

  if (status === "loading") {
    return (
      <div className="grid min-h-screen place-items-center">
        <Loader text="Loading..." />
      </div>
    );
  }

  return (
    <Routes>
      <Route path="/login" element={status === "authenticated" ? <Navigate to="/datasets" replace /> : <Login />} />
      <Route
        path="/register"
        element={status === "authenticated" ? <Navigate to="/datasets" replace /> : <Register />}
      />
      <Route path="/forgot-password" element={<ForgotPassword />} />
      <Route path="/reset-password" element={<ResetPassword />} />
      <Route path="/invite" element={<AcceptInvite />} />
      <Route element={<RequireAuth />}>
        <Route element={<Layout />}>
          <Route path="/" element={<Navigate to="/datasets" replace />} />
          <Route path="/datasets" element={<Datasets />} />
          <Route path="/eda" element={<EDA />} />
          <Route path="/quality" element={<Quality />} />
          <Route path="/insights" element={<Insights />} />
          <Route path="/report" element={<ProfileReport />} />
          <Route path="/pipeline" element={<Pipeline />} />
          <Route path="/approvals" element={<Approvals />} />
          <Route path="/models" element={<Models />} />
          <Route path="/compute" element={<Accounts />} />
          <Route path="/accounts" element={<Navigate to="/compute" replace />} />
          <Route path="/team" element={<Team />} />
          <Route path="/admin" element={<RequirePlatformAdmin><Admin /></RequirePlatformAdmin>} />
        </Route>
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

function RequireAuth() {
  const status = useAuthStore((s) => s.status);
  const location = useLocation();
  if (status !== "authenticated") return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  return <Outlet />;
}

function RequirePlatformAdmin({ children }) {
  const user = useAuthStore((s) => s.user);
  return user?.is_platform_admin ? children : <Navigate to="/datasets" replace />;
}

// Sections that show one dataset: each gets the dataset picker on top
const DATASET_PAGES = ["/eda", "/quality", "/insights", "/report", "/pipeline"];

function Layout() {
  const queryClient = useQueryClient();
  const location = useLocation();
  const user = useAuthStore((s) => s.user);
  const memberships = useAuthStore((s) => s.memberships);
  const membership = useActiveMembership();
  const setOrganization = useAppStore((s) => s.setOrganization);
  const setWorkspace = useAppStore((s) => s.setWorkspace);
  const { workspaces, workspaceId } = useWorkspaces();
  const { datasets, selected, setSelected } = useDatasets();
  const { versions, number, followsLatest, setVersion } = useVersions(selected);
  const canManageWorkspaces = useCan("workspace:write");
  const [creating, setCreating] = useState(false);
  // Pending approvals of this workspace, shown as a count next to the Approvals section
  const pending = useQuery({
    queryKey: ["approvals", workspaceId, "pending"],
    queryFn: () => api.listApprovals("pending"),
    enabled: !!workspaceId,
    refetchInterval: 30000,
  });
  const pendingCount = pending.data?.total || 0;
  // Unread notifications live in the Approvals section too (last tab)
  const unread = useNotifications().data?.unread || 0;

  const createWorkspace = async () => {
    const name = window.prompt("New workspace name");
    if (!name?.trim()) return;
    setCreating(true);
    try {
      const ws = await api.createWorkspace(name.trim());
      await queryClient.invalidateQueries({ queryKey: ["workspaces"] });
      setWorkspace(ws.id);
    } catch (e) {
      window.alert(e.message);
    } finally {
      setCreating(false);
    }
  };

  // Phase 7c: may masked text samples go to the AI provider? Off by default; admins decide per workspace.
  const workspace = workspaces.find((w) => w.id === workspaceId);
  const toggleSharing = async () => {
    const on = !workspace.llm_data_sharing;
    const question = on
      ? "Allow AI data sharing in this workspace?\n\nText agents may send masked samples of your text (emails, phones, links and, where possible, names replaced) to the AI provider, to suggest labels, name topics and write summaries.\n\nKeep it off for confidential data: the agents then see only column facts, never your rows."
      : "Turn AI data sharing off? From now on no text rows are sent to the AI provider.";
    if (!window.confirm(question)) return;
    try {
      await api.updateWorkspace(workspace.id, { llm_data_sharing: on });
      await queryClient.invalidateQueries({ queryKey: ["workspaces"] });
    } catch (e) {
      window.alert(e.message);
    }
  };

  // Phase 7R: may members train on a remote GPU with their own accounts? Off by default.
  const toggleRemote = async () => {
    const on = !workspace.remote_compute;
    const question = on
      ? "Allow Remote GPU in this workspace?\n\nMembers may then train away from this server: on their OWN computer (the ML Engine runner) or on their OWN Kaggle account (CPU, or the free GPU). Only the training part of the data (never the test part) leaves; on Kaggle it goes to a private dataset in that person's account and is deleted after the run. Each Kaggle run still needs the approver's explicit consent."
      : "Turn Remote GPU off? Training steps that have not started yet will not use Kaggle.";
    if (!window.confirm(question)) return;
    try {
      await api.updateWorkspace(workspace.id, { remote_compute: on });
      await queryClient.invalidateQueries({ queryKey: ["workspaces"] });
      // An open training approval shows the switch too: refresh it now, not at the next poll
      queryClient.invalidateQueries({ queryKey: ["workflow"] });
      queryClient.invalidateQueries({ queryKey: ["approval"] });
    } catch (e) {
      window.alert(e.message);
    }
  };

  // Phase 9: may the platform keep rows sent to this workspace's models, for drift reports?
  const toggleKeepInputs = async () => {
    const on = !workspace.log_prediction_inputs;
    const question = on
      ? "Keep prediction inputs in this workspace?\n\nThe newest 5,000 rows sent to each model are stored, so the drift report can compare them with the training data. Turn it off for personal or confidential data."
      : "Stop keeping prediction inputs? The rows kept so far are deleted.";
    if (!window.confirm(question)) return;
    try {
      await api.updateWorkspace(workspace.id, { log_prediction_inputs: on });
      await queryClient.invalidateQueries({ queryKey: ["workspaces"] });
    } catch (e) {
      window.alert(e.message);
    }
  };

  return (
    <div className="grid min-h-screen grid-cols-1 lg:grid-cols-[272px_1fr]">
      <aside className="sidebar">
        <div className="flex flex-col gap-3 px-2">
          <Brand />
          <AccentBar />
        </div>

        <div className="context-box">
          {memberships.length > 1 && (
            <label className="field">
              <span>Organization</span>
              <select value={membership?.organization_id ?? ""} onChange={(e) => setOrganization(e.target.value)}>
                {memberships.map((m) => (
                  <option key={m.organization_id} value={m.organization_id}>
                    {m.organization_name}
                  </option>
                ))}
              </select>
            </label>
          )}

          <label className="field">
            <span className="flex items-center justify-between">
              Workspace
              {canManageWorkspaces && (
                <button className="link text-xs" onClick={createWorkspace} disabled={creating}>
                  + New
                </button>
              )}
            </span>
            <select value={workspaceId ?? ""} onChange={(e) => setWorkspace(e.target.value)}>
              {workspaces.map((w) => (
                <option key={w.id} value={w.id}>
                  {w.name}
                </option>
              ))}
            </select>
            {workspace && (
              <span className="flex items-center justify-between gap-2 text-xs font-normal">
                <span title="Whether text agents may send masked text samples to the AI provider">
                  AI data sharing: <strong>{workspace.llm_data_sharing ? "on" : "off"}</strong>
                </span>
                {canManageWorkspaces && (
                  <button type="button" className="link text-xs" onClick={toggleSharing}>
                    {workspace.llm_data_sharing ? "Turn off" : "Turn on"}
                  </button>
                )}
              </span>
            )}
            {workspace && (
              <span className="flex items-center justify-between gap-2 text-xs font-normal">
                <span title="Whether members may train on Kaggle's free GPU with their own accounts">
                  Remote GPU: <strong>{workspace.remote_compute ? "on" : "off"}</strong>
                </span>
                {canManageWorkspaces && (
                  <button type="button" className="link text-xs" onClick={toggleRemote}>
                    {workspace.remote_compute ? "Turn off" : "Turn on"}
                  </button>
                )}
              </span>
            )}
            {workspace && (
              <span className="flex items-center justify-between gap-2 text-xs font-normal">
                <span title="Whether the newest rows sent to models are kept for drift reports">
                  Keep prediction inputs: <strong>{workspace.log_prediction_inputs ? "on" : "off"}</strong>
                </span>
                {canManageWorkspaces && (
                  <button type="button" className="link text-xs" onClick={toggleKeepInputs}>
                    {workspace.log_prediction_inputs ? "Turn off" : "Turn on"}
                  </button>
                )}
              </span>
            )}
          </label>

          <label className="field">
            <span>Active dataset</span>
            <select value={selected?.id ?? ""} onChange={(e) => setSelected(e.target.value)}>
              {!datasets.length && <option value="">No datasets yet</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </label>

          {selected && versions.length > 0 && (
            <label className="field">
              <span>Version</span>
              <select
                value={followsLatest ? "" : number}
                onChange={(e) => setVersion(e.target.value ? Number(e.target.value) : null)}
              >
                <option value="">Latest (v{selected.latest_version})</option>
                {[...versions].reverse().map((v) => (
                  <option key={v.version} value={v.version}>
                    v{v.version} · {v.label}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        <nav className="flex flex-col gap-4" aria-label="Sections">
          {GROUPS.map((g) => (
            <div key={g.step}>
              <div className="nav-group">
                <span className={`nav-step step-${g.step}`}>{g.step}</span>
                {g.title}
              </div>
              <div className={`flex flex-col gap-0.5 nav-group-${g.step}`}>
                {g.items.map((s) => (
                  <NavLink key={s.to} to={s.to} className="nav-link" title={s.hint}>
                    <Icon name={s.icon} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate">{s.label}</span>
                      <small className="block truncate">{s.hint}</small>
                    </span>
                    {s.badge === "approvals" && pendingCount > 0 && (
                      <span className="nav-count" aria-label={`${pendingCount} pending`}>
                        {pendingCount}
                      </span>
                    )}
                    {s.badge === "approvals" && pendingCount === 0 && unread > 0 && (
                      <span className="nav-dot" aria-label={`${unread} unread notifications`} />
                    )}
                  </NavLink>
                ))}
              </div>
            </div>
          ))}
          {user?.is_platform_admin && (
            <div>
              <div className="nav-group">Platform</div>
              <NavLink to={ADMIN_ITEM.to} className="nav-link" title={ADMIN_ITEM.hint}>
                <Icon name={ADMIN_ITEM.icon} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate">{ADMIN_ITEM.label}</span>
                  <small className="block truncate">{ADMIN_ITEM.hint}</small>
                </span>
              </NavLink>
            </div>
          )}
        </nav>

        <div className="mt-auto flex flex-col gap-3">
          <div className="user-box">
            <span className="grid size-8 flex-none place-items-center rounded-full bg-brand-50 text-sm font-semibold text-brand-700">
              {(user?.full_name || user?.email || "?").slice(0, 1).toUpperCase()}
            </span>
            <div className="min-w-0 flex-1">
              <div className="truncate text-sm font-medium text-ink">{user?.full_name}</div>
              <div className="truncate text-xs text-ink-2">
                {membership?.role} · {user?.email}
              </div>
            </div>
            <button className="icon-button" onClick={() => logout(queryClient)} title="Log out" aria-label="Log out">
              <Icon name="logout" size={17} />
            </button>
          </div>
        </div>
      </aside>

      <main className="mx-auto flex w-full max-w-7xl flex-col gap-5 px-5 py-8 lg:px-10">
        {DATASET_PAGES.includes(location.pathname) && datasets.length > 0 && (
          <div className="dataset-bar" role="group" aria-label="Dataset shown on this page">
            <label className="flex items-center gap-2">
              <span>Dataset</span>
              <select value={selected?.id ?? ""} onChange={(e) => setSelected(e.target.value)}>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </label>
            {selected && versions.length > 0 && (
              <label className="flex items-center gap-2">
                <span>Version</span>
                <select value={followsLatest ? "" : number} onChange={(e) => setVersion(e.target.value ? Number(e.target.value) : null)}>
                  <option value="">Latest (v{selected.latest_version})</option>
                  {[...versions].reverse().map((v) => (
                    <option key={v.version} value={v.version}>
                      v{v.version} · {v.label}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <span className="muted text-xs">Every section shows this dataset. Change it here or in the sidebar.</span>
          </div>
        )}
        <Outlet />
      </main>
    </div>
  );
}
