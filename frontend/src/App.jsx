import { useEffect, useState } from "react";
import { NavLink, Navigate, Outlet, Route, Routes, useLocation } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { bootstrapSession, logout } from "./auth";
import { api } from "./api";
import { useActiveMembership, useCan, useDatasets, useVersions, useWorkspaces } from "./hooks";
import { useAppStore, useAuthStore } from "./store";
import { Loader } from "./components/ui";
import { Login, Register } from "./pages/Auth";
import Datasets from "./pages/Datasets";
import EDA from "./pages/EDA";
import Quality from "./pages/Quality";
import Insights from "./pages/Insights";
import ProfileReport from "./pages/ProfileReport";
import Pipeline from "./pages/Pipeline";
import Approvals from "./pages/Approvals";
import { NotificationBell } from "./components/notifications";

// Every feature has its own section
const SECTIONS = [
  { to: "/datasets", label: "Datasets", hint: "Upload, versions & preview" },
  { to: "/eda", label: "Automatic EDA", hint: "Charts & stats, no AI" },
  { to: "/quality", label: "Data Quality", hint: "Issues, fixes & score" },
  { to: "/insights", label: "AI Insights", hint: "Summary Agent" },
  { to: "/report", label: "Profile Report", hint: "YData profiling" },
  { to: "/pipeline", label: "ML Pipeline", hint: "Agents plan, you approve" },
  { to: "/approvals", label: "Approvals", hint: "Decisions waiting for you", badge: "approvals" },
];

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

function Layout() {
  const queryClient = useQueryClient();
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

  return (
    <div className="grid min-h-screen grid-cols-1 lg:grid-cols-[264px_1fr]">
      <aside className="sidebar">
        <div className="flex items-center gap-2.5 px-1.5">
          <span className="text-2xl text-brand-300">◆</span>
          <div>
            <strong className="block text-[15px]">Autonomous ML</strong>
            <small className="text-slate-400">Platform</small>
          </div>
        </div>

        {memberships.length > 1 && (
          <label className="field dark">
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

        <label className="field dark">
          <span className="flex justify-between">
            Workspace
            {canManageWorkspaces && (
              <button className="text-brand-300 hover:underline" onClick={createWorkspace} disabled={creating}>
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
        </label>

        <label className="field dark">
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
          <label className="field dark">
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

        <nav className="flex flex-col gap-0.5">
          {SECTIONS.map((s) => (
            <NavLink key={s.to} to={s.to} className="nav-link">
              <span className="flex items-center justify-between">
                {s.label}
                {s.badge === "approvals" && pendingCount > 0 && (
                  <span className="nav-count" aria-label={`${pendingCount} pending`}>
                    {pendingCount}
                  </span>
                )}
              </span>
              <small>{s.hint}</small>
            </NavLink>
          ))}
        </nav>

        <div className="mt-auto">
          <NotificationBell />
        </div>

        <div className="border-t border-slate-700 pt-4 text-sm">
          <div className="truncate font-medium text-slate-100">{user?.full_name}</div>
          <div className="truncate text-slate-400">{user?.email}</div>
          <div className="mt-1 flex items-center justify-between">
            <span className="rounded bg-slate-800 px-2 py-0.5 text-xs uppercase text-slate-300">
              {membership?.role}
            </span>
            <button className="text-slate-300 hover:text-white" onClick={() => logout(queryClient)}>
              Log out
            </button>
          </div>
        </div>
      </aside>

      <main className="mx-auto flex w-full max-w-7xl flex-col gap-4 px-5 py-7 lg:px-9">
        <Outlet />
      </main>
    </div>
  );
}
