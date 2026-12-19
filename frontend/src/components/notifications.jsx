import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { Icon } from "./icons";
import { useAppStore } from "../store";

const ICON = { run_completed: "✔", run_failed: "✖", approval_needed: "⏸", run_cancelled: "■" };

/** In-app notifications (run finished / failed / needs approval), newest first. */
export function NotificationBell() {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const organizationId = useAppStore((s) => s.organizationId);
  const workspaceId = useAppStore((s) => s.workspaceId);
  const setWorkspace = useAppStore((s) => s.setWorkspace);
  const [open, setOpen] = useState(false);

  const list = useQuery({
    queryKey: ["notifications", organizationId],
    queryFn: api.notifications,
    enabled: !!organizationId,
    refetchInterval: 15000,
  });
  const read = useMutation({
    mutationFn: (ids) => api.markNotificationsRead(ids),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["notifications"] }),
  });
  const unread = list.data?.unread || 0;
  const items = list.data?.items || [];

  const go = (n) => {
    if (!n.read_at) read.mutate([n.id]);
    setOpen(false);
    if (n.workspace_id && n.workspace_id !== workspaceId) setWorkspace(n.workspace_id);
    navigate(n.kind === "approval_needed" ? "/approvals" : "/pipeline");
  };

  return (
    <div className="relative">
      <button
        className="nav-link w-full border-0 bg-transparent text-left"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
      >
        <Icon name="bell" />
        <span className="flex-1">Notifications</span>
        {unread > 0 && (
          <span className="nav-count" aria-label={`${unread} unread`}>
            {unread}
          </span>
        )}
      </button>
      {open && (
        <div className="bell-panel">
          <div className="flex items-center justify-between border-b border-slate-200 px-3 py-2 text-xs">
            <strong>Notifications</strong>
            {unread > 0 && (
              <button className="link" onClick={() => read.mutate(null)}>
                Mark all read
              </button>
            )}
          </div>
          {!items.length && <p className="muted m-0 px-3 py-3 text-sm">Nothing yet.</p>}
          {items.map((n) => (
            <button
              key={n.id}
              onClick={() => go(n)}
              className={`block w-full border-b border-slate-100 px-3 py-2 text-left text-sm hover:bg-slate-50 ${
                n.read_at ? "text-slate-500" : "font-medium"
              }`}
            >
              <span className="mr-1.5">{ICON[n.kind] || "•"}</span>
              {n.message}
              <span className="block text-xs font-normal text-slate-400">{new Date(n.created_at).toLocaleString()}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
