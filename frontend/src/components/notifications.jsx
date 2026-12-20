import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { useAppStore } from "../store";
import { Badge, Empty, ErrorBox, Loader } from "./ui";

const KIND = {
  approval_needed: { label: "Needs approval", tone: "amber" },
  run_completed: { label: "Finished", tone: "aqua" },
  run_failed: { label: "Failed", tone: "violet" },
  run_cancelled: { label: "Cancelled", tone: "neutral" },
};

/** In-app notifications (run finished / failed / needs approval), newest first. */
export function useNotifications() {
  const organizationId = useAppStore((s) => s.organizationId);
  return useQuery({
    queryKey: ["notifications", organizationId],
    queryFn: api.notifications,
    enabled: !!organizationId,
    refetchInterval: 15000,
  });
}

/** The Notifications tab of the Approvals section. `onApproval` opens the waiting approvals. */
export function NotificationList({ onApproval }) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const workspaceId = useAppStore((s) => s.workspaceId);
  const setWorkspace = useAppStore((s) => s.setWorkspace);
  const list = useNotifications();
  const read = useMutation({
    mutationFn: (ids) => api.markNotificationsRead(ids),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["notifications"] }),
  });
  const unread = list.data?.unread || 0;
  const items = list.data?.items || [];

  const open = (n) => {
    if (!n.read_at) read.mutate([n.id]);
    if (n.workspace_id && n.workspace_id !== workspaceId) setWorkspace(n.workspace_id);
    if (n.kind === "approval_needed") onApproval();
    else navigate("/pipeline");
  };

  if (list.isLoading) return <Loader />;
  return (
    <>
      <ErrorBox error={list.error?.message} />
      {!items.length && <Empty>No notifications yet. They appear when a run needs you, finishes or fails.</Empty>}
      {items.length > 0 && (
        <div className="table-wrap">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2 text-sm">
            <span className="muted">{unread ? `${unread} unread` : "All read"}</span>
            {unread > 0 && (
              <button className="link-button" onClick={() => read.mutate(null)}>
                Mark all read
              </button>
            )}
          </div>
          <ul className="m-0 list-none p-0">
            {items.map((n) => (
              <li key={n.id} className="border-b border-slate-100 last:border-0">
                <button
                  onClick={() => open(n)}
                  className="flex w-full items-center gap-3 bg-transparent px-4 py-3 text-left hover:bg-slate-50"
                >
                  <span
                    className={`size-2 flex-none rounded-full ${n.read_at ? "bg-transparent" : "bg-brand-500"}`}
                    aria-label={n.read_at ? undefined : "unread"}
                  />
                  <Badge tone={KIND[n.kind]?.tone || "neutral"}>{KIND[n.kind]?.label || n.kind}</Badge>
                  <span className={`flex-1 text-sm ${n.read_at ? "text-slate-500" : "font-medium text-ink"}`}>
                    {n.message}
                  </span>
                  <span className="text-xs text-slate-400">{new Date(n.created_at).toLocaleString()}</span>
                  <span className="text-sm text-brand-700">{n.kind === "approval_needed" ? "Review →" : "Open run →"}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}
