import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { useCan } from "../hooks";
import { useAppStore } from "../store";
import { Badge, Card, Empty, ErrorBox, JsonView, Loader, PageHeader, Tabs } from "../components/ui";
import { ApprovalPanel, KIND_LABEL, STATUS_TONE } from "../components/approvals";
import { NotificationList, useNotifications } from "../components/notifications";

// Approval Center: every question any workflow of this workspace is waiting on, plus the
// history of decisions (who decided what, when, and whether the plan was edited), and the
// notifications (a run needs you, finished or failed).

const FILTERS = [
  { id: "pending", label: "Waiting for you" },
  { id: "approved", label: "Approved" },
  { id: "rejected", label: "Rejected" },
  { id: "expired", label: "Expired" },
  { id: "all", label: "All" },
];

const when = (iso) => (iso ? new Date(iso).toLocaleString() : "—");

export default function Approvals() {
  const [filter, setFilter] = useState(() => new URLSearchParams(window.location.search).get("tab") || "pending");
  const [openId, setOpenId] = useState(null);
  const workspaceId = useAppStore((s) => s.workspaceId);

  const notes = filter === "notifications";
  const list = useQuery({
    queryKey: ["approvals", workspaceId, filter],
    queryFn: () => api.listApprovals(filter),
    enabled: !notes,
    refetchInterval: filter === "pending" ? 15000 : false,
  });
  const items = notes ? [] : list.data?.items || [];
  const unread = useNotifications().data?.unread || 0;
  const tabs = [...FILTERS, { id: "notifications", label: "Notifications", ...(unread ? { count: unread } : {}) }];

  return (
    <>
      <PageHeader
        title="Approvals"
        subtitle="The pipeline pauses here before it changes your data or starts training. Approve the plan, edit it, or reject it to stop the run. Notifications about your runs are in the last tab."
      />
      <Tabs tabs={tabs} active={filter} onChange={(f) => (setFilter(f), setOpenId(null))} />
      {notes && <NotificationList onApproval={() => setFilter("pending")} />}
      <ErrorBox error={notes ? null : list.error?.message} />
      {!notes && list.isLoading && <Loader />}
      {!notes && !list.isLoading && !items.length && (
        <Empty>{filter === "pending" ? "Nothing is waiting for a decision." : "No approvals here yet."}</Empty>
      )}

      {items.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Question</th>
                <th>Dataset</th>
                <th>Target</th>
                <th>Status</th>
                <th>{filter === "pending" ? "Asked" : "Decided"}</th>
                <th>{filter === "pending" ? "Expires" : "Edited"}</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {items.map((a) => (
                <tr key={a.id} className={openId === a.id ? "row-selected" : ""}>
                  <td>
                    <strong>{KIND_LABEL[a.kind] || a.kind}</strong>
                  </td>
                  <td>{a.dataset_name}</td>
                  <td>{a.target_column || <span className="muted">none</span>}</td>
                  <td>
                    <Badge tone={STATUS_TONE[a.status]}>{a.status}</Badge>
                  </td>
                  <td className="text-sm">{when(filter === "pending" ? a.requested_at : a.decided_at)}</td>
                  <td className="text-sm">
                    {filter === "pending" ? when(a.expires_at) : a.edited ? "yes, by a person" : "no"}
                  </td>
                  <td>
                    <button className="link-button" onClick={() => setOpenId(openId === a.id ? null : a.id)}>
                      {openId === a.id ? "Close" : a.status === "pending" ? "Review" : "Details"}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {openId && <ApprovalDetail key={openId} id={openId} onClosed={() => setOpenId(null)} />}
    </>
  );
}

function ApprovalDetail({ id, onClosed }) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const canApprove = useCan("workflow:approve");
  const setWorkflow = useAppStore((s) => s.setWorkflow);
  const setSelectedDataset = useAppStore((s) => s.setSelectedDataset);
  const detail = useQuery({ queryKey: ["approval", id], queryFn: () => api.getApproval(id) });
  const decide = useMutation({
    mutationFn: (decision) => api.decideApproval(id, decision),
    onSuccess: (result) => {
      queryClient.invalidateQueries({ queryKey: ["approvals"] });
      queryClient.setQueryData(["workflow", result.workflow.id], result.workflow);
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
      onClosed();
    },
  });

  if (detail.isLoading) return <Loader />;
  if (detail.error) return <ErrorBox error={detail.error.message} />;
  const a = detail.data;
  const openRun = () => {
    setSelectedDataset(a.dataset_id);
    setWorkflow(a.dataset_id, a.workflow_id);
    navigate("/pipeline");
  };

  return (
    <>
      <div className="flex items-center justify-between text-sm">
        <span className="muted">
          {a.dataset_name} · workflow {String(a.workflow_id).slice(0, 8)} · run is <strong>{a.workflow_status}</strong>
        </span>
        <button className="link-button" onClick={openRun}>
          Open in ML Pipeline →
        </button>
      </div>
      {decide.isPending && <Loader text="Applying your decision and running until the next approval..." />}
      {decide.error && !decide.error.details?.length && <ErrorBox error={decide.error.message} />}

      {a.status === "pending" && canApprove && !decide.isPending && (
        <ApprovalPanel payload={a.payload} onDecide={(d) => decide.mutate(d)} error={decide.error} />
      )}
      {a.status === "pending" && !canApprove && (
        <div className="info-box">ℹ Only members with approval rights can decide.</div>
      )}
      {a.status !== "pending" && (
        <Card title={`${KIND_LABEL[a.kind] || a.kind}: ${a.status}`}>
          <p className="m-0 text-sm">
            Decided {when(a.decided_at)}
            {a.edited ? " · the plan was edited by a person" : ""}
            {a.comment ? ` · “${a.comment}”` : ""}
          </p>
          {a.decision && <JsonView data={a.decision} label="What was applied" />}
          <JsonView data={a.payload} label="What was asked" />
        </Card>
      )}
    </>
  );
}
