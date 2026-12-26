import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api";
import { useActiveMembership, useCan } from "../hooks";
import { Badge, Card, Empty, ErrorBox, Loader, PageHeader } from "../components/ui";
import { UsageMeters } from "../components/usage";

const ROLE_HELP = {
  admin: "Admin: everything, including members, API keys and production models",
  member: "Member: upload data, run and approve pipelines, train and predict",
  viewer: "Viewer: can look, cannot change anything",
};

function InviteForm({ orgId }) {
  const queryClient = useQueryClient();
  const [email, setEmail] = useState("");
  const [role, setRole] = useState("member");
  const send = useMutation({
    mutationFn: () => api.invite(orgId, { email: email.trim(), role }),
    onSuccess: () => {
      setEmail("");
      queryClient.invalidateQueries({ queryKey: ["invites", orgId] });
    },
  });
  return (
    <form
      className="flex flex-wrap items-end gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        if (email.trim()) send.mutate();
      }}
    >
      <label className="field min-w-64 flex-1">
        <span>Email</span>
        <input className="input" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} />
      </label>
      <label className="field">
        <span>Role</span>
        <select className="input" value={role} onChange={(e) => setRole(e.target.value)} title={ROLE_HELP[role]}>
          <option value="member">Member</option>
          <option value="viewer">Viewer</option>
          <option value="admin">Admin</option>
        </select>
      </label>
      <button className="button" disabled={!email.trim() || send.isPending}>
        {send.isPending ? "Sending..." : "Send invite"}
      </button>
      <p className="muted m-0 w-full text-xs">{ROLE_HELP[role]}. The email link works once, for 7 days.</p>
      {send.error && <div className="w-full"><ErrorBox error={send.error.message} /></div>}
      {send.data && <div className="callout w-full text-sm">Invite sent to <strong>{send.data.email}</strong>.</div>}
    </form>
  );
}

export default function Team() {
  const queryClient = useQueryClient();
  const membership = useActiveMembership();
  const orgId = membership?.organization_id;
  const canManage = useCan("member:manage");
  const usage = useQuery({ queryKey: ["usage", orgId], queryFn: api.usage, enabled: !!orgId, refetchInterval: 30000 });
  const members = useQuery({ queryKey: ["members", orgId], queryFn: () => api.members(orgId), enabled: !!orgId });
  const invites = useQuery({ queryKey: ["invites", orgId], queryFn: () => api.invites(orgId), enabled: !!orgId && canManage });
  const cancel = useMutation({
    mutationFn: (id) => api.cancelInvite(orgId, id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["invites", orgId] }),
  });

  return (
    <>
      <PageHeader
        title="Team & usage"
        subtitle={`Who works in ${membership?.organization_name ?? "this organization"}, and how much of its limits is used.`}
      />
      <div className="grid gap-5 lg:grid-cols-[1fr_380px]">
        <div className="flex flex-col gap-5">
          {canManage && (
            <Card title="Invite someone" subtitle="They get an email with a link to join (and create an account if they have none).">
              <InviteForm orgId={orgId} />
            </Card>
          )}
          <Card title="Members">
            {members.isLoading ? (
              <Loader />
            ) : members.error ? (
              <ErrorBox error={members.error.message} />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Name</th><th>Email</th><th>Role</th><th>Joined</th></tr>
                  </thead>
                  <tbody>
                    {members.data.map((m) => (
                      <tr key={m.user_id}>
                        <td>{m.full_name}</td>
                        <td>{m.email}</td>
                        <td><Badge tone={m.role === "owner" || m.role === "admin" ? "violet" : "blue"}>{m.role}</Badge></td>
                        <td>{new Date(m.joined_at).toLocaleDateString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
          {canManage && (
            <Card title="Open invites">
              {invites.isLoading ? (
                <Loader />
              ) : !invites.data?.length ? (
                <Empty>No open invites.</Empty>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr><th>Email</th><th>Role</th><th>Valid until</th><th /></tr>
                    </thead>
                    <tbody>
                      {invites.data.map((i) => (
                        <tr key={i.id}>
                          <td>{i.email}</td>
                          <td>{i.role}</td>
                          <td>{new Date(i.expires_at).toLocaleDateString()}</td>
                          <td>
                            <button className="link" onClick={() => cancel.mutate(i.id)} disabled={cancel.isPending}>
                              Cancel
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          )}
        </div>
        <Card title="Usage" subtitle="Limits of this organization. Ask the platform admin if you need more.">
          {usage.isLoading ? <Loader /> : usage.error ? <ErrorBox error={usage.error.message} /> : <UsageMeters usage={usage.data} />}
        </Card>
      </div>
    </>
  );
}
