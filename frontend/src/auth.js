import { api, refreshSession } from "./api";
import { useAppStore, useAuthStore } from "./store";

async function loadProfile(accessToken) {
  useAuthStore.getState().setToken(accessToken);
  const me = await api.me();
  useAuthStore.getState().setSession({ accessToken, user: me.user, memberships: me.memberships });

  // Fall back to the first organization if the active one is no longer valid
  const { organizationId, setOrganization } = useAppStore.getState();
  if (!me.memberships.some((m) => m.organization_id === organizationId)) {
    setOrganization(me.memberships[0]?.organization_id ?? null);
  }
}

// On app start: restore the session from the refresh cookie
export async function bootstrapSession() {
  try {
    const data = await refreshSession();
    await loadProfile(data.access_token);
  } catch {
    useAuthStore.getState().clear();
  }
}

export async function login(email, password) {
  const data = await api.login({ email, password });
  await loadProfile(data.access_token);
}

// Returns {pending: true, message} when the account waits for a platform admin's approval
export async function register(full_name, email, password) {
  const data = await api.register({ full_name, email, password });
  if (data.status === "pending") return { pending: true, message: data.message };
  await loadProfile(data.access_token);
  return { pending: false };
}

export async function acceptInvite(body) {
  const data = await api.acceptInvite(body);
  await loadProfile(data.access_token);
}

export async function resetPassword(token, password) {
  await api.resetPassword(token, password);
}

export async function logout(queryClient) {
  try {
    await api.logout();
  } finally {
    useAuthStore.getState().clear();
    queryClient.clear();
  }
}
