import { api, refreshSession } from "./api";
import { useAppStore, useAuthStore } from "./store";

async function loadProfile(accessToken) {
  useAuthStore.getState().setToken(accessToken);
  const me = await api.me();
  useAuthStore.getState().setSession({ accessToken, user: me.user, memberships: me.memberships });

  // Active organization valid nahi to pehli wali
  const { organizationId, setOrganization } = useAppStore.getState();
  if (!me.memberships.some((m) => m.organization_id === organizationId)) {
    setOrganization(me.memberships[0]?.organization_id ?? null);
  }
}

// App khulte hi: refresh cookie se session wapas lao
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

export async function register(full_name, email, password) {
  const data = await api.register({ full_name, email, password });
  await loadProfile(data.access_token);
}

export async function logout(queryClient) {
  try {
    await api.logout();
  } finally {
    useAuthStore.getState().clear();
    queryClient.clear();
  }
}
