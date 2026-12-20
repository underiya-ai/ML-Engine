import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import { useAppStore, useAuthStore } from "./store";

export function useActiveMembership() {
  const memberships = useAuthStore((s) => s.memberships);
  const organizationId = useAppStore((s) => s.organizationId);
  return memberships.find((m) => m.organization_id === organizationId) || memberships[0] || null;
}

// RBAC: used to hide / disable buttons in the UI (the backend does the real check)
export function useCan(permission) {
  const membership = useActiveMembership();
  return !!membership?.permissions.includes(permission);
}

export function useWorkspaces() {
  const organizationId = useAppStore((s) => s.organizationId);
  const workspaceId = useAppStore((s) => s.workspaceId);
  const setWorkspace = useAppStore((s) => s.setWorkspace);

  const query = useQuery({
    queryKey: ["workspaces", organizationId],
    queryFn: api.workspaces,
    enabled: !!organizationId,
  });
  const workspaces = query.data?.items ?? [];

  useEffect(() => {
    if (workspaces.length && !workspaces.some((w) => w.id === workspaceId)) {
      setWorkspace(workspaces[workspaces.length - 1].id); // the oldest one is Default
    }
  }, [workspaces, workspaceId, setWorkspace]);

  return { ...query, workspaces, workspaceId };
}

export function useDatasets() {
  const organizationId = useAppStore((s) => s.organizationId);
  const workspaceId = useAppStore((s) => s.workspaceId);
  const selectedId = useAppStore((s) => s.selectedDatasetId);
  const setSelected = useAppStore((s) => s.setSelectedDataset);

  const query = useQuery({
    queryKey: ["datasets", organizationId, workspaceId],
    queryFn: api.listDatasets,
    enabled: !!organizationId && !!workspaceId,
  });
  const datasets = query.data?.items ?? [];

  // Only once the list is up to date: right after an upload the new dataset is selected while the
  // old list is still shown, and resetting then would jump back to the first dataset
  useEffect(() => {
    if (query.isSuccess && !query.isFetching && !datasets.some((d) => d.id === selectedId)) {
      setSelected(datasets[0]?.id ?? null);
    }
  }, [query.isSuccess, query.isFetching, datasets, selectedId, setSelected]);

  const selected = datasets.find((d) => d.id === selectedId) || null;
  return { ...query, datasets, selected, setSelected };
}

// Versions of the active dataset and the one the user picked (null = always the latest)
export function useVersions(dataset) {
  const chosen = useAppStore((s) => (dataset ? s.versionByDataset[dataset.id] : null));
  const setVersion = useAppStore((s) => s.setVersion);

  const query = useQuery({
    queryKey: ["versions", dataset?.id, dataset?.latest_version],
    queryFn: () => api.versions(dataset.id),
    enabled: !!dataset,
  });
  const versions = query.data ?? [];
  const exists = versions.some((v) => v.version === chosen);
  const number = chosen && exists ? chosen : dataset?.latest_version ?? null;
  const current = versions.find((v) => v.version === number) || null;

  return {
    ...query,
    versions,
    number,
    current,
    followsLatest: !chosen || !exists,
    setVersion: (n) => dataset && setVersion(dataset.id, n),
  };
}

// Saved profiles answer 409 while another request is still computing them: retry quietly
export const retryWhileComputing = (count, error) =>
  error?.code === "profile_in_progress" ? count < 60 : count < 1;
export const RETRY_DELAY_MS = 2000;
