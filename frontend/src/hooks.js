import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import { useAppStore, useAuthStore } from "./store";

export function useActiveMembership() {
  const memberships = useAuthStore((s) => s.memberships);
  const organizationId = useAppStore((s) => s.organizationId);
  return memberships.find((m) => m.organization_id === organizationId) || memberships[0] || null;
}

// RBAC: UI me button chhupane / disable karne ke liye (asli check backend karta hai)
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
      setWorkspace(workspaces[workspaces.length - 1].id); // sabse purana = Default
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

  useEffect(() => {
    if (query.isSuccess && !datasets.some((d) => d.id === selectedId)) {
      setSelected(datasets[0]?.id ?? null);
    }
  }, [query.isSuccess, datasets, selectedId, setSelected]);

  const selected = datasets.find((d) => d.id === selectedId) || null;
  return { ...query, datasets, selected, setSelected };
}
