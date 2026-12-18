import { create } from "zustand";
import { persist } from "zustand/middleware";

// Auth: the access token lives only in memory (not localStorage -> less XSS risk).
// After a page reload a new token comes from the httpOnly refresh cookie.
export const useAuthStore = create((set) => ({
  status: "loading", // loading | authenticated | anonymous
  accessToken: null,
  user: null,
  memberships: [],
  setToken: (accessToken) => set({ accessToken }),
  setSession: ({ accessToken, user, memberships }) =>
    set((s) => ({
      status: "authenticated",
      accessToken: accessToken ?? s.accessToken,
      user: user ?? s.user,
      memberships: memberships ?? s.memberships,
    })),
  clear: () => set({ status: "anonymous", accessToken: null, user: null, memberships: [] }),
}));

// UI preferences (persisted): active org / workspace / dataset, chosen version and last workflow per dataset
export const useAppStore = create(
  persist(
    (set) => ({
      organizationId: null,
      workspaceId: null,
      selectedDatasetId: null,
      workflowByDataset: {},
      versionByDataset: {}, // datasetId -> version number; missing = latest

      setOrganization: (organizationId) =>
        set({ organizationId, workspaceId: null, selectedDatasetId: null }),
      setWorkspace: (workspaceId) => set({ workspaceId, selectedDatasetId: null }),
      setSelectedDataset: (selectedDatasetId) => set({ selectedDatasetId }),
      setVersion: (datasetId, version) =>
        set((s) => ({ versionByDataset: { ...s.versionByDataset, [datasetId]: version } })),
      setWorkflow: (datasetId, workflowId) =>
        set((s) => ({ workflowByDataset: { ...s.workflowByDataset, [datasetId]: workflowId } })),
    }),
    { name: "aml-ui-v2" }
  )
);
