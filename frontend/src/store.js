import { create } from "zustand";
import { persist } from "zustand/middleware";

// Auth: access token sirf memory me (localStorage me nahi -> XSS se kam risk).
// Page reload pe httpOnly refresh cookie se naya token milta hai.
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

// UI preferences (persisted): active org / workspace / dataset, har dataset ka last workflow
export const useAppStore = create(
  persist(
    (set) => ({
      organizationId: null,
      workspaceId: null,
      selectedDatasetId: null,
      workflowByDataset: {},

      setOrganization: (organizationId) =>
        set({ organizationId, workspaceId: null, selectedDatasetId: null }),
      setWorkspace: (workspaceId) => set({ workspaceId, selectedDatasetId: null }),
      setSelectedDataset: (selectedDatasetId) => set({ selectedDatasetId }),
      setWorkflow: (datasetId, workflowId) =>
        set((s) => ({ workflowByDataset: { ...s.workflowByDataset, [datasetId]: workflowId } })),
    }),
    { name: "aml-ui-v2" }
  )
);
