import { screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { AgentProfilesLocalView } from "#/components/features/settings/agent-profiles/agent-profiles-local-view";
import * as activeBackendContext from "#/contexts/active-backend-context";
import AgentProfilesService from "#/api/agent-profiles-service/agent-profiles-service.api";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import * as organization from "#/api/cloud/organization-service.api";
import ProviderConnectionsService, {
  type ProviderConnection,
} from "#/api/provider-connections-service/provider-connections-service.api";
import type { Backend } from "#/api/backend-registry/types";

// Mount the Agents page's real queries. Only the modal's unrelated catalogue
// is stubbed to avoid loading external model data.
vi.mock("#/contexts/active-backend-context", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/contexts/active-backend-context")>();
  return { ...actual, useActiveBackend: vi.fn() };
});
vi.mock("#/hooks/query/use-search-providers", () => ({
  useSearchProviders: () => ({ data: [{ name: "openai", verified: true }] }),
}));
const STUB_MODELS: unknown[] = [];
vi.mock("#/hooks/query/use-provider-models", () => ({
  useProviderModels: () => ({ data: STUB_MODELS, isLoading: false }),
}));

const localBackend: Backend = {
  id: "local-1",
  name: "Local Backend",
  host: "http://localhost:18000",
  apiKey: "",
  kind: "local",
};
const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Cloud Backend",
  host: "https://app.all-hands.dev",
  apiKey: "test-key",
  kind: "cloud",
};

const providerConnection: ProviderConnection = {
  id: "conn-1",
  display_name: "QA_conn",
  provider: "openai",
  base_url: null,
  created_at: 1,
  updated_at: 2,
  api_key_set: true,
};

const useActiveBackendMock = vi.mocked(activeBackendContext.useActiveBackend);
function stubBackend(backend: Backend, orgId: string | null) {
  useActiveBackendMock.mockReturnValue({
    backend,
    orgId,
  } as ReturnType<typeof activeBackendContext.useActiveBackend>);
}

const admin = { orgId: "org-1", userId: "admin", role: "admin" };

beforeEach(() => {
  vi.spyOn(AgentProfilesService, "listProfiles").mockResolvedValue({
    profiles: [],
    active_agent_profile_id: null,
  });
  vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue({
    profiles: [],
    active_profile: null,
  });
  vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
    providerConnection,
  ]);
  vi.spyOn(organization, "getCloudOrganizationMe").mockResolvedValue(admin);
});

afterEach(() => {
  vi.restoreAllMocks();
});

function expectNoManagementRequests() {
  expect(
    screen.queryByTestId("provider-connections-management"),
  ).not.toBeInTheDocument();
  expect(ProviderConnectionsService.list).not.toHaveBeenCalled();
  expect(ProfilesService.listProfiles).not.toHaveBeenCalled();
}

describe("provider connections gating on the agent profiles page", () => {
  it("does not fetch either management list on Cloud without an organization", async () => {
    stubBackend(cloudBackend, null);
    renderWithProviders(<AgentProfilesLocalView />);

    await screen.findByTestId("agent-profiles-empty");
    expectNoManagementRequests();
  });

  it("keeps both lists disabled for a Cloud member without permission", async () => {
    stubBackend(cloudBackend, "org-1");
    vi.mocked(organization.getCloudOrganizationMe).mockResolvedValue({
      ...admin,
      role: "member",
      permissions: [],
    });

    renderWithProviders(<AgentProfilesLocalView />);

    await screen.findByTestId("agent-profiles-empty");
    expect(organization.getCloudOrganizationMe).toHaveBeenCalled();
    expectNoManagementRequests();
  });

  it("starts both queries only after Cloud grants management access", async () => {
    stubBackend(cloudBackend, "org-1");
    let grant!: () => void;
    const permissions = new Promise<void>((resolve) => {
      grant = resolve;
    });
    vi.mocked(organization.getCloudOrganizationMe).mockImplementation(
      async () => {
        await permissions;
        return { ...admin, role: "member", permissions: ["edit_org_settings"] };
      },
    );

    renderWithProviders(<AgentProfilesLocalView />);
    await screen.findByTestId("agent-profiles-empty");
    expectNoManagementRequests();

    grant();
    await screen.findByTestId("provider-connection-row");
    expect(ProviderConnectionsService.list).toHaveBeenCalledOnce();
    expect(ProfilesService.listProfiles).toHaveBeenCalledOnce();
  });

  it("keeps the role fallback for an older Cloud backend with an organization", async () => {
    stubBackend(cloudBackend, "org-1");
    renderWithProviders(<AgentProfilesLocalView />);

    expect(
      await screen.findByTestId("provider-connection-row"),
    ).toBeInTheDocument();
  });

  it("lists connections on a local backend for every user", async () => {
    stubBackend(localBackend, null);
    renderWithProviders(<AgentProfilesLocalView />);

    expect(
      await screen.findByTestId("provider-connection-row"),
    ).toBeInTheDocument();
  });

  it("scrolls to the requested section when the agent list is ready", async () => {
    stubBackend(localBackend, null);
    const scroll = vi.fn();
    const original = HTMLElement.prototype.scrollIntoView;
    HTMLElement.prototype.scrollIntoView = scroll;
    try {
      renderWithProviders(<AgentProfilesLocalView />, {
        navigation: {
          currentPath: "/agents",
          currentSearch: "?section=provider-connections",
        },
      });

      const section = await screen.findByTestId(
        "provider-connections-management",
      );
      await screen.findByTestId("agent-profiles-empty");
      await waitFor(() => expect(scroll.mock.contexts).toContain(section));
    } finally {
      HTMLElement.prototype.scrollIntoView = original;
    }
  });
});
