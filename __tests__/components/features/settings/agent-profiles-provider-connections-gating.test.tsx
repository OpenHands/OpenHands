import userEvent from "@testing-library/user-event";
import { screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { AgentProfilesLocalView } from "#/components/features/settings/agent-profiles/agent-profiles-local-view";
import * as activeBackendContext from "#/contexts/active-backend-context";
import * as useAgentProfilesHook from "#/hooks/query/use-agent-profiles";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import { MemoryRouter, Link } from "react-router";
import AgentsRoute from "#/routes/agent-profiles-settings";
import * as orgService from "#/api/cloud/organization-service.api";
import ProviderConnectionsService, {
  type ProviderConnection,
} from "#/api/provider-connections-service/provider-connections-service.api";
import type { Backend } from "#/api/backend-registry/types";

// These tests mount the real `/agents` list view
// (`AgentProfilesLocalView`, the component `AgentsRoute`
// renders). The editor path is not exercised, so the heavy neighbours are
// stubbed: the connection modals' provider/model catalogue. The model list is
// a module-level array so its reference is stable across renders.

vi.mock("#/contexts/active-backend-context", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/contexts/active-backend-context")>();
  return { ...actual, useActiveBackend: vi.fn() };
});
vi.mock("#/hooks/query/use-search-providers", () => ({
  useSearchProviders: () => ({ data: [{ name: "openai", verified: true }] }),
}));
const STUB_MODELS: unknown[] = [];
vi.mock("#/hooks/query/use-agent-profiles");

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

function stubLists() {
  vi.mocked(useAgentProfilesHook.useAgentProfiles).mockReturnValue({
    data: { profiles: [], active_agent_profile_id: null },
    isLoading: false,
    error: null,
    isError: false,
    isFetching: false,
    isSuccess: true,
    refetch: vi.fn(),
  } as unknown as ReturnType<typeof useAgentProfilesHook.useAgentProfiles>);
  vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue({
    profiles: [],
    active_profile: null,
  });
}

beforeEach(() => {
  stubLists();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("provider connections gating on the agent profiles page", () => {
  it("does not list connections on a cloud backend without an organization", async () => {
    // Arrange — negative control: the org-scoped CRUD routes are
    // unaddressable, so the section must stay hidden and make no request.
    stubBackend(cloudBackend, null);
    const listSpy = vi
      .spyOn(ProviderConnectionsService, "list")
      .mockResolvedValue([providerConnection]);

    renderWithProviders(<AgentProfilesLocalView />);

    // Assert
    await screen.findByTestId("agent-profiles-empty");
    expect(
      screen.queryByTestId("provider-connection-row"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("provider-connections-management"),
    ).not.toBeInTheDocument();
    expect(listSpy).not.toHaveBeenCalled();
    expect(ProfilesService.listProfiles).not.toHaveBeenCalled();
  });

  it("waits for Cloud management permission before fetching either list", async () => {
    // Arrange
    stubBackend(cloudBackend, "org-1");
    let grant!: () => void;
    vi.spyOn(orgService, "getCloudOrganizationMe").mockReturnValue(
      new Promise((resolve) => {
        grant = () => resolve({ orgId: "org-1", userId: "u", role: "admin" });
      }),
    );
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);

    renderWithProviders(<AgentProfilesLocalView />);
    expect(ProviderConnectionsService.list).not.toHaveBeenCalled();
    expect(ProfilesService.listProfiles).not.toHaveBeenCalled();
    grant();

    // Assert
    expect(
      await screen.findByTestId("provider-connection-row"),
    ).toBeInTheDocument();
    expect(ProfilesService.listProfiles).toHaveBeenCalled();
  });

  it("hides connections from a cloud member who cannot manage profiles", async () => {
    // Arrange
    stubBackend(cloudBackend, "org-1");
    vi.spyOn(orgService, "getCloudOrganizationMe").mockResolvedValue({
      orgId: "org-1",
      userId: "u",
      role: "member",
      permissions: [],
    });
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);

    renderWithProviders(<AgentProfilesLocalView />);

    // Assert
    await screen.findByTestId("agent-profiles-empty");
    expect(
      screen.queryByTestId("provider-connections-management"),
    ).not.toBeInTheDocument();
    expect(ProviderConnectionsService.list).not.toHaveBeenCalled();
    expect(ProfilesService.listProfiles).not.toHaveBeenCalled();
  });

  it("scrolls to connections on direct and repeated navigation, not plain Agents", async () => {
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([]);
    const scroll = vi
      .spyOn(HTMLElement.prototype, "scrollIntoView")
      .mockClear();
    const agents = "/agents";
    const target = "/agents#provider-connections";
    renderWithProviders(
      <MemoryRouter initialEntries={[target]}>
        <Link to={agents}>{agents}</Link>
        <Link to={target}>{target}</Link>
        <AgentsRoute />
      </MemoryRouter>,
    );
    const expectScroll = async () => {
      const section = await screen.findByTestId(
        "provider-connections-management",
      );
      await waitFor(() => expect(scroll.mock.contexts).toContain(section));
      scroll.mockClear();
    };
    await expectScroll();
    await userEvent.click(screen.getByText(agents));
    expect(scroll).not.toHaveBeenCalled();
    await userEvent.click(screen.getByText(target));
    await expectScroll();
    await userEvent.click(screen.getByText(target));
    await expectScroll();
  });

  it("lists connections on a local backend for every user", async () => {
    // Arrange — local agent-server users always manage their own connections.
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);

    renderWithProviders(<AgentProfilesLocalView />);

    // Assert — the section renders even though the cloud permission query is
    // not in play here.
    expect(
      await screen.findByTestId("provider-connection-row"),
    ).toBeInTheDocument();
  });
});
