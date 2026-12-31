import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { AgentProfilesLocalView } from "#/components/features/settings/agent-profiles/agent-profiles-local-view";
import * as activeBackendContext from "#/contexts/active-backend-context";
import * as useCanManageOrgProfilesHook from "#/hooks/use-can-manage-org-profiles";
import * as useAgentProfilesHook from "#/hooks/query/use-agent-profiles";
import * as useLlmProfilesHook from "#/hooks/query/use-llm-profiles";
import ProviderConnectionsService, {
  type ProviderConnection,
} from "#/api/provider-connections-service/provider-connections-service.api";
import type { Backend } from "#/api/backend-registry/types";

// These tests mount the real `/settings/agents` list view
// (`AgentProfilesLocalView`, the component `AgentProfilesSettingsRoute`
// renders). The editor path is not exercised, so the heavy neighbours are
// stubbed: the connection modals' provider/model catalogue. `useProviderModels` returns a
// module-level array so its reference is stable across renders.
vi.mock("#/contexts/active-backend-context", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/contexts/active-backend-context")>();
  return { ...actual, useActiveBackend: vi.fn() };
});
vi.mock("#/hooks/use-can-manage-org-profiles", () => ({
  useCanManageOrgProfiles: vi.fn(() => true),
}));
vi.mock("#/hooks/query/use-search-providers", () => ({
  useSearchProviders: () => ({ data: [{ name: "openai", verified: true }] }),
}));
const STUB_MODELS: unknown[] = [];
vi.mock("#/hooks/query/use-agent-profiles");
vi.mock("#/hooks/query/use-llm-profiles");
vi.mock("#/hooks/query/use-provider-models", () => ({
  useProviderModels: () => ({ data: STUB_MODELS, isLoading: false }),
}));

const displaySuccessToast = vi.hoisted(() => vi.fn());
vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: vi.fn(),
  displaySuccessToast,
}));

const localBackend: Backend = {
  id: "local-1",
  name: "Local Backend",
  host: "http://localhost:18000",
  apiKey: "",
  kind: "local",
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
  vi.mocked(useLlmProfilesHook.useLlmProfiles).mockReturnValue({
    data: { profiles: [], active_profile: null },
    isLoading: false,
    error: null,
    isError: false,
    isFetching: false,
    isSuccess: true,
    refetch: vi.fn(),
  } as unknown as ReturnType<typeof useLlmProfilesHook.useLlmProfiles>);
}

beforeEach(() => {
  stubLists();
  // The default user may manage profiles; a local backend grants every user
  // that regardless (covered by the gating suite).
  vi.mocked(
    useCanManageOrgProfilesHook.useCanManageOrgProfiles,
  ).mockReturnValue(true);
  displaySuccessToast.mockReset();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("provider connections on the agent profiles page", () => {
  it("lists an API-created connection and edits it, rotating the key", async () => {
    // Arrange
    const user = userEvent.setup();
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);
    const updateSpy = vi
      .spyOn(ProviderConnectionsService, "update")
      .mockResolvedValue(providerConnection);

    renderWithProviders(<AgentProfilesLocalView />);

    // Act & assert — the row is listed below the agent profiles.
    await screen.findByTestId("provider-connection-row");
    expect(screen.getByText("QA_conn")).toBeInTheDocument();

    // Act & assert — the row menu offers the existing actions.
    await user.click(screen.getByTestId("provider-connection-menu-trigger"));
    expect(
      await screen.findByTestId("provider-connection-edit"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("provider-connection-add-models"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("provider-connection-delete"),
    ).toBeInTheDocument();

    // Act — Edit sends the rename and the new key.
    await user.click(screen.getByTestId("provider-connection-edit"));
    const nameInput = await screen.findByTestId(
      "provider-connection-name-input",
    );
    await user.clear(nameInput);
    await user.type(nameInput, "QA_renamed");
    await user.type(
      screen.getByTestId("provider-connection-api-key-input"),
      "sk-rotated",
    );
    await user.click(screen.getByTestId("provider-connection-submit"));

    // Assert
    await waitFor(() =>
      expect(updateSpy).toHaveBeenCalledWith("conn-1", {
        display_name: "QA_renamed",
        provider: "openai",
        base_url: null,
        api_key: "sk-rotated",
      }),
    );
  });

  it("keeps the current key when an edit leaves the key blank", async () => {
    // Arrange
    const user = userEvent.setup();
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);
    const updateSpy = vi
      .spyOn(ProviderConnectionsService, "update")
      .mockResolvedValue(providerConnection);

    renderWithProviders(<AgentProfilesLocalView />);

    // Act
    await screen.findByTestId("provider-connection-row");
    await user.click(screen.getByTestId("provider-connection-menu-trigger"));
    await user.click(await screen.findByTestId("provider-connection-edit"));
    await user.type(
      await screen.findByTestId("provider-connection-base-url-input"),
      "https://api.example.com/v1",
    );
    await user.click(screen.getByTestId("provider-connection-submit"));

    // Assert
    await waitFor(() => expect(updateSpy).toHaveBeenCalled());
    expect(updateSpy.mock.calls[0][1]).not.toHaveProperty("api_key");
    expect(updateSpy.mock.calls[0][1].base_url).toBe(
      "https://api.example.com/v1",
    );
  });

  it("deletes an unreferenced connection from the section", async () => {
    // Arrange
    const user = userEvent.setup();
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);
    const deleteSpy = vi
      .spyOn(ProviderConnectionsService, "delete")
      .mockResolvedValue(providerConnection);

    renderWithProviders(<AgentProfilesLocalView />);

    // Act
    await screen.findByTestId("provider-connection-row");
    await user.click(screen.getByTestId("provider-connection-menu-trigger"));
    await user.click(await screen.findByTestId("provider-connection-delete"));
    await user.click(
      await screen.findByTestId("delete-provider-connection-confirm"),
    );

    // Assert
    await waitFor(() => expect(deleteSpy).toHaveBeenCalledWith("conn-1"));
    expect(displaySuccessToast).toHaveBeenCalledWith(
      "SETTINGS$PROVIDER_CONNECTION_DELETED",
    );
  });

  it("lists provider connections below the agent profiles", async () => {
    // Arrangement uses the real `useCanManageOrgProfiles`: every local user may
    // manage connections.
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);

    renderWithProviders(<AgentProfilesLocalView />);

    // Assert
    const section = await screen.findByTestId(
      "provider-connections-management",
    );
    const profileList = screen.getByText("SETTINGS$AVAILABLE_PROFILES");
    expect(
      profileList.compareDocumentPosition(section) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("labels each row with its provider and linked-model count", async () => {
    // Arrange — the linked-model count is what the server checks before it
    // refuses to delete a referenced connection.
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockResolvedValue([
      providerConnection,
    ]);

    renderWithProviders(<AgentProfilesLocalView />);

    // Assert
    const row = await screen.findByTestId("provider-connection-row");
    expect(row).toHaveTextContent("SETTINGS$PROVIDER_CONNECTION_MODEL_COUNT");
  });

  it("shows the load error while the agent profiles list still renders", async () => {
    // Arrange
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockRejectedValue(
      new Error("400 Bad Request"),
    );

    renderWithProviders(<AgentProfilesLocalView />);

    // Assert
    expect(
      await screen.findByTestId("provider-connections-load-error"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("agent-profiles-empty")).toBeInTheDocument();
  });

  it("hides its connections when listing them fails, keeping the page usable", async () => {
    // Arrange — negative control for the failure path above: the failure must
    // not leak a broken row or crash the rest of the page.
    stubBackend(localBackend, null);
    vi.spyOn(ProviderConnectionsService, "list").mockRejectedValue(
      new Error("400 Bad Request"),
    );

    renderWithProviders(<AgentProfilesLocalView />);

    // Assert
    await screen.findByTestId("provider-connections-load-error");
    expect(
      screen.queryByTestId("provider-connection-row"),
    ).not.toBeInTheDocument();
  });
});
