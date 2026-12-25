import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { AgentProfilesManager } from "#/components/features/settings/agent-profiles/agent-profiles-manager";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { useChatInputProfileState } from "#/hooks/use-chat-input-profile-state";

// Mocked at the transport so the picker and the personal editor read the real
// Enterprise response through the cache they share.
const { callCloudProxy } = vi.hoisted(() => ({ callCloudProxy: vi.fn() }));
vi.mock("#/api/cloud/proxy", () => ({ callCloudProxy }));
vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({ data: undefined, isLoading: false }),
}));
vi.mock("#/hooks/mutation/use-create-conversation", () => ({
  useCreateConversation: () => ({ mutateAsync: vi.fn() }),
  CREATE_CONVERSATION_MUTATION_KEY: ["create-conversation"],
}));

const cloudBackend: Backend = {
  id: "enterprise",
  name: "Enterprise",
  host: "https://enterprise.example.test",
  apiKey: "",
  kind: "cloud",
};

const summary = (id: string, name: string, scope: "personal" | "org") => ({
  id,
  name,
  scope,
  agent_kind: "openhands",
  revision: 1,
  llm_profile_ref: "llm",
  mcp_server_refs: null,
});

let activeId: string;

const requests = () =>
  callCloudProxy.mock.calls.map(([{ method, path }]) => `${method} ${path}`);

function Picker() {
  const { profiles, currentProfileName, selectProfile } =
    useChatInputProfileState();
  return (
    <div data-testid="picker">
      <p data-testid="current-profile">{currentProfileName}</p>
      {profiles.map((profile) => (
        <button
          key={profile.id}
          type="button"
          onClick={() => selectProfile(profile)}
        >
          {profile.name}
        </button>
      ))}
    </div>
  );
}

const renderPickerAndEditor = () =>
  renderWithProviders(
    <ActiveBackendProvider>
      <Picker />
      <AgentProfilesManager />
    </ActiveBackendProvider>,
    { navigation: { conversationId: null } },
  );

const pickerOptions = () =>
  within(screen.getByTestId("picker"))
    .queryAllByRole("button")
    .map((button) => button.textContent);

describe("organization agent profiles in the New Chat picker", () => {
  beforeEach(() => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-a" });
    activeId = "personal-1";
    callCloudProxy.mockReset();
    callCloudProxy.mockImplementation(async ({ method, path }) => {
      if (method === "GET" && path === "/api/agent-profiles") {
        return {
          profiles: [
            summary("org-1", "Team", "org"),
            summary("personal-1", "Mine", "personal"),
          ],
          active_agent_profile_id: activeId,
          org_default_agent_profile_id: null,
        };
      }
      if (method === "POST" && path === "/api/agent-profiles/org-1/activate") {
        activeId = "org-1";
        return { id: "org-1", message: "ok", agent_settings_applied: false };
      }
      if (path === "/api/v1/web-client/config") {
        return {
          feature_flags: {
            deployment_mode: "self_hosted",
            enable_agent_profiles_page: true,
          },
        };
      }
      return {};
    });
  });

  afterEach(() => {
    __resetActiveStoreForTests();
  });

  it("offers both scopes while the editor lists only personal profiles", async () => {
    renderPickerAndEditor();

    await waitFor(() => expect(pickerOptions()).toEqual(["Mine", "Team"]));
    const rows = screen.getAllByTestId("agent-profile-row");
    expect(rows).toHaveLength(1);
    expect(rows[0]).toHaveTextContent("Mine");
  });

  it("names an organization profile that is already active", async () => {
    activeId = "org-1";
    renderPickerAndEditor();

    await waitFor(() =>
      expect(screen.getByTestId("current-profile")).toHaveTextContent("Team"),
    );
  });

  it("picks an organization profile through the member's own activation only", async () => {
    renderPickerAndEditor();
    fireEvent.click(await screen.findByRole("button", { name: "Team" }));

    await waitFor(() =>
      expect(screen.getByTestId("current-profile")).toHaveTextContent("Team"),
    );
    // The list is read again once the activation has settled.
    await waitFor(() =>
      expect(
        requests().filter((request) => request === "GET /api/agent-profiles")
          .length,
      ).toBeGreaterThan(2),
    );
    expect(requests().filter((request) => !request.startsWith("GET "))).toEqual(
      ["POST /api/agent-profiles/org-1/activate"],
    );
    // A name-keyed read is personal-scoped, so it would miss or misread it.
    expect(requests()).not.toContain(
      "GET /api/agent-profiles/Team?scope=personal",
    );
  });
});
