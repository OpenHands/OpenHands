import type { PropsWithChildren } from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import AgentProfilesService from "#/api/agent-profiles-service/agent-profiles-service.api";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import { NavigationProvider } from "#/context/navigation-context";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useChatInputLlmProfileState } from "#/hooks/use-chat-input-llm-profile-state";

// These cases run the real hooks and stub only the services under them. The
// instance config and the membership lookup are plain functions, so they are
// stubbed at their modules.
vi.mock("#/api/cloud/settings-service.api", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/api/cloud/settings-service.api")
  >()),
  fetchCloudIntegrationsConfig: async () => ({ deploymentMode: "cloud" }),
}));
vi.mock("#/api/cloud/organization-service.api", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/api/cloud/organization-service.api")
  >()),
  getCloudOrganizationMe: async () => ({
    orgId: "org-1",
    userId: "user-1",
    role: "admin",
    permissions: ["edit_org_settings"],
  }),
}));

const ORG_ID = "org-1";
const CONVERSATION_ID = "c1";
const AGENT_PROFILE_ID = "agent-profile-1";
const SHARED_MODEL = "openhands/shared-model";

const cloudBackend: Backend = {
  id: "cloud",
  name: "Cloud",
  host: "https://cloud.example.test",
  apiKey: "token",
  kind: "cloud",
};

const selectCloudBackend = () => {
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id, orgId: ORG_ID });
};

const llmProfile = (name: string, model = SHARED_MODEL) => ({
  name,
  model,
  base_url: null,
  api_key_set: true,
});

// A conversation's own profile list is sorted by name, so the sibling on the
// same model comes before the profile the agent profile runs.
const SIBLING = llmProfile("bot-reviewer");
const LAUNCHED = llmProfile("team-default");

const conversation = (llmModel = SHARED_MODEL) =>
  ({
    id: CONVERSATION_ID,
    title: "Conversation",
    created_at: new Date().toISOString(),
    llm_model: llmModel,
    conversation_url: "https://sandbox.example.test/api/conversations/c1",
    session_api_key: null,
    sandbox_status: "RUNNING",
    launched_agent_profile: { agent_profile_id: AGENT_PROFILE_ID, revision: 1 },
  }) as AppConversation;

/**
 * Stub the services behind an open conversation that was launched from an
 * agent profile whose LLM profile is {@link LAUNCHED}. Returns the agent
 * profile list stub.
 */
const stubServices = (
  loadedConversation: AppConversation,
  llmProfiles = [SIBLING, LAUNCHED],
) => {
  const profileList = { profiles: llmProfiles, active_profile: null };
  vi.spyOn(
    AgentServerConversationService,
    "batchGetAppConversations",
  ).mockResolvedValue([loadedConversation]);
  vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue(profileList);
  vi.spyOn(
    AgentServerConversationService,
    "listConversationLlmProfiles",
  ).mockResolvedValue(profileList);
  vi.spyOn(AgentServerConversationService, "getModelRouter").mockResolvedValue(
    null,
  );
  return vi.spyOn(AgentProfilesService, "listProfiles").mockResolvedValue({
    profiles: [
      {
        id: AGENT_PROFILE_ID,
        name: "team-agent",
        agent_kind: "openhands",
        revision: 1,
        llm_profile_ref: LAUNCHED.name,
        mcp_server_refs: null,
      },
    ],
    active_agent_profile_id: AGENT_PROFILE_ID,
  });
};

const renderState = (useRestOfPage: () => unknown = () => undefined) => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  const usePage = () => {
    useRestOfPage();
    return useChatInputLlmProfileState();
  };
  return renderHook(usePage, {
    wrapper: ({ children }: PropsWithChildren) => (
      <QueryClientProvider client={queryClient}>
        <ActiveBackendProvider>
          <NavigationProvider
            value={{
              currentPath: `/conversations/${CONVERSATION_ID}`,
              conversationId: CONVERSATION_ID,
              isNavigating: false,
              navigate: vi.fn(),
            }}
          >
            {children}
          </NavigationProvider>
        </ActiveBackendProvider>
      </QueryClientProvider>
    ),
  });
};

describe("useChatInputLlmProfileState in a conversation launched from an agent profile", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  it("names the agent profile's LLM on cloud when another profile shares its model", async () => {
    // Arrange
    selectCloudBackend();
    stubServices(conversation());

    // Act
    const { result } = renderState();

    // Assert
    await waitFor(() =>
      expect(result.current.currentProfileName).toBe(LAUNCHED.name),
    );
    expect(result.current.profiles).toEqual([LAUNCHED]);
  });

  it("names the profile on the running model on cloud when the agent profile's LLM uses another model", async () => {
    // Arrange
    const running = llmProfile("fallback", "openhands/other-model");
    selectCloudBackend();
    const listAgentProfiles = stubServices(conversation(running.model), [
      SIBLING,
      LAUNCHED,
      running,
    ]);

    // Act: the sidebar keeps the agent profile list loaded on every backend.
    const { result } = renderState(useAgentProfiles);

    // Assert
    await waitFor(() => expect(listAgentProfiles).toHaveResolved());
    await waitFor(() =>
      expect(result.current.currentProfileName).toBe(running.name),
    );
  });

  it("keeps matching by model on a local backend", async () => {
    // Arrange
    const listAgentProfiles = stubServices(conversation());

    // Act: the sidebar keeps the agent profile list loaded on every backend.
    const { result } = renderState(useAgentProfiles);

    // Assert
    await waitFor(() => expect(listAgentProfiles).toHaveResolved());
    await waitFor(() =>
      expect(result.current.currentProfileName).toBe(SIBLING.name),
    );
  });
});
