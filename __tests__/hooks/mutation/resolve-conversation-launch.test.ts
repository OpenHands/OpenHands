import * as activeStore from "#/api/backend-registry/active-store";
import { QueryClient } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  launchConversation,
  resolveConversationLaunch,
} from "#/hooks/mutation/resolve-conversation-launch";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import AutomationService from "#/api/automation-service/automation-service.api";
import { SUBSCRIPTION_LOGIN_REQUIRED_ERROR } from "#/api/agent-server-adapter";

const {
  listAgentProfiles,
  getAgentProfile,
  listLlmProfiles,
  getLlmProfile,
  getOpenAIStatus,
  migrate,
} = vi.hoisted(() => ({
  listAgentProfiles: vi.fn(),
  getAgentProfile: vi.fn(),
  listLlmProfiles: vi.fn(),
  getLlmProfile: vi.fn(),
  getOpenAIStatus: vi.fn(),
  migrate: vi.fn(),
}));

const projectsOn = vi.hoisted(() => vi.fn(async () => false));
vi.mock("#/hooks/query/use-experimental-features", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/hooks/query/use-experimental-features")
  >()),
  isExperimentalFeatureOn: projectsOn,
}));

vi.mock("#/hooks/use-migrate-default-agent-profile", () => ({
  ensureDefaultAgentProfileMigrated: migrate,
}));

vi.mock("#/api/agent-profiles-service/agent-profiles-service.api", () => ({
  __esModule: true,
  default: { listProfiles: listAgentProfiles, getProfile: getAgentProfile },
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME: "default",
}));
vi.mock("#/api/profiles-service/profiles-service.api", () => ({
  __esModule: true,
  default: { listProfiles: listLlmProfiles, getProfile: getLlmProfile },
}));
vi.mock("#/api/llm-subscription-service", () => ({
  __esModule: true,
  default: { getOpenAIStatus },
}));

const REVIEWER = {
  id: "profile-1",
  name: "reviewer",
  agent_kind: "openhands",
  revision: 1,
  llm_profile_ref: "slow",
  mcp_server_refs: null,
};
const DEFAULT = {
  id: "profile-default",
  name: "default",
  agent_kind: "openhands",
  revision: 1,
  llm_profile_ref: "slow",
  mcp_server_refs: null,
};
const CLAUDE = {
  id: "profile-2",
  name: "claude",
  agent_kind: "acp",
  revision: 1,
  llm_profile_ref: null,
  mcp_server_refs: null,
};
const NO_LLM = {
  id: "profile-3",
  name: "no-llm",
  agent_kind: "openhands",
  revision: 1,
  llm_profile_ref: null,
  mcp_server_refs: null,
};
const AGENT_PROFILES = [REVIEWER, CLAUDE, DEFAULT, NO_LLM];

function arrange({
  activeId = null as string | null,
  activeLlm = "slow" as string | null,
  detail = {} as Record<string, unknown>,
} = {}) {
  listAgentProfiles.mockResolvedValue({
    profiles: AGENT_PROFILES,
    active_agent_profile_id: activeId,
  });
  listLlmProfiles.mockResolvedValue({
    profiles: [{ name: "slow" }, { name: "fast" }],
    active_profile: activeLlm,
  });
  migrate.mockResolvedValue(true);
  getAgentProfile.mockImplementation(async (name: string) => ({
    name,
    profile: {
      ...AGENT_PROFILES.find((p) => p.name === name),
      ...detail,
    },
  }));
}

function launch(
  options: {
    agentProfileId?: string;
    llmProfile?: string;
    isCloud?: boolean;
  } = {},
) {
  return resolveConversationLaunch({
    queryClient: new QueryClient(),
    backendId: "local-1",
    orgId: null,
    isCloud: false,
    ...options,
  });
}

describe("a launch from a project's agent profile", () => {
  const COORDINATOR = {
    ...REVIEWER,
    id: "profile-coord",
    name: "project-coordinator",
  };
  const arrangeCoordinatorActive = () => {
    arrange({ activeId: "profile-coord" });
    listAgentProfiles.mockResolvedValue({
      profiles: [REVIEWER, CLAUDE, DEFAULT, COORDINATOR],
      active_agent_profile_id: "profile-coord",
    });
  };

  afterEach(() => {
    projectsOn.mockReset();
    projectsOn.mockResolvedValue(false);
  });

  it("is refused for a normal chat while Projects is on", async () => {
    arrangeCoordinatorActive();
    projectsOn.mockResolvedValue(true);
    await expect(launch()).rejects.toThrow(
      "CONVERSATION$PROJECT_AGENT_PROFILE_RESERVED",
    );
  });

  it("goes ahead while Projects is off", async () => {
    arrangeCoordinatorActive();
    projectsOn.mockResolvedValue(false);
    await expect(launch()).resolves.toMatchObject({
      agentProfileId: "profile-coord",
    });
  });

  it("never asks about Projects for any other profile", async () => {
    arrange({ activeId: "profile-1" });
    projectsOn.mockResolvedValue(true);
    await expect(launch()).resolves.toMatchObject({
      agentProfileId: "profile-1",
    });
    expect(projectsOn).not.toHaveBeenCalled();
  });
});

describe("resolveConversationLaunch", () => {
  afterEach(() => vi.resetAllMocks());

  it("runs the requested LLM on the picked profile", async () => {
    arrange();

    await expect(
      launch({ agentProfileId: "profile-1", llmProfile: "fast" }),
    ).resolves.toMatchObject({
      agentProfileId: "profile-1",
      llmProfileOverride: "fast",
      llmProfile: "fast",
    });
  });

  it("runs the requested LLM on a profile that names no LLM of its own", async () => {
    arrange();

    await expect(
      launch({ agentProfileId: "profile-3", llmProfile: "fast" }),
    ).resolves.toMatchObject({
      agentProfileId: "profile-3",
      llmProfileOverride: "fast",
      llmProfile: "fast",
    });
  });

  it("runs the requested LLM on default instead of the active LLM profile", async () => {
    arrange({ activeLlm: "slow" });

    await expect(
      launch({ agentProfileId: "profile-default", llmProfile: "fast" }),
    ).resolves.toMatchObject({
      llmProfileOverride: "fast",
      llmProfile: "fast",
    });
  });

  it("runs the active agent profile's own LLM on an implicit launch", async () => {
    arrange({ activeId: "profile-1", activeLlm: "fast" });

    const result = await launch();

    expect(result).toMatchObject({
      agentProfileId: "profile-1",
      llmProfile: "slow",
    });
    expect(result.llmProfileOverride).toBeUndefined();
  });

  it("runs default on the active LLM profile on an implicit launch", async () => {
    arrange({ activeId: "profile-default", activeLlm: "fast" });

    await expect(launch()).resolves.toMatchObject({
      llmProfileOverride: "fast",
      llmProfile: "fast",
    });
  });

  it("keeps an explicit pick on its own LLM", async () => {
    arrange({ activeLlm: "fast" });

    const result = await launch({ agentProfileId: "profile-1" });

    expect(result).toMatchObject({ llmProfile: "slow" });
    expect(result.llmProfileOverride).toBeUndefined();
  });

  it("runs default on the active LLM profile even when picked", async () => {
    arrange({ activeLlm: "fast" });

    await expect(
      launch({ agentProfileId: "profile-default" }),
    ).resolves.toMatchObject({
      llmProfileOverride: "fast",
      llmProfile: "fast",
    });
  });

  it("refuses a local launch when no profile is active", async () => {
    arrange();

    await expect(launch()).rejects.toThrow(
      "CONVERSATION$NO_ACTIVE_AGENT_PROFILE",
    );
  });

  it("lets Cloud launch its own default when no profile is active", async () => {
    arrange();

    await expect(launch({ isCloud: true })).resolves.toEqual({});
    expect(getAgentProfile).not.toHaveBeenCalled();
  });

  it.each([
    [
      "enabled with a router",
      { enable_classify_and_switch_llm_tool: true, meta_profile_ref: "router" },
      true,
    ],
    [
      "enabled without a name, so the first router",
      { enable_classify_and_switch_llm_tool: true, meta_profile_ref: null },
      true,
    ],
    [
      "disabled",
      {
        enable_classify_and_switch_llm_tool: false,
        meta_profile_ref: "router",
      },
      false,
    ],
  ])(
    "reports the profile's router when the routing tool is %s",
    async (_case, detail, expected) => {
      arrange({ activeId: "profile-1", detail });

      await expect(launch()).resolves.toMatchObject({
        profileHasRouter: expected,
      });
    },
  );

  it("reports the ACP profile's server for the conversation tag", async () => {
    arrange({ activeId: "profile-2", detail: { acp_server: "claude-code" } });

    await expect(launch()).resolves.toMatchObject({
      agentProfileId: "profile-2",
      agentProfileKind: "acp",
      acpServer: "claude-code",
      profileHasRouter: false,
    });
  });

  it("reads the profiles only after the default-profile migration settles", async () => {
    arrange({ activeId: "profile-1" });
    let finishMigration = () => {};
    migrate.mockReturnValue(
      new Promise<true>((resolve) => {
        finishMigration = () => resolve(true);
      }),
    );

    const pending = launch();
    await Promise.resolve();
    expect(listAgentProfiles).not.toHaveBeenCalled();

    finishMigration();
    await expect(pending).resolves.toMatchObject({
      agentProfileId: "profile-1",
    });
  });

  it("fails a local launch when the migration fails, and skips it on Cloud", async () => {
    arrange({ activeId: "profile-1" });
    migrate.mockRejectedValue(new Error("offline"));

    await expect(launch()).rejects.toThrow("offline");
    expect(listAgentProfiles).not.toHaveBeenCalled();

    migrate.mockClear();
    await launch({ isCloud: true });
    expect(migrate).not.toHaveBeenCalled();
  });

  it("still launches the profile when its detail cannot be read", async () => {
    arrange({ activeId: "profile-1" });
    getAgentProfile.mockRejectedValue(new Error("boom"));

    await expect(launch()).resolves.toMatchObject({
      agentProfileId: "profile-1",
      profileHasRouter: false,
    });
  });

  it("launches Cloud's own default when the profile's LLM profile is gone", async () => {
    arrange({ activeId: "profile-1" });
    listLlmProfiles.mockResolvedValue({
      profiles: [{ name: "fast" }],
      active_profile: "fast",
    });

    await expect(launch({ isCloud: true })).resolves.toEqual({});
  });

  it("keeps a secret-restricted profile on Cloud even when its LLM profile is gone", async () => {
    arrange({ activeId: "profile-1", detail: { secret_refs: [] } });
    listLlmProfiles.mockResolvedValue({
      profiles: [{ name: "fast" }],
      active_profile: "fast",
    });

    await expect(launch({ isCloud: true })).resolves.toMatchObject({
      agentProfileId: "profile-1",
    });
  });

  it("launches the profile on Cloud when its LLM profile exists", async () => {
    arrange({ activeId: "profile-1" });

    await expect(launch({ isCloud: true })).resolves.toEqual({
      agentProfileId: "profile-1",
      agentProfileKind: "openhands",
      llmProfile: "slow",
    });
    expect(getAgentProfile).not.toHaveBeenCalled();
  });

  it("launches the profile on Cloud with the requested LLM even when its own is gone", async () => {
    arrange({ activeId: "profile-1" });
    listLlmProfiles.mockResolvedValue({
      profiles: [{ name: "fast" }],
      active_profile: "fast",
    });

    await expect(
      launch({ isCloud: true, llmProfile: "fast" }),
    ).resolves.toMatchObject({
      agentProfileId: "profile-1",
      llmProfile: "fast",
    });
  });
});

describe("launchConversation", () => {
  afterEach(() => vi.restoreAllMocks());

  it("does not create in a different environment after awaiting profiles", async () => {
    const original = activeStore.getActiveBackend();
    const active = vi
      .spyOn(activeStore, "getActiveBackend")
      .mockReturnValue(original);
    let finish!: (value: {
      profiles: [];
      active_agent_profile_id: null;
    }) => void;
    listAgentProfiles.mockReturnValue(
      new Promise((resolve) => {
        finish = resolve;
      }),
    );
    const create = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );
    const result = launchConversation(
      {
        queryClient: new QueryClient(),
        backendId: original.backend.id,
        orgId: original.orgId,
        isCloud: true,
      },
      {},
    );
    active.mockReturnValue({ ...original, orgId: "different-org" });
    finish({ profiles: [], active_agent_profile_id: null });
    await expect(result).rejects.toThrow(
      "CONVERSATION$START_ENVIRONMENT_CHANGED",
    );
    expect(create).not.toHaveBeenCalled();
  });

  it("refuses to launch on a subscription LLM that isn't connected", async () => {
    arrange({ activeId: "profile-1", activeLlm: "slow" });
    getLlmProfile.mockResolvedValue({
      name: "slow",
      config: { model: "openai/gpt-5", auth_type: "subscription" },
    });
    getOpenAIStatus.mockResolvedValue({ connected: false });
    const create = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );

    await expect(
      launchConversation(
        {
          queryClient: new QueryClient(),
          backendId: "local-1",
          orgId: null,
          isCloud: false,
        },
        {},
      ),
    ).rejects.toThrow(SUBSCRIPTION_LOGIN_REQUIRED_ERROR);
    expect(getLlmProfile).toHaveBeenCalledWith("slow");
    expect(create).not.toHaveBeenCalled();
  });

  it("checks the explicitly requested LLM for subscription readiness", async () => {
    arrange({ activeId: "profile-1", activeLlm: "slow" });
    getLlmProfile.mockResolvedValue({
      name: "fast",
      config: { model: "openai/gpt-5", auth_type: "subscription" },
    });
    getOpenAIStatus.mockResolvedValue({ connected: false });
    const create = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );

    await expect(
      launchConversation(
        {
          queryClient: new QueryClient(),
          backendId: "local-1",
          orgId: null,
          isCloud: false,
          llmProfile: "fast",
        },
        {},
      ),
    ).rejects.toThrow(SUBSCRIPTION_LOGIN_REQUIRED_ERROR);
    expect(getLlmProfile).toHaveBeenCalledWith("fast");
    expect(create).not.toHaveBeenCalled();
  });

  describe("automation setup conversations", () => {
    const DATA_CENTER_CAPABILITIES = {
      ready: true,
      triggerKinds: ["cron", "event"],
      eventSources: ["bitbucket_data_center", "jira_dc"],
      eventTypes: [],
      eventTypesBySource: {
        bitbucket_data_center: ["pr:opened"],
        jira_dc: ["jira:issue_updated"],
      },
      triggers: {},
      features: [],
    };

    function arrangeCloudDefaultLaunch() {
      arrange({ activeId: null });
      const active = activeStore.getActiveBackend();
      const create = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockResolvedValue({ id: "task-1" } as never);
      const getCapabilities = vi.spyOn(AutomationService, "getCapabilities");
      const context = {
        queryClient: new QueryClient(),
        backendId: active.backend.id,
        orgId: active.orgId,
        isCloud: true,
      };
      return { create, getCapabilities, context };
    }

    it("tells the setup assistant what the automation service supports", async () => {
      const { create, getCapabilities, context } = arrangeCloudDefaultLaunch();
      getCapabilities.mockResolvedValue(DATA_CENTER_CAPABILITIES);

      await launchConversation(context, {
        initialUserMsg: "Review every pull request in ENG/payments",
        automationSetup: true,
      });

      expect(create).toHaveBeenCalledWith(
        expect.objectContaining({
          automationSetup: true,
          automationSetupCapabilities: DATA_CENTER_CAPABILITIES,
        }),
      );
    });

    it("still starts the setup conversation when the service cannot be asked", async () => {
      const { create, getCapabilities, context } = arrangeCloudDefaultLaunch();
      getCapabilities.mockRejectedValue(new Error("404"));

      await launchConversation(context, { automationSetup: true });

      expect(create).toHaveBeenCalledWith(
        expect.objectContaining({ automationSetupCapabilities: null }),
      );
    });

    it("does not ask the automation service for an ordinary conversation", async () => {
      const { create, getCapabilities, context } = arrangeCloudDefaultLaunch();

      await launchConversation(context, { initialUserMsg: "Hello" });

      expect(getCapabilities).not.toHaveBeenCalled();
      expect(create).toHaveBeenCalledWith(
        expect.not.objectContaining({
          automationSetupCapabilities: expect.anything(),
        }),
      );
    });
  });
});
