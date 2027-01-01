import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  deleteCloudAgentProfile,
  fetchCloudAgentProfileLaunchOptions,
  getCloudAgentProfile,
  listCloudAgentProfiles,
  renameCloudAgentProfile,
  saveCloudAgentProfile,
} from "#/api/cloud/agent-profiles-service.api";

const mocks = vi.hoisted(() => ({
  callCloudProxy: vi.fn(),
  backend: {
    id: "cloud",
    kind: "cloud" as const,
    host: "https://app.example.test",
    apiKey: "token",
  },
}));

vi.mock("#/api/backend-registry/active-store", () => ({
  getActiveBackend: () => ({ backend: mocks.backend }),
}));

vi.mock("#/api/cloud/proxy", () => ({
  callCloudProxy: mocks.callCloudProxy,
}));

describe("cloud agent profiles service", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("keeps organization profiles launchable while listing only personal ones to edit", async () => {
    mocks.callCloudProxy.mockResolvedValue({
      profiles: [
        { id: "org-1", name: "Team", scope: "org" },
        { id: "personal-1", name: "Mine", scope: "personal" },
      ],
      active_agent_profile_id: "org-1",
      org_default_agent_profile_id: "org-1",
    });

    const result = await listCloudAgentProfiles();

    expect(mocks.callCloudProxy).toHaveBeenCalledWith({
      backend: mocks.backend,
      method: "GET",
      path: "/api/agent-profiles",
    });
    expect(result.profiles).toEqual([
      { id: "personal-1", name: "Mine", scope: "personal" },
    ]);
    expect(result.launchable_profiles).toEqual([
      { id: "personal-1", name: "Mine", scope: "personal" },
      { id: "org-1", name: "Team", scope: "org" },
    ]);
    expect(result.active_agent_profile_id).toBe("org-1");
  });

  it("pins name-keyed cloud profile mutations to personal scope", async () => {
    mocks.callCloudProxy.mockResolvedValue({ name: "Mine", message: "ok" });

    await getCloudAgentProfile("Mine");
    await saveCloudAgentProfile("Mine", { agent_kind: "openhands" } as never);
    await deleteCloudAgentProfile("Mine");
    await renameCloudAgentProfile("Mine", "Mine 2");

    expect(mocks.callCloudProxy.mock.calls.map(([call]) => call.path)).toEqual([
      "/api/agent-profiles/Mine?scope=personal",
      "/api/agent-profiles/Mine?scope=personal",
      "/api/agent-profiles/Mine?scope=personal",
      "/api/agent-profiles/Mine/rename?scope=personal",
    ]);
  });

  it("fetches launch options from the cloud app api", async () => {
    const options = {
      llm_profiles: [],
      mcp_servers: [],
      secrets: [],
      capabilities: { agent_profile_scope: "personal" },
    };
    mocks.callCloudProxy.mockResolvedValue(options);

    await expect(fetchCloudAgentProfileLaunchOptions()).resolves.toBe(options);
    expect(mocks.callCloudProxy).toHaveBeenCalledWith({
      backend: mocks.backend,
      method: "GET",
      path: "/api/agent-profiles/launch-options",
    });
  });
});
