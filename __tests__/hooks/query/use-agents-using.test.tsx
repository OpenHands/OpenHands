import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import AgentProfilesService from "#/api/agent-profiles-service/agent-profiles-service.api";
import {
  useAgentsUsing,
  type AgentItemKind,
} from "#/hooks/query/use-agents-using";

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: { id: "b1", kind: "local" },
    orgId: null,
  }),
}));

const PROFILES: Record<string, Record<string, unknown>> = {
  reviewer: {
    agent_kind: "openhands",
    llm_profile_ref: "fast",
    available_llm_profile_refs: ["fast", "smart"],
    mcp_server_refs: ["github"],
    secret_refs: ["TOKEN"],
    enable_classify_and_switch_llm_tool: true,
    meta_profile_ref: "router",
  },
  // Takes every server and secret, and stores a router it doesn't use.
  everything: {
    agent_kind: "openhands",
    llm_profile_ref: "fast",
    available_llm_profile_refs: "all",
    mcp_server_refs: null,
    secret_refs: null,
    enable_classify_and_switch_llm_tool: false,
    meta_profile_ref: "router",
  },
  codex: {
    agent_kind: "acp",
    mcp_server_refs: ["github"],
    secret_refs: ["TOKEN"],
  },
};

describe("useAgentsUsing", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(AgentProfilesService, "listProfiles").mockResolvedValue({
      profiles: Object.keys(PROFILES).map((name) => ({ name })),
      active_agent_profile_id: null,
    } as never);
    vi.spyOn(AgentProfilesService, "getProfile").mockImplementation(
      async (name) => ({ name, profile: { name, ...PROFILES[name] } }) as never,
    );
  });

  it.each<[AgentItemKind, string, string[]]>([
    ["llm", "fast", ["reviewer", "everything"]],
    ["llm", "smart", ["reviewer"]],
    ["mcp", "github", ["reviewer", "codex"]],
    ["secret", "TOKEN", ["reviewer", "codex"]],
    ["router", "router", ["reviewer"]],
  ])("names the agents that pick the %s %s", async (kind, name, expected) => {
    const queryClient = new QueryClient();
    const { result } = renderHook(() => useAgentsUsing(kind, name), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      ),
    });

    await waitFor(() => expect(result.current).toEqual(expected));
  });
});
