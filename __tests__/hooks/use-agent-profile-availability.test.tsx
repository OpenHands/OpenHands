import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";

const { config, activeBackend } = vi.hoisted(() => ({
  config: vi.fn(),
  activeBackend: { kind: "local" },
}));
vi.mock("#/hooks/query/use-cloud-integrations-config", () => ({
  useCloudIntegrationsConfig: () => config(),
}));
vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({ backend: activeBackend }),
}));

describe("useAgentProfileAvailability", () => {
  it.each([
    ["local or unknown backend", undefined, true],
    [
      "Cloud without the unified Agent Profiles flag",
      { deploymentMode: "cloud", isAgentProfilesEnabled: false },
      false,
    ],
    [
      "Cloud unified Agent Profiles enabled",
      {
        deploymentMode: "cloud",
        isAgentProfilesEnabled: false,
        isUnifiedAgentProfilesEnabled: true,
      },
      true,
    ],
    [
      "self-hosted unified Agent Profiles enabled",
      {
        deploymentMode: "self_hosted",
        isAgentProfilesEnabled: true,
        isUnifiedAgentProfilesEnabled: true,
      },
      true,
    ],
    [
      "self-hosted profiles disabled",
      { deploymentMode: "self_hosted", isAgentProfilesEnabled: false },
      false,
    ],
  ])("preserves selection policy for %s", (_name, data, expected) => {
    activeBackend.kind = data ? "cloud" : "local";
    config.mockReturnValue({ data });
    const { result } = renderHook(useAgentProfileAvailability);
    expect(result.current).toBe(expected);
  });

  it("recomputes when the connected backend configuration changes", () => {
    activeBackend.kind = "cloud";
    config.mockReturnValue({
      data: {
        deploymentMode: "self_hosted",
        isAgentProfilesEnabled: false,
        isUnifiedAgentProfilesEnabled: false,
      },
    });
    const { result, rerender } = renderHook(useAgentProfileAvailability);
    expect(result.current).toBe(false);
    config.mockReturnValue({ data: undefined, isError: true });
    rerender();
    expect(result.current).toBe(false);
  });
});
