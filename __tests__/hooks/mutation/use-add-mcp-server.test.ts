import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import SettingsService from "#/api/settings-service/settings-service.api";
import MarketplacesService from "#/api/marketplaces-service";
import { SUPER_ADMIN_SETUP_STEP_EVENT } from "#/components/features/setup-guide/super-admin-setup-step-event";
import { useAddMcpServer } from "#/hooks/mutation/use-add-mcp-server";
import { SUPER_ADMIN_SETUP_QUERY_KEYS } from "#/hooks/query/query-keys";

const syncMocks = vi.hoisted(() => ({
  updateDefaultAgentProfile: vi.fn(),
  updateEveryAgentProfile: vi.fn(),
}));
vi.mock("#/hooks/mutation/sync-agent-profiles", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/hooks/mutation/sync-agent-profiles")
  >()),
  ...syncMocks,
}));

const useSettingsMock = vi.fn();
vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => useSettingsMock(),
}));

const createWrapper = () => {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return function Wrapper({ children }: { children: React.ReactNode }) {
    return React.createElement(QueryClientProvider, { client }, children);
  };
};

describe("useAddMcpServer", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useSettingsMock.mockReturnValue({
      data: {
        mcp_config: {
          github: {
            transport: "http",
            url: "https://github.example/mcp",
            auth: { strategy: "bearer", value: "**********" },
          },
        },
      },
    });
  });

  it("leaves agent profiles alone: default loads every switched-on server", async () => {
    vi.clearAllMocks();
    vi.spyOn(SettingsService, "createMcpServer").mockResolvedValue(true);
    const { result } = renderHook(() => useAddMcpServer(), {
      wrapper: createWrapper(),
    });

    await result.current.mutateAsync({
      id: "",
      type: "shttp",
      name: "docs",
      url: "https://docs.example/mcp",
    });

    expect(syncMocks.updateDefaultAgentProfile).not.toHaveBeenCalled();
    expect(syncMocks.updateEveryAgentProfile).not.toHaveBeenCalled();
  });

  it("adds only one named entry and leaves siblings out of the mutation", async () => {
    const createSpy = vi
      .spyOn(SettingsService, "createMcpServer")
      .mockResolvedValue(true);
    const fetchEncryptedSpy = vi.spyOn(SettingsService, "fetchSettingsFromApi");
    const { result } = renderHook(() => useAddMcpServer(), {
      wrapper: createWrapper(),
    });

    await result.current.mutateAsync({
      id: "",
      type: "shttp",
      name: "docs",
      url: "https://docs.example/mcp",
    });

    expect(createSpy).toHaveBeenCalledOnce();
    expect(createSpy).toHaveBeenCalledWith("docs", {
      transport: "http",
      url: "https://docs.example/mcp",
    });
    expect(fetchEncryptedSpy).not.toHaveBeenCalled();
  });

  it("allocates a deterministic suffix without overwriting an existing key", async () => {
    useSettingsMock.mockReturnValue({
      data: {
        mcp_config: {
          slack: { transport: "stdio", command: "npx" },
        },
      },
    });
    const createSpy = vi
      .spyOn(SettingsService, "createMcpServer")
      .mockResolvedValue(true);
    const { result } = renderHook(() => useAddMcpServer(), {
      wrapper: createWrapper(),
    });

    await result.current.mutateAsync({
      id: "",
      type: "stdio",
      name: "slack",
      command: "npx",
    });

    expect(createSpy).toHaveBeenCalledWith("slack_1", {
      transport: "stdio",
      command: "npx",
    });
  });

  it("marks the Super Admin setup guide's progress stale after adding a server", async () => {
    vi.spyOn(SettingsService, "createMcpServer").mockResolvedValue(true);
    const client = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
    const setupStateKey = SUPER_ADMIN_SETUP_QUERY_KEYS.state("cloud-1", 0);
    client.setQueryData(setupStateKey, { guide_steps: { mcp_server: false } });
    const { result } = renderHook(() => useAddMcpServer(), {
      wrapper: ({ children }: { children: React.ReactNode }) =>
        React.createElement(QueryClientProvider, { client }, children),
    });

    await result.current.mutateAsync({
      id: "",
      type: "shttp",
      name: "docs",
      url: "https://docs.example/mcp",
    });

    expect(client.getQueryState(setupStateKey)?.isInvalidated).toBe(true);
  });

  it("tells the Super Admin setup guide that a server was added", async () => {
    vi.spyOn(SettingsService, "createMcpServer").mockResolvedValue(true);
    const onSetupStep = vi.fn();
    window.addEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
    const { result } = renderHook(() => useAddMcpServer(), {
      wrapper: createWrapper(),
    });

    await result.current.mutateAsync({
      id: "",
      type: "shttp",
      name: "docs",
      url: "https://docs.example/mcp",
    });

    expect(onSetupStep).toHaveBeenCalledTimes(1);
    expect((onSetupStep.mock.calls[0][0] as CustomEvent).detail).toEqual({
      id: "add-integration",
    });
    window.removeEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
  });

  it("also tells the setup guide that Git is connected for a Git provider's server", async () => {
    vi.spyOn(SettingsService, "createMcpServer").mockResolvedValue(true);
    const onSetupStep = vi.fn();
    window.addEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
    const { result } = renderHook(() => useAddMcpServer(), {
      wrapper: createWrapper(),
    });

    await result.current.mutateAsync({
      id: "",
      type: "shttp",
      name: "github",
      url: "https://api.githubcopilot.com/mcp/",
    });

    expect(
      onSetupStep.mock.calls.map(
        ([event]) => (event as CustomEvent<{ id: string }>).detail.id,
      ),
    ).toEqual(["add-integration", "connect-git"]);
    window.removeEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
  });

  it("fails instead of reporting a successful install before settings load", async () => {
    useSettingsMock.mockReturnValue({ data: undefined });
    const createSpy = vi.spyOn(SettingsService, "createMcpServer");
    const { result } = renderHook(() => useAddMcpServer(), {
      wrapper: createWrapper(),
    });

    await expect(
      result.current.mutateAsync({
        id: "",
        type: "stdio",
        name: "filesystem",
        command: "npx",
      }),
    ).rejects.toThrow("MCP settings are still loading");
    expect(createSpy).not.toHaveBeenCalled();
  });
  it("installs a server from a marketplace through the marketplace", async () => {
    const create = vi.spyOn(SettingsService, "createMcpServer");
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockResolvedValue();
    const { result } = renderHook(
      () => useAddMcpServer({ marketplace: "acme", name: "docs-mcp" }),
      { wrapper: createWrapper() },
    );

    await result.current.mutateAsync({
      id: "",
      type: "shttp",
      name: "docs",
      url: "https://docs.example/mcp",
    });

    expect(create).not.toHaveBeenCalled();
    expect(install).toHaveBeenCalledWith("acme", {
      kind: "mcp",
      name: "docs-mcp",
      settings_key: "docs",
      mcp_server: expect.objectContaining({ url: "https://docs.example/mcp" }),
    });
  });

  it("reports the marketplace's refusal instead of saving the server", async () => {
    const create = vi.spyOn(SettingsService, "createMcpServer");
    vi.spyOn(MarketplacesService, "installEntry").mockRejectedValue(
      new Error("trust marketplace 'acme' to install it"),
    );
    const { result } = renderHook(
      () => useAddMcpServer({ marketplace: "acme", name: "local-mcp" }),
      { wrapper: createWrapper() },
    );

    await expect(
      result.current.mutateAsync({
        id: "",
        type: "stdio",
        name: "local",
        command: "npx",
        args: ["-y", "local-mcp"],
      }),
    ).rejects.toThrow("trust marketplace");
    expect(create).not.toHaveBeenCalled();
  });
});
