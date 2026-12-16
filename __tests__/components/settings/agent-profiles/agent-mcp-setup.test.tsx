import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import SettingsService from "#/api/settings-service/settings-service.api";
import { __resetActiveStoreForTests } from "#/api/backend-registry/active-store";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { AgentMcpSetup } from "#/components/features/settings/agent-profiles/agent-mcp-setup";
import { useSettings } from "#/hooks/query/use-settings";
import * as toastHandlers from "#/utils/custom-toast-handlers";
import type { MCPServerConfig } from "#/types/mcp-server";

const SERVER: MCPServerConfig = {
  id: "qa_toasts",
  type: "stdio",
  name: "qa_toasts",
  command: "node",
  args: ["server.mjs"],
  enabled: true,
};

function SetupOnceSettingsLoaded() {
  const { data } = useSettings();
  if (!data) return null;
  return <AgentMcpSetup servers={[SERVER]} />;
}

function renderSetup() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(<SetupOnceSettingsLoaded />, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={client}>
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    ),
  });
}

/** The shape the shared TypeScript client throws for a failed request. */
class HttpError extends Error {
  status: number;

  response: unknown;

  constructor(status: number, detail: string) {
    super(`HTTP request failed (${status}): ${JSON.stringify({ detail })}`);
    this.name = "HttpError";
    this.status = status;
    this.response = { detail };
  }
}

const notFound = () =>
  new HttpError(404, "MCP server 'qa_toasts' was not found");

describe("AgentMcpSetup", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
    __resetActiveStoreForTests();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
      ...MOCK_DEFAULT_USER_SETTINGS,
      agent_settings: {
        ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
        mcp_config: { qa_toasts: { command: "node", args: ["server.mjs"] } },
      },
    });
  });

  it("toasts the server's reason when the enable/disable toggle fails", async () => {
    vi.spyOn(SettingsService, "patchMcpServer").mockRejectedValue(notFound());
    const errorToast = vi
      .spyOn(toastHandlers, "displayErrorToast")
      .mockImplementation(() => {});

    renderSetup();
    const toggle = await screen.findByTestId("mcp-installed-toggle-qa_toasts");
    fireEvent.pointerEnter(toggle);
    fireEvent.click(toggle);

    await waitFor(() =>
      expect(errorToast).toHaveBeenCalledWith(
        "MCP server 'qa_toasts' was not found",
      ),
    );
    expect(errorToast).toHaveBeenCalledTimes(1);
  });

  it("shows no error when the toggle succeeds", async () => {
    const patch = vi
      .spyOn(SettingsService, "patchMcpServer")
      .mockResolvedValue(undefined as never);
    const errorToast = vi
      .spyOn(toastHandlers, "displayErrorToast")
      .mockImplementation(() => {});

    renderSetup();
    const toggle = await screen.findByTestId("mcp-installed-toggle-qa_toasts");
    fireEvent.pointerEnter(toggle);
    fireEvent.click(toggle);

    await waitFor(() => expect(patch).toHaveBeenCalledTimes(1));
    expect(patch.mock.calls[0][0]).toBe("qa_toasts");
    expect(errorToast).not.toHaveBeenCalled();
  });
});
