import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { MCPServerConfig } from "#/types/mcp-server";
import { I18nKey } from "#/i18n/declaration";

const mocks = vi.hoisted(() => ({
  updateServer: vi.fn(),
  displayErrorToast: vi.fn(),
}));

vi.mock("#/hooks/mutation/use-update-mcp-server", () => ({
  useUpdateMcpServer: () => ({ mutate: mocks.updateServer }),
}));

vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: mocks.displayErrorToast,
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

vi.mock("#/components/features/mcp-page", () => ({
  CustomServerEditor: () => null,
  InstallServerModal: () => null,
  MarketplaceSection: () => null,
  InstalledServersSection: ({
    servers,
    onToggleEnabled,
  }: {
    servers: MCPServerConfig[];
    onToggleEnabled: (server: MCPServerConfig, enabled: boolean) => void;
  }) => (
    <button
      type="button"
      data-testid="toggle-server"
      onClick={() => onToggleEnabled(servers[0], false)}
    >
      toggle
    </button>
  ),
}));

import { AgentMcpSetup } from "#/components/features/settings/agent-profiles/agent-mcp-setup";

const SERVER: MCPServerConfig = {
  id: "github",
  type: "shttp",
  name: "github",
  url: "https://mcp.example/github",
  enabled: true,
};

describe("AgentMcpSetup", () => {
  beforeEach(() => {
    mocks.updateServer.mockReset();
    mocks.displayErrorToast.mockReset();
  });

  it("shows an error toast when toggling an MCP server fails", async () => {
    const user = userEvent.setup();
    render(<AgentMcpSetup servers={[SERVER]} />);

    await user.click(screen.getByTestId("toggle-server"));

    expect(mocks.updateServer).toHaveBeenCalledWith(
      { serverId: "github", server: { ...SERVER, enabled: false } },
      expect.objectContaining({ onError: expect.any(Function) }),
    );

    const options = mocks.updateServer.mock.calls[0][1] as {
      onError: (error: unknown) => void;
    };
    options.onError(new Error("MCP server is unavailable"));

    expect(mocks.displayErrorToast).toHaveBeenCalledWith(
      "MCP server is unavailable",
    );
  });

  it("shows the generic error toast when the failure has no message", async () => {
    const user = userEvent.setup();
    render(<AgentMcpSetup servers={[SERVER]} />);

    await user.click(screen.getByTestId("toggle-server"));

    const options = mocks.updateServer.mock.calls[0][1] as {
      onError: (error: unknown) => void;
    };
    options.onError(new Error(""));

    expect(mocks.displayErrorToast).toHaveBeenCalledWith(I18nKey.ERROR$GENERIC);
  });
});
