import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import SettingsService from "#/api/settings-service/settings-service.api";
import { FlavorRecommendedConnectors } from "#/components/features/flavors/flavor-recommended-connectors";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import type { SettingsValue } from "#/types/settings";

function setMount(mount?: string) {
  const globals = window as unknown as Record<string, unknown>;
  if (mount) globals.__AGENT_CANVAS_MOUNT__ = mount;
  else delete globals.__AGENT_CANVAS_MOUNT__;
}

function haveServers(mcpConfig: { [server: string]: SettingsValue }) {
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
    ...MOCK_DEFAULT_USER_SETTINGS,
    agent_settings: {
      ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
      mcp_config: mcpConfig,
    },
  });
}

function renderConnectors() {
  return render(<FlavorRecommendedConnectors />, {
    wrapper: ({ children }) => (
      <QueryClientProvider
        client={
          new QueryClient({ defaultOptions: { queries: { retry: false } } })
        }
      >
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    ),
  });
}

describe("FlavorRecommendedConnectors", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => setMount());

  it("opens the connector's own connect screen from Connect", async () => {
    // Arrange
    setMount("/finance");
    haveServers({});
    renderConnectors();
    const row = await screen.findByTestId("flavor-connector-quickbooks");

    // Act
    await userEvent.click(
      within(row).getByRole("button", { name: "FLAVOR$CONNECT" }),
    );

    // Assert
    expect(within(row).getByText("QuickBooks")).toBeInTheDocument();
    expect(await screen.findByTestId("mcp-install-modal")).toBeInTheDocument();
  });

  it("shows a connector the user has connected as connected", async () => {
    // Arrange
    setMount("/finance");
    haveServers({
      "quickbooks-online": {
        command: "npx",
        args: ["-y", "github:intuit/quickbooks-online-mcp-server"],
        env: {},
      },
    });

    // Act
    renderConnectors();

    // Assert
    const row = await screen.findByTestId("flavor-connector-quickbooks");
    expect(
      await within(row).findByText("STATUS$CONNECTED"),
    ).toBeInTheDocument();
    expect(within(row).queryByRole("button")).not.toBeInTheDocument();
  });

  it("marks a connector that cannot be connected yet, without a button", async () => {
    // Arrange
    setMount("/finance");
    haveServers({});

    // Act
    renderConnectors();

    // Assert
    const row = await screen.findByTestId("flavor-connector-google-drive");
    expect(within(row).getByText("FLAVOR$COMING_SOON")).toBeInTheDocument();
    expect(within(row).queryByRole("button")).not.toBeInTheDocument();
  });

  it("shows nothing where no flavor recommends connectors", () => {
    // Arrange
    haveServers({});

    // Act
    const { container } = renderConnectors();

    // Assert
    expect(container).toBeEmptyDOMElement();
  });
});
