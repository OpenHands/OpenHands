import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import type {
  CanvasExtensionHost,
  InstalledCanvasExtensionInfo,
} from "#/types/canvas-extension";
import {
  CanvasExtensionsRuntimeProvider,
  useCanvasExtensionsRuntime,
} from "./canvas-extensions-runtime";
import { CanvasExtensionConversationPanel } from "./canvas-extension-conversation-panel";

const backend: Backend = {
  id: "extension-backend",
  name: "Extension backend",
  host: "http://127.0.0.1:8000",
  apiKey: "test-key",
  kind: "local",
};

const extension: InstalledCanvasExtensionInfo = {
  name: "game-studio",
  version: "0.1.0",
  enabled: true,
  source: "github:example/apps",
  installed_at: "2026-12-01T00:00:00Z",
  install_path: "/tmp/game-studio",
};

const TAB = "app:game-studio:play";

type Activate = (host: CanvasExtensionHost) => void | (() => void);

function PanelsProbe() {
  const { conversationPanels, errors } = useCanvasExtensionsRuntime();
  return (
    <div>
      <span data-testid="panel-tabs">
        {conversationPanels
          .map((panel) => `${panel.tab}=${panel.title}`)
          .join(",")}
      </span>
      <span data-testid="runtime-error">{errors.get(extension.name)}</span>
    </div>
  );
}

function renderPanel(activate: Activate, conversationId = "conv-1") {
  const moduleLoader = vi.fn().mockResolvedValue({ activate });
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const tree = (id: string) => (
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>
        <MemoryRouter>
          <CanvasExtensionsRuntimeProvider moduleLoader={moduleLoader}>
            <PanelsProbe />
            <CanvasExtensionConversationPanel tab={TAB} conversationId={id} />
          </CanvasExtensionsRuntimeProvider>
        </MemoryRouter>
      </ActiveBackendProvider>
    </QueryClientProvider>
  );
  const rendered = render(tree(conversationId));
  return {
    ...rendered,
    queryClient,
    showConversation: (id: string) => rendered.rerender(tree(id)),
  };
}

describe("CanvasExtensionConversationPanel", () => {
  beforeEach(() => {
    setRegisteredBackends([backend]);
    setActiveSelection({ backendId: backend.id });
    vi.spyOn(CanvasExtensionsService, "listInstalled").mockResolvedValue([
      extension,
    ]);
    vi.spyOn(CanvasExtensionsService, "fetchBundle").mockResolvedValue(
      "fixture source",
    );
    vi.spyOn(
      CanvasExtensionsService,
      "createAppBackendViewClient",
    ).mockResolvedValue(null);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    setActiveSelection(null);
    setRegisteredBackends([]);
  });

  it("mounts an App's panel for the conversation it is open beside", async () => {
    // Arrange
    const mount = vi.fn(
      ({
        container,
        conversationId,
      }: {
        container: HTMLElement;
        conversationId: string;
      }) => {
        container.append(`Playing in ${conversationId}`);
      },
    );

    // Act
    renderPanel((host) => {
      host.registerConversationPanel({ id: "play", title: " Play ", mount });
    });

    // Assert
    expect(await screen.findByText("Playing in conv-1")).toBeInTheDocument();
    expect(screen.getByTestId("panel-tabs")).toHaveTextContent(
      "app:game-studio:play=Play",
    );
    expect(mount).toHaveBeenCalledTimes(1);
  });

  it("disposes the panel and mounts it again for another conversation", async () => {
    // Arrange
    const dispose = vi.fn();
    const mount = vi.fn(
      ({
        container,
        conversationId,
      }: {
        container: HTMLElement;
        conversationId: string;
      }) => {
        container.append(`Playing in ${conversationId}`);
        return dispose;
      },
    );
    const { showConversation } = renderPanel((host) => {
      host.registerConversationPanel({ id: "play", title: "Play", mount });
    });
    await screen.findByText("Playing in conv-1");

    // Act
    showConversation("conv-2");

    // Assert
    expect(await screen.findByText("Playing in conv-2")).toBeInTheDocument();
    expect(dispose).toHaveBeenCalledTimes(1);
    expect(mount).toHaveBeenLastCalledWith(
      expect.objectContaining({ conversationId: "conv-2" }),
    );
  });

  it("shows the error of a panel that fails to mount", async () => {
    // Act
    renderPanel((host) => {
      host.registerConversationPanel({
        id: "play",
        title: "Play",
        mount: async () => {
          throw new Error("The game did not load.");
        },
      });
    });

    // Assert
    expect(
      await screen.findByText("The game did not load."),
    ).toBeInTheDocument();
  });

  it("says the panel failed when its mount rejects without an error message", async () => {
    // Act
    renderPanel((host) => {
      host.registerConversationPanel({
        id: "play",
        title: "Play",
        mount: () => Promise.reject("offline"),
      });
    });

    // Assert
    expect(
      await screen.findByText("SETTINGS$APPS_PANEL_FAILED"),
    ).toBeInTheDocument();
  });

  it("mounts the panel again once its App is refreshed after a failed mount", async () => {
    // Arrange
    const mount = vi
      .fn()
      .mockRejectedValueOnce(new Error("The game did not load."))
      .mockImplementation(({ container }: { container: HTMLElement }) => {
        container.append("Playing again");
      });
    const { queryClient } = renderPanel((host) => {
      host.registerConversationPanel({ id: "play", title: "Play", mount });
    });
    await screen.findByText("The game did not load.");

    // Act
    vi.mocked(CanvasExtensionsService.listInstalled).mockResolvedValue([
      { ...extension, installed_at: "2026-12-02T00:00:00Z" },
    ]);
    await queryClient.invalidateQueries();

    // Assert
    expect(await screen.findByText("Playing again")).toBeInTheDocument();
    expect(
      screen.queryByText("The game did not load."),
    ).not.toBeInTheDocument();
  });

  it("mounts the panel for another conversation after a failed mount", async () => {
    // Arrange
    const mount = vi
      .fn()
      .mockRejectedValueOnce(new Error("The game did not load."))
      .mockImplementation(
        ({
          container,
          conversationId,
        }: {
          container: HTMLElement;
          conversationId: string;
        }) => {
          container.append(`Playing in ${conversationId}`);
        },
      );
    const { showConversation } = renderPanel((host) => {
      host.registerConversationPanel({ id: "play", title: "Play", mount });
    });
    await screen.findByText("The game did not load.");

    // Act
    showConversation("conv-2");

    // Assert
    expect(await screen.findByText("Playing in conv-2")).toBeInTheDocument();
  });

  it("says the panel is unavailable when its App does not register it", async () => {
    // Act
    renderPanel(() => undefined);

    // Assert
    expect(
      await screen.findByText("SETTINGS$APPS_PAGE_UNAVAILABLE"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("panel-tabs")).toBeEmptyDOMElement();
  });

  it.each([
    ["an id that is not kebab-case", { id: "Play Tab", title: "Play" }],
    ["an empty title", { id: "play", title: "  " }],
  ])("refuses a panel with %s", async (_case, panel) => {
    // Act
    renderPanel((host) => {
      host.registerConversationPanel({ ...panel, mount: () => undefined });
    });

    // Assert
    await waitFor(() =>
      expect(screen.getByTestId("runtime-error")).toHaveTextContent(
        "registered a conversation panel without a kebab-case id, a title and a mount function",
      ),
    );
    expect(screen.getByTestId("panel-tabs")).toBeEmptyDOMElement();
  });

  it("refuses a panel registered twice", async () => {
    // Act
    renderPanel((host) => {
      host.registerConversationPanel({
        id: "play",
        title: "Play",
        mount: () => undefined,
      });
      host.registerConversationPanel({
        id: "play",
        title: "Play again",
        mount: () => undefined,
      });
    });

    // Assert
    await waitFor(() =>
      expect(screen.getByTestId("runtime-error")).toHaveTextContent(
        'registered conversation panel "play" more than once',
      ),
    );
    expect(screen.getByTestId("panel-tabs")).toBeEmptyDOMElement();
  });
});
