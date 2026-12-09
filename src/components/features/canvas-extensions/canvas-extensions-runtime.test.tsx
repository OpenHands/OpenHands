import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { MemoryRouter, Route, Routes } from "react-router";
import CanvasExtensionPage from "#/routes/canvas-extension-page";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useAppTitle } from "#/hooks/use-app-title";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { server } from "#/mocks/node";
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
  name: "demo-extension",
  version: "0.1.0",
  enabled: true,
  source: "github:example/demo",
  resolved_ref: "abc123",
  installed_at: "2026-08-01T00:00:00Z",
  install_path: "/tmp/demo-extension",
  manifest: {
    schema_version: 1,
    name: "demo-extension",
    display_name: "Demo extension",
    version: "0.1.0",
    entrypoint: "dist/extension.js",
    contributes: {
      pages: [
        {
          id: "dashboard",
          title: "Dashboard",
          path: "/dashboard",
          nav_label: "Demo dashboard",
        },
      ],
    },
  },
};

function RuntimeProbe() {
  const runtime = useCanvasExtensionsRuntime();
  const title = useAppTitle();
  return (
    <div>
      <span data-testid="app-title">{title}</span>
      <span data-testid="page-count">{runtime.pages.length}</span>
      <span data-testid="page-href">{runtime.pages[0]?.href}</span>
      <span data-testid="runtime-error">
        {runtime.errors.get(extension.name)}
      </span>
    </div>
  );
}

function renderRuntime(
  moduleLoader: (source: string) => Promise<{
    activate: (host: CanvasExtensionHost) => void | (() => void);
  }>,
  path = "/",
  children: React.ReactNode = null,
) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const rendered = render(
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>
        <MemoryRouter initialEntries={[path]}>
          <CanvasExtensionsRuntimeProvider moduleLoader={moduleLoader}>
            <RuntimeProbe />
            <Routes>
              <Route
                path="/extensions/:extensionName/*"
                element={<CanvasExtensionPage />}
              />
              <Route path="*" element={null} />
            </Routes>
            {children}
          </CanvasExtensionsRuntimeProvider>
        </MemoryRouter>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
  return { ...rendered, queryClient };
}

describe("CanvasExtensionsRuntimeProvider", () => {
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
    vi.spyOn(CanvasExtensionsService, "createAppStorage");
  });

  afterEach(() => {
    vi.restoreAllMocks();
    setActiveSelection(null);
    setRegisteredBackends([]);
  });

  it("activates enabled extensions and admits declared page registrations", async () => {
    const disposeActivation = vi.fn();
    const moduleLoader = vi.fn().mockResolvedValue({
      activate: (host: CanvasExtensionHost) => {
        host.registerPage("dashboard", () => undefined);
        return disposeActivation;
      },
    });

    const rendered = renderRuntime(moduleLoader);

    await waitFor(() =>
      expect(screen.getByTestId("page-count")).toHaveTextContent("1"),
    );
    expect(screen.getByTestId("page-href")).toHaveTextContent(
      "/extensions/demo-extension/dashboard",
    );
    expect(CanvasExtensionsService.fetchBundle).toHaveBeenCalledWith(
      extension.name,
      expect.objectContaining({ id: backend.id }),
    );

    rendered.unmount();
    expect(disposeActivation).toHaveBeenCalledTimes(1);
  });

  it("rejects workspace calls once the App is deactivated", async () => {
    // Arrange
    const batchGet = vi.spyOn(
      AgentServerConversationService,
      "batchGetAppConversations",
    );
    let activeHost: CanvasExtensionHost | undefined;
    const rendered = renderRuntime(async () => ({
      activate: (host: CanvasExtensionHost) => {
        activeHost = host;
      },
    }));
    await waitFor(() => expect(activeHost).toBeDefined());

    // Act
    rendered.unmount();

    // Assert
    await expect(
      activeHost!.workspace.readText("conv-1", "README.md"),
    ).rejects.toThrow("App demo-extension is no longer active.");
    expect(batchGet).not.toHaveBeenCalled();
  });

  it("starts conversations through New Chat's create mutation and rejects them once deactivated", async () => {
    // Arrange
    const create = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "conv-new",
        app_conversation_id: "conv-new",
        status: "READY",
      } as never);
    let activeHost: CanvasExtensionHost | undefined;
    const rendered = renderRuntime(async () => ({
      activate: (host: CanvasExtensionHost) => {
        activeHost = host;
      },
    }));
    await waitFor(() => expect(activeHost).toBeDefined());
    expect(typeof activeHost!.conversation.watch).toBe("function");

    // Act
    rendered.unmount();

    // Assert
    await expect(
      activeHost!.conversation.start!({ message: "Make a space shooter" }),
    ).rejects.toThrow("App demo-extension is no longer active.");
    expect(create).not.toHaveBeenCalled();
  });

  it.each([
    ["/extensions/demo-extension/dashboard", "Dashboard | OpenHands"],
    ["/extensions/demo-extension/dashboard/nested", "Dashboard | OpenHands"],
    ["/extensions/demo-extension/dashboard-other", "OpenHands"],
    ["/extensions/demo-extension/DASHBOARD", "OpenHands"],
    ["/extensions/demo-extension/%64ashboard", "Dashboard | OpenHands"],
    ["/extensions/other/dashboard", "OpenHands"],
    ["/", "OpenHands"],
  ])("sets the browser title for %s", async (path, expectedTitle) => {
    renderRuntime(
      async () => ({
        activate: (host: CanvasExtensionHost) => {
          host.registerPage("dashboard", ({ container }) => {
            container.append(document.createTextNode("Dashboard mounted"));
          });
        },
      }),
      path,
    );

    await waitFor(() =>
      expect(screen.getByTestId("page-count")).toHaveTextContent("1"),
    );
    expect(screen.getByTestId("app-title").textContent).toBe(expectedTitle);
    if (expectedTitle === "Dashboard | OpenHands") {
      expect(await screen.findByText("Dashboard mounted")).toBeInTheDocument();
    } else {
      expect(screen.queryByText("Dashboard mounted")).not.toBeInTheDocument();
    }
  });

  it("re-activates an extension refreshed without a version change", async () => {
    const disposeActivation = vi.fn();
    const moduleLoader = vi.fn().mockResolvedValue({
      activate: () => disposeActivation,
    });

    const { queryClient } = renderRuntime(moduleLoader);
    await waitFor(() => expect(moduleLoader).toHaveBeenCalledTimes(1));

    vi.mocked(CanvasExtensionsService.listInstalled).mockResolvedValue([
      { ...extension, installed_at: "2026-08-02T00:00:00Z" },
    ]);
    await queryClient.invalidateQueries();

    await waitFor(() => expect(moduleLoader).toHaveBeenCalledTimes(2));
    expect(disposeActivation).toHaveBeenCalledTimes(1);
  });

  it("says the App is unavailable once it is removed while its page is open", async () => {
    // Arrange
    const { queryClient } = renderRuntime(
      async () => ({
        activate: (host: CanvasExtensionHost) => {
          host.registerPage("dashboard", ({ container }) => {
            container.append(document.createTextNode("Dashboard mounted"));
          });
        },
      }),
      "/extensions/demo-extension/dashboard",
    );
    await screen.findByText("Dashboard mounted");

    // Act
    vi.mocked(CanvasExtensionsService.listInstalled).mockResolvedValue([]);
    await queryClient.invalidateQueries();

    // Assert
    expect(
      await screen.findByText("SETTINGS$APPS_PAGE_UNAVAILABLE"),
    ).toBeInTheDocument();
    expect(screen.queryByText("Dashboard mounted")).not.toBeInTheDocument();
  });

  it("gives each App storage that closes when the App is deactivated", async () => {
    // Arrange
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    let activeHost: CanvasExtensionHost | undefined;
    const rendered = renderRuntime(async () => ({
      activate: (host: CanvasExtensionHost) => {
        activeHost = host;
      },
    }));
    await waitFor(() => expect(activeHost).toBeDefined());
    fetchSpy.mockClear();

    // Act
    rendered.unmount();
    await new Promise((resolve) => {
      setTimeout(resolve, 10);
    });

    // Assert
    expect(CanvasExtensionsService.createAppStorage).toHaveBeenCalledWith(
      extension.name,
      expect.objectContaining({ id: backend.id }),
      null,
    );
    await expect(activeHost!.storage.get("prefs")).rejects.toThrow(
      "no longer active",
    );
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("lets page and panel cleanups save to storage, even after they return, when the App is re-activated", async () => {
    // Arrange
    const savedPaths: string[] = [];
    server.use(
      http.get("*/api/file/home", () =>
        HttpResponse.json({ home: "/home/me" }),
      ),
      http.get(
        "*/api/file/download",
        () => new HttpResponse(null, { status: 404 }),
      ),
      http.post("*/api/file/upload", ({ request }) => {
        savedPaths.push(new URL(request.url).searchParams.get("path") ?? "");
        return HttpResponse.json({ success: true });
      }),
    );
    const saves: Promise<void>[] = [];
    const events: string[] = [];
    const moduleLoader = vi.fn().mockResolvedValue({
      activate: (host: CanvasExtensionHost) => {
        if (moduleLoader.mock.calls.length > 1) return;
        host.registerPage("dashboard", ({ container }) => {
          container.append("Dashboard mounted");
          // Saves after the cleanup has returned, as a debounced flush does.
          return () => {
            events.push("page cleanup");
            saves.push(
              Promise.resolve().then(() => host.storage.set("page", 1)),
            );
          };
        });
        host.registerConversationPanel({
          id: "notes",
          title: "Notes",
          mount: ({ container }) => {
            container.append("Notes mounted");
            return () => {
              events.push("panel cleanup");
              saves.push(
                (async () => {
                  await host.storage.get("panel");
                  await host.storage.set("panel", 1);
                })(),
              );
            };
          },
        });
      },
    });
    const { queryClient } = renderRuntime(
      moduleLoader,
      "/extensions/demo-extension/dashboard",
      <CanvasExtensionConversationPanel
        tab="app:demo-extension:notes"
        conversationId="conv-1"
      />,
    );
    await screen.findByText("Dashboard mounted");
    await screen.findByText("Notes mounted");
    const appStorage = vi.mocked(CanvasExtensionsService.createAppStorage).mock
      .results[0].value as ReturnType<
      typeof CanvasExtensionsService.createAppStorage
    >;
    const closeStorage = appStorage.dispose;
    appStorage.dispose = () => {
      events.push("storage closes");
      closeStorage();
    };

    // Act
    vi.mocked(CanvasExtensionsService.listInstalled).mockResolvedValue([
      { ...extension, installed_at: "2026-08-02T00:00:00Z" },
    ]);
    await queryClient.invalidateQueries();
    await waitFor(() => expect(moduleLoader).toHaveBeenCalledTimes(2));

    // Assert
    await waitFor(() => expect(events).toHaveLength(3));
    expect(events.at(-1)).toBe("storage closes");
    expect(saves).toHaveLength(2);
    await expect(Promise.all(saves)).resolves.toBeDefined();
    expect(savedPaths.sort()).toEqual([
      "/home/me/.openhands/canvas-extensions/storage/demo-extension/user/page.json",
      "/home/me/.openhands/canvas-extensions/storage/demo-extension/user/panel.json",
    ]);
  });

  it("rejects registrations that were not declared in the manifest", async () => {
    const moduleLoader = vi.fn().mockResolvedValue({
      activate: (host: CanvasExtensionHost) => {
        host.registerPage("surprise", () => undefined);
      },
    });

    renderRuntime(moduleLoader);

    await waitFor(() =>
      expect(screen.getByTestId("runtime-error")).toHaveTextContent(
        'registered undeclared page "surprise"',
      ),
    );
    expect(screen.getByTestId("page-count")).toHaveTextContent("0");
  });

  it("degrades gracefully when the backend response has no manifest", async () => {
    vi.mocked(CanvasExtensionsService.listInstalled).mockResolvedValue([
      { ...extension, manifest: null },
    ]);
    const moduleLoader = vi.fn().mockResolvedValue({
      activate: (host: CanvasExtensionHost) => {
        host.registerPage("dashboard", () => undefined);
      },
    });

    renderRuntime(moduleLoader);

    await waitFor(() =>
      expect(screen.getByTestId("runtime-error")).toHaveTextContent(
        'registered undeclared page "dashboard"',
      ),
    );
    expect(screen.getByTestId("page-count")).toHaveTextContent("0");
  });

  it("revokes mounted app views when the selected backend changes", async () => {
    const secondBackend: Backend = {
      ...backend,
      id: "second-extension-backend",
      name: "Second extension backend",
      host: "http://127.0.0.1:8001",
    };
    setRegisteredBackends([backend, secondBackend]);
    const createSession = vi.fn().mockResolvedValue({
      url: "https://apps.example.test/app-backends/demo-extension/",
      expiresAt: "2026-09-23T16:00:00Z",
      iframeSandbox:
        "allow-forms allow-modals allow-popups allow-same-origin allow-scripts",
    });
    const revokeSession = vi.fn().mockResolvedValue(undefined);
    const disposeClient = vi.fn();
    vi.mocked(
      CanvasExtensionsService.createAppBackendViewClient,
    ).mockResolvedValue({
      createSession,
      revokeSession,
      dispose: disposeClient,
    });
    const viewContainer = document.createElement("div");
    const moduleLoader = vi.fn().mockResolvedValue({
      activate: (host: CanvasExtensionHost) => {
        host.appBackendView?.mount({ container: viewContainer });
        host.registerPage("dashboard", () => undefined);
      },
    });

    const rendered = renderRuntime(moduleLoader);

    await waitFor(() => expect(createSession).toHaveBeenCalledTimes(1));
    expect(viewContainer.querySelector("iframe")).not.toBeNull();

    setActiveSelection({ backendId: secondBackend.id });

    await waitFor(() => expect(revokeSession).toHaveBeenCalledTimes(1));
    expect(disposeClient).toHaveBeenCalledTimes(1);
    rendered.unmount();
  });

  it("disposes registrations from the previous backend before activating the next", async () => {
    const secondBackend: Backend = {
      ...backend,
      id: "second-extension-backend",
      name: "Second extension backend",
      host: "http://127.0.0.1:8001",
    };
    setRegisteredBackends([backend, secondBackend]);
    const disposeFirst = vi.fn();
    const disposeSecond = vi.fn();
    const moduleLoader = vi.fn().mockResolvedValue({
      activate: (host: CanvasExtensionHost) => {
        host.registerPage("dashboard", () => undefined);
        return host.backend.id === backend.id ? disposeFirst : disposeSecond;
      },
    });

    const rendered = renderRuntime(moduleLoader);
    await waitFor(() =>
      expect(screen.getByTestId("page-count")).toHaveTextContent("1"),
    );

    setActiveSelection({ backendId: secondBackend.id });

    await waitFor(() => expect(disposeFirst).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(CanvasExtensionsService.fetchBundle).toHaveBeenLastCalledWith(
        extension.name,
        expect.objectContaining({ id: secondBackend.id }),
      ),
    );
    expect(disposeSecond).not.toHaveBeenCalled();

    rendered.unmount();
    expect(disposeSecond).toHaveBeenCalledTimes(1);
  });
});
