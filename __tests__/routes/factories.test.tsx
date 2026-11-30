import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { AxiosError, type AxiosResponse } from "axios";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  MemoryRouter,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from "react-router";

import AutomationService from "#/api/automation-service/automation-service.api";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import {
  displayErrorToast,
  displaySuccessToast,
} from "#/utils/custom-toast-handlers";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { NavigationProvider } from "#/context/navigation-context";
import { I18nKey } from "#/i18n/declaration";
import { openFactoryAction } from "./open-factory-action";
import { AutomationsDashboard } from "#/components/features/automations/dashboard/automations-dashboard";
import {
  PENDING_AUTOMATION_SETUP_ID,
  clearAutomationFormSession,
  getAutomationFormSession,
} from "#/api/automation-form-session";
import FactoriesList from "#/routes/factories-list";
import FactoryDetail from "#/routes/factory-detail";
import type { Backend } from "#/api/backend-registry/types";
import type { Automation, Factory } from "#/types/automation";

vi.mock("#/manifests/manifest-sources", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/manifests/manifest-sources")>();
  const { createInterfaceManifestWithSubPages } =
    await import("../manifests/manifest-test-data");
  return {
    ...actual,
    AUTOMATION_INTERFACE_CANDIDATE: createInterfaceManifestWithSubPages(),
  };
});

vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: vi.fn(),
  displaySuccessToast: vi.fn(),
}));

const permissionMocks = vi.hoisted(() => ({ canManage: true }));
vi.mock("#/hooks/use-automation-permissions", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/hooks/use-automation-permissions")
  >()),
  useAutomationPermissions: () => ({
    canView: true,
    canManage: permissionMocks.canManage,
    userId: null,
    isLoading: false,
  }),
}));

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    getAutomations: vi.fn(),
    getAutomationRuns: vi.fn(),
    listAutomationTags: vi.fn(),
    listServerDrafts: vi.fn(),
    getCapabilities: vi.fn(),
    supportsAutomationDrafts: vi.fn(),
    supportsFactories: vi.fn(),
    listFactories: vi.fn(),
    getFactory: vi.fn(),
    createFactory: vi.fn(),
    renameFactory: vi.fn(),
    deleteFactory: vi.fn(),
    updateAutomation: vi.fn(),
    checkHealth: vi.fn(),
  },
}));

const localBackend: Backend = {
  id: "local-1",
  name: "Local 1",
  host: "http://localhost:8000",
  apiKey: "session-key",
  kind: "local",
};

function createFactory(overrides: Partial<Factory>): Factory {
  return {
    id: "f-1",
    name: "Core SDLC",
    automation_count: 2,
    created_at: "2026-11-01T00:00:00Z",
    updated_at: "2026-11-01T00:00:00Z",
    ...overrides,
  };
}

function createAutomation(overrides: Partial<Automation>): Automation {
  return {
    id: "a-1",
    name: "PR reviewer",
    trigger: { type: "cron", schedule: "0 9 * * *" },
    enabled: true,
    prompt: "Review pull requests",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    tags: [],
    ...overrides,
  };
}

const coreFactory = createFactory({ id: "f-core", name: "Core SDLC" });
const docsFactory = createFactory({
  id: "f-docs",
  name: "Docs",
  automation_count: 0,
});
const reviewer = createAutomation({
  id: "a-reviewer",
  name: "PR reviewer",
  factory_id: "f-core",
});
const triager = createAutomation({
  id: "a-triager",
  name: "Issue triager",
  factory_id: "f-core",
});

function LocationProbe({ testId }: { testId: string }) {
  const location = useLocation();
  return (
    <div data-testid={testId}>{`${location.pathname}${location.search}`}</div>
  );
}

function RouterNavigation({ children }: { children: React.ReactNode }) {
  const location = useLocation();
  const navigate = useNavigate();
  return (
    <NavigationProvider
      value={{
        currentPath: location.pathname,
        currentSearch: location.search,
        conversationId: null,
        isNavigating: false,
        navigate: (to, options) => navigate(to, { replace: options?.replace }),
      }}
    >
      {children}
    </NavigationProvider>
  );
}

function renderAt(path: string) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <MemoryRouter initialEntries={[path]}>
          <RouterNavigation>
            <Routes>
              <Route path="/factories" element={<FactoriesList />} />
              <Route path="/factories/:factoryId" element={<FactoryDetail />} />
              <Route path="/automate" element={<AutomationsDashboard />} />
              <Route
                path="/automations/setup"
                element={<LocationProbe testId="setup-route" />}
              />
              <Route
                path="/automations/:automationId"
                element={<LocationProbe testId="detail-route" />}
              />
            </Routes>
          </RouterNavigation>
        </MemoryRouter>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  permissionMocks.canManage = true;
  __resetActiveStoreForTests();
  vi.mocked(AutomationService.checkHealth).mockResolvedValue({ status: "ok" });
  vi.mocked(AutomationService.getCapabilities).mockResolvedValue({
    ready: true,
    features: ["factories"],
    triggerKinds: ["cron"],
    eventSources: [],
    eventTypes: [],
    triggers: {},
  });
  vi.mocked(AutomationService.supportsFactories).mockReturnValue(true);
  vi.spyOn(
    experimentalFeaturesService,
    "listExperimentalFeatures",
  ).mockResolvedValue([
    {
      key: "factories",
      label: "Factories",
      description: "Shows Factories in the sidebar.",
      enabled: true,
    },
  ]);
  vi.mocked(AutomationService.supportsAutomationDrafts).mockReturnValue(false);
  vi.mocked(AutomationService.listServerDrafts).mockResolvedValue({
    drafts: [],
    total: 0,
  });
  vi.mocked(AutomationService.listAutomationTags).mockResolvedValue([]);
  vi.mocked(AutomationService.getAutomationRuns).mockResolvedValue({
    runs: [],
    total: 0,
  });
  vi.mocked(AutomationService.listFactories).mockResolvedValue({
    factories: [coreFactory, docsFactory],
    total: 2,
  });
  vi.mocked(AutomationService.getFactory).mockImplementation(async (id) => {
    const found = [coreFactory, docsFactory].find((f) => f.id === id);
    if (!found) throw Object.assign(new Error("Not found"), { status: 404 });
    return found;
  });
  vi.mocked(AutomationService.getAutomations).mockImplementation(
    async (_limit, _offset, _runAs, _tag, factoryId) => {
      const automations =
        factoryId === "f-core"
          ? [reviewer, triager]
          : factoryId
            ? []
            : [
                reviewer,
                triager,
                createAutomation({ id: "a-org", name: "Org digest" }),
              ];
      return { automations, total: automations.length };
    },
  );
  setRegisteredBackends([localBackend]);
  setActiveSelection({ backendId: localBackend.id });
});

afterEach(() => {
  clearAutomationFormSession(PENDING_AUTOMATION_SETUP_ID);
  vi.clearAllMocks();
  __resetActiveStoreForTests();
  window.localStorage.clear();
});

describe("FactoriesList", () => {
  it("lists each factory with its automation count", async () => {
    // Arrange + Act
    renderAt("/factories");

    // Assert
    const core = await screen.findByTestId("factory-row-f-core");
    expect(core).toHaveTextContent("Core SDLC");
    expect(core).toHaveTextContent("2");
    expect(screen.getByTestId("factory-row-f-docs")).toHaveTextContent("Docs");
  });

  it("drills into a factory's automations when a row is selected", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories");

    // Act
    await user.click(await screen.findByTestId("factory-link-f-core"));

    // Assert
    expect(
      await screen.findByTestId("automation-card-a-reviewer"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("automation-card-a-triager")).toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-card-a-org"),
    ).not.toBeInTheDocument();
  });

  it("explains an empty org", async () => {
    // Arrange
    vi.mocked(AutomationService.listFactories).mockResolvedValue({
      factories: [],
      total: 0,
    });

    // Act
    renderAt("/factories");

    // Assert
    expect(await screen.findByTestId("factories-empty")).toBeInTheDocument();
  });

  it("says so when the automation service does not support factories", async () => {
    // Arrange
    vi.mocked(AutomationService.supportsFactories).mockReturnValue(false);

    // Act
    renderAt("/factories");

    // Assert
    expect(
      await screen.findByTestId("factories-unsupported"),
    ).toBeInTheDocument();
    expect(AutomationService.listFactories).not.toHaveBeenCalled();
  });
});

describe("creating a factory", () => {
  it("creates a factory from its name and opens it", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.createFactory).mockResolvedValue(docsFactory);
    renderAt("/factories");
    await screen.findByTestId("factories-list");

    // Act
    await user.click(screen.getByTestId("factories-new"));
    await user.type(
      screen.getByTestId("factory-name-input"),
      "  Release train ",
    );
    await user.click(screen.getByTestId("factory-name-submit"));

    // Assert
    await waitFor(() =>
      expect(AutomationService.createFactory).toHaveBeenCalledWith(
        "Release train",
      ),
    );
    expect(await screen.findByTestId("factory-navbar-desktop")).toBeVisible();
  });

  it("does not submit a blank name", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories");
    await screen.findByTestId("factories-list");

    // Act
    await user.click(screen.getByTestId("factories-new"));
    await user.type(screen.getByTestId("factory-name-input"), "   ");

    // Assert
    expect(screen.getByTestId("factory-name-submit")).toBeDisabled();
    expect(AutomationService.createFactory).not.toHaveBeenCalled();
  });

  it("offers New factory only to those who manage automations", async () => {
    // Arrange
    permissionMocks.canManage = false;

    // Act
    renderAt("/factories");
    await screen.findByTestId("factories-list");

    // Assert
    expect(screen.queryByTestId("factories-new")).not.toBeInTheDocument();
  });
});

describe("deleting a factory", () => {
  it("deletes the factory once confirmed and returns to the list", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.deleteFactory).mockResolvedValue(undefined);
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await openFactoryAction(user, I18nKey.AUTOMATIONS$DELETE);
    expect(AutomationService.deleteFactory).not.toHaveBeenCalled();
    await user.click(screen.getByTestId("factory-delete-confirm"));

    // Assert
    await waitFor(() =>
      expect(AutomationService.deleteFactory).toHaveBeenCalledWith("f-core"),
    );
    expect(await screen.findByTestId("factories-list")).toBeInTheDocument();
    expect(screen.queryByTestId("factory-not-found")).not.toBeInTheDocument();
  });

  it("keeps the factory when the confirmation is cancelled", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await openFactoryAction(user, I18nKey.AUTOMATIONS$DELETE);
    await user.click(screen.getByRole("button", { name: /cancel/i }));

    // Assert
    expect(
      screen.queryByTestId("factory-delete-confirm"),
    ).not.toBeInTheDocument();
    expect(AutomationService.deleteFactory).not.toHaveBeenCalled();
  });

  it("shows the service's reason and stays on the factory when the delete is refused", async () => {
    // Arrange
    const user = userEvent.setup();
    const reason = "Factory has 2 live automations; remove them from it first";
    vi.mocked(AutomationService.deleteFactory).mockRejectedValue(
      new AxiosError("Conflict", "ERR_BAD_REQUEST", undefined, undefined, {
        status: 409,
        data: { detail: reason },
      } as AxiosResponse),
    );
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await openFactoryAction(user, I18nKey.AUTOMATIONS$DELETE);
    await user.click(screen.getByTestId("factory-delete-confirm"));

    // Assert
    await waitFor(() => expect(displayErrorToast).toHaveBeenCalledWith(reason));
    expect(
      screen.queryByTestId("factory-delete-confirm"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("factory-actions")).toBeInTheDocument();
    expect(screen.queryByTestId("factories-list")).not.toBeInTheDocument();
  });
});

describe("renaming a factory", () => {
  it("renames the factory from its page", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.renameFactory).mockResolvedValue({
      ...coreFactory,
      name: "Core delivery",
    });
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await openFactoryAction(user, I18nKey.FACTORIES$RENAME);
    const input = screen.getByTestId("factory-name-input");
    expect(input).toHaveValue(coreFactory.name);
    await user.clear(input);
    await user.type(input, "Core delivery");
    await user.click(screen.getByTestId("factory-name-submit"));

    // Assert
    await waitFor(() =>
      expect(AutomationService.renameFactory).toHaveBeenCalledWith(
        "f-core",
        "Core delivery",
      ),
    );
    await waitFor(() =>
      expect(
        screen.queryByTestId("factory-name-modal"),
      ).not.toBeInTheDocument(),
    );
  });

  it("offers Rename and Delete only to those who manage automations", async () => {
    // Arrange
    permissionMocks.canManage = false;

    // Act
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    expect(screen.queryByTestId("factory-actions")).not.toBeInTheDocument();
  });

  it("hides Add Automation in a factory from those who cannot put automations in it, but not on Automate", async () => {
    // Arrange
    permissionMocks.canManage = false;

    // Act
    const factory = renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    expect(
      screen.queryByTestId("automations-add-automation"),
    ).not.toBeInTheDocument();
    factory.unmount();

    renderAt("/automate");
    await screen.findByTestId("automation-card-a-reviewer");
    expect(screen.getByTestId("automations-add-automation")).toBeVisible();
  });
});

describe("assigning an automation to a factory from the Automate list", () => {
  const orgDigest = createAutomation({ id: "a-org", name: "Org digest" });

  beforeEach(() => {
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [reviewer, orgDigest],
      total: 2,
    });
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue(orgDigest);
  });

  const openChangeFactory = async (
    user: ReturnType<typeof userEvent.setup>,
    cardId: string,
  ) => {
    const card = await screen.findByTestId(cardId);
    await user.click(
      within(card).getByLabelText(I18nKey.AUTOMATIONS$ACTIONS_MENU),
    );
    await user.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$CHANGE_FACTORY }),
    );
  };

  it("puts an automation in a factory from its menu", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    await openChangeFactory(user, "automation-card-a-org");
    await screen.findByRole("option", { name: coreFactory.name });

    // Act
    await user.selectOptions(
      screen.getByTestId("change-factory-target"),
      coreFactory.name,
    );
    await user.click(screen.getByTestId("change-factory-confirm"));

    // Assert
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledWith("a-org", {
        factory_id: "f-core",
      }),
    );
    await waitFor(() =>
      expect(
        screen.queryByTestId("change-factory-confirm"),
      ).not.toBeInTheDocument(),
    );
    expect(displaySuccessToast).toHaveBeenCalledWith(
      I18nKey.AUTOMATIONS$CHANGE_FACTORY_SUCCESS,
    );
  });

  it("offers no factory change to those who cannot manage automations", async () => {
    // Arrange
    permissionMocks.canManage = false;
    const user = userEvent.setup();
    renderAt("/automate");
    const card = await screen.findByTestId("automation-card-a-org");

    // Act
    await user.click(
      within(card).getByLabelText(I18nKey.AUTOMATIONS$ACTIONS_MENU),
    );

    // Assert
    expect(
      screen.queryByRole("button", {
        name: I18nKey.AUTOMATIONS$CHANGE_FACTORY,
      }),
    ).not.toBeInTheDocument();
  });

  it("names the factory on an automation that is in one", async () => {
    // Act
    renderAt("/automate");
    const card = await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    expect(
      await within(card).findByTestId("automation-factory-pill"),
    ).toHaveTextContent(coreFactory.name);
    expect(
      within(screen.getByTestId("automation-card-a-org")).queryByTestId(
        "automation-factory-pill",
      ),
    ).not.toBeInTheDocument();
  });

  it("reuses the factory list when cards mount again", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    const first = await screen.findByTestId("automation-card-a-reviewer");
    await within(first).findByTestId("automation-factory-pill");
    const search = screen.getByLabelText(
      I18nKey.AUTOMATIONS$SEARCH_PLACEHOLDER,
    );

    // Act
    await user.type(search, "zzz");
    await waitFor(() =>
      expect(
        screen.queryByTestId("automation-card-a-reviewer"),
      ).not.toBeInTheDocument(),
    );
    await user.clear(search);
    const again = await screen.findByTestId("automation-card-a-reviewer");
    await within(again).findByTestId("automation-factory-pill");

    // Assert
    expect(AutomationService.listFactories).toHaveBeenCalledTimes(1);
  });

  it("leaves the factory name off the automations on that factory's own page", async () => {
    // Act
    renderAt("/factories/f-core");
    const card = await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    expect(
      within(card).queryByTestId("automation-factory-pill"),
    ).not.toBeInTheDocument();
  });
});

describe("FactoryDetail", () => {
  it("asks the server for only this factory's automations", async () => {
    // Act
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    expect(AutomationService.getAutomations).toHaveBeenCalledWith(
      50,
      0,
      undefined,
      undefined,
      "f-core",
    );
    expect(AutomationService.getAutomations).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      undefined,
      undefined,
      undefined,
    );
  });

  it("shows the factory name over a single Automations item", async () => {
    // Act
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    const nav = screen.getByTestId("factory-navbar-desktop");
    expect(within(nav).getByText("Core SDLC")).toBeInTheDocument();
    expect(
      within(nav).getByTestId("factory-navigation-automations"),
    ).toHaveTextContent(I18nKey.FACTORIES$AUTOMATIONS_NAV);
    expect(within(nav).getAllByRole("link")).toHaveLength(1);
  });

  it("offers Add Automation with import, but not the org-level Git Sync", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await user.click(screen.getByTestId("automations-add-automation"));

    // Assert
    expect(
      screen.getByTestId("automations-add-automation-create"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("automations-import-automation"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("automations-git-sync"),
    ).not.toBeInTheDocument();
  });

  it("opens the setup form for a new automation in this factory", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await user.click(screen.getByTestId("automations-add-automation"));
    await user.click(screen.getByTestId("automations-add-automation-create"));

    // Assert
    expect(screen.getByTestId("setup-route")).toHaveTextContent(
      "/automations/setup?factory=f-core",
    );
    expect(
      getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID)?.factoryId,
    ).toBe("f-core");
  });

  it("still opens the setup form with no factory from the Automate dashboard", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await user.click(screen.getByTestId("automations-add-automation"));
    await user.click(screen.getByTestId("automations-add-automation-create"));

    // Assert
    expect(screen.getByTestId("setup-route")).toHaveTextContent(
      /^\/automations\/setup$/,
    );
    expect(getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID)).toBeNull();
  });

  it("opens an automation from a factory with the factory context", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories/f-core");
    const card = await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await user.click(within(card).getByText("PR reviewer"));

    // Assert
    expect(screen.getByTestId("detail-route")).toHaveTextContent(
      "/automations/a-reviewer?factory=f-core",
    );
  });

  it("opens an automation from the Automate dashboard with no factory context", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    const card = await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await user.click(within(card).getByText("PR reviewer"));

    // Assert
    expect(screen.getByTestId("detail-route")).toHaveTextContent(
      /^\/automations\/a-reviewer$/,
    );
  });

  it("shows the empty state for a factory with no automations", async () => {
    // Act
    renderAt("/factories/f-docs");

    // Assert
    expect(
      await screen.findByTestId("factory-automations-empty"),
    ).toBeInTheDocument();
  });

  it("links back to the factories list", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await user.click(screen.getByTestId("factory-back-link"));

    // Assert
    expect(await screen.findByTestId("factories-list")).toBeInTheDocument();
  });

  it("reports an unknown factory", async () => {
    // Act
    renderAt("/factories/missing");

    // Assert
    await waitFor(() =>
      expect(screen.getByTestId("factory-not-found")).toBeInTheDocument(),
    );
  });
});
