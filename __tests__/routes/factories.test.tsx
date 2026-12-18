import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { AxiosError, type AxiosResponse } from "axios";
import {
  QueryClient,
  QueryClientProvider,
  focusManager,
  onlineManager,
} from "@tanstack/react-query";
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
import FactoryDescription from "#/routes/factory-description";
import FactoryDetail from "#/routes/factory-detail";
import FactoryOverview from "#/routes/factory-overview";
import type { Backend } from "#/api/backend-registry/types";
import type { Automation, Factory } from "#/types/automation";

vi.mock("#/manifests/manifest-sources", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/manifests/manifest-sources")>();
  const { createInterfaceManifestWithSubPages } =
    await import("../manifests/manifest-test-data");
  const manifest = createInterfaceManifestWithSubPages();
  return {
    ...actual,
    AUTOMATION_INTERFACE_CANDIDATE: {
      ...manifest,
      endpoints: { ...manifest.endpoints, tags: "/v1/tags" },
      pages: {
        ...manifest.pages,
        list: {
          ...manifest.pages.list,
          filters: [
            ...manifest.pages.list.filters!,
            { id: "tag", label: "Filter by tag", allLabel: "Any tag" },
          ],
        },
      },
    },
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
    supportsFactoryMetricCardReads: vi.fn(),
    listFactories: vi.fn(),
    getFactory: vi.fn(),
    readFactoryPageCards: vi.fn(),
    streamFactoryPageCardReads: vi.fn(),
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
const metricFactory = createFactory({
  id: "f-core",
  name: "Core SDLC",
  metric_cards: [
    {
      id: "merged-prs",
      type: "metric",
      title: "Merged PRs",
      query: {
        key: "merged_prs",
        stream_name: "code-review",
        operation: "last",
      },
      display: { format: "number", unit: "PRs" },
      sizes: ["medium", "full"],
      default_view: { size: "full", headline: "last", window: "7d" },
    },
  ],
  outcome_keys: { merged_prs: { kind: "level" } },
});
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
              <Route
                path="/factories/:factoryId/overview"
                element={<FactoryOverview />}
              />
              <Route
                path="/factories/:factoryId/description"
                element={<FactoryDescription />}
              />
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
    features: ["factories", "factoryMetricCardReads"],
    triggerKinds: ["cron"],
    eventSources: [],
    eventTypes: [],
    triggers: {},
  });
  vi.mocked(AutomationService.supportsFactories).mockReturnValue(true);
  vi.mocked(
    AutomationService.supportsFactoryMetricCardReads,
  ).mockReturnValue(true);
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
    {
      key: "factory_dashboards",
      label: "Factory dashboards",
      description: "Shows a factory's Overview.",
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
  vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue([
    {
      cardId: "merged-prs",
      asOf: "2026-12-17T00:00:00Z",
      result: {
        value: 1,
        count: 1,
        headline: "latest",
        window: {
          label: "7d",
          since: "2026-12-10T00:00:00Z",
          until: "2026-12-17T00:00:00Z",
        },
        total: 1,
      },
    },
  ]);
  vi.mocked(AutomationService.streamFactoryPageCardReads).mockReturnValue(
    new Promise(() => {}),
  );
  vi.mocked(AutomationService.getAutomations).mockImplementation(
    async (_limit, _offset, _runAs, _tag, factoryId, inFactory) => {
      const everything = [
        reviewer,
        triager,
        createAutomation({ id: "a-org", name: "Org digest" }),
      ];
      const automations =
        factoryId === "f-core"
          ? [reviewer, triager]
          : factoryId
            ? []
            : everything.filter((a) => inFactory !== false || !a.factory_id);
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
    await screen.findByTestId("automation-card-a-org");
    expect(screen.getByTestId("automations-add-automation")).toBeVisible();
  });
});

describe("adding automations to a factory", () => {
  const docsWriter = createAutomation({
    id: "a-docs",
    name: "Docs writer",
    factory_id: "f-docs",
  });
  const digest = createAutomation({ id: "a-org", name: "Org digest" });
  const nightly = createAutomation({ id: "a-nightly", name: "Nightly sweep" });
  const hiddenDraft = createAutomation({
    id: "a-draft",
    name: "Draft test run",
    state: "DRAFT",
    enabled: false,
  });

  const openAddAutomations = async (
    user: ReturnType<typeof userEvent.setup>,
  ) => {
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");
    await user.click(screen.getByTestId("automations-add-automation"));
    await user.click(
      screen.getByTestId("automations-add-existing-automations"),
    );
    return screen.findByTestId("add-automations-modal");
  };

  beforeEach(() => {
    vi.mocked(AutomationService.getAutomations).mockImplementation(
      async (_limit, _offset, _runAs, _tag, factoryId) => {
        const automations =
          factoryId === "f-core"
            ? [reviewer, triager]
            : [reviewer, triager, docsWriter, digest, nightly, hiddenDraft];
        return { automations, total: automations.length };
      },
    );
    vi.mocked(AutomationService.updateAutomation).mockImplementation(
      async (id) => createAutomation({ id, factory_id: "f-core" }),
    );
  });

  it("lists only the automations that are in no factory", async () => {
    // Arrange
    const user = userEvent.setup();

    // Act
    const modal = await openAddAutomations(user);

    // Assert
    expect(
      await within(modal).findByTestId("add-automations-check-a-org"),
    ).toBeInTheDocument();
    expect(
      within(modal).getByTestId("add-automations-check-a-nightly"),
    ).toBeInTheDocument();
    expect(
      within(modal).queryByTestId("add-automations-check-a-docs"),
    ).not.toBeInTheDocument();
    expect(
      within(modal).queryByTestId("add-automations-check-a-reviewer"),
    ).not.toBeInTheDocument();
    expect(
      within(modal).queryByTestId("add-automations-check-a-draft"),
    ).not.toBeInTheDocument();
  });

  it("asks the server for only the automations that are in no factory", async () => {
    // Arrange
    const user = userEvent.setup();

    // Act
    const modal = await openAddAutomations(user);
    await within(modal).findByTestId("add-automations-check-a-org");

    // Assert
    expect(AutomationService.getAutomations).toHaveBeenCalledWith(
      50,
      0,
      undefined,
      undefined,
      undefined,
      false,
    );
  });

  it("filters the list by name", async () => {
    // Arrange
    const user = userEvent.setup();
    const modal = await openAddAutomations(user);
    await within(modal).findByTestId("add-automations-check-a-org");

    // Act
    await user.type(
      within(modal).getByTestId("add-automations-filter"),
      "NIGHT",
    );

    // Assert
    expect(
      within(modal).getByTestId("add-automations-check-a-nightly"),
    ).toBeInTheDocument();
    expect(
      within(modal).queryByTestId("add-automations-check-a-org"),
    ).not.toBeInTheDocument();
  });

  it("says so when no automation matches the filter", async () => {
    // Arrange
    const user = userEvent.setup();
    const modal = await openAddAutomations(user);
    await within(modal).findByTestId("add-automations-check-a-org");

    // Act
    await user.type(within(modal).getByTestId("add-automations-filter"), "zzz");

    // Assert
    expect(
      within(modal).getByTestId("add-automations-no-match"),
    ).toBeInTheDocument();
  });

  it("says so when there is nothing left to add", async () => {
    // Arrange
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [reviewer, triager],
      total: 2,
    });
    const user = userEvent.setup();

    // Act
    const modal = await openAddAutomations(user);

    // Assert
    expect(
      await within(modal).findByTestId("add-automations-none"),
    ).toBeInTheDocument();
  });

  it("adds each ticked automation to the factory and closes", async () => {
    // Arrange
    const user = userEvent.setup();
    const modal = await openAddAutomations(user);
    await user.click(
      await within(modal).findByTestId("add-automations-check-a-org"),
    );
    await user.click(
      within(modal).getByTestId("add-automations-check-a-nightly"),
    );

    // Act
    await user.click(within(modal).getByTestId("add-automations-submit"));

    // Assert
    await waitFor(() =>
      expect(
        screen.queryByTestId("add-automations-modal"),
      ).not.toBeInTheDocument(),
    );
    expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(2);
    expect(AutomationService.updateAutomation).toHaveBeenCalledWith("a-org", {
      factory_id: "f-core",
    });
    expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
      "a-nightly",
      {
        factory_id: "f-core",
      },
    );
    expect(displaySuccessToast).toHaveBeenCalledWith(
      I18nKey.FACTORIES$ADD_AUTOMATIONS_SUCCESS,
    );
  });

  it("adds nothing until an automation is ticked", async () => {
    // Arrange
    const user = userEvent.setup();
    const modal = await openAddAutomations(user);
    await within(modal).findByTestId("add-automations-check-a-org");

    // Assert
    expect(within(modal).getByTestId("add-automations-submit")).toBeDisabled();
  });

  it("selects only the automations that match the filter with Select all", async () => {
    // Arrange
    const user = userEvent.setup();
    const modal = await openAddAutomations(user);
    await within(modal).findByTestId("add-automations-check-a-org");
    await user.type(within(modal).getByTestId("add-automations-filter"), "org");

    // Act
    await user.click(within(modal).getByTestId("add-automations-select-all"));
    await user.click(within(modal).getByTestId("add-automations-submit"));

    // Assert
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1),
    );
    expect(AutomationService.updateAutomation).toHaveBeenCalledWith("a-org", {
      factory_id: "f-core",
    });
  });

  it("keeps the automations that could not be added selected so they can be retried", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.updateAutomation).mockImplementation(
      async (id) => {
        if (id === "a-nightly") throw new Error("Forbidden");
        return createAutomation({ id, factory_id: "f-core" });
      },
    );
    const modal = await openAddAutomations(user);
    await user.click(
      await within(modal).findByTestId("add-automations-check-a-org"),
    );
    await user.click(
      within(modal).getByTestId("add-automations-check-a-nightly"),
    );

    // Act
    await user.click(within(modal).getByTestId("add-automations-submit"));

    // Assert
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith(
        I18nKey.FACTORIES$ADD_AUTOMATIONS_PARTIAL,
      ),
    );
    expect(displaySuccessToast).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("add-automations-modal")).toBeInTheDocument();
    expect(
      within(modal)
        .getByTestId("add-automations-check-a-nightly")
        .closest("label"),
    ).toHaveTextContent(I18nKey.FACTORIES$ADD_AUTOMATIONS_ROW_FAILED);
    expect(
      within(modal).getByTestId("add-automations-check-a-nightly"),
    ).toBeChecked();
  });

  it("finds an automation on a later page of the org's list", async () => {
    // Arrange
    const filler = Array.from({ length: 50 }, (_, index) =>
      createAutomation({ id: `a-filler-${index}`, name: `Filler ${index}` }),
    );
    const late = createAutomation({ id: "a-late", name: "Late arrival" });
    vi.mocked(AutomationService.getAutomations).mockImplementation(
      async (_limit, offset, _runAs, _tag, factoryId) => {
        if (factoryId === "f-core")
          return { automations: [reviewer], total: 1 };
        return offset === 0
          ? { automations: filler, total: 51 }
          : { automations: [late], total: 51 };
      },
    );
    const user = userEvent.setup();
    const modal = await openAddAutomations(user);

    // Act
    await user.type(
      within(modal).getByTestId("add-automations-filter"),
      "late",
    );

    // Assert
    expect(
      await within(modal).findByTestId("add-automations-check-a-late"),
    ).toBeInTheDocument();
  });

  it("stays open while the save runs, so its result is reported", async () => {
    // Arrange
    const user = userEvent.setup();
    let finishSave: () => void = () => {};
    vi.mocked(AutomationService.updateAutomation).mockImplementation(
      (id) =>
        new Promise((resolve) => {
          finishSave = () =>
            resolve(createAutomation({ id, factory_id: "f-core" }));
        }),
    );
    const modal = await openAddAutomations(user);
    await user.click(
      await within(modal).findByTestId("add-automations-check-a-org"),
    );

    // Act
    await user.click(within(modal).getByTestId("add-automations-submit"));
    await user.keyboard("{Escape}");

    // Assert
    expect(screen.getByTestId("add-automations-modal")).toBeInTheDocument();
    expect(
      within(modal).getByRole("button", { name: I18nKey.BUTTON$CLOSE }),
    ).toBeDisabled();
    expect(
      within(modal).getByRole("button", { name: I18nKey.AUTOMATIONS$CANCEL }),
    ).toBeDisabled();

    // Act
    finishSave();

    // Assert
    await waitFor(() =>
      expect(displaySuccessToast).toHaveBeenCalledWith(
        I18nKey.FACTORIES$ADD_AUTOMATIONS_SUCCESS,
      ),
    );
    await waitFor(() =>
      expect(
        screen.queryByTestId("add-automations-modal"),
      ).not.toBeInTheDocument(),
    );
  });

  it("says so when a later page fails to load, and loads the rest on retry", async () => {
    // Arrange
    const filler = Array.from({ length: 50 }, (_, index) =>
      createAutomation({ id: `a-filler-${index}`, name: `Filler ${index}` }),
    );
    const late = createAutomation({ id: "a-late", name: "Late arrival" });
    let secondPageFails = true;
    vi.mocked(AutomationService.getAutomations).mockImplementation(
      async (_limit, offset, _runAs, _tag, factoryId) => {
        if (factoryId === "f-core")
          return { automations: [reviewer], total: 1 };
        if (offset === 0) return { automations: filler, total: 51 };
        if (secondPageFails) throw new Error("Service unavailable");
        return { automations: [late], total: 51 };
      },
    );
    const user = userEvent.setup();
    const modal = await openAddAutomations(user);

    // Assert
    const alert = await within(modal).findByTestId(
      "add-automations-partial-error",
    );
    expect(
      within(modal).getByTestId("add-automations-check-a-filler-0"),
    ).toBeInTheDocument();
    expect(
      within(modal).queryByTestId("add-automations-check-a-late"),
    ).not.toBeInTheDocument();

    // Act
    secondPageFails = false;
    await user.click(
      within(alert).getByRole("button", {
        name: I18nKey.AUTOMATIONS$ERROR_RETRY,
      }),
    );

    // Assert
    expect(
      await within(modal).findByTestId("add-automations-check-a-late"),
    ).toBeInTheDocument();
    expect(
      within(modal).queryByTestId("add-automations-partial-error"),
    ).not.toBeInTheDocument();
  });
});

describe("Automate list and automations in factories", () => {
  const showFactoryAutomations = "automations-show-factory-automations";

  const filtersTrigger = () =>
    screen.getByRole("button", { name: "AUTOMATIONS$FILTERS" });

  async function openFactoryAutomationsSwitch(
    user: ReturnType<typeof userEvent.setup>,
  ) {
    await user.click(filtersTrigger());
    return within(screen.getByTestId(showFactoryAutomations)).getByRole(
      "switch",
    );
  }

  it("lists only the automations that are in no factory, and asks the server for them", async () => {
    // Act
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");

    // Assert
    expect(
      screen.queryByTestId("automation-card-a-reviewer"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-card-a-triager"),
    ).not.toBeInTheDocument();
    expect(AutomationService.getAutomations).toHaveBeenCalledWith(
      50,
      0,
      undefined,
      undefined,
      undefined,
      false,
    );
  });

  it("lists the automations in factories as well once the toggle is on", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");

    // Act
    await user.click(await openFactoryAutomationsSwitch(user));

    // Assert
    expect(
      await screen.findByTestId("automation-card-a-reviewer"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("automation-card-a-triager")).toBeInTheDocument();
    expect(screen.getByTestId("automation-card-a-org")).toBeInTheDocument();
    expect(AutomationService.getAutomations).toHaveBeenLastCalledWith(
      50,
      0,
      undefined,
      undefined,
      undefined,
      undefined,
    );
  });

  it("keeps the toggle in the Filters panel, counts it, and clears it with Reset all", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");
    expect(screen.queryByTestId(showFactoryAutomations)).toBeNull();

    // Act
    const toggle = await openFactoryAutomationsSwitch(user);
    await user.click(toggle);

    // Assert
    expect(toggle).toBeChecked();
    expect(filtersTrigger()).toHaveTextContent("1");
    await user.click(screen.getByTestId("automations-filters-reset"));
    await waitFor(() =>
      expect(
        screen.queryByTestId("automation-card-a-reviewer"),
      ).not.toBeInTheDocument(),
    );
    expect(
      within(screen.getByTestId(showFactoryAutomations)).getByRole("switch"),
    ).not.toBeChecked();
  });

  it("still offers Group by beside Filters when the org has tags", async () => {
    // Arrange
    vi.mocked(AutomationService.listAutomationTags).mockResolvedValue([
      { tag: "software-factory", count: 2 },
    ]);

    // Act
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");

    // Assert
    expect(await screen.findByTestId("automations-group-by")).toBeVisible();
    expect(filtersTrigger()).toBeVisible();
    expect(screen.queryByTestId(showFactoryAutomations)).toBeNull();
  });

  it("drops automations in factories that an older service still sends", async () => {
    // Arrange
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [
        reviewer,
        createAutomation({ id: "a-org", name: "Org digest" }),
      ],
      total: 2,
    });

    // Act
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");

    // Assert
    expect(
      screen.queryByTestId("automation-card-a-reviewer"),
    ).not.toBeInTheDocument();
  });

  it("says why the list is empty when every automation is in a factory", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getAutomations).mockImplementation(
      async (_limit, _offset, _runAs, _tag, _factoryId, inFactory) => {
        const automations = inFactory === false ? [] : [reviewer, triager];
        return { automations, total: automations.length };
      },
    );

    // Act
    renderAt("/automate");
    const notice = await screen.findByTestId("automations-all-in-factories");

    // Assert
    expect(
      screen.queryByTestId("automation-card-a-reviewer"),
    ).not.toBeInTheDocument();
    expect(notice).toBeVisible();
    await user.click(await openFactoryAutomationsSwitch(user));
    expect(
      await screen.findByTestId("automation-card-a-reviewer"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("automations-all-in-factories"),
    ).not.toBeInTheDocument();
  });

  it("offers Clear filters, not the all-in-factories notice, when a tag matches none of the ungrouped automations", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.listAutomationTags).mockResolvedValue([
      { tag: "code-review", count: 1 },
    ]);
    vi.mocked(AutomationService.getAutomations).mockImplementation(
      async (_limit, _offset, _runAs, tag, _factoryId, inFactory) => {
        const automations = tag
          ? []
          : [
              reviewer,
              triager,
              createAutomation({ id: "a-org", name: "Org digest" }),
            ].filter((a) => inFactory !== false || !a.factory_id);
        return { automations, total: automations.length };
      },
    );
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");

    // Act
    await user.click(
      within(screen.getByTestId("automations-filters")).getByTestId(
        "dropdown-trigger",
      ),
    );
    await user.click(
      within(await screen.findByTestId("automations-filter-tag")).getByTestId(
        "dropdown-trigger",
      ),
    );
    await user.click(screen.getByTestId("automations-filter-tag-code-review"));

    // Assert
    expect(
      await screen.findByTestId("automations-filtered-empty"),
    ).toBeVisible();
    expect(screen.getByTestId("automations-clear-filters")).toBeVisible();
    expect(
      screen.queryByTestId("automations-all-in-factories"),
    ).not.toBeInTheDocument();
  });

  it("counts only the listed automations in the overview tile, and all of them once the toggle is on", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");
    const tile = () => screen.getByTestId("overview-tile-automations");

    // Assert
    expect(within(tile()).getByText("1", { exact: true })).toBeInTheDocument();

    // Act
    await user.click(await openFactoryAutomationsSwitch(user));

    // Assert
    await screen.findByTestId("automation-card-a-reviewer");
    expect(within(tile()).getByText("3", { exact: true })).toBeInTheDocument();
  });

  it("lists every automation, with no toggle, when factories are off", async () => {
    // Arrange
    vi.mocked(AutomationService.supportsFactories).mockReturnValue(false);

    // Act
    renderAt("/automate");
    await screen.findByTestId("automation-card-a-org");

    // Assert
    expect(screen.getByTestId("automation-card-a-reviewer")).toBeVisible();
    expect(screen.queryByTestId(showFactoryAutomations)).toBeNull();
  });

  it("has no toggle inside a factory, which lists its own automations", async () => {
    // Act
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    expect(screen.queryByTestId(showFactoryAutomations)).toBeNull();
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

  const showAutomationsInFactories = async (
    user: ReturnType<typeof userEvent.setup>,
  ) => {
    await screen.findByTestId("automation-card-a-org");
    await user.click(
      screen.getByRole("button", { name: "AUTOMATIONS$FILTERS" }),
    );
    await user.click(
      within(
        screen.getByTestId("automations-show-factory-automations"),
      ).getByRole("switch"),
    );
  };

  it("names the factory on an automation that is in one", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/automate");
    await showAutomationsInFactories(user);

    // Act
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
    await showAutomationsInFactories(user);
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
      undefined,
    );
    expect(AutomationService.getAutomations).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      undefined,
      undefined,
      undefined,
      undefined,
    );
  });

  it("shows the factory name over the Overview and Automations items", async () => {
    // Act
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    const nav = screen.getByTestId("factory-navbar-desktop");
    expect(within(nav).getByText("Core SDLC")).toBeInTheDocument();
    expect(
      within(nav)
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual([
      I18nKey.CONVERSATION$OVERVIEW,
      I18nKey.FACTORIES$AUTOMATIONS_NAV,
    ]);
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
      screen.getByTestId("automations-add-existing-automations"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("automations-import-automation"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("automations-git-sync"),
    ).not.toBeInTheDocument();
  });

  it("keeps Add automations out of the factory's kebab menu", async () => {
    // Arrange
    const user = userEvent.setup();
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Act
    await user.click(
      within(screen.getByTestId("factory-actions")).getByLabelText(
        I18nKey.AUTOMATIONS$ACTIONS_MENU,
      ),
    );

    // Assert
    expect(screen.getByText(I18nKey.FACTORIES$RENAME)).toBeInTheDocument();
    expect(
      screen.queryByText(I18nKey.FACTORIES$ADD_AUTOMATIONS),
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
    await screen.findByTestId("automation-card-a-org");

    // Act
    await user.click(screen.getByTestId("automations-add-automation"));
    expect(
      screen.queryByTestId("automations-add-existing-automations"),
    ).not.toBeInTheDocument();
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
    const card = await screen.findByTestId("automation-card-a-org");

    // Act
    await user.click(within(card).getByText("Org digest"));

    // Assert
    expect(screen.getByTestId("detail-route")).toHaveTextContent(
      /^\/automations\/a-org$/,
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

describe("a factory's description", () => {
  const described = createFactory({
    id: "f-core",
    name: "Core SDLC",
    description:
      "# Core SDLC\n\nReviews and triages **every** pull request.\n\n- [Runbook](https://example.com/runbook)\n\n<script>window.hacked = true</script>",
  });

  function serveFactory(factory: Factory) {
    vi.mocked(AutomationService.getFactory).mockResolvedValue(factory);
  }

  it("offers a Description page that renders the markdown", async () => {
    // Arrange
    const user = userEvent.setup();
    serveFactory(described);
    renderAt("/factories/f-core");

    // Act
    const [link] = await screen.findAllByTestId(
      "factory-navigation-description",
    );
    await user.click(link);

    // Assert
    const description = await screen.findByTestId("factory-description");
    expect(
      within(description).getByRole("heading", { name: "Core SDLC" }),
    ).toBeInTheDocument();
    expect(within(description).getByText("every").tagName).toBe("STRONG");
    expect(
      within(description).getByRole("link", { name: "Runbook" }),
    ).toHaveAttribute("href", "https://example.com/runbook");
  });

  it("lists Description before Automations in the navigation", async () => {
    // Arrange
    serveFactory(described);

    // Act
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    const nav = screen.getByTestId("factory-navbar-desktop");
    expect(
      within(nav)
        .getAllByRole("link")
        .map((link) => link.getAttribute("data-testid")),
    ).toEqual([
      "factory-navigation-overview",
      "factory-navigation-description",
      "factory-navigation-automations",
    ]);
  });

  it("scrolls to a heading when a table-of-contents link is clicked", async () => {
    // Arrange
    const user = userEvent.setup();
    serveFactory(
      createFactory({
        id: "f-core",
        name: "Core SDLC",
        description:
          "- [Setup](#setup)\n- [How it works](#how-it-works)\n\n## Setup\n\nFirst.\n\n## How it works\n\nSecond.",
      }),
    );
    renderAt("/factories/f-core/description");
    const description = await screen.findByTestId("factory-description");
    const target = within(description).getByRole("heading", {
      name: "How it works",
    });

    // Act
    await user.click(
      within(description).getByRole("link", { name: "How it works" }),
    );

    // Assert
    expect(target).toHaveAttribute("id", "user-content-how-it-works");
    expect(
      vi.mocked(HTMLElement.prototype.scrollIntoView).mock.contexts,
    ).toContain(target);
  });

  it("strips scripts from the description", async () => {
    // Arrange
    serveFactory(described);

    // Act
    renderAt("/factories/f-core/description");
    const description = await screen.findByTestId("factory-description");

    // Assert
    expect(description.querySelector("script")).toBeNull();
    expect((window as unknown as { hacked?: boolean }).hacked).toBeUndefined();
  });

  it.each([
    ["has a null description", { description: null }],
    ["has an empty description", { description: "" }],
    ["has a blank description", { description: "  \n " }],
    ["comes from a service that sends no description", {}],
  ])("hides the Description page when the factory %s", async (_name, patch) => {
    // Arrange
    serveFactory(createFactory({ id: "f-core", name: "Core SDLC", ...patch }));

    // Act
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    // Assert
    expect(
      screen.getAllByTestId("factory-navigation-automations").length,
    ).toBeGreaterThan(0);
    expect(
      screen.queryByTestId("factory-navigation-description"),
    ).not.toBeInTheDocument();
  });

  it("says there is no description when the page is opened directly", async () => {
    // Arrange
    serveFactory(createFactory({ id: "f-core", name: "Core SDLC" }));

    // Act
    renderAt("/factories/f-core/description");

    // Assert
    expect(
      await screen.findByTestId("factory-no-description"),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("factory-description")).not.toBeInTheDocument();
  });
});

describe("a factory's overview", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    onlineManager.setOnline(true);
    focusManager.setFocused(undefined);
  });

  /** Lifetime run counts by automation id, as the runs endpoint reports them. */
  function serveRunCounts(
    countsById: Record<string, { COMPLETED?: number; FAILED?: number }>,
  ) {
    vi.mocked(AutomationService.getAutomationRuns).mockImplementation(
      async (id) => {
        const counts = countsById[id];
        if (!counts) throw new Error("Runs unavailable");
        return {
          runs: [],
          total: (counts.COMPLETED ?? 0) + (counts.FAILED ?? 0),
          status_counts: counts,
        };
      },
    );
  }

  async function expectCards(expected: Record<string, string>) {
    await waitFor(() =>
      expect(
        Object.fromEntries(
          Object.keys(expected).map((card) => [
            card,
            screen.getByTestId(`factory-overview-${card}`).textContent,
          ]),
        ),
      ).toEqual(expected),
    );
  }

  it("adds up the runs of the factory's automations", async () => {
    // Arrange
    const user = userEvent.setup();
    serveRunCounts({
      "a-reviewer": { COMPLETED: 60, FAILED: 10 },
      "a-triager": { COMPLETED: 30 },
    });
    renderAt("/factories/f-core");

    // Act
    const [link] = await screen.findAllByTestId("factory-navigation-overview");
    await user.click(link);

    // Assert
    await expectCards({
      runs: "100",
      completed: "90",
      failed: "10",
      "success-rate": "90%",
    });
  });

  it("counts the automations on later pages", async () => {
    // Arrange
    vi.mocked(AutomationService.getAutomations).mockImplementation(
      async (_limit, offset) => ({
        automations: offset === 0 ? [reviewer] : [triager],
        total: 2,
      }),
    );
    serveRunCounts({
      "a-reviewer": { COMPLETED: 1 },
      "a-triager": { COMPLETED: 2, FAILED: 1 },
    });

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    await expectCards({
      runs: "4",
      completed: "3",
      failed: "1",
      "success-rate": "75%",
    });
  });

  it("shows no partial totals when one automation's runs cannot be read", async () => {
    // Arrange
    serveRunCounts({ "a-reviewer": { COMPLETED: 60, FAILED: 10 } });

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    await expectCards({
      runs: "—",
      completed: "—",
      failed: "—",
      "success-rate": "—",
    });
  });

  it("claims no success rate for a factory with no runs", async () => {
    // Act
    renderAt("/factories/f-docs/overview");

    // Assert
    await expectCards({
      runs: "0",
      completed: "0",
      failed: "0",
      "success-rate": "—",
    });
  });

  it("offers a retry when the automations cannot be listed", async () => {
    // Arrange
    const user = userEvent.setup();
    serveRunCounts({ "a-reviewer": {}, "a-triager": { COMPLETED: 5 } });
    vi.mocked(AutomationService.getAutomations).mockRejectedValueOnce(
      new Error("Service unavailable"),
    );
    renderAt("/factories/f-core/overview");

    // Act
    await user.click(await screen.findByText(I18nKey.AUTOMATIONS$ERROR_RETRY));

    // Assert
    await expectCards({ runs: "5", completed: "5" });
  });

  it("claims no numbers while the list waits for the network", async () => {
    // Arrange: the connection drops once the factory itself is loaded.
    serveRunCounts({ "a-reviewer": { COMPLETED: 1 }, "a-triager": {} });
    vi.mocked(AutomationService.getFactory).mockImplementationOnce(async () => {
      onlineManager.setOnline(false);
      return coreFactory;
    });

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    const runs = await screen.findByTestId("factory-overview-runs");
    expect(runs).toHaveTextContent("…");
    act(() => onlineManager.setOnline(true));
    await expectCards({ runs: "1", completed: "1", failed: "0" });
  });

  it("keeps the numbers when a refresh fails", async () => {
    // Arrange
    serveRunCounts({ "a-reviewer": { COMPLETED: 3 }, "a-triager": {} });
    renderAt("/factories/f-core/overview");
    await expectCards({ runs: "3" });
    vi.mocked(AutomationService.getAutomations).mockClear();
    vi.mocked(AutomationService.getAutomations).mockRejectedValue(
      new Error("Service unavailable"),
    );

    // Act
    act(() => {
      focusManager.setFocused(false);
      focusManager.setFocused(true);
    });
    await waitFor(() =>
      expect(AutomationService.getAutomations).toHaveBeenCalled(),
    );
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));

    // Assert
    await expectCards({ runs: "3", completed: "3" });
  });
});

describe("a factory's overview when dashboards are off", () => {
  beforeEach(() => {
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
      {
        key: "factory_dashboards",
        label: "Factory dashboards",
        description: "Shows a factory's Overview.",
        enabled: false,
      },
    ]);
  });

  it("leaves the Overview item out of the factory navigation", async () => {
    renderAt("/factories/f-core");
    await screen.findByTestId("automation-card-a-reviewer");

    expect(
      screen.queryByTestId("factory-navigation-overview"),
    ).not.toBeInTheDocument();
    expect(
      screen.getAllByTestId("factory-navigation-automations").length,
    ).toBeGreaterThan(0);
  });

  it("explains why on a deep link and shows no cards or layout editor", async () => {
    renderAt("/factories/f-core/overview");

    expect(await screen.findByTestId("overview-unsupported")).toBeVisible();
    expect(
      screen.queryByTestId("factory-overview-grid"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("factory-overview-runs"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText(I18nKey.FACTORIES$EDIT_LAYOUT),
    ).not.toBeInTheDocument();
    expect(AutomationService.getAutomationRuns).not.toHaveBeenCalled();
  });
});

describe("sample cards on a factory's overview", () => {
  async function editLayout(user: ReturnType<typeof userEvent.setup>) {
    renderAt("/factories/f-core/overview");
    await user.click(await screen.findByText(I18nKey.FACTORIES$EDIT_LAYOUT));
  }

  it("adds a sample Metric card that reads its fixture data", async () => {
    // Arrange
    const user = userEvent.setup();
    await editLayout(user);

    // Act
    await user.click(
      within(
        screen.getAllByTestId("factory-card-option-sample:tokens-per-day")[0],
      ).getByRole("button"),
    );

    // Assert
    expect(
      await screen.findByTestId("factory-card-value-sample:tokens-per-day"),
    ).toHaveTextContent("2.80B");
    expect(
      within(
        screen.getByTestId("factory-card-sample:tokens-per-day"),
      ).getAllByTestId("metric-bar"),
    ).toHaveLength(6);
  });

  it("saves a card's view options with the layout", async () => {
    // Arrange
    const user = userEvent.setup();
    await editLayout(user);
    await user.click(
      within(
        screen.getAllByTestId(
          "factory-card-option-sample:merged-prs-per-day",
        )[0],
      ).getByRole("button"),
    );

    // Act
    await user.click(
      screen.getByTestId("factory-card-options-sample:merged-prs-per-day"),
    );
    const popover = screen.getByTestId("factory-card-options-popover");
    await user.selectOptions(
      within(popover).getByTestId("factory-card-option-headline"),
      "window_total",
    );
    await user.selectOptions(
      within(popover).getByTestId("factory-card-option-window"),
      "7d",
    );
    await user.type(
      within(popover).getByTestId("factory-card-option-title"),
      "Merged this week",
    );
    await user.click(screen.getByText(I18nKey.BUTTON$SAVE));

    // Assert
    const card = screen.getByTestId("factory-card-sample:merged-prs-per-day");
    await waitFor(() =>
      expect(
        within(card).getByTestId(
          "factory-card-value-sample:merged-prs-per-day",
        ),
      ).toHaveTextContent("179"),
    );
    expect(within(card).getByText("Merged this week")).toBeInTheDocument();
    const [saved] = Object.entries(window.localStorage).filter(([key]) =>
      key.endsWith(":f-core"),
    );
    expect(JSON.parse(saved[1])).toContainEqual({
      id: "sample:merged-prs-per-day",
      size: "large",
      view: {
        headline: "window_total",
        window: "7d",
        title: "Merged this week",
      },
    });
  });

  async function addMergedPrs(user: ReturnType<typeof userEvent.setup>) {
    await editLayout(user);
    await user.click(
      within(
        screen.getAllByTestId(
          "factory-card-option-sample:merged-prs-per-day",
        )[0],
      ).getByRole("button"),
    );
    return screen.getByTestId("factory-card-options-sample:merged-prs-per-day");
  }

  it("closes the options on Escape and gives focus back to their button", async () => {
    // Arrange
    const user = userEvent.setup();
    const trigger = await addMergedPrs(user);
    await user.click(trigger);
    await user.click(
      within(screen.getByTestId("factory-card-options-popover")).getByTestId(
        "factory-card-option-title",
      ),
    );

    // Act
    await user.keyboard("{Escape}");

    // Assert
    expect(screen.queryByTestId("factory-card-options-popover")).toBeNull();
    expect(trigger).toHaveFocus();
    expect(screen.getByText(I18nKey.BUTTON$SAVE)).toBeInTheDocument();
  });

  it("puts the declared view back with Use defaults", async () => {
    // Arrange
    const user = userEvent.setup();
    const trigger = await addMergedPrs(user);
    await user.click(trigger);
    const popover = screen.getByTestId("factory-card-options-popover");
    await user.selectOptions(
      within(popover).getByTestId("factory-card-option-chart"),
      "sparkline",
    );
    const card = screen.getByTestId("factory-card-sample:merged-prs-per-day");
    expect(within(card).getByTestId("metric-sparkline")).toBeInTheDocument();

    // Act
    await user.click(within(popover).getByTestId("factory-card-options-reset"));

    // Assert
    expect(
      within(popover).getByTestId("factory-card-option-chart"),
    ).toHaveValue("bars");
    expect(within(card).queryByTestId("metric-sparkline")).toBeNull();
    expect(within(card).getAllByTestId("metric-bar").length).toBeGreaterThan(0);
    expect(
      within(popover).getByTestId("factory-card-options-reset"),
    ).toBeDisabled();
  });

  it("keeps a card's view options when it is resized", async () => {
    // Arrange
    const user = userEvent.setup();
    const trigger = await addMergedPrs(user);
    await user.click(trigger);
    await user.selectOptions(
      within(screen.getByTestId("factory-card-options-popover")).getByTestId(
        "factory-card-option-chart",
      ),
      "sparkline",
    );
    await user.keyboard("{Escape}");

    // Act
    await user.click(
      screen.getByRole("button", {
        name: `Merged PRs per day: ${I18nKey.FACTORIES$CARD_SIZE_WIDE}`,
      }),
    );
    await user.click(screen.getByText(I18nKey.BUTTON$SAVE));

    // Assert
    const [saved] = Object.entries(window.localStorage).filter(([key]) =>
      key.endsWith(":f-core"),
    );
    expect(JSON.parse(saved[1])).toContainEqual({
      id: "sample:merged-prs-per-day",
      size: "wide",
      view: { chart: "sparkline" },
    });
    expect(
      within(
        screen.getByTestId("factory-card-sample:merged-prs-per-day"),
      ).getByTestId("metric-sparkline"),
    ).toBeInTheDocument();
  });

  it("offers a built-in run card no options its run counts cannot answer", async () => {
    // Arrange
    const user = userEvent.setup();
    await editLayout(user);

    // Act
    await user.click(screen.getByTestId("factory-card-options-builtin:runs"));

    // Assert
    const popover = screen.getByTestId("factory-card-options-popover");
    expect(
      within(popover).getByTestId("factory-card-option-footer"),
    ).toBeInTheDocument();
    expect(
      within(popover).queryByTestId("factory-card-option-window"),
    ).toBeNull();
    expect(
      within(popover).queryByTestId("factory-card-option-chart"),
    ).toBeNull();
  });

  it("keeps an explicitly empty saved layout empty", async () => {
    // Arrange
    window.localStorage.setItem(
      "oh:factory-overview-layout:local-1:-:f-core",
      "[]",
    );

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    expect(await screen.findByTestId("factory-overview-empty")).toBeVisible();
    expect(screen.queryByTestId("factory-overview-runs")).toBeNull();
  });
});

describe("installed metric card on a factory overview", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.mocked(AutomationService.getFactory).mockImplementation(async (id) => {
      if (id === metricFactory.id) return metricFactory;
      throw Object.assign(new Error("Not found"), { status: 404 });
    });
  });

  it("renders the first installed scalar declaration with its declared window", async () => {
    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    const card = await screen.findByTestId("factory-card-merged-prs");
    expect(card).toHaveAttribute("data-size", "wide");
    expect(within(card).getByText("Merged PRs")).toBeInTheDocument();
    await waitFor(() =>
      expect(
        within(card).getByTestId("factory-card-value-merged-prs"),
      ).toHaveTextContent("1"),
    );
    expect(within(card).getByTestId("metric-card-unit")).toHaveTextContent(
      "PRs",
    );
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
      "f-core",
      [
        expect.objectContaining({
          cardId: "merged-prs",
          window: "7d",
          key: { name: "merged_prs", kind: "level", reporting: "events" },
          operation: "last",
          headline: "latest",
          bucket: null,
        }),
      ],
    );
  });

  it("does not request installed card reads when the capability is unavailable", async () => {
    vi.mocked(
      AutomationService.supportsFactoryMetricCardReads,
    ).mockReturnValue(false);

    renderAt("/factories/f-core/overview");

    await screen.findByTestId("factory-overview-runs");
    expect(screen.queryByTestId("factory-card-merged-prs")).toBeNull();
    expect(AutomationService.readFactoryPageCards).not.toHaveBeenCalled();
    expect(AutomationService.streamFactoryPageCardReads).not.toHaveBeenCalled();
  });

  it("applies live card replacements without reloading", async () => {
    // Arrange
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockImplementation(
      async (_factoryId, _requests, options) => {
        options.onCard({
          cardId: "merged-prs",
          asOf: "2026-12-17T00:01:00Z",
          result: {
            value: 2,
            count: 2,
            headline: "window_total",
            window: {
              label: "7d",
              since: "2026-12-10T00:00:00Z",
              until: "2026-12-17T00:01:00Z",
            },
            total: 2,
          },
        });
        return new Promise(() => {});
      },
    );

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    const card = await screen.findByTestId("factory-card-merged-prs");
    await waitFor(() =>
      expect(
        within(card).getByTestId("factory-card-value-merged-prs"),
      ).toHaveTextContent("2"),
    );
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(AutomationService.streamFactoryPageCardReads).toHaveBeenCalledTimes(
      1,
    );
  });
});
