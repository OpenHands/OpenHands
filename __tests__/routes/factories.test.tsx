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
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { AUTOMATION_ID_TAG_KEY } from "#/api/agent-server-adapter";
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
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import type {
  Automation,
  Factory,
  FactoryCardOptionsEntry,
  FactoryPage,
} from "#/types/automation";
import type { MetricCardRead } from "#/types/factory-cards";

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
    listAutomationRuns: vi.fn(),
    listAutomationTags: vi.fn(),
    listServerDrafts: vi.fn(),
    getCapabilities: vi.fn(),
    supportsAutomationDrafts: vi.fn(),
    supportsFactories: vi.fn(),
    supportsFactoryMetricCardReads: vi.fn(),
    supportsFactoryPageCardDisplay: vi.fn(),
    supportsFactoryPageCardOptions: vi.fn(),
    supportsFactoryPageSampleCards: vi.fn(),
    listFactories: vi.fn(),
    getFactory: vi.fn(),
    getFactoryPage: vi.fn(),
    saveFactoryPage: vi.fn(),
    getFactoryCardOptions: vi.fn(),
    patchFactoryCardOptions: vi.fn(),
    deleteFactoryCardOptions: vi.fn(),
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
const tableFactory = createFactory({
  id: "f-table",
  name: "Table factory",
  metric_cards: [
    {
      id: "active-conversations",
      type: "table",
      title: "Active conversations",
      description: "newest first",
      query: {
        key: "active_conversations",
        stream_name: "factory-metrics",
        headline_key: "active_conversations_total",
      },
      display: { format: "number", unit: "running now" },
      sizes: ["full"],
      default_view: { size: "full", max_rows: 2 },
    },
  ],
  outcome_keys: {
    active_conversations: {
      type: "json",
      shape: "table.v1",
      columns: [
        { name: "repo", title: "Repo", type: "string" },
        { name: "issue", title: "Issue", type: "string" },
        { name: "conv", title: "Conv", type: "string" },
        { name: "started", title: "Started", type: "number" },
      ],
    },
    active_conversations_total: { type: "number", kind: "level" },
  },
});
const docsFactory = createFactory({
  id: "f-docs",
  name: "Docs",
  automation_count: 0,
});
/** What the service answers for a page nobody has arranged. */
const unsavedPage: FactoryPage = {
  id: "default",
  name: "Default",
  cards: null,
  version: 0,
};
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

/** `beside` is drawn next to the routes, inside the router. */
function renderAt(path: string, beside?: React.ReactNode) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <MemoryRouter initialEntries={[path]}>
          <RouterNavigation>
            {beside}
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
              <Route
                path="/conversations/:conversationId"
                element={<LocationProbe testId="conversation-route" />}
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
  vi.mocked(AutomationService.supportsFactoryMetricCardReads).mockReturnValue(
    true,
  );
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
  vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(unsavedPage);
  vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue([
    {
      cardId: "merged-prs",
      placementId: "merged-prs",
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
    expect(AutomationService.getAutomations).toHaveBeenCalledWith(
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
    expect(AutomationService.getFactoryPage).not.toHaveBeenCalled();
    expect(AutomationService.getAutomationRuns).not.toHaveBeenCalled();
  });
});

describe("a factory's saved overview layout", () => {
  const failedThenRuns: FactoryPage = {
    ...unsavedPage,
    cards: [
      { card_id: "platform:failed", view: { size: "large" } },
      { card_id: "platform:runs", view: { size: "small" } },
    ],
    version: 2,
  };

  const shownCards = () =>
    [
      ...screen
        .getByTestId("factory-overview-grid")
        .querySelectorAll("[data-card]"),
    ].map((card) => [
      card.getAttribute("data-card"),
      card.getAttribute("data-size"),
    ]);

  const saveButton = () =>
    screen.queryByRole("button", { name: I18nKey.BUTTON$SAVE });

  async function editLayout(user: ReturnType<typeof userEvent.setup>) {
    await user.click(
      await screen.findByRole("button", {
        name: I18nKey.FACTORIES$EDIT_LAYOUT,
      }),
    );
  }

  it("shows the cards someone saved, in their order and sizes", async () => {
    // Arrange
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    await screen.findByTestId("factory-card-platform:failed");
    expect(shownCards()).toEqual([
      ["platform:failed", "large"],
      ["platform:runs", "small"],
    ]);
    expect(AutomationService.getFactoryPage).toHaveBeenCalledWith("f-core");
  });

  it("shows a page that was saved with no cards as empty", async () => {
    // Arrange
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [],
      version: 1,
    });

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    expect(
      await screen.findByTestId("factory-overview-empty"),
    ).toBeInTheDocument();
  });

  it("saves the changed cards with the version the changes started from", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );
    vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
      async (_factoryId, body) => ({
        ...unsavedPage,
        cards: body.cards,
        version: 3,
      }),
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await user.click(
      within(screen.getByTestId("factory-card-platform:runs")).getByTitle(
        I18nKey.FACTORIES$CARD_SIZE_TALL,
      ),
    );
    await user.click(
      within(screen.getByTestId("factory-card-platform:failed")).getByRole(
        "button",
        { name: I18nKey.FACTORIES$REMOVE_CARD },
      ),
    );
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
      cards: [{ card_id: "platform:runs", view: { size: "tall" } }],
      version: 2,
    });
    expect(shownCards()).toEqual([["platform:runs", "tall"]]);
  });

  it.each([
    {
      service: "saves them",
      display: true,
      saved: { title: "All runs", footer: "as_of" },
    },
    // An older service refuses either field, which would refuse the whole save.
    { service: "does not save them", display: false, saved: {} },
  ])(
    "saves a card's new title and footer when the service $service",
    async ({ display, saved }) => {
      // Arrange
      const user = userEvent.setup();
      vi.mocked(
        AutomationService.supportsFactoryPageCardDisplay,
      ).mockReturnValue(display);
      vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
        failedThenRuns,
      );
      vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
        async (_factoryId, body) => ({
          ...unsavedPage,
          cards: body.cards,
          version: 3,
        }),
      );
      renderAt("/factories/f-core/overview");
      await editLayout(user);

      // Act
      await user.click(
        screen.getByTestId("factory-card-options-platform:runs"),
      );
      await user.type(
        screen.getByTestId("factory-card-option-title"),
        "  All runs ",
      );
      await user.selectOptions(
        screen.getByTestId("factory-card-option-footer"),
        "as_of",
      );
      await user.click(saveButton()!);

      // Assert
      await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
      expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
        cards: [
          { card_id: "platform:failed", view: { size: "large" } },
          { card_id: "platform:runs", view: { size: "small", ...saved } },
        ],
        version: 2,
      });
      expect(
        within(screen.getByTestId("factory-card-platform:runs")).queryByText(
          "All runs",
        ) !== null,
      ).toBe(display);
    },
  );

  it("keeps each placement's own title and footer through a save and a reload", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.supportsFactoryPageCardDisplay).mockReturnValue(
      true,
    );
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [
        { card_id: "platform:runs", view: { size: "small" } },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "small" },
        },
      ],
      version: 2,
    });
    let saved: FactoryPage | undefined;
    vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
      async (_factoryId, body) => {
        saved = { ...unsavedPage, cards: body.cards, version: 3 };
        return saved;
      },
    );
    const { unmount } = renderAt("/factories/f-core/overview");
    await editLayout(user);
    const setDisplay = async (
      placementId: string,
      title: string,
      footer: string,
    ) => {
      await user.click(
        screen.getByTestId(`factory-card-options-${placementId}`),
      );
      await user.type(screen.getByTestId("factory-card-option-title"), title);
      await user.selectOptions(
        screen.getByTestId("factory-card-option-footer"),
        footer,
      );
      await user.click(
        screen.getByTestId(`factory-card-options-${placementId}`),
      );
    };

    // Act
    await setDisplay("platform:runs", "Runs this week", "as_of");
    await setDisplay("platform:runs-2", "Runs today", "total");
    await user.click(saveButton()!);
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    unmount();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(saved!);
    renderAt("/factories/f-core/overview");

    // Assert
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
      cards: [
        {
          card_id: "platform:runs",
          view: { size: "small", title: "Runs this week", footer: "as_of" },
        },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "small", title: "Runs today", footer: "total" },
        },
      ],
      version: 2,
    });
    const first = await screen.findByTestId("factory-card-platform:runs");
    const second = screen.getByTestId("factory-card-platform:runs-2");
    expect(within(first).getByText("Runs this week")).toBeInTheDocument();
    expect(within(first).queryByText("Runs today")).toBeNull();
    expect(
      await within(first).findByTestId("metric-card-footer"),
    ).toHaveTextContent(I18nKey.FACTORY_CARDS$FOOTER_AS_OF);
    expect(within(second).getByText("Runs today")).toBeInTheDocument();
    expect(within(second).queryByText("Runs this week")).toBeNull();
    expect(
      await within(second).findByTestId("metric-card-footer"),
    ).toHaveTextContent(I18nKey.FACTORY_CARDS$FOOTER_TOTAL);
  });

  it("keeps a card in the picker after it is placed, and places it again", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.supportsFactoryPageCardDisplay).mockReturnValue(
      true,
    );
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );
    vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
      async (_factoryId, body) => ({
        ...unsavedPage,
        cards: body.cards,
        version: 3,
      }),
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);
    const [picker] = await screen.findAllByTestId("factory-card-picker");

    // Act
    await user.click(
      within(
        within(picker).getByTestId("factory-card-option-platform:runs"),
      ).getByRole("button", { name: I18nKey.FACTORIES$ADD_CARD }),
    );
    expect(shownCards().map(([id]) => id)).toEqual([
      "platform:failed",
      "platform:runs",
      "platform:runs-2",
    ]);
    expect(
      within(picker).getByTestId("factory-card-option-platform:runs"),
    ).toBeInTheDocument();
    await user.click(saveButton()!);

    // Assert: the page has the card twice, and the picker still lists it.
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
      cards: [
        { card_id: "platform:failed", view: { size: "large" } },
        { card_id: "platform:runs", view: { size: "small" } },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "small" },
        },
      ],
      version: 2,
    });
    expect(shownCards()).toEqual([
      ["platform:failed", "large"],
      ["platform:runs", "small"],
      ["platform:runs-2", "small"],
    ]);
  });

  it("lists only the cards that are not on the page when the service takes no repeated card", async () => {
    // Arrange: a service from before 2.2.0 refuses `placement_id`.
    const user = userEvent.setup();
    vi.mocked(AutomationService.supportsFactoryPageCardDisplay).mockReturnValue(
      false,
    );
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );
    renderAt("/factories/f-core/overview");

    // Act
    await editLayout(user);
    const [picker] = await screen.findAllByTestId("factory-card-picker");

    // Assert: the cards on the page are not offered again.
    expect(
      within(picker).queryByTestId("factory-card-option-platform:runs"),
    ).not.toBeInTheDocument();
    expect(
      within(picker).queryByTestId("factory-card-option-platform:failed"),
    ).not.toBeInTheDocument();
    expect(
      within(picker).getByTestId("factory-card-option-platform:runs-per-day"),
    ).toBeInTheDocument();
  });

  it("shows a card placed twice and removes only the placement that was chosen", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [
        { card_id: "platform:runs", view: { size: "small" } },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "tall" },
        },
      ],
      version: 4,
    });
    vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
      async (_factoryId, body) => ({
        ...unsavedPage,
        cards: body.cards,
        version: 5,
      }),
    );
    renderAt("/factories/f-core/overview");
    await screen.findByTestId("factory-card-platform:runs-2");
    expect(shownCards()).toEqual([
      ["platform:runs", "small"],
      ["platform:runs-2", "tall"],
    ]);
    await editLayout(user);

    // Act
    await user.click(
      within(screen.getByTestId("factory-card-platform:runs")).getByRole(
        "button",
        { name: I18nKey.FACTORIES$REMOVE_CARD },
      ),
    );
    await user.click(saveButton()!);

    // Assert: the second placement, with its own size and id, is what stays.
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
      cards: [
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "tall" },
        },
      ],
      version: 4,
    });
    expect(shownCards()).toEqual([["platform:runs-2", "tall"]]);
  });

  it.each([
    {
      service: "saves titles and footers",
      display: true,
      hint: I18nKey.FACTORIES$EDIT_LAYOUT_HINT_WITH_DISPLAY,
      other: I18nKey.FACTORIES$EDIT_LAYOUT_HINT,
    },
    {
      service: "saves sizes only",
      display: false,
      hint: I18nKey.FACTORIES$EDIT_LAYOUT_HINT,
      other: I18nKey.FACTORIES$EDIT_LAYOUT_HINT_WITH_DISPLAY,
    },
  ])(
    "says what Save keeps when the service $service",
    async ({ display, hint, other }) => {
      // Arrange
      const user = userEvent.setup();
      vi.mocked(
        AutomationService.supportsFactoryPageCardDisplay,
      ).mockReturnValue(display);
      vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
        failedThenRuns,
      );
      renderAt("/factories/f-core/overview");

      // Act
      await editLayout(user);

      // Assert
      expect(screen.getByText(hint)).toBeInTheDocument();
      expect(screen.queryByText(other)).not.toBeInTheDocument();
    },
  );

  it("offers the runs per day card every size, small to full like the other cards, and resizes it", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "platform:runs-per-day", view: { size: "large" } }],
      version: 2,
    });
    renderAt("/factories/f-core/overview");
    await editLayout(user);
    const card = screen.getByTestId("factory-card-platform:runs-per-day");

    // Act
    await user.click(
      within(card).getByTitle(I18nKey.FACTORIES$CARD_SIZE_SMALL),
    );

    // Assert
    expect(
      [...card.querySelectorAll("button[aria-pressed]")].map((button) =>
        button.getAttribute("title"),
      ),
    ).toEqual([
      I18nKey.FACTORIES$CARD_SIZE_SMALL,
      I18nKey.FACTORIES$CARD_SIZE_TALL,
      I18nKey.FACTORIES$CARD_SIZE_LARGE,
      I18nKey.FACTORIES$CARD_SIZE_FULL,
    ]);
    expect(card).toHaveAttribute("data-size", "small");
  });

  it("draws the runs per day card without color", async () => {
    // Arrange
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "platform:runs-per-day", view: { size: "large" } }],
      version: 2,
    });

    vi.mocked(AutomationService.listAutomationRuns).mockResolvedValue({
      runs: [],
      total: 0,
    });

    // Act
    renderAt("/factories/f-core/overview");
    await waitFor(() =>
      expect(screen.getAllByTestId("runs-per-day-bar")).toHaveLength(7),
    );

    // Assert
    const card = screen.getByTestId("factory-card-platform:runs-per-day");
    expect(card.innerHTML).not.toMatch(/\b(bg|text|border)-(info|danger)\b/);
  });

  it("does not save over a layout that changed after the editing started", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );
    vi.mocked(AutomationService.saveFactoryPage).mockRejectedValue(
      Object.assign(new Error("Conflict"), { status: 409 }),
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act: the page is loaded again in the background with a newer version.
    vi.mocked(AutomationService.getFactoryPage).mockClear();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...failedThenRuns,
      version: 5,
    });
    act(() => {
      focusManager.setFocused(false);
      focusManager.setFocused(true);
    });
    await waitFor(() =>
      expect(AutomationService.getFactoryPage).toHaveBeenCalled(),
    );
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    await user.click(saveButton()!);

    // Assert
    await screen.findByTestId("factory-layout-conflict");
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith(
      "f-core",
      expect.objectContaining({ version: 2 }),
    );
    focusManager.setFocused(undefined);
  });

  it("saves no cards for a reset, so the page follows the default layout", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );
    vi.mocked(AutomationService.saveFactoryPage).mockResolvedValue({
      ...unsavedPage,
      version: 3,
    });
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await user.click(
      screen.getByRole("button", { name: I18nKey.FACTORIES$RESET_LAYOUT }),
    );
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
      cards: null,
      version: 2,
    });
    expect(shownCards().map(([id]) => id)).toEqual([
      "platform:runs",
      "platform:completed",
      "platform:failed",
      "platform:success-rate",
      "platform:runs-per-day",
    ]);
  });

  it("keeps the changes when someone else saved first, and loads their layout on request", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );
    vi.mocked(AutomationService.saveFactoryPage).mockRejectedValue(
      Object.assign(new Error("Conflict"), { status: 409 }),
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);
    await user.click(
      within(screen.getByTestId("factory-card-platform:runs")).getByTitle(
        I18nKey.FACTORIES$CARD_SIZE_TALL,
      ),
    );

    // Act
    await user.click(saveButton()!);
    const notice = await screen.findByTestId("factory-layout-conflict");

    // Assert: still editing, with the change that was not saved.
    expect(shownCards()).toContainEqual(["platform:runs", "tall"]);
    expect(saveButton()).toBeInTheDocument();
    expect(displayErrorToast).not.toHaveBeenCalled();

    // Act: the other person's layout is loaded instead.
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "platform:completed", view: { size: "small" } }],
      version: 3,
    });
    await user.click(
      within(notice).getByRole("button", {
        name: I18nKey.FACTORIES$LAYOUT_LOAD_LATEST,
      }),
    );

    // Assert
    await waitFor(() =>
      expect(shownCards()).toEqual([["platform:completed", "small"]]),
    );
    expect(saveButton()).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("factory-layout-conflict"),
    ).not.toBeInTheDocument();
  });

  it("reports a save that fails and keeps the changes", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.saveFactoryPage).mockRejectedValue(
      Object.assign(new Error("Forbidden"), { status: 403 }),
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(displayErrorToast).toHaveBeenCalledTimes(1));
    expect(saveButton()).toBeInTheDocument();
    expect(
      screen.queryByTestId("factory-layout-conflict"),
    ).not.toBeInTheDocument();
  });

  it("shows the default cards and offers no editing on a service without factory pages", async () => {
    // Arrange
    vi.mocked(AutomationService.getFactoryPage).mockRejectedValue(
      Object.assign(new Error("Not Found"), { status: 404 }),
    );

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    await screen.findByTestId("factory-card-platform:runs");
    expect(screen.getByTestId("factory-actions")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: I18nKey.FACTORIES$EDIT_LAYOUT }),
    ).not.toBeInTheDocument();
  });

  it("offers a retry when the saved layout cannot be loaded", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactoryPage).mockRejectedValueOnce(
      Object.assign(new Error("Forbidden"), { status: 403 }),
    );
    renderAt("/factories/f-core/overview");

    // Act
    expect(
      await screen.findByText(I18nKey.FACTORIES$LAYOUT_LOAD_ERROR),
    ).toBeInTheDocument();
    await user.click(screen.getByText(I18nKey.AUTOMATIONS$ERROR_RETRY));

    // Assert
    expect(
      await screen.findByTestId("factory-card-platform:runs"),
    ).toBeInTheDocument();
  });

  it("shows the saved layout to someone who cannot manage automations, without editing", async () => {
    // Arrange
    permissionMocks.canManage = false;
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(
      failedThenRuns,
    );

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    await screen.findByTestId("factory-card-platform:failed");
    expect(
      screen.queryByRole("button", { name: I18nKey.FACTORIES$EDIT_LAYOUT }),
    ).not.toBeInTheDocument();
  });

  it("does not ask for the layout outside the Overview", async () => {
    // Act
    renderAt("/factories/f-core");

    // Assert
    await screen.findAllByTestId("factory-navigation-overview");
    expect(AutomationService.getFactoryPage).not.toHaveBeenCalled();
  });

  describe("while a save is on its way, or was refused", () => {
    const docsPage: FactoryPage = {
      ...unsavedPage,
      cards: [{ card_id: "platform:completed", view: { size: "small" } }],
      version: 5,
    };

    /** Goes from one factory's Overview straight to another's. */
    function OpenDocsFactory() {
      const navigate = useNavigate();
      return (
        <button
          type="button"
          onClick={() => navigate("/factories/f-docs/overview")}
        >
          open docs
        </button>
      );
    }

    /** A save that answers only when the test says so. */
    function holdSaves() {
      let answer = () => {};
      vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
        (_factoryId, body) =>
          new Promise((resolve) => {
            answer = () =>
              resolve({ ...unsavedPage, cards: body.cards, version: 3 });
          }),
      );
      return () => act(async () => answer());
    }

    beforeEach(() => {
      vi.mocked(AutomationService.getFactoryPage).mockImplementation(
        async (id) => (id === "f-core" ? failedThenRuns : docsPage),
      );
    });

    it("keeps a save's answer on the factory it was sent for", async () => {
      // Arrange
      const user = userEvent.setup();
      const answerSave = holdSaves();
      renderAt("/factories/f-core/overview", <OpenDocsFactory />);
      await editLayout(user);
      await user.click(
        within(screen.getByTestId("factory-card-platform:runs")).getByTitle(
          I18nKey.FACTORIES$CARD_SIZE_TALL,
        ),
      );
      await user.click(saveButton()!);

      // Act: the other factory is opened before the save is answered.
      await user.click(screen.getByRole("button", { name: "open docs" }));
      await waitFor(() =>
        expect(shownCards()).toEqual([["platform:completed", "small"]]),
      );
      await answerSave();

      // Assert
      expect(shownCards()).toEqual([["platform:completed", "small"]]);
    });

    it("keeps a change made after Save was pressed", async () => {
      // Arrange
      const user = userEvent.setup();
      const answerSave = holdSaves();
      renderAt("/factories/f-core/overview");
      await editLayout(user);
      await user.click(
        within(screen.getByTestId("factory-card-platform:runs")).getByTitle(
          I18nKey.FACTORIES$CARD_SIZE_TALL,
        ),
      );
      await user.click(saveButton()!);

      // Act
      await user.click(
        within(screen.getByTestId("factory-card-platform:failed")).getByRole(
          "button",
          { name: I18nKey.FACTORIES$REMOVE_CARD },
        ),
      );
      await answerSave();

      // Assert: the removal is still there, to be saved next.
      expect(shownCards()).toEqual([["platform:runs", "tall"]]);
      expect(saveButton()).toBeInTheDocument();
    });

    it("does not report a refused save on another factory", async () => {
      // Arrange
      const user = userEvent.setup();
      vi.mocked(AutomationService.saveFactoryPage).mockRejectedValue(
        Object.assign(new Error("Conflict"), { status: 409 }),
      );
      renderAt("/factories/f-core/overview", <OpenDocsFactory />);
      await editLayout(user);
      await user.click(saveButton()!);
      await screen.findByTestId("factory-layout-conflict");

      // Act
      await user.click(screen.getByRole("button", { name: "open docs" }));
      await waitFor(() =>
        expect(shownCards()).toEqual([["platform:completed", "small"]]),
      );
      await editLayout(user);

      // Assert
      expect(saveButton()).toBeInTheDocument();
      expect(
        screen.queryByTestId("factory-layout-conflict"),
      ).not.toBeInTheDocument();
    });
  });
});

describe("a factory's card options, saved per placement", () => {
  const twoRuns: FactoryPage = {
    ...unsavedPage,
    cards: [
      { card_id: "platform:runs", view: { size: "small" } },
      {
        card_id: "platform:runs",
        placement_id: "platform:runs-2",
        view: { size: "small" },
      },
    ],
    version: 2,
  };
  type Saved = Map<string, FactoryCardOptionsEntry>;

  const saveButton = () =>
    screen.queryByRole("button", { name: I18nKey.BUTTON$SAVE });

  const shownPlacements = () =>
    [
      ...screen
        .getByTestId("factory-overview-grid")
        .querySelectorAll("[data-card]"),
    ].map((card) => card.getAttribute("data-card"));

  async function editLayout(user: ReturnType<typeof userEvent.setup>) {
    await user.click(
      await screen.findByRole("button", {
        name: I18nKey.FACTORIES$EDIT_LAYOUT,
      }),
    );
  }

  async function setOptions(
    user: ReturnType<typeof userEvent.setup>,
    placementId: string,
    { title, footer }: { title?: string; footer?: string },
  ) {
    await user.click(screen.getByTestId(`factory-card-options-${placementId}`));
    if (title !== undefined) {
      const field = screen.getByTestId("factory-card-option-title");
      await user.clear(field);
      if (title) await user.type(field, title);
    }
    if (footer) {
      await user.selectOptions(
        screen.getByTestId("factory-card-option-footer"),
        footer,
      );
    }
    await user.click(screen.getByTestId(`factory-card-options-${placementId}`));
  }

  const entry = (
    placementId: string,
    options: FactoryCardOptionsEntry["options"],
  ): [string, FactoryCardOptionsEntry] => [
    placementId,
    { placement_id: placementId, card_id: "platform:runs", options },
  ];

  /** A card-options service in memory: PATCH merges and drops nulls, DELETE resets. */
  function serveCardOptions(saved: Saved = new Map()) {
    vi.mocked(AutomationService.getFactoryCardOptions).mockImplementation(
      async () => ({ options: [...saved.values()] }),
    );
    vi.mocked(AutomationService.patchFactoryCardOptions).mockImplementation(
      async (_factoryId, placementId, options) => {
        const merged = Object.fromEntries(
          Object.entries({
            ...saved.get(placementId)?.options,
            ...options,
          }).filter(([, value]) => value !== null),
        );
        const [, saving] = entry(placementId, merged);
        saved.set(placementId, saving);
        return saving;
      },
    );
    vi.mocked(AutomationService.deleteFactoryCardOptions).mockImplementation(
      async (_factoryId, placementId) => {
        saved.delete(placementId);
      },
    );
    return saved;
  }

  beforeEach(() => {
    vi.mocked(AutomationService.supportsFactoryPageCardDisplay).mockReturnValue(
      true,
    );
    vi.mocked(AutomationService.supportsFactoryPageCardOptions).mockReturnValue(
      true,
    );
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue(twoRuns);
    vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
      async (_factoryId, body) => ({
        ...unsavedPage,
        cards: body.cards,
        version: body.version + 1,
      }),
    );
  });

  it("saves each placement's own title and footer as card options, and shows them after a reload", async () => {
    // Arrange
    const user = userEvent.setup();
    const saved = serveCardOptions();
    const { unmount } = renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await setOptions(user, "platform:runs", {
      title: "Runs this week",
      footer: "as_of",
    });
    await setOptions(user, "platform:runs-2", {
      title: "Runs today",
      footer: "total",
    });
    await user.click(saveButton()!);
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    unmount();
    renderAt("/factories/f-core/overview");

    // Assert: the layout did not change, so only the options were written.
    expect(AutomationService.saveFactoryPage).not.toHaveBeenCalled();
    expect(AutomationService.patchFactoryCardOptions).toHaveBeenCalledWith(
      "f-core",
      "platform:runs",
      { title: "Runs this week", footer: "as_of" },
    );
    expect(AutomationService.patchFactoryCardOptions).toHaveBeenCalledWith(
      "f-core",
      "platform:runs-2",
      { title: "Runs today", footer: "total" },
    );
    expect(saved.size).toBe(2);
    const first = await screen.findByTestId("factory-card-platform:runs");
    const second = screen.getByTestId("factory-card-platform:runs-2");
    expect(
      await within(first).findByText("Runs this week"),
    ).toBeInTheDocument();
    expect(
      await within(first).findByTestId("metric-card-footer"),
    ).toHaveTextContent(I18nKey.FACTORY_CARDS$FOOTER_AS_OF);
    expect(within(second).getByText("Runs today")).toBeInTheDocument();
    expect(
      await within(second).findByTestId("metric-card-footer"),
    ).toHaveTextContent(I18nKey.FACTORY_CARDS$FOOTER_TOTAL);
  });

  it("sends null for a field set back to its declaration, and a reset for a placement left with none", async () => {
    // Arrange
    const user = userEvent.setup();
    serveCardOptions(
      new Map([
        entry("platform:runs", { title: "Runs this week", footer: "as_of" }),
        entry("platform:runs-2", { title: "Runs today" }),
      ]),
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await setOptions(user, "platform:runs", { title: "" });
    await user.click(
      screen.getByTestId("factory-card-options-platform:runs-2"),
    );
    await user.click(screen.getByTestId("factory-card-options-reset"));
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.patchFactoryCardOptions).toHaveBeenCalledTimes(1);
    expect(AutomationService.patchFactoryCardOptions).toHaveBeenCalledWith(
      "f-core",
      "platform:runs",
      { title: null },
    );
    expect(AutomationService.deleteFactoryCardOptions).toHaveBeenCalledWith(
      "f-core",
      "platform:runs-2",
    );
    const second = screen.getByTestId("factory-card-platform:runs-2");
    expect(within(second).queryByText("Runs today")).toBeNull();
    expect(
      within(second).getByText(I18nKey.AUTOMATIONS$DETAIL$RUNS),
    ).toBeInTheDocument();
  });

  it("shows a title the layout has until the placement has its own, and saves the new one as an option", async () => {
    // Arrange
    const user = userEvent.setup();
    serveCardOptions();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...twoRuns,
      cards: [
        { card_id: "platform:runs", view: { size: "small", title: "Legacy" } },
      ],
    });
    renderAt("/factories/f-core/overview");
    const card = await screen.findByTestId("factory-card-platform:runs");
    expect(await within(card).findByText("Legacy")).toBeInTheDocument();
    await editLayout(user);

    // Act
    await setOptions(user, "platform:runs", { title: "New title" });
    await user.click(saveButton()!);

    // Assert: the layout keeps only placements and sizes, so it is not written.
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).not.toHaveBeenCalled();
    expect(AutomationService.patchFactoryCardOptions).toHaveBeenCalledWith(
      "f-core",
      "platform:runs",
      { title: "New title" },
    );
    expect(within(card).getByText("New title")).toBeInTheDocument();
  });

  it("does not bring a cleared title back while the page is read again", async () => {
    // Arrange: the saved layout still shows a title that the options replace.
    const user = userEvent.setup();
    serveCardOptions(new Map([entry("platform:runs", { title: "Mine" })]));
    const legacy = {
      ...twoRuns,
      cards: [
        { card_id: "platform:runs", view: { size: "small", title: "Legacy" } },
      ],
    };
    vi.mocked(AutomationService.getFactoryPage)
      .mockResolvedValueOnce(legacy)
      .mockImplementation(() => new Promise<FactoryPage>(() => {}));
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await setOptions(user, "platform:runs", { title: "" });
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    const card = screen.getByTestId("factory-card-platform:runs");
    expect(within(card).queryByText("Legacy")).toBeNull();
    expect(within(card).queryByText("Mine")).toBeNull();
  });

  it("saves a new placement on the layout before its options", async () => {
    // Arrange
    const user = userEvent.setup();
    const saved = serveCardOptions();
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...twoRuns,
      cards: [{ card_id: "platform:runs", view: { size: "small" } }],
    });
    let layoutSaved = false;
    vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
      async (_factoryId, body) => {
        layoutSaved = true;
        return { ...unsavedPage, cards: body.cards, version: 3 };
      },
    );
    const patch = vi.mocked(AutomationService.patchFactoryCardOptions);
    const write = patch.getMockImplementation()!;
    // The service answers 404 for a placement that is not on the saved layout.
    patch.mockImplementation(async (...args) => {
      if (!layoutSaved) throw new Error("That placement is not on the page");
      return write(...args);
    });
    renderAt("/factories/f-core/overview");
    await editLayout(user);
    const [picker] = await screen.findAllByTestId("factory-card-picker");

    // Act
    await user.click(
      within(
        within(picker).getByTestId("factory-card-option-platform:runs"),
      ).getByRole("button", { name: I18nKey.FACTORIES$ADD_CARD }),
    );
    await setOptions(user, "platform:runs-2", { title: "Runs again" });
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
      cards: [
        { card_id: "platform:runs", view: { size: "small" } },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "small" },
        },
      ],
      version: 2,
    });
    expect(saved.get("platform:runs-2")?.options).toEqual({
      title: "Runs again",
    });
  });

  it("shows a refused option on its own card and still saves the other cards' options", async () => {
    // Arrange
    const user = userEvent.setup();
    const saved = serveCardOptions();
    const reason = "A rate headline does not apply to outcome key 'runs'";
    const patch = vi.mocked(AutomationService.patchFactoryCardOptions);
    const write = patch.getMockImplementation()!;
    patch.mockImplementation(async (factoryId, placementId, options) => {
      if (placementId !== "platform:runs") {
        return write(factoryId, placementId, options);
      }
      throw new AxiosError(
        "Unprocessable",
        "ERR_BAD_REQUEST",
        undefined,
        undefined,
        {
          status: 422,
          data: {
            detail: [
              {
                type: "view_not_supported",
                loc: ["body", "options"],
                msg: reason,
              },
            ],
          },
        } as AxiosResponse,
      );
    });
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await setOptions(user, "platform:runs", { title: "Refused" });
    await setOptions(user, "platform:runs-2", { title: "Kept" });
    await user.click(saveButton()!);

    // Assert
    const alert = await screen.findByTestId(
      "factory-card-options-error-platform:runs",
    );
    expect(alert).toHaveTextContent(I18nKey.FACTORY_CARDS$OPTIONS_SAVE_ERROR);
    expect(alert).toHaveTextContent(reason);
    expect(
      screen.queryByTestId("factory-card-options-error-platform:runs-2"),
    ).toBeNull();
    expect(saved.get("platform:runs-2")?.options).toEqual({ title: "Kept" });
    // Still editing, with the refused change kept to try again.
    expect(saveButton()).toBeInTheDocument();
    expect(displayErrorToast).not.toHaveBeenCalled();
  });

  it("reports a refused layout on its own, and saves only the options of placements already on it", async () => {
    // Arrange
    const user = userEvent.setup();
    const saved = serveCardOptions();
    vi.mocked(AutomationService.saveFactoryPage).mockRejectedValue(
      new AxiosError("Server error", "ERR_BAD_RESPONSE", undefined, undefined, {
        status: 500,
        data: { detail: "The database is down" },
      } as AxiosResponse),
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);
    const [picker] = await screen.findAllByTestId("factory-card-picker");

    // Act
    await user.click(
      within(
        within(picker).getByTestId("factory-card-option-platform:runs"),
      ).getByRole("button", { name: I18nKey.FACTORIES$ADD_CARD }),
    );
    await setOptions(user, "platform:runs", { title: "Runs this week" });
    await setOptions(user, "platform:runs-3", { title: "Not on the page" });
    await user.click(saveButton()!);

    // Assert: the new placement's options wait until its layout is saved.
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith("The database is down"),
    );
    await waitFor(() =>
      expect(saved.get("platform:runs")?.options).toEqual({
        title: "Runs this week",
      }),
    );
    expect(AutomationService.patchFactoryCardOptions).not.toHaveBeenCalledWith(
      "f-core",
      "platform:runs-3",
      expect.anything(),
    );
    expect(saveButton()).toBeInTheDocument();
    expect(
      screen.getByTestId("factory-card-platform:runs-3"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("factory-card-options-error-platform:runs"),
    ).toBeNull();
  });

  it("keeps another person's reordering when only a card option changed, with no conflict", async () => {
    // Arrange: someone else reorders the page while this edit is open.
    const user = userEvent.setup();
    serveCardOptions();
    renderAt("/factories/f-core/overview");
    await editLayout(user);
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...twoRuns,
      cards: [...twoRuns.cards!].reverse(),
      version: 3,
    });

    // Act
    await setOptions(user, "platform:runs", { title: "Mine" });
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).not.toHaveBeenCalled();
    expect(screen.queryByTestId("factory-layout-conflict")).toBeNull();
    await waitFor(() =>
      expect(shownPlacements()).toEqual(["platform:runs-2", "platform:runs"]),
    );
    expect(
      within(screen.getByTestId("factory-card-platform:runs")).getByText(
        "Mine",
      ),
    ).toBeInTheDocument();
  });

  it("says sample cards are not saved when the service does not take them", async () => {
    // Arrange
    const user = userEvent.setup();
    serveCardOptions();
    renderAt("/factories/f-core/overview");

    // Act
    await editLayout(user);

    // Assert
    expect(
      screen.getByText(I18nKey.FACTORIES$EDIT_LAYOUT_HINT_CARD_OPTIONS),
    ).toBeInTheDocument();
    expect(screen.queryByText(I18nKey.FACTORIES$EDIT_LAYOUT_HINT)).toBeNull();
  });

  describe("sample cards", () => {
    const addSampleCard = async (
      user: ReturnType<typeof userEvent.setup>,
      cardId: string,
    ) => {
      const [picker] = await screen.findAllByTestId("factory-card-picker");
      await user.click(within(picker).getByTestId("factory-card-group-sample"));
      await user.click(
        within(
          await within(picker).findByTestId(`factory-card-option-${cardId}`),
        ).getByRole("button", { name: I18nKey.FACTORIES$ADD_CARD }),
      );
    };

    it("saves a sample card added in the picker for a service that takes them", async () => {
      // Arrange
      const user = userEvent.setup();
      serveCardOptions();
      vi.mocked(
        AutomationService.supportsFactoryPageSampleCards,
      ).mockReturnValue(true);
      renderAt("/factories/f-core/overview");
      await editLayout(user);

      // Act
      await addSampleCard(user, "sample:tokens-per-day");
      await user.click(saveButton()!);

      // Assert
      await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
      expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
        cards: [
          { card_id: "platform:runs", view: { size: "small" } },
          {
            card_id: "platform:runs",
            placement_id: "platform:runs-2",
            view: { size: "small" },
          },
          { card_id: "sample:tokens-per-day", view: { size: "tall" } },
        ],
        version: 2,
      });
    });

    it("saves a layout whose only change is a sample card", async () => {
      // Arrange
      const user = userEvent.setup();
      serveCardOptions();
      vi.mocked(
        AutomationService.supportsFactoryPageSampleCards,
      ).mockReturnValue(true);
      renderAt("/factories/f-core/overview");
      await editLayout(user);

      // Act
      await addSampleCard(user, "sample:host-occupancy");
      await user.click(saveButton()!);

      // Assert
      await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
      expect(AutomationService.saveFactoryPage).toHaveBeenCalledTimes(1);
    });

    it("says sample cards are saved only when the service takes them", async () => {
      // Arrange
      const user = userEvent.setup();
      serveCardOptions();
      vi.mocked(
        AutomationService.supportsFactoryPageSampleCards,
      ).mockReturnValue(true);
      renderAt("/factories/f-core/overview");

      // Act
      await editLayout(user);

      // Assert
      expect(
        screen.getByText(
          I18nKey.FACTORIES$EDIT_LAYOUT_HINT_CARD_OPTIONS_SAMPLES,
        ),
      ).toBeInTheDocument();
      expect(
        screen.queryByText(I18nKey.FACTORIES$EDIT_LAYOUT_HINT_CARD_OPTIONS),
      ).toBeNull();
    });

    it("sends no sample card to a service that refuses them, and still saves the other changes", async () => {
      // Arrange
      const user = userEvent.setup();
      serveCardOptions();
      vi.mocked(
        AutomationService.supportsFactoryPageSampleCards,
      ).mockReturnValue(false);
      renderAt("/factories/f-core/overview");
      await editLayout(user);

      // Act
      await addSampleCard(user, "sample:tokens-per-day");
      const [picker] = await screen.findAllByTestId("factory-card-picker");
      await user.click(
        within(picker).getByTestId("factory-card-group-builtin"),
      );
      await user.click(
        within(
          await within(picker).findByTestId(
            "factory-card-option-platform:failed",
          ),
        ).getByRole("button", { name: I18nKey.FACTORIES$ADD_CARD }),
      );
      await user.click(saveButton()!);

      // Assert
      await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
      const [, body] = vi.mocked(AutomationService.saveFactoryPage).mock
        .calls[0];
      expect(body.cards?.map(({ card_id: id }) => id)).toEqual([
        "platform:runs",
        "platform:runs",
        "platform:failed",
      ]);
    });
  });

  describe("card picker groups", () => {
    const groupOpen = (picker: HTMLElement, group: string) =>
      within(picker)
        .getByTestId(`factory-card-group-${group}`)
        .getAttribute("aria-expanded") === "true";

    it("opens the built-in cards first when the factory declares none, and the samples closed", async () => {
      // Arrange
      const user = userEvent.setup();
      serveCardOptions();
      renderAt("/factories/f-core/overview");

      // Act
      await editLayout(user);

      // Assert
      const [picker] = await screen.findAllByTestId("factory-card-picker");
      expect(
        within(picker).queryByTestId("factory-card-group-factory"),
      ).toBeNull();
      expect(groupOpen(picker, "builtin")).toBe(true);
      expect(groupOpen(picker, "sample")).toBe(false);
      expect(
        within(picker).getByTestId("factory-card-option-platform:failed"),
      ).toBeInTheDocument();
      expect(
        within(picker).queryByTestId(
          "factory-card-option-sample:tokens-per-day",
        ),
      ).toBeNull();
    });

    it("opens one group at a time", async () => {
      // Arrange
      const user = userEvent.setup();
      serveCardOptions();
      renderAt("/factories/f-core/overview");
      await editLayout(user);
      const [picker] = await screen.findAllByTestId("factory-card-picker");

      // Act
      await user.click(within(picker).getByTestId("factory-card-group-sample"));

      // Assert
      expect(groupOpen(picker, "sample")).toBe(true);
      await waitFor(() =>
        expect(
          within(picker).queryByTestId("factory-card-option-platform:failed"),
        ).toBeNull(),
      );
      expect(groupOpen(picker, "builtin")).toBe(false);
      expect(
        within(picker).getByTestId("factory-card-option-sample:tokens-per-day"),
      ).toBeInTheDocument();
    });

    it("closes the open group when its heading is chosen again", async () => {
      // Arrange
      const user = userEvent.setup();
      serveCardOptions();
      renderAt("/factories/f-core/overview");
      await editLayout(user);
      const [picker] = await screen.findAllByTestId("factory-card-picker");

      // Act
      await user.click(
        within(picker).getByTestId("factory-card-group-builtin"),
      );

      // Assert
      expect(groupOpen(picker, "builtin")).toBe(false);
      expect(groupOpen(picker, "sample")).toBe(false);
    });
  });

  it("keeps titles and footers in the layout and sends no card-options request to a service without them", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.supportsFactoryPageCardOptions).mockReturnValue(
      false,
    );
    renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await setOptions(user, "platform:runs-2", {
      title: "Runs today",
      footer: "total",
    });
    await user.click(saveButton()!);

    // Assert
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    expect(AutomationService.saveFactoryPage).toHaveBeenCalledWith("f-core", {
      cards: [
        { card_id: "platform:runs", view: { size: "small" } },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "small", title: "Runs today", footer: "total" },
        },
      ],
      version: 2,
    });
    expect(AutomationService.getFactoryCardOptions).not.toHaveBeenCalled();
    expect(AutomationService.patchFactoryCardOptions).not.toHaveBeenCalled();
    expect(AutomationService.deleteFactoryCardOptions).not.toHaveBeenCalled();
  });

  it("lets an installed card's chart, bucket and window be changed, saves them, and reads them back", async () => {
    // Arrange
    const user = userEvent.setup();
    const saved: Saved = new Map();
    vi.mocked(AutomationService.getFactory).mockResolvedValue({
      ...metricFactory,
      metric_cards: [
        {
          id: "merged-prs",
          type: "metric",
          title: "Merged PRs",
          query: { key: "merged_prs", operation: "sum" },
          default_view: { chart: "sparkline", window: "7d", group_by: "day" },
        },
      ],
      outcome_keys: { merged_prs: { kind: "flow" } },
    });
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "merged-prs", view: { size: "tall" } }],
      version: 1,
    });
    vi.mocked(AutomationService.getFactoryCardOptions).mockImplementation(
      async () => ({ options: [...saved.values()] }),
    );
    vi.mocked(AutomationService.patchFactoryCardOptions).mockImplementation(
      async (_factoryId, placementId, options) => {
        const stored = {
          placement_id: placementId,
          card_id: "merged-prs",
          options: options as FactoryCardOptionsEntry["options"],
        };
        saved.set(placementId, stored);
        return stored;
      },
    );
    const { unmount } = renderAt("/factories/f-core/overview");
    await editLayout(user);

    // Act
    await user.click(screen.getByTestId("factory-card-options-merged-prs"));
    const popover = await screen.findByTestId("factory-card-options-popover");
    await user.selectOptions(
      within(popover).getByTestId("factory-card-option-window"),
      "24h",
    );
    await user.selectOptions(
      within(popover).getByTestId("factory-card-option-bucket"),
      "hour",
    );
    await user.selectOptions(
      within(popover).getByTestId("factory-card-option-chart"),
      "none",
    );
    await user.selectOptions(
      within(popover).getByTestId("factory-card-option-chart"),
      "sparkline",
    );
    await user.click(screen.getByTestId("factory-card-options-merged-prs"));
    await user.click(saveButton()!);
    await waitFor(() => expect(saveButton()).not.toBeInTheDocument());
    unmount();
    vi.mocked(AutomationService.readFactoryPageCards).mockClear();
    renderAt("/factories/f-core/overview");

    // Assert: saved as card options, and read back with the chosen buckets.
    expect(AutomationService.saveFactoryPage).not.toHaveBeenCalled();
    expect(AutomationService.patchFactoryCardOptions).toHaveBeenCalledWith(
      "f-core",
      "merged-prs",
      { window: "24h", group_by: "hour" },
    );
    await screen.findByTestId("factory-card-merged-prs");
    await waitFor(() =>
      expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
        "f-core",
        [
          expect.objectContaining({
            placementId: "merged-prs",
            window: "24h",
            bucket: "hour",
            previewWindow: "24h",
            previewGroupBy: "hour",
          }),
        ],
      ),
    );
  });

  it("shows saved options to someone who cannot change them", async () => {
    // Arrange
    permissionMocks.canManage = false;
    serveCardOptions(
      new Map([entry("platform:runs-2", { title: "Runs today" })]),
    );

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    const card = await screen.findByTestId("factory-card-platform:runs-2");
    expect(await within(card).findByText("Runs today")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: I18nKey.FACTORIES$EDIT_LAYOUT }),
    ).toBeNull();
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

  it("renders an installed scalar declaration with its declared window", async () => {
    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    const card = await screen.findByTestId("factory-card-merged-prs");
    expect(card).toHaveAttribute("data-size", "full");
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

  describe("an installed ratio declaration", () => {
    const ratioFactory = createFactory({
      id: "f-core",
      name: "Core SDLC",
      metric_cards: [
        {
          id: "llm-cache-hit-rate",
          type: "metric",
          title: "LLM cache hit rate",
          query: {
            operation: "ratio",
            numerator: { key: "cache_hits", operation: "sum" },
            denominator: { key: "cache_lookups", operation: "sum" },
          },
          sizes: ["small", "full"],
          default_view: { size: "small", window: "7d" },
        },
      ],
      outcome_keys: {
        cache_hits: { kind: "flow" },
        cache_lookups: { kind: "flow" },
      },
    });

    it("asks for a ratio of the numerator's key and shows the answer as a percent", async () => {
      // Arrange
      vi.mocked(AutomationService.getFactory).mockResolvedValue(ratioFactory);
      vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue([
        {
          cardId: "llm-cache-hit-rate",
          placementId: "llm-cache-hit-rate",
          asOf: "2026-12-17T00:00:00Z",
          result: {
            value: 0.958,
            count: 120,
            headline: "window_total",
            window: { label: "7d", until: "2026-12-17T00:00:00Z" },
            total: 0.958,
          },
        },
      ]);

      // Act
      renderAt("/factories/f-core/overview");

      // Assert
      const card = await screen.findByTestId("factory-card-llm-cache-hit-rate");
      await waitFor(() =>
        expect(
          within(card).getByTestId("factory-card-value-llm-cache-hit-rate"),
        ).toHaveTextContent("95.8%"),
      );
      expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
        "f-core",
        [
          expect.objectContaining({
            cardId: "llm-cache-hit-rate",
            key: expect.objectContaining({ name: "cache_hits" }),
            operation: "ratio",
          }),
        ],
      );
    });
  });

  it.each([
    ["medium", "large"],
    ["full", "full"],
    ["tall", "large"],
  ])(
    "draws a card declared %s in a size it works in (%s)",
    async (declared, drawn) => {
      // Arrange
      const [card] = metricFactory.metric_cards!;
      vi.mocked(AutomationService.getFactory).mockResolvedValue({
        ...metricFactory,
        metric_cards: [
          { ...card, default_view: { ...card.default_view, size: declared } },
        ],
      });

      // Act
      renderAt("/factories/f-core/overview");

      // Assert
      expect(
        await screen.findByTestId("factory-card-merged-prs"),
      ).toHaveAttribute("data-size", drawn);
    },
  );

  it("renders an installed table card and applies streamed row updates", async () => {
    vi.mocked(AutomationService.getFactory).mockImplementation(async (id) => {
      if (id === tableFactory.id) return tableFactory;
      throw Object.assign(new Error("Not found"), { status: 404 });
    });
    vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValueOnce([
      {
        cardId: "active-conversations",
        placementId: "active-conversations",
        asOf: "2026-12-18T13:10:00Z",
        result: {
          type: "table",
          columns: [
            { name: "repo", title: "Repo", type: "string" },
            { name: "issue", title: "Issue", type: "string" },
            { name: "conv", title: "Conv", type: "string" },
            { name: "started", title: "Started", type: "number" },
          ],
          rows: [
            [
              "maven-3",
              "#812",
              { v: "a0a1e8f", href: "/conversations/a0a1e8f" },
              12,
            ],
            [
              "maven-2",
              "#214",
              { v: "fd948b1", href: "/conversations/fd948b1" },
              8,
            ],
            ["hidden", "#999", "hidden", 1],
          ],
          totalRows: 12,
          snapshotAt: "2026-12-18T13:10:00Z",
          headline: 12,
          window: { label: "7d", until: "2026-12-18T13:10:00Z" },
        },
      },
    ]);
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockImplementation(
      async (_factoryId, _requests, options) => {
        options.onCard({
          cardId: "active-conversations",
          placementId: "active-conversations",
          asOf: "2026-12-18T13:11:00Z",
          result: {
            type: "table",
            columns: [
              { name: "repo", title: "Repo", type: "string" },
              { name: "issue", title: "Issue", type: "string" },
              { name: "conv", title: "Conv", type: "string" },
              { name: "started", title: "Started", type: "number" },
            ],
            rows: [["maven-4", "#900", "bbbbb", 2]],
            totalRows: 1,
            snapshotAt: "2026-12-18T13:11:00Z",
            headline: 1,
            window: { label: "7d", until: "2026-12-18T13:11:00Z" },
          },
        });
        return new Promise(() => {});
      },
    );

    renderAt("/factories/f-table/overview");

    const card = await screen.findByTestId("factory-card-active-conversations");
    expect(card).toHaveAttribute("data-size", "full");
    expect(within(card).getByText("Active conversations")).toBeInTheDocument();
    await waitFor(() =>
      expect(
        within(card).getByTestId("factory-card-value-active-conversations"),
      ).toHaveTextContent("1"),
    );
    expect(within(card).getByText("running now")).toBeInTheDocument();
    expect(within(card).getByText("Repo")).toBeInTheDocument();
    expect(within(card).getByText("maven-4")).toBeInTheDocument();
    expect(within(card).queryByText("hidden")).toBeNull();
    expect(within(card).getByTestId("metric-card-footer")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$TABLE_FOOTER,
    );
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
      "f-table",
      [
        {
          cardId: "active-conversations",
          placementId: "active-conversations",
          window: "7d",
        },
      ],
    );
  });

  it("reads each placement of a table card on its own", async () => {
    // Arrange
    vi.mocked(AutomationService.getFactory).mockImplementation(async (id) => {
      if (id === tableFactory.id) return tableFactory;
      throw Object.assign(new Error("Not found"), { status: 404 });
    });
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [
        { card_id: "active-conversations", view: { size: "full" } },
        {
          card_id: "active-conversations",
          placement_id: "active-conversations-2",
          view: { size: "full", title: "Still running" },
        },
      ],
      version: 1,
    });
    const tableRead = (
      placementId: string,
      repo: string,
      headline: number,
    ) => ({
      cardId: "active-conversations",
      placementId,
      asOf: "2026-12-18T13:10:00Z",
      result: {
        type: "table" as const,
        columns: [{ name: "repo", title: "Repo", type: "string" as const }],
        rows: [[repo]],
        totalRows: 1,
        headline,
        window: { label: "7d" as const, until: "2026-12-18T13:10:00Z" },
      },
    });
    vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue([
      tableRead("active-conversations", "maven-1", 4),
      tableRead("active-conversations-2", "maven-2", 9),
    ]);

    // Act
    renderAt("/factories/f-table/overview");

    // Assert
    const second = await screen.findByTestId(
      "factory-card-active-conversations-2",
    );
    const first = screen.getByTestId("factory-card-active-conversations");
    await waitFor(() =>
      expect(within(second).getByText("maven-2")).toBeInTheDocument(),
    );
    expect(
      within(second).getByTestId("factory-card-value-active-conversations-2"),
    ).toHaveTextContent("9");
    expect(within(second).getByText("Still running")).toBeInTheDocument();
    expect(within(second).queryByText("maven-1")).toBeNull();
    expect(within(first).getByText("maven-1")).toBeInTheDocument();
    expect(
      within(first).getByTestId("factory-card-value-active-conversations"),
    ).toHaveTextContent("4");
    expect(within(first).getByText("Active conversations")).toBeInTheDocument();
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
      "f-table",
      [
        {
          cardId: "active-conversations",
          placementId: "active-conversations",
          window: "7d",
        },
        {
          cardId: "active-conversations",
          placementId: "active-conversations-2",
          window: "7d",
        },
      ],
    );
  });

  it("starts a table card full width and offers every size and its options", async () => {
    // Arrange: a spec that names no size and offers only one.
    const [tableCard] = tableFactory.metric_cards ?? [];
    const unsized = {
      ...tableFactory,
      metric_cards: [
        { ...tableCard, sizes: ["tall"], default_view: { max_rows: 2 } },
      ],
    } as typeof tableFactory;
    vi.mocked(AutomationService.getFactory).mockImplementation(async (id) => {
      if (id === unsized.id) return unsized;
      throw Object.assign(new Error("Not found"), { status: 404 });
    });
    vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue([]);
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockImplementation(
      async () => new Promise(() => {}),
    );
    const user = userEvent.setup();

    // Act
    renderAt("/factories/f-table/overview");
    const card = await screen.findByTestId("factory-card-active-conversations");
    await user.click(
      await screen.findByRole("button", {
        name: I18nKey.FACTORIES$EDIT_LAYOUT,
      }),
    );

    // Assert
    expect(card).toHaveAttribute("data-size", "full");
    for (const size of [
      I18nKey.FACTORIES$CARD_SIZE_SMALL,
      I18nKey.FACTORIES$CARD_SIZE_TALL,
      I18nKey.FACTORIES$CARD_SIZE_LARGE,
      I18nKey.FACTORIES$CARD_SIZE_FULL,
    ]) {
      expect(
        within(card).getByRole("button", {
          name: `Active conversations: ${size}`,
        }),
      ).toBeInTheDocument();
    }

    // Act: resize, then rename through the card's options.
    await user.click(
      within(card).getByRole("button", {
        name: `Active conversations: ${I18nKey.FACTORIES$CARD_SIZE_LARGE}`,
      }),
    );
    await user.click(
      within(card).getByTestId("factory-card-options-active-conversations"),
    );
    const popover = await screen.findByTestId("factory-card-options-popover");
    await user.type(
      within(popover).getByTestId("factory-card-option-title"),
      "Busy",
    );

    // Assert: a table card offers its title only.
    expect(
      screen.getByTestId("factory-card-active-conversations"),
    ).toHaveAttribute("data-size", "large");
    expect(within(popover).queryAllByRole("combobox")).toHaveLength(0);
    expect(
      within(screen.getByTestId("factory-card-active-conversations")).getByText(
        "Busy",
      ),
    ).toBeInTheDocument();
  });

  it("labels each card in Add cards with the size it is added at", async () => {
    // Arrange: a metric card that defaults to large and names no sizes, and a
    // table card that names no size, which starts full width.
    const [mergedPrs] = metricFactory.metric_cards!;
    const [activeConversations] = tableFactory.metric_cards!;
    const { sizes: _sizes, ...unsizedMergedPrs } = mergedPrs;
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactory).mockResolvedValue({
      ...metricFactory,
      metric_cards: [
        {
          ...unsizedMergedPrs,
          default_view: { ...mergedPrs.default_view, size: "large" },
        },
        {
          ...activeConversations,
          sizes: undefined,
          default_view: { max_rows: 2 },
        },
      ],
      outcome_keys: {
        ...metricFactory.outcome_keys,
        ...tableFactory.outcome_keys,
      },
    });
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "platform:runs" }],
      version: 1,
    });
    vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue([]);
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockImplementation(
      async () => new Promise(() => {}),
    );
    renderAt("/factories/f-core/overview");
    await user.click(
      await screen.findByRole("button", {
        name: I18nKey.FACTORIES$EDIT_LAYOUT,
      }),
    );
    const [picker] = await screen.findAllByTestId("factory-card-picker");
    const mergedOption = within(picker).getByTestId(
      "factory-card-option-merged-prs",
    );
    const tableOption = within(picker).getByTestId(
      "factory-card-option-active-conversations",
    );

    // Assert
    expect(mergedOption).toHaveTextContent(I18nKey.FACTORIES$CARD_SIZE_LARGE);
    expect(tableOption).toHaveTextContent(I18nKey.FACTORIES$CARD_SIZE_FULL);

    // Act
    await user.click(
      within(mergedOption).getByRole("button", {
        name: I18nKey.FACTORIES$ADD_CARD,
      }),
    );
    await user.click(
      within(tableOption).getByRole("button", {
        name: I18nKey.FACTORIES$ADD_CARD,
      }),
    );

    // Assert: + places each card at the size its entry names.
    expect(screen.getByTestId("factory-card-merged-prs")).toHaveAttribute(
      "data-size",
      "large",
    );
    expect(
      screen.getByTestId("factory-card-active-conversations"),
    ).toHaveAttribute("data-size", "full");
  });

  describe("with more than one installed declaration", () => {
    const [mergedPrs] = metricFactory.metric_cards!;
    const twoCardFactory: Factory = {
      ...metricFactory,
      metric_cards: [
        {
          ...mergedPrs,
          id: "open-issues",
          title: "Open issues",
          query: { ...mergedPrs.query, key: "open_issues" },
          sizes: ["small", "full"],
          default_view: { ...mergedPrs.default_view, size: "small" },
        },
        mergedPrs,
      ],
      outcome_keys: {
        ...metricFactory.outcome_keys,
        open_issues: { kind: "level" },
      },
    };

    beforeEach(() => {
      vi.mocked(AutomationService.getFactory).mockResolvedValue(twoCardFactory);
    });

    it("places every installed card, in declared order, on a page nobody has arranged", async () => {
      // Act
      renderAt("/factories/f-core/overview");

      // Assert
      await screen.findByTestId("factory-card-merged-prs");
      expect(
        [
          ...screen
            .getByTestId("factory-overview-grid")
            .querySelectorAll("[data-card]"),
        ].map((card) => [
          card.getAttribute("data-card"),
          card.getAttribute("data-size"),
        ]),
      ).toEqual([
        ["open-issues", "small"],
        ["merged-prs", "full"],
      ]);
      await waitFor(() =>
        expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
          "f-core",
          [
            expect.objectContaining({ cardId: "open-issues" }),
            expect.objectContaining({ cardId: "merged-prs" }),
          ],
        ),
      );
    });

    it("offers every installed card that is not on the page in Add cards", async () => {
      // Arrange
      const user = userEvent.setup();
      vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
        ...unsavedPage,
        cards: [{ card_id: "platform:runs" }],
        version: 1,
      });
      renderAt("/factories/f-core/overview");

      // Act
      await user.click(
        await screen.findByRole("button", {
          name: I18nKey.FACTORIES$EDIT_LAYOUT,
        }),
      );

      // Assert
      const [picker] = await screen.findAllByTestId("factory-card-picker");
      expect(
        within(picker).getByTestId("factory-card-option-open-issues"),
      ).toBeInTheDocument();
      expect(
        within(picker).getByTestId("factory-card-option-merged-prs"),
      ).toBeInTheDocument();
    });

    it("still shows the installed cards when the first declaration cannot be converted", async () => {
      // Arrange
      vi.mocked(AutomationService.getFactory).mockResolvedValue({
        ...twoCardFactory,
        metric_cards: [
          { ...mergedPrs, id: "untitled", title: "" },
          ...twoCardFactory.metric_cards!,
        ],
      });

      // Act
      renderAt("/factories/f-core/overview");

      // Assert
      await screen.findByTestId("factory-card-merged-prs");
      expect(
        [
          ...screen
            .getByTestId("factory-overview-grid")
            .querySelectorAll("[data-card]"),
        ].map((card) => card.getAttribute("data-card")),
      ).toEqual(["open-issues", "merged-prs"]);
    });
  });

  it("does not request installed card reads when the capability is unavailable", async () => {
    vi.mocked(AutomationService.supportsFactoryMetricCardReads).mockReturnValue(
      false,
    );

    renderAt("/factories/f-core/overview");

    await screen.findByTestId("factory-card-platform:runs");
    expect(screen.queryByTestId("factory-card-merged-prs")).toBeNull();
    expect(AutomationService.readFactoryPageCards).not.toHaveBeenCalled();
    expect(AutomationService.streamFactoryPageCardReads).not.toHaveBeenCalled();
  });

  it("offers every installed card and draws a time series card's buckets", async () => {
    // Arrange
    const user = userEvent.setup();
    vi.mocked(AutomationService.getFactory).mockResolvedValue({
      ...metricFactory,
      metric_cards: [
        ...metricFactory.metric_cards!,
        {
          id: "merged-prs-over-time",
          type: "metric",
          title: "Merged PRs over time",
          query: {
            key: "merged_prs",
            stream_name: "code-review",
            operation: "sum",
          },
          display: { format: "number", unit: "PRs" },
          default_view: { chart: "sparkline", window: "7d", group_by: "hour" },
        },
      ],
    });
    vi.mocked(AutomationService.readFactoryPageCards).mockImplementation(
      async (_factoryId, requests) =>
        requests.map(({ cardId, placementId }): MetricCardRead => ({
          cardId,
          placementId,
          asOf: "2026-12-17T10:00:00Z",
          result: {
            value: 12,
            count: 3,
            headline: "window_total",
            window: {
              label: "7d",
              since: "2026-12-15T00:00:00Z",
              until: "2026-12-17T10:00:00Z",
            },
            total: 12,
            bucket: { type: "time", unit: "hour" },
            points: [
              { time: "2026-12-17T07:00:00Z", value: 0, state: "complete" },
              { time: "2026-12-17T08:00:00Z", value: 5, state: "complete" },
              { time: "2026-12-17T09:00:00Z", value: 7, state: "partial" },
            ],
          },
        })),
    );
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "merged-prs" }],
      version: 1,
    });
    renderAt("/factories/f-core/overview");
    await screen.findByTestId("factory-card-merged-prs");

    // Act
    await user.click(
      await screen.findByRole("button", {
        name: I18nKey.FACTORIES$EDIT_LAYOUT,
      }),
    );
    const [option] = await screen.findAllByTestId(
      "factory-card-option-merged-prs-over-time",
    );
    await user.click(within(option).getByRole("button"));

    // Assert
    const card = await screen.findByTestId("factory-card-merged-prs-over-time");
    await waitFor(() =>
      expect(
        within(card).getByTestId("factory-card-value-merged-prs-over-time"),
      ).toHaveTextContent("12"),
    );
    expect(within(card).getByTestId("metric-sparkline")).toBeInTheDocument();
    expect(
      within(card).getByTestId("metric-sparkline-open"),
    ).toBeInTheDocument();
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalled();
  });

  it("reads each placement of an installed card on its own", async () => {
    // Arrange
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [
        { card_id: "merged-prs", view: { size: "full" } },
        {
          card_id: "merged-prs",
          placement_id: "merged-prs-2",
          view: { size: "full" },
        },
      ],
      version: 1,
    });
    const asOf = "2026-12-17T00:00:00Z";
    const result = (value: number) => ({
      value,
      count: value,
      headline: "latest" as const,
      window: { label: "7d" as const, until: asOf },
      total: value,
    });
    vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue([
      {
        cardId: "merged-prs",
        placementId: "merged-prs",
        asOf,
        result: result(1),
      },
      {
        cardId: "merged-prs",
        placementId: "merged-prs-2",
        asOf,
        result: result(2),
      },
    ]);

    // Act
    renderAt("/factories/f-core/overview");

    // Assert: each placement shows its own read.
    await waitFor(() =>
      expect(
        screen.getByTestId("factory-card-value-merged-prs"),
      ).toHaveTextContent("1"),
    );
    expect(
      screen.getByTestId("factory-card-value-merged-prs-2"),
    ).toHaveTextContent("2");
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
      "f-core",
      [
        expect.objectContaining({
          cardId: "merged-prs",
          placementId: "merged-prs",
        }),
        expect.objectContaining({
          cardId: "merged-prs",
          placementId: "merged-prs-2",
        }),
      ],
    );
  });

  it("applies saved card options to every placement of a page read in more than one batch", async () => {
    // Arrange
    const placementIds = Array.from({ length: 21 }, (_, index) =>
      index === 0 ? "merged-prs" : `merged-prs-${index + 1}`,
    );
    vi.mocked(AutomationService.supportsFactoryPageCardOptions).mockReturnValue(
      true,
    );
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: placementIds.map((placementId, index) => ({
        card_id: "merged-prs",
        ...(index > 0 && { placement_id: placementId }),
        view: { size: "full" },
      })),
      version: 1,
    });
    vi.mocked(AutomationService.getFactoryCardOptions).mockResolvedValue({
      options: placementIds.map((placementId, index) => ({
        placement_id: placementId,
        card_id: "merged-prs",
        options: { title: `Merged ${index + 1}`, window: "30d" },
      })),
    });
    vi.mocked(AutomationService.readFactoryPageCards).mockImplementation(
      async (_factoryId, batch) =>
        batch.map(({ cardId, placementId }) => ({
          cardId,
          placementId,
          asOf: "2026-12-17T00:00:00Z",
          result: {
            value: 5,
            count: 5,
            headline: "latest" as const,
            window: { label: "30d" as const, until: "2026-12-17T00:00:00Z" },
            total: 5,
          },
        })),
    );

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    await waitFor(() =>
      expect(
        screen.getByTestId("factory-card-value-merged-prs-21"),
      ).toHaveTextContent("5"),
    );
    placementIds.forEach((placementId, index) => {
      expect(
        within(screen.getByTestId(`factory-card-${placementId}`)).getByText(
          `Merged ${index + 1}`,
        ),
      ).toBeInTheDocument();
    });
    const batches = vi
      .mocked(AutomationService.readFactoryPageCards)
      .mock.calls.map(([, batch]) => batch);
    expect(batches.map((batch) => batch.length)).toEqual([20, 1]);
    expect(batches.flat()).toEqual(
      placementIds.map((placementId) =>
        expect.objectContaining({ placementId, previewWindow: "30d" }),
      ),
    );
  });

  it("applies live card replacements without reloading", async () => {
    // Arrange
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockImplementation(
      async (_factoryId, _requests, options) => {
        options.onCard({
          cardId: "merged-prs",
          placementId: "merged-prs",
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

describe("factory overview conversations card", () => {
  function makeConversation(
    overrides: Partial<AppConversation> & { id: string },
  ): AppConversation {
    return {
      created_by_user_id: null,
      selected_repository: null,
      selected_branch: null,
      git_provider: null,
      title: `Conversation ${overrides.id}`,
      trigger: null,
      pr_number: [],
      llm_model: null,
      metrics: null,
      created_at: "2026-12-23T09:00:00Z",
      updated_at: "2026-12-23T09:00:00Z",
      execution_status: ExecutionStatus.FINISHED,
      conversation_url: `http://localhost:3000/api/conversations/${overrides.id}`,
      session_api_key: null,
      sandbox_id: null,
      sub_conversation_ids: [],
      ...overrides,
    };
  }

  it("can be added from built-in cards, renders matching factory conversations, and navigates to /conversations/:id", async () => {
    // Arrange
    const user = userEvent.setup();
    const searchSpy = vi
      .spyOn(AgentServerConversationService, "searchConversations")
      .mockResolvedValue({
        items: [
          makeConversation({
            id: "conv-running",
            title: "Active PR review",
            execution_status: ExecutionStatus.RUNNING,
            updated_at: "2026-12-23T11:00:00Z",
            tags: { [AUTOMATION_ID_TAG_KEY]: reviewer.id },
          }),
          makeConversation({
            id: "conv-other",
            title: "Unrelated chat",
            updated_at: "2026-12-23T11:05:00Z",
          }),
        ],
        next_page_id: null,
      });

    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "platform:runs", view: { size: "small" } }],
      version: 1,
    });
    vi.mocked(AutomationService.saveFactoryPage).mockImplementation(
      async (_factoryId, body) => ({
        ...unsavedPage,
        cards: body.cards,
        version: 2,
      }),
    );

    renderAt("/factories/f-core/overview");
    await screen.findByTestId("factory-card-platform:runs");
    // A saved factory without platform:conversations renders without querying conversations.
    expect(searchSpy).not.toHaveBeenCalled();

    // Act: add Conversations from the built-in card picker and save
    await user.click(
      screen.getByRole("button", { name: I18nKey.FACTORIES$EDIT_LAYOUT }),
    );
    const [picker] = await screen.findAllByTestId("factory-card-picker");
    await user.click(
      within(
        within(picker).getByTestId(
          "factory-card-option-platform:conversations",
        ),
      ).getByRole("button", { name: I18nKey.FACTORIES$ADD_CARD }),
    );
    await user.click(screen.getByRole("button", { name: I18nKey.BUTTON$SAVE }));

    // Assert: card displays only matching factory conversation with running dot
    const card = await screen.findByTestId(
      "factory-card-platform:conversations",
    );
    const rowLink = await within(card).findByRole("link", {
      name: /Active PR review/,
    });
    expect(
      within(card).getByTestId("conversation-status-working"),
    ).toBeInTheDocument();
    expect(within(card).queryByText("Unrelated chat")).toBeNull();

    // Act: clicking a row navigates to /conversations/:id
    await user.click(rowLink);
    expect(screen.getByTestId("conversation-route")).toHaveTextContent(
      "/conversations/conv-running",
    );
  });

  it("shows the centered empty state when no conversations match the factory", async () => {
    // Arrange
    vi.spyOn(
      AgentServerConversationService,
      "searchConversations",
    ).mockResolvedValue({
      items: [],
      next_page_id: null,
    });
    vi.mocked(AutomationService.getFactoryPage).mockResolvedValue({
      ...unsavedPage,
      cards: [{ card_id: "platform:conversations", view: { size: "large" } }],
      version: 1,
    });

    // Act
    renderAt("/factories/f-core/overview");

    // Assert
    const card = await screen.findByTestId(
      "factory-card-platform:conversations",
    );
    expect(
      await within(card).findByTestId("conversations-card-empty"),
    ).toHaveTextContent(I18nKey.FACTORY_CARDS$CONVERSATIONS_EMPTY);
  });
});
