import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { delay, http, HttpResponse } from "msw";
import { server } from "#/mocks/node";
import SettingsService from "#/api/settings-service/settings-service.api";
import McpService from "#/api/mcp-service/mcp-service.api";
import { SecretsService } from "#/api/secrets-service";
import { I18nKey } from "#/i18n/declaration";
import { getConversationState } from "#/utils/conversation-local-storage";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  NavigationProvider,
  type NavigationContextValue,
} from "#/context/navigation-context";
import type { Backend } from "#/api/backend-registry/types";
import type { Settings } from "#/types/settings";
import AutomationService from "#/api/automation-service/automation-service.api";
import { RecommendedAutomationsLauncher } from "#/components/features/automations/recommended-automations-launcher";
import {
  RecommendedAutomationsSection,
  getAutomationsByPopularity,
} from "#/components/features/automations/recommended-automations-section";
import {
  AUTOMATION_CATALOG,
  type RecommendedAutomation,
} from "@openhands/extensions/automations";
import { INTEGRATION_CATALOG } from "@openhands/extensions/integrations";
import { getAutomationLaunchPrompt } from "#/utils/automation-catalog";
import {
  EMPTY_TEMPLATE_FILTERS,
  type TemplateFilters,
} from "#/components/features/automations/template-filter-chips";

const {
  mockCreateConversationMutate,
  mockCreateSecret,
  mockDisplayErrorToast,
  mockUseSettings,
} = vi.hoisted(() => ({
  mockCreateConversationMutate: vi.fn(),
  mockCreateSecret: vi.fn(),
  mockDisplayErrorToast: vi.fn(),
  mockUseSettings: vi.fn(),
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, vars?: Record<string, unknown>) => {
      if (vars?.name) return `${key}:${String(vars.name)}`;
      if (vars?.count != null) return `${key}:${String(vars.count)}`;
      return key;
    },
  }),
}));

vi.mock("#/hooks/mutation/use-create-conversation", () => ({
  useCreateConversation: () => ({
    mutate: mockCreateConversationMutate,
    isPending: false,
  }),
}));

vi.mock("#/hooks/mutation/use-create-secret", () => ({
  useCreateSecret: () => ({ mutateAsync: mockCreateSecret }),
}));

vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => mockUseSettings(),
}));

vi.mock("#/utils/custom-toast-handlers", async (importOriginal) => ({
  ...(await importOriginal()),
  displayErrorToast: mockDisplayErrorToast,
}));

const localBackend: Backend = {
  id: "local-backend",
  name: "Local",
  host: "http://localhost:8000",
  apiKey: "",
  kind: "local",
};

const GITHUB_HOSTED_MCP_URL = "https://api.githubcopilot.com/mcp/";

const cloudBackend: Backend = {
  id: "cloud-backend",
  name: "Cloud",
  host: "https://staging.all-hands.dev/",
  apiKey: "cloud-token",
  kind: "cloud",
};

const mockNavigate = vi.fn();

const navigationValue: NavigationContextValue = {
  currentPath: "/automations",
  conversationId: null,
  isNavigating: false,
  navigate: mockNavigate,
};

function renderLauncher({
  withBackendProvider = false,
  variant = "catalog",
}: {
  withBackendProvider?: boolean;
  variant?: "catalog" | "rail";
} = {}) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });

  const launcher = (
    <NavigationProvider value={navigationValue}>
      <RecommendedAutomationsLauncher variant={variant} />
    </NavigationProvider>
  );

  return {
    ...render(
      <QueryClientProvider client={queryClient}>
        {withBackendProvider ? (
          <ActiveBackendProvider>{launcher}</ActiveBackendProvider>
        ) : (
          launcher
        )}
      </QueryClientProvider>,
    ),
    queryClient,
  };
}

function settingsWithMcpConfig(mcp_config: unknown) {
  return {
    agent_settings: {
      mcp_config,
    },
  };
}

function settingsWithGithubMcp() {
  return settingsWithMcpConfig({
    github: {
      url: GITHUB_HOSTED_MCP_URL,
      auth: { strategy: "bearer", value: "github-token" },
    },
  });
}

/** A git provider an instance with OAuth v2 login defines itself. */
const githubGitProvider = {
  id: 2,
  title: "Log in with GitHub",
  provider_type: "github",
  connected: true,
  needs_reconnect: false,
};

/**
 * Activates the cloud backend with the given native git providers (and,
 * optionally, the built-in Jira and Linear integrations) enabled and serves
 * `settings` through the real settings hook (the local cases mock the hook),
 * so these cases exercise the services the hooks rely on instead. With
 * `oauthV2LoginEnabled`, the instance also serves the `gitProviders` it
 * defines itself.
 */
async function activateCloudBackend({
  providersConfigured = [],
  jiraEnabled = false,
  jiraDcEnabled = false,
  linearEnabled = false,
  deploymentMode,
  oauthV2LoginEnabled = false,
  gitProviders = [],
  settings = {},
}: {
  providersConfigured?: string[];
  jiraEnabled?: boolean;
  jiraDcEnabled?: boolean;
  linearEnabled?: boolean;
  deploymentMode?: string;
  oauthV2LoginEnabled?: boolean;
  gitProviders?: object[];
  settings?: object;
} = {}) {
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id });
  server.use(
    http.get("*/api/v1/web-client/config", () =>
      HttpResponse.json({
        providers_configured: providersConfigured,
        feature_flags: {
          enable_jira: jiraEnabled,
          enable_jira_dc: jiraDcEnabled,
          enable_linear: linearEnabled,
          deployment_mode: deploymentMode,
          enable_oauth_v2_login: oauthV2LoginEnabled,
        },
      }),
    ),
    http.get("*/oauth/git-providers", () => HttpResponse.json(gitProviders)),
  );
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
    settings as Settings,
  );
  const { useSettings } = await vi.importActual<
    typeof import("#/hooks/query/use-settings")
  >("#/hooks/query/use-settings");
  mockUseSettings.mockImplementation(useSettings);
}

function continueGithubResponderLocally() {
  fireEvent.click(
    screen.getByTestId("recommended-automation-card-github-repo-monitor"),
  );
  const continueButton = screen.getByTestId(
    "responder-deployment-continue-local",
  );
  fireEvent.click(continueButton);
  return continueButton;
}

describe("recommended automations", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
    mockUseSettings.mockReturnValue({
      data: settingsWithMcpConfig({}),
    });
    vi.spyOn(SecretsService, "getSecretsOrThrow").mockResolvedValue([]);
    vi.spyOn(SecretsService, "getSecrets").mockResolvedValue([]);
    mockCreateSecret.mockResolvedValue(undefined);
    // Pre-flight connectivity test must pass so save mutations are reached.
    vi.spyOn(McpService, "testServer").mockResolvedValue({
      ok: true,
      tools: [],
    });
  });

  afterEach(() => {
    localStorage.clear();
    __resetActiveStoreForTests();
  });

  it("renders the suggested automations before the rest, each in popularity order", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={vi.fn()}
      />,
    );

    const cardIds = screen
      .getAllByTestId(/^recommended-automation-card-/)
      .map((card) =>
        card
          .getAttribute("data-testid")
          ?.replace("recommended-automation-card-", ""),
      );

    expect(cardIds).toEqual([
      "cve-remediation-factory",
      "github-pr-reviewer",
      "custom-automation",
      "github-issue-to-pr",
      "slack-channel-monitor",
      "github-agents-md-maintainer",
      "news-digest",
      "github-repo-monitor",
      "slack-standup-digest",
      "linear-triage-assistant",
      "linear-issue-to-github-pr",
      "gitlab-issue-to-mr",
      "linear-issue-to-gitlab-mr",
      "linear-issue-to-bitbucket-pr",
      "jira-issue-to-pr",
      "qa-changes",
      "jira-data-center-issue-to-bitbucket-data-center-pr",
      "jira-issue-to-gitlab-mr",
      "research-brief-writer",
      "bitbucket-data-center-pr-reviewer",
      "jira-issue-to-bitbucket-pr",
      "github-delivery-watchdog",
      "github-issue-triage",
      "upstream-fork-sync",
      "gitlab-mr-reviewer",
      "incident-retrospective-drafter",
      "github-stale-ci-pr-closer",
      "github-comment-cleanup",
      "gitlab-prd-refiner",
    ]);
  });

  it("suggests the proven automations and lists the rest, tagged Beta, under More templates", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={vi.fn()}
      />,
    );

    const suggestedHeading = screen.getByText(
      I18nKey.RECOMMENDED_AUTOMATIONS$SUGGESTED_TITLE,
    ).parentElement!;
    expect(within(suggestedHeading).getByText("7")).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.RECOMMENDED_AUTOMATIONS$SECTION_DESCRIPTION),
    ).toBeInTheDocument();

    const moreHeading = screen.getByTestId(
      "recommended-automations-beta-heading",
    );
    expect(moreHeading).toHaveTextContent(
      I18nKey.RECOMMENDED_AUTOMATIONS$MORE_TITLE,
    );
    expect(within(moreHeading).getByText("22")).toBeInTheDocument();

    const moreSection = screen.getByTestId(
      "recommended-automations-beta-section",
    );
    expect(
      within(moreSection).getByTestId(
        "recommended-automation-card-slack-standup-digest",
      ),
    ).toBeInTheDocument();
    expect(
      within(moreSection).queryByTestId(
        "recommended-automation-card-github-pr-reviewer",
      ),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("recommended-automation-beta-slack-standup-digest"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("recommended-automation-beta-github-pr-reviewer"),
    ).not.toBeInTheDocument();
  });

  it("sorts recommendation popularity deterministically when ranks are missing or tied", () => {
    const makeAutomation = (
      id: string,
      popularityRank?: number,
    ): RecommendedAutomation =>
      ({
        ...AUTOMATION_CATALOG[0],
        id,
        popularityRank,
      }) as RecommendedAutomation;

    expect(
      getAutomationsByPopularity([
        makeAutomation("missing-first"),
        makeAutomation("tie-a", 10),
        makeAutomation("top", 20),
        makeAutomation("tie-b", 10),
        makeAutomation("missing-second"),
      ]).map((automation) => automation.id),
    ).toEqual(["top", "tie-a", "tie-b", "missing-first", "missing-second"]);
  });

  it("filters recommendations by required MCP keywords", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        query="standup"
        onSelect={vi.fn()}
      />,
    );

    expect(
      screen.getByTestId("recommended-automation-card-slack-standup-digest"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("recommended-automation-card-github-pr-reviewer"),
    ).not.toBeInTheDocument();
  });

  it("keeps the filter rail mounted when filters empty and refill the templates", () => {
    function FilterableTemplates() {
      const [filters, setFilters] = useState<TemplateFilters>({
        integrationId: "tavily",
        trigger: null,
      });

      return (
        <RecommendedAutomationsSection
          backendKind="local"
          installedServers={[]}
          filters={filters}
          onFiltersChange={setFilters}
          onSelect={vi.fn()}
          scrollableGrid
        />
      );
    }

    render(<FilterableTemplates />);
    const filterRail = screen.getByTestId("template-filters");
    expect(
      screen.queryByTestId("automations-filtered-empty"),
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("template-filter-trigger-event"));

    expect(screen.getByTestId("automations-filtered-empty")).toHaveTextContent(
      I18nKey.RECOMMENDED_AUTOMATIONS$NO_MATCHING_TEMPLATES,
    );
    expect(screen.getByTestId("template-filters")).toBe(filterRail);

    fireEvent.click(screen.getByTestId("template-filter-trigger-event"));

    expect(
      screen.queryByTestId("automations-filtered-empty"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("template-filters")).toBe(filterRail);
  });

  describe("multiword search", () => {
    const matchingIds = [
      "github-pr-reviewer",
      "github-agents-md-maintainer",
      "slack-standup-digest",
      "linear-triage-assistant",
    ];
    const fixtureIds = [...matchingIds, "github-issue-to-pr", "news-digest"];
    let originals: {
      automation: RecommendedAutomation;
      name: string;
      category: string;
      description: string;
    }[];

    beforeEach(() => {
      originals = fixtureIds.map((id) => {
        const automation = AUTOMATION_CATALOG.find((item) => item.id === id)!;
        const original = {
          automation,
          name: automation.name,
          category: automation.category,
          description: automation.description,
        };
        // Mutate after module import so the fixture also rejects eager caches.
        automation.name =
          id === "news-digest" ? "Separate card" : "Quartzneedle+ card";
        automation.category = "Fixture category";
        automation.description =
          id === "github-issue-to-pr"
            ? "Separate description"
            : "Cobaltneedle.note details";

        const searchFields = [
          automation.name,
          automation.category,
          automation.description,
          getAutomationLaunchPrompt(automation),
          ...Object.keys(automation.requires.integrations).flatMap(
            (integrationId) => {
              const entry = INTEGRATION_CATALOG.find(
                (item) => item.id === integrationId,
              );
              return entry
                ? [entry.name, integrationId, ...(entry.keywords ?? [])]
                : [integrationId];
            },
          ),
        ];
        // The complete phrase must not sneak into a generated launch prompt.
        expect(
          searchFields.some((field) =>
            field.toLowerCase().includes("quartzneedle cobaltneedle"),
          ),
        ).toBe(false);
        return original;
      });
    });

    afterEach(() => {
      originals.forEach(({ automation, ...original }) =>
        Object.assign(automation, original),
      );
    });

    it.each([
      "quartzneedle cobaltneedle",
      "cobaltneedle quartzneedle",
      "  QUARTZNEEDLE\t\n  CoBaLtNeEdLe  ",
      "quartzneedle cobaltneedle quartzneedle",
      "uartzneed obaltneed",
      "quartzneedle+ cobaltneedle.note",
    ])("matches every token across fields for %j", (query) => {
      render(
        <RecommendedAutomationsSection
          backendKind="local"
          installedServers={[]}
          query={query}
          onSelect={vi.fn()}
        />,
      );

      expect(
        screen
          .getAllByTestId(/^recommended-automation-card-/)
          .map((card) => card.getAttribute("data-testid")),
      ).toEqual(matchingIds.map((id) => `recommended-automation-card-${id}`));
    });

    it.each(["quartzneedle absentneedle", "quartzneedle. cobaltneedle"])(
      "rejects a missing literal token for %j",
      (query) => {
        render(
          <RecommendedAutomationsSection
            backendKind="local"
            installedServers={[]}
            query={query}
            onSelect={vi.fn()}
          />,
        );

        expect(
          screen.queryByTestId("recommended-automations-section"),
        ).not.toBeInTheDocument();
      },
    );

    it("keeps deployment-hidden cards excluded while searching and clearing", () => {
      const props = {
        backendKind: "local" as const,
        installedServers: [],
        hiddenAutomationIds: new Set([
          "github-pr-reviewer",
          "slack-standup-digest",
        ]),
        onSelect: vi.fn(),
      };
      const { rerender } = render(<RecommendedAutomationsSection {...props} />);
      const cardIds = () =>
        screen
          .getAllByTestId(/^recommended-automation-card-/)
          .map((card) => card.getAttribute("data-testid"));
      const initialCardIds = cardIds();
      expect(initialCardIds).toHaveLength(AUTOMATION_CATALOG.length - 2);
      expect(
        screen.queryByTestId("recommended-automation-card-github-pr-reviewer"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId(
          "recommended-automation-card-slack-standup-digest",
        ),
      ).not.toBeInTheDocument();

      rerender(
        <RecommendedAutomationsSection
          {...props}
          query="cobaltneedle quartzneedle"
        />,
      );
      expect(cardIds()).toEqual([
        "recommended-automation-card-github-agents-md-maintainer",
        "recommended-automation-card-linear-triage-assistant",
      ]);

      rerender(<RecommendedAutomationsSection {...props} query={" \t\n "} />);
      expect(cardIds()).toEqual(initialCardIds);
    });

    it("combines keyword and chip filters and clears them without revealing hidden cards", () => {
      function FilteredTemplates() {
        const [query, setQuery] = useState("cobaltneedle quartzneedle");
        const [filters, setFilters] = useState(EMPTY_TEMPLATE_FILTERS);
        return (
          <RecommendedAutomationsSection
            backendKind="local"
            installedServers={[]}
            hiddenAutomationIds={
              new Set(["github-pr-reviewer", "slack-standup-digest"])
            }
            query={query}
            onClearQuery={() => setQuery("")}
            filters={filters}
            onFiltersChange={setFilters}
            onSelect={vi.fn()}
          />
        );
      }
      render(<FilteredTemplates />);
      const cardIds = () =>
        screen
          .queryAllByTestId(/^recommended-automation-card-/)
          .map((card) => card.getAttribute("data-testid"));
      expect(cardIds()).toEqual([
        "recommended-automation-card-github-agents-md-maintainer",
        "recommended-automation-card-linear-triage-assistant",
      ]);

      fireEvent.click(screen.getByTestId("template-filter-trigger-event"));
      expect(cardIds()).toEqual([
        "recommended-automation-card-linear-triage-assistant",
      ]);
      fireEvent.click(screen.getByTestId("template-filter-integration-github"));
      expect(cardIds()).toEqual([]);
      expect(
        screen.getByTestId("automations-filtered-empty"),
      ).toHaveTextContent(
        I18nKey.RECOMMENDED_AUTOMATIONS$NO_MATCHING_TEMPLATES,
      );
      expect(
        screen.getByTestId("template-filter-trigger-event"),
      ).toHaveAttribute("aria-pressed", "true");
      expect(
        screen.getByTestId("template-filter-integration-github"),
      ).toHaveAttribute("aria-pressed", "true");

      fireEvent.click(screen.getByTestId("automations-clear-filters"));
      expect(cardIds()).toHaveLength(AUTOMATION_CATALOG.length - 2);
      expect(cardIds()).not.toContain(
        "recommended-automation-card-github-pr-reviewer",
      );
      expect(cardIds()).not.toContain(
        "recommended-automation-card-slack-standup-digest",
      );
      expect(
        screen.queryByTestId("automations-filtered-empty"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("template-filter-all")).toHaveAttribute(
        "aria-pressed",
        "true",
      );
    });

    it("preserves filtered group counts, connections and card selection", () => {
      const onSelect = vi.fn();
      render(
        <RecommendedAutomationsSection
          backendKind="cloud"
          installedServers={[]}
          getNativeIntegration={(id) =>
            id === "github" ? { provider: "github", isConnected: true } : null
          }
          query="cobaltneedle quartzneedle"
          onSelect={onSelect}
        />,
      );

      const provenHeading = screen.getByText(
        I18nKey.RECOMMENDED_AUTOMATIONS$SUGGESTED_TITLE,
      ).parentElement!;
      expect(within(provenHeading).getByText("2")).toBeInTheDocument();
      expect(
        within(
          screen.getByTestId("recommended-automations-beta-heading"),
        ).getByText("2"),
      ).toBeInTheDocument();
      expect(
        within(screen.getByTestId("recommended-automations-beta-section"))
          .getAllByTestId(/^recommended-automation-card-/)
          .map((card) => card.getAttribute("data-testid")),
      ).toEqual([
        "recommended-automation-card-slack-standup-digest",
        "recommended-automation-card-linear-triage-assistant",
      ]);
      expect(
        screen.getByTestId(
          "recommended-automation-pills-github-agents-md-maintainer-wrap",
        ),
      ).toHaveTextContent(I18nKey.RECOMMENDED_AUTOMATIONS$CONNECTED);

      fireEvent.click(
        screen.getByTestId("recommended-automation-card-github-pr-reviewer"),
      );
      expect(onSelect).toHaveBeenCalledWith(
        AUTOMATION_CATALOG.find((item) => item.id === "github-pr-reviewer"),
      );
    });

    it.each(["", " \t\n "])(
      "restores the complete catalog after no match and clearing to %j",
      (query) => {
        const props = { installedServers: [], onSelect: vi.fn() };
        const { rerender } = render(
          <RecommendedAutomationsSection backendKind="local" {...props} />,
        );
        const allCards = screen
          .getAllByTestId(/^recommended-automation-card-/)
          .map((card) => card.getAttribute("data-testid"));
        expect(allCards).toHaveLength(AUTOMATION_CATALOG.length);

        rerender(
          <RecommendedAutomationsSection
            backendKind="local"
            {...props}
            query="quartzneedle absentneedle"
          />,
        );
        expect(
          screen.queryByTestId("recommended-automations-section"),
        ).not.toBeInTheDocument();

        rerender(
          <RecommendedAutomationsSection
            backendKind="local"
            {...props}
            query={query}
          />,
        );
        expect(
          screen
            .getAllByTestId(/^recommended-automation-card-/)
            .map((card) => card.getAttribute("data-testid")),
        ).toEqual(allCards);
      },
    );
  });

  it.each([
    ["category", "categoryneedle", "github"],
    ["launch prompt", "/issue-to-pr:setup", "github"],
    ["integration name", "displayneedle", "github"],
    ["integration ID", "github", "github"],
    ["optional integration keyword", "keywordneedle", "github"],
    ["unknown integration ID", "unmappedneedle", "unmappedneedle"],
    ["non-MCP integration", "jira", "jira"],
    ["native-only integration", "bitbucket", "bitbucket"],
  ])("keeps the %s searchable alongside another term", (field, term, id) => {
    const automation = AUTOMATION_CATALOG.find(
      (item) => item.id === "github-repo-monitor",
    )!;
    const github = INTEGRATION_CATALOG.find((entry) => entry.id === "github")!;
    const original = {
      name: automation.name,
      category: automation.category,
      description: automation.description,
      skill: automation.skill,
      integrations: automation.requires.integrations,
      integrationName: github.name,
      keywords: github.keywords,
    };
    const restoreNativeOption =
      id === "bitbucket" ? removeBitbucketMcpOption() : () => {};
    // Give every field a distinct token, including the derived launch command.
    automation.name = "Fieldneedle card";
    automation.category = "Categoryneedle";
    automation.description = "Descriptionneedle";
    automation.skill = "github-issue-to-pr";
    automation.requires.integrations = {
      [id]: field === "optional integration keyword" ? { required: false } : {},
    };
    github.name = "Displayneedle";
    github.keywords = ["keywordneedle"];

    try {
      render(
        <RecommendedAutomationsSection
          backendKind="local"
          installedServers={[]}
          query={`fieldneedle ${term}`}
          onSelect={vi.fn()}
        />,
      );

      expect(
        screen
          .getAllByTestId(/^recommended-automation-card-/)
          .map((card) => card.getAttribute("data-testid")),
      ).toEqual(["recommended-automation-card-github-repo-monitor"]);
    } finally {
      automation.name = original.name;
      automation.category = original.category;
      automation.description = original.description;
      automation.skill = original.skill;
      automation.requires.integrations = original.integrations;
      github.name = original.integrationName;
      github.keywords = original.keywords;
      restoreNativeOption();
    }
  });

  it("names a built-in provider's filter chip after the product, with the logo it stands for", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        filters={{ integrationId: null, trigger: null }}
        onFiltersChange={vi.fn()}
        onSelect={vi.fn()}
      />,
    );

    // The Data Center templates are Bitbucket Data Center's only through
    // their repository picker; the integration catalog has no such entry.
    const chip = screen.getByTestId(
      "template-filter-integration-bitbucket_data_center",
    );
    expect(chip).toHaveTextContent(/^Bitbucket Data Center$/);
    expect(chip.querySelector('img[alt="Bitbucket logo"]')).toBeInTheDocument();
    expect(
      screen.getByTestId("template-filter-integration-bitbucket"),
    ).toHaveTextContent(/^Bitbucket$/);
  });

  it("shows a left-aligned MCP icon stack on each card", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={vi.fn()}
      />,
    );

    expect(
      screen.getByTestId("recommended-automation-icon-github-pr-reviewer"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("recommended-automation-icon-research-brief-writer"),
    ).toHaveAttribute("data-layout", "overlap");
    expect(
      screen.getByTestId(
        "recommended-automation-icon-incident-retrospective-drafter",
      ),
    ).toHaveAttribute("data-layout", "quadrants");
  });

  it("shows the repository provider's logo for a template that declares no integration", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={vi.fn()}
      />,
    );

    // The GitHub workers use the connected account's token, so they declare
    // no integration; their repository picker is what makes them GitHub's.
    const badge = screen.getByTestId(
      "recommended-automation-icon-github-pr-reviewer",
    );
    const githubLogoUrl = INTEGRATION_CATALOG.find(
      (entry) => entry.id === "github",
    )?.logoUrl;
    // Theme-backed logos use a tintable mask with the same provider artwork.
    expect(
      within(badge).getByTestId("mcp-logo-tinted-mark").style.maskImage,
    ).toBe(`url("${githubLogoUrl}")`);
  });

  it("shows the declared glyph instead of a logo stack when an entry names one", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={vi.fn()}
      />,
    );

    // `news-digest` connects to nothing, so there are no logos to stack; it
    // names its own glyph, and the badge must render that rather than the
    // generic placeholder a bare empty stack would give.
    const badge = screen.getByTestId("recommended-automation-icon-news-digest");
    expect(badge).not.toHaveAttribute("data-layout");
    expect(badge.querySelector("svg")).toBeInTheDocument();
    expect(badge.querySelector("img")).not.toBeInTheDocument();
  });

  it("renders missing MCP connect copy as a pill on the same row", () => {
    const offsetWidthDescriptor = Object.getOwnPropertyDescriptor(
      HTMLElement.prototype,
      "offsetWidth",
    );
    Object.defineProperty(HTMLElement.prototype, "offsetWidth", {
      configurable: true,
      get() {
        return 120;
      },
    });
    Object.defineProperty(HTMLElement.prototype, "clientWidth", {
      configurable: true,
      get() {
        return 2000;
      },
    });
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}

        unobserve() {}

        disconnect() {}
      },
    );

    try {
      render(
        <RecommendedAutomationsSection
          backendKind="local"
          installedServers={[]}
          onSelect={vi.fn()}
        />,
      );

      const pillRow = screen.getByTestId(
        "recommended-automation-pills-research-brief-writer",
      );
      expect(pillRow).toHaveTextContent(
        "RECOMMENDED_AUTOMATIONS$MISSING_CONNECT:2",
      );
      expect(pillRow).toHaveClass("flex-nowrap");
      expect(pillRow).not.toHaveClass("flex-wrap");
    } finally {
      if (offsetWidthDescriptor) {
        Object.defineProperty(
          HTMLElement.prototype,
          "offsetWidth",
          offsetWidthDescriptor,
        );
      } else {
        Reflect.deleteProperty(HTMLElement.prototype, "offsetWidth");
      }
      Reflect.deleteProperty(HTMLElement.prototype, "clientWidth");
      vi.unstubAllGlobals();
    }
  });

  /**
   * Puts a non-MCP-installable requirement back on `jira-issue-to-pr`.
   *
   * It declared the HTTP-only `jira` until @openhands/extensions 0.17.0 swapped it
   * for the MCP `atlassian-rovo`, and no catalog automation declares a non-MCP
   * integration any more. The cases below are about what a card does with one, so
   * the requirement is restored for their duration rather than the assertions
   * rewritten around a property the catalog stopped having. Mirrors the
   * mutate-and-restore already used for the unknown-ID case.
   *
   * @returns the restore function, which the caller must run in a `finally`.
   */
  function requireNonMcpIntegration(): () => void {
    const automation = AUTOMATION_CATALOG.find(
      (item) => item.id === "jira-issue-to-pr",
    )!;
    const mutable = automation as RecommendedAutomation & {
      requires: { integrations: Record<string, { message?: string }> };
    };
    const original = mutable.requires.integrations;
    const { "atlassian-rovo": rovo, ...rest } = original;
    // Keyed first, so the pill order and the install queue start where they did.
    mutable.requires.integrations = {
      jira: {
        message: rovo?.message ?? "Reads the project for issues.",
      },
      ...rest,
    };
    return () => {
      mutable.requires.integrations = original;
    };
  }

  /**
   * Takes Bitbucket's MCP connection option away again.
   *
   * Bitbucket only had its native connection until @openhands/extensions 0.30.0
   * added one through the Atlassian Rovo MCP server, and no catalog entry is
   * native-only any more. The native-only case below is about such an entry, so,
   * like `requireNonMcpIntegration`, the property is restored for its duration.
   *
   * @returns the restore function, which the caller must run in a `finally`.
   */
  function removeBitbucketMcpOption(): () => void {
    const bitbucket = INTEGRATION_CATALOG.find(
      (entry) => entry.id === "bitbucket",
    )!;
    const original = bitbucket.connectionOptions;
    bitbucket.connectionOptions = original.filter(
      (option) => option.provider !== "mcp",
    );
    return () => {
      bitbucket.connectionOptions = original;
    };
  }

  it("leaves optional integrations out of the connect-before-launch count", () => {
    // Arrange: nothing is connected. Custom automation's only integration,
    // GitHub, is optional; the incident retrospective drafter needs Slack and
    // Linear and can connect Notion later.
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={vi.fn()}
      />,
    );

    // Assert: optional integrations stay on the card but are not counted.
    const custom = screen.getByTestId(
      "recommended-automation-pills-custom-automation-wrap",
    );
    expect(custom).toHaveTextContent("GitHub");
    expect(custom).not.toHaveTextContent(
      "RECOMMENDED_AUTOMATIONS$MISSING_CONNECT",
    );
    const retrospective = screen.getByTestId(
      "recommended-automation-pills-incident-retrospective-drafter-wrap",
    );
    expect(retrospective).toHaveTextContent("Notion");
    expect(retrospective).toHaveTextContent(
      "RECOMMENDED_AUTOMATIONS$MISSING_CONNECT:2",
    );
  });

  it("keeps a non-MCP-installable integration visible on its card instead of dropping it", () => {
    const restoreRequirement = requireNonMcpIntegration();
    // SkillCardPillRow folds pills behind "+N more" when it measures zero
    // widths in jsdom; give it room so every pill renders.
    const offsetWidthDescriptor = Object.getOwnPropertyDescriptor(
      HTMLElement.prototype,
      "offsetWidth",
    );
    Object.defineProperty(HTMLElement.prototype, "offsetWidth", {
      configurable: true,
      get() {
        return 120;
      },
    });
    Object.defineProperty(HTMLElement.prototype, "clientWidth", {
      configurable: true,
      get() {
        return 2000;
      },
    });
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}

        unobserve() {}

        disconnect() {}
      },
    );

    try {
      render(
        <RecommendedAutomationsSection
          backendKind="local"
          installedServers={[]}
          onSelect={vi.fn()}
        />,
      );

      // jira-issue-to-pr declares jira (HTTP-only catalog entry) and github
      // (MCP). Both belong on the card; jira is labeled as external setup.
      const pillRow = screen.getByTestId(
        "recommended-automation-pills-jira-issue-to-pr",
      );
      expect(pillRow).toHaveTextContent("Jira");
      expect(pillRow).toHaveTextContent("GitHub");
      expect(
        within(pillRow).getByTestId("automation-integration-external-jira"),
      ).toHaveTextContent("RECOMMENDED_AUTOMATIONS$EXTERNAL_SETUP");
      expect(
        within(pillRow).queryByTestId("automation-integration-external-github"),
      ).not.toBeInTheDocument();

      // The connect-before-launch count only covers what the install flow can
      // actually connect, so jira does not inflate it.
      expect(pillRow).toHaveTextContent(
        "RECOMMENDED_AUTOMATIONS$MISSING_CONNECT:1",
      );
    } finally {
      restoreRequirement();
      if (offsetWidthDescriptor) {
        Object.defineProperty(
          HTMLElement.prototype,
          "offsetWidth",
          offsetWidthDescriptor,
        );
      } else {
        Reflect.deleteProperty(HTMLElement.prototype, "offsetWidth");
      }
      Reflect.deleteProperty(HTMLElement.prototype, "clientWidth");
      vi.unstubAllGlobals();
    }
  });

  it("finds an automation by searching for its non-MCP-installable integration", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        query="jira"
        onSelect={vi.fn()}
      />,
    );

    expect(
      screen.getByTestId("recommended-automation-card-jira-issue-to-pr"),
    ).toBeInTheDocument();
  });

  it("does not silently hide an unknown required integration ID", () => {
    const automation = AUTOMATION_CATALOG.find(
      (item) => item.id === "jira-issue-to-pr",
    )!;
    const mutableAutomation = automation as RecommendedAutomation & {
      requires: {
        integrations: Record<
          string,
          { required?: false; setupRequired?: boolean }
        >;
      };
    };
    const originalIntegrations = mutableAutomation.requires.integrations;
    mutableAutomation.requires.integrations = {
      ...originalIntegrations,
      "unknown-integration": {},
    };

    try {
      render(
        <RecommendedAutomationsSection
          backendKind="local"
          installedServers={[]}
          onSelect={vi.fn()}
        />,
      );

      // The current implementation drops unknown IDs while resolving the
      // catalog, so this assertion intentionally fails until they are surfaced.
      expect(
        screen.getByTestId(
          "recommended-automation-integration-unknown-integration",
        ),
      ).toBeInTheDocument();
    } finally {
      mutableAutomation.requires.integrations = originalIntegrations;
    }
  });

  it("queues installs only for MCP-installable required integrations", async () => {
    const restoreRequirement = requireNonMcpIntegration();

    try {
      renderLauncher();

      fireEvent.click(
        screen.getByTestId("recommended-automation-card-jira-issue-to-pr"),
      );

      // jira cannot go through the local MCP install flow, so the queue starts
      // directly at github rather than failing or skipping the automation.
      const modal = await screen.findByTestId("mcp-install-modal");
      expect(modal).toHaveAttribute("data-marketplace-id", "github");
      expect(mockCreateConversationMutate).not.toHaveBeenCalled();
    } finally {
      restoreRequirement();
    }
  });

  it("shows a decorative plus badge on each card without toggle behavior", () => {
    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={vi.fn()}
      />,
    );

    const plusBadge = screen.getByTestId(
      "recommended-automation-plus-github-pr-reviewer",
    );
    expect(plusBadge.tagName).toBe("SPAN");
    expect(plusBadge).toHaveAttribute("aria-hidden", "true");
    expect(plusBadge.className).toContain("hover:bg-interactive-hover");
    expect(plusBadge.querySelector('[role="switch"]')).not.toBeInTheDocument();
  });

  it("selects a recommendation directly from its card", () => {
    const automation = AUTOMATION_CATALOG.find(
      (item) => item.id === "github-pr-reviewer",
    )!;
    const onSelect = vi.fn();

    render(
      <RecommendedAutomationsSection
        backendKind="local"
        installedServers={[]}
        onSelect={onSelect}
      />,
    );

    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-pr-reviewer"),
    );
    expect(onSelect).toHaveBeenCalledWith(automation);
  });

  it("opens the MCP install modal instead of launching when the required MCP is missing", async () => {
    renderLauncher();

    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );
    fireEvent.click(screen.getByTestId("responder-deployment-continue-local"));

    const modal = await screen.findByTestId("mcp-install-modal");
    expect(modal).toHaveAttribute("data-marketplace-id", "github");
    expect(screen.getByTestId("mcp-install-field-url")).toHaveValue(
      GITHUB_HOSTED_MCP_URL,
    );
    expect(screen.getByTestId("mcp-install-field-api_key")).toBeInTheDocument();
    expect(
      screen.queryByTestId("mcp-install-field-command-readonly"),
    ).toBeNull();
    expect(
      screen.queryByTestId("mcp-install-field-GITHUB_PERSONAL_ACCESS_TOKEN"),
    ).toBeNull();
    expect(mockCreateConversationMutate).not.toHaveBeenCalled();
  });

  it("saves OPENHANDS_URL before opening a responder setup form", async () => {
    mockUseSettings.mockReturnValue({
      data: settingsWithGithubMcp(),
    });

    renderLauncher();
    continueGithubResponderLocally();

    await waitFor(() =>
      expect(mockCreateSecret).toHaveBeenCalledWith({
        name: "OPENHANDS_URL",
        value: window.location.origin,
      }),
    );
    expect(mockCreateConversationMutate).not.toHaveBeenCalled();
  });

  it("preserves an existing OPENHANDS_URL when starting a local responder", async () => {
    mockUseSettings.mockReturnValue({
      data: settingsWithGithubMcp(),
    });
    vi.mocked(SecretsService.getSecretsOrThrow).mockResolvedValue([
      { name: "OPENHANDS_URL" },
    ]);

    renderLauncher();

    continueGithubResponderLocally();

    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-repo-monitor",
      ),
    );
    expect(mockCreateSecret).not.toHaveBeenCalled();
  });

  it("uses fresh secrets instead of a cached OPENHANDS_URL", async () => {
    mockUseSettings.mockReturnValue({ data: settingsWithGithubMcp() });
    const { queryClient } = renderLauncher();
    queryClient.setQueryData(
      ["secrets", localBackend.id, null],
      [{ name: "OPENHANDS_URL" }],
    );

    continueGithubResponderLocally();

    await waitFor(() => expect(mockCreateSecret).toHaveBeenCalledTimes(1));
    expect(SecretsService.getSecretsOrThrow).toHaveBeenCalledTimes(1);
  });

  it("matches the OPENHANDS_URL secret name exactly", async () => {
    mockUseSettings.mockReturnValue({ data: settingsWithGithubMcp() });
    vi.mocked(SecretsService.getSecretsOrThrow).mockResolvedValue([
      { name: "OPENHANDS_URL_BACKUP" },
    ]);

    renderLauncher();
    continueGithubResponderLocally();

    await waitFor(() => expect(mockCreateSecret).toHaveBeenCalledTimes(1));
  });

  it("waits for the secret save and invalidates the cache before continuing", async () => {
    mockUseSettings.mockReturnValue({ data: settingsWithGithubMcp() });
    let resolveSave: (() => void) | undefined;
    mockCreateSecret.mockReturnValue(
      new Promise<void>((resolve) => {
        resolveSave = resolve;
      }),
    );
    const { queryClient } = renderLauncher();
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");

    const continueButton = continueGithubResponderLocally();

    await waitFor(() => expect(mockCreateSecret).toHaveBeenCalledTimes(1));
    expect(continueButton).toBeDisabled();
    expect(mockNavigate).not.toHaveBeenCalled();

    await act(async () => resolveSave?.());

    await waitFor(() => expect(mockNavigate).toHaveBeenCalledTimes(1));
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ["secrets"] });
    expect(invalidateSpy.mock.invocationCallOrder[0]).toBeLessThan(
      mockNavigate.mock.invocationCallOrder[0],
    );
  });

  it("keeps the responder modal open when the fresh secret read fails", async () => {
    mockUseSettings.mockReturnValue({ data: settingsWithGithubMcp() });
    vi.mocked(SecretsService.getSecretsOrThrow).mockRejectedValue(
      new Error("secret read failed"),
    );

    renderLauncher();
    continueGithubResponderLocally();

    await waitFor(() =>
      expect(mockDisplayErrorToast).toHaveBeenCalledWith("secret read failed"),
    );
    expect(
      screen.getByTestId("responder-deployment-modal"),
    ).toBeInTheDocument();
    expect(mockCreateSecret).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("blocks duplicate local continues while secrets are loading", async () => {
    mockUseSettings.mockReturnValue({ data: settingsWithGithubMcp() });
    vi.mocked(SecretsService.getSecretsOrThrow).mockReturnValue(
      new Promise(() => {}),
    );

    renderLauncher();
    const continueButton = continueGithubResponderLocally();
    fireEvent.click(continueButton);

    await waitFor(() =>
      expect(SecretsService.getSecretsOrThrow).toHaveBeenCalledTimes(1),
    );
    expect(continueButton).toBeDisabled();
    expect(
      screen.getByTestId("responder-deployment-modal-close"),
    ).toBeDisabled();
    expect(
      screen.getByTestId("responder-deployment-open-openhands-cloud"),
    ).toBeDisabled();
    expect(mockCreateSecret).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("does not continue or close the modal when the secret save fails", async () => {
    mockUseSettings.mockReturnValue({ data: settingsWithGithubMcp() });
    mockCreateSecret.mockRejectedValue(new Error("secret save failed"));

    renderLauncher();
    continueGithubResponderLocally();

    await waitFor(() => expect(mockCreateSecret).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(
        screen.getByTestId("responder-deployment-continue-local"),
      ).not.toBeDisabled(),
    );
    expect(
      screen.getByTestId("responder-deployment-modal"),
    ).toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("launches an automation that ships no setup form with its slash command", () => {
    // Arrange
    mockUseSettings.mockReturnValue({
      data: settingsWithMcpConfig({
        linear: { url: "https://mcp.linear.app/mcp" },
      }),
    });

    renderLauncher();

    // Act
    fireEvent.click(
      screen.getByTestId("recommended-automation-card-linear-triage-assistant"),
    );

    // Assert
    expect(mockCreateConversationMutate).toHaveBeenCalledTimes(1);
    const [, options] = mockCreateConversationMutate.mock.calls[0];
    options.onSuccess({ conversation_id: "conversation-1" });

    const draft = getConversationState("conversation-1").draftMessage;
    expect(draft).toBe("/linear-triage:setup");
  });

  it("launches without waiting for an integration the automation can start without", () => {
    // Arrange — Slack and Linear are connected; Notion, which the entry marks
    // as connectable later, is not.
    mockUseSettings.mockReturnValue({
      data: settingsWithMcpConfig({
        slack: { url: "https://mcp.slack.com/mcp" },
        linear: { url: "https://mcp.linear.app/mcp" },
      }),
    });

    renderLauncher();

    // Act
    fireEvent.click(
      screen.getByTestId(
        "recommended-automation-card-incident-retrospective-drafter",
      ),
    );

    // Assert — nothing stands between the click and the launch.
    expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
    expect(mockNavigate).toHaveBeenCalledTimes(1);
  });

  it("prompts to install when the required MCP server is disabled", async () => {
    // A disabled server is withheld from the agent, so treating it as
    // installed would launch an automation that then fails at runtime.
    mockUseSettings.mockReturnValue({
      data: settingsWithMcpConfig({
        github: {
          url: GITHUB_HOSTED_MCP_URL,
          auth: { strategy: "bearer", value: "github-token" },
          enabled: false,
        },
      }),
    });

    renderLauncher();

    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );
    fireEvent.click(screen.getByTestId("responder-deployment-continue-local"));

    await screen.findByTestId("mcp-install-modal");
    expect(mockCreateConversationMutate).not.toHaveBeenCalled();
  });

  it("ignores repeated launches once a responder deployment choice is in flight", async () => {
    mockUseSettings.mockReturnValue({
      data: settingsWithGithubMcp(),
    });

    renderLauncher();

    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );
    fireEvent.click(screen.getByTestId("responder-deployment-continue-local"));
    // The launch is now in flight; re-selecting the card must not launch again.
    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );

    await waitFor(() => expect(mockNavigate).toHaveBeenCalledTimes(1));
  });

  it("does not list automations in the rail when no automation service answers", async () => {
    // Earlier cases unstub globals, including the ResizeObserver the rail needs.
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}

        unobserve() {}

        disconnect() {}
      },
    );
    // Arrange
    const checkHealth = vi
      .spyOn(AutomationService, "checkHealth")
      .mockResolvedValue({ status: "error" });
    const getAutomations = vi.spyOn(AutomationService, "getAutomations");

    // Act
    renderLauncher({ variant: "rail" });

    // Assert
    await waitFor(() => expect(checkHealth).toHaveBeenCalled());
    expect(getAutomations).not.toHaveBeenCalled();
  });

  it("lists automations in the rail once the automation service is healthy", async () => {
    // Earlier cases unstub globals, including the ResizeObserver the rail needs.
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}

        unobserve() {}

        disconnect() {}
      },
    );
    vi.spyOn(AutomationService, "checkHealth").mockResolvedValue({
      status: "ok",
    });
    const getAutomations = vi
      .spyOn(AutomationService, "getAutomations")
      .mockResolvedValue({ automations: [], total: 0 });

    renderLauncher({ variant: "rail" });

    await waitFor(() => expect(getAutomations).toHaveBeenCalled());
  });

  it("shows the recommended automations section on cloud backends", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });

    renderLauncher({ withBackendProvider: true });

    // The section waits for the instance's native providers to be known.
    expect(
      await screen.findByTestId("recommended-automations-section"),
    ).toBeInTheDocument();
  });

  it("launches a responder on cloud backends without the deployment choice", async () => {
    // Arrange
    await activateCloudBackend({ settings: settingsWithGithubMcp() });
    renderLauncher({ withBackendProvider: true });
    await within(
      await screen.findByTestId(
        "recommended-automation-pills-github-repo-monitor-wrap",
      ),
    ).findByText("RECOMMENDED_AUTOMATIONS$CONNECTED");

    // Act
    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-repo-monitor",
      ),
    );
    expect(
      screen.queryByTestId("responder-deployment-modal"),
    ).not.toBeInTheDocument();
    expect(mockCreateSecret).not.toHaveBeenCalled();
  });

  it("does not ask for the GitHub MCP when native GitHub is connected on cloud", async () => {
    // Arrange
    await activateCloudBackend({
      providersConfigured: ["github"],
      settings: { provider_tokens_set: { github: null } },
    });
    renderLauncher({ withBackendProvider: true });
    await within(
      await screen.findByTestId(
        "recommended-automation-pills-github-repo-monitor-wrap",
      ),
    ).findByText("RECOMMENDED_AUTOMATIONS$CONNECTED");

    // Act
    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-repo-monitor",
      ),
    );
    expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
  });

  it("asks to connect native Bitbucket on cloud when the instance enables it", async () => {
    // Arrange: Atlassian Rovo, which the template asks for first, is connected.
    const restoreBitbucket = removeBitbucketMcpOption();
    try {
      await activateCloudBackend({
        providersConfigured: ["bitbucket"],
        settings: settingsWithMcpConfig({
          "atlassian-rovo": { url: "https://mcp.atlassian.com/v2/mcp" },
        }),
      });
      renderLauncher({ withBackendProvider: true });
      await within(
        await screen.findByTestId(
          "recommended-automation-pills-jira-issue-to-bitbucket-pr-wrap",
        ),
      ).findByText("RECOMMENDED_AUTOMATIONS$MISSING_CONNECT:1");

      // Act
      fireEvent.click(
        screen.getByTestId(
          "recommended-automation-card-jira-issue-to-bitbucket-pr",
        ),
      );

      // Assert
      const modal = await screen.findByTestId("mcp-install-modal");
      expect(modal).toHaveAttribute("data-marketplace-id", "bitbucket");
      expect(within(modal).getByTestId("mcp-native-panel")).toBeInTheDocument();
      expect(mockCreateConversationMutate).not.toHaveBeenCalled();
    } finally {
      restoreBitbucket();
    }
  });

  it.each([
    ["github-issue-to-pr", "GitHub", { providersConfigured: ["github"] }],
    ["gitlab-issue-to-mr", "GitLab", { providersConfigured: ["gitlab"] }],
    ["jira-issue-to-pr", "Jira", { jiraEnabled: true }],
    ["jira-issue-to-gitlab-mr", "Jira", { jiraEnabled: true }],
    ["jira-issue-to-bitbucket-pr", "Jira", { jiraEnabled: true }],
    ["linear-issue-to-github-pr", "Linear", { linearEnabled: true }],
    ["linear-issue-to-gitlab-mr", "Linear", { linearEnabled: true }],
    ["linear-issue-to-bitbucket-pr", "Linear", { linearEnabled: true }],
  ])(
    "offers the built-in integration before setting up %s when the instance enables %s",
    async (automationId, integrationName, instance) => {
      // Arrange
      await activateCloudBackend(instance);
      renderLauncher({ withBackendProvider: true });

      // Act
      fireEvent.click(
        await screen.findByTestId(
          `recommended-automation-card-${automationId}`,
        ),
      );

      // Assert
      const modal = await screen.findByTestId(
        "built-in-integration-choice-modal",
      );
      expect(
        within(modal).getByRole("heading", { level: 3, name: integrationName }),
      ).toBeInTheDocument();
      expect(mockNavigate).not.toHaveBeenCalled();
      expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
    },
  );

  it("opens the instance's integrations settings when the built-in integration is chosen", async () => {
    // Arrange
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null);
    await activateCloudBackend({ jiraEnabled: true });
    renderLauncher({ withBackendProvider: true });
    fireEvent.click(
      await screen.findByTestId("recommended-automation-card-jira-issue-to-pr"),
    );

    // Act
    fireEvent.click(
      await screen.findByTestId("built-in-integration-choice-use-built-in"),
    );

    // Assert
    expect(openSpy).toHaveBeenCalledWith(
      "https://staging.all-hands.dev/settings/integrations",
      "_blank",
      "noopener,noreferrer",
    );
    expect(
      screen.queryByTestId("built-in-integration-choice-modal"),
    ).not.toBeInTheDocument();
    expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
    expect(mockCreateConversationMutate).not.toHaveBeenCalled();
  });

  it("shows a connected user how to use the built-in integration and closes without opening its settings", async () => {
    // Arrange
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null);
    openSpy.mockClear();
    await activateCloudBackend({
      providersConfigured: ["github"],
      settings: { provider_tokens_set: { github: null } },
    });
    renderLauncher({ withBackendProvider: true });
    // Wait until the settings show GitHub as connected.
    await within(
      await screen.findByTestId(
        "recommended-automation-pills-github-repo-monitor-wrap",
      ),
    ).findByText("RECOMMENDED_AUTOMATIONS$CONNECTED");
    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-issue-to-pr"),
    );
    expect(
      await screen.findByTestId("built-in-integration-choice-example"),
    ).toBeInTheDocument();

    // Act
    fireEvent.click(
      screen.getByTestId("built-in-integration-choice-use-built-in"),
    );

    // Assert
    expect(openSpy).not.toHaveBeenCalled();
    expect(
      screen.queryByTestId("built-in-integration-choice-modal"),
    ).not.toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  /**
   * Runs `body` with the `news-digest` entry needing the given built-in
   * integrations, so what a package release ships never decides the case. The
   * entry is mutated in place because the section reads the catalog at import.
   */
  async function withBuiltInRequirement(
    builtInIntegrations: string[],
    body: () => Promise<void>,
  ) {
    const entry = AUTOMATION_CATALOG.find(({ id }) => id === "news-digest")!;
    const requires = entry.requires as unknown as Record<string, unknown>;
    requires.builtInIntegrations = builtInIntegrations;
    try {
      await body();
    } finally {
      delete requires.builtInIntegrations;
    }
  }

  /** Card ids in the order the Templates page lists them. */
  function cardOrder() {
    return screen
      .getAllByTestId(/^recommended-automation-card-/)
      .map((card) =>
        card
          .getAttribute("data-testid")
          ?.replace("recommended-automation-card-", ""),
      );
  }

  it("lists what an Enterprise instance on Data Center does not report after everything else, without hiding it", async () => {
    await withBuiltInRequirement(
      ["jira_dc", "bitbucket_data_center"],
      async () => {
        // Arrange
        await activateCloudBackend({
          deploymentMode: "self_hosted",
          providersConfigured: ["bitbucket_data_center"],
          jiraDcEnabled: true,
        });

        // Act
        renderLauncher({ withBackendProvider: true });

        // Assert — every Beta card the instance looks ready for comes first.
        await screen.findByTestId("recommended-automation-card-news-digest");
        const order = cardOrder();
        const unlikely = [
          "jira-issue-to-bitbucket-pr",
          "jira-issue-to-pr",
          "linear-issue-to-bitbucket-pr",
        ];
        for (const id of unlikely) expect(order).toContain(id);
        expect(order.indexOf("research-brief-writer")).toBeLessThan(
          Math.min(...unlikely.map((id) => order.indexOf(id))),
        );
      },
    );
  });

  it("suggests the proven templates on an Enterprise instance with nothing set up", async () => {
    // Arrange — sign-up by password, no git provider or integration.
    await activateCloudBackend({ deploymentMode: "self_hosted" });

    // Act
    renderLauncher({ withBackendProvider: true });

    // Assert
    await screen.findByTestId("recommended-automation-card-github-pr-reviewer");
    const more = screen.getByTestId("recommended-automations-beta-section");
    for (const id of [
      "github-pr-reviewer",
      "github-issue-to-pr",
      "news-digest",
    ]) {
      expect(
        within(more).queryByTestId(`recommended-automation-card-${id}`),
      ).not.toBeInTheDocument();
    }
  });

  it("suggests a template using an MCP server the user installed", async () => {
    // Arrange
    await activateCloudBackend({
      settings: settingsWithMcpConfig({
        linear: { url: "https://mcp.linear.app/mcp" },
      }),
    });

    // Act
    renderLauncher({ withBackendProvider: true });

    // Assert
    await screen.findByTestId(
      "recommended-automation-card-linear-triage-assistant",
    );
    expect(cardOrder()[0]).toBe("linear-triage-assistant");
    expect(
      within(
        screen.getByTestId("recommended-automations-beta-section"),
      ).queryByTestId("recommended-automation-card-linear-triage-assistant"),
    ).not.toBeInTheDocument();
  });

  it("suggests first the templates using an integration an Enterprise instance reports", async () => {
    await withBuiltInRequirement(["bitbucket_data_center"], async () => {
      // Arrange
      await activateCloudBackend({
        deploymentMode: "self_hosted",
        providersConfigured: ["bitbucket_data_center"],
        jiraDcEnabled: true,
      });

      // Act
      renderLauncher({ withBackendProvider: true });

      // Assert — ahead of the proven templates; the catalog's own Data Center
      // templates use the reported integrations too.
      await screen.findByTestId("recommended-automation-card-news-digest");
      const order = cardOrder();
      expect(order.indexOf("news-digest")).toBeLessThan(
        order.indexOf("slack-channel-monitor"),
      );
      expect(
        within(
          screen.getByTestId("recommended-automations-beta-section"),
        ).getByTestId("recommended-automation-card-github-pr-reviewer"),
      ).toBeInTheDocument();
    });
  });

  it("tells a self-hosted instance with GitHub set up no way what the template needs", async () => {
    // Arrange
    await activateCloudBackend({ deploymentMode: "self_hosted" });
    renderLauncher({ withBackendProvider: true });

    // Act
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-pr-reviewer",
      ),
    );

    // Assert
    const notice = await screen.findByTestId("provider-setup-notice");
    expect(notice).toHaveTextContent("GitHub code review");
    expect(notice).toHaveTextContent(
      "RECOMMENDED_AUTOMATIONS$PROVIDER_NOT_CONFIGURED",
    );
    expect(notice).toHaveTextContent(
      "RECOMMENDED_AUTOMATIONS$PROVIDER_ALTERNATIVE",
    );
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("continues from the notice into installing the GitHub MCP server", async () => {
    // Arrange
    await activateCloudBackend({ deploymentMode: "self_hosted" });
    renderLauncher({ withBackendProvider: true });
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-pr-reviewer",
      ),
    );
    await screen.findByTestId("provider-setup-notice");

    // Act
    fireEvent.click(screen.getByTestId("provider-setup-notice-continue"));

    // Assert
    const modal = await screen.findByTestId("mcp-install-modal");
    expect(modal).toHaveTextContent("GitHub");
    expect(screen.getByTestId("mcp-install-field-api_key")).toBeInTheDocument();
    expect(
      screen.queryByTestId("provider-setup-notice"),
    ).not.toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("closes the notice without setting up the template", async () => {
    // Arrange
    await activateCloudBackend({ deploymentMode: "self_hosted" });
    renderLauncher({ withBackendProvider: true });
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-pr-reviewer",
      ),
    );
    await screen.findByTestId("provider-setup-notice");

    // Act
    fireEvent.click(screen.getByTestId("provider-setup-notice-cancel"));

    // Assert
    expect(
      screen.queryByTestId("provider-setup-notice"),
    ).not.toBeInTheDocument();
    expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("sets up a template without a notice when its GitHub MCP server is installed", async () => {
    // Arrange
    await activateCloudBackend({
      deploymentMode: "self_hosted",
      settings: settingsWithGithubMcp(),
    });
    renderLauncher({ withBackendProvider: true });

    // Act
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-pr-reviewer",
      ),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-pr-reviewer",
      ),
    );
    expect(
      screen.queryByTestId("provider-setup-notice"),
    ).not.toBeInTheDocument();
  });

  it("sets up a template without a notice when its GitHub token secret is saved", async () => {
    // Arrange
    vi.spyOn(SecretsService, "getSecrets").mockResolvedValue([
      { name: "GITHUB_PERSONAL_ACCESS_TOKEN" },
    ]);
    await activateCloudBackend({ deploymentMode: "self_hosted" });
    renderLauncher({ withBackendProvider: true });

    // Act
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-pr-reviewer",
      ),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-pr-reviewer",
      ),
    );
    expect(
      screen.queryByTestId("provider-setup-notice"),
    ).not.toBeInTheDocument();
  });

  it("sets up a template the instance looks ready for", async () => {
    // Arrange
    await activateCloudBackend({
      deploymentMode: "self_hosted",
      providersConfigured: ["github"],
    });
    renderLauncher({ withBackendProvider: true });

    // Act
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-pr-reviewer",
      ),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-pr-reviewer",
      ),
    );
  });

  it("sets up a template without a notice or an MCP install when GitHub is connected as a git provider the instance defines", async () => {
    // Arrange
    await activateCloudBackend({
      deploymentMode: "self_hosted",
      oauthV2LoginEnabled: true,
      gitProviders: [githubGitProvider],
      settings: { provider_tokens_set: { github: null } },
    });
    renderLauncher({ withBackendProvider: true });
    // Wait until the settings show GitHub as connected.
    await within(
      await screen.findByTestId(
        "recommended-automation-pills-cve-remediation-factory-wrap",
      ),
    ).findByText("RECOMMENDED_AUTOMATIONS$CONNECTED");

    // Act
    fireEvent.click(
      screen.getByTestId("recommended-automation-card-cve-remediation-factory"),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/cve-remediation-factory",
      ),
    );
    expect(
      screen.queryByTestId("provider-setup-notice"),
    ).not.toBeInTheDocument();
    expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
  });

  it("holds the templates back until the git providers the instance defines are known", async () => {
    // Arrange: the instance never answers which git providers it defines.
    const gitProvidersRequested = vi.fn();
    await activateCloudBackend({
      deploymentMode: "self_hosted",
      oauthV2LoginEnabled: true,
    });
    server.use(
      http.get("*/oauth/git-providers", async () => {
        gitProvidersRequested();
        await delay("infinite");
        return HttpResponse.json([]);
      }),
    );

    // Act
    renderLauncher({ withBackendProvider: true });
    await waitFor(() => expect(gitProvidersRequested).toHaveBeenCalled());

    // Assert
    expect(
      screen.queryByTestId("recommended-automations-section"),
    ).not.toBeInTheDocument();
  });

  it("offers Data Center templates on OpenHands Cloud too", async () => {
    await withBuiltInRequirement(["bitbucket_data_center"], async () => {
      // Arrange
      await activateCloudBackend({
        deploymentMode: "cloud",
        providersConfigured: ["github", "gitlab", "bitbucket"],
        jiraEnabled: true,
      });

      // Act
      renderLauncher({ withBackendProvider: true });

      // Assert
      expect(
        await screen.findByTestId(
          "recommended-automation-card-jira-issue-to-pr",
        ),
      ).toBeInTheDocument();
      expect(
        screen.getByTestId("recommended-automation-card-news-digest"),
      ).toBeInTheDocument();
    });
  });

  it("shows the native integration first and the MCP server on its own tab", async () => {
    // Arrange
    await activateCloudBackend({ providersConfigured: ["gitlab"] });
    renderLauncher({ withBackendProvider: true });
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-gitlab-issue-to-mr",
      ),
    );

    // Assert: the native tab leads and the polling option is hidden
    expect(
      await screen.findByTestId("built-in-integration-choice-option-built-in"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("built-in-integration-choice-option-polling"),
    ).not.toBeInTheDocument();

    // Act
    fireEvent.click(
      screen.getByTestId("built-in-integration-choice-tab-polling"),
    );

    // Assert
    expect(
      screen.getByTestId("built-in-integration-choice-option-polling"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("built-in-integration-choice-option-built-in"),
    ).not.toBeInTheDocument();
  });

  it("connects the integration through its MCP server when the polling automation is chosen", async () => {
    // Arrange
    await activateCloudBackend({ providersConfigured: ["gitlab"] });
    renderLauncher({ withBackendProvider: true });
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-gitlab-issue-to-mr",
      ),
    );

    // Act
    fireEvent.click(
      await screen.findByTestId("built-in-integration-choice-tab-polling"),
    );
    fireEvent.click(
      await screen.findByTestId("built-in-integration-choice-continue-polling"),
    );

    // Assert
    const modal = await screen.findByTestId("mcp-install-modal");
    expect(modal).toHaveAttribute("data-marketplace-id", "gitlab");
    expect(
      within(modal).queryByTestId("mcp-install-tab-native"),
    ).not.toBeInTheDocument();
    expect(
      within(modal).queryByTestId("mcp-native-panel"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("built-in-integration-choice-modal"),
    ).not.toBeInTheDocument();
  });

  it("connects a git provider through its MCP server for a template without a setup choice", async () => {
    // Arrange
    await activateCloudBackend({ providersConfigured: ["github"] });
    renderLauncher({ withBackendProvider: true });

    // Act
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-repo-monitor",
      ),
    );

    // Assert
    const modal = await screen.findByTestId("mcp-install-modal");
    expect(modal).toHaveAttribute("data-marketplace-id", "github");
    expect(
      within(modal).queryByTestId("mcp-install-tab-native"),
    ).not.toBeInTheDocument();
    expect(
      within(modal).queryByTestId("mcp-native-panel"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("built-in-integration-choice-modal"),
    ).not.toBeInTheDocument();
  });

  it("launches nothing when the setup choice is dismissed", async () => {
    // Arrange
    await activateCloudBackend({ providersConfigured: ["github"] });
    renderLauncher({ withBackendProvider: true });
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-issue-to-pr",
      ),
    );

    // Act
    fireEvent.click(
      await screen.findByTestId("built-in-integration-choice-modal-close"),
    );

    // Assert
    expect(
      screen.queryByTestId("built-in-integration-choice-modal"),
    ).not.toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("sets up an issue-to-PR template directly when the instance has no built-in integration for it", async () => {
    // Arrange
    await activateCloudBackend();
    renderLauncher({ withBackendProvider: true });

    // Act
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-issue-to-pr",
      ),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-issue-to-pr",
      ),
    );
    expect(
      screen.queryByTestId("built-in-integration-choice-modal"),
    ).not.toBeInTheDocument();
  });

  it("sets up an issue-to-PR template directly when the instance only defines the git provider itself", async () => {
    // Arrange
    await activateCloudBackend({
      deploymentMode: "self_hosted",
      oauthV2LoginEnabled: true,
      gitProviders: [githubGitProvider],
    });
    renderLauncher({ withBackendProvider: true });

    // Act
    fireEvent.click(
      await screen.findByTestId(
        "recommended-automation-card-github-issue-to-pr",
      ),
    );

    // Assert
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-issue-to-pr",
      ),
    );
    expect(
      screen.queryByTestId("built-in-integration-choice-modal"),
    ).not.toBeInTheDocument();
  });

  it("shows a natively connected integration as connected on its card", () => {
    // Arrange & Act
    render(
      <RecommendedAutomationsSection
        backendKind="cloud"
        installedServers={[]}
        getNativeIntegration={(id) =>
          id === "github" ? { provider: "github", isConnected: true } : null
        }
        onSelect={vi.fn()}
      />,
    );

    // Assert
    const pills = screen.getByTestId(
      "recommended-automation-pills-github-repo-monitor-wrap",
    );
    expect(pills).toHaveTextContent("RECOMMENDED_AUTOMATIONS$CONNECTED");
    expect(pills).not.toHaveTextContent(
      "RECOMMENDED_AUTOMATIONS$MISSING_CONNECT",
    );
  });

  it("renders the compact rail instead of the catalog section", async () => {
    // Earlier cases call `vi.unstubAllGlobals()`, which also removes the
    // setup file's ResizeObserver stub the rail's fade tracking needs.
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}

        unobserve() {}

        disconnect() {}
      },
    );
    vi.spyOn(AutomationService, "checkHealth").mockResolvedValue({
      status: "ok",
    });
    vi.spyOn(AutomationService, "getAutomations").mockResolvedValue({
      automations: [
        {
          id: "installed-1",
          name: "GitHub code review",
          trigger: { type: "cron", schedule: "0 9 * * *" },
          enabled: true,
          prompt: "Review PRs",
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        },
      ],
      total: 1,
    });

    renderLauncher({ variant: "rail" });

    expect(
      await screen.findByTestId("recommended-automations-rail"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("recommended-automations-section"),
    ).not.toBeInTheDocument();
    // Installed automations load only after the health check succeeds.
    await waitFor(() => {
      expect(
        screen.getByTestId(
          "recommended-automation-rail-card-slack-standup-digest",
        ),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId(
          "recommended-automation-rail-card-github-pr-reviewer",
        ),
      ).not.toBeInTheDocument();
    });
  });

  it("launches the recommendation after the missing MCP is installed", async () => {
    const createSpy = vi
      .spyOn(SettingsService, "createMcpServer")
      .mockResolvedValue(true);

    renderLauncher();

    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );
    fireEvent.click(screen.getByTestId("responder-deployment-continue-local"));
    await screen.findByTestId("mcp-install-modal");

    fireEvent.change(screen.getByTestId("mcp-install-field-api_key"), {
      target: { value: "github-token" },
    });
    fireEvent.click(screen.getByTestId("mcp-install-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/new/github-repo-monitor",
      ),
    );
  });

  it("opens the OpenHands Cloud integrations page without launching when the cloud option is chosen", () => {
    const openSpy = vi.spyOn(window, "open").mockReturnValue(null);

    renderLauncher();

    fireEvent.click(
      screen.getByTestId("recommended-automation-card-github-repo-monitor"),
    );
    fireEvent.click(
      screen.getByTestId("responder-deployment-open-openhands-cloud"),
    );

    expect(openSpy).toHaveBeenCalledWith(
      "https://app.all-hands.dev/settings/integrations",
      "_blank",
      "noopener,noreferrer",
    );
    expect(mockCreateConversationMutate).not.toHaveBeenCalled();
    expect(mockCreateSecret).not.toHaveBeenCalled();

    openSpy.mockRestore();
  });

  it("does not show the deployment choice modal for non-responder automations", () => {
    renderLauncher();

    fireEvent.click(
      screen.getByTestId("recommended-automation-card-linear-triage-assistant"),
    );

    expect(
      screen.queryByTestId("responder-deployment-modal"),
    ).not.toBeInTheDocument();
    expect(mockCreateSecret).not.toHaveBeenCalled();
  });
});
