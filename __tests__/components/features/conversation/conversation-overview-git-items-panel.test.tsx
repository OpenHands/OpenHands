import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import {
  GitProviderItemsService,
  type GitProviderItem,
} from "#/api/git-provider-items-service";
import ProjectsService from "#/api/projects-service/projects-service.api";
import { ConversationOverviewGitItemsPanel } from "#/components/features/conversation/conversation-overview-git-items-panel";
import { ProjectPanelPullRequests } from "#/components/features/projects/project-panel/project-panel-prs";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { I18nKey } from "#/i18n/declaration";
import { server } from "#/mocks/node";
import { createAgentServerQueryClient } from "#/query-client-config";
import type { Provider } from "#/types/settings";
import * as ToastHandlers from "#/utils/custom-toast-handlers";
import { BOARD, PROJECT_ID, RETRY, member } from "../projects/project-fixtures";

const primaryRepository = vi.hoisted(() => ({
  current: {
    repository: "openhands/agent-canvas",
    provider: "github" as Provider,
  },
}));

vi.mock("#/hooks/use-conversation-primary-repository", () => ({
  useConversationPrimaryRepository: () => ({
    ...primaryRepository.current,
    branch: "main",
    isConnected: true,
  }),
}));

const PR_STATUS_ROUTE =
  "*/api/git/repositories/:owner/:repo/pull-requests/:number";

const localBackend: Backend = {
  id: "local-pr-status",
  name: "Local",
  host: "http://127.0.0.1:18000",
  apiKey: "fixture-session-key",
  kind: "local",
};

const cloudBackend: Backend = {
  id: "cloud-pr-status",
  name: "OpenHands Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "cloud-key",
  kind: "cloud",
};

function gitItem(number: number, title: string): GitProviderItem {
  return {
    id: 1000 + number,
    number,
    title,
    url: `https://github.com/openhands/agent-canvas/pull/${number}`,
    authorLogin: "octocat",
    updatedAt: "2026-11-12T10:00:00Z",
  };
}

function prStatusBody(
  number: number,
  fields: { state: string; draft?: boolean; checks: string },
) {
  return {
    git_provider: "github",
    repository: "openhands/agent-canvas",
    number,
    state: fields.state,
    draft: fields.draft ?? false,
    title: `PR ${number}`,
    url: `https://github.com/openhands/agent-canvas/pull/${number}`,
    head_sha: "3f2a9c1",
    checks: fields.checks,
  };
}

type StatusResponder = (number: number) => Response | Promise<Response>;

function serveStatuses(respond: StatusResponder) {
  const requests: Request[] = [];
  server.use(
    http.get(PR_STATUS_ROUTE, ({ request, params }) => {
      requests.push(request);
      return respond(Number(params.number));
    }),
  );
  return requests;
}

function renderPanel(
  kind: "pull_requests" | "issues" = "pull_requests",
  besidePanel?: React.ReactNode,
) {
  const client = createAgentServerQueryClient();
  render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <ConversationOverviewGitItemsPanel kind={kind} />
        {besidePanel}
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
  return { client };
}

function rowLink(number: number) {
  return screen.getByTestId(
    `conversation-overview-pull_requests-item-${number}`,
  );
}

describe("ConversationOverviewGitItemsPanel pull request status", () => {
  let toast: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    __resetActiveStoreForTests();
    setRegisteredBackends([localBackend, cloudBackend]);
    setActiveSelection({ backendId: localBackend.id });
    primaryRepository.current = {
      repository: "openhands/agent-canvas",
      provider: "github",
    };
    vi.spyOn(GitProviderItemsService, "listIssues").mockResolvedValue([]);
    toast = vi.spyOn(ToastHandlers, "displayErrorToast");
  });

  afterEach(() => {
    vi.restoreAllMocks();
    __resetActiveStoreForTests();
  });

  it("shows each GitHub pull request's state and CI result in its link", async () => {
    // Arrange
    const cases: Array<{
      number: number;
      title: string;
      status: Parameters<typeof prStatusBody>[1];
      stateLabel: I18nKey;
      checksLabel: I18nKey;
    }> = [
      {
        number: 11,
        title: "Open with passing CI",
        status: { state: "open", checks: "success" },
        stateLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_OPEN,
        checksLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_SUCCESS,
      },
      {
        number: 12,
        title: "Draft with running CI",
        status: { state: "open", draft: true, checks: "pending" },
        stateLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_DRAFT,
        checksLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_PENDING,
      },
      {
        number: 13,
        title: "Merged",
        status: { state: "merged", checks: "success" },
        stateLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_MERGED,
        checksLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_SUCCESS,
      },
      {
        number: 14,
        title: "Closed with failing CI",
        status: { state: "closed", checks: "failure" },
        stateLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_CLOSED,
        checksLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_FAILURE,
      },
      {
        number: 15,
        title: "Open without checks",
        status: { state: "open", checks: "none" },
        stateLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_OPEN,
        checksLabel: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_NONE,
      },
    ];
    vi.spyOn(GitProviderItemsService, "listPullRequests").mockResolvedValue(
      cases.map(({ number, title }) => gitItem(number, title)),
    );
    const requests = serveStatuses((number) =>
      HttpResponse.json(
        prStatusBody(
          number,
          cases.find((entry) => entry.number === number)!.status,
        ),
      ),
    );

    // Act
    renderPanel();

    // Assert
    for (const { number, title, stateLabel, checksLabel } of cases) {
      await waitFor(() =>
        expect(rowLink(number)).toHaveAccessibleName(
          `#${number}${title}${stateLabel}${checksLabel}`,
        ),
      );
      expect(rowLink(number)).toHaveAttribute(
        "href",
        `https://github.com/openhands/agent-canvas/pull/${number}`,
      );
    }
    expect(requests).toHaveLength(cases.length);
    for (const request of requests) {
      const url = new URL(request.url);
      expect(url.origin).toBe(localBackend.host);
      expect(url.searchParams.get("provider")).toBe("github");
      expect(request.headers.get("X-Session-API-Key")).toBe(
        localBackend.apiKey,
      );
    }
    expect(new URL(requests[0].url).pathname).toBe(
      "/api/git/repositories/openhands/agent-canvas/pull-requests/11",
    );
    expect(toast).not.toHaveBeenCalled();
  });

  it.each([
    [
      "the backend has no GitHub token (409 missing_provider_token)",
      () =>
        HttpResponse.json(
          {
            detail: {
              code: "missing_provider_token",
              message: "No github token is configured",
            },
          },
          { status: 409 },
        ),
    ],
    [
      "the backend predates the route (404)",
      () => HttpResponse.json({ detail: "Not Found" }, { status: 404 }),
    ],
    [
      "GitHub rate-limits the backend (429)",
      () =>
        HttpResponse.json(
          { detail: "GitHub API rate limit exceeded" },
          { status: 429, headers: { "Retry-After": "60" } },
        ),
    ],
    [
      "GitHub rejects or fails the request (502)",
      () => HttpResponse.json({ detail: "GitHub API error" }, { status: 502 }),
    ],
    [
      "GitHub times out (504)",
      () =>
        HttpResponse.json({ detail: "GitHub API timed out" }, { status: 504 }),
    ],
    [
      "the server reports a state this Canvas cannot label",
      (number: number) =>
        HttpResponse.json({
          ...prStatusBody(number, { state: "open", checks: "success" }),
          state: "locked",
        }),
    ],
    [
      "the server answers with something that is not a status",
      () => HttpResponse.json({ detail: "unexpected" }),
    ],
  ])(
    "keeps the plain link when %s, without affecting other rows",
    async (_case, unavailable) => {
      // Arrange
      vi.spyOn(GitProviderItemsService, "listPullRequests").mockResolvedValue([
        gitItem(21, "Status unavailable"),
        gitItem(22, "Status available"),
      ]);
      const requests = serveStatuses((number) =>
        number === 21
          ? unavailable(number)
          : HttpResponse.json(
              prStatusBody(number, { state: "open", checks: "success" }),
            ),
      );

      // Act
      const { client } = renderPanel();

      // Assert
      await waitFor(() =>
        expect(
          within(rowLink(22)).getByText(
            I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_OPEN,
          ),
        ).toBeInTheDocument(),
      );
      await waitFor(() => expect(client.isFetching()).toBe(0));
      expect(rowLink(21)).toHaveAccessibleName("#21Status unavailable");
      expect(rowLink(21)).toHaveAttribute(
        "href",
        "https://github.com/openhands/agent-canvas/pull/21",
      );
      expect(
        screen.queryByTestId("conversation-overview-pull_requests-error"),
      ).not.toBeInTheDocument();
      // A failed read is not retried on the spot; the shared refresher
      // reads it again later.
      expect(
        requests.filter((request) => request.url.includes("/21?")),
      ).toHaveLength(1);
      expect(toast).not.toHaveBeenCalled();
    },
  );

  it("shows the link while the status loads and adds the status when it arrives", async () => {
    // Arrange
    vi.spyOn(GitProviderItemsService, "listPullRequests").mockResolvedValue([
      gitItem(31, "Slow status"),
    ]);
    let release: () => void = () => {};
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    serveStatuses(async (number) => {
      await released;
      return HttpResponse.json(
        prStatusBody(number, { state: "merged", checks: "success" }),
      );
    });

    // Act
    renderPanel();

    // Assert
    expect(
      await screen.findByTestId("conversation-overview-pull_requests-item-31"),
    ).toHaveAccessibleName("#31Slow status");
    release();
    expect(
      await within(rowLink(31)).findByText(
        I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_MERGED,
      ),
    ).toBeInTheDocument();
  });

  it("reads a pull request once when a project lists it too", async () => {
    // Arrange: a project conversation opened the pull request the row shows.
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockResolvedValue([
      { key: "projects", label: "Projects", description: "", enabled: true },
    ] as Awaited<
      ReturnType<typeof experimentalFeaturesService.listExperimentalFeatures>
    >);
    vi.spyOn(ProjectsService, "listConversations").mockResolvedValue({
      ...BOARD,
      conversations: [
        member(RETRY, "Fix login retry", {
          pull_requests: [
            { owner: "openhands", repo: "agent-canvas", number: 91 },
          ],
        }),
      ],
    });
    vi.spyOn(GitProviderItemsService, "listPullRequests").mockResolvedValue([
      gitItem(91, "Shared with the project"),
    ]);
    const requests = serveStatuses((number) =>
      HttpResponse.json(
        prStatusBody(number, { state: "merged", checks: "success" }),
      ),
    );

    // Act
    const { client } = renderPanel(
      "pull_requests",
      <ProjectPanelPullRequests projectId={PROJECT_ID} />,
    );

    // Assert
    const row = await screen.findByTestId(
      "conversation-overview-pull_requests-item-91",
    );
    expect(
      await within(row).findByText(
        I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_MERGED,
      ),
    ).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.getByTestId("project-panel-pr")).toHaveAttribute(
        "data-state",
        "merged",
      ),
    );
    await waitFor(() => expect(client.isFetching()).toBe(0));
    expect(requests).toHaveLength(1);
  });

  it.each([
    [
      "GitLab merge requests",
      "pull_requests",
      "gitlab",
      "openhands/agent-canvas",
      "local",
    ],
    ["GitHub issues", "issues", "github", "openhands/agent-canvas", "local"],
    [
      "a Cloud backend",
      "pull_requests",
      "github",
      "openhands/agent-canvas",
      "cloud",
    ],
    [
      "a repository that is not owner/repo",
      "pull_requests",
      "github",
      "openhands/agent-canvas/extra",
      "local",
    ],
  ] as const)(
    "requests no status for %s",
    async (_case, kind, provider, repository, backendKind) => {
      // Arrange
      primaryRepository.current = { repository, provider };
      setActiveSelection({
        backendId: backendKind === "cloud" ? cloudBackend.id : localBackend.id,
      });
      const item = gitItem(41, "Unchanged row");
      vi.spyOn(GitProviderItemsService, "listPullRequests").mockResolvedValue([
        item,
      ]);
      vi.spyOn(GitProviderItemsService, "listIssues").mockResolvedValue([item]);
      const requests = serveStatuses((number) =>
        HttpResponse.json(
          prStatusBody(number, { state: "open", checks: "success" }),
        ),
      );

      // Act
      const { client } = renderPanel(kind);

      // Assert
      const link = await screen.findByTestId(
        `conversation-overview-${kind}-item-41`,
      );
      await waitFor(() => expect(client.isFetching()).toBe(0));
      expect(link).toHaveAccessibleName("#41Unchanged row");
      expect(link).toHaveAttribute("href", item.url);
      expect(requests).toHaveLength(0);
    },
  );
});
