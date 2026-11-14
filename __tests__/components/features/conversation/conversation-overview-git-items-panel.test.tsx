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
import {
  GitProviderItemsService,
  type GitProviderItem,
} from "#/api/git-provider-items-service";
import { ConversationOverviewGitItemsPanel } from "#/components/features/conversation/conversation-overview-git-items-panel";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { I18nKey } from "#/i18n/declaration";
import { server } from "#/mocks/node";
import { createAgentServerQueryClient } from "#/query-client-config";
import type { Provider } from "#/types/settings";
import * as ToastHandlers from "#/utils/custom-toast-handlers";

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

function renderPanel(kind: "pull_requests" | "issues" = "pull_requests") {
  const client = createAgentServerQueryClient();
  const { unmount } = render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <ConversationOverviewGitItemsPanel kind={kind} />
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
  return { client, unmount };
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
      // A failed status is not retried, so a rate limit is not re-tripped.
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

  it("keeps at most four status requests in flight for a long list", async () => {
    // Arrange
    const numbers = [51, 52, 53, 54, 55, 56];
    vi.spyOn(GitProviderItemsService, "listPullRequests").mockResolvedValue(
      numbers.map((number) => gitItem(number, `PR ${number}`)),
    );
    let inFlight = 0;
    let maxInFlight = 0;
    let release: () => void = () => {};
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    const requests = serveStatuses(async (number) => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await released;
      inFlight -= 1;
      return HttpResponse.json(
        prStatusBody(number, { state: "open", checks: "success" }),
      );
    });

    // Act
    renderPanel();
    await waitFor(() => expect(requests).toHaveLength(4));
    release();

    // Assert
    for (const number of numbers) {
      expect(
        await within(rowLink(number)).findByText(
          I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_OPEN,
        ),
      ).toBeInTheDocument();
    }
    expect(requests).toHaveLength(numbers.length);
    expect(maxInFlight).toBe(4);
  });

  it("frees a request slot when a status request fails", async () => {
    // Arrange
    vi.spyOn(GitProviderItemsService, "listPullRequests").mockResolvedValue(
      [81, 82, 83, 84, 85].map((number) => gitItem(number, `PR ${number}`)),
    );
    serveStatuses((number) =>
      number === 85
        ? HttpResponse.json(
            prStatusBody(number, { state: "merged", checks: "success" }),
          )
        : HttpResponse.json({ detail: "GitHub API error" }, { status: 502 }),
    );

    // Act
    renderPanel();

    // Assert
    const row = await screen.findByTestId(
      "conversation-overview-pull_requests-item-85",
    );
    expect(
      await within(row).findByText(
        I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_MERGED,
      ),
    ).toBeInTheDocument();
  });

  it("drops queued status requests when the drawer closes, so the next drawer is served first", async () => {
    // Arrange
    const listPullRequests = vi
      .spyOn(GitProviderItemsService, "listPullRequests")
      .mockResolvedValue(
        [61, 62, 63, 64, 65, 66].map((number) =>
          gitItem(number, `PR ${number}`),
        ),
      );
    let release: () => void = () => {};
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    const requests = serveStatuses(async (number) => {
      if (number !== 71) await released;
      return HttpResponse.json(
        prStatusBody(number, { state: "open", checks: "success" }),
      );
    });
    const requestedNumbers = () =>
      requests.map((request) =>
        Number(new URL(request.url).pathname.split("/").pop()),
      );

    // Act: close the drawer while four requests are in flight and two queue,
    // then open another drawer.
    const { unmount } = renderPanel();
    await waitFor(() => expect(requests).toHaveLength(4));
    unmount();
    listPullRequests.mockResolvedValue([gitItem(71, "Next drawer")]);
    renderPanel();
    await screen.findByTestId("conversation-overview-pull_requests-item-71");
    release();

    // Assert
    expect(
      await within(rowLink(71)).findByText(
        I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_OPEN,
      ),
    ).toBeInTheDocument();
    // 65 and 66 were still queued when the drawer closed: never sent.
    expect([...requestedNumbers()].sort()).toEqual([61, 62, 63, 64, 71]);
  });

  it.each([
    ["GitLab merge requests", "pull_requests", "gitlab", "local"],
    ["GitHub issues", "issues", "github", "local"],
    ["a Cloud backend", "pull_requests", "github", "cloud"],
  ] as const)(
    "requests no status for %s",
    async (_case, kind, provider, backendKind) => {
      // Arrange
      primaryRepository.current = {
        repository: "openhands/agent-canvas",
        provider,
      };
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
