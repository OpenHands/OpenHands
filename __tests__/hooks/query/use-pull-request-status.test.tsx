import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import {
  __resetActiveStoreForTests,
  NO_BACKEND,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import * as pullRequests from "#/api/git-service/pull-request-status.api";
import type { ProjectPullRequest } from "#/api/projects-service/projects-service.api";
import {
  PULL_REQUEST_STATUS_FRESH_MS,
  usePullRequestStatuses,
} from "#/hooks/query/use-pull-request-status";
import { server } from "#/mocks/node";
import { USER_IDLE_AFTER_MS } from "#/utils/user-activity";

const LOCAL_BACKEND: Backend = {
  id: "test-backend",
  name: "Local",
  host: "http://127.0.0.1:18000",
  apiKey: "fixture-session-key",
  kind: "local",
};

const activeBackend = vi.hoisted(() => ({
  current: { id: "test-backend", kind: "local" } as Pick<
    Backend,
    "id" | "kind"
  >,
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({ backend: activeBackend.current }),
}));

const PR = { owner: "acme", repo: "app", number: 7, url: "u" };

function setVisibility(state: DocumentVisibilityState) {
  Object.defineProperty(document, "visibilityState", {
    configurable: true,
    get: () => state,
  });
  document.dispatchEvent(new Event("visibilitychange"));
}

/** Two places on screen showing the same pull request. */
function renderTwoSurfaces() {
  const client = new QueryClient();
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
  const first = renderHook(() => usePullRequestStatuses([PR]), { wrapper });
  const second = renderHook(() => usePullRequestStatuses([PR]), { wrapper });
  return () => {
    first.unmount();
    second.unmount();
  };
}

describe("usePullRequestStatuses", () => {
  let fetchStatus: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    activeBackend.current = LOCAL_BACKEND;
    vi.useFakeTimers({ shouldAdvanceTime: true });
    setVisibility("visible");
    fetchStatus = vi
      .spyOn(pullRequests, "getPullRequestStatus")
      .mockResolvedValue({
        state: "open",
        draft: false,
        checks: "success",
      } as pullRequests.PullRequestStatus);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("reads a pull request once for every surface, then again only when stale", async () => {
    const unmount = renderTwoSurfaces();
    await waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));

    await act(() =>
      vi.advanceTimersByTimeAsync(PULL_REQUEST_STATUS_FRESH_MS / 2),
    );
    window.dispatchEvent(new Event("pointerdown"));
    await act(() =>
      vi.advanceTimersByTimeAsync(PULL_REQUEST_STATUS_FRESH_MS / 2 + 60_000),
    );
    window.dispatchEvent(new Event("pointerdown"));
    await act(() => vi.advanceTimersByTimeAsync(60_000));

    expect(fetchStatus).toHaveBeenCalledTimes(2);
    unmount();
  });

  it("pauses while the tab is hidden and reads stale states when it is shown", async () => {
    const unmount = renderTwoSurfaces();
    await waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));

    setVisibility("hidden");
    await act(() =>
      vi.advanceTimersByTimeAsync(3 * PULL_REQUEST_STATUS_FRESH_MS),
    );
    expect(fetchStatus).toHaveBeenCalledTimes(1);

    await act(async () => setVisibility("visible"));
    await waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(2));
    unmount();
  });

  it("pauses in a visible tab nobody touched, and reads again on return", async () => {
    const unmount = renderTwoSurfaces();
    await waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));

    await act(() => vi.advanceTimersByTimeAsync(USER_IDLE_AFTER_MS + 60_000));
    const readsBeforeIdle = fetchStatus.mock.calls.length;
    await act(() =>
      vi.advanceTimersByTimeAsync(3 * PULL_REQUEST_STATUS_FRESH_MS),
    );
    expect(fetchStatus).toHaveBeenCalledTimes(readsBeforeIdle);

    await act(async () => window.dispatchEvent(new Event("keydown")));
    await waitFor(() =>
      expect(fetchStatus).toHaveBeenCalledTimes(readsBeforeIdle + 1),
    );
    unmount();
  });

  it("keeps a state per backend", async () => {
    // Arrange
    const client = new QueryClient();
    const { rerender, unmount } = renderHook(
      () => usePullRequestStatuses([PR]),
      {
        wrapper: ({ children }: { children: React.ReactNode }) => (
          <QueryClientProvider client={client}>{children}</QueryClientProvider>
        ),
      },
    );
    await waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));

    // Act
    activeBackend.current = { ...LOCAL_BACKEND, id: "another-backend" };
    rerender();

    // Assert
    await waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(2));
    unmount();
  });

  it.each([
    ["a Cloud backend", { id: "cloud-backend", kind: "cloud" } as const],
    ["no backend", NO_BACKEND],
  ])("reads nothing on %s, when shown or refreshed", async (_case, backend) => {
    // Arrange
    activeBackend.current = backend;

    // Act
    const unmount = renderTwoSurfaces();
    await act(() =>
      vi.advanceTimersByTimeAsync(PULL_REQUEST_STATUS_FRESH_MS + 60_000),
    );
    await act(async () => window.dispatchEvent(new Event("pointerdown")));
    await act(() => vi.advanceTimersByTimeAsync(60_000));

    // Assert
    expect(fetchStatus).not.toHaveBeenCalled();
    unmount();
  });
});

describe("usePullRequestStatuses reads from the Agent Server", () => {
  const pullRequest = (number: number): ProjectPullRequest => ({
    owner: "acme",
    repo: "app",
    number,
  });

  /** Answers every state read, and records the pull requests asked for. */
  function serveStatuses(respond: (number: number) => Promise<Response>) {
    const requested: number[] = [];
    server.use(
      http.get(
        "*/api/git/repositories/:owner/:repo/pull-requests/:number",
        ({ params }) => {
          const number = Number(params.number);
          requested.push(number);
          return respond(number);
        },
      ),
    );
    return requested;
  }

  const openStatus = (number: number) =>
    HttpResponse.json({
      repository: "acme/app",
      number,
      title: `PR ${number}`,
      url: `https://github.com/acme/app/pull/${number}`,
      state: "open",
      draft: false,
      checks: "success",
    });

  /** Holds every answer back until `release()`. */
  function gate() {
    let release: () => void = () => {};
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    return { released, release: () => release() };
  }

  function renderSurfaces() {
    const client = new QueryClient();
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
    return (numbers: number[]) =>
      renderHook(() => usePullRequestStatuses(numbers.map(pullRequest)), {
        wrapper,
      });
  }

  beforeEach(() => {
    activeBackend.current = LOCAL_BACKEND;
    __resetActiveStoreForTests();
    setRegisteredBackends([LOCAL_BACKEND]);
    setActiveSelection({ backendId: LOCAL_BACKEND.id });
  });

  afterEach(() => {
    __resetActiveStoreForTests();
  });

  it("reads at most four pull requests at a time, across every surface", async () => {
    // Arrange
    const { released, release } = gate();
    let inFlight = 0;
    let maxInFlight = 0;
    const requested = serveStatuses(async (number) => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await released;
      inFlight -= 1;
      return openStatus(number);
    });
    const renderSurface = renderSurfaces();

    // Act
    const first = renderSurface([1, 2, 3]);
    const second = renderSurface([4, 5, 6]);
    await waitFor(() => expect(requested).toHaveLength(4));
    release();

    // Assert
    await waitFor(() => {
      expect(first.result.current.size).toBe(3);
      expect(second.result.current.size).toBe(3);
    });
    expect(requested).toHaveLength(6);
    expect(maxInFlight).toBe(4);
  });

  it("gives a failed read's turn to the next pull request", async () => {
    // Arrange
    serveStatuses(async (number) =>
      number === 5
        ? openStatus(number)
        : HttpResponse.json({ detail: "GitHub API error" }, { status: 502 }),
    );

    // Act
    const { result } = renderSurfaces()([1, 2, 3, 4, 5]);

    // Assert
    await waitFor(() =>
      expect([...result.current.keys()]).toEqual(["acme/app#5"]),
    );
  });

  it("never sends a read still waiting when its surface goes away", async () => {
    // Arrange
    const { released, release } = gate();
    const requested = serveStatuses(async (number) => {
      if (number !== 7) await released;
      return openStatus(number);
    });
    const renderSurface = renderSurfaces();

    // Act: four reads are sent and two wait when the first surface goes away.
    const first = renderSurface([1, 2, 3, 4, 5, 6]);
    await waitFor(() => expect(requested).toHaveLength(4));
    first.unmount();
    const second = renderSurface([7]);
    release();

    // Assert
    await waitFor(() => expect(second.result.current.size).toBe(1));
    expect([...requested].sort()).toEqual([1, 2, 3, 4, 7]);
  });
});
