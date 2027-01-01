import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { HttpError } from "@openhands/typescript-client";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import { experimentalFeaturesQueryKey } from "#/hooks/query/use-experimental-features";
import { useUpdateExperimentalFeature } from "#/hooks/mutation/use-update-experimental-feature";
import { createAgentServerQueryClient } from "#/query-client-config";
import { displayApiErrorToast } from "#/utils/custom-toast-handlers";

const { toastMock } = vi.hoisted(() => ({
  toastMock: Object.assign(vi.fn(), { success: vi.fn() }),
}));
vi.mock("react-hot-toast", () => ({ default: toastMock }));

const backends = vi.hoisted(() => ({
  a: { id: "backend-a", host: "http://a", apiKey: "", kind: "local" },
  b: { id: "backend-b", host: "http://b", apiKey: "", kind: "local" },
}));
const active = vi.hoisted(() => ({ backend: backends.a }));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({ backend: active.backend, orgId: null }),
}));

const messageEdits = (enabled: boolean) => ({
  key: "message_edits",
  label: "Message edits",
  description: "The agent can edit its earlier messages.",
  enabled,
});

type Feature = ReturnType<typeof messageEdits>;

const deferred = <T,>() => {
  let resolve: (value: T) => void = () => {};
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
};

const setup = (
  queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  }),
) => {
  for (const backend of [backends.a, backends.b]) {
    queryClient.setQueryData(experimentalFeaturesQueryKey(backend), [
      messageEdits(false),
    ]);
  }
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  const hook = renderHook(() => useUpdateExperimentalFeature(), { wrapper });
  return { queryClient, ...hook };
};

describe("useUpdateExperimentalFeature", () => {
  afterEach(() => {
    active.backend = backends.a;
    vi.restoreAllMocks();
  });

  it("sends the switch to, and caches it for, the backend it was flipped on", async () => {
    const answer = deferred<Feature>();
    const update = vi
      .spyOn(experimentalFeaturesService, "updateExperimentalFeature")
      .mockReturnValue(answer.promise);
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockImplementation(async (backend) => [
      messageEdits(backend.id === "backend-a"),
    ]);
    const { queryClient, result, rerender } = setup();

    act(() => {
      result.current.mutate({ key: "message_edits", enabled: true });
    });
    // The user switches to backend B before A answers.
    active.backend = backends.b;
    rerender();
    await act(async () => {
      answer.resolve(messageEdits(true));
    });

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(update).toHaveBeenCalledWith(
      expect.objectContaining({ backend: backends.a, enabled: true }),
      expect.anything(),
    );
    expect(
      queryClient.getQueryData(experimentalFeaturesQueryKey(backends.a)),
    ).toEqual([messageEdits(true)]);
    expect(
      queryClient.getQueryData(experimentalFeaturesQueryKey(backends.b)),
    ).toEqual([messageEdits(false)]);
  });

  it("does not let an older read undo the switch", async () => {
    const staleRead = deferred<Feature[]>();
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockReturnValueOnce(staleRead.promise);
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockResolvedValue([messageEdits(true)]);
    vi.spyOn(
      experimentalFeaturesService,
      "updateExperimentalFeature",
    ).mockResolvedValue(messageEdits(true));
    const { queryClient, result } = setup();
    const key = experimentalFeaturesQueryKey(backends.a);
    // A read that started before the switch and answers after it.
    void queryClient
      .fetchQuery({
        queryKey: key,
        queryFn: () =>
          experimentalFeaturesService.listExperimentalFeatures(
            backends.a as never,
          ),
      })
      .catch(() => {});

    await act(async () => {
      result.current.mutate({ key: "message_edits", enabled: true });
    });
    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    await act(async () => {
      staleRead.resolve([messageEdits(false)]);
    });

    await waitFor(() =>
      expect(queryClient.getQueryData(key)).toEqual([messageEdits(true)]),
    );
  });

  it("shows one error toast when the switch fails", async () => {
    vi.spyOn(
      experimentalFeaturesService,
      "updateExperimentalFeature",
    ).mockRejectedValue(new HttpError(500, "Internal Server Error"));
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockResolvedValue([reactions(false)]);
    toastMock.mockClear();
    // The app's query client, so its global mutation error toast is in play.
    const { result } = setup(createAgentServerQueryClient());

    act(() => {
      result.current.mutate(
        { key: "conversation_reactions", enabled: true },
        // As the Features page reports a failed switch.
        { onError: (error) => displayApiErrorToast(error, "update failed") },
      );
    });

    await waitFor(() => expect(result.current.isError).toBe(true));
    expect(toastMock).toHaveBeenCalledTimes(1);
  });
});
