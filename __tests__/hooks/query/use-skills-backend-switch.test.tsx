import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import React from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import SkillsService from "#/api/skills-service";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { useSkills } from "#/hooks/query/use-skills";
import type { Backend } from "#/api/backend-registry/types";
import type { SkillInfo } from "#/types/settings";

const backendA: Backend = {
  id: "local-a",
  name: "Local A",
  host: "http://localhost:8000",
  apiKey: "session-key",
  kind: "local",
};

const backendB: Backend = {
  id: "local-b",
  name: "Local B",
  host: "http://localhost:8001",
  apiKey: "session-key",
  kind: "local",
};

const skillFromA: SkillInfo = {
  name: "skill-a",
  type: "agentskills",
  source: null,
  content: "# skill-a",
  triggers: [],
};

const skillFromB: SkillInfo = {
  name: "skill-b",
  type: "agentskills",
  source: null,
  content: "# skill-b",
  triggers: [],
};

function makeWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  function Wrapper({ children }: { children: React.ReactNode }) {
    return (
      <QueryClientProvider client={queryClient}>
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    );
  }
  return Wrapper;
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([backendA, backendB]);
});

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("useSkills — active backend", () => {
  it("refetches instead of reusing the previous backend's cached list", async () => {
    // Arrange — backend A is active and its list is cached.
    setActiveSelection({ backendId: backendA.id });
    vi.spyOn(SkillsService, "getSkills").mockResolvedValueOnce([skillFromA]);

    const { result } = renderHook(() => useSkills(), {
      wrapper: makeWrapper(),
    });
    await waitFor(() => expect(result.current.data).toEqual([skillFromA]));

    // Act — switch to backend B, which serves a different list.
    vi.mocked(SkillsService.getSkills).mockResolvedValueOnce([skillFromB]);
    setActiveSelection({ backendId: backendB.id });

    // Assert — the key includes the backend id, so this is a new query: B's
    // list is fetched rather than A's stale cache being served for 10 minutes.
    await waitFor(() => expect(result.current.data).toEqual([skillFromB]));
    expect(SkillsService.getSkills).toHaveBeenCalledTimes(2);
  });
});
