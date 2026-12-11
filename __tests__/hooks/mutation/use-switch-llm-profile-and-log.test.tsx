import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";

// The wrapper is a thin positional adapter over the base mutation; the inline
// message, metadata persist, and error reporting all live in the mutation
// itself (see use-switch-llm-profile.test.tsx) so they survive the switcher
// menu unmounting on select.
const switchMutateMock = vi.fn();
vi.mock("#/hooks/mutation/use-switch-llm-profile", () => ({
  useSwitchLlmProfile: () => ({ mutate: switchMutateMock, isPending: false }),
}));

import { useSwitchLlmProfileAndLog } from "#/hooks/mutation/use-switch-llm-profile-and-log";

describe("useSwitchLlmProfileAndLog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("passes runtime context through for conversation-scoped profiles", () => {
    const runtime = {
      conversationUrl: "https://runtime.example/api/conversations/conv-1",
      sessionApiKey: "runtime-key",
    };
    const { result } = renderHook(() => useSwitchLlmProfileAndLog());

    result.current.switchAndLog("conv-1", "glm-5.2", runtime);

    expect(switchMutateMock).toHaveBeenCalledWith({
      conversationId: "conv-1",
      profileName: "glm-5.2",
      runtime,
    });
  });
});
