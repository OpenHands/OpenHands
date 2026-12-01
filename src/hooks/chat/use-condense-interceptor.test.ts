import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { I18nKey } from "#/i18n/declaration";
import { AgentState } from "#/types/agent-state";
import { useCondenseInterceptor } from "./use-condense-interceptor";

const CONV = "conv-1";
const RUNTIME_URL = "https://runtime.example.com";
const displayErrorToast = vi.fn();
const displaySuccessToast = vi.fn();
let agentState: AgentState;

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({
    data: { id: CONV, conversation_url: RUNTIME_URL, session_api_key: null },
  }),
}));
vi.mock("#/hooks/use-agent-state", () => ({
  useAgentState: () => ({ curAgentState: agentState }),
}));
vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: (...args: unknown[]) => displayErrorToast(...args),
  displaySuccessToast: (...args: unknown[]) => displaySuccessToast(...args),
}));

const setup = (conversationId: string | null) => {
  const onSubmit = vi.fn();
  const client = new QueryClient();
  const { result } = renderHook(
    () => useCondenseInterceptor(conversationId, onSubmit),
    {
      wrapper: ({ children }: { children: ReactNode }) =>
        createElement(QueryClientProvider, { client }, children),
    },
  );
  return { intercept: result.current, onSubmit };
};

describe("useCondenseInterceptor", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.spyOn(
      AgentServerConversationService,
      "condenseConversation",
    ).mockResolvedValue(undefined);
    agentState = AgentState.FINISHED;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("passes a non-condense message straight through to onSubmit", () => {
    const { intercept, onSubmit } = setup(CONV);
    intercept("hello there");
    expect(onSubmit).toHaveBeenCalledWith("hello there");
    expect(
      AgentServerConversationService.condenseConversation,
    ).not.toHaveBeenCalled();
  });

  it("requests compaction on the active runtime and reports that it has started", async () => {
    const { intercept, onSubmit } = setup(CONV);

    act(() => intercept("/condense"));

    expect(onSubmit).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(displaySuccessToast).toHaveBeenCalledExactlyOnceWith(
        I18nKey.CONVERSATION$COMPACT_CONTEXT_STARTED,
      ),
    );
    expect(
      AgentServerConversationService.condenseConversation,
    ).toHaveBeenCalledExactlyOnceWith(CONV, RUNTIME_URL, null);
    expect(displayErrorToast).not.toHaveBeenCalled();
  });

  it("consumes the command without requesting compaction while the agent is busy", () => {
    agentState = AgentState.RUNNING;
    const { intercept, onSubmit } = setup(CONV);

    intercept("/condense");

    expect(onSubmit).not.toHaveBeenCalled();
    expect(
      AgentServerConversationService.condenseConversation,
    ).not.toHaveBeenCalled();
    expect(displayErrorToast).toHaveBeenCalledWith(
      I18nKey.CONVERSATION$COMPACT_CONTEXT_FAILED,
    );
  });

  it("passes through (no call, no toast) when there is no conversation", () => {
    const { intercept, onSubmit } = setup(null);
    intercept("/condense");
    expect(onSubmit).toHaveBeenCalledWith("/condense");
    expect(
      AgentServerConversationService.condenseConversation,
    ).not.toHaveBeenCalled();
    expect(displayErrorToast).not.toHaveBeenCalled();
    expect(displaySuccessToast).not.toHaveBeenCalled();
  });
});
