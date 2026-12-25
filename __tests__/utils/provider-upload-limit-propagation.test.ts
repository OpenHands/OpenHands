/**
 * The provider has to survive the two indirections the comment on PR #19787
 * claims are wired: the queued pending-task attachments and the
 * `useCurrentUploadLimits` hook the composer/launcher read.
 *
 * Both were unverified by tests, so a future refactor could drop the provider
 * and silently fall everyone back to the 3MB default without failing a suite.
 */
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  setPendingTaskAttachments,
  usePendingTaskAttachmentsStore,
} from "#/stores/pending-task-attachments-store";
import { flushPendingTaskAttachments } from "#/utils/flush-pending-task-attachments";
import { renderHook } from "@testing-library/react";
import { useCurrentUploadLimits } from "#/hooks/query/use-current-upload-limits";
import { getProviderImageLimitMb } from "#/utils/provider-upload-limits";

const sendMessageWithAttachments = vi.fn();
const conversationState: { data: { llm_model?: string } | undefined } = {
  data: undefined,
};
const settingsState: {
  data:
    | { llm_model?: string; agent_settings?: Record<string, unknown> }
    | undefined;
} = {
  data: undefined,
};

vi.mock("#/utils/send-message-with-attachments", () => ({
  sendMessageWithAttachments: (...args: unknown[]) =>
    sendMessageWithAttachments(...args),
}));

vi.mock("#/i18n", () => ({
  default: { getFixedT: () => (key: string) => key },
  OPENHANDS_I18N_NAMESPACE: "openhands",
  waitForI18n: vi.fn().mockResolvedValue(undefined),
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => conversationState,
}));

vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => settingsState,
}));

describe("the provider survives to the send path", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    usePendingTaskAttachmentsStore.setState({ byTaskId: {} });
    conversationState.data = undefined;
    settingsState.data = undefined;
    sendMessageWithAttachments.mockResolvedValue({
      text: "hello",
      content: "hello",
      imageUrls: [],
      fileUrls: [],
      timestamp: "2020-01-01T00:00:00.000Z",
    });
  });

  it("forwards the queued provider when flushing pending attachments", async () => {
    setPendingTaskAttachments("task-1", {
      content: "hello",
      images: [new File(["x"], "shot.png", { type: "image/png" })],
      files: [],
      imagesMarkedUploadAsFile: [],
      provider: "anthropic",
    });

    await flushPendingTaskAttachments("task-1", "conversation-uuid");

    expect(sendMessageWithAttachments).toHaveBeenCalledWith(
      expect.objectContaining({ provider: "anthropic" }),
    );
  });

  it("forwards null when the queued task carries no provider", async () => {
    setPendingTaskAttachments("task-2", {
      content: "hello",
      images: [],
      files: [],
      imagesMarkedUploadAsFile: [],
    });

    await flushPendingTaskAttachments("task-2", "conversation-uuid");

    expect(sendMessageWithAttachments).toHaveBeenCalledWith(
      expect.objectContaining({ provider: null }),
    );
  });

  it("resolves the conversation's provider from its prefixed model", () => {
    conversationState.data = { llm_model: "anthropic/claude-sonnet-4-5" };

    const { result } = renderHook(() => useCurrentUploadLimits());

    expect(result.current.provider).toBe("anthropic");
    expect(result.current.imageLimitMb).toBe(
      getProviderImageLimitMb("anthropic"),
    );
  });

  it("falls back to the default for a bare model id", () => {
    conversationState.data = { llm_model: "gpt-4o" };

    const { result } = renderHook(() => useCurrentUploadLimits());

    expect(result.current.provider).toBeNull();
    expect(result.current.imageLimitMb).toBe(3);
  });

  it("resolves a bare subscription model to its vendor", () => {
    // Subscription profiles persist bare model ids, so the auth type and vendor
    // name the provider. The bare id alone would otherwise fall back to 3MB.
    conversationState.data = { llm_model: "gpt-5.6-sol" };
    settingsState.data = {
      llm_model: "gpt-5.6-sol",
      agent_settings: {
        llm: { model: "gpt-5.6-sol", auth_type: "subscription" },
      },
    };

    const { result } = renderHook(() => useCurrentUploadLimits());

    expect(result.current.provider).toBe("openai");
    expect(result.current.imageLimitMb).toBe(getProviderImageLimitMb("openai"));
  });

  it("prefers the conversation model over the global setting", () => {
    conversationState.data = { llm_model: "gemini/gemini-2.5-pro" };
    settingsState.data = { llm_model: "openai/gpt-4o" };

    const { result } = renderHook(() => useCurrentUploadLimits());

    expect(result.current.provider).toBe("gemini");
    expect(result.current.imageLimitMb).toBe(getProviderImageLimitMb("gemini"));
  });

  it("uses the global setting when no conversation is active", () => {
    settingsState.data = { llm_model: "vertex_ai/gemini-2.5-pro" };

    const { result } = renderHook(() => useCurrentUploadLimits());

    expect(result.current.provider).toBe("vertex_ai");
    expect(result.current.imageLimitMb).toBe(
      getProviderImageLimitMb("vertex_ai"),
    );
  });

  it("falls back to the default when there is no model at all", () => {
    const { result } = renderHook(() => useCurrentUploadLimits());

    expect(result.current.provider).toBeNull();
    expect(result.current.imageLimitMb).toBe(3);
  });
});
