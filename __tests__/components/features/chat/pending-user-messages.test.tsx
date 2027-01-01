import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  act,
  render,
  screen,
  waitFor,
  fireEvent,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import { PendingUserMessages } from "#/components/features/chat/pending-user-messages";
import { RowExpansionContext } from "#/components/features/chat/row-expansion-context";
import { useOptimisticUserMessageStore } from "#/stores/optimistic-user-message-store";
import { useConversationStore } from "#/stores/conversation-store";

import { I18nKey } from "#/i18n/declaration";

let ACTIVE_CONVO = "conv-active";

const mockSend = vi.fn();
vi.mock("#/hooks/use-send-message", () => ({
  useSendMessage: () => ({ send: mockSend }),
}));

vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => ({ conversationId: ACTIVE_CONVO }),
  useConversationId: () => ({ conversationId: ACTIVE_CONVO }),
}));

describe("PendingUserMessages", () => {
  beforeEach(() => {
    ACTIVE_CONVO = "conv-active";
    mockSend.mockReset();
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useConversationStore.setState({
      messageRestoreIfEmpty: null,
      messageToSend: null,
    });
  });

  afterEach(() => {
    useOptimisticUserMessageStore.getState().clearPendingMessages();
  });

  it("renders nothing when the queue is empty", () => {
    const { container } = render(<PendingUserMessages />);
    expect(container).toBeEmptyDOMElement();
  });

  it("renders each queued message with the sending treatment", () => {
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "first message",
    });
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "second message",
    });

    renderWithProviders(<PendingUserMessages />);

    const messages = screen.getAllByTestId("user-message");
    expect(messages).toHaveLength(2);
    expect(messages[0]).toHaveTextContent("first message");
    expect(messages[1]).toHaveTextContent("second message");
    messages.forEach((message) => {
      expect(message).toHaveAttribute("data-pending-status", "sending");
    });
    expect(screen.getAllByTestId("chat-message-sending")).toHaveLength(2);
  });

  it("explains sandbox resume while a message waits, then restores sending or Retry", () => {
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "continue my work",
    });
    const { rerender } = renderWithProviders(
      <PendingUserMessages
        pendingLabel={I18nKey.CHAT_INTERFACE$RESUMING_SANDBOX}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$RESUMING_SANDBOX,
    );
    rerender(
      <PendingUserMessages pendingLabel={I18nKey.CHAT_INTERFACE$CONNECTING} />,
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$CONNECTING,
    );
    rerender(<PendingUserMessages />);
    expect(screen.getByTestId("chat-message-sending")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$MESSAGE_SENDING,
    );

    act(() =>
      useOptimisticUserMessageStore
        .getState()
        .markPendingMessageError(id, "Resume failed"),
    );
    rerender(
      <PendingUserMessages
        pendingLabel={I18nKey.CHAT_INTERFACE$RESUMING_SANDBOX}
      />,
    );
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.getByTestId("chat-message-retry")).toBeVisible();
    fireEvent.click(screen.getByTestId("chat-message-retry"));
    expect(screen.getByRole("status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$RESUMING_SANDBOX,
    );
    fireEvent.click(screen.getByTestId("chat-message-stop"));
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(useConversationStore.getState().messageRestoreIfEmpty?.text).toBe(
      "continue my work",
    );
  });

  it("retains delivery errors, retry and stop while session progress owns the status", () => {
    const id = useOptimisticUserMessageStore
      .getState()
      .enqueuePendingMessage({
        conversationId: ACTIVE_CONVO,
        text: "Continue safely",
      });
    renderWithProviders(
      <PendingUserMessages
        showPendingStatus={false}
        pendingLabel={I18nKey.CHAT_INTERFACE$CONNECTING}
      />,
    );
    expect(screen.getByTestId("user-message")).toHaveAttribute(
      "data-pending-status",
      "sending",
    );
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    act(() =>
      useOptimisticUserMessageStore
        .getState()
        .markPendingMessageError(id, "Network unavailable"),
    );
    expect(screen.getByTestId("chat-message-retry")).toBeVisible();
    fireEvent.click(screen.getByTestId("chat-message-retry"));
    expect(mockSend).toHaveBeenCalledOnce();
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("chat-message-stop"));
    expect(screen.queryByTestId("user-message")).not.toBeInTheDocument();
    expect(useConversationStore.getState().messageRestoreIfEmpty?.text).toBe(
      "Continue safely",
    );
  });

  it("does not show a sending indicator before startup has delivered the message", () => {
    ACTIVE_CONVO = "task-starting";
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "Read my file",
    });
    renderWithProviders(<PendingUserMessages />);
    expect(screen.getByText("Read my file")).toBeVisible();
    expect(
      screen.queryByTestId("chat-message-sending"),
    ).not.toBeInTheDocument();
  });

  it("ignores pending entries belonging to a different conversation", () => {
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "mine",
    });
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: "other-convo",
      text: "from another conversation",
    });

    renderWithProviders(<PendingUserMessages />);

    const messages = screen.getAllByTestId("user-message");
    expect(messages).toHaveLength(1);
    expect(messages[0]).toHaveTextContent("mine");
    expect(screen.queryByText("from another conversation")).toBeNull();
  });

  it("removes a sending message when stop is clicked", async () => {
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "cancel me",
    });

    renderWithProviders(<PendingUserMessages />);

    const message = screen.getByTestId("user-message");
    fireEvent.mouseEnter(message);
    await waitFor(() => {
      expect(screen.getByTestId("chat-message-stop")).toBeVisible();
    });
    fireEvent.click(screen.getByTestId("chat-message-stop"));

    await waitFor(() => {
      expect(screen.queryByTestId("user-message")).not.toBeInTheDocument();
    });
    expect(
      useOptimisticUserMessageStore.getState().pendingMessages,
    ).toHaveLength(0);
    expect(useConversationStore.getState().messageRestoreIfEmpty).toEqual(
      expect.objectContaining({ text: "cancel me" }),
    );
  });

  it("keeps the stop button out of the bubble layout while sending", () => {
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "hold my spot",
    });

    renderWithProviders(<PendingUserMessages />);

    expect(screen.getByTestId("chat-message-stop")).toHaveClass("opacity-0");
  });

  it("expands only the pending bubble that was clicked", () => {
    // Two pending bubbles share the enclosing session group's row. Without a
    // per-message expansion key they resolve to one `<row>::truncation` entry,
    // so expanding one expands both.
    const long = "Here's a long message. ".repeat(40).trim();
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: long,
    });
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: long,
    });

    renderWithProviders(
      <RowExpansionContext.Provider value="group-session-1">
        <PendingUserMessages />
      </RowExpansionContext.Provider>,
    );

    const bubbles = screen.getAllByTestId("user-message");
    fireEvent.click(within(bubbles[0]).getByTestId("chat-message-expand"));

    expect(
      within(bubbles[0]).queryByTestId("chat-message-expand"),
    ).not.toBeInTheDocument();
    expect(
      within(bubbles[1]).queryByTestId("chat-message-expand"),
    ).toBeInTheDocument();
  });

  it("shows an error state with a retry link when the message is in 'error'", () => {
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "broken message",
    });
    useOptimisticUserMessageStore
      .getState()
      .markPendingMessageError(id, "Server unavailable");

    renderWithProviders(<PendingUserMessages />);

    const message = screen.getByTestId("user-message");
    expect(message).toHaveAttribute("data-pending-status", "error");
    expect(screen.getByTestId("chat-message-error")).toBeInTheDocument();
    expect(screen.getByTestId("chat-message-retry")).toBeInTheDocument();
    expect(screen.getByTestId("chat-message-dismiss")).toBeInTheDocument();
  });

  it("removes a failed message when dismiss is clicked", async () => {
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "dismiss me",
    });
    useOptimisticUserMessageStore
      .getState()
      .markPendingMessageError(id, "Server unavailable");

    renderWithProviders(<PendingUserMessages />);

    const user = userEvent.setup();
    await user.click(screen.getByTestId("chat-message-dismiss"));

    await waitFor(() => {
      expect(screen.queryByTestId("user-message")).not.toBeInTheDocument();
    });
    expect(
      useOptimisticUserMessageStore.getState().pendingMessages,
    ).toHaveLength(0);
  });

  it("re-sends and flips back to 'sending' when retry is clicked", async () => {
    mockSend.mockResolvedValueOnce({ queued: false });
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "retry me",
    });
    useOptimisticUserMessageStore
      .getState()
      .markPendingMessageError(id, "Server unavailable");

    renderWithProviders(<PendingUserMessages />);

    const user = userEvent.setup();
    await user.click(screen.getByTestId("chat-message-retry"));

    expect(mockSend).toHaveBeenCalledTimes(1);
    expect(mockSend).toHaveBeenCalledWith(
      expect.objectContaining({
        action: "message",
        args: expect.objectContaining({ content: "retry me" }),
      }),
    );

    await waitFor(() => {
      const [entry] = useOptimisticUserMessageStore.getState().pendingMessages;
      expect(entry.status).toBe("sending");
      expect(entry.errorMessage).toBeUndefined();
    });
  });

  it("flips back to 'error' if the retry attempt also fails", async () => {
    mockSend.mockRejectedValueOnce(new Error("still broken"));
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "retry me",
    });
    useOptimisticUserMessageStore
      .getState()
      .markPendingMessageError(id, "Server unavailable");

    renderWithProviders(<PendingUserMessages />);

    const user = userEvent.setup();
    await user.click(screen.getByTestId("chat-message-retry"));

    await waitFor(() => {
      const [entry] = useOptimisticUserMessageStore.getState().pendingMessages;
      expect(entry.status).toBe("error");
      expect(entry.errorMessage).toBe("still broken");
    });
  });

  it("renders a dedicated errorLabelKey when provided and clears it on retry", async () => {
    mockSend.mockResolvedValueOnce({ queued: false });
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "resume failed",
    });
    useOptimisticUserMessageStore
      .getState()
      .markPendingMessageError(
        id,
        "Resume rejected",
        I18nKey.CONVERSATION$FAILED_TO_RESUME_SANDBOX,
      );

    renderWithProviders(<PendingUserMessages />);

    const errorAlert = screen.getByTestId("chat-message-error");
    expect(errorAlert).toHaveTextContent(
      I18nKey.CONVERSATION$FAILED_TO_RESUME_SANDBOX,
    );
    expect(errorAlert).not.toHaveTextContent("Resume rejected");
    expect(errorAlert).not.toHaveTextContent(
      I18nKey.CHAT_INTERFACE$MESSAGE_SEND_FAILED,
    );

    const user = userEvent.setup();
    await user.click(screen.getByTestId("chat-message-retry"));

    await waitFor(() => {
      const [entry] = useOptimisticUserMessageStore.getState().pendingMessages;
      expect(entry.status).toBe("sending");
      expect(entry.errorMessage).toBeUndefined();
      expect(entry.errorLabelKey).toBeUndefined();
    });
  });

  it("falls back to the generic send-failed copy when a retry fails via send()", async () => {
    mockSend.mockRejectedValueOnce(new Error("send failed"));
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "retry after resume failure",
    });
    useOptimisticUserMessageStore
      .getState()
      .markPendingMessageError(
        id,
        "Resume rejected",
        I18nKey.CONVERSATION$FAILED_TO_RESUME_SANDBOX,
      );

    renderWithProviders(<PendingUserMessages />);

    const user = userEvent.setup();
    await user.click(screen.getByTestId("chat-message-retry"));

    await waitFor(() => {
      const [entry] = useOptimisticUserMessageStore.getState().pendingMessages;
      expect(entry.status).toBe("error");
      expect(entry.errorMessage).toBe("send failed");
      expect(entry.errorLabelKey).toBeUndefined();
    });

    const errorAlert = screen.getByTestId("chat-message-error");
    expect(errorAlert).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$MESSAGE_SEND_FAILED,
    );
    expect(errorAlert).not.toHaveTextContent("send failed");
    expect(errorAlert).not.toHaveTextContent(
      I18nKey.CONVERSATION$FAILED_TO_RESUME_SANDBOX,
    );
  });

  it("keeps rendering the generic send-failed copy when errorLabelKey is omitted", () => {
    const id = useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: ACTIVE_CONVO,
      text: "generic failure",
    });
    useOptimisticUserMessageStore
      .getState()
      .markPendingMessageError(id, "Server unavailable");

    renderWithProviders(<PendingUserMessages />);

    expect(screen.getByTestId("chat-message-error")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$MESSAGE_SEND_FAILED,
    );
    expect(screen.getByTestId("chat-message-error")).not.toHaveTextContent(
      "Server unavailable",
    );
  });
});
