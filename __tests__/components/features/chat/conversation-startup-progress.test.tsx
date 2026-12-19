import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ConversationStartupProgress } from "#/components/features/chat/conversation-startup-progress";
import { useConversationStore } from "#/stores/conversation-store";

const mockUseSessionActivities = vi.hoisted(() => vi.fn());

vi.mock("#/hooks/use-session-activities", () => ({
  useSessionActivities: mockUseSessionActivities,
}));

vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => ({ conversationId: "conv-1" }),
}));

vi.mock(
  "#/components/conversation-events/chat/event-message-components/event-group",
  () => ({
    EventGroup: ({ children }: { children: React.ReactNode }) => (
      <div data-testid="event-group">{children}</div>
    ),
  }),
);

vi.mock(
  "#/components/conversation-events/chat/event-message-components/session-activity",
  () => ({
    SessionActivityDetails: () => <div data-testid="session-activity" />,
  }),
);

describe("ConversationStartupProgress", () => {
  beforeEach(() => {
    useConversationStore.setState({ fileUploadProgress: {} });
  });

  it("shows the aggregate upload progress while a task session is active", () => {
    mockUseSessionActivities.mockReturnValue({
      key: "session-key",
      sessions: [
        {
          id: "session-1",
          phase: "running",
          open: false,
          activities: [],
        },
      ],
    });
    useConversationStore.setState({
      fileUploadProgress: { "notes.txt": 42, "build.log": 58 },
    });

    render(<ConversationStartupProgress status="READY" />);

    expect(screen.getByTestId("event-group")).toBeInTheDocument();
    const indicator = screen.getByTestId("startup-upload-progress");
    expect(indicator).toBeInTheDocument();
    expect(indicator).toHaveTextContent("50%");
  });

  it("hides the indicator when no upload is in flight", () => {
    mockUseSessionActivities.mockReturnValue({
      key: "session-key",
      sessions: [
        { id: "session-1", phase: "running", open: false, activities: [] },
      ],
    });

    render(<ConversationStartupProgress status="READY" />);

    expect(
      screen.queryByTestId("startup-upload-progress"),
    ).not.toBeInTheDocument();
  });
});
