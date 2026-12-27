import { fireEvent, renderHook, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import EventService from "#/api/event-service/event-service.api";
import {
  SubAgentConfirmationCard,
  usePendingSubAgentConfirmations,
} from "#/components/features/conversation/subagent-confirmation-card";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import { renderWithProviders } from "../../../../test-utils";

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({
    data: {
      id: "test-conversation-id",
      conversation_url: "http://localhost:18000",
      session_api_key: "session-key",
    },
  }),
}));

const requestEvent = {
  id: "evt-request",
  timestamp: "2026-12-27T00:00:00Z",
  source: "environment",
  kind: "SubAgentConfirmationRequest",
  sub_conversation_id: "sub-1",
  task_id: "task_00000001",
  subagent_type: "",
  actions: [
    {
      action_id: "action-1",
      tool_name: "terminal",
      arguments: { command: "rm -rf build/" },
      security_risk: "HIGH",
    },
  ],
} as unknown as OpenHandsEvent;

const resolvedEvent = {
  id: "evt-resolved",
  timestamp: "2026-12-27T00:00:01Z",
  source: "environment",
  kind: "SubAgentConfirmationResolved",
  sub_conversation_id: "sub-1",
  action_ids: ["action-1"],
  outcome: "approved",
} as unknown as OpenHandsEvent;

describe("sub-agent confirmation card", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("keeps only requests without a matching resolved event", () => {
    const { result, rerender } = renderHook(
      ({ events }: { events: OpenHandsEvent[] }) =>
        usePendingSubAgentConfirmations(events),
      { initialProps: { events: [requestEvent] } },
    );
    expect(result.current).toHaveLength(1);
    expect(result.current[0].sub_conversation_id).toBe("sub-1");

    rerender({ events: [requestEvent, resolvedEvent] });
    expect(result.current).toHaveLength(0);
  });

  it("shows the pending sub-agent actions and approves through the typed client", async () => {
    const respond = vi
      .spyOn(EventService, "respondToSubAgentConfirmation")
      .mockResolvedValue({ success: true });
    renderWithProviders(
      <SubAgentConfirmationCard
        request={
          requestEvent as unknown as Parameters<
            typeof SubAgentConfirmationCard
          >[0]["request"]
        }
      />,
    );

    expect(screen.getByTestId("subagent-confirmation-card")).toHaveTextContent(
      "terminal",
    );

    fireEvent.click(screen.getByTestId("action-confirm-button"));
    await waitFor(() =>
      expect(respond).toHaveBeenCalledWith(
        "test-conversation-id",
        "sub-1",
        {
          action_ids: ["action-1"],
          accept: true,
          reason: "User approved the actions",
        },
        "http://localhost:18000",
        "session-key",
      ),
    );
  });

  it("sends a rejection and surfaces an error without hiding the card", async () => {
    const respond = vi
      .spyOn(EventService, "respondToSubAgentConfirmation")
      .mockRejectedValue(new Error("boom"));
    renderWithProviders(
      <SubAgentConfirmationCard
        request={
          requestEvent as unknown as Parameters<
            typeof SubAgentConfirmationCard
          >[0]["request"]
        }
      />,
    );

    fireEvent.click(screen.getByTestId("action-reject-button"));
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("ERROR$GENERIC"),
    );
    expect(respond).toHaveBeenCalledWith(
      "test-conversation-id",
      "sub-1",
      {
        action_ids: ["action-1"],
        accept: false,
        reason: "User rejected the actions",
      },
      "http://localhost:18000",
      "session-key",
    );
  });
});
