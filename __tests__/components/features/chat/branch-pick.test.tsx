import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useMutation } from "@tanstack/react-query";
import React from "react";
import { renderWithProviders } from "test-utils";
import { BranchPickBar } from "#/components/features/chat/branch-pick";
import { BranchOriginLine } from "#/components/features/chat/branch-origin-line";
import { useBranchPickStore } from "#/stores/branch-pick-store";
import { forkConversationMutationKey } from "#/hooks/mutation/use-fork-conversation";
import { I18nKey } from "#/i18n/declaration";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { getActiveBackend } from "#/api/backend-registry/active-store";

const { navigateMock } = vi.hoisted(() => ({ navigateMock: vi.fn() }));

vi.mock("#/context/navigation-context", async (importActual) => ({
  ...(await importActual<object>()),
  useNavigation: () => ({
    navigate: navigateMock,
    currentPath: "/",
    getCurrentPath: undefined,
  }),
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => getActiveBackend(),
}));

const CONVERSATION_ID = "conv-1";

describe("BranchPickBar", () => {
  beforeEach(() => {
    useBranchPickStore.getState().stopPicking();
  });

  it("shows nothing when no branch is being picked or made", () => {
    renderWithProviders(<BranchPickBar conversationId={CONVERSATION_ID} />);

    expect(screen.queryByTestId("branch-pick-bar")).toBeNull();
  });

  it("ends the pick on Cancel", async () => {
    useBranchPickStore.getState().startPicking(CONVERSATION_ID);
    const user = userEvent.setup();
    renderWithProviders(<BranchPickBar conversationId={CONVERSATION_ID} />);

    expect(
      screen.getByText(I18nKey.CONVERSATION$BRANCH_PICK_PROMPT),
    ).toBeInTheDocument();
    await user.click(screen.getByTestId("branch-pick-cancel"));

    expect(useBranchPickStore.getState().pickingConversationId).toBeNull();
    expect(screen.queryByTestId("branch-pick-bar")).toBeNull();
  });

  it("ends the pick on Escape", async () => {
    useBranchPickStore.getState().startPicking(CONVERSATION_ID);
    const user = userEvent.setup();
    renderWithProviders(<BranchPickBar conversationId={CONVERSATION_ID} />);

    await user.keyboard("{Escape}");

    expect(useBranchPickStore.getState().pickingConversationId).toBeNull();
  });

  it("ends the pick when the conversation is left", () => {
    useBranchPickStore.getState().startPicking(CONVERSATION_ID);
    const { unmount } = renderWithProviders(
      <BranchPickBar conversationId={CONVERSATION_ID} />,
    );

    unmount();

    expect(useBranchPickStore.getState().pickingConversationId).toBeNull();
  });

  it("says a branch is being made while this conversation's fork is in flight", async () => {
    function PendingFork() {
      const { mutate } = useMutation<void, Error, void>({
        mutationKey: forkConversationMutationKey(CONVERSATION_ID),
        mutationFn: () => new Promise<void>(() => {}),
      });
      React.useEffect(() => mutate(), [mutate]);
      return null;
    }

    renderWithProviders(
      <>
        <PendingFork />
        <BranchPickBar conversationId={CONVERSATION_ID} />
      </>,
    );

    await waitFor(() =>
      expect(
        screen.getByText(I18nKey.CONVERSATION$BRANCHING),
      ).toBeInTheDocument(),
    );
  });
});

describe("BranchOriginLine", () => {
  const conversations: Record<string, Partial<AppConversation>> = {
    "fork-1": {
      id: "fork-1",
      title: "Fix login (branch)",
      branched_from_conversation_id: "source-1",
    },
    "source-1": { id: "source-1", title: "Fix login" },
    "plain-1": { id: "plain-1", title: "Plain" },
  };

  beforeEach(() => {
    navigateMock.mockReset();
    vi.spyOn(
      AgentServerConversationService,
      "batchGetAppConversations",
    ).mockImplementation(async (ids: string[]) =>
      ids.map((id) => (conversations[id] ?? null) as AppConversation | null),
    );
  });

  it("links a branch back to the conversation it came from", async () => {
    const user = userEvent.setup();
    renderWithProviders(<BranchOriginLine conversationId="fork-1" />);

    const link = await screen.findByRole("button", { name: "Fix login" });
    await act(() => user.click(link));

    expect(navigateMock).toHaveBeenCalledWith("/conversations/source-1");
  });

  it("shows nothing for a conversation that is not a branch", async () => {
    renderWithProviders(<BranchOriginLine conversationId="plain-1" />);

    await waitFor(() =>
      expect(
        AgentServerConversationService.batchGetAppConversations,
      ).toHaveBeenCalled(),
    );
    expect(screen.queryByTestId("branch-origin-line")).toBeNull();
  });
});
