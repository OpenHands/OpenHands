import { describe, expect, it, vi } from "vitest";
import { screen, waitFor } from "@testing-library/react";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { usePinnedConversationsStore } from "#/stores/pinned-conversations-store";
import {
  createMockConversation,
  renderConversationPanel,
  setupConversationPanelTest,
} from "./conversation-panel-test-utils";

const { translate } = vi.hoisted(() => ({ translate: (key: string) => key }));
vi.mock("react-i18next", async (importOriginal) => ({
  ...(await importOriginal<typeof import("react-i18next")>()),
  useTranslation: () => ({
    t: translate,
    i18n: { language: "en", exists: () => false },
  }),
}));

describe("ConversationPanel legacy pin pruning", () => {
  setupConversationPanelTest();

  it("keeps a later-page legacy pin loaded while more pages remain", async () => {
    // Arrange — page 1 still has a successor, and the pinned conversation is
    // not on page 1 at all.
    vi.mocked(
      AgentServerConversationService.searchConversations,
    ).mockResolvedValue({
      items: [createMockConversation({ id: "1", title: "Conversation 1" })],
      next_page_id: "page-2",
    });
    usePinnedConversationsStore
      .getState()
      .pinConversation("default-local", "later-pinned");

    // Act
    renderConversationPanel();
    await screen.findByText("Conversation 1");
    await waitFor(() =>
      expect(
        usePinnedConversationsStore.getState().pinsByBackendId["default-local"],
      ).toHaveLength(1),
    );

    // Assert — the pin must not be pruned while pages are still unloaded,
    // even after the per-mount migration pass has settled.
    expect(
      usePinnedConversationsStore.getState().pinsByBackendId["default-local"],
    ).toEqual(["later-pinned"]);
  });
});
