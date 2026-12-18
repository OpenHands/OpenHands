import { useSharedConversations } from "#/hooks/query/use-shared-conversations";
import {
  ConversationLayoutsMenu,
  type ConversationLayoutsMenuProps,
} from "./conversation-layouts-menu";
import {
  collectAutomationNameFacets,
  collectTagFacets,
} from "./conversation-panel-list-helpers";

type SharedConversationLayoutsMenuProps = Pick<
  ConversationLayoutsMenuProps,
  "menuOpen" | "setMenuOpen" | "menuRef" | "backendKind"
>;

/**
 * The View menu while the shared list shows: it offers that list's facets,
 * and no "Delete all", because the conversations belong to other members.
 * Mounted only then, so the listing is never requested for the private list.
 */
export function SharedConversationLayoutsMenu({
  menuOpen,
  setMenuOpen,
  menuRef,
  backendKind,
}: SharedConversationLayoutsMenuProps) {
  const { data: conversations = [] } = useSharedConversations();

  return (
    <ConversationLayoutsMenu
      menuOpen={menuOpen}
      setMenuOpen={setMenuOpen}
      menuRef={menuRef}
      backendKind={backendKind}
      tagFacets={collectTagFacets(conversations)}
      automationNameFacets={collectAutomationNameFacets(conversations)}
      totalConversationsCount={conversations.length}
    />
  );
}
