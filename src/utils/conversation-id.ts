/**
 * Conversation ids are UUIDs, and Canvas links to a conversation with or
 * without dashes (project boards and mentions use the dashless form), so the
 * route's id and the loaded conversation's id can differ only in dashes and
 * case.
 */
export function isSameConversationId(
  a: string | null | undefined,
  b: string | null | undefined,
): boolean {
  if (!a || !b) return false;
  return (
    a.replace(/-/g, "").toLowerCase() === b.replace(/-/g, "").toLowerCase()
  );
}

/**
 * The loaded conversation's own id when it is the conversation the route
 * names, else `null`. Callers pass this id, not the route's, to APIs and
 * components that compare it with the loaded conversation.
 */
export function matchingConversationId(
  routeConversationId: string | null | undefined,
  conversation: { id: string } | null | undefined,
): string | null {
  return conversation &&
    isSameConversationId(routeConversationId, conversation.id)
    ? conversation.id
    : null;
}
