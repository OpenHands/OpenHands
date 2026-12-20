import React from "react";

/**
 * Who sent each user message of a conversation that org members follow up on
 * (All Hands Mode): the sending member, or the automation for a message no
 * member sent. Provided only around such a conversation, so every other
 * conversation renders its messages without an author.
 */
export const AllHandsAuthorsContext = React.createContext<
  ((eventId: string) => string) | null
>(null);

/** The author to show above a user message, or null to show none. */
export function useAllHandsAuthor(eventId: string | undefined): string | null {
  const authorOf = React.useContext(AllHandsAuthorsContext);
  return authorOf && eventId ? authorOf(eventId) : null;
}
