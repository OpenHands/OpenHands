import React from "react";
import { useIsMutating } from "@tanstack/react-query";
import ConversationService from "#/api/conversation-service/conversation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useProjectsEnabled } from "#/hooks/query/use-projects";
import { useUserConversation } from "#/hooks/query/use-user-conversation";
import {
  forkConversationMutationKey,
  useForkConversation,
} from "#/hooks/mutation/use-fork-conversation";

interface BranchRequest {
  /** The message the branch ends with; omitted for the latest message. */
  eventId?: string;
  /** Edit a user message: branch before it and restore this text. */
  editText?: string;
  /** Composer text to carry into the branch. */
  draftText?: string | null;
}

/**
 * Branching for one conversation, shared by every place that offers it (the
 * plus menu, the branch pick mode and Edit on a user message).
 *
 * `canBranch` holds the one rule for where branching is offered: a local
 * agent-server conversation that is not in a project (a branch would leave the
 * project but keep the coordinator's or worker's prompt and project tools).
 * `isBranching` reads the mutation cache, so it survives a virtualized message
 * row unmounting mid-flight; the in-flight ref blocks a same-tick double click
 * before `isBranching` flips.
 */
export const useBranchConversation = (
  conversationId: string | null | undefined,
) => {
  const isCloud = useActiveBackend().backend.kind === "cloud";
  const projectsEnabled = useProjectsEnabled();
  // The conversation's own query, not useActiveConversation: that hook also
  // writes the shared current-conversation singleton the branch title reads.
  const { data: conversation } = useUserConversation(conversationId ?? null);
  const inProject = projectsEnabled && !!conversation?.tags?.project;
  const { mutate } = useForkConversation(conversationId ?? "");
  // Without a conversation there is nothing to branch, and an empty id would
  // make every id-less view share the key `["fork-conversation", ""]`.
  const isBranching =
    useIsMutating(
      conversationId
        ? { mutationKey: forkConversationMutationKey(conversationId) }
        : { predicate: () => false },
    ) > 0;
  const inFlightRef = React.useRef(false);

  const canBranch = !isCloud && !!conversationId && !inProject;

  const branch = React.useCallback(
    ({ eventId, editText, draftText }: BranchRequest) => {
      if (!conversationId || isBranching || inFlightRef.current) return;
      inFlightRef.current = true;

      // Distinct title so the branch doesn't read identically to its source.
      // getCurrentConversation() is a shared singleton, so match the id in case
      // it still holds the previously viewed conversation.
      const source = ConversationService.getCurrentConversation();
      const sourceTitle =
        source?.id === conversationId ? source.title : undefined;
      const title = sourceTitle ? `${sourceTitle} (branch)` : undefined;

      mutate(
        {
          ...(eventId ? { eventId } : {}),
          ...(editText ? { editText } : {}),
          ...(draftText ? { draftText } : {}),
          ...(title ? { title } : {}),
        },
        {
          // Only clears the same-tick guard; navigation, draft restoration and
          // the error toast belong to the mutation itself so they survive the
          // caller unmounting.
          onSettled: () => {
            inFlightRef.current = false;
          },
        },
      );
    },
    [conversationId, isBranching, mutate],
  );

  return { canBranch, isBranching, branch };
};
