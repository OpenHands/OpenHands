import React from "react";
import { useTranslation } from "react-i18next";
import { MessageEvent } from "#/types/agent-server/core";
import { ChatMessage } from "../../../features/chat/chat-message";
import {
  MessageReactions,
  useMessageReactions,
} from "../../../features/chat/message-reactions";
import {
  MessageEditedMark,
  useMessageEdit,
} from "../../../features/chat/message-edits";
import { ImageCarousel } from "../../../features/images/image-carousel";
import { parseMessageFromEvent } from "../event-content-helpers/parse-message-from-event";
import { CriticResultDisplay } from "./critic-result-display";
import { CollapsibleThinking } from "./collapsible-thinking";
import {
  getReasoningContent,
  splitInlineThink,
} from "../event-thought-helpers";
import RepoForkedIcon from "#/icons/repo-forked.svg?react";
import { I18nKey } from "#/i18n/declaration";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  forkConversationMutationKey,
  useForkConversation,
} from "#/hooks/mutation/use-fork-conversation";
import ConversationService from "#/api/conversation-service/conversation-service.api";
import { projectIdKey } from "#/api/projects-service/projects-service.api";
import { parseProjectMessageHeader } from "#/utils/project-message-header";
import { ProjectMessageHeaderLine } from "../../../features/chat/project-message-header-line";
import { useProjectsEnabled } from "#/hooks/query/use-projects";
import { useUserConversation } from "#/hooks/query/use-user-conversation";
import { useAllHandsAuthor } from "#/components/features/all-hands/all-hands-authors-context";
import { AllHandsAuthor } from "#/components/features/all-hands/all-hands-author";
import { useIsMutating } from "@tanstack/react-query";

interface UserAssistantEventMessageProps {
  event: MessageEvent;
  suppressReasoning?: boolean;
  isLastMessage: boolean;
  isFromPlanningAgent: boolean;
}

function UserAssistantEventMessageComponent({
  event,
  suppressReasoning = false,
  isFromPlanningAgent,
}: UserAssistantEventMessageProps) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useOptionalConversationId();
  const isCloud = useActiveBackend().backend.kind === "cloud";
  const { mutate: forkConversation } = useForkConversation(
    conversationId ?? "",
  );
  // `useIsMutating` reads the cache entry, so it still reports a fork started
  // before this row was virtualized out and back — unlike the row's own
  // `isPending`, which belongs to a fresh observer and reads `false` on remount.
  // The key is scoped to this conversation: an unscoped match would let a fork
  // of another conversation block this one's `Branch` action. Without a
  // conversation there is no Branch action, and an empty id would make every
  // id-less view share the key `["fork-conversation", ""]`, so match nothing
  // instead of reading that shared key.
  const isForking =
    useIsMutating(
      conversationId
        ? { mutationKey: forkConversationMutationKey(conversationId) }
        : { predicate: () => false },
    ) > 0;
  // Blocks a same-tick double-click, before `isForking` flips.
  const forkInFlightRef = React.useRef(false);

  const reactionAuthor = event.source === "user" ? "user" : "agent";
  const reactions = useMessageReactions(
    event.source === "user" || event.source === "agent" ? event.id : undefined,
    reactionAuthor,
    { isFromPlanningAgent },
  );

  // The agent may have edited its message since (`edit_message`); the
  // latest edit's text replaces the text it first wrote.
  const editedText = useMessageEdit(
    event.source === "agent" ? event.id : undefined,
  );
  const parsed = editedText ?? parseMessageFromEvent(event);
  // Route an inline <think> block (e.g. from a streamed reply) to the thinking
  // section so reloaded conversations match the live rendering.
  const { reasoning: inlineThink, message } =
    event.source === "agent"
      ? splitInlineThink(parsed)
      : { reasoning: "", message: parsed };
  // A message another project conversation sent opens with the Agent
  // Server's header for the agent; show a compact line in its place.
  const projectsEnabled = useProjectsEnabled();
  // The conversation's own query, not useActiveConversation: that hook also
  // writes the shared current-conversation singleton the Branch title reads.
  const { data: conversation } = useUserConversation(conversationId ?? null);
  const inProject = projectsEnabled && !!conversation?.tags?.project;
  const projectHeader =
    projectsEnabled && event.source === "user"
      ? parseProjectMessageHeader(
          message,
          (event as { sender?: unknown }).sender,
        )
      : null;
  const displayMessage = projectHeader ? projectHeader.body : message;
  // Who sent it, in a conversation org members follow up on (All Hands Mode).
  const allHandsAuthor = useAllHandsAuthor(
    event.source === "user" ? event.id : undefined,
  );
  // The finished message replaces its streaming slot outright, so reasoning the
  // model streamed must render from the message itself or it vanishes on
  // finalize (and never shows after a reload).
  const reasoning = [
    event.source === "agent" ? getReasoningContent(event.llm_message) : "",
    inlineThink,
  ]
    .filter(Boolean)
    .join("\n\n");

  const imageUrls: string[] = [];
  if (Array.isArray(event.llm_message.content)) {
    event.llm_message.content.forEach((content) => {
      if (content.type === "image") {
        imageUrls.push(...content.image_urls);
      }
    });
  }

  // "Branch from here": a user message is "edit message" (excludes the message,
  // restores its text to the composer); an assistant message branches
  // inclusively. Local agent-server only, inside a conversation, and not in a
  // project's conversation: the fork would leave the project but keep the
  // coordinator's or worker's prompt and project tools.
  const canBranch = !isCloud && !!conversationId && !inProject;
  const handleBranch = () => {
    if (!conversationId || isForking || forkInFlightRef.current) return;
    forkInFlightRef.current = true;

    // Distinct title so the fork doesn't read identically to its source.
    // getCurrentConversation() is a shared singleton — match the id in case it
    // still holds the previously-viewed conversation. Compare without dashes
    // or case: the stored id is the dashed UUID, while Projects links and
    // conversation mentions route by the plain hex form.
    const source = ConversationService.getCurrentConversation();
    const sourceTitle =
      source && projectIdKey(source.id) === projectIdKey(conversationId)
        ? source.title
        : undefined;
    const branchTitle = sourceTitle ? `${sourceTitle} (branch)` : undefined;

    // Only edit when there's text: an image-only message parses to "", so
    // branch it inclusively rather than dropping the image.
    const isEdit = event.source === "user" && message.length > 0;

    forkConversation(
      {
        eventId: event.id,
        ...(isEdit ? { editText: message } : {}),
        ...(branchTitle ? { title: branchTitle } : {}),
      },
      {
        // Only clears the same-tick guard; navigation, draft restoration and
        // the error toast are handled by the mutation itself so they survive
        // this row being virtualized out mid-flight.
        onSettled: () => {
          forkInFlightRef.current = false;
        },
      },
    );
  };
  const actions = canBranch
    ? [
        {
          icon: <RepoForkedIcon width={15} height={15} aria-hidden />,
          onClick: handleBranch,
          tooltip: t(I18nKey.CHAT_INTERFACE$BRANCH_FROM_HERE),
        },
      ]
    : undefined;

  return (
    <>
      {!suppressReasoning && reasoning && (
        <CollapsibleThinking
          content={reasoning}
          expansionId={`reasoning-${event.id}`}
        />
      )}
      {projectHeader && (
        <div className="flex justify-end px-1">
          <ProjectMessageHeaderLine header={projectHeader} />
        </div>
      )}
      {allHandsAuthor && <AllHandsAuthor author={allHandsAuthor} />}
      <ChatMessage
        type={event.source}
        message={displayMessage}
        isFromPlanningAgent={isFromPlanningAgent}
        actions={actions}
        timestamp={event.timestamp}
      >
        {imageUrls.length > 0 && (
          <ImageCarousel size="small" images={imageUrls} />
        )}
        {editedText !== undefined && <MessageEditedMark />}
        {reactions.visible && <MessageReactions state={reactions} />}
      </ChatMessage>
      {event.source === "agent" && event.critic_result != null && (
        <CriticResultDisplay criticResult={event.critic_result} />
      )}
    </>
  );
}

// Appending at the live tail keeps historical event objects and these scalar
// rendering inputs stable. Context and store subscriptions still propagate,
// while unchanged message wrappers avoid reconciling their large DOM subtrees.
export const UserAssistantEventMessage = React.memo(
  UserAssistantEventMessageComponent,
);
