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
import { Pencil } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useBranchConversation } from "#/hooks/use-branch-conversation";
import { parseProjectMessageHeader } from "#/utils/project-message-header";
import { ProjectMessageHeaderLine } from "../../../features/chat/project-message-header-line";
import { BranchPickTarget } from "../../../features/chat/branch-pick";
import { useProjectsEnabled } from "#/hooks/query/use-projects";
import {
  useBranchPickStore,
  useIsPickingBranch,
} from "#/stores/branch-pick-store";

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
  const { canBranch, branch } = useBranchConversation(conversationId);
  const isPicking = useIsPickingBranch(conversationId) && canBranch;
  const stopPicking = useBranchPickStore((state) => state.stopPicking);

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
  const projectHeader =
    projectsEnabled && event.source === "user"
      ? parseProjectMessageHeader(
          message,
          (event as { sender?: unknown }).sender,
        )
      : null;
  const displayMessage = projectHeader ? projectHeader.body : message;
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

  // Edit opens a branch that stops just before this message and puts its
  // text back in the composer. Only a user message with text can be edited;
  // branching after any message lives in the plus menu's pick mode.
  const canEdit =
    canBranch && !isPicking && event.source === "user" && message.length > 0;
  const actions = canEdit
    ? [
        {
          icon: <Pencil width={15} height={15} aria-hidden />,
          onClick: () => branch({ eventId: event.id, editText: message }),
          tooltip: t(I18nKey.CHAT_INTERFACE$EDIT_IN_NEW_BRANCH),
        },
      ]
    : undefined;

  const chatMessage = (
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
  );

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
      {isPicking ? (
        <BranchPickTarget
          onPick={() => {
            stopPicking();
            branch({ eventId: event.id });
          }}
          alignEnd={event.source === "user"}
        >
          {chatMessage}
        </BranchPickTarget>
      ) : (
        chatMessage
      )}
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
