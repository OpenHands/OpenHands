import { CornerDownRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { ConversationMention } from "#/components/features/markdown/conversation-mention";
import { useUserConversation } from "#/hooks/query/use-user-conversation";
import type {
  ProjectHeaderKind,
  ProjectMessageHeader,
} from "#/utils/project-message-header";

const LABELS: Record<ProjectHeaderKind, I18nKey> = {
  agent_message: I18nKey.PROJECTS$HEADER_SENT_BY,
  update: I18nKey.PROJECTS$HEADER_UPDATE_FROM,
  reply_to_user: I18nKey.PROJECTS$HEADER_REPLY_IN,
  user_message: I18nKey.PROJECTS$HEADER_USER_IN,
  user_reaction: I18nKey.PROJECTS$HEADER_USER_REACTION,
  paused: I18nKey.PROJECTS$HEADER_PAUSED,
};

/** One compact line in place of the Agent Server's header for the agent. */
export function ProjectMessageHeaderLine({
  header,
}: {
  header: ProjectMessageHeader;
}) {
  const { t } = useTranslation("openhands");
  const { data: conversation } = useUserConversation(header.conversationId);
  const title = conversation?.title || header.conversationId.slice(0, 8);
  return (
    <div
      data-testid="project-message-header"
      data-kind={header.kind}
      className="flex items-center gap-1.5 text-xs text-muted"
    >
      <CornerDownRight size={12} aria-hidden="true" />
      <span>{t(LABELS[header.kind])}</span>
      <ConversationMention id={header.conversationId}>
        {title}
      </ConversationMention>
    </div>
  );
}
