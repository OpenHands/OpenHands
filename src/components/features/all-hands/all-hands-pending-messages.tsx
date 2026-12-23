import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { ChatMessage } from "#/components/features/chat/chat-message";
import { AllHandsAuthor } from "./all-hands-author";

export interface AllHandsPendingMessage {
  id: string;
  author: string;
  text: string;
  failed: boolean;
}

/**
 * The follow-ups members sent that the conversation does not show yet: those
 * waiting for the agent to be free, and those that could not be delivered.
 */
export function AllHandsPendingMessages({
  messages,
}: {
  messages: AllHandsPendingMessage[];
}) {
  const { t } = useTranslation("openhands");
  if (messages.length === 0) return null;

  return (
    <div data-testid="all-hands-pending-messages" className="flex flex-col">
      {messages.map((message) => (
        <div
          key={message.id}
          data-testid="all-hands-pending-message"
          className="flex flex-col"
        >
          <AllHandsAuthor author={message.author} />
          <ChatMessage
            type="user"
            message={message.text}
            pendingStatus={message.failed ? "error" : "sending"}
            pendingLabel={t(I18nKey.ALL_HANDS$QUEUED)}
          />
        </div>
      ))}
    </div>
  );
}
