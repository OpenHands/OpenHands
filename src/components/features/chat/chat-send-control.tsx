import React from "react";
import { useTranslation } from "react-i18next";
import { ChevronUp, ListEnd } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { ContextMenu } from "#/ui/context-menu";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { useMessageQueueAvailable } from "#/hooks/use-message-queue-available";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { submitQueued } from "#/stores/message-delivery-store";
import { ContextMenuListItem } from "../context-menu/context-menu-list-item";
import { ToolsContextMenuIconText } from "../controls/tools-context-menu-icon-text";
import { ChatSendButton, type ChatSendButtonProps } from "./chat-send-button";

/**
 * Send, plus "Send when it finishes" (also Alt+Enter) while the agent works:
 * Canvas holds that message and sends it once the agent's turn is over.
 * Plain Send steers: the agent reads the message after its current step. ACP
 * agents cannot take a message mid-turn, so for them plain Send stops the
 * agent. To stop and send, use Stop, then Send.
 */
export function ChatSendControl(props: ChatSendButtonProps) {
  const { handleSubmit, disabled } = props;
  const { t } = useTranslation("openhands");
  const available = useMessageQueueAvailable();
  const { data: conversation } = useActiveConversation();
  const isAcp = conversation?.agent_kind === "acp";
  const [isOpen, setIsOpen] = React.useState(false);
  const triggerRef = React.useRef<HTMLButtonElement>(null);
  const close = () => setIsOpen(false);
  const menuRef = useClickOutsideElement<HTMLUListElement>(close, triggerRef);
  useCloseOnEscape(isOpen, close, triggerRef);

  React.useEffect(() => {
    if (!available) setIsOpen(false);
  }, [available]);

  if (!available) return <ChatSendButton {...props} />;

  const sendWhenFinished = () => {
    close();
    submitQueued(handleSubmit);
  };

  return (
    <div className="relative flex items-center gap-0.5">
      <ChatSendButton
        {...props}
        label={
          isAcp ? t(I18nKey.CHAT_INTERFACE$ACP_SEND_INTERRUPTS) : undefined
        }
      />
      <button
        ref={triggerRef}
        type="button"
        data-testid="send-options-button"
        aria-label={t(I18nKey.CHAT_INTERFACE$SEND_OPTIONS)}
        title={t(I18nKey.CHAT_INTERFACE$SEND_OPTIONS)}
        aria-haspopup="menu"
        aria-expanded={isOpen}
        disabled={disabled}
        onClick={() => setIsOpen((open) => !open)}
        className={cn(
          "flex h-7 w-4 items-center justify-center rounded-full text-muted",
          "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60",
          disabled
            ? "cursor-not-allowed opacity-50"
            : "cursor-pointer hover:text-content",
        )}
      >
        <ChevronUp className="size-3.5" aria-hidden />
      </button>
      {isOpen && (
        <ContextMenu
          ref={menuRef}
          testId="send-options-menu"
          position="top"
          alignment="right"
          className="mb-2 min-w-64"
        >
          <ContextMenuListItem
            testId="send-when-finished"
            onClick={sendWhenFinished}
          >
            <ToolsContextMenuIconText
              icon={<ListEnd className="size-3.5" aria-hidden />}
              text={
                <>
                  {t(I18nKey.CHAT_INTERFACE$SEND_WHEN_FINISHED)}
                  <kbd className="ml-3 font-sans text-2xs text-muted">
                    {t(I18nKey.CHAT_INTERFACE$SEND_WHEN_FINISHED_SHORTCUT)}
                  </kbd>
                </>
              }
            />
          </ContextMenuListItem>
        </ContextMenu>
      )}
    </div>
  );
}
