import React from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { useConversationStore } from "#/stores/conversation-store";
import { focusContentEditableAtEnd } from "#/components/features/chat/utils/chat-input.utils";
import { cn } from "#/utils/utils";

interface ChatInputFieldProps {
  chatInputRef: React.RefObject<HTMLDivElement | null>;
  disabled?: boolean;
  /**
   * Overrides the default "what to build" placeholder. Surfaces that launch a
   * new conversation (the home splash) ask for an engineering task instead.
   * Plan mode still wins so the plan hint is never hidden.
   */
  placeholder?: string;
  onInput: () => void;
  onPaste: (e: React.ClipboardEvent) => void;
  onKeyDown: (e: React.KeyboardEvent) => void;
  onFocus?: () => void;
  onBlur?: () => void;
  /**
   * Fired when an IME composition session (Chinese/Japanese/Korean preedit)
   * starts. The composer's clear-empty-content guard uses this to skip the
   * wipe while composition is active.
   */
  onCompositionStart?: () => void;
  /**
   * Fired when an IME composition session ends. Resumes the normal
   * clear-empty-content behavior and cleans up the placeholder.
   */
  onCompositionEnd?: () => void;
}

export function ChatInputField({
  chatInputRef,
  disabled = false,
  placeholder,
  onInput,
  onPaste,
  onKeyDown,
  onFocus,
  onBlur,
  onCompositionStart,
  onCompositionEnd,
}: ChatInputFieldProps) {
  const { t } = useTranslation("openhands");

  const conversationMode = useConversationStore(
    (state) => state.conversationMode,
  );

  const isPlanMode = conversationMode === "plan";
  const inputPlaceholder = isPlanMode
    ? t(I18nKey.COMMON$LET_S_WORK_ON_A_PLAN)
    : (placeholder ?? t(I18nKey.SUGGESTIONS$WHAT_TO_BUILD));

  React.useEffect(() => {
    if (!disabled) {
      focusContentEditableAtEnd(chatInputRef.current);
    }
    // Focus on mount only — re-focusing on later `disabled` transitions
    // would steal focus from a user who has clicked elsewhere.
  }, []);

  return (
    <div
      className="box-border content-stretch flex flex-row items-center justify-start min-h-6 p-0 relative shrink-0 flex-1"
      data-name="Text & caret"
    >
      {/* Keep a fixed 16px input size; text-base scales with the host root font size. */}
      {/* eslint-disable-next-line shadcn/no-arbitrary-values */}
      <div className="basis-0 flex flex-col font-normal grow justify-center leading-[0] min-h-px min-w-px overflow-ellipsis overflow-hidden relative shrink-0 text-text-tertiary text-[16px] text-left">
        <div
          ref={chatInputRef}
          className={cn(
            // eslint-disable-next-line shadcn/no-arbitrary-values
            "chat-input bg-transparent text-contrast text-[16px] font-normal leading-5 outline-none resize-none custom-scrollbar min-h-5 max-h-100 [text-overflow:inherit] [text-wrap-mode:inherit] [white-space-collapse:inherit] block whitespace-pre-wrap",
            disabled && "cursor-not-allowed opacity-50",
          )}
          aria-disabled={disabled || undefined}
          aria-label={inputPlaceholder}
          aria-multiline="true"
          contentEditable={!disabled}
          data-placeholder={inputPlaceholder}
          data-testid="chat-input"
          role="textbox"
          tabIndex={disabled ? -1 : 0}
          onInput={onInput}
          onPaste={onPaste}
          onKeyDown={onKeyDown}
          onFocus={onFocus}
          onBlur={onBlur}
          onCompositionStart={onCompositionStart}
          onCompositionEnd={onCompositionEnd}
        />
      </div>
    </div>
  );
}