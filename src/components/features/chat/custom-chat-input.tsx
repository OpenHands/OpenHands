import React, { useEffect, useRef } from "react";
import { useTranslation } from "react-i18next";
import { useChatInputLogic } from "#/hooks/chat/use-chat-input-logic";
import { useFileHandling } from "#/hooks/chat/use-file-handling";
import { useGripResize } from "#/hooks/chat/use-grip-resize";
import { useChatInputEvents } from "#/hooks/chat/use-chat-input-events";
import { useChatSubmission } from "#/hooks/chat/use-chat-submission";
import { useSlashCommand } from "#/hooks/chat/use-slash-command";
import { useConversationMentionPicker } from "#/hooks/chat/use-conversation-mention-picker";
import { ChatInputGrip } from "./components/chat-input-grip";
import { ChatInputContainer } from "./components/chat-input-container";
import { HiddenFileInput } from "./components/hidden-file-input";
import { useConversationStore } from "#/stores/conversation-store";
import { useComposerSuggestionStore } from "#/stores/composer-suggestion-store";
import { I18nKey } from "#/i18n/declaration";
import { HELPER_MARK } from "#/components/features/intelligent-ui/helper-mark";
import { focusContentEditableAtEnd } from "./utils/chat-input.utils";
import { cn } from "#/utils/utils";
import type { ChatPlusMenuAction } from "./chat-add-file-button";

export interface CustomChatInputProps {
  disabled?: boolean;
  isNewConversationPending?: boolean;
  hasStartedConversation?: boolean;
  showButton?: boolean;
  showModelSelector?: boolean;
  /** Overrides the input's default placeholder text. */
  placeholder?: string;
  /**
   * Whether this composer saves and restores a draft. Defaults to true; turn
   * it off for composers that must not share the Home draft.
   */
  persistDraft?: boolean;
  onSubmit: (message: string) => void;
  onFocus?: () => void;
  onBlur?: () => void;
  onFilesPaste?: (
    files: File[],
    options?: import("#/hooks/chat/use-chat-attachment-upload").ChatAttachmentUploadOptions,
  ) => void;
  className?: React.HTMLAttributes<HTMLDivElement>["className"];
  buttonClassName?: React.HTMLAttributes<HTMLButtonElement>["className"];
  /** Extra actions for the composer's + menu. */
  plusMenuActions?: ChatPlusMenuAction[];
}

export function CustomChatInput({
  disabled = false,
  isNewConversationPending = false,
  hasStartedConversation,
  showButton = true,
  showModelSelector = true,
  placeholder,
  persistDraft = true,
  onSubmit,
  onFocus,
  onBlur,
  onFilesPaste,
  className = "",
  buttonClassName = "",
  plusMenuActions,
}: CustomChatInputProps) {
  const { t } = useTranslation("openhands");
  const [canSubmit, setCanSubmit] = React.useState(false);
  // The helper model's suggested next message (Intelligent interface): shown
  // as ghost text while the input is empty, taken into the input with Tab.
  const suggestion = useComposerSuggestionStore((s) => s.suggestion);
  const {
    conversationMode,
    submittedMessage,
    clearAllFiles,
    setShouldHideSuggestions,
    setSubmittedMessage,
    images,
    files,
  } = useConversationStore();
  const ghost = disabled || conversationMode === "plan" ? null : suggestion;

  // Note: we intentionally do NOT disable the input when the conversation is
  // in an ERROR/STUCK execution state. Users should be able to send a follow-up
  // message to recover the conversation; the message will be delivered
  // immediately via the WebSocket if connected, or queued via REST otherwise.
  const isDisabled = disabled;

  // Always call the latest `onSubmit` without making the effect re-run when
  // its identity changes. `onSubmit` (typically `handleSendMessage`) is a
  // fresh function on every parent render, and the parent re-renders
  // whenever the pending-message queue updates synchronously inside
  // `onSubmit` itself. Listing it in the dep array caused the effect to
  // fire twice — once for the original submit and again from the
  // mid-submit re-render, before `setSubmittedMessage(null)` was applied —
  // producing a duplicate "Sending…" bubble.
  const onSubmitRef = useRef(onSubmit);
  useEffect(() => {
    onSubmitRef.current = onSubmit;
  }, [onSubmit]);

  // Listen to submittedMessage state changes
  useEffect(() => {
    if (!submittedMessage || disabled) {
      return;
    }
    onSubmitRef.current(submittedMessage);
    setSubmittedMessage(null);
  }, [submittedMessage, disabled, setSubmittedMessage]);

  // Custom hooks
  const { chatInputRef, messageToSend, checkIsContentEmpty, saveDraft } =
    useChatInputLogic({ persistDraft });

  const syncCanSubmit = React.useCallback(() => {
    const text = chatInputRef.current?.innerText ?? "";
    const hasAttachments = images.length > 0 || files.length > 0;
    setCanSubmit(text.trim().length > 0 || hasAttachments);
  }, [chatInputRef, images, files]);

  const {
    fileInputRef,
    chatContainerRef,
    isDragOver,
    handleFileIconClick,
    handleFileInputChange,
    handleDragOver,
    handleDragLeave,
    handleDrop,
  } = useFileHandling(onFilesPaste);

  const {
    canResize,
    smartResize,
    handleGripMouseDown,
    handleGripTouchStart,
    increaseHeightForEmptyContent,
    resetManualResize,
  } = useGripResize(
    chatInputRef as React.RefObject<HTMLDivElement | null>,
    messageToSend,
  );

  const { handleSubmit } = useChatSubmission(
    chatInputRef as React.RefObject<HTMLDivElement | null>,
    fileInputRef as React.RefObject<HTMLInputElement | null>,
    smartResize,
    onSubmit,
    resetManualResize,
  );
  const handleSubmitAndSync = React.useCallback(() => {
    handleSubmit();
    syncCanSubmit();
  }, [handleSubmit, syncCanSubmit]);

  const { handleInput, handlePaste, handleKeyDown, handleBlur, handleFocus } =
    useChatInputEvents(
      chatInputRef as React.RefObject<HTMLDivElement | null>,
      smartResize,
      increaseHeightForEmptyContent,
      checkIsContentEmpty,
      onFocus,
      onBlur,
    );

  const {
    isMenuOpen: isSlashMenuOpen,
    filteredItems: slashItems,
    selectedIndex: slashSelectedIndex,
    updateSlashMenu,
    selectItem: selectSlashItem,
    handleSlashKeyDown,
    closeMenu: closeSlashMenu,
  } = useSlashCommand(chatInputRef as React.RefObject<HTMLDivElement | null>);

  const {
    isMenuOpen: isMentionMenuOpen,
    items: mentionItems,
    selectedIndex: mentionSelectedIndex,
    updateMentionMenu,
    selectItem: selectMentionItem,
    handleMentionKeyDown,
    closeMenu: closeMentionMenu,
  } = useConversationMentionPicker(
    chatInputRef as React.RefObject<HTMLDivElement | null>,
  );

  // Tab on an empty input writes the suggestion in, the same way typing
  // would (resize, draft, send button), with the caret at its end. Empty
  // means no text and nothing but text or a stray <br> inside, so Tab never
  // overwrites other nodes.
  const takeSuggestion = (e: React.KeyboardEvent, text: string): boolean => {
    const element = chatInputRef.current;
    if (
      e.key !== "Tab" ||
      e.shiftKey ||
      e.altKey ||
      e.ctrlKey ||
      e.metaKey ||
      !element ||
      !checkIsContentEmpty() ||
      !Array.from(element.childNodes).every(
        (node) => node.nodeType === Node.TEXT_NODE || node.nodeName === "BR",
      )
    ) {
      return false;
    }
    e.preventDefault();
    element.textContent = text;
    element.dispatchEvent(new InputEvent("input", { bubbles: true }));
    focusContentEditableAtEnd(element);
    return true;
  };

  // Cleanup: reset suggestions visibility when component unmounts
  useEffect(
    () => () => {
      setShouldHideSuggestions(false);
      clearAllFiles();
    },
    [setShouldHideSuggestions, clearAllFiles],
  );
  useEffect(() => {
    syncCanSubmit();
  }, [syncCanSubmit, images.length, files.length]);
  return (
    <div className={cn("w-full", className)}>
      {/* Hidden file input */}
      <HiddenFileInput
        fileInputRef={fileInputRef}
        onChange={handleFileInputChange}
      />

      {/* Container with grip */}
      <div className="relative w-full">
        <ChatInputGrip
          canResize={canResize}
          handleGripMouseDown={handleGripMouseDown}
          handleGripTouchStart={handleGripTouchStart}
        />

        <ChatInputContainer
          chatContainerRef={chatContainerRef}
          isDragOver={isDragOver}
          disabled={isDisabled}
          canSubmit={canSubmit}
          hasStartedConversation={hasStartedConversation}
          isNewConversationPending={isNewConversationPending}
          showButton={showButton}
          showModelSelector={showModelSelector}
          buttonClassName={buttonClassName}
          chatInputRef={chatInputRef}
          placeholder={ghost ? `${HELPER_MARK} ${ghost}` : placeholder}
          tabHint={ghost ? t(I18nKey.INTELLIGENT_UI$TAB_TO_USE) : undefined}
          handleFileIconClick={handleFileIconClick}
          handleSubmit={handleSubmitAndSync}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onInput={() => {
            handleInput();
            updateSlashMenu();
            updateMentionMenu();
            saveDraft();
            syncCanSubmit();
          }}
          onPaste={handlePaste}
          onKeyDown={(e) => {
            if (ghost && takeSuggestion(e, ghost)) return;
            if (handleSlashKeyDown(e)) return;
            if (handleMentionKeyDown(e)) return;
            handleKeyDown(e, isDisabled, handleSubmitAndSync);
          }}
          onFocus={handleFocus}
          onBlur={() => {
            handleBlur();
            closeSlashMenu();
            closeMentionMenu();
            syncCanSubmit();
          }}
          isSlashMenuOpen={isSlashMenuOpen}
          slashItems={slashItems}
          slashSelectedIndex={slashSelectedIndex}
          onSlashSelect={selectSlashItem}
          isMentionMenuOpen={isMentionMenuOpen}
          mentionItems={mentionItems}
          mentionSelectedIndex={mentionSelectedIndex}
          onMentionSelect={selectMentionItem}
          plusMenuActions={plusMenuActions}
        />
      </div>
    </div>
  );
}
