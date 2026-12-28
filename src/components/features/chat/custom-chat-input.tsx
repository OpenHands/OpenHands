import React, { useEffect, useRef } from "react";
import { useChatInputLogic } from "#/hooks/chat/use-chat-input-logic";
import { useFileHandling } from "#/hooks/chat/use-file-handling";
import { useGripResize } from "#/hooks/chat/use-grip-resize";
import { useChatInputEvents } from "#/hooks/chat/use-chat-input-events";
import { useChatSubmission } from "#/hooks/chat/use-chat-submission";
import { useSlashCommand } from "#/hooks/chat/use-slash-command";
import { usePromptEnhancement } from "#/hooks/chat/use-prompt-enhancement";
import { usePromptEnhancementAvailability } from "#/hooks/query/use-prompt-enhancement-availability";
import { useConversationMentionPicker } from "#/hooks/chat/use-conversation-mention-picker";
import { ChatInputGrip } from "./components/chat-input-grip";
import { ChatInputContainer } from "./components/chat-input-container";
import { HiddenFileInput } from "./components/hidden-file-input";
import { useConversationStore } from "#/stores/conversation-store";
import { cn } from "#/utils/utils";
import { useMessageQueueAvailable } from "#/hooks/use-message-queue-available";
import { submitQueued } from "#/stores/message-delivery-store";
import type { ChatPlusMenuAction } from "./chat-add-file-button";

export interface CustomChatInputProps {
  inputRef?: React.RefObject<HTMLDivElement | null>;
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
  inputRef,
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
  const [canSubmit, setCanSubmit] = React.useState(false);
  const [hasDraftText, setHasDraftText] = React.useState(false);
  const queueAvailable = useMessageQueueAvailable();
  const {
    submittedMessage,
    clearAllFiles,
    setShouldHideSuggestions,
    setSubmittedMessage,
    images,
    files,
  } = useConversationStore();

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
    useChatInputLogic({ persistDraft, inputRef });

  const syncCanSubmit = React.useCallback(() => {
    const text = chatInputRef.current?.innerText ?? "";
    const hasText = text.trim().length > 0;
    const hasAttachments = images.length > 0 || files.length > 0;
    setHasDraftText(hasText);
    setCanSubmit(hasText || hasAttachments);
  }, [chatInputRef, images, files]);

  const promptEnhancementAvailability = usePromptEnhancementAvailability();
  const promptEnhancement = usePromptEnhancement(
    chatInputRef,
    promptEnhancementAvailability,
  );

  // Canvas also writes the field directly, without an input event: a
  // suggestion chip, macro or Git action (`setMessageToSend`), and the clear
  // on a conversation switch. Follow every change to the field's content, so
  // Send does not depend on which path wrote it. Observing, rather than
  // replaying an input event, keeps those writes from saving a draft.
  useEffect(() => {
    const element = chatInputRef.current;
    if (!element) return undefined;
    const observer = new MutationObserver(syncCanSubmit);
    observer.observe(element, {
      childList: true,
      characterData: true,
      subtree: true,
    });
    return () => observer.disconnect();
  }, [chatInputRef, syncCanSubmit]);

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
          placeholder={placeholder}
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
            if (handleSlashKeyDown(e)) return;
            if (handleMentionKeyDown(e)) return;
            // Alt+Enter: send when the agent finishes its turn. While the
            // agent is not working it is a plain Enter.
            if (
              e.key === "Enter" &&
              e.altKey &&
              queueAvailable &&
              !e.nativeEvent.isComposing
            ) {
              submitQueued(() =>
                handleKeyDown(e, isDisabled, handleSubmitAndSync),
              );
              return;
            }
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
          promptEnhancement={promptEnhancement}
          promptEnhancementAvailability={promptEnhancementAvailability}
          hasDraftText={hasDraftText}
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
