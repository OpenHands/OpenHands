import React from "react";
import { DragOver } from "../drag-over";
import { UploadedFiles } from "../uploaded-files";
import { ChatInputRow } from "./chat-input-row";
import { ChatInputActions } from "./chat-input-actions";
import type { ChatPlusMenuAction } from "../chat-add-file-button";
import { SlashCommandMenu } from "./slash-command-menu";
import { ConversationMentionMenu } from "./conversation-mention-menu";
import { useConversationStore } from "#/stores/conversation-store";
import { cn } from "#/utils/utils";
import { SlashCommandItem } from "#/hooks/chat/use-slash-command";
import { ConversationMentionItem } from "#/hooks/chat/use-conversation-mention-picker";
import { insertTextAtCaret } from "../utils/chat-input.utils";
import { PromptEnhancementPanel } from "../prompt-enhancement-panel";
import type { PromptEnhancementController } from "#/hooks/chat/use-prompt-enhancement";
import type { PromptEnhancementAvailabilityState } from "#/hooks/query/use-prompt-enhancement-availability";

interface ChatInputContainerProps {
  chatContainerRef: React.RefObject<HTMLDivElement | null>;
  isDragOver: boolean;
  disabled: boolean;
  canSubmit: boolean;
  hasStartedConversation?: boolean;
  isNewConversationPending?: boolean;
  showButton: boolean;
  showModelSelector: boolean;
  buttonClassName: string;
  chatInputRef: React.RefObject<HTMLDivElement | null>;
  placeholder?: string;
  handleFileIconClick: (isDisabled: boolean) => void;
  handleSubmit: () => void;
  onDragOver: (e: React.DragEvent, isDisabled: boolean) => void;
  onDragLeave: (e: React.DragEvent, isDisabled: boolean) => void;
  onDrop: (e: React.DragEvent, isDisabled: boolean) => void;
  onInput: () => void;
  onPaste: (e: React.ClipboardEvent) => void;
  onKeyDown: (e: React.KeyboardEvent) => void;
  onFocus?: () => void;
  onBlur?: () => void;
  isSlashMenuOpen?: boolean;
  slashItems?: SlashCommandItem[];
  slashSelectedIndex?: number;
  onSlashSelect?: (item: SlashCommandItem) => void;
  promptEnhancement: PromptEnhancementController;
  promptEnhancementAvailability: PromptEnhancementAvailabilityState;
  hasDraftText: boolean;
  isMentionMenuOpen?: boolean;
  mentionItems?: ConversationMentionItem[];
  mentionSelectedIndex?: number;
  onMentionSelect?: (item: ConversationMentionItem) => void;
  plusMenuActions?: ChatPlusMenuAction[];
}

export function ChatInputContainer({
  chatContainerRef,
  isDragOver,
  disabled,
  canSubmit,
  hasStartedConversation,
  isNewConversationPending = false,
  showButton,
  showModelSelector,
  buttonClassName,
  chatInputRef,
  placeholder,
  handleFileIconClick,
  handleSubmit,
  onDragOver,
  onDragLeave,
  onDrop,
  onInput,
  onPaste,
  onKeyDown,
  onFocus,
  onBlur,
  isSlashMenuOpen = false,
  slashItems = [],
  slashSelectedIndex = 0,
  onSlashSelect,
  promptEnhancement,
  promptEnhancementAvailability,
  hasDraftText,
  isMentionMenuOpen = false,
  mentionItems = [],
  mentionSelectedIndex = 0,
  onMentionSelect,
  plusMenuActions,
}: ChatInputContainerProps) {
  const conversationMode = useConversationStore(
    (state) => state.conversationMode,
  );

  return (
    <div
      ref={chatContainerRef}
      className={cn(
        "bg-surface border border-border-subtle composer-input-focus box-border content-stretch flex flex-col items-start justify-center px-3 pt-2.5 pb-2 relative rounded-composer w-full transition-control-shell duration-150",
        conversationMode === "plan" && "border-planning-accent",
      )}
      onDragOver={(e) => onDragOver(e, disabled)}
      onDragLeave={(e) => onDragLeave(e, disabled)}
      onDrop={(e) => onDrop(e, disabled)}
    >
      {/* Drag Over UI */}
      {isDragOver && <DragOver />}

      <UploadedFiles />

      <PromptEnhancementPanel enhancement={promptEnhancement} />

      {/* Wrapper so the slash menu anchors just above the input row,
          not above the entire (possibly resized) container */}
      <div className="relative w-full">
        {isSlashMenuOpen && onSlashSelect && (
          <SlashCommandMenu
            items={slashItems}
            selectedIndex={slashSelectedIndex}
            onSelect={onSlashSelect}
          />
        )}
        {isMentionMenuOpen && onMentionSelect && (
          <ConversationMentionMenu
            items={mentionItems}
            selectedIndex={mentionSelectedIndex}
            onSelect={onMentionSelect}
          />
        )}

        <ChatInputRow
          chatInputRef={chatInputRef}
          isNewConversationPending={isNewConversationPending}
          placeholder={placeholder}
          onInput={onInput}
          onPaste={onPaste}
          onKeyDown={onKeyDown}
          onFocus={onFocus}
          onBlur={onBlur}
        />
      </div>

      <ChatInputActions
        disabled={disabled}
        canSubmit={canSubmit}
        hasStartedConversation={hasStartedConversation}
        onAddFileClick={() => handleFileIconClick(disabled)}
        showButton={showButton}
        showModelSelector={showModelSelector}
        buttonClassName={buttonClassName}
        handleSubmit={handleSubmit}
        onDictationTranscript={(text) =>
          insertTextAtCaret(chatInputRef.current, text)
        }
        isDictationDisabled={isNewConversationPending}
        promptEnhancement={{
          availability: promptEnhancementAvailability,
          hasDraftText,
          isEnhancing: promptEnhancement.state.status === "loading",
          onEnhance: promptEnhancement.enhance,
        }}
        plusMenuActions={plusMenuActions}
      />
    </div>
  );
}
