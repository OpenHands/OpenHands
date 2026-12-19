import { useCallback, useRef, useState } from "react";
import {
  clearTextContent,
  clearFileInput,
} from "#/components/features/chat/utils/chat-input.utils";
import { useConversationStore } from "#/stores/conversation-store";

/**
 * Hook for handling chat message submission
 */
export const useChatSubmission = (
  chatInputRef: React.RefObject<HTMLDivElement | null>,
  fileInputRef: React.RefObject<HTMLInputElement | null>,
  smartResize: () => void,
  onSubmit: (message: string) => void | Promise<unknown>,
  resetManualResize?: () => void,
) => {
  const [isSubmitting, setIsSubmitting] = useState(false);
  // Re-entry guard: while an attachment upload is pending the editor stays
  // visible (dimmed), so a repeated Enter must not start a second submission.
  const submittingRef = useRef(false);

  // Send button click handler
  const handleSubmit = useCallback(() => {
    if (submittingRef.current) {
      return;
    }
    const message = chatInputRef.current?.innerText || "";
    const trimmedMessage = message.trim();
    const { images, files } = useConversationStore.getState();
    const hasAttachments = images.length > 0 || files.length > 0;

    if (!trimmedMessage && !hasAttachments) {
      return;
    }

    // Without attachments the submit is immediate: clear right away (existing
    // behaviour). With attachments the prompt stays visible but dimmed while
    // the upload runs, then clears once the message has been handed off.
    if (!hasAttachments) {
      onSubmit(message);
      clearTextContent(chatInputRef.current);
      clearFileInput(fileInputRef.current);
      smartResize();
      resetManualResize?.();
      return;
    }

    submittingRef.current = true;
    setIsSubmitting(true);
    const finish = () => {
      submittingRef.current = false;
      setIsSubmitting(false);
      // Clear the input
      clearTextContent(chatInputRef.current);
      clearFileInput(fileInputRef.current);

      // Reset height and show suggestions again
      smartResize();

      // Reset manual resize state for next message
      resetManualResize?.();
    };
    Promise.resolve(onSubmit(message)).then(finish, finish);
  }, [chatInputRef, fileInputRef, smartResize, onSubmit, resetManualResize]);

  // Handle stop button click
  const handleStop = useCallback((onStop?: () => void) => {
    if (onStop) {
      onStop();
    }
  }, []);

  return {
    handleSubmit,
    handleStop,
    isSubmitting,
  };
};
