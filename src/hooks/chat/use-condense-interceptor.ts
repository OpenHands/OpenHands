import { useCallback } from "react";
import { useTranslation } from "react-i18next";
import { useCompactContextAction } from "#/hooks/use-compact-context-action";
import { I18nKey } from "#/i18n/declaration";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { CONDENSE_COMMAND } from "#/utils/constants";

const CONDENSE_PREFIX = `${CONDENSE_COMMAND} `;

/**
 * Runs the same context compaction as the composer and Usage panel. Other
 * messages and submissions without a conversation pass through to `onSubmit`.
 */
export const useCondenseInterceptor = (
  conversationId: string | null | undefined,
  onSubmit: (message: string) => void,
) => {
  const { t } = useTranslation("openhands");
  const { handleCompact, isCompacting, isDisabled } = useCompactContextAction();

  return useCallback(
    (message: string) => {
      const trimmed = message.trim();
      const isCondense =
        trimmed === CONDENSE_COMMAND || trimmed.startsWith(CONDENSE_PREFIX);
      if (!conversationId || !isCondense) {
        onSubmit(message);
        return;
      }

      if (isCompacting) return;
      if (isDisabled) {
        displayErrorToast(t(I18nKey.CONVERSATION$COMPACT_CONTEXT_FAILED));
        return;
      }
      handleCompact();
    },
    [conversationId, onSubmit, handleCompact, isCompacting, isDisabled, t],
  );
};
