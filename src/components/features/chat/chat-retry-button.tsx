import { useTranslation } from "react-i18next";
import RefreshIcon from "#/icons/u-refresh.svg?react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

export interface ChatRetryAgentButtonProps {
  onRetry: () => void;
  disabled?: boolean;
}

export function ChatRetryAgentButton({
  onRetry,
  disabled = false,
}: ChatRetryAgentButtonProps) {
  const { t } = useTranslation("openhands");

  return (
    <button
      type="button"
      onClick={onRetry}
      data-testid="retry-button"
      aria-label={t(I18nKey.CHAT_INTERFACE$MESSAGE_RETRY)}
      disabled={disabled}
      className={cn("cursor-pointer", disabled && "cursor-not-allowed")}
    >
      <RefreshIcon className="block max-w-none w-4 h-4 text-current" />
    </button>
  );
}
