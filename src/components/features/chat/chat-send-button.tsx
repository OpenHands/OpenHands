import { ArrowUp, Loader2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

export interface ChatSendButtonProps {
  buttonClassName: string;
  handleSubmit: () => void;
  disabled: boolean;
  isPending?: boolean;
  /** Overrides the default "Send message" label. */
  label?: string;
}

export function ChatSendButton({
  buttonClassName,
  handleSubmit,
  disabled,
  isPending = false,
  label,
}: ChatSendButtonProps) {
  const { t } = useTranslation("openhands");

  return (
    <button
      type="button"
      className={cn(
        "flex items-center justify-center rounded-full size-7 transition-control-shell duration-75",
        "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60",
        disabled
          ? "cursor-not-allowed bg-contrast/10 text-muted"
          : "cursor-pointer bg-contrast text-contrast-foreground hover:opacity-85",
        buttonClassName,
      )}
      data-name="arrow-up-circle-fill"
      data-testid="submit-button"
      onClick={handleSubmit}
      disabled={disabled}
      aria-busy={isPending}
      aria-label={label ?? t(I18nKey.CHAT_INTERFACE$TOOLTIP_SEND_MESSAGE)}
      title={label}
    >
      {isPending ? (
        <Loader2
          data-testid="submit-button-pending-icon"
          className="size-4 animate-spin text-current"
          aria-hidden
        />
      ) : (
        <ArrowUp
          className="size-4 text-current"
          strokeWidth={2.2}
          aria-hidden
        />
      )}
    </button>
  );
}
