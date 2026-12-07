import { AlertTriangle } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

/**
 * The existing "broken link" pill for a profile whose linked provider
 * connection no longer exists. Shared by the Settings profile row and the
 * composer's LLM-profile picker so both flag it identically.
 */
export function BrokenConnectionBadge({ className }: { className?: string }) {
  const { t } = useTranslation("openhands");

  return (
    <span
      className={cn(
        "flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full bg-warning px-2 py-0.5 text-xs font-medium text-on-warning dark:text-black",
        className,
      )}
      title={t(I18nKey.SETTINGS$PROFILE_BROKEN_CONNECTION_TOOLTIP)}
      data-testid="profile-broken-connection-badge"
    >
      <AlertTriangle className="h-3 w-3" aria-hidden />
      {t(I18nKey.SETTINGS$PROFILE_BROKEN_CONNECTION)}
    </span>
  );
}
