import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";

interface ReadOnlyMemberNoteProps {
  description: I18nKey;
}

/**
 * Shown to a read member (or Guest) in place of a composer: the agent server
 * refuses every send and every new conversation from them.
 */
export function ReadOnlyMemberNote({ description }: ReadOnlyMemberNoteProps) {
  const { t } = useTranslation("openhands");
  return (
    <div
      data-testid="read-only-member-banner"
      className="mx-1 px-4 py-3 rounded-lg bg-surface border border-border-subtle"
    >
      <p className="text-xs font-semibold text-foreground">
        {t(I18nKey.CHAT_INTERFACE$READ_ONLY_MEMBER_TITLE)}
      </p>
      <p className="text-xs text-muted mt-0.5">{t(description)}</p>
    </div>
  );
}
