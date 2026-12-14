import { useTranslation } from "react-i18next";
import { GitBranch } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { useNavigation } from "#/context/navigation-context";
import { useUserConversation } from "#/hooks/query/use-user-conversation";

interface BranchOriginLineProps {
  conversationId: string;
}

/**
 * "Branched from <source>" at the top of a branch, linking back to the
 * conversation it was made from. Renders nothing for other conversations, or
 * when the source can no longer be found.
 */
export function BranchOriginLine({ conversationId }: BranchOriginLineProps) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { data: conversation } = useUserConversation(conversationId);
  const sourceId = conversation?.branched_from_conversation_id ?? null;
  const { data: source } = useUserConversation(sourceId);

  if (!sourceId || !source) return null;

  return (
    <div className="flex justify-center pt-3" data-testid="branch-origin-line">
      <span className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-border px-3 py-0.5 text-xs text-muted">
        <GitBranch className="size-3.5 shrink-0" aria-hidden />
        <span className="shrink-0">
          {t(I18nKey.CONVERSATION$BRANCHED_FROM)}
        </span>
        <button
          type="button"
          onClick={() => navigate(`/conversations/${sourceId}`)}
          className="cursor-pointer truncate text-link underline underline-offset-2"
        >
          {source.title}
        </button>
      </span>
    </div>
  );
}
