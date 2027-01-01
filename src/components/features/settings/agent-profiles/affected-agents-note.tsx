import { useTranslation } from "react-i18next";
import {
  useAgentsUsing,
  type AgentItemKind,
} from "#/hooks/query/use-agents-using";
import { I18nKey } from "#/i18n/declaration";

/** Names the agents that a shared item's deletion would change. */
export function AffectedAgentsNote({
  kind,
  name,
}: {
  kind: AgentItemKind;
  name: string;
}) {
  const { t } = useTranslation("openhands");
  const agents = useAgentsUsing(kind, name);
  if (agents.length === 0) return null;
  return (
    <p
      data-testid="affected-agents-note"
      className="break-words text-sm font-medium text-contrast"
    >
      {t(I18nKey.SETTINGS$AGENT_EDITOR_USED_BY, { names: agents.join(", ") })}
    </p>
  );
}
