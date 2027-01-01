import React from "react";
import { useTranslation } from "react-i18next";
import EventService from "#/api/event-service/event-service.api";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { ActionTooltip } from "#/components/shared/action-tooltip";
import { RiskAlert } from "#/components/shared/risk-alert";
import WarningIcon from "#/icons/u-warning.svg?react";
import { I18nKey } from "#/i18n/declaration";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import type { SubAgentConfirmationRequestEvent } from "#/types/agent-server/core/events/subagent-confirmation-event";
import {
  isSubAgentConfirmationRequestEvent,
  isSubAgentConfirmationResolvedEvent,
} from "#/types/agent-server/type-guards";

export function usePendingSubAgentConfirmations(
  events: OpenHandsEvent[] | undefined,
): SubAgentConfirmationRequestEvent[] {
  return React.useMemo(() => {
    const pending = new Map<string, SubAgentConfirmationRequestEvent>();
    for (const event of events ?? []) {
      if (isSubAgentConfirmationRequestEvent(event)) {
        pending.set(event.sub_conversation_id, event);
      } else if (isSubAgentConfirmationResolvedEvent(event)) {
        pending.delete(event.sub_conversation_id);
      }
    }
    return [...pending.values()];
  }, [events]);
}

function formatArguments(argumentsValue: Record<string, unknown>): string {
  try {
    const text = JSON.stringify(argumentsValue, null, 2);
    return text.length > 600 ? `${text.slice(0, 600)}…` : text;
  } catch {
    return "";
  }
}

export function SubAgentConfirmationCard({
  request,
  readOnly = false,
}: {
  request: SubAgentConfirmationRequestEvent;
  readOnly?: boolean;
}) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useOptionalConversationId();
  const { data: conversation } = useActiveConversation();
  const [sending, setSending] = React.useState(false);
  const [submitted, setSubmitted] = React.useState(false);
  const [failed, setFailed] = React.useState(false);
  const highRisk = request.actions.some(
    (action) => action.security_risk?.toLowerCase() === "high",
  );

  const respond = React.useCallback(
    async (accept: boolean) => {
      if (!conversationId || sending || submitted) return;
      setSending(true);
      setFailed(false);
      try {
        await EventService.respondToSubAgentConfirmation(
          conversationId,
          request.sub_conversation_id,
          {
            action_ids: request.actions.map((action) => action.action_id),
            accept,
            reason: accept
              ? "User approved the actions"
              : "User rejected the actions",
          },
          conversation?.conversation_url ?? null,
          conversation?.session_api_key ?? null,
        );
        setSubmitted(true);
      } catch {
        setFailed(true);
      } finally {
        setSending(false);
      }
    },
    [
      conversation?.conversation_url,
      conversation?.session_api_key,
      conversationId,
      request,
      sending,
      submitted,
    ],
  );

  return (
    <section
      data-testid="subagent-confirmation-card"
      className="mt-4 flex flex-col gap-3 rounded-xl border border-border bg-surface p-4"
    >
      <div className="flex flex-col gap-1">
        <span className="text-sm font-medium text-contrast">
          {t(I18nKey.CHAT_INTERFACE$USER_ASK_CONFIRMATION)}
        </span>
        <span className="text-xs text-muted">
          {request.task_id}
          {request.subagent_type ? ` · ${request.subagent_type}` : ""}
        </span>
      </div>
      {highRisk && (
        <RiskAlert
          content={t(I18nKey.CHAT_INTERFACE$HIGH_RISK_WARNING)}
          icon={
            <WarningIcon
              width={16}
              height={16}
              className="text-danger dark:text-white"
            />
          }
          severity="high"
          title={t(I18nKey.COMMON$HIGH_RISK)}
        />
      )}
      <ul className="flex flex-col gap-2">
        {request.actions.map((action) => (
          <li
            key={action.action_id}
            className="rounded-lg border border-border p-2 text-xs"
          >
            <div className="font-mono font-medium text-contrast">
              {action.tool_name}
            </div>
            <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-all font-mono text-2xs text-muted">
              {formatArguments(action.arguments)}
            </pre>
          </li>
        ))}
      </ul>
      {failed && (
        <p className="text-xs text-danger" role="alert">
          {t(I18nKey.ERROR$GENERIC)}
        </p>
      )}
      {!readOnly && (
        <div className="flex items-center justify-end gap-3">
          {submitted ? (
            <span className="text-xs text-muted">
              {t(I18nKey.HOME$LOADING)}
            </span>
          ) : (
            <>
              <ActionTooltip
                type="reject"
                onClick={() => void respond(false)}
              />
              <ActionTooltip
                type="confirm"
                onClick={() => void respond(true)}
              />
            </>
          )}
        </div>
      )}
    </section>
  );
}
