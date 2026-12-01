import { X } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { useAllHandsAuditLog } from "#/hooks/query/use-all-hands";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import type { AllHandsAuditEventType } from "#/api/cloud/all-hands-service.api";

const EVENT_LABELS: Record<AllHandsAuditEventType, I18nKey> = {
  opened: I18nKey.ALL_HANDS$AUDIT_OPENED,
  message_sent: I18nKey.ALL_HANDS$AUDIT_MESSAGE_SENT,
  message_started: I18nKey.ALL_HANDS$AUDIT_MESSAGE_STARTED,
};

interface AllHandsAuditPanelProps {
  conversationId: string;
  onClose: () => void;
}

/**
 * Who opened the conversation and who sent what to it, oldest first. A
 * message's two rows share its message id, and the row of a started message
 * carries the id of the conversation event it became.
 */
export function AllHandsAuditPanel({
  conversationId,
  onClose,
}: AllHandsAuditPanelProps) {
  const { t, i18n } = useTranslation("openhands");
  const { data, isLoading, hasNextPage, fetchNextPage, isFetchingNextPage } =
    useAllHandsAuditLog(conversationId, { enabled: true });
  const events = data?.pages.flatMap((page) => page.items) ?? [];

  return (
    <aside
      data-testid="all-hands-audit-panel"
      aria-label={t(I18nKey.ALL_HANDS$AUDIT_LOG)}
      className="flex w-80 flex-shrink-0 flex-col border-l border-border-subtle"
    >
      <div className="flex items-center justify-between border-b border-border-subtle p-4">
        <h2 className="text-sm font-medium">
          {t(I18nKey.ALL_HANDS$AUDIT_LOG)}
        </h2>
        <button
          type="button"
          data-testid="all-hands-audit-close"
          aria-label={t(I18nKey.BUTTON$CLOSE)}
          onClick={onClose}
          className="inline-flex size-6 cursor-pointer items-center justify-center rounded-md text-muted hover:text-contrast"
        >
          <X className="size-4" aria-hidden />
        </button>
      </div>
      <div className="flex-1 overflow-y-auto custom-scrollbar-always p-4">
        {isLoading ? (
          <div className="flex justify-center py-4">
            <LoadingSpinner size="small" />
          </div>
        ) : null}
        {!isLoading && events.length === 0 ? (
          <p className="text-sm text-muted">
            {t(I18nKey.ALL_HANDS$AUDIT_EMPTY)}
          </p>
        ) : null}
        <ol className="flex flex-col gap-3">
          {events.map((event) => (
            <li
              key={event.id}
              data-testid="all-hands-audit-event"
              className="flex flex-col gap-0.5 text-sm"
            >
              <span>{t(EVENT_LABELS[event.type])}</span>
              <span className="break-all text-muted">
                {event.email ?? event.user_id}
              </span>
              <time dateTime={event.created_at} className="text-xs text-muted">
                {new Date(event.created_at).toLocaleString(i18n.language)}
              </time>
              {event.message_id ? (
                <span className="break-all text-xs text-muted">
                  {t(I18nKey.ALL_HANDS$AUDIT_MESSAGE_ID)}:{" "}
                  <span className="font-mono">{event.message_id}</span>
                </span>
              ) : null}
              {event.event_id ? (
                <span className="break-all text-xs text-muted">
                  {t(I18nKey.ALL_HANDS$AUDIT_EVENT_ID)}:{" "}
                  <span className="font-mono">{event.event_id}</span>
                </span>
              ) : null}
            </li>
          ))}
        </ol>
        {hasNextPage ? (
          <button
            type="button"
            data-testid="all-hands-audit-load-more"
            disabled={isFetchingNextPage}
            onClick={() => fetchNextPage()}
            className="mt-3 cursor-pointer rounded-md border border-border px-2 py-1 text-xs text-contrast hover:bg-interactive-hover"
          >
            {t(I18nKey.CONVERSATION$LOAD_MORE)}
          </button>
        ) : null}
      </div>
    </aside>
  );
}
