import React from "react";
import { useTranslation } from "react-i18next";
import { Check, ChevronDown, ChevronRight, RotateCcw } from "lucide-react";

import { I18nKey } from "#/i18n/declaration";
import {
  INBOX_GROUPS,
  type InboxConversation,
  type InboxGroup,
} from "#/api/inbox-service/inbox-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  useInboxCounts,
  useInboxGroup,
  useSetInboxResolved,
} from "#/hooks/query/use-inbox";
import { useBackendScopedPath } from "#/hooks/use-backend-scoped-path";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useConversationDisplayTitleState } from "#/hooks/use-conversation-display-title";
import { NavigationLink } from "#/components/shared/navigation-link";
import { AttentionMark } from "#/components/features/conversation-attention/attention-mark";
import { ConversationPanelNewThreadPicker } from "#/components/features/conversation-panel/conversation-panel-new-thread-picker";
import {
  autoResolveMessage,
  parseAutoResolveNote,
} from "#/utils/conversation-tag-flags";
import { conversationStateLabel } from "#/utils/project-conversation-state";
import { formatTimeDelta } from "#/utils/format-time-delta";
import { cn } from "#/utils/utils";

const GROUP_LABEL: Record<InboxGroup, I18nKey> = {
  needs_you: I18nKey.PROJECTS$GROUP_NEEDS_YOU,
  working: I18nKey.PROJECTS$GROUP_WORKING,
  idle: I18nKey.PROJECTS$GROUP_IDLE,
  resolved: I18nKey.PROJECTS$GROUP_RESOLVED,
};

const idKey = (id: string) => id.replaceAll("-", "");

/**
 * The one muted line under a title: the question it waits on, else why it
 * resolved, else its state (Working, Idle, Resolved, or what stopped it).
 */
function StatusLine({ conversation }: { conversation: InboxConversation }) {
  const { t } = useTranslation("openhands");
  if (conversation.attention === "asking" && conversation.ask) {
    return (
      <>
        {t(I18nKey.PROJECTS$ASKS)} {conversation.ask}
      </>
    );
  }
  const autoNote =
    conversation.attention === "resolved" && conversation.resolved === "auto"
      ? parseAutoResolveNote(conversation.resolve_note)
      : null;
  if (autoNote) return <>{t(...autoResolveMessage(autoNote))}</>;
  return <>{t(conversationStateLabel(conversation))}</>;
}

function InboxRow({
  conversation,
  title,
  group,
  isCurrent,
}: {
  conversation: InboxConversation;
  /** As the ordinary list words it, "New Chat" until a title comes. */
  title: string;
  group: InboxGroup;
  isCurrent: boolean;
}) {
  const { t } = useTranslation("openhands");
  const backendScopedPath = useBackendScopedPath();
  const { backend } = useActiveBackend();
  const setResolved = useSetInboxResolved();
  const id = idKey(conversation.conversation_id);
  const resolved = conversation.attention === "resolved";
  // Only a conversation that waits on nothing but the user's attention can
  // be resolved: a running one settles first, and one waiting for an
  // approval, paused or stopped stays under Needs you whatever its tags say.
  const canResolve =
    resolved ||
    conversation.attention === "idle" ||
    conversation.attention === "asking";
  const ActionIcon = resolved ? RotateCcw : Check;
  const actionLabel = t(
    resolved ? I18nKey.INBOX$REOPEN_ARIA : I18nKey.INBOX$RESOLVE_ARIA,
    { title },
  );
  return (
    <li
      data-testid="inbox-conversation"
      data-attention={conversation.attention}
      className={cn(
        "group/row relative rounded-lg hover:bg-contrast/5",
        isCurrent && "bg-surface hover:bg-surface",
      )}
    >
      {isCurrent ? (
        <span
          aria-hidden
          className="absolute top-1.5 bottom-1.5 left-0 border-l-2 border-foreground"
        />
      ) : null}
      <NavigationLink
        to={backendScopedPath(`/conversations/${id}`)}
        aria-current={isCurrent ? "page" : undefined}
        title={title}
        className="flex gap-2.5 px-2 py-1.5"
      >
        <AttentionMark mark={group} />
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex items-baseline gap-2">
            <span className="min-w-0 flex-1 truncate text-sm text-foreground">
              {title}
            </span>
            <span
              data-testid="inbox-conversation-age"
              className={cn(
                "shrink-0 text-2xs text-muted",
                canResolve &&
                  "group-hover/row:invisible group-focus-within/row:invisible",
              )}
            >
              {formatTimeDelta(conversation.updated_at)}
            </span>
          </span>
          <span
            data-testid="inbox-conversation-status"
            className="line-clamp-2 text-xs text-muted"
          >
            <StatusLine conversation={conversation} />
          </span>
        </span>
      </NavigationLink>
      {canResolve ? (
        // Beside the link, not inside it: a button in a link is not allowed.
        <button
          type="button"
          data-testid={resolved ? "inbox-reopen" : "inbox-resolve"}
          aria-label={actionLabel}
          title={t(
            resolved ? I18nKey.PROJECTS$REOPEN : I18nKey.PROJECTS$RESOLVE,
          )}
          disabled={setResolved.isPending}
          onClick={() =>
            setResolved.mutate({
              backend,
              conversationId: id,
              resolved: !resolved,
            })
          }
          className={cn(
            "absolute top-1 right-1 inline-flex size-6 items-center justify-center rounded-md",
            "text-muted opacity-0 transition-opacity hover:bg-contrast/10 hover:text-foreground",
            "group-hover/row:opacity-100 focus-visible:opacity-100",
            "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-border",
          )}
        >
          <ActionIcon width={14} height={14} aria-hidden />
        </button>
      ) : null}
    </li>
  );
}

const OPEN_GROUPS_KEY = "openhands-inbox-open-groups";

/**
 * Whether a group is open. Resolved starts folded, since it holds what is
 * done; the user's choice is kept in this browser, so opening a conversation
 * keeps the sidebar as they left it.
 */
function useGroupOpen(group: InboxGroup): [boolean, (open: boolean) => void] {
  const [open, setOpenState] = React.useState(() => {
    try {
      const saved = JSON.parse(
        localStorage.getItem(OPEN_GROUPS_KEY) ?? "{}",
      ) as Partial<Record<InboxGroup, boolean>>;
      return saved[group] ?? group !== "resolved";
    } catch {
      return group !== "resolved";
    }
  });
  const setOpen = (value: boolean) => {
    setOpenState(value);
    try {
      const saved = JSON.parse(localStorage.getItem(OPEN_GROUPS_KEY) ?? "{}");
      localStorage.setItem(
        OPEN_GROUPS_KEY,
        JSON.stringify({ ...saved, [group]: value }),
      );
    } catch {
      // Storage unavailable: the choice lasts until the sidebar remounts.
    }
  };
  return [open, setOpen];
}

/**
 * One group: a heading with its count that folds the rows under it, as in
 * "Needs you · 2". Its rows are fetched only while it is open, a page at a
 * time.
 */
function InboxGroupSection({
  group,
  count,
  current,
}: {
  group: InboxGroup;
  count: number | undefined;
  current: string | null;
}) {
  const { t } = useTranslation("openhands");
  const [open, setOpen] = useGroupOpen(group);
  const {
    data,
    hasNextPage,
    fetchNextPage,
    isFetchingNextPage,
    isError,
    refetch,
  } = useInboxGroup(group, open && !!count);
  // A conversation that moved between pages while paging shows once.
  const items = React.useMemo(() => {
    const seen = new Set<string>();
    return (data?.pages ?? [])
      .flatMap((page) => page.items)
      .filter((item) => {
        const key = idKey(item.conversation_id);
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
  }, [data]);
  const getTitle = useConversationDisplayTitleState();
  const label = t(GROUP_LABEL[group]);
  const Chevron = open ? ChevronDown : ChevronRight;
  return (
    <section data-testid={`inbox-group-${group}`} aria-label={label}>
      <button
        type="button"
        aria-expanded={open}
        data-testid={`inbox-group-${group}-toggle`}
        onClick={() => setOpen(!open)}
        className={cn(
          "mb-0.5 inline-flex items-center gap-1 px-2 text-xs hover:text-foreground",
          group === "needs_you" && count
            ? "font-medium text-foreground"
            : "text-muted",
        )}
      >
        {label} · {count ?? "…"}
        <Chevron width={12} height={12} aria-hidden />
      </button>
      {open && count ? (
        <ul className="flex flex-col gap-0.5">
          {items.map((conversation) => (
            <InboxRow
              key={idKey(conversation.conversation_id)}
              conversation={conversation}
              title={
                getTitle(
                  idKey(conversation.conversation_id),
                  conversation.title,
                ).title
              }
              group={group}
              isCurrent={idKey(conversation.conversation_id) === current}
            />
          ))}
        </ul>
      ) : null}
      {open && count && isError && !items.length ? (
        <p
          data-testid={`inbox-group-${group}-error`}
          className="flex items-center gap-2 px-2 py-1 text-xs text-danger"
        >
          {t(I18nKey.INBOX$LOAD_FAILED)}
          <button
            type="button"
            data-testid={`inbox-group-${group}-retry`}
            onClick={() => refetch()}
            className="text-muted underline hover:text-contrast"
          >
            {t(I18nKey.BUTTON$RETRY)}
          </button>
        </p>
      ) : null}
      {open && hasNextPage ? (
        <button
          type="button"
          data-testid={`inbox-group-${group}-load-more`}
          disabled={isFetchingNextPage}
          onClick={() => fetchNextPage()}
          className="px-2 py-1 text-xs text-muted hover:text-contrast"
        >
          {t(I18nKey.CONVERSATION$LOAD_MORE)}
        </button>
      ) : null}
    </section>
  );
}

/**
 * The sidebar's conversations while the inbox is on: every conversation,
 * grouped by what it needs from the user (Needs you, Working, Idle,
 * Resolved), with a count on each group and Resolve or Reopen on each row.
 */
export function InboxPanel() {
  const { t } = useTranslation("openhands");
  const { backend } = useActiveBackend();
  const { data: counts, isError } = useInboxCounts();
  const { conversationId } = useOptionalConversationId();
  const current = conversationId ? idKey(conversationId) : null;
  return (
    <div
      data-testid="inbox-panel"
      className="flex h-full min-h-0 w-full flex-col"
    >
      <div className="flex min-w-0 items-center gap-x-2 py-2 pr-2.5 pl-1.5 text-muted">
        <span className="min-w-0 truncate text-sm font-medium">
          {t(I18nKey.SIDEBAR$CONVERSATIONS)}
        </span>
        <div className="ml-auto flex shrink-0 items-center gap-0.5">
          <ConversationPanelNewThreadPicker backendKind={backend.kind} />
        </div>
      </div>
      <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto overflow-x-hidden overscroll-contain pr-2.5 pb-4 custom-scrollbar-always">
        {isError ? (
          <p className="px-2 text-sm text-danger">
            {t(I18nKey.INBOX$LOAD_FAILED)}
          </p>
        ) : (
          INBOX_GROUPS.map((group) => (
            <InboxGroupSection
              key={group}
              group={group}
              count={counts?.[group]}
              current={current}
            />
          ))
        )}
      </div>
    </div>
  );
}
