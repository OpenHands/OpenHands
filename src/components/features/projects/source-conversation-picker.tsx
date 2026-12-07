import React from "react";
import { MessageSquare, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useQuery } from "@tanstack/react-query";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  canStartProjectFrom,
  linkedProjectId,
  type TurnIntoProjectSource,
} from "#/hooks/mutation/use-turn-into-project";
import { useProjects } from "#/hooks/query/use-projects";
import { I18nKey } from "#/i18n/declaration";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

/** Latest conversations offered, newest activity first. */
const SEARCH_LIMIT = 100;
const MAX_SHOWN = 6;

interface SourceConversationPickerProps {
  value: TurnIntoProjectSource | null;
  onChange: (source: TurnIntoProjectSource | null) => void;
  disabled?: boolean;
}

/**
 * "Start from a conversation" in the New project dialog: search the user's
 * latest conversations that are not in a project or archived, and pick one,
 * or none.
 */
export function SourceConversationPicker({
  value,
  onChange,
  disabled,
}: SourceConversationPickerProps) {
  const { t } = useTranslation("openhands");
  const { backend } = useActiveBackend();
  const [query, setQuery] = React.useState("");
  const [isOpen, setIsOpen] = React.useState(false);
  const [active, setActive] = React.useState(0);
  const listId = React.useId();

  const { data, isLoading } = useQuery({
    queryKey: ["project-source-conversations", backend.id],
    queryFn: () =>
      AgentServerConversationService.searchConversations(SEARCH_LIMIT),
    staleTime: 15_000,
  });
  const { data: projects } = useProjects();

  const matches = React.useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    return (
      (data?.items ?? [])
        // The conversations Turn into project is offered for, less those
        // whose project still exists: the menus open that project instead.
        .filter(
          (c) =>
            !c.broken_reason &&
            canStartProjectFrom(c) &&
            !linkedProjectId(c, projects),
        )
        .filter((c) => {
          const title = (c.title ?? "").toLowerCase();
          return words.every((word) => title.includes(word));
        })
        .slice(0, MAX_SHOWN)
    );
  }, [data, projects, query]);

  const pick = (source: TurnIntoProjectSource) => {
    onChange({
      id: source.id,
      title: source.title,
      tags: source.tags,
      selected_workspace: source.selected_workspace,
      workspace: source.workspace,
    });
    setQuery("");
    setIsOpen(false);
  };

  if (value) {
    return (
      <div
        data-testid="new-project-source-picked"
        className="flex items-center gap-2 rounded-lg border border-border-subtle bg-surface px-3 py-2 text-sm text-foreground"
      >
        <MessageSquare className="h-4 w-4 shrink-0 text-muted" aria-hidden />
        <span className="min-w-0 flex-1 truncate">
          {value.title || t(I18nKey.PROJECTS$UNTITLED_PROJECT)}
        </span>
        <button
          type="button"
          data-testid="new-project-source-clear"
          className="rounded p-0.5 text-muted hover:text-foreground disabled:opacity-50"
          aria-label={t(I18nKey.PROJECTS$SOURCE_CLEAR)}
          disabled={disabled}
          onClick={() => onChange(null)}
        >
          <X className="h-4 w-4" aria-hidden />
        </button>
      </div>
    );
  }

  const showList = isOpen && !disabled;
  let emptyText: string | null = null;
  if (isLoading) emptyText = t(I18nKey.PROJECTS$SOURCE_LOADING);
  else if (matches.length === 0) emptyText = t(I18nKey.PROJECTS$SOURCE_NONE);

  return (
    <div className="relative">
      <input
        data-testid="new-project-source-search"
        role="combobox"
        aria-label={t(I18nKey.PROJECTS$SOURCE)}
        aria-expanded={showList}
        aria-controls={listId}
        aria-autocomplete="list"
        className={formControlFieldClassName}
        value={query}
        disabled={disabled}
        placeholder={t(I18nKey.PROJECTS$SOURCE_PLACEHOLDER)}
        onFocus={() => setIsOpen(true)}
        onBlur={() => setIsOpen(false)}
        onChange={(event) => {
          setQuery(event.target.value);
          setActive(0);
          setIsOpen(true);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            // Enter in the search only ever picks; it never submits the form.
            event.preventDefault();
            if (showList && matches.length > 0) {
              pick(matches[Math.min(active, matches.length - 1)]);
            }
            return;
          }
          if (!showList) return;
          if (event.key === "Escape") {
            // Closes the list, not the dialog.
            event.stopPropagation();
            setIsOpen(false);
          } else if (
            matches.length > 0 &&
            (event.key === "ArrowDown" || event.key === "ArrowUp")
          ) {
            event.preventDefault();
            const step = event.key === "ArrowDown" ? 1 : -1;
            setActive((i) => (i + step + matches.length) % matches.length);
          }
        }}
      />
      {showList && (
        <ul
          id={listId}
          role="listbox"
          data-testid="new-project-source-list"
          className="absolute inset-x-0 top-full z-50 mt-1 overflow-hidden rounded-lg border border-border-subtle bg-surface py-1 shadow-lg"
        >
          {emptyText ? (
            <li className="px-3 py-2 text-sm text-muted">{emptyText}</li>
          ) : (
            matches.map((c, index) => (
              <li
                key={c.id}
                role="option"
                aria-selected={index === active}
                data-testid="new-project-source-option"
                className={cn(
                  "flex cursor-pointer items-center gap-2 px-3 py-1.5 text-sm text-foreground",
                  index === active && "bg-tertiary",
                )}
                onMouseEnter={() => setActive(index)}
                // Before the input's blur closes the list.
                onMouseDown={(event) => {
                  event.preventDefault();
                  pick(c);
                }}
              >
                <MessageSquare
                  className="h-4 w-4 shrink-0 text-muted"
                  aria-hidden
                />
                <span className="truncate">
                  {c.title || t(I18nKey.PROJECTS$UNTITLED_PROJECT)}
                </span>
              </li>
            ))
          )}
        </ul>
      )}
    </div>
  );
}
