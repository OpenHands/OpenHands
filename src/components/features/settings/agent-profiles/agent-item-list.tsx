import { useState, type ReactNode } from "react";
import { Pencil, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { SettingsInput } from "#/components/features/settings/settings-input";
import { I18nKey } from "#/i18n/declaration";
import { ToggleSwitchVisual } from "#/ui/toggle-switch";
import { settingsListIconActionButtonClassName } from "#/utils/settings-list-classes";
import { cn } from "#/utils/utils";

const LONG_LIST_MIN_ITEMS = 10;
const COLLAPSED_ITEMS = 8;

export interface AgentListItem {
  name: string;
  description?: string | null;
  badge?: string;
  /** On for this agent and not this list's to turn off. */
  isLocked?: boolean;
  /** Extra text the search matches, such as a skill's triggers. */
  searchText?: string;
}

interface AgentItemListProps {
  /** Prefix: the list is `<testId>-list`, each switch `<testId>-<name>`. */
  testId: string;
  searchLabel: string;
  items: AgentListItem[];
  selected: string[];
  isDisabled?: boolean;
  onToggle?: (name: string, checked: boolean) => void;
  /** Returning undefined leaves the row without that action. */
  onEdit?: (name: string) => (() => void) | undefined;
  onDelete?: (name: string) => (() => void) | undefined;
  editTestId?: string;
  deleteTestId?: string;
}

function ItemAction({
  testId,
  label,
  onClick,
  isDisabled,
  children,
}: {
  testId: string;
  label: string;
  onClick: () => void;
  isDisabled: boolean;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      data-testid={testId}
      aria-label={label}
      title={label}
      onClick={onClick}
      disabled={isDisabled}
      className={cn(
        settingsListIconActionButtonClassName,
        "size-8 shrink-0 focus-visible:outline-2 focus-visible:outline-focus disabled:cursor-not-allowed disabled:opacity-50",
      )}
    >
      {children}
    </button>
  );
}

/**
 * Per-item switches for what one agent may use.
 *
 * A long list opens on what is in use, with the rest behind search or "Show
 * more", so an open section never buries the ones below it.
 */
export function AgentItemList({
  testId,
  searchLabel,
  items,
  selected,
  isDisabled = false,
  onToggle,
  onEdit,
  onDelete,
  editTestId = `${testId}-edit`,
  deleteTestId = `${testId}-delete`,
}: AgentItemListProps) {
  const { t } = useTranslation("openhands");
  const [query, setQuery] = useState("");
  const [isExpanded, setIsExpanded] = useState(false);
  // Fixed once the items arrive, so a row doesn't move when it is switched.
  const [opening, setOpening] = useState<{
    known: Set<string>;
    inUse: Set<string>;
  } | null>(null);
  if (!opening && items.length > 0) {
    setOpening({
      known: new Set(items.map(({ name }) => name)),
      inUse: new Set(selected),
    });
  }

  const isLong = items.length > LONG_LIST_MIN_ITEMS;
  const needle = query.trim().toLowerCase();
  // Something added since the list opened comes first, where it is noticed.
  const rank = (name: string) =>
    !opening || !opening.known.has(name) ? 0 : opening.inUse.has(name) ? 1 : 2;
  const ordered = isLong
    ? [...items].sort((a, b) => rank(a.name) - rank(b.name))
    : items;
  const visible = ordered.filter(({ name, description, searchText }, index) =>
    needle
      ? [name, description, searchText].some((text) =>
          text?.toLowerCase().includes(needle),
        )
      : !isLong || isExpanded || index < COLLAPSED_ITEMS,
  );
  const hiddenCount = needle ? 0 : items.length - visible.length;

  return (
    <div className="flex flex-col gap-3">
      {isLong ? (
        <SettingsInput
          testId={`${testId}-search`}
          label=""
          ariaLabel={searchLabel}
          type="search"
          className="w-full"
          value={query}
          placeholder={searchLabel}
          onChange={setQuery}
        />
      ) : null}
      <div className="overflow-hidden rounded-lg border border-border">
        <ul data-testid={`${testId}-list`} className="divide-y divide-border">
          {visible.map(({ name, description, badge, isLocked }) => {
            const canToggle = !isDisabled && !isLocked && !!onToggle;
            const edit = onEdit?.(name);
            const remove = onDelete?.(name);
            return (
              <li key={name} className="flex items-center gap-1 pr-2">
                <label
                  className={cn(
                    "relative flex min-w-0 flex-1 items-center gap-3 px-3 py-2.5 has-focus-visible:outline-2 has-focus-visible:-outline-offset-2 has-focus-visible:outline-focus",
                    canToggle
                      ? "cursor-pointer hover:bg-interactive-hover-low"
                      : "cursor-default",
                  )}
                >
                  <input
                    type="checkbox"
                    className="sr-only"
                    data-testid={`${testId}-${name}`}
                    name={`${testId}-${name}`}
                    aria-label={name}
                    checked={selected.includes(name)}
                    disabled={!canToggle}
                    onChange={(event) => onToggle?.(name, event.target.checked)}
                  />
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span
                      className="truncate text-sm text-contrast"
                      title={name}
                    >
                      {name}
                    </span>
                    {description ? (
                      <span
                        className="line-clamp-2 break-words text-xs text-muted"
                        title={description}
                      >
                        {description}
                      </span>
                    ) : null}
                  </span>
                  {badge ? (
                    <span className="shrink-0 whitespace-nowrap rounded-full border border-border px-2 py-0.5 text-xs text-text-secondary">
                      {badge}
                    </span>
                  ) : null}
                  {isLocked && badge ? null : (
                    <span
                      className={cn("shrink-0", !canToggle && "opacity-50")}
                    >
                      <ToggleSwitchVisual enabled={selected.includes(name)} />
                    </span>
                  )}
                </label>
                {edit ? (
                  <ItemAction
                    testId={`${editTestId}-${name}`}
                    label={`${t(I18nKey.BUTTON$EDIT)} ${name}`}
                    onClick={edit}
                    isDisabled={isDisabled}
                  >
                    <Pencil aria-hidden className="size-4" />
                  </ItemAction>
                ) : null}
                {remove ? (
                  <ItemAction
                    testId={`${deleteTestId}-${name}`}
                    label={`${t(I18nKey.BUTTON$DELETE)} ${name}`}
                    onClick={remove}
                    isDisabled={isDisabled}
                  >
                    <Trash2 aria-hidden className="size-4" />
                  </ItemAction>
                ) : null}
              </li>
            );
          })}
        </ul>
        {needle && visible.length === 0 ? (
          <p className="px-3 py-6 text-center text-sm text-muted">
            {t(I18nKey.MCP$SEARCH_EMPTY)}
          </p>
        ) : null}
        {hiddenCount > 0 || (isLong && isExpanded && !needle) ? (
          <button
            type="button"
            data-testid={`${testId}-show-more`}
            aria-expanded={isExpanded}
            onClick={() => setIsExpanded(!isExpanded)}
            className="w-full cursor-pointer border-t border-border px-3 py-2.5 text-left text-sm text-text-secondary hover:bg-interactive-hover-low hover:text-contrast focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-focus"
          >
            {isExpanded
              ? t(I18nKey.SETTINGS$SKILLS_SHOW_LESS)
              : t(I18nKey.SETTINGS$SKILLS_PILLS_OVERFLOW_ARIA, {
                  count: hiddenCount,
                })}
          </button>
        ) : null}
      </div>
    </div>
  );
}
