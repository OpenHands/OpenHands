import React from "react";
import { AppearancePortal } from "#/components/shared/appearance-portal";
import { Search, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { useModalFocus } from "#/components/shared/modals/use-modal-focus";
import {
  SIDEBAR_RAIL_COLLAPSE_MAX_WIDTH,
  useBreakpoint,
} from "#/hooks/use-breakpoint";
import { useCommandMenuStore } from "#/stores/command-menu-store";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useTurnIntoProjectCommand } from "#/hooks/mutation/use-turn-into-project";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import { useCanManageOrgProfiles } from "#/hooks/use-can-manage-org-profiles";
import { useSidebarStore } from "#/stores/sidebar-store";
import { getFlavorEntryPath } from "#/flavors/last-location";
import { FLAVORS, getActiveFlavor } from "#/flavors/registry";
import { useEnabledFlavors } from "#/hooks/query/use-enabled-flavors";
import { cn } from "#/utils/utils";
import { buildAgentCanvasPath } from "#/utils/base-path";
import {
  COMMAND_MENU_GROUP_LABELS,
  COMMAND_MENU_GROUP_ORDER,
  type CommandMenuItemDefinition,
  commandMenuItemCopy,
  createCommandMenuItems,
  getCommandMenuShortcutKey,
} from "./command-menu-items";

const COMMAND_MENU_SEARCH_INPUT_ID = "command-menu-search";
const COMMAND_MENU_LISTBOX_ID = "command-menu-results";
const COMMAND_MENU_OPTION_ID_PREFIX = "command-menu-option";
const COMMAND_MENU_TEST_ID = "command-menu";
const COMMAND_MENU_SHORTCUT_KEY = "k";
const COMMAND_MENU_ARROW_DOWN_KEY = "ArrowDown";
const COMMAND_MENU_ARROW_UP_KEY = "ArrowUp";
const COMMAND_MENU_ENTER_KEY = "Enter";
const EMPTY_QUERY = "";
const EMPTY_RESULTS_ACTIVE_INDEX = -1;

function getOptionId(item: CommandMenuItemDefinition) {
  return `${COMMAND_MENU_OPTION_ID_PREFIX}-${item.id}`;
}

function matchesQuery({
  item,
  query,
  translate,
}: {
  item: CommandMenuItemDefinition;
  query: string;
  translate: (key: I18nKey) => string;
}) {
  const terms = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);

  if (terms.length === 0) {
    return true;
  }

  const searchableText = [
    commandMenuItemCopy(item.title, item.titleKey, translate),
    commandMenuItemCopy(item.description, item.descriptionKey, translate),
    commandMenuItemCopy(item.keywords, item.keywordsKey, translate),
  ]
    .join(" ")
    .toLocaleLowerCase();

  return terms.every((term) => searchableText.includes(term));
}

export function CommandMenu() {
  const isOpen = useCommandMenuStore((state) => state.isOpen);
  const open = useCommandMenuStore((state) => state.open);

  React.useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        (event.metaKey || event.ctrlKey) &&
        event.key.toLocaleLowerCase() === COMMAND_MENU_SHORTCUT_KEY
      ) {
        event.preventDefault();
        open();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  if (!isOpen || typeof document === "undefined") {
    return null;
  }

  // Mounted only while open: search state resets on every open, and the
  // dialog sits in the modal focus stack exactly as long as it is shown.
  return <CommandMenuDialog />;
}

function CommandMenuDialog() {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { backend, orgId } = useActiveBackend();
  const close = useCommandMenuStore((state) => state.close);
  const [query, setQuery] = React.useState(EMPTY_QUERY);
  const [activeIndex, setActiveIndex] = React.useState(0);
  const inputRef = React.useRef<HTMLInputElement>(null);
  const optionRefs = React.useRef(new Map<string, HTMLElement>());
  const isSidebarRailHidden = useBreakpoint(SIDEBAR_RAIL_COLLAPSE_MAX_WIDTH);
  // Becomes the topmost modal, so a modal under it (the phone sidebar drawer)
  // stops pulling focus back, and returns focus to its opener on close. It
  // paints on the elevated z-70 layer, so it owns focus like one.
  const focus = useModalFocus({ elevated: true });

  // Escape closes the modal from any element inside it, not only the input.
  useCloseOnEscape(true, close);

  // Runs after useModalFocus registered this dialog, so no modal underneath
  // takes the focus back.
  React.useEffect(() => {
    inputRef.current?.focus();
  }, []);

  const { data: activeConversation } = useActiveConversation();
  const turnIntoProject = useTurnIntoProjectCommand(activeConversation);
  const agentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const canManageOrgProfiles = useCanManageOrgProfiles();
  const providerConnectionsAvailable =
    canManageOrgProfiles &&
    (backend.kind === "local" || (backend.kind === "cloud" && !!orgId));

  // Inside a flavor the menu can switch to the others, like the switcher
  // beside the logo. Code and the build's own path have neither.
  const activeFlavor = getActiveFlavor();
  const enabledFlavors = useEnabledFlavors().data;
  const flavorSwitches = React.useMemo(
    () =>
      activeFlavor?.conversationFlavor
        ? FLAVORS.filter(
            (flavor) =>
              flavor.id !== activeFlavor.id &&
              enabledFlavors?.includes(flavor.id),
          ).map((flavor) => ({
            id: flavor.id,
            title: `${t(I18nKey.FLAVOR$SWITCH_TO)} ${t(flavor.nameKey)}`,
            description: t(flavor.descriptionKey),
            icon: <flavor.icon size={18} />,
            perform: () => window.location.assign(getFlavorEntryPath(flavor)),
          }))
        : [],
    [activeFlavor, enabledFlavors, t],
  );

  const items = React.useMemo(
    () =>
      createCommandMenuItems({
        toggleSidebar: () => useSidebarStore.getState().toggleCollapsed(),
        backendKind: backend.kind,
        includeDesktopSidebarToggle: !isSidebarRailHidden,
        turnIntoProject,
        agentProfilesAvailable,
        providerConnectionsAvailable,
        flavorSwitches,
      }),
    [
      flavorSwitches,
      agentProfilesAvailable,
      backend.kind,
      isSidebarRailHidden,
      providerConnectionsAvailable,
      turnIntoProject,
    ],
  );

  const filteredItems = React.useMemo(
    () =>
      items.filter((item) =>
        matchesQuery({ item, query, translate: (key) => t(key) }),
      ),
    [items, query, t],
  );

  React.useEffect(() => {
    setActiveIndex((currentIndex) => {
      if (filteredItems.length === 0) {
        return EMPTY_RESULTS_ACTIVE_INDEX;
      }
      return Math.min(Math.max(currentIndex, 0), filteredItems.length - 1);
    });
  }, [filteredItems.length]);

  React.useEffect(() => {
    const activeItem = filteredItems[activeIndex];
    if (!activeItem) {
      return;
    }

    const activeNode = optionRefs.current.get(activeItem.id);
    if (typeof activeNode?.scrollIntoView === "function") {
      activeNode.scrollIntoView({
        block: "nearest",
      });
    }
  }, [activeIndex, filteredItems]);

  const runItem = React.useCallback(
    (item: CommandMenuItemDefinition | undefined) => {
      if (!item) {
        return;
      }

      close();
      if (item.to) {
        navigate(item.to);
        return;
      }
      item.perform?.();
    },
    [close, navigate],
  );

  const handleInputKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.key === COMMAND_MENU_ARROW_DOWN_KEY) {
      event.preventDefault();
      setActiveIndex((index) =>
        filteredItems.length === 0 ? index : (index + 1) % filteredItems.length,
      );
      return;
    }

    if (event.key === COMMAND_MENU_ARROW_UP_KEY) {
      event.preventDefault();
      setActiveIndex((index) =>
        filteredItems.length === 0
          ? index
          : (index - 1 + filteredItems.length) % filteredItems.length,
      );
      return;
    }

    if (event.key === COMMAND_MENU_ENTER_KEY) {
      event.preventDefault();
      runItem(filteredItems[activeIndex]);
    }
  };

  const activeItem = filteredItems[activeIndex];

  return (
    <AppearancePortal>
      {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- role=dialog owns its focus trap; see useModalFocus. */}
      <div
        ref={focus.rootRef}
        className="fixed inset-0 z-70 flex items-start justify-center px-3 outline-none command-menu-overlay sm:px-6"
        data-testid={COMMAND_MENU_TEST_ID}
        role="dialog"
        aria-modal="true"
        aria-label={t(I18nKey.COMMAND_MENU$ARIA_LABEL)}
        tabIndex={-1}
        onFocus={focus.onFocus}
        onKeyDown={focus.onKeyDown}
      >
        <button
          type="button"
          className="absolute inset-0 cursor-default bg-black/65 command-menu-backdrop"
          aria-label={t(I18nKey.COMMAND_MENU$CLOSE_LABEL)}
          onClick={close}
        />
        <div
          className={cn(
            "relative flex w-full max-w-2xl flex-col overflow-hidden rounded-2xl",
            "border border-border bg-surface",
            "command-menu-panel",
          )}
        >
          <div className="relative flex items-center gap-3 border-b border-border px-4 py-3">
            <Search className="size-5 shrink-0 text-text-dim" />
            <input
              ref={inputRef}
              id={COMMAND_MENU_SEARCH_INPUT_ID}
              className="h-11 min-w-0 flex-1 bg-transparent text-base text-contrast outline-none placeholder:text-text-dim"
              placeholder={t(I18nKey.COMMAND_MENU$PLACEHOLDER)}
              aria-label={t(I18nKey.COMMAND_MENU$SEARCH_LABEL)}
              role="combobox"
              aria-expanded="true"
              aria-controls={COMMAND_MENU_LISTBOX_ID}
              aria-activedescendant={
                activeItem ? getOptionId(activeItem) : undefined
              }
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={handleInputKeyDown}
            />
            {query ? (
              <button
                type="button"
                className="inline-flex size-8 items-center justify-center rounded-lg text-muted hover:bg-surface-raised hover:text-contrast"
                aria-label={t(I18nKey.COMMAND_MENU$CLEAR_SEARCH_LABEL)}
                onClick={() => {
                  setQuery(EMPTY_QUERY);
                  inputRef.current?.focus();
                }}
              >
                <X className="size-4" />
              </button>
            ) : null}
            <kbd className="hidden rounded-md border border-border bg-surface-deep dark:bg-black/25 px-2 py-1 command-menu-label font-semibold uppercase text-muted dark:text-text-dim sm:inline-flex">
              {t(getCommandMenuShortcutKey())}
            </kbd>
          </div>

          <div
            id={COMMAND_MENU_LISTBOX_ID}
            role="listbox"
            className="relative min-h-0 flex-1 overflow-y-auto px-2 py-2 custom-scrollbar"
          >
            {filteredItems.length === 0 ? (
              <div className="flex flex-col items-center justify-center gap-2 px-6 py-16 text-center">
                <div className="flex size-11 items-center justify-center rounded-2xl border border-dashed border-border text-text-dim">
                  <Search className="size-5" />
                </div>
                <p className="text-sm font-medium text-contrast">
                  {t(I18nKey.COMMAND_MENU$NO_RESULTS_TITLE)}
                </p>
                <p className="max-w-sm text-xs leading-5 text-muted">
                  {t(I18nKey.COMMAND_MENU$NO_RESULTS_DESCRIPTION)}
                </p>
              </div>
            ) : (
              COMMAND_MENU_GROUP_ORDER.map((groupId) => {
                const groupItems = filteredItems.filter(
                  (item) => item.group === groupId,
                );

                if (groupItems.length === 0) {
                  return null;
                }

                return (
                  <section key={groupId} className="py-1">
                    <div className="px-3 pb-1 pt-2 command-menu-label font-semibold uppercase text-text-dim">
                      {t(COMMAND_MENU_GROUP_LABELS[groupId])}
                    </div>
                    <div className="space-y-1">
                      {groupItems.map((item) => {
                        const itemIndex = filteredItems.indexOf(item);
                        const isActive = itemIndex === activeIndex;
                        const to = item.to;

                        const assignRef = (node: HTMLElement | null) => {
                          if (node) {
                            optionRefs.current.set(item.id, node);
                          } else {
                            optionRefs.current.delete(item.id);
                          }
                        };

                        const optionClassName = cn(
                          "group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors duration-150",
                          isActive
                            ? "bg-contrast/[0.09] text-contrast command-menu-active-option"
                            : "text-muted hover:bg-contrast/[0.05] hover:text-contrast",
                        );

                        const content = (
                          <>
                            <span
                              className={cn(
                                "flex size-9 shrink-0 items-center justify-center rounded-lg border transition-colors duration-150",
                                isActive
                                  ? "border-accent bg-accent/15 text-contrast"
                                  : "border-border bg-black/15 text-text-dim group-hover:text-contrast",
                              )}
                              aria-hidden="true"
                            >
                              {item.icon}
                            </span>
                            <span className="min-w-0 flex-1">
                              <span className="block truncate text-sm font-medium text-current">
                                {commandMenuItemCopy(
                                  item.title,
                                  item.titleKey,
                                  t,
                                )}
                              </span>
                              <span className="mt-0.5 block truncate text-xs text-text-dim">
                                {commandMenuItemCopy(
                                  item.description,
                                  item.descriptionKey,
                                  t,
                                )}
                              </span>
                            </span>
                            <span className="hidden shrink-0 rounded-md border border-border px-2 py-1 command-menu-result-hint font-semibold uppercase text-text-dim sm:inline-flex">
                              {to
                                ? t(I18nKey.COMMAND_MENU$GO_HINT)
                                : t(I18nKey.COMMAND_MENU$RUN_HINT)}
                            </span>
                          </>
                        );

                        if (to) {
                          return (
                            <a
                              key={item.id}
                              ref={assignRef}
                              id={getOptionId(item)}
                              href={buildAgentCanvasPath(to)}
                              role="option"
                              aria-selected={isActive}
                              onMouseEnter={() => setActiveIndex(itemIndex)}
                              onClick={(event) => {
                                if (
                                  event.metaKey ||
                                  event.ctrlKey ||
                                  event.shiftKey ||
                                  event.altKey
                                ) {
                                  return;
                                }
                                event.preventDefault();
                                runItem(item);
                              }}
                              className={optionClassName}
                            >
                              {content}
                            </a>
                          );
                        }

                        return (
                          <button
                            key={item.id}
                            ref={assignRef}
                            id={getOptionId(item)}
                            type="button"
                            role="option"
                            aria-selected={isActive}
                            onMouseEnter={() => setActiveIndex(itemIndex)}
                            onClick={() => runItem(item)}
                            className={optionClassName}
                          >
                            {content}
                          </button>
                        );
                      })}
                    </div>
                  </section>
                );
              })
            )}
          </div>

          <div className="border-t border-border px-4 py-2.5 command-menu-footer text-text-dim">
            {t(I18nKey.COMMAND_MENU$FOOTER_HINT)}
          </div>
        </div>
      </div>
    </AppearancePortal>
  );
}
