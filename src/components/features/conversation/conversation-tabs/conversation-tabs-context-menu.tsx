import React, { useLayoutEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { ContextMenu } from "#/ui/context-menu";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { clampLeftToViewport } from "#/hooks/use-popover-fixed-placement";
import { useConversationId } from "#/hooks/use-conversation-id";
import { useConversationLocalStorageState } from "#/utils/conversation-local-storage";
import {
  useConversationStore,
  type ConversationTab,
} from "#/stores/conversation-store";
import { I18nKey } from "#/i18n/declaration";
import {
  AppWindow,
  FolderKanban,
  Gauge,
  Globe,
  List,
  ListTodo,
  Sheet,
  SquareChevronRight,
} from "lucide-react";
import { LuFileDiff } from "react-icons/lu";
import DocumentIcon from "#/icons/document.svg?react";
import PillIcon from "#/icons/pill.svg?react";
import PillFillIcon from "#/icons/pill-fill.svg?react";
import DoubleCheckIcon from "#/icons/double-check.svg?react";
import { useTaskList } from "#/hooks/use-task-list";
import { useConversationProjectId } from "#/hooks/query/use-conversation-project";
import { useSelectConversationTab } from "#/hooks/use-select-conversation-tab";
import { activeFlavorHasPanel } from "#/flavors/registry";
import { useIsArchivedConversation } from "#/hooks/use-is-archived-conversation";
import { ArchivedDisabledTooltip } from "../../context-menu/archived-disabled-tooltip";
import { cn } from "#/utils/utils";
import {
  dropdownInstantColorClassName,
  dropdownMenuRowIconWrapperClassName,
} from "#/utils/dropdown-classes";
import { AppearancePortal } from "#/components/shared/appearance-portal";
import { useCanvasExtensionsRuntime } from "#/components/features/canvas-extensions/canvas-extensions-runtime";

/** Space between the trigger and the portaled menu. */
const MENU_GAP_PX = 8;

interface ConversationTabsContextMenuProps {
  isOpen: boolean;
  onClose: () => void;
  ignoreOutsideClickRef?: React.RefObject<HTMLElement | null>;
  /** Portal anchor so the menu is not clipped by drawer overflow. */
  anchorRef?: React.RefObject<HTMLElement | null>;
}

export function ConversationTabsContextMenu({
  isOpen,
  onClose,
  ignoreOutsideClickRef,
  anchorRef,
}: ConversationTabsContextMenuProps) {
  const ref = useClickOutsideElement<HTMLUListElement>(
    onClose,
    ignoreOutsideClickRef,
  );
  useCloseOnEscape(isOpen, onClose, anchorRef);
  const [portalStyle, setPortalStyle] = useState<{
    top?: number;
    bottom?: number;
    left: number;
  }>();

  useLayoutEffect(() => {
    if (!isOpen || !anchorRef?.current) {
      setPortalStyle(undefined);
      return undefined;
    }

    const updatePosition = () => {
      const rect = anchorRef.current?.getBoundingClientRect();
      if (!rect) return;

      // The menu's own box is only measurable once it has painted; the first
      // pass falls back to anchoring on the trigger, and the frame below
      // re-runs with real dimensions.
      const menuRect = ref.current?.getBoundingClientRect();

      const overflowsBelow =
        rect.bottom + MENU_GAP_PX + (menuRect?.height ?? 0) >
        window.innerHeight;

      setPortalStyle({
        // Flip above the trigger rather than clipping at the viewport bottom.
        ...(overflowsBelow
          ? { bottom: window.innerHeight - rect.top + MENU_GAP_PX }
          : { top: rect.bottom + MENU_GAP_PX }),
        // An embedded canvas can sit hard against the viewport's right edge,
        // where left-aligning on the trigger clips the labels and pin controls.
        left: clampLeftToViewport(rect.left, menuRect?.width ?? 0),
      });
    };

    updatePosition();
    const frame = window.requestAnimationFrame(updatePosition);
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [isOpen, anchorRef, ref]);
  const { t } = useTranslation("openhands");
  const { conversationId } = useConversationId();
  const {
    state,
    setUnpinnedTabs,
    setSelectedTab: setPersistedSelectedTab,
  } = useConversationLocalStorageState(conversationId);
  const { selectedTab, isRightPanelShown, setSelectedTab } =
    useConversationStore();

  const { navigateToTab } = useSelectConversationTab();

  const { hasTaskList } = useTaskList();
  const { conversationPanels } = useCanvasExtensionsRuntime();
  const isArchivedConversation = useIsArchivedConversation();

  const tabConfig = [
    {
      tab: "planner",
      icon: ListTodo,
      i18nKey: I18nKey.COMMON$PLANNER,
    },
    { tab: "files", icon: DocumentIcon, i18nKey: I18nKey.COMMON$FILES },
    {
      tab: "commits",
      icon: LuFileDiff,
      i18nKey: I18nKey.DIFF_VIEWER$COMMITS,
    },
    {
      tab: "terminal",
      icon: SquareChevronRight,
      i18nKey: I18nKey.COMMON$TERMINAL,
    },
    { tab: "browser", icon: Globe, i18nKey: I18nKey.COMMON$BROWSER },
    { tab: "usage", icon: Gauge, i18nKey: I18nKey.COMMON$USAGE },
  ];

  if (activeFlavorHasPanel("spreadsheet")) {
    tabConfig.unshift({
      tab: "spreadsheet",
      icon: Sheet,
      i18nKey: I18nKey.SPREADSHEET$TAB,
    });
  }
  if (activeFlavorHasPanel("findings")) {
    tabConfig.unshift({
      tab: "findings",
      icon: List,
      i18nKey: I18nKey.FLAVOR$CYBER_FINDINGS,
    });
  }

  const projectId = useConversationProjectId();
  if (projectId) {
    tabConfig.unshift({
      tab: "project",
      icon: FolderKanban,
      i18nKey: I18nKey.PROJECTS$PROJECT_TAB,
    });
  }

  if (hasTaskList) {
    tabConfig.unshift({
      tab: "tasklist",
      icon: DoubleCheckIcon,
      i18nKey: I18nKey.COMMON$TASK_LIST,
    });
  }

  const menuTabs = [
    ...tabConfig.map(({ tab, icon, i18nKey }) => ({
      tab,
      icon,
      label: t(i18nKey),
    })),
    ...conversationPanels.map((panel) => ({
      tab: panel.tab,
      icon: AppWindow,
      label: panel.title,
    })),
  ];

  const handleOpenTab = (tab: string) => {
    if (isArchivedConversation) {
      return;
    }
    navigateToTab(tab as ConversationTab);
    onClose();
  };

  const handlePinToggle = (tab: string, e: React.MouseEvent) => {
    if (isArchivedConversation) {
      e.preventDefault();
      e.stopPropagation();
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    if (state.unpinnedTabs.includes(tab)) {
      setUnpinnedTabs(state.unpinnedTabs.filter((item) => item !== tab));
    } else {
      const newUnpinnedTabs = [...state.unpinnedTabs, tab];
      setUnpinnedTabs(newUnpinnedTabs);

      if (selectedTab === tab && isRightPanelShown) {
        const nextPinnedTab = menuTabs.find(
          ({ tab: tabKey }) =>
            tabKey !== tab && !newUnpinnedTabs.includes(tabKey),
        );

        if (nextPinnedTab) {
          setSelectedTab(nextPinnedTab.tab as ConversationTab);
          setPersistedSelectedTab(nextPinnedTab.tab as ConversationTab);
        }
      }
    }
  };

  if (!isOpen) return null;

  const isPortaled = Boolean(anchorRef?.current && portalStyle);

  const menu = (
    <ContextMenu
      ref={ref}
      theme={isPortaled ? "popover" : "default"}
      position={isPortaled ? "none" : "bottom"}
      alignment={isPortaled ? "none" : "left"}
      spacing={isPortaled ? "none" : "default"}
      className={cn("z-9999 w-fit", isPortaled ? "mt-0" : "mt-2")}
    >
      {menuTabs.map(({ tab, icon: Icon, label }) => {
        const pinned = !state.unpinnedTabs.includes(tab);
        return (
          <li key={tab} className="list-none">
            <ArchivedDisabledTooltip isDisabled={isArchivedConversation}>
              <div
                className={cn(
                  "group flex h-7.5 w-full min-w-0 items-stretch rounded",
                  !isArchivedConversation && "hover:bg-interactive-hover",
                  isArchivedConversation && "opacity-50",
                )}
              >
                <button
                  type="button"
                  data-testid={`conversation-tabs-menu-open-${tab}`}
                  disabled={isArchivedConversation}
                  className={cn(
                    "flex min-w-0 flex-1 items-center gap-2 rounded-l p-2 text-start text-contrast",
                    dropdownInstantColorClassName,
                    isArchivedConversation
                      ? "cursor-not-allowed"
                      : "cursor-pointer",
                  )}
                  onClick={() => handleOpenTab(tab)}
                >
                  <span
                    className={dropdownMenuRowIconWrapperClassName}
                    aria-hidden
                  >
                    <Icon className="h-4 w-4" />
                  </span>
                  <span className="text-sm">{label}</span>
                </button>
                <button
                  type="button"
                  data-testid={`conversation-tabs-menu-pin-${tab}`}
                  disabled={isArchivedConversation}
                  className={cn(
                    "flex shrink-0 items-center justify-center rounded-r px-2 text-contrast",
                    dropdownInstantColorClassName,
                    isArchivedConversation
                      ? "cursor-not-allowed"
                      : "cursor-pointer hover:bg-contrast/10",
                  )}
                  aria-pressed={pinned}
                  aria-label={
                    pinned
                      ? t(I18nKey.CONVERSATION$UNPIN_TAB)
                      : t(I18nKey.CONVERSATION$PIN_TAB)
                  }
                  onClick={(e) => handlePinToggle(tab, e)}
                >
                  {pinned ? (
                    <span
                      className={cn(
                        "-mr-1.25 ml-auto",
                        dropdownMenuRowIconWrapperClassName,
                      )}
                      aria-hidden
                    >
                      <PillFillIcon className="h-7 w-7" />
                    </span>
                  ) : (
                    <span
                      className={cn(
                        "ml-auto",
                        dropdownMenuRowIconWrapperClassName,
                      )}
                      aria-hidden
                    >
                      <PillIcon className="h-4.5 w-4.5" />
                    </span>
                  )}
                </button>
              </div>
            </ArchivedDisabledTooltip>
          </li>
        );
      })}
    </ContextMenu>
  );

  if (isPortaled && portalStyle && typeof document !== "undefined") {
    return (
      <AppearancePortal>
        <div
          className="fixed z-9999 top-(--tabs-menu-top) bottom-(--tabs-menu-bottom) left-(--tabs-menu-left)"
          style={
            {
              "--tabs-menu-top":
                portalStyle.top === undefined
                  ? undefined
                  : `${portalStyle.top}px`,
              "--tabs-menu-bottom":
                portalStyle.bottom === undefined
                  ? undefined
                  : `${portalStyle.bottom}px`,
              "--tabs-menu-left": `${portalStyle.left}px`,
            } as React.CSSProperties
          }
        >
          {menu}
        </div>
      </AppearancePortal>
    );
  }

  return menu;
}
