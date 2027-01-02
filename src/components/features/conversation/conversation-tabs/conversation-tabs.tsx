import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
} from "react";
import { useTranslation } from "react-i18next";
import { LayoutGroup } from "framer-motion";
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
import DoubleCheckIcon from "#/icons/double-check.svg?react";
import { EllipsisButton } from "#/components/features/conversation-panel/ellipsis-button";
import { cn } from "#/utils/utils";
import { useConversationLocalStorageState } from "#/utils/conversation-local-storage";
import { useCanvasExtensionsRuntime } from "#/components/features/canvas-extensions/canvas-extensions-runtime";
import { CONVERSATION_TAB_LABEL_KEYS } from "./conversation-tab-ids";
import { ConversationTabNav } from "./conversation-tab-nav";
import { DrawerVSCodeLink } from "./drawer-vscode-link";
import { ChatActionTooltip } from "../../chat/chat-action-tooltip";
import { I18nKey } from "#/i18n/declaration";
import { useConversationStore } from "#/stores/conversation-store";
import { getActiveFlavor, getFlavorConversationTabs } from "#/flavors/registry";
import type { FlavorPanel } from "#/flavors/types";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { ConversationTabsContextMenu } from "./conversation-tabs-context-menu";
import { useConversationId } from "#/hooks/use-conversation-id";
import { useSelectConversationTab } from "#/hooks/use-select-conversation-tab";
import { useTaskList } from "#/hooks/use-task-list";
import { useConversationProjectId } from "#/hooks/query/use-conversation-project";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useHandleBuildPlanClick } from "#/hooks/use-handle-build-plan-click";
import { useAgentState, usePlanningAgentState } from "#/hooks/use-agent-state";
import { AgentState } from "#/types/agent-state";
import { Typography } from "#/ui/typography";
import { mobileTopBarIconClassName } from "#/utils/mobile-top-bar-icon-button-classes";

const FLAVOR_PANEL_ICONS: Record<FlavorPanel, typeof Sheet> = {
  spreadsheet: Sheet,
  findings: List,
};

export function ConversationTabs({
  variant = "default",
  isPanelResizing = false,
}: {
  variant?: "default" | "compact";
  /** True while the desktop drawer gripper is being dragged. */
  isPanelResizing?: boolean;
}) {
  const { conversationId } = useConversationId();
  const { data: conversation } = useActiveConversation();
  const { setSelectedTab, planContent } = useConversationStore();

  const [isMenuOpen, setIsMenuOpen] = useState(false);

  const { state: persistedState } =
    useConversationLocalStorageState(conversationId);

  const { hasTaskList } = useTaskList();
  const projectId = useConversationProjectId();
  const { backend } = useActiveBackend();
  const { conversationPanels } = useCanvasExtensionsRuntime();

  const { handleBuildPlanClick } = useHandleBuildPlanClick();
  const { curAgentState } = useAgentState();
  const { isPlanningAgentRunning } = usePlanningAgentState();

  const {
    selectTab,
    isTabActive,
    onTabChange,
    selectedTab,
    isRightPanelShown,
  } = useSelectConversationTab();

  // Restore the most-recently-used tab from localStorage so users don't
  // lose their tab selection across reloads.
  //
  // Note: we deliberately do NOT mirror `rightPanelShown` from
  // localStorage. The drawer's open/closed state is session-only — see
  // the comment in `useConversationStore` and the schema note in
  // `conversation-local-storage.ts` for the rationale.
  useEffect(() => {
    setSelectedTab(persistedState.selectedTab);
  }, [setSelectedTab, persistedState.selectedTab]);

  useEffect(() => {
    const handlePanelVisibilityChange = () => {
      if (isRightPanelShown) {
        // If no tab is selected, default to files tab
        if (!selectedTab) {
          onTabChange("files");
        }
      }
    };

    handlePanelVisibilityChange();
  }, [isRightPanelShown, selectedTab, onTabChange]);

  const { t, i18n } = useTranslation("openhands");

  // `files` is intentionally the leftmost of the conversation's own tabs —
  // it's the primary entry point for inspecting agent output (workspace
  // files + git diff). Only a project conversation's Project tab precedes it.
  const tabs = [
    {
      tabValue: "files",
      isActive: isTabActive("files"),
      icon: DocumentIcon,
      onClick: () => selectTab("files"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.files),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.files),
      label: t(CONVERSATION_TAB_LABEL_KEYS.files),
    },
    {
      tabValue: "commits",
      isActive: isTabActive("commits"),
      icon: LuFileDiff,
      onClick: () => selectTab("commits"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.commits),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.commits),
      label: t(CONVERSATION_TAB_LABEL_KEYS.commits),
    },
    {
      tabValue: "planner",
      isActive: isTabActive("planner"),
      icon: ListTodo,
      onClick: () => selectTab("planner"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.planner),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.planner),
      label: t(CONVERSATION_TAB_LABEL_KEYS.planner),
    },
    {
      tabValue: "terminal",
      isActive: isTabActive("terminal"),
      icon: SquareChevronRight,
      onClick: () => selectTab("terminal"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.terminal),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.terminal),
      label: t(CONVERSATION_TAB_LABEL_KEYS.terminal),
      className: "pl-2",
    },
    {
      tabValue: "browser",
      isActive: isTabActive("browser"),
      icon: Globe,
      onClick: () => selectTab("browser"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.browser),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.browser),
      label: t(CONVERSATION_TAB_LABEL_KEYS.browser),
    },
    {
      tabValue: "usage",
      isActive: isTabActive("usage"),
      icon: Gauge,
      onClick: () => selectTab("usage"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.usage),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.usage),
      label: t(CONVERSATION_TAB_LABEL_KEYS.usage),
    },
  ];

  for (const panel of [...(getActiveFlavor()?.panels ?? [])].reverse()) {
    // The flavor's own panel comes before the general tabs.
    tabs.unshift({
      tabValue: panel,
      isActive: isTabActive(panel),
      icon: FLAVOR_PANEL_ICONS[panel],
      onClick: () => selectTab(panel),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS[panel]),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS[panel]),
      label: t(CONVERSATION_TAB_LABEL_KEYS[panel]),
    });
  }

  if (projectId) {
    // In a project conversation the project leads: it is what the user
    // glances at between messages, and it must not fall into the overflow.
    tabs.unshift({
      tabValue: "project",
      isActive: isTabActive("project"),
      icon: FolderKanban,
      onClick: () => selectTab("project"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.project),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.project),
      label: t(CONVERSATION_TAB_LABEL_KEYS.project),
    });
  }

  if (hasTaskList) {
    // Insert after the file-related tabs.
    tabs.splice(tabs.findIndex((tab) => tab.tabValue === "commits") + 1, 0, {
      tabValue: "tasklist",
      isActive: isTabActive("tasklist"),
      icon: DoubleCheckIcon,
      onClick: () => selectTab("tasklist"),
      tooltipContent: t(CONVERSATION_TAB_LABEL_KEYS.tasklist),
      tooltipAriaLabel: t(CONVERSATION_TAB_LABEL_KEYS.tasklist),
      label: t(CONVERSATION_TAB_LABEL_KEYS.tasklist),
    });
  }

  for (const panel of conversationPanels) {
    tabs.push({
      tabValue: panel.tab,
      isActive: isTabActive(panel.tab),
      icon: AppWindow,
      onClick: () => selectTab(panel.tab),
      tooltipContent: panel.title,
      tooltipAriaLabel: panel.title,
      label: panel.title,
    });
  }

  // A flavor's conversation has a short list of tabs of its own.
  const flavorTabs = getFlavorConversationTabs(
    conversation?.selected_repository,
  );

  // Pinned tabs always show in the bar. Unpinned tabs stay hidden unless the
  // user has that tab selected — then it appears while active so the bar
  // matches the open panel.
  const visibleTabs = tabs.filter((tab) => {
    if (flavorTabs && !flavorTabs.has(tab.tabValue)) return false;
    if (!persistedState.unpinnedTabs.includes(tab.tabValue)) return true;
    return selectedTab === tab.tabValue;
  });

  const unpinnedSignature = persistedState.unpinnedTabs.join(",");

  const isAgentRunning =
    curAgentState === AgentState.RUNNING ||
    curAgentState === AgentState.LOADING ||
    isPlanningAgentRunning;
  const isBuildDisabled = isAgentRunning || !planContent;

  const tabsRowInnerRef = useRef<HTMLDivElement>(null);
  const measureRowRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const vscodeButtonRef = useRef<HTMLDivElement>(null);
  const anchorRef = useRef<HTMLButtonElement>(null);
  const [inlineTabCount, setInlineTabCount] = useState(visibleTabs.length);

  useLayoutEffect(() => {
    const rowInner = tabsRowInnerRef.current;
    const measureRow = measureRowRef.current;
    const menuEl = menuRef.current;
    const vscodeEl = vscodeButtonRef.current;
    if (!rowInner || !measureRow || !menuEl || !vscodeEl) return undefined;

    const measure = () => {
      const measureButtons = measureRow.querySelectorAll<HTMLButtonElement>(
        '[data-tab-measure="true"]',
      );
      const tabCount = measureButtons.length;

      const rowWidth = rowInner.getBoundingClientRect().width;
      if (rowWidth === 0) {
        setInlineTabCount(tabCount);
        return;
      }

      const widths = Array.from(measureButtons).map(
        (button) => button.getBoundingClientRect().width,
      );

      if (widths.length !== tabCount || tabCount === 0) {
        setInlineTabCount(Math.max(0, tabCount));
        return;
      }

      const menuWidth = menuEl.getBoundingClientRect().width;
      const vscodeWidth = vscodeEl.getBoundingClientRect().width;
      const gapCss =
        getComputedStyle(rowInner).columnGap || getComputedStyle(rowInner).gap;
      const gapPx = parseFloat(gapCss) || 6;

      let nextCount = 0;
      for (let k = tabCount; k >= 0; k -= 1) {
        let total = menuWidth + vscodeWidth;
        for (let i = 0; i < k; i += 1) {
          total += widths[i] ?? 0;
        }
        if (k > 0) {
          total += k * gapPx;
        }
        if (total <= rowWidth + 0.5) {
          nextCount = k;
          break;
        }
      }

      setInlineTabCount((prev) => (prev === nextCount ? prev : nextCount));
    };

    measure();
    if (typeof ResizeObserver === "undefined") return undefined;
    const ro = new ResizeObserver(measure);
    ro.observe(rowInner);
    // The editor button's presence is resolved asynchronously (the hook probes
    // /api/vscode/status), and it sits inside an `ml-auto shrink-0` wrapper, so
    // it appearing or disappearing does not change `rowInner`'s own box and
    // would not otherwise re-measure. Its width is folded into the fit
    // calculation above, so a stale value permanently costs an inline tab.
    ro.observe(vscodeEl);
    return () => ro.disconnect();
  }, [
    unpinnedSignature,
    visibleTabs.length,
    hasTaskList,
    backend.kind,
    selectedTab,
    isRightPanelShown,
    i18n.language,
  ]);

  const safeInlineTabCount = Math.min(inlineTabCount, visibleTabs.length);
  const initialInlineTabs = visibleTabs.slice(0, safeInlineTabCount);
  const selectedVisibleTab = visibleTabs.find(
    (tab) => tab.tabValue === selectedTab,
  );
  const inlineTabs =
    safeInlineTabCount > 0 &&
    selectedVisibleTab &&
    !initialInlineTabs.some((tab) => tab.tabValue === selectedTab)
      ? [
          ...initialInlineTabs.slice(0, safeInlineTabCount - 1),
          selectedVisibleTab,
        ]
      : initialInlineTabs;

  // Roving tabindex: the strip is a single tab stop. It sits on the selected
  // tab — drawer open or not, since the strip stays in the accessibility tree
  // while the drawer is collapsed — until the user arrows elsewhere.
  const selectedTabIndex = inlineTabs.findIndex(
    (tab) => tab.tabValue === selectedTab,
  );
  const [rovingTabIndex, setRovingTabIndex] = useState(0);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => {
    if (selectedTabIndex >= 0) setRovingTabIndex(selectedTabIndex);
  }, [selectedTabIndex]);

  const tabStopIndex = Math.min(
    rovingTabIndex,
    Math.max(inlineTabs.length - 1, 0),
  );

  // Arrow keys move focus only; Enter/Space still activate, which keeps the
  // drawer from thrashing through tabs as the user scans the strip.
  const handleTabKeyDown = (
    event: KeyboardEvent<HTMLButtonElement>,
    index: number,
  ) => {
    const lastIndex = inlineTabs.length - 1;
    if (lastIndex < 0) return;

    let nextIndex: number;
    if (event.key === "ArrowRight") {
      nextIndex = index === lastIndex ? 0 : index + 1;
    } else if (event.key === "ArrowLeft") {
      nextIndex = index === 0 ? lastIndex : index - 1;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = lastIndex;
    } else {
      return;
    }

    event.preventDefault();
    setRovingTabIndex(nextIndex);
    tabRefs.current[nextIndex]?.focus();
  };

  return (
    <>
      <div
        className={cn(
          "relative w-full min-w-0",
          variant === "compact"
            ? "flex h-full min-h-0 items-center py-0 pl-0 pr-1"
            : "min-h-10 p-1",
        )}
      >
        <div
          ref={measureRowRef}
          aria-hidden
          className="pointer-events-none absolute top-0 conversation-tabs-measure-offset flex flex-nowrap items-center gap-1.5"
        >
          {visibleTabs.map(
            (
              {
                tabValue,
                icon,
                isActive,
                tooltipContent,
                tooltipAriaLabel,
                label,
                className: tabClassName,
              },
              index,
            ) => (
              <ChatActionTooltip
                key={`measure-${tabValue}-${index}`}
                tooltip={tooltipContent}
                ariaLabel={tooltipAriaLabel}
              >
                <ConversationTabNav
                  tabValue={tabValue}
                  icon={icon}
                  onClick={() => {}}
                  isActive={isActive}
                  label={label}
                  className={cn(tabClassName, "shrink-0")}
                  measureOnly
                />
              </ChatActionTooltip>
            ),
          )}
        </div>
        <div
          ref={tabsRowInnerRef}
          className="flex w-full min-w-0 flex-nowrap items-center justify-start"
        >
          <div className="flex min-w-0 flex-1 items-center justify-start overflow-hidden">
            <div className="flex w-fit max-w-full min-w-0 items-center gap-1.5">
              <LayoutGroup id="conversation-drawer-tabs">
                <div
                  // A narrow drawer can push every tab into the overflow menu,
                  // and a tablist owning no tabs is not a tablist.
                  role={inlineTabs.length > 0 ? "tablist" : undefined}
                  aria-label={t(I18nKey.CONVERSATION$TABS_LABEL)}
                  className="flex w-fit max-w-full min-w-0 flex-nowrap items-center gap-1.5 overflow-x-hidden"
                >
                  {inlineTabs.map(
                    (
                      {
                        tabValue,
                        icon,
                        onClick,
                        isActive,
                        tooltipContent,
                        tooltipAriaLabel,
                        label,
                        className: tabClassName,
                      },
                      index,
                    ) => (
                      <ChatActionTooltip
                        key={`${tabValue}-${index}`}
                        tooltip={tooltipContent}
                        ariaLabel={tooltipAriaLabel}
                      >
                        <ConversationTabNav
                          tabValue={tabValue}
                          icon={icon}
                          onClick={onClick}
                          isActive={isActive}
                          isSelected={selectedTab === tabValue}
                          label={label}
                          className={cn(tabClassName, "shrink-0")}
                          suppressLayoutAnimation={isPanelResizing}
                          tabIndex={index === tabStopIndex ? 0 : -1}
                          onKeyDown={(event) => handleTabKeyDown(event, index)}
                          buttonRef={(node) => {
                            tabRefs.current[index] = node;
                          }}
                        />
                      </ChatActionTooltip>
                    ),
                  )}
                </div>
              </LayoutGroup>
              <div ref={menuRef} className="relative shrink-0">
                <EllipsisButton
                  ref={anchorRef}
                  onClick={() => setIsMenuOpen(!isMenuOpen)}
                  ariaLabel={t(I18nKey.CONVERSATION$CUSTOMIZE_TABS)}
                  iconClassName={
                    variant === "compact"
                      ? mobileTopBarIconClassName
                      : undefined
                  }
                />
                <ConversationTabsContextMenu
                  isOpen={isMenuOpen}
                  onClose={() => setIsMenuOpen(false)}
                  ignoreOutsideClickRef={anchorRef}
                  anchorRef={anchorRef}
                />
              </div>
            </div>
          </div>
          {/* The ref'd wrapper must stay mounted — the overflow measurement
              effect above bails if it's missing. */}
          <div ref={vscodeButtonRef} className="ml-auto shrink-0 pr-1">
            {/* A flavor's conversations are not for editing code by hand. */}
            {getActiveFlavor()?.conversationFlavor ? null : (
              <DrawerVSCodeLink />
            )}
          </div>
        </div>
      </div>
      {isTabActive("planner") && variant !== "compact" && (
        <div
          className={cn(
            "flex h-10 min-h-10 shrink-0 items-center border-t border-border pl-2.5 pr-1",
          )}
        >
          <button
            type="button"
            onClick={handleBuildPlanClick}
            disabled={isBuildDisabled}
            className={cn(
              "flex h-5 min-w-17 items-center justify-center rounded bg-contrast px-2 transition-opacity",
              isBuildDisabled
                ? "cursor-not-allowed opacity-50"
                : "cursor-pointer hover:opacity-90",
            )}
            data-testid="planner-tab-build-button"
          >
            <Typography.Text
              size="2xs"
              leading="5"
              className="text-contrast-foreground"
            >
              {/* eslint-disable-next-line i18next/no-literal-string */}
              {t(I18nKey.COMMON$BUILD)} ⌘↩
            </Typography.Text>
          </button>
        </div>
      )}
    </>
  );
}
