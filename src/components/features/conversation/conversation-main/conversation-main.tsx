import {
  lazy,
  Suspense,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
  type CSSProperties,
} from "react";
import { FileText, MessageSquare } from "lucide-react";
import { useTranslation } from "react-i18next";
import { cn } from "#/utils/utils";
import { ChatActionTooltip } from "#/components/features/chat/chat-action-tooltip";
import BlockDrawerLeftIcon from "#/icons/block-drawer-left.svg?react";
import { mobileTopBarIconButtonClassName } from "#/utils/mobile-top-bar-icon-button-classes";
import { ChatInterfaceWrapper } from "./chat-interface-wrapper";
import { ConversationTabContent } from "../conversation-tabs/conversation-tab-content/conversation-tab-content";
import { ConversationNameWithStatus } from "../conversation-name-with-status";
import { ConversationTabs } from "../conversation-tabs/conversation-tabs";
import { ResizeHandle } from "../../../ui/resize-handle";
import { useResizablePanels } from "#/hooks/use-resizable-panels";
import { useConversationStore } from "#/stores/conversation-store";
import { AUTOMATION_SETUP_SHOW_AGENT_EVENT } from "#/components/features/automations/setup/automation-setup-agent-request";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { consumeAutomationSetupHandoff } from "#/api/automation-setup-handoff-store";
import { getAutomationFormSession } from "#/api/automation-form-session";
import type { AutomationSetupDraft } from "#/api/automation-setup-types";
import { useConversationId } from "#/hooks/use-conversation-id";
import {
  useBreakpoint,
  SIDEBAR_RAIL_COLLAPSE_MAX_WIDTH,
} from "#/hooks/use-breakpoint";
import { SidebarMobileMenuToggle } from "#/components/features/sidebar/sidebar-mobile-menu-toggle";
import { useSidebarMobileNavOptional } from "#/components/features/sidebar/sidebar-mobile-nav-context";
import {
  type LeftEdgeSwipeDrag,
  useLeftEdgeSwipe,
} from "#/hooks/use-left-edge-swipe";
import { ConversationOverviewDrawer } from "../conversation-overview-drawer";
import { useConversationOverviewDrawerOptional } from "../conversation-overview-drawer-context";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { I18nKey } from "#/i18n/declaration";
import { hasAutomationSetupModeTag } from "#/utils/automation-draft-tags";

const AutomationSetupPanel = lazy(() =>
  import("#/components/features/automations/setup/automation-setup-panel").then(
    (module) => ({ default: module.AutomationSetupPanel }),
  ),
);

const BLANK_AUTOMATION_SETUP_DRAFT: AutomationSetupDraft = {
  prompt: "",
  kind: "prompt",
};

type MobileAutomationView = "form" | "conversation";

const MOBILE_AUTOMATION_VIEW_OPTIONS: {
  view: MobileAutomationView;
  labelKey: I18nKey;
  Icon: typeof FileText;
}[] = [
  {
    view: "form",
    labelKey: I18nKey.AUTOMATION_SETUP$VIEW_FORM,
    Icon: FileText,
  },
  {
    view: "conversation",
    labelKey: I18nKey.AUTOMATION_SETUP$VIEW_CONVERSATION,
    Icon: MessageSquare,
  },
];

function AutomationSetupDockedComposer({
  onTarget,
}: {
  onTarget: (element: HTMLDivElement | null) => void;
}) {
  return (
    <div className="automation-setup-scroll-gutter custom-scrollbar-always pointer-events-none absolute inset-0 z-20 overflow-y-scroll px-5 [&::-webkit-scrollbar-thumb]:bg-transparent">
      <div className="automation-setup-content relative mx-auto h-full w-full min-w-0">
        <div
          ref={onTarget}
          data-testid="automation-setup-docked-composer"
          className="automation-setup-composer-dock pointer-events-auto absolute inset-x-0 bottom-5 overflow-visible"
        />
      </div>
    </div>
  );
}

// Outside the app shell there is no drawer to drag.
const NO_DRAWER_DRAG: LeftEdgeSwipeDrag = {
  start: () => {},
  move: () => {},
  end: () => {},
  cancel: () => {},
};

function getDesktopTabPanelClass(isRightPanelShown: boolean) {
  return isRightPanelShown
    ? "translate-x-0 opacity-100"
    : "translate-x-full opacity-0";
}

export function ConversationMain({ children }: { children?: ReactNode } = {}) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useConversationId();
  const { data: conversation } = useActiveConversation();
  const isMobile = useBreakpoint();
  const isSidebarRailHidden = useBreakpoint(SIDEBAR_RAIL_COLLAPSE_MAX_WIDTH);
  const mobileNav = useSidebarMobileNavOptional();
  // Where the rail is hidden, a rightward swipe from the chat's left third
  // drags the drawer open as a one-handed alternative to the header menu
  // button, following the finger.
  const chatEdgeSwipeHandlers = useLeftEdgeSwipe({
    enabled: isSidebarRailHidden && mobileNav !== null,
    drag: mobileNav?.drawerDrag ?? NO_DRAWER_DRAG,
  });
  const { isRightPanelShown, setHasRightPanelToggled, setIsRightPanelShown } =
    useConversationStore();
  const [openedTabConversationId, setOpenedTabConversationId] = useState<
    string | null
  >(null);
  const shouldMountTabs =
    !children &&
    (isRightPanelShown || openedTabConversationId === conversationId);

  // Keep an opened panel mounted when collapsed, but defer it in the next chat.
  useEffect(() => {
    setOpenedTabConversationId((previous) =>
      !isMobile && isRightPanelShown
        ? conversationId
        : previous === conversationId
          ? previous
          : null,
    );
  }, [conversationId, isMobile, isRightPanelShown]);
  // Derived per conversation during render: holding it in state reset by an
  // effect let the first render after a conversation switch reuse the previous
  // conversation's handoff, mounting the setup panel (which tags the
  // conversation as an automation setup) on the wrong conversation.
  const isAutomationSetupModeHandoff = useMemo(
    () => consumeAutomationSetupHandoff(conversationId),
    [conversationId],
  );
  const [automationToolbarElement, setAutomationToolbarElement] =
    useState<HTMLDivElement | null>(null);
  const [isAutomationAgentHidden, setIsAutomationAgentHidden] = useState(false);
  const [mobileAutomationView, setMobileAutomationView] =
    useState<MobileAutomationView>("form");
  const [composerDockTarget, setComposerDockTarget] =
    useState<HTMLDivElement | null>(null);
  const overviewDrawer = useConversationOverviewDrawerOptional();
  const isSecondaryDrawerOpen = Boolean(overviewDrawer?.section);
  const hasTaggedAutomationSetupMode = hasAutomationSetupModeTag(
    conversation?.tags,
  );
  const isAutomationSetupMode =
    isAutomationSetupModeHandoff || hasTaggedAutomationSetupMode;
  const automationSetupDraft = useMemo(() => {
    if (!isAutomationSetupMode) return null;
    // Preserve the handoff's unsaved form and edit metadata on first mount.
    return (
      (conversationId ? getAutomationFormSession(conversationId) : null) ??
      BLANK_AUTOMATION_SETUP_DRAFT
    );
  }, [conversationId, isAutomationSetupMode]);
  const showMobileAutomationForm =
    isMobile && isAutomationSetupMode && mobileAutomationView === "form";

  const { leftWidth, rightWidth, isDragging, containerRef, handleMouseDown } =
    useResizablePanels({
      defaultLeftWidth: 50,
      minLeftWidth: 30,
      maxLeftWidth: 80,
      storageKey: "desktop-layout-panel-width",
    });

  useEffect(() => {
    if (!automationSetupDraft) return;
    setHasRightPanelToggled(true);
    setIsRightPanelShown(true);
  }, [automationSetupDraft, setHasRightPanelToggled, setIsRightPanelShown]);

  useEffect(() => {
    if (!automationSetupDraft) {
      setIsAutomationAgentHidden(false);
    }
  }, [automationSetupDraft]);

  useEffect(() => {
    const showAgent = () => {
      setIsAutomationAgentHidden(false);
      setMobileAutomationView("conversation");
    };
    window.addEventListener(AUTOMATION_SETUP_SHOW_AGENT_EVENT, showAgent);
    return () =>
      window.removeEventListener(AUTOMATION_SETUP_SHOW_AGENT_EVENT, showAgent);
  }, []);

  const showDockedComposer = isAutomationSetupMode && isAutomationAgentHidden;
  const agentToggleLabel = isAutomationAgentHidden
    ? t(I18nKey.AUTOMATION_SETUP$SHOW_AGENT)
    : t(I18nKey.AUTOMATION_SETUP$HIDE_AGENT);
  const setupTitle =
    automationSetupDraft?.form?.name?.trim() ||
    conversation?.title ||
    t(I18nKey.AUTOMATION_SETUP$TITLE);

  return (
    <div
      className={cn(
        isMobile
          ? "relative min-h-0 flex-1 flex flex-col"
          : "h-full flex flex-col overflow-hidden",
      )}
    >
      {isAutomationSetupMode ? (
        <header
          data-testid="automation-setup-topbar"
          className={cn(
            "flex shrink-0 border-b border-border bg-canvas-base",
            isMobile
              ? "flex-col"
              : "h-10 min-h-10 items-center justify-between gap-2 px-3",
          )}
        >
          <div
            className={cn(
              "flex min-w-0 items-center gap-2",
              isMobile && "h-10 justify-between px-3",
              isSidebarRailHidden && "h-12",
            )}
          >
            <div className="flex min-w-0 flex-1 items-center gap-2">
              {isSidebarRailHidden ? <SidebarMobileMenuToggle /> : null}
              <h2
                data-testid="automation-setup-conversation-title"
                className="min-w-0 truncate text-sm font-medium text-content"
              >
                {setupTitle}
              </h2>
            </div>
            {isMobile ? (
              <div
                role="group"
                aria-label={`${t(I18nKey.AUTOMATION_SETUP$VIEW_FORM)} / ${t(I18nKey.AUTOMATION_SETUP$VIEW_CONVERSATION)}`}
                className="flex shrink-0 overflow-hidden rounded-lg border border-border"
              >
                {MOBILE_AUTOMATION_VIEW_OPTIONS.map(
                  ({ view, labelKey, Icon }) => {
                    const label = t(labelKey);
                    return (
                      <button
                        key={view}
                        type="button"
                        data-testid={`automation-setup-mobile-view-${view}`}
                        aria-label={label}
                        aria-pressed={mobileAutomationView === view}
                        title={label}
                        onClick={() => setMobileAutomationView(view)}
                        className={cn(
                          "inline-flex size-7 items-center justify-center",
                          mobileAutomationView === view
                            ? "bg-tertiary text-content"
                            : "text-muted",
                        )}
                      >
                        <Icon className="size-4" aria-hidden />
                      </button>
                    );
                  },
                )}
              </div>
            ) : null}
          </div>
          <div
            className={cn(
              "flex min-w-0 items-center gap-1.5",
              isMobile ? "overflow-x-auto px-3 pb-2" : "shrink-0",
              isMobile && mobileAutomationView === "conversation" && "hidden",
            )}
          >
            <div
              ref={setAutomationToolbarElement}
              data-testid="automation-setup-toolbar"
              className="flex min-w-0 shrink-0 items-center gap-1.5"
            />
            {!isMobile ? (
              <ChatActionTooltip
                tooltip={agentToggleLabel}
                ariaLabel={agentToggleLabel}
              >
                <button
                  type="button"
                  data-testid="automation-setup-agent-toggle"
                  aria-label={agentToggleLabel}
                  aria-pressed={!isAutomationAgentHidden}
                  onClick={() =>
                    setIsAutomationAgentHidden((previous) => !previous)
                  }
                  className={cn(
                    mobileTopBarIconButtonClassName,
                    "size-7 self-center",
                  )}
                >
                  <BlockDrawerLeftIcon className="size-5 shrink-0" />
                </button>
              </ChatActionTooltip>
            ) : null}
          </div>
        </header>
      ) : null}

      <div
        ref={containerRef}
        className={cn(
          "flex flex-1 overflow-hidden",
          isMobile
            ? "flex-col"
            : cn(
                "duration-300 ease-in-out",
                isDragging ? "transition-none" : "transition-all",
              ),
        )}
      >
        {/* Chat Panel - always mounted, styled differently for mobile/desktop.
            Owns its own header (name + status) and gets bottom padding so the
            chat input doesn't slam the floor. */}
        <div
          data-testid="conversation-chat-panel"
          {...chatEdgeSwipeHandlers}
          className={cn(
            "flex flex-col bg-canvas-base overflow-hidden",
            // The browser keeps vertical scrolling, zoom and nested horizontal
            // scrollers; horizontal page pans (Chrome's swipe-back) would
            // otherwise claim the edge swipe.
            isSidebarRailHidden && "touch-pan-y touch-pinch-zoom",
            isMobile
              ? cn("flex-1", showMobileAutomationForm && "hidden")
              : cn(
                  "min-w-0 w-(--conversation-chat-width)",
                  isDragging || isSecondaryDrawerOpen
                    ? "transition-none"
                    : "transition-panel-width",
                  isAutomationSetupMode &&
                    isAutomationAgentHidden &&
                    "pointer-events-none opacity-0",
                  !isSecondaryDrawerOpen && "duration-300 ease-in-out",
                ),
          )}
          // Resize percentages stay runtime data; transition state belongs to classes.
          style={
            !isMobile
              ? ({
                  "--conversation-chat-width":
                    isAutomationSetupMode && isAutomationAgentHidden
                      ? "0%"
                      : isRightPanelShown
                        ? `${leftWidth}%`
                        : "100%",
                } as CSSProperties)
              : undefined
          }
        >
          {!isAutomationSetupMode ? (
            <div
              data-testid="chat-pane-header"
              className={cn(
                "flex h-10 min-h-10 shrink-0 items-center",
                isSidebarRailHidden && "h-12 min-h-12 gap-2 pl-2.5",
              )}
            >
              {isSidebarRailHidden ? <SidebarMobileMenuToggle /> : null}
              <div className="min-w-0 flex-1" inert={!!children}>
                <ConversationNameWithStatus />
              </div>
            </div>
          ) : null}
          <div className="flex-1 min-h-0 flex flex-col">
            <ChatInterfaceWrapper
              pendingContent={children}
              isRightPanelShown={!isMobile && isRightPanelShown}
              showGitControlBar={!isAutomationSetupMode}
              showEmptyStateSuggestions={!isAutomationSetupMode}
              composerDockTarget={composerDockTarget}
              minimalComposer={isMobile && isAutomationSetupMode}
              composerPlaceholder={
                isAutomationSetupMode
                  ? t(
                      I18nKey.AUTOMATION_SETUP$CONVERSATION_COMPOSER_PLACEHOLDER,
                    )
                  : undefined
              }
              onDockedComposerSubmit={() => {
                setIsAutomationAgentHidden(false);
                setMobileAutomationView("conversation");
              }}
            />
          </div>
        </div>

        {/* Resize Handle - only shown on desktop when right panel is visible */}
        {!isMobile &&
          isRightPanelShown &&
          !(isAutomationSetupMode && isAutomationAgentHidden) && (
            <ResizeHandle
              onMouseDown={handleMouseDown}
              isDragging={isDragging}
            />
          )}

        {isMobile && automationSetupDraft ? (
          <div
            data-testid="automation-setup-mobile-form"
            className={cn(
              "relative flex min-h-0 flex-1 flex-col overflow-hidden",
              !showMobileAutomationForm && "hidden",
            )}
          >
            <Suspense fallback={<LoadingSpinner size="small" />}>
              <AutomationSetupPanel
                key={conversationId}
                draft={automationSetupDraft}
                conversationId={conversationId}
                conversationTags={conversation?.tags}
                toolbarPortal={automationToolbarElement}
                showInlineHeader={false}
                reserveComposerSpace
              />
            </Suspense>
            {showMobileAutomationForm ? (
              <AutomationSetupDockedComposer onTarget={setComposerDockTarget} />
            ) : null}
          </div>
        ) : null}

        {/* Right panel: desktop side drawer. Mobile opens Files/Tools via /panel route. */}
        {!isMobile && (
          <div
            data-testid="conversation-right-panel"
            className={cn(
              "duration-300 ease-in-out overflow-hidden w-(--conversation-tools-width)",
              isDragging ? "transition-panel-reveal" : "transition-all",
              getDesktopTabPanelClass(isRightPanelShown),
            )}
            style={
              {
                "--conversation-tools-width": isRightPanelShown
                  ? isAutomationSetupMode && isAutomationAgentHidden
                    ? "100%"
                    : `${rightWidth}%`
                  : "0%",
              } as CSSProperties
            }
          >
            <div className="flex h-full w-full flex-col">
              <div
                className={cn(
                  "relative flex flex-col flex-1 min-h-0 bg-surface overflow-hidden",
                  !(isAutomationSetupMode && isAutomationAgentHidden) &&
                    "border-l border-border",
                )}
              >
                {automationSetupDraft ? (
                  <Suspense fallback={<LoadingSpinner size="small" />}>
                    <AutomationSetupPanel
                      draft={automationSetupDraft}
                      conversationId={conversationId}
                      conversationTags={conversation?.tags}
                      toolbarPortal={automationToolbarElement}
                      showInlineHeader={false}
                      reserveComposerSpace={showDockedComposer}
                    />
                  </Suspense>
                ) : shouldMountTabs ? (
                  <>
                    <div
                      data-testid="tabs-pane-header"
                      className="flex shrink-0 flex-col border-b border-border"
                    >
                      <ConversationTabs isPanelResizing={isDragging} />
                    </div>
                    <div className="flex-1 min-h-0 flex flex-col">
                      <ConversationTabContent />
                    </div>
                  </>
                ) : null}
                {showDockedComposer ? (
                  // The setup form scrolls in a padded column with a stable
                  // scrollbar gutter. This overlay has to be a scroll container
                  // with the same gutter, or the composer centers in a wider
                  // box and sits off the fields.
                  <AutomationSetupDockedComposer
                    onTarget={setComposerDockTarget}
                  />
                ) : null}
              </div>
            </div>
          </div>
        )}
        {!children && (
          <ConversationOverviewDrawer
            isMobile={isMobile}
            resizeContainerRef={containerRef}
          />
        )}
      </div>
    </div>
  );
}
