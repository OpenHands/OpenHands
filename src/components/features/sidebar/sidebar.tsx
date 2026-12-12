import React from "react";
import { useTranslation } from "react-i18next";
import {
  animate,
  motion,
  useMotionValue,
  useReducedMotion,
  useTransform,
  type AnimationPlaybackControls,
  type MotionStyle,
  type PanInfo,
} from "framer-motion";
import {
  SidebarRailBody,
  type SidebarRailBodyProps,
} from "./sidebar-rail-body";
import { getErrorStatus, useSettings } from "#/hooks/query/use-settings";
import { useConfig } from "#/hooks/query/use-config";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { I18nKey } from "#/i18n/declaration";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackendContext } from "#/contexts/active-backend-context";
import { cn } from "#/utils/utils";
import { useSidebarMobileNav } from "./sidebar-mobile-nav-context";
import { useSidebarStore } from "#/stores/sidebar-store";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { useModalFocus } from "#/components/shared/modals/use-modal-focus";
import { useBackendsHealth } from "#/hooks/query/use-backends-health";
import { useResizableDrawerWidth } from "#/hooks/use-resizable-drawer-width";
import { ResizeHandle } from "#/components/ui/resize-handle";
import {
  SIDEBAR_DEFAULT_WIDTH_PX,
  SIDEBAR_MAX_WIDTH_PX,
  SIDEBAR_MIN_WIDTH_PX,
  SIDEBAR_RESIZE_HANDLE_TEST_ID,
  SIDEBAR_WIDTH_STORAGE_KEY,
} from "./sidebar-layout";
// The LLM settings modal is only mounted when the settings query 404s and
// LLM settings aren't hidden — keep it out of the sidebar's eager graph.
const SettingsModal = React.lazy(() =>
  import("#/components/shared/modals/settings/settings-modal").then((m) => ({
    default: m.SettingsModal,
  })),
);

// Add/Manage backend modals are lifted into the sidebar (instead of living
// inside BackendSelector) so they survive the collapsed popover unmounting
// when the user moves the cursor out of the popover toward the modal.
const AddBackendModal = React.lazy(() =>
  import("#/components/features/backends/add-backend-modal").then((m) => ({
    default: m.AddBackendModal,
  })),
);
const ManageBackendsModal = React.lazy(() =>
  import("#/components/features/backends/manage-backends-modal").then((m) => ({
    default: m.ManageBackendsModal,
  })),
);

const MOBILE_DRAWER_TRANSITION_MS = 250;
/** The drawer's CSS width, `min(300px, 85vw)`, before it has been measured. */
const MOBILE_DRAWER_MAX_WIDTH_PX = 300;
const MOBILE_DRAWER_MAX_VIEWPORT_FRACTION = 0.85;
/** A release at least this fast settles the drawer its way, in px/s. */
const MOBILE_DRAWER_FLICK_VELOCITY = 500;
/** A touch swipe at least this long expands or collapses the desktop rail. */
const RAIL_SWIPE_MIN_PX = 40;
const SWIPE_HORIZONTAL_RATIO = 1.5;

/**
 * Whether a dragged drawer, released at `x` (0 open, `-width` closed), settles
 * open: a flick goes its way, and otherwise the nearer side wins.
 */
function drawerSettlesOpen(x: number, width: number, velocity: number) {
  if (Math.abs(velocity) >= MOBILE_DRAWER_FLICK_VELOCITY) return velocity > 0;
  return x > -width / 2;
}

type MobileSidebarDrawerRailBodyProps = Omit<
  SidebarRailBodyProps,
  "collapsed" | "showCollapseToggle" | "showMobileCloseButton" | "onCloseMobile"
>;

/** A touch drag on the drawer or its backdrop, through Motion's pan gesture. */
interface MobileDrawerPanHandlers {
  onPanStart: (event: PointerEvent) => void;
  onPan: (event: PointerEvent, info: PanInfo) => void;
  onPanEnd: (event: PointerEvent, info: PanInfo) => void;
}

function MobileSidebarDrawer({
  visible,
  onClose,
  railBodyProps,
  style,
  pan,
  onElement,
}: {
  visible: boolean;
  onClose: () => void;
  railBodyProps: MobileSidebarDrawerRailBodyProps;
  /** Places the drawer through `--mobile-drawer-x`. */
  style: MotionStyle;
  pan: MobileDrawerPanHandlers;
  onElement: (element: HTMLElement | null) => void;
}) {
  const { t } = useTranslation("openhands");
  const focus = useModalFocus<HTMLElement>({ elevated: false });
  const { rootRef } = focus;
  const setRef = React.useCallback(
    (element: HTMLElement | null) => {
      rootRef.current = element;
      onElement(element);
    },
    [rootRef, onElement],
  );
  const handleKeyDown = React.useCallback(
    (event: React.KeyboardEvent) => {
      focus.onKeyDown(event);
    },
    [focus],
  );

  return (
    <motion.aside
      ref={setRef}
      role="dialog"
      aria-modal={visible}
      aria-label={t(I18nKey.SIDEBAR$NAVIGATION_LABEL)}
      data-testid="sidebar-mobile-drawer"
      tabIndex={-1}
      onFocus={focus.onFocus}
      onKeyDown={handleKeyDown}
      aria-hidden={!visible}
      {...pan}
      style={style}
      className={cn(
        "fixed inset-y-0 left-0 z-50 flex min-h-0 mobile-sidebar-width flex-col bg-canvas-base sidebar-text-scale",
        "border-r border-border md:hidden mobile-sidebar-drawer-safe-area",
        // A touch pans the drawer sideways and its lists still scroll
        // vertically: nested scrollers would otherwise take horizontal pans.
        // A horizontal scroller added inside must set its own touch-action.
        "translate-x-(--mobile-drawer-x)",
        "touch-pan-y touch-pinch-zoom **:touch-pan-y **:touch-pinch-zoom",
      )}
    >
      <SidebarRailBody
        collapsed={false}
        showCollapseToggle={false}
        showMobileCloseButton
        onCloseMobile={onClose}
        {...railBodyProps}
      />
    </motion.aside>
  );
}

export function Sidebar() {
  const { t } = useTranslation("openhands");
  const { currentPath } = useNavigation();
  const { data: config } = useConfig();
  const {
    data: settings,
    error: settingsError,
    isError: settingsIsError,
    isFetching: isFetchingSettings,
  } = useSettings();
  const { backends, active } = useActiveBackendContext();
  const healthByBackendId = useBackendsHealth(backends);
  const activeBackendHealth = healthByBackendId[active.backend.id];
  const collapsed = useSidebarStore((state) => state.collapsed);
  const setCollapsed = useSidebarStore((state) => state.setCollapsed);
  const [settingsModalIsOpen, setSettingsModalIsOpen] = React.useState(false);
  const [collapsedBackendPopoverOpen, setCollapsedBackendPopoverOpen] =
    React.useState(false);
  const collapsedBackendCloseTimer = React.useRef<ReturnType<
    typeof setTimeout
  > | null>(null);
  // Lifted out of BackendSelector so opening these modals from the
  // collapsed-sidebar popover doesn't lose state when the popover unmounts
  // (cursor moving toward the modal triggers onMouseLeave -> close).
  const [addBackendModalOpen, setAddBackendModalOpen] = React.useState(false);
  const [manageBackendsModalOpen, setManageBackendsModalOpen] =
    React.useState(false);
  const [collapsedRailHovered, setCollapsedRailHovered] = React.useState(false);
  const suppressCollapsedExpandRef = React.useRef(false);
  const [, refreshCollapsedExpandGate] = React.useReducer((n) => n + 1, 0);
  const {
    isOpen: isMobileNavOpen,
    open: openMobileNav,
    close: closeMobileNav,
    toggleButtonRef: mobileNavToggleRef,
    registerDrawerDrag,
  } = useSidebarMobileNav();
  const [mobileDrawerMounted, setMobileDrawerMounted] = React.useState(false);
  const [mobileDrawerVisible, setMobileDrawerVisible] = React.useState(false);
  // The drawer's offset from open, 0, to closed, minus its width: buttons,
  // drags on the drawer or its backdrop, and swipes from the chat all move it.
  const mobileDrawerRef = React.useRef<HTMLElement | null>(null);
  const setMobileDrawerElement = React.useCallback(
    (element: HTMLElement | null) => {
      mobileDrawerRef.current = element;
    },
    [],
  );
  const mobileDrawerWidth = React.useCallback(
    () =>
      mobileDrawerRef.current?.offsetWidth ||
      Math.min(
        MOBILE_DRAWER_MAX_WIDTH_PX,
        window.innerWidth * MOBILE_DRAWER_MAX_VIEWPORT_FRACTION,
      ),
    [],
  );
  const mobileDrawerX = useMotionValue(-MOBILE_DRAWER_MAX_WIDTH_PX);
  const mobileDrawerStyle = {
    "--mobile-drawer-x": useTransform(mobileDrawerX, (x) => `${x}px`),
  } as MotionStyle;
  // The backdrop's shade follows the drawer in and out.
  const mobileBackdropStyle = {
    "--mobile-backdrop-opacity": useTransform(mobileDrawerX, (x) =>
      Math.min(1, Math.max(0, 1 + x / mobileDrawerWidth())),
    ),
  } as MotionStyle;
  const reduceMotion = useReducedMotion();
  const animateMobileDrawer = !reduceMotion && import.meta.env.MODE !== "test";
  const mobileDrawerSettleRef = React.useRef<AnimationPlaybackControls | null>(
    null,
  );
  // A swipe from outside the drawer is placing it under the finger.
  const mobileDrawerSwipingRef = React.useRef(false);
  const settleMobileDrawer = React.useCallback(
    (open: boolean, velocity = 0) => {
      mobileDrawerSettleRef.current?.stop();
      const target = open ? 0 : -mobileDrawerWidth();
      if (!animateMobileDrawer) {
        mobileDrawerX.set(target);
        return;
      }
      mobileDrawerSettleRef.current = animate(mobileDrawerX, target, {
        type: "tween",
        ease: "easeOut",
        duration: MOBILE_DRAWER_TRANSITION_MS / 1000,
        velocity,
      });
    },
    [animateMobileDrawer, mobileDrawerX, mobileDrawerWidth],
  );
  const settleDraggedMobileDrawer = React.useCallback(
    (velocity: number) => {
      if (
        drawerSettlesOpen(mobileDrawerX.get(), mobileDrawerWidth(), velocity)
      ) {
        settleMobileDrawer(true, velocity);
      } else {
        closeMobileNav();
      }
    },
    [closeMobileNav, mobileDrawerX, mobileDrawerWidth, settleMobileDrawer],
  );
  // A touch drag on the drawer or its backdrop moves the drawer with it.
  const mobileDrawerPanStartRef = React.useRef<number | null>(null);
  const mobileDrawerPan: MobileDrawerPanHandlers = {
    onPanStart: (event) => {
      if (event.pointerType !== "touch") return;
      mobileDrawerSettleRef.current?.stop();
      mobileDrawerPanStartRef.current = mobileDrawerX.get();
    },
    onPan: (_event, { offset }) => {
      const start = mobileDrawerPanStartRef.current;
      if (start === null) return;
      mobileDrawerX.set(
        Math.min(0, Math.max(-mobileDrawerWidth(), start + offset.x)),
      );
    },
    onPanEnd: (_event, { velocity }) => {
      if (mobileDrawerPanStartRef.current === null) return;
      mobileDrawerPanStartRef.current = null;
      settleDraggedMobileDrawer(velocity.x);
    },
  };
  const shouldReturnMobileNavFocusRef = React.useRef(false);
  const closeMobileNavAndReturnFocus = React.useCallback(() => {
    shouldReturnMobileNavFocusRef.current = true;
    closeMobileNav();
  }, [closeMobileNav]);
  const collapsedBackendPopoverRef = useClickOutsideElement<HTMLDivElement>(
    () => setCollapsedBackendPopoverOpen(false),
  );
  const settingsErrorStatus = getErrorStatus(settingsError);
  const desktopSidebarRef = React.useRef<HTMLElement>(null);
  const {
    drawerWidth: sidebarWidth,
    isDragging: isResizingSidebar,
    handleMouseDown: handleSidebarResizeStart,
  } = useResizableDrawerWidth({
    containerRef: desktopSidebarRef,
    defaultWidth: SIDEBAR_DEFAULT_WIDTH_PX,
    minWidth: SIDEBAR_MIN_WIDTH_PX,
    maxWidth: SIDEBAR_MAX_WIDTH_PX,
    storageKey: SIDEBAR_WIDTH_STORAGE_KEY,
    enabled: !collapsed,
    edge: "left",
  });

  React.useEffect(() => {
    closeMobileNav();
  }, [currentPath, closeMobileNav]);

  React.useEffect(() => {
    if (isMobileNavOpen) {
      setMobileDrawerMounted(true);
      setMobileDrawerVisible(true);
      // A swipe places the drawer itself; a button slides it in from closed.
      if (!mobileDrawerSwipingRef.current) {
        mobileDrawerX.set(Math.max(mobileDrawerX.get(), -mobileDrawerWidth()));
        settleMobileDrawer(true);
      }
      return undefined;
    }

    setMobileDrawerVisible(false);
    settleMobileDrawer(false);
    const timer = window.setTimeout(() => {
      setMobileDrawerMounted(false);
    }, MOBILE_DRAWER_TRANSITION_MS);
    return () => window.clearTimeout(timer);
  }, [isMobileNavOpen, mobileDrawerX, mobileDrawerWidth, settleMobileDrawer]);

  // A swipe from the chat's edge drags the drawer open under the finger.
  React.useEffect(
    () =>
      registerDrawerDrag({
        start: () => {
          mobileDrawerSwipingRef.current = true;
          mobileDrawerSettleRef.current?.stop();
          mobileDrawerX.set(-mobileDrawerWidth());
          openMobileNav();
        },
        move: (offset) => {
          mobileDrawerX.set(Math.min(0, offset - mobileDrawerWidth()));
        },
        end: (_offset, velocity) => {
          mobileDrawerSwipingRef.current = false;
          settleDraggedMobileDrawer(velocity * 1000);
        },
        cancel: () => {
          mobileDrawerSwipingRef.current = false;
          closeMobileNav();
        },
      }),
    [
      registerDrawerDrag,
      openMobileNav,
      closeMobileNav,
      mobileDrawerX,
      mobileDrawerWidth,
      settleDraggedMobileDrawer,
    ],
  );

  React.useEffect(() => {
    if (
      isMobileNavOpen ||
      mobileDrawerMounted ||
      !shouldReturnMobileNavFocusRef.current
    ) {
      return undefined;
    }

    const frame = requestAnimationFrame(() => {
      const opener =
        mobileNavToggleRef.current ??
        document.querySelector<HTMLElement>(
          '[data-testid="sidebar-mobile-menu-toggle"]',
        );
      shouldReturnMobileNavFocusRef.current = false;
      opener?.focus();
    });

    return () => cancelAnimationFrame(frame);
  }, [isMobileNavOpen, mobileDrawerMounted, mobileNavToggleRef]);

  // A menu or the command menu opened over the drawer takes Escape first.
  useCloseOnEscape(isMobileNavOpen, closeMobileNavAndReturnFocus);

  React.useEffect(() => {
    if (currentPath === "/settings") {
      setSettingsModalIsOpen(false);
    } else if (
      !isFetchingSettings &&
      settingsIsError &&
      settingsErrorStatus !== 404
    ) {
      // We don't show toast errors for settings in the global error handler
      // because we have a special case for 404 errors
      displayErrorToast(t(I18nKey.SETTINGS$FETCH_ERROR));
    } else if (
      settingsErrorStatus === 404 &&
      !config?.feature_flags?.hide_llm_settings
    ) {
      setSettingsModalIsOpen(true);
    }
  }, [
    currentPath,
    isFetchingSettings,
    settingsIsError,
    settingsErrorStatus,
    config?.feature_flags?.hide_llm_settings,
    t,
  ]);

  const collapseToggleLabel = t(
    collapsed ? I18nKey.SIDEBAR$EXPAND : I18nKey.SIDEBAR$COLLAPSE,
  );
  const handleCollapsedRailClick = React.useCallback(
    (event: React.MouseEvent<HTMLElement>) => {
      if (!collapsed) {
        return;
      }

      const target = event.target;
      if (!(target instanceof HTMLElement)) {
        return;
      }

      // Keep existing behavior for explicit controls/links and only use
      // this as a convenience hit-area for empty collapsed-rail space.
      if (
        target.closest(
          "a,button,input,textarea,select,[role='button'],[role='link']",
        )
      ) {
        return;
      }

      setCollapsed(false);
    },
    [collapsed, setCollapsed],
  );
  const handleCollapse = React.useCallback(() => {
    setCollapsedRailHovered(false);
    suppressCollapsedExpandRef.current = true;
    refreshCollapsedExpandGate();
    setCollapsed(true);
    window.setTimeout(() => {
      suppressCollapsedExpandRef.current = false;
      refreshCollapsedExpandGate();
    }, 250);
  }, [setCollapsed]);
  const showCollapsedExpandButton =
    collapsed && collapsedRailHovered && !suppressCollapsedExpandRef.current;
  // On a touch screen, a sideways swipe on the rail expands or collapses it.
  const handleRailPanEnd = (event: PointerEvent, { offset }: PanInfo) => {
    if (event.pointerType !== "touch") return;
    if (
      Math.abs(offset.x) < RAIL_SWIPE_MIN_PX ||
      Math.abs(offset.x) < Math.abs(offset.y) * SWIPE_HORIZONTAL_RATIO
    ) {
      return;
    }
    if (offset.x > 0 && collapsed) setCollapsed(false);
    else if (offset.x < 0 && !collapsed) handleCollapse();
  };

  const isExtensionsActive =
    currentPath === "/customize" ||
    currentPath === "/plugins" ||
    currentPath === "/apps" ||
    currentPath === "/marketplace";

  const railBodyProps = {
    collapseToggleLabel,
    onCollapse: handleCollapse,
    onExpand: () => setCollapsed(false),
    showCollapsedExpandButton,
    isExtensionsActive,
    currentPath,
    activeBackend: active.backend,
    activeOrgId: active.orgId,
    activeBackendHealth,
    collapsedBackendPopoverOpen,
    setCollapsedBackendPopoverOpen,
    collapsedBackendPopoverRef,
    collapsedBackendCloseTimer,
    onOpenAddBackend: () => setAddBackendModalOpen(true),
    onOpenManageBackends: () => setManageBackendsModalOpen(true),
  };

  return (
    <>
      {/* The aside acts as a hit-area for the collapsed rail; nested controls handle their own keyboard interactions. */}
      <motion.aside
        ref={desktopSidebarRef}
        aria-label={t(I18nKey.SIDEBAR$NAVIGATION_LABEL)}
        data-collapsed={collapsed ? "true" : "false"}
        onClick={handleCollapsedRailClick}
        onPanEnd={handleRailPanEnd}
        onMouseEnter={() => {
          if (collapsed) {
            setCollapsedRailHovered(true);
          }
        }}
        onMouseLeave={() => {
          setCollapsedRailHovered(false);
        }}
        className={cn(
          "max-md:hidden relative flex bg-canvas-base flex-col min-h-0 sidebar-text-scale",
          // A touch swipes the rail sideways; its lists still scroll vertically.
          // A horizontal scroller added inside must set its own touch-action.
          "touch-pan-y touch-pinch-zoom **:touch-pan-y **:touch-pinch-zoom",
          !isResizingSidebar && "transition-sidebar-width duration-200",
          "md:border-r md:border-border md:h-full",
          collapsed
            ? "md:w-15 md:min-w-15 md:px-2.5"
            : "md:sidebar-expanded-width pb-2 md:pl-2.5 md:pr-0",
          currentPath === "/" && "md:pb-3",
        )}
        style={
          {
            "--sidebar-width": `${sidebarWidth}px`,
          } as React.CSSProperties
        }
      >
        <SidebarRailBody
          collapsed={collapsed}
          showCollapseToggle
          {...railBodyProps}
        />
        {collapsed ? null : (
          <ResizeHandle
            testId={SIDEBAR_RESIZE_HANDLE_TEST_ID}
            className="absolute inset-y-0 -right-px"
            onMouseDown={handleSidebarResizeStart}
            isDragging={isResizingSidebar}
          />
        )}
      </motion.aside>

      {mobileDrawerMounted ? (
        <>
          {/* A touch drag on the backdrop moves the drawer, as on the drawer. */}
          <motion.div
            className={cn(
              "fixed inset-0 z-40 bg-black/50 md:hidden",
              "opacity-(--mobile-backdrop-opacity) touch-none",
              !mobileDrawerVisible && "pointer-events-none",
            )}
            style={mobileBackdropStyle}
            {...mobileDrawerPan}
            onClick={closeMobileNavAndReturnFocus}
            aria-hidden={!mobileDrawerVisible}
          />
          <MobileSidebarDrawer
            visible={mobileDrawerVisible}
            onClose={closeMobileNavAndReturnFocus}
            railBodyProps={railBodyProps}
            style={mobileDrawerStyle}
            pan={mobileDrawerPan}
            onElement={setMobileDrawerElement}
          />
        </>
      ) : null}

      {settingsModalIsOpen && (
        <React.Suspense fallback={null}>
          <SettingsModal
            settings={settings}
            onClose={() => setSettingsModalIsOpen(false)}
          />
        </React.Suspense>
      )}
      {addBackendModalOpen && (
        <React.Suspense fallback={null}>
          <AddBackendModal onClose={() => setAddBackendModalOpen(false)} />
        </React.Suspense>
      )}
      {manageBackendsModalOpen && (
        <React.Suspense fallback={null}>
          <ManageBackendsModal
            onClose={() => setManageBackendsModalOpen(false)}
          />
        </React.Suspense>
      )}
    </>
  );
}
