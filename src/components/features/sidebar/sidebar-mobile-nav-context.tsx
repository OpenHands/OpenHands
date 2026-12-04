import React from "react";

/**
 * A swipe that drags the mobile drawer open from outside it, such as the
 * chat's left edge: `offset` is the finger's rightward travel in pixels, and
 * `velocity` its speed on release in pixels per millisecond.
 */
export interface SidebarMobileDrawerDrag {
  start: () => void;
  move: (offset: number) => void;
  end: (offset: number, velocity: number) => void;
  cancel: () => void;
}

/** Rightward travel that opens the drawer when nothing follows the finger. */
const FALLBACK_OPEN_DISTANCE_PX = 56;

interface SidebarMobileNavContextValue {
  isOpen: boolean;
  open: () => void;
  close: () => void;
  toggle: () => void;
  toggleButtonRef: React.RefObject<HTMLButtonElement | null>;
  /** Forwards a swipe to the mounted drawer, which follows the finger. */
  drawerDrag: SidebarMobileDrawerDrag;
  /** The sidebar's drawer takes over `drawerDrag`; returns its release. */
  registerDrawerDrag: (drag: SidebarMobileDrawerDrag) => () => void;
}

const SidebarMobileNavContext =
  React.createContext<SidebarMobileNavContextValue | null>(null);

export function SidebarMobileNavProvider({
  children,
}: {
  children: React.ReactNode;
}) {
  const [isOpen, setIsOpen] = React.useState(false);
  const toggleButtonRef = React.useRef<HTMLButtonElement>(null);
  const registeredDragRef = React.useRef<SidebarMobileDrawerDrag | null>(null);

  const open = React.useCallback(() => setIsOpen(true), []);
  const close = React.useCallback(() => setIsOpen(false), []);
  const toggle = React.useCallback(() => setIsOpen((prev) => !prev), []);

  // Without a drawer to follow the finger, a long enough swipe still opens it.
  const drawerDrag = React.useMemo<SidebarMobileDrawerDrag>(
    () => ({
      start: () => registeredDragRef.current?.start(),
      move: (offset) => registeredDragRef.current?.move(offset),
      end: (offset, velocity) => {
        if (registeredDragRef.current) {
          registeredDragRef.current.end(offset, velocity);
        } else if (offset >= FALLBACK_OPEN_DISTANCE_PX) {
          setIsOpen(true);
        }
      },
      cancel: () => registeredDragRef.current?.cancel(),
    }),
    [],
  );
  const registerDrawerDrag = React.useCallback(
    (drag: SidebarMobileDrawerDrag) => {
      registeredDragRef.current = drag;
      return () => {
        if (registeredDragRef.current === drag) {
          registeredDragRef.current = null;
        }
      };
    },
    [],
  );

  const value = React.useMemo(
    () => ({
      isOpen,
      open,
      close,
      toggle,
      toggleButtonRef,
      drawerDrag,
      registerDrawerDrag,
    }),
    [isOpen, open, close, toggle, drawerDrag, registerDrawerDrag],
  );

  return (
    <SidebarMobileNavContext.Provider value={value}>
      {children}
    </SidebarMobileNavContext.Provider>
  );
}

/** For components that may render outside the app shell (e.g. embedders). */
export function useSidebarMobileNavOptional(): SidebarMobileNavContextValue | null {
  return React.useContext(SidebarMobileNavContext);
}

export function useSidebarMobileNav(): SidebarMobileNavContextValue {
  const context = React.useContext(SidebarMobileNavContext);
  if (!context) {
    throw new Error(
      "useSidebarMobileNav must be used within SidebarMobileNavProvider",
    );
  }
  return context;
}
