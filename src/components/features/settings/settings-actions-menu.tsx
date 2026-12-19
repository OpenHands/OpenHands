import {
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { ConversationNameContextMenuIconText } from "#/components/features/conversation/conversation-name-context-menu-icon-text";
import { AppearancePortal } from "#/components/shared/appearance-portal";
import { dropdownMenuListClassName } from "#/utils/dropdown-classes";
import { cn } from "#/utils/utils";

interface SettingsActionsMenuItem {
  icon: React.ReactNode;
  label: string;
  onClick: () => void;
  testId: string;
  disabled?: boolean;
  title?: string;
  /** Rendered below the item. */
  note?: React.ReactNode;
}

export interface SettingsActionsMenuProps {
  items: SettingsActionsMenuItem[];
  testId: string;
  widthClassName?: string;
  onClose: () => void;
  /**
   * Element the menu should anchor against. When provided, the menu renders
   * into a portal at the document body using fixed positioning so it cannot be
   * clipped by ancestors with `overflow: auto/hidden` (e.g. the settings
   * `<main>` scroll container).
   */
  anchorRef?: React.RefObject<HTMLElement | null>;
}

// A natively disabled button ignores focus(), so keyboard navigation has to
// skip it rather than stop on it.
const getEnabledItems = (items: (HTMLButtonElement | null)[]) =>
  items.filter((item): item is HTMLButtonElement =>
    Boolean(item && !item.disabled),
  );

/** The "…" menu of a settings list row. */
export function SettingsActionsMenu({
  items,
  testId,
  widthClassName = "w-40",
  onClose,
  anchorRef,
}: SettingsActionsMenuProps) {
  const menuRef = useRef<HTMLDivElement>(null);
  const menuItemsRef = useRef<(HTMLButtonElement | null)[]>([]);

  const anchorElement = anchorRef?.current ?? null;
  const [portalPosition, setPortalPosition] = useState<{
    top: number;
    right: number;
  }>();

  useLayoutEffect(() => {
    if (!anchorElement) return undefined;

    const updatePosition = () => {
      const rect = anchorElement.getBoundingClientRect();
      if (!rect) return;
      const gap = 8;
      setPortalPosition({
        top: rect.bottom + gap,
        right: window.innerWidth - rect.right,
      });
    };

    updatePosition();
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    return () => {
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [anchorElement]);

  // The anchored menu renders nothing until its position is measured, so wait
  // for the items to exist before focusing the first enabled one.
  const isMenuRendered = !anchorElement || portalPosition !== undefined;
  useEffect(() => {
    if (isMenuRendered) getEnabledItems(menuItemsRef.current)[0]?.focus();
  }, [isMenuRendered]);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      const target = event.target as Node;
      if (menuRef.current?.contains(target)) return;
      // The trigger toggles the menu itself; closing here would reopen it.
      if (anchorElement?.contains(target)) return;
      onClose();
    };

    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (menuRef.current?.contains(document.activeElement)) {
          anchorElement?.focus();
        }
        onClose();
      }
    };

    document.addEventListener("mousedown", handleClickOutside);
    document.addEventListener("keydown", handleEscape);

    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [anchorElement, onClose]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent, currentIndex: number) => {
      if (e.key === "Tab") {
        // The anchored menu is portaled to the end of <body>; move focus back
        // to its trigger so Tab continues from the row, not the page end.
        anchorElement?.focus();
        onClose();
        return;
      }
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      const enabledItems = getEnabledItems(menuItemsRef.current);
      const position = enabledItems.findIndex(
        (item) => item === menuItemsRef.current[currentIndex],
      );
      const step = e.key === "ArrowDown" ? 1 : -1;
      const target =
        (position + step + enabledItems.length) % enabledItems.length;
      enabledItems[target]?.focus();
    },
    [anchorElement, onClose],
  );

  const menu = (
    <div
      ref={menuRef}
      className={cn(
        "absolute right-0 top-full z-10 mt-2 rounded-md border border-border-subtle bg-tertiary px-1 py-1 shadow-lg",
        dropdownMenuListClassName,
        widthClassName,
        anchorElement &&
          "!static !top-auto !bottom-auto !left-auto !right-auto !mt-0",
      )}
      role="menu"
      aria-orientation="vertical"
      data-testid={testId}
    >
      {items.map((item, index) => (
        <Fragment key={item.testId}>
          <button
            ref={(el) => {
              menuItemsRef.current[index] = el;
            }}
            type="button"
            onClick={() => {
              item.onClick();
              onClose();
            }}
            onKeyDown={(e) => handleKeyDown(e, index)}
            disabled={item.disabled}
            title={item.title}
            className={cn(
              "group w-full cursor-pointer rounded px-2 py-2 text-start text-nowrap text-sm font-normal",
              "text-foreground hover:bg-interactive-hover",
              "disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent",
            )}
            role="menuitem"
            data-testid={item.testId}
          >
            <ConversationNameContextMenuIconText
              icon={item.icon}
              text={item.label}
            />
          </button>
          {item.note}
        </Fragment>
      ))}
    </div>
  );

  if (!anchorElement) return menu;
  if (!portalPosition) return null;

  return (
    <AppearancePortal>
      <div
        className="fixed z-9999 w-max top-(--settings-menu-top) right-(--settings-menu-right)"
        style={
          {
            "--settings-menu-top": `${portalPosition.top}px`,
            "--settings-menu-right": `${portalPosition.right}px`,
          } as React.CSSProperties
        }
      >
        {menu}
      </div>
    </AppearancePortal>
  );
}
