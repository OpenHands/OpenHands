import {
  useEffect,
  useLayoutEffect,
  useRef,
  useCallback,
  useState,
} from "react";
import { useTranslation } from "react-i18next";
import { Copy } from "lucide-react";
import { cn } from "#/utils/utils";
import { dropdownMenuListClassName } from "#/utils/dropdown-classes";
import { I18nKey } from "#/i18n/declaration";
import CheckCircleIcon from "#/icons/u-check-circle.svg?react";
import DeleteIcon from "#/icons/u-delete.svg?react";
import { MenuItem } from "#/components/features/settings/llm-profiles/profile-actions-menu-item";
import { AppearancePortal } from "#/components/shared/appearance-portal";

// A natively disabled button ignores focus(), so keyboard navigation has to
// skip it rather than stop on it.
const getEnabledItems = (items: (HTMLButtonElement | null)[]) =>
  items.filter((item): item is HTMLButtonElement =>
    Boolean(item && !item.disabled),
  );

interface AgentProfileActionsMenuProps {
  onDuplicate: () => void;
  onSetActive: () => void;
  onDelete: () => void;
  /** Disables Delete and explains why. */
  deleteDisabledReason?: string;
  /** Disables Set active and explains why. */
  setActiveDisabledReason?: string;
  isActive: boolean;
  isActivating: boolean;
  onClose: () => void;
  /**
   * Element the menu anchors against. When provided, the menu renders into a
   * body portal with fixed positioning so it isn't clipped by scroll
   * containers (matches the LLM-profiles menu behavior).
   */
  anchorRef?: React.RefObject<HTMLElement | null>;
}

export function AgentProfileActionsMenu({
  onDuplicate,
  onSetActive,
  onDelete,
  deleteDisabledReason,
  setActiveDisabledReason,
  isActive,
  isActivating,
  onClose,
  anchorRef,
}: AgentProfileActionsMenuProps) {
  const { t } = useTranslation("openhands");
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

  const handleAction = (action: () => void) => {
    action();
    onClose();
  };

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

  const setActiveDisabled =
    isActive || isActivating || Boolean(setActiveDisabledReason);
  const isPortaled = Boolean(anchorElement);

  const menu = (
    <div
      ref={menuRef}
      className={cn(
        "absolute right-0 top-full z-10 mt-2 rounded-md border border-border-subtle bg-tertiary px-1 py-1 shadow-lg",
        dropdownMenuListClassName,
        setActiveDisabledReason ? "w-60" : "w-40",
        isPortaled &&
          "!static !top-auto !bottom-auto !left-auto !right-auto !mt-0",
      )}
      role="menu"
      aria-orientation="vertical"
      data-testid="agent-profile-actions-menu"
    >
      <MenuItem
        index={0}
        icon={<Copy aria-hidden className="size-4" strokeWidth={2} />}
        label={t(I18nKey.BUTTON$DUPLICATE)}
        onClick={() => handleAction(onDuplicate)}
        onKeyDown={handleKeyDown}
        menuItemsRef={menuItemsRef}
        testId="agent-profile-duplicate"
      />
      <MenuItem
        index={1}
        icon={<CheckCircleIcon width={16} height={16} />}
        label={t(I18nKey.SETTINGS$PROFILE_SET_ACTIVE)}
        onClick={() => handleAction(onSetActive)}
        onKeyDown={handleKeyDown}
        menuItemsRef={menuItemsRef}
        disabled={setActiveDisabled}
        title={setActiveDisabledReason}
        testId="agent-profile-set-active"
      />
      {setActiveDisabledReason && (
        // A disabled item takes no focus, so its tooltip is out of reach
        // from the keyboard; the reason is shown as text instead.
        <p
          className="px-3 pb-1.5 text-xs text-muted"
          data-testid="agent-profile-set-active-reason"
        >
          {setActiveDisabledReason}
        </p>
      )}
      <MenuItem
        index={2}
        icon={<DeleteIcon width={16} height={16} />}
        label={t(I18nKey.BUTTON$DELETE)}
        onClick={() => handleAction(onDelete)}
        onKeyDown={handleKeyDown}
        menuItemsRef={menuItemsRef}
        disabled={Boolean(deleteDisabledReason)}
        title={deleteDisabledReason}
        testId="agent-profile-delete"
      />
    </div>
  );

  if (isPortaled) {
    if (typeof document === "undefined" || !portalPosition) {
      return null;
    }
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

  return menu;
}
