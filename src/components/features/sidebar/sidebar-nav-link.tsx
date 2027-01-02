import React from "react";
import { Pin, Plus } from "lucide-react";
import { NavigationLink } from "#/components/shared/navigation-link";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { useNavigation } from "#/context/navigation-context";
import { hoverRevealActionClassName } from "#/utils/hover-reveal-classes";
import { cn } from "#/utils/utils";
import { SidebarCollapsedIconSlot } from "./sidebar-collapsed-icon-slot";
import {
  SIDEBAR_ICON_SLOT_CLASS,
  SIDEBAR_ROW_INTERACTIVE_CLASS,
  sidebarNavLabelClassName,
  sidebarNavRowClassName,
} from "./sidebar-layout";

function isPathActive(currentPath: string, to: string, end: boolean) {
  if (to === "/") {
    return currentPath === to;
  }

  if (end) {
    return currentPath === to;
  }

  return currentPath === to || currentPath.startsWith(`${to}/`);
}

export interface SidebarNavLinkPinAction {
  pinned: boolean;
  onToggle: () => void;
  /** Localized aria-label; pin vs unpin variants resolved by the caller. */
  label: string;
  testId: string;
}

/** A "+" beside the row that creates one of what the row lists. */
export interface SidebarNavLinkAddAction {
  onClick: () => void;
  label: string;
  testId: string;
}

interface SidebarNavLinkProps {
  to: string;
  label: string;
  end?: boolean;
  indent?: boolean;
  testId?: string;
  disabled?: boolean;
  icon?: React.ReactElement;
  collapsed?: boolean;
  hoverContent?: React.ReactNode;
  /**
   * When true, forces the active style (and `aria-current`) regardless of the
   * current path.
   * Useful for links that should appear active for multiple related routes
   * (e.g. the Extensions link being active on /mcp and /plugins too).
   */
  forceActive?: boolean;
  /** When true, never shows the active style, even on a matching path. */
  forceInactive?: boolean;
  /** Pin-as-home toggle; rendered only when the sidebar is expanded. */
  pinAction?: SidebarNavLinkPinAction;
  /** Always-visible "+" action; rendered only when the sidebar is expanded. */
  addAction?: SidebarNavLinkAddAction;
  /** A count at the end of the row; rendered only when the sidebar is expanded. */
  badge?: { count: number; label: string };
}

export function SidebarNavLink({
  to,
  label,
  end = false,
  indent = false,
  testId,
  disabled = false,
  icon,
  collapsed = false,
  hoverContent,
  forceActive = false,
  forceInactive = false,
  pinAction,
  addAction,
  badge,
}: SidebarNavLinkProps) {
  const { currentPath } = useNavigation();
  const active =
    !forceInactive && (forceActive || isPathActive(currentPath, to, end));
  // NavigationLink derives its own aria-current from the path unless told otherwise.
  let ariaCurrent: "page" | "false" | undefined;
  if (active) ariaCurrent = "page";
  else if (forceInactive) ariaCurrent = "false";
  const showPinAction = !collapsed && (pinAction != null || addAction != null);

  const link = (
    <NavigationLink
      to={to}
      end={end}
      data-testid={testId}
      tabIndex={disabled ? -1 : 0}
      aria-label={collapsed ? label : undefined}
      aria-current={ariaCurrent}
      // Announce the disabled state to assistive tech. The visual disabled
      // styling plus tabIndex=-1 + preventDefault gives sighted/keyboard users
      // the right behaviour already; this closes the screen-reader gap so the
      // link doesn't sound "actionable."
      aria-disabled={disabled || undefined}
      onClick={(e) => {
        if (disabled) {
          e.preventDefault();
        }
      }}
      className={cn(
        sidebarNavRowClassName({ indent, collapsed }),
        !collapsed &&
          (active
            ? SIDEBAR_ROW_INTERACTIVE_CLASS.active
            : SIDEBAR_ROW_INTERACTIVE_CLASS.idle),
        disabled && "opacity-50",
        disabled && "pointer-events-none",
        // Constant right reserve so label truncation doesn't reflow on hover.
        showPinAction && "pr-9",
      )}
    >
      {icon ? (
        collapsed ? (
          <SidebarCollapsedIconSlot active={active}>
            {icon}
          </SidebarCollapsedIconSlot>
        ) : (
          <span className={SIDEBAR_ICON_SLOT_CLASS}>{icon}</span>
        )
      ) : null}
      <span className={sidebarNavLabelClassName(collapsed)}>{label}</span>
      {badge && !collapsed ? (
        <span
          data-testid={testId ? `${testId}-badge` : undefined}
          aria-label={badge.label}
          className="ml-auto shrink-0 rounded-full bg-tertiary px-1.5 text-xs text-muted"
        >
          {badge.count}
        </span>
      ) : null}
    </NavigationLink>
  );

  if (!collapsed) {
    if (addAction) {
      return (
        <div className="relative">
          {link}
          <button
            type="button"
            data-testid={addAction.testId}
            aria-label={addAction.label}
            title={addAction.label}
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              addAction.onClick();
            }}
            className={cn(
              "absolute right-1.5 top-1/2 -translate-y-1/2",
              "flex shrink-0 cursor-pointer items-center justify-center rounded-md p-1",
              "text-muted hover:bg-contrast/10 hover:text-contrast",
            )}
          >
            <Plus className="h-3.5 w-3.5" aria-hidden />
          </button>
        </div>
      );
    }
    if (!pinAction) return link;

    // NavigationLink renders an <a>, so the pin toggle is an absolutely
    // positioned sibling rather than a nested button. Bare `group` is safe
    // here: only collapsed rows use it, and this branch is expanded-only.
    return (
      <div className="group relative">
        {link}
        <button
          type="button"
          data-testid={pinAction.testId}
          aria-pressed={pinAction.pinned}
          aria-label={pinAction.label}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            pinAction.onToggle();
          }}
          className={cn(
            "absolute right-1.5 top-1/2 -translate-y-1/2",
            "flex shrink-0 cursor-pointer items-center justify-center rounded-md p-1",
            "text-muted hover:bg-contrast/10 hover:text-contrast",
            hoverRevealActionClassName(pinAction.pinned),
          )}
        >
          <Pin
            className={cn("h-3.5 w-3.5", pinAction.pinned && "fill-current")}
            aria-hidden
          />
        </button>
      </div>
    );
  }

  return (
    <StyledTooltip
      content={hoverContent ?? label}
      placement="right"
      tooltipClassName={
        hoverContent ? "p-0 bg-tertiary text-contrast" : undefined
      }
    >
      {link}
    </StyledTooltip>
  );
}
