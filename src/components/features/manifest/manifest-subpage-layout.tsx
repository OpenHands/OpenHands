import type { ComponentType } from "react";
import { NavigationLink } from "#/components/shared/navigation-link";
import {
  SIDEBAR_ROW_INTERACTIVE_CLASS,
  sidebarNavRowClassName,
} from "#/components/features/sidebar/sidebar-layout";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import { cn } from "#/utils/utils";

/** A Lucide icon or an SVG component imported with `?react`. */
type SubPageNavIcon = ComponentType<{
  width?: number;
  height?: number;
  "aria-hidden"?: boolean;
}>;

export interface SubPageNavItem {
  to: string;
  label: string;
  Icon: SubPageNavIcon;
  testId: string;
}

interface ManifestSubpageLayoutProps {
  /** The section heading above the desktop navigation. */
  heading: string;
  /** Prefix for the desktop/mobile nav testids. */
  navTestIdBase: string;
  items: SubPageNavItem[];
  /** Takes the place of the navigation, for a task the page is busy with. */
  aside?: React.ReactNode;
  children: React.ReactNode;
}

function SubPageNavLink({ item }: { item: SubPageNavItem }) {
  return (
    <NavigationLink
      to={item.to}
      end
      data-testid={item.testId}
      className={({ isActive }) =>
        cn(
          sidebarNavRowClassName(),
          "truncate whitespace-nowrap",
          isActive
            ? SIDEBAR_ROW_INTERACTIVE_CLASS.active
            : SIDEBAR_ROW_INTERACTIVE_CLASS.idle,
        )
      }
    >
      <span className="shrink-0 flex items-center justify-center">
        <item.Icon width={16} height={16} aria-hidden />
      </span>
      <span className="truncate">{item.label}</span>
    </NavigationLink>
  );
}

/**
 * The shell of a manifest-declared sub-page: a sticky desktop aside and a
 * horizontal mobile strip around a settings-like scrolling content column.
 * Purely presentational — what the items are, and whether any exist at all,
 * is the caller's (ultimately the manifest's) statement.
 */
export function ManifestSubpageLayout({
  heading,
  navTestIdBase,
  items,
  aside,
  children,
}: ManifestSubpageLayoutProps) {
  return (
    <div className="flex h-full gap-4 lg:gap-10 lg:pl-10">
      <aside
        data-testid={`${navTestIdBase}-desktop`}
        className="hidden lg:flex lg:w-65 lg:shrink-0 lg:flex-col lg:gap-2 lg:sticky lg:top-8 lg:self-start"
      >
        {aside ?? (
          <>
            <span className="px-2 text-sm font-normal text-contrast">
              {heading}
            </span>
            <div className="flex flex-col gap-0.5 pt-0.5">
              {items.map((item) => (
                <SubPageNavLink key={item.to} item={item} />
              ))}
            </div>
          </>
        )}
      </aside>
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-200 flex-col gap-6">
          {aside ? (
            <div className="lg:hidden">{aside}</div>
          ) : (
            <nav
              data-testid={`${navTestIdBase}-mobile`}
              className="lg:hidden flex gap-1 overflow-x-auto border-b border-border pb-2"
            >
              {items.map((item) => (
                <SubPageNavLink key={item.to} item={item} />
              ))}
            </nav>
          )}
          {children}
        </div>
      </main>
    </div>
  );
}
