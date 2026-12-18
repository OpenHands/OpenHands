import type { CSSProperties } from "react";
import {
  BookOpen,
  Code2,
  Kanban,
  LayoutGrid,
  PenTool,
  Puzzle,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { AutomationCardIcon } from "#/components/features/automations/recommended-automations-section";
import { McpLogoBadge } from "#/components/features/mcp-logo-badge";
import { isRecommendedAutomation } from "#/utils/automation-catalog";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import { cn } from "#/utils/utils";
import type { CatalogEntry } from "#/types/marketplaces";
import {
  getAppTileTheme,
  type AppTileTheme,
} from "./marketplace-entry-metadata";

export type CatalogBadgeSize = "sm" | "md" | "lg";

interface CatalogEntryBadgeProps {
  entry: CatalogEntry;
  size?: CatalogBadgeSize;
}

const APP_ICONS: Record<AppTileTheme["iconKey"], LucideIcon> = {
  kanban: Kanban,
  vscode: Code2,
  whiteboard: PenTool,
  generic: LayoutGrid,
};

/** Consistent tile dimensions and radii across all 5 kinds and icon variants. */
const TILE_SIZE_CLASSES: Record<CatalogBadgeSize, string> = {
  sm: "h-8 w-8 rounded-lg [&>svg]:h-4 [&>svg]:w-4",
  md: "h-10 w-10 rounded-lg [&>svg]:h-5 [&>svg]:w-5",
  lg: "h-14 w-14 rounded-2xl [&>svg]:h-7 [&>svg]:w-7",
};

/** Size override for components whose built-in `md` is already 40×40 rounded-lg. */
function badgeSizeOverride(size: CatalogBadgeSize): string | undefined {
  return size === "md" ? undefined : TILE_SIZE_CLASSES[size];
}

/**
 * Consistent icon badge across all 5 kinds: full-color brand tiles for MCP
 * servers and Apps, uniform-sized Automation icons, and default theme neutral
 * tiles with distinct icons for Skills, Plugins, and fallback Automations.
 */
export function CatalogEntryBadge({
  entry,
  size = "md",
}: CatalogEntryBadgeProps) {
  const testId = `catalog-entry-logo-${entry.kind}-${entry.name}`;
  const sizeOverride = badgeSizeOverride(size);

  if (entry.kind === "mcp") {
    return (
      <McpLogoBadge
        testId={testId}
        size="md"
        className={sizeOverride}
        entry={
          isIntegrationCatalogEntry(entry.manifest) ? entry.manifest : null
        }
      />
    );
  }

  if (entry.kind === "app") {
    const appTheme = getAppTileTheme(entry.name);
    const Icon = APP_ICONS[appTheme.iconKey];
    return (
      <span
        aria-hidden="true"
        title={entry.title}
        data-testid={testId}
        className={cn(
          "inline-flex shrink-0 items-center justify-center shadow-badge-inset marketplace-app-tile",
          TILE_SIZE_CLASSES[size],
        )}
        style={
          {
            "--marketplace-tile-bg": appTheme.colorToken,
            "--marketplace-tile-accent": appTheme.colorToken,
          } as CSSProperties
        }
      >
        <Icon strokeWidth={2} />
      </span>
    );
  }

  if (entry.kind === "automation" && isRecommendedAutomation(entry.manifest)) {
    return (
      <AutomationCardIcon
        automation={entry.manifest}
        size="md"
        className={sizeOverride}
        testId={testId}
      />
    );
  }

  const KindIcon =
    entry.kind === "skill" ? BookOpen : entry.kind === "plugin" ? Puzzle : Zap;

  return (
    <span
      aria-hidden="true"
      title={entry.title}
      data-testid={testId}
      className={cn(
        "inline-flex shrink-0 items-center justify-center border border-contrast/10 bg-surface-raised text-contrast shadow-badge-inset",
        TILE_SIZE_CLASSES[size],
      )}
    >
      <KindIcon strokeWidth={1.9} />
    </span>
  );
}
