import { Blocks, Package, Workflow, type LucideIcon } from "lucide-react";
import { AutomationCardIcon } from "#/components/features/automations/recommended-automations-section";
import { McpLogoBadge } from "#/components/features/mcp-logo-badge";
import { SkillIconBadge } from "#/components/features/skills/skill-icon-badge";
import { isRecommendedAutomation } from "#/utils/automation-catalog";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import type { CatalogEntry } from "#/types/marketplaces";

interface CatalogEntryBadgeProps {
  entry: CatalogEntry;
}

const KIND_ICONS: Record<"app" | "plugin" | "automation", LucideIcon> = {
  app: Blocks,
  plugin: Package,
  automation: Workflow,
};

/**
 * The icon slot, drawn by each kind's own page components: the Skills badge
 * for a skill, the integration logo for an MCP server, the Templates page's
 * icon for an automation template, and the kind's icon in the same chrome for
 * the rest (and for a template of an unexpected shape).
 */
export function CatalogEntryBadge({ entry }: CatalogEntryBadgeProps) {
  const testId = `catalog-entry-logo-${entry.kind}-${entry.name}`;

  if (entry.kind === "skill") {
    return <SkillIconBadge skillName={entry.name} />;
  }
  if (entry.kind === "mcp") {
    return (
      <McpLogoBadge
        testId={testId}
        entry={
          isIntegrationCatalogEntry(entry.manifest) ? entry.manifest : null
        }
      />
    );
  }
  if (entry.kind === "automation" && isRecommendedAutomation(entry.manifest)) {
    return (
      <AutomationCardIcon
        automation={entry.manifest}
        size="base"
        testId={testId}
      />
    );
  }

  const Icon = KIND_ICONS[entry.kind];
  return (
    <McpLogoBadge
      entry={null}
      testId={testId}
      fallback={<Icon className="h-5 w-5" strokeWidth={2.25} />}
    />
  );
}
