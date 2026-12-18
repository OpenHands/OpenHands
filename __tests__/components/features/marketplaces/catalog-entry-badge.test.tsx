import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AutomationCardIcon } from "#/components/features/automations/recommended-automations-section";
import {
  CatalogEntryBadge,
  type CatalogBadgeSize,
} from "#/components/features/marketplaces/catalog-entry-badge";
import { McpLogoBadge } from "#/components/features/mcp-logo-badge";
import { isRecommendedAutomation } from "#/utils/automation-catalog";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import type { CatalogEntry, CatalogKind } from "#/types/marketplaces";

const catalog = buildDefaultMarketplaceCatalog();

function bundled(kind: CatalogKind, name: string): CatalogEntry {
  const entry = catalog.find((e) => e.kind === kind && e.name === name);
  if (!entry) throw new Error(`no ${kind} ${name} in the bundled catalog`);
  return entry;
}

function markup(element: React.ReactElement): string {
  const { container, unmount } = render(element);
  const html = container.innerHTML;
  unmount();
  return html;
}

describe("CatalogEntryBadge", () => {
  it("draws an MCP server with its integration logo", () => {
    const linear = bundled("mcp", "linear");
    if (!isIntegrationCatalogEntry(linear.manifest)) throw new Error("shape");

    expect(markup(<CatalogEntryBadge entry={linear} />)).toBe(
      markup(
        <McpLogoBadge
          testId="catalog-entry-logo-mcp-linear"
          size="md"
          entry={linear.manifest}
        />,
      ),
    );
  });

  it("draws a template with the Templates page's md icon", () => {
    const template = bundled("automation", "github-pr-reviewer");
    if (!isRecommendedAutomation(template.manifest)) throw new Error("shape");

    expect(markup(<CatalogEntryBadge entry={template} />)).toBe(
      markup(
        <AutomationCardIcon
          automation={template.manifest}
          size="md"
          testId="catalog-entry-logo-automation-github-pr-reviewer"
        />,
      ),
    );
  });

  it.each<[CatalogBadgeSize, string, string]>([
    ["sm", "h-8", "w-8"],
    ["md", "h-10", "w-10"],
    ["lg", "h-14", "w-14"],
  ])(
    "keeps consistent %s dimensions (%s %s) across brand, app, SVG, and fallback icons",
    (size, heightClass, widthClass) => {
      const entries: CatalogEntry[] = [
        bundled("mcp", "linear"),
        bundled("app", "whiteboard"),
        bundled("skill", "github"),
        bundled("plugin", "pr-review"),
        bundled("automation", "github-pr-reviewer"),
        {
          ...bundled("automation", "github-pr-reviewer"),
          name: "icon-automation",
          manifest: {
            ...(bundled("automation", "github-pr-reviewer").manifest as Record<
              string,
              unknown
            >),
            id: "icon-automation",
            icon: "sparkles",
          },
        },
      ];

      for (const entry of entries) {
        const { unmount } = render(
          <CatalogEntryBadge entry={entry} size={size} />,
        );
        const badge = screen.getByTestId(
          `catalog-entry-logo-${entry.kind}-${entry.name}`,
        );
        expect(badge).toHaveClass(heightClass, widthClass);
        unmount();
      }
    },
  );

  it.each<[CatalogKind, unknown]>([
    ["mcp", null],
    ["mcp", { id: 1 }],
    ["automation", { id: "t", requires: [] }],
    ["automation", null],
    ["app", null],
    ["plugin", null],
  ])(
    "falls back to the kind's icon for a %s whose manifest is %j",
    (kind, manifest) => {
      render(
        <CatalogEntryBadge
          entry={{ ...bundled("app", "whiteboard"), kind, name: "x", manifest }}
        />,
      );

      expect(screen.getByTestId(`catalog-entry-logo-${kind}-x`)).toBeVisible();
    },
  );
});
