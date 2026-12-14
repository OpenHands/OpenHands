import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AutomationCardIcon } from "#/components/features/automations/recommended-automations-section";
import { CatalogEntryBadge } from "#/components/features/marketplaces/catalog-entry-badge";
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
          entry={linear.manifest}
        />,
      ),
    );
  });

  it("draws a template with the Templates page's icon", () => {
    const template = bundled("automation", "github-pr-reviewer");
    if (!isRecommendedAutomation(template.manifest)) throw new Error("shape");

    expect(markup(<CatalogEntryBadge entry={template} />)).toBe(
      markup(
        <AutomationCardIcon
          automation={template.manifest}
          size="base"
          testId="catalog-entry-logo-automation-github-pr-reviewer"
        />,
      ),
    );
  });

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
