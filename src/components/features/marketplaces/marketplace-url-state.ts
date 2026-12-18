import type { CatalogEntry, CatalogKind } from "#/types/marketplaces";
import type {
  ContentFacet,
  InstallState,
  KindTab,
  MarketplaceFilterState,
} from "./marketplace-filter";

export type MarketplaceGroupBy = "none" | "source" | "kind";

export type MarketplaceDetailTab = "files" | "security" | "usage";

/** Canonical URL path slugs for each catalog kind. */
const CATALOG_KIND_SLUGS: Record<CatalogKind, string> = {
  app: "apps",
  mcp: "mcp",
  skill: "skills",
  plugin: "plugins",
  automation: "automations",
};

const SLUG_TO_KIND: Record<string, CatalogKind> = {
  app: "app",
  apps: "app",
  mcp: "mcp",
  skill: "skill",
  skills: "skill",
  plugin: "plugin",
  plugins: "plugin",
  automation: "automation",
  automations: "automation",
};

export const MARKETPLACE_URL_PARAMS = {
  KIND: "kind",
  GROUP: "group",
  SOURCE: "source",
  SOURCES: "sources",
  QUERY: "q",
  STATUS: "status",
  CONTENT: "content",
  TAG: "tag",
  TAB: "tab",
  FILE: "file",
  FROM: "from",
} as const;

export function parseCatalogKindSlug(
  slug: string | undefined,
): CatalogKind | null {
  if (!slug) return null;
  return SLUG_TO_KIND[slug.toLowerCase()] ?? null;
}

function isMarketplaceGroupBy(
  value: string | null,
): value is MarketplaceGroupBy {
  return value === "none" || value === "source" || value === "kind";
}

export function isMarketplaceDetailTab(
  value: string | null,
): value is MarketplaceDetailTab {
  return value === "files" || value === "security" || value === "usage";
}

interface ParsedMarketplaceUrlState {
  tab: KindTab;
  groupBy: MarketplaceGroupBy;
  selectedSources: Set<string>;
  filter: MarketplaceFilterState;
}

function parseListParam(params: URLSearchParams, key: string): string[] {
  const values: string[] = [];
  for (const raw of params.getAll(key)) {
    for (const part of raw.split(",")) {
      const trimmed = part.trim();
      if (trimmed) values.push(trimmed);
    }
  }
  return values;
}

function parseMarketplaceSearchParams(
  search: string | undefined,
): ParsedMarketplaceUrlState {
  const params = new URLSearchParams(search ?? "");

  const tab: KindTab =
    parseCatalogKindSlug(
      params.get(MARKETPLACE_URL_PARAMS.KIND) ?? undefined,
    ) ?? "all";

  const rawGroup = params.get(MARKETPLACE_URL_PARAMS.GROUP);
  const groupBy: MarketplaceGroupBy = isMarketplaceGroupBy(rawGroup)
    ? rawGroup
    : "none";

  const selectedSources = new Set<string>([
    ...parseListParam(params, MARKETPLACE_URL_PARAMS.SOURCE),
    ...parseListParam(params, MARKETPLACE_URL_PARAMS.SOURCES),
  ]);

  const statuses = new Set<InstallState>(
    parseListParam(params, MARKETPLACE_URL_PARAMS.STATUS).filter(
      (v): v is InstallState => v === "installed" || v === "not_installed",
    ),
  );

  const contents = new Set<ContentFacet>(
    parseListParam(params, MARKETPLACE_URL_PARAMS.CONTENT).filter(
      (v): v is ContentFacet => v === "runs_code" || v === "no_code",
    ),
  );

  const tags = new Set<string>(
    parseListParam(params, MARKETPLACE_URL_PARAMS.TAG),
  );

  const query = params.get(MARKETPLACE_URL_PARAMS.QUERY) ?? "";

  return {
    tab,
    groupBy,
    selectedSources,
    filter: {
      query,
      statuses,
      contents,
      tags,
    },
  };
}

/**
 * The catalog state of the page being opened: the router's search, or the
 * browser's where no router search is known.
 */
export function readMarketplaceUrlState(
  currentSearch: string | null | undefined,
): ParsedMarketplaceUrlState {
  return parseMarketplaceSearchParams(
    currentSearch ??
      (typeof window !== "undefined" ? window.location.search : ""),
  );
}

export function serializeMarketplaceSearchParams(
  state: ParsedMarketplaceUrlState,
): string {
  const params = new URLSearchParams();
  if (state.tab !== "all") {
    params.set(MARKETPLACE_URL_PARAMS.KIND, state.tab);
  }
  if (state.groupBy !== "none") {
    params.set(MARKETPLACE_URL_PARAMS.GROUP, state.groupBy);
  }
  const sources = Array.from(state.selectedSources).sort();
  if (sources.length === 1) {
    params.set(MARKETPLACE_URL_PARAMS.SOURCE, sources[0]);
  } else if (sources.length > 1) {
    params.set(MARKETPLACE_URL_PARAMS.SOURCES, sources.join(","));
  }
  if (state.filter.query.trim()) {
    params.set(MARKETPLACE_URL_PARAMS.QUERY, state.filter.query);
  }
  if (state.filter.statuses.size > 0) {
    params.set(
      MARKETPLACE_URL_PARAMS.STATUS,
      Array.from(state.filter.statuses).sort().join(","),
    );
  }
  if (state.filter.contents.size > 0) {
    params.set(
      MARKETPLACE_URL_PARAMS.CONTENT,
      Array.from(state.filter.contents).sort().join(","),
    );
  }
  if (state.filter.tags.size > 0) {
    params.set(
      MARKETPLACE_URL_PARAMS.TAG,
      Array.from(state.filter.tags).sort().join(","),
    );
  }
  const serialized = params.toString();
  return serialized ? `?${serialized}` : "";
}

/** The item's full-page path; `returnSearch` is the catalog state to go back to. */
export function buildMarketplaceItemPath(
  entry: Pick<CatalogEntry, "marketplace" | "kind" | "name">,
  returnSearch?: string,
): string {
  const base = `/marketplace/${encodeURIComponent(entry.marketplace)}/${CATALOG_KIND_SLUGS[entry.kind]}/${encodeURIComponent(entry.name)}`;
  const params = new URLSearchParams();
  const cleaned = returnSearch?.replace(/^\?/, "");
  if (cleaned) {
    params.set(MARKETPLACE_URL_PARAMS.FROM, cleaned);
  }
  const qs = params.toString();
  return qs ? `${base}?${qs}` : base;
}

export function buildMarketplaceCatalogPath(search?: string | null): string {
  if (!search) return "/marketplace";
  const cleaned = search.startsWith("?") ? search.slice(1) : search;
  return cleaned ? `/marketplace?${cleaned}` : "/marketplace";
}
