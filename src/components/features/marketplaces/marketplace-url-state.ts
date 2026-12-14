import type { CatalogEntry, CatalogKind } from "#/types/marketplaces";
import { isCatalogKind } from "#/types/marketplaces";
import type {
  ContentFacet,
  InstallState,
  KindTab,
  MarketplaceFilterState,
} from "./marketplace-filter";

export type MarketplaceGroupBy = "none" | "source" | "kind";

export type MarketplaceDetailTab = "overview" | "files" | "security" | "usage";

/** Canonical URL path slugs for each catalog kind. */
export const CATALOG_KIND_SLUGS: Record<CatalogKind, string> = {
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
  PEEK: "peek",
  TAB: "tab",
  FILE: "file",
  FROM: "from",
} as const;

export const MARKETPLACE_DETAIL_TABS: readonly MarketplaceDetailTab[] = [
  "overview",
  "files",
  "security",
  "usage",
];

export function parseCatalogKindSlug(
  slug: string | undefined,
): CatalogKind | null {
  if (!slug) return null;
  return SLUG_TO_KIND[slug.toLowerCase()] ?? null;
}

export function isMarketplaceGroupBy(
  value: string | null,
): value is MarketplaceGroupBy {
  return value === "none" || value === "source" || value === "kind";
}

export function isMarketplaceDetailTab(
  value: string | null,
): value is MarketplaceDetailTab {
  return (
    value === "overview" ||
    value === "files" ||
    value === "security" ||
    value === "usage"
  );
}

export interface ParsedMarketplaceUrlState {
  tab: KindTab;
  groupBy: MarketplaceGroupBy;
  selectedSources: Set<string>;
  filter: MarketplaceFilterState;
  /** `<kindSlug>/<name>` or `<kind>:<name>@<marketplace>` */
  peek: string | null;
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

export function parseMarketplaceSearchParams(
  search: string | undefined,
): ParsedMarketplaceUrlState {
  const params = new URLSearchParams(search ?? "");

  const rawKind = params.get(MARKETPLACE_URL_PARAMS.KIND);
  const parsedKind = rawKind ? parseCatalogKindSlug(rawKind) : null;
  const tab: KindTab =
    parsedKind ?? (rawKind && isCatalogKind(rawKind) ? rawKind : "all");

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
  const peek = params.get(MARKETPLACE_URL_PARAMS.PEEK)?.trim() || null;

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
    peek,
  };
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
  if (state.peek) {
    params.set(MARKETPLACE_URL_PARAMS.PEEK, state.peek);
  }
  const serialized = params.toString();
  return serialized ? `?${serialized}` : "";
}

export function formatPeekParam(
  entry: Pick<CatalogEntry, "kind" | "name" | "marketplace">,
): string {
  return `${CATALOG_KIND_SLUGS[entry.kind]}/${entry.name}`;
}

export function findEntryByPeekParam<
  T extends Pick<CatalogEntry, "id" | "kind" | "name" | "marketplace">,
>(entries: readonly T[], peek: string | null): T | null {
  if (!peek) return null;
  const byId = entries.find((entry) => entry.id === peek);
  if (byId) return byId;

  const slashIdx = peek.indexOf("/");
  if (slashIdx <= 0) return null;
  const kind = parseCatalogKindSlug(peek.slice(0, slashIdx));
  const rest = peek.slice(slashIdx + 1);
  if (!kind || !rest) return null;

  const atIdx = rest.lastIndexOf("@");
  if (atIdx > 0) {
    const name = rest.slice(0, atIdx);
    const marketplace = rest.slice(atIdx + 1);
    return (
      entries.find(
        (entry) =>
          entry.kind === kind &&
          entry.name === name &&
          entry.marketplace === marketplace,
      ) ?? null
    );
  }

  return (
    entries.find((entry) => entry.kind === kind && entry.name === rest) ?? null
  );
}

export interface MarketplaceItemLinkOptions {
  tab?: MarketplaceDetailTab;
  file?: string;
  returnSearch?: string;
}

export function buildMarketplaceItemPath(
  entry: Pick<CatalogEntry, "marketplace" | "kind" | "name">,
  options?: MarketplaceItemLinkOptions,
): string {
  const base = `/marketplace/${encodeURIComponent(entry.marketplace)}/${CATALOG_KIND_SLUGS[entry.kind]}/${encodeURIComponent(entry.name)}`;
  const params = new URLSearchParams();
  if (options?.tab && options.tab !== "overview") {
    params.set(MARKETPLACE_URL_PARAMS.TAB, options.tab);
  }
  if (options?.file) {
    params.set(MARKETPLACE_URL_PARAMS.FILE, options.file);
  }
  if (options?.returnSearch) {
    const cleaned = options.returnSearch.startsWith("?")
      ? options.returnSearch.slice(1)
      : options.returnSearch;
    if (cleaned) {
      params.set(MARKETPLACE_URL_PARAMS.FROM, cleaned);
    }
  }
  const qs = params.toString();
  return qs ? `${base}?${qs}` : base;
}

export function buildMarketplaceCatalogPath(search?: string | null): string {
  if (!search) return "/marketplace";
  const cleaned = search.startsWith("?") ? search.slice(1) : search;
  return cleaned ? `/marketplace?${cleaned}` : "/marketplace";
}
