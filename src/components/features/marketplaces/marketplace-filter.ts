import type { FacetRailGroup } from "#/components/features/skills/skill-facet-rail";
import { I18nKey } from "#/i18n/declaration";
import type {
  CatalogEntry,
  CatalogKind,
  MarketplaceCardEntry,
} from "#/types/marketplaces";

export type KindTab = CatalogKind | "all";
export type InstallState = "installed" | "not_installed";
export type ContentFacet = "runs_code" | "no_code";
export type MarketplaceFacetGroupId = "status" | "content" | "tag";

export interface MarketplaceFilterState {
  query: string;
  statuses: Set<InstallState>;
  contents: Set<ContentFacet>;
  tags: Set<string>;
}

export const EMPTY_MARKETPLACE_FILTER: MarketplaceFilterState = {
  query: "",
  statuses: new Set(),
  contents: new Set(),
  tags: new Set(),
};

type MarketplaceFacetGroup = FacetRailGroup<MarketplaceFacetGroupId>;

const STATUS_ORDER: readonly InstallState[] = ["installed", "not_installed"];
const CONTENT_ORDER: readonly ContentFacet[] = ["runs_code", "no_code"];

const STATUS_LABEL_KEYS: Record<InstallState, I18nKey> = {
  installed: I18nKey.MARKETPLACES$STATUS_INSTALLED,
  not_installed: I18nKey.MARKETPLACES$STATUS_NOT_INSTALLED,
};

const CONTENT_LABEL_KEYS: Record<ContentFacet, I18nKey> = {
  runs_code: I18nKey.MARKETPLACES$RUNS_CODE,
  no_code: I18nKey.MARKETPLACES$CONTENT_NO_CODE,
};

/** How many tags the rail lists; the rest stay searchable. */
const MAX_TAG_ROWS = 12;

function contentOf(entry: MarketplaceCardEntry): ContentFacet {
  return entry.runs_code ? "runs_code" : "no_code";
}

/** Templates are not installed, so they have no status. */
function statusesOf(entry: MarketplaceCardEntry): InstallState[] {
  if (entry.installed === null) return [];
  return [entry.installed ? "installed" : "not_installed"];
}

function matchesQuery(entry: MarketplaceCardEntry, query: string): boolean {
  const needle = query.trim().toLowerCase();
  if (!needle) return true;
  return [
    entry.name,
    entry.title,
    entry.description ?? "",
    entry.marketplace,
    entry.install_source?.source ?? "",
    ...entry.tags,
  ]
    .join(" ")
    .toLowerCase()
    .includes(needle);
}

function matchesTab(entry: MarketplaceCardEntry, tab: KindTab): boolean {
  return tab === "all" || entry.kind === tab;
}

function matchesGroup(
  entry: MarketplaceCardEntry,
  filter: MarketplaceFilterState,
  group: MarketplaceFacetGroupId,
): boolean {
  switch (group) {
    case "status":
      return (
        filter.statuses.size === 0 ||
        statusesOf(entry).some((status) => filter.statuses.has(status))
      );
    case "content":
      return (
        filter.contents.size === 0 || filter.contents.has(contentOf(entry))
      );
    case "tag":
      return (
        filter.tags.size === 0 || entry.tags.some((tag) => filter.tags.has(tag))
      );
    default:
      return true;
  }
}

const FACET_GROUPS: readonly MarketplaceFacetGroupId[] = [
  "status",
  "content",
  "tag",
];

/**
 * Facets OR within a group and AND across groups, as the Skills page does.
 * `except` leaves one group out, for that group's own counts.
 */
function matchesFacets(
  entry: MarketplaceCardEntry,
  filter: MarketplaceFilterState,
  except?: MarketplaceFacetGroupId,
): boolean {
  return FACET_GROUPS.every(
    (group) => group === except || matchesGroup(entry, filter, group),
  );
}

export function filterEntries(
  entries: MarketplaceCardEntry[],
  tab: KindTab,
  filter: MarketplaceFilterState,
): MarketplaceCardEntry[] {
  return entries.filter(
    (entry) =>
      matchesTab(entry, tab) &&
      matchesQuery(entry, filter.query) &&
      matchesFacets(entry, filter),
  );
}

export function countActiveFacets(filter: MarketplaceFilterState): number {
  return filter.statuses.size + filter.contents.size + filter.tags.size;
}

/**
 * Facet rows for the current tab and search. A row's count applies the other
 * groups' selections but not its own group's, so it says how many entries
 * the row matches given everything else that is selected.
 */
export function buildFacetGroups(
  entries: MarketplaceCardEntry[],
  tab: KindTab,
  filter: MarketplaceFilterState,
): MarketplaceFacetGroup[] {
  const scoped = entries.filter(
    (entry) => matchesTab(entry, tab) && matchesQuery(entry, filter.query),
  );
  const scopedFor = (group: MarketplaceFacetGroupId) =>
    scoped.filter((entry) => matchesFacets(entry, filter, group));

  const forStatus = scopedFor("status");
  const statusCounts = STATUS_ORDER.map(
    (status) => forStatus.filter((e) => statusesOf(e).includes(status)).length,
  );
  const forContent = scopedFor("content");
  const contentCounts = CONTENT_ORDER.map(
    (value) => forContent.filter((e) => contentOf(e) === value).length,
  );

  const countTags = (list: MarketplaceCardEntry[]) => {
    const counts = new Map<string, number>();
    for (const entry of list) {
      for (const tag of entry.tags) counts.set(tag, (counts.get(tag) ?? 0) + 1);
    }
    return counts;
  };
  // Rows are picked from the tab and search alone, as on the Skills page, so
  // the other groups' selections cannot make the tag group vanish mid-click.
  const topTags = Array.from(countTags(scoped).entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, MAX_TAG_ROWS)
    .map(([tag]) => tag);
  const shown = new Set(topTags);
  // A selected tag stays visible even when it drops out of the top rows.
  const selectedExtra = Array.from(filter.tags).filter(
    (tag) => !shown.has(tag),
  );
  const tagCounts = countTags(scopedFor("tag"));
  const tagRows = [...topTags, ...selectedExtra].map((tag) => {
    const n = tagCounts.get(tag) ?? 0;
    return {
      value: tag,
      label: tag,
      count: n,
      checked: filter.tags.has(tag),
      disabled: n === 0 && !filter.tags.has(tag),
    };
  });

  const hasInstallableEntries =
    scoped.some((entry) => entry.installed !== null) ||
    filter.statuses.size > 0;

  const groups: MarketplaceFacetGroup[] = [];
  if (hasInstallableEntries) {
    groups.push({
      id: "status",
      labelKey: I18nKey.COMMON$STATUS,
      rows: STATUS_ORDER.map((status, i) => ({
        value: status,
        labelKey: STATUS_LABEL_KEYS[status],
        count: statusCounts[i],
        checked: filter.statuses.has(status),
        disabled: statusCounts[i] === 0 && !filter.statuses.has(status),
      })),
    });
  }
  groups.push({
    id: "content",
    labelKey: I18nKey.COMMON$CONTENT,
    rows: CONTENT_ORDER.map((value, i) => ({
      value,
      labelKey: CONTENT_LABEL_KEYS[value],
      count: contentCounts[i],
      checked: filter.contents.has(value),
      disabled: contentCounts[i] === 0 && !filter.contents.has(value),
    })),
  });
  if (tagRows.length > 0) {
    groups.push({
      id: "tag",
      labelKey: I18nKey.MARKETPLACES$FACET_TAGS,
      rows: tagRows,
    });
  }
  return groups;
}

export function toggleFacet(
  filter: MarketplaceFilterState,
  groupId: MarketplaceFacetGroupId,
  value: string,
): MarketplaceFilterState {
  const toggle = <T>(set: Set<T>, item: T): Set<T> => {
    const next = new Set(set);
    if (next.has(item)) next.delete(item);
    else next.add(item);
    return next;
  };
  switch (groupId) {
    case "status": {
      const status = STATUS_ORDER.find((known) => known === value);
      return status
        ? { ...filter, statuses: toggle(filter.statuses, status) }
        : filter;
    }
    case "content": {
      const content = CONTENT_ORDER.find((known) => known === value);
      return content
        ? { ...filter, contents: toggle(filter.contents, content) }
        : filter;
    }
    case "tag":
      return { ...filter, tags: toggle(filter.tags, value) };
    default:
      return filter;
  }
}

/** Entries per kind, for the kind tabs. */
export function countByKind(
  entries: CatalogEntry[],
): Record<CatalogKind, number> {
  const counts: Record<CatalogKind, number> = {
    mcp: 0,
    skill: 0,
    plugin: 0,
    app: 0,
    automation: 0,
  };
  for (const entry of entries) counts[entry.kind] += 1;
  return counts;
}
