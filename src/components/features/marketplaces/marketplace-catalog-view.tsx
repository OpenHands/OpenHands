import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React from "react";
import { useTranslation } from "react-i18next";
import { X } from "lucide-react";
import { SkillFacetRail } from "#/components/features/skills/skill-facet-rail";
import { SkillFiltersModal } from "#/components/features/skills/skill-filters-modal";
import { SkillsToolbar } from "#/components/features/skills/skills-toolbar";
import { useNavigation } from "#/context/navigation-context";
import { I18nKey } from "#/i18n/declaration";
import {
  extensionModuleCardGridClassName,
  extensionModuleCardGridContainerClassName,
  extensionModuleEmptyStateClassName,
} from "#/utils/extension-module-card-classes";
import type {
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { CatalogEntryCard } from "./catalog-entry-card";
import {
  buildFacetGroups,
  countActiveFacets,
  countByKind,
  EMPTY_MARKETPLACE_FILTER,
  filterEntries,
  toggleFacet,
  type KindTab,
  type MarketplaceFacetGroupId,
  type MarketplaceFilterState,
} from "./marketplace-filter";
import { MarketplaceGroupRail } from "./marketplace-group-rail";
import { MarketplaceKindTabs } from "./marketplace-kind-tabs";
import {
  MarketplaceKindGroups,
  MarketplaceSourceGroups,
} from "./marketplace-source-groups";
import {
  buildMarketplaceItemPath,
  parseMarketplaceSearchParams,
  serializeMarketplaceSearchParams,
  type MarketplaceGroupBy,
} from "./marketplace-url-state";

/** What an entry's action says and does; the catalog's source decides. */
interface CatalogEntryAction {
  isBusy: boolean;
  /** Why it cannot be installed here; the action is disabled. */
  blockedReason?: string;
  onAction: () => void;
}

interface MarketplaceCatalogViewProps {
  entries: MarketplaceCardEntry[];
  sources?: readonly MarketplaceSource[];
  hiddenSources?: ReadonlySet<string>;
  selectedSources?: ReadonlySet<string>;
  onSelectedSourcesChange?: (next: Set<string>) => void;
  onHideSource?: (name: string) => void;
  actionFor: (entry: MarketplaceCardEntry) => CatalogEntryAction;
}

const EMPTY_SET: ReadonlySet<string> = new Set();

/** The page title, with `action` on its right. */
export function MarketplaceHeader({
  action,
  subtitle,
}: {
  action?: React.ReactNode;
  subtitle?: string;
}) {
  const { t } = useTranslation("openhands");
  return (
    <div className="flex min-w-0 flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
      <div className="min-w-0 space-y-1">
        <h2 className="text-xl font-semibold leading-6 text-foreground">
          {t(I18nKey.MARKETPLACES$TITLE)}
        </h2>
        <p className="max-w-2xl text-sm text-tertiary-light">
          {subtitle ?? t(I18nKey.MARKETPLACES$PAGE_DESCRIPTION)}
        </p>
      </div>
      {action}
    </div>
  );
}

/**
 * Unified Marketplace catalog view: kind tabs, search, left-rail Group radio
 * options (on the "All" tab) + Status/Content/Tags facets, clickable cards →
 * direct CTA actions, URL-synced state, and canonical
 * `/marketplace/:source/:kind/:name` full-page links.
 */
export function MarketplaceCatalogView({
  entries,
  sources = [],
  hiddenSources = EMPTY_SET,
  selectedSources: controlledSources,
  onSelectedSourcesChange,
  onHideSource,
  actionFor,
}: MarketplaceCatalogViewProps) {
  const { t } = useTranslation("openhands");
  const { navigate, currentPath, currentSearch } = useNavigation();

  const initialUrlState = React.useMemo(
    () =>
      parseMarketplaceSearchParams(
        currentSearch ??
          (typeof window !== "undefined" ? window.location.search : ""),
      ),
    [],
  );

  const [tab, setTab] = React.useState<KindTab>(initialUrlState.tab);
  const [groupBy, setGroupBy] = React.useState<MarketplaceGroupBy>(
    initialUrlState.groupBy,
  );
  const [uncontrolledSources, setUncontrolledSources] = React.useState<
    Set<string>
  >(initialUrlState.selectedSources);
  const [filter, setFilter] = React.useState<MarketplaceFilterState>(
    initialUrlState.filter,
  );
  const [isFiltersModalOpen, setIsFiltersModalOpen] = React.useState(false);
  const selectedSources = controlledSources ?? uncontrolledSources;
  const setSelectedSources = React.useCallback(
    (
      updater: Set<string> | ((current: ReadonlySet<string>) => Set<string>),
    ) => {
      const next =
        typeof updater === "function" ? updater(selectedSources) : updater;
      if (onSelectedSourcesChange) {
        onSelectedSourcesChange(next);
      } else {
        setUncontrolledSources(next);
      }
    },
    [onSelectedSourcesChange, selectedSources],
  );

  const sourcesByName = React.useMemo(() => {
    const map = new Map<string, MarketplaceSource>();
    for (const source of sources) {
      map.set(source.name, source);
    }
    return map;
  }, [sources]);

  // Filter out entries belonging to hidden sources first.
  const entriesFromVisibleSources = React.useMemo(
    () => entries.filter((entry) => !hiddenSources.has(entry.marketplace)),
    [entries, hiddenSources],
  );

  // Apply selected sources filter (e.g. from Manage Sources › Browse or URL).
  const sourceScopedEntries = React.useMemo(
    () =>
      selectedSources.size === 0
        ? entriesFromVisibleSources
        : entriesFromVisibleSources.filter((entry) =>
            selectedSources.has(entry.marketplace),
          ),
    [entriesFromVisibleSources, selectedSources],
  );

  const counts = React.useMemo(
    () => countByKind(sourceScopedEntries),
    [sourceScopedEntries],
  );
  const groups = React.useMemo(
    () => buildFacetGroups(sourceScopedEntries, tab, filter),
    [sourceScopedEntries, tab, filter],
  );
  const visible = React.useMemo(
    () => filterEntries(sourceScopedEntries, tab, filter),
    [sourceScopedEntries, tab, filter],
  );

  const activeFacets = countActiveFacets(filter);
  const effectiveGroupBy: MarketplaceGroupBy = tab === "all" ? groupBy : "none";
  const serializedSearch = React.useMemo(
    () =>
      serializeMarketplaceSearchParams({
        tab,
        groupBy: effectiveGroupBy,
        selectedSources: new Set(selectedSources),
        filter,
      }),
    [tab, effectiveGroupBy, selectedSources, filter],
  );

  // Keep the browser URL bar synced with active filters, grouping
  // without triggering full router transitions or breaking non-router tests.
  const isFirstUrlSync = React.useRef(true);
  React.useEffect(() => {
    if (isFirstUrlSync.current) {
      isFirstUrlSync.current = false;
      return;
    }
    if (typeof window === "undefined") return;
    if (window.location.pathname !== currentPath) return;
    const nextUrl = `${window.location.pathname}${serializedSearch}`;
    if (window.location.pathname + window.location.search !== nextUrl) {
      window.history.replaceState(window.history.state, "", nextUrl);
    }
  }, [serializedSearch, currentPath]);

  const toggleFilter = (groupId: MarketplaceFacetGroupId, value: string) =>
    setFilter((current) => toggleFacet(current, groupId, value));

  const clearFacets = () =>
    setFilter((current) => ({
      ...EMPTY_MARKETPLACE_FILTER,
      query: current.query,
    }));

  const clearSources = () => setSelectedSources(new Set());

  const handleHideSource = React.useCallback(
    (name: string) => {
      onHideSource?.(name);
      if (selectedSources.has(name)) {
        setSelectedSources((current) => {
          const next = new Set(current);
          next.delete(name);
          return next;
        });
      }
    },
    [onHideSource, selectedSources, setSelectedSources],
  );

  const renderCard = (entry: MarketplaceCardEntry) => {
    const action = actionFor(entry);
    const path = buildMarketplaceItemPath(entry, {
      returnSearch: serializedSearch,
    });
    const open = () => navigate(path);
    return (
      <CatalogEntryCard
        key={entry.id}
        entry={entry}
        sourceRecord={sourcesByName.get(entry.marketplace) ?? null}
        isBusy={action.isBusy}
        blockedReason={action.blockedReason}
        fullPagePath={path}
        onOpen={open}
        onDirectAction={
          entry.kind !== "automation" && entry.installed !== false
            ? open
            : action.onAction
        }
      />
    );
  };

  const selectedSourceNames = Array.from(selectedSources);

  return (
    <>
      <MarketplaceKindTabs active={tab} counts={counts} onChange={setTab} />

      <SkillsToolbar
        search={filter.query}
        onSearchChange={(query) =>
          setFilter((current) => ({ ...current, query }))
        }
        activeFilterCount={activeFacets + selectedSources.size}
        onOpenFilters={() => setIsFiltersModalOpen(true)}
        placeholderKey={I18nKey.MARKETPLACES$SEARCH_PLACEHOLDER}
      />

      <div className="flex min-w-0 gap-6">
        <aside className="hidden w-60 shrink-0 flex-col gap-5 self-start md:flex">
          {tab === "all" ? (
            <MarketplaceGroupRail value={groupBy} onChange={setGroupBy} />
          ) : null}
          <SkillFacetRail groups={groups} onToggle={toggleFilter} />
        </aside>

        <section className="flex min-w-0 flex-1 flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-tertiary-light">
            <div className="flex flex-wrap items-center gap-2">
              <span data-testid="marketplace-result-summary">
                {t(I18nKey.MARKETPLACES$RESULT_COUNT, {
                  count: visible.length,
                })}
              </span>
              {selectedSourceNames.length > 0 ? (
                <button
                  type="button"
                  data-testid="marketplace-clear-sources"
                  onClick={clearSources}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-foreground transition-colors hover:border-border hover:text-contrast"
                >
                  <span>
                    {selectedSourceNames.length === 1
                      ? t(I18nKey.MARKETPLACES$ENTRY_SOURCE, {
                          source:
                            selectedSourceNames[0] === LOCAL_MARKETPLACE
                              ? t(I18nKey.SETTINGS$PLUGINS_FILTER_LOCAL)
                              : selectedSourceNames[0],
                        })
                      : t(I18nKey.MARKETPLACES$SOURCES_SELECTED_COUNT, {
                          count: selectedSourceNames.length,
                        })}
                  </span>
                  <X className="size-3" aria-hidden />
                </button>
              ) : null}
            </div>
            {activeFacets > 0 ? (
              <button
                type="button"
                data-testid="marketplace-clear-filters"
                onClick={clearFacets}
                className="cursor-pointer underline hover:text-contrast"
              >
                {t(I18nKey.SETTINGS$SKILLS_CLEAR_FILTERS)}
              </button>
            ) : null}
          </div>

          {visible.length === 0 ? (
            <div
              data-testid="marketplace-no-match"
              className={extensionModuleEmptyStateClassName}
            >
              <p className="text-sm text-tertiary-light">
                {t(I18nKey.MARKETPLACES$NO_MATCH)}
              </p>
            </div>
          ) : effectiveGroupBy === "source" ? (
            <MarketplaceSourceGroups
              entries={visible}
              sourcesByName={sourcesByName}
              activeKind={tab}
              renderCard={renderCard}
              onHideSource={onHideSource ? handleHideSource : undefined}
            />
          ) : effectiveGroupBy === "kind" ? (
            <MarketplaceKindGroups entries={visible} renderCard={renderCard} />
          ) : (
            <div className={extensionModuleCardGridContainerClassName}>
              <div className={extensionModuleCardGridClassName}>
                {visible.map(renderCard)}
              </div>
            </div>
          )}
        </section>
      </div>

      {isFiltersModalOpen ? (
        <SkillFiltersModal
          groups={groups}
          activeCount={activeFacets}
          onToggle={toggleFilter}
          onClearAll={clearFacets}
          onClose={() => setIsFiltersModalOpen(false)}
        />
      ) : null}
    </>
  );
}
