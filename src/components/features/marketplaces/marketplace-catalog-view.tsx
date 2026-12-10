import React from "react";
import { useTranslation } from "react-i18next";
import { SkillFacetRail } from "#/components/features/skills/skill-facet-rail";
import { SkillFiltersModal } from "#/components/features/skills/skill-filters-modal";
import { SkillsToolbar } from "#/components/features/skills/skills-toolbar";
import { I18nKey } from "#/i18n/declaration";
import {
  extensionModuleCardGridClassName,
  extensionModuleCardGridContainerClassName,
  extensionModuleEmptyStateClassName,
} from "#/utils/extension-module-card-classes";
import type { MarketplaceCardEntry } from "#/types/marketplaces";
import { CatalogEntryCard } from "./catalog-entry-card";
import { MarketplaceEntryPanel } from "./marketplace-entry-panel";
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
import { MarketplaceKindTabs } from "./marketplace-kind-tabs";

/** What an entry's action says and does; the catalog's source decides. */
interface CatalogEntryAction {
  label: string;
  isBusy: boolean;
  /** Why it cannot be installed here; the action is disabled. */
  blockedReason?: string;
  /** Runs from the details panel, which `closePanel` closes. */
  onAction: (closePanel: () => void) => void;
}

interface MarketplaceCatalogViewProps {
  entries: MarketplaceCardEntry[];
  actionFor: (entry: MarketplaceCardEntry) => CatalogEntryAction;
}

/** The page title, with `action` on its right. */
export function MarketplaceHeader({ action }: { action?: React.ReactNode }) {
  const { t } = useTranslation("openhands");
  return (
    <div className="flex min-w-0 items-start justify-between gap-4">
      <div className="min-w-0 space-y-1">
        <h2 className="text-xl font-semibold leading-6 text-foreground">
          {t(I18nKey.MARKETPLACES$TITLE)}
        </h2>
        <p className="max-w-2xl text-sm text-tertiary-light">
          {t(I18nKey.MARKETPLACES$PAGE_DESCRIPTION)}
        </p>
      </div>
      {action}
    </div>
  );
}

/**
 * A catalog as the Marketplace shows it, wherever its entries come from: kind
 * tabs, the Skills page's search and facets, one card per entry, and the
 * details panel every card opens.
 */
export function MarketplaceCatalogView({
  entries,
  actionFor,
}: MarketplaceCatalogViewProps) {
  const { t } = useTranslation("openhands");
  const [tab, setTab] = React.useState<KindTab>("all");
  const [filter, setFilter] = React.useState<MarketplaceFilterState>(
    EMPTY_MARKETPLACE_FILTER,
  );
  const [isFiltersModalOpen, setIsFiltersModalOpen] = React.useState(false);
  const [panelId, setPanelId] = React.useState<string | null>(null);

  const counts = React.useMemo(() => countByKind(entries), [entries]);
  const groups = React.useMemo(
    () => buildFacetGroups(entries, tab, filter),
    [entries, tab, filter],
  );
  const visible = React.useMemo(
    () => filterEntries(entries, tab, filter),
    [entries, tab, filter],
  );
  const activeFacets = countActiveFacets(filter);
  const panelEntry = entries.find((entry) => entry.id === panelId) ?? null;
  const panelAction = panelEntry ? actionFor(panelEntry) : null;
  const toggleFilter = (groupId: MarketplaceFacetGroupId, value: string) =>
    setFilter((current) => toggleFacet(current, groupId, value));
  const clearFacets = () =>
    setFilter((current) => ({
      ...EMPTY_MARKETPLACE_FILTER,
      query: current.query,
    }));

  return (
    <>
      <MarketplaceKindTabs active={tab} counts={counts} onChange={setTab} />

      <SkillsToolbar
        search={filter.query}
        onSearchChange={(query) =>
          setFilter((current) => ({ ...current, query }))
        }
        activeFilterCount={activeFacets}
        onOpenFilters={() => setIsFiltersModalOpen(true)}
        placeholderKey={I18nKey.MARKETPLACES$SEARCH_PLACEHOLDER}
      />

      <div className="flex min-w-0 gap-6">
        <SkillFacetRail
          groups={groups}
          onToggle={toggleFilter}
          className="hidden w-60 shrink-0 self-start md:flex"
        />

        <section className="flex min-w-0 flex-1 flex-col gap-3">
          <div className="flex items-center justify-between gap-3 text-xs text-tertiary-light">
            <span data-testid="marketplace-result-summary">
              {t(I18nKey.MARKETPLACES$RESULT_COUNT, {
                count: visible.length,
              })}
            </span>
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
          ) : (
            <div className={extensionModuleCardGridContainerClassName}>
              <div className={extensionModuleCardGridClassName}>
                {visible.map((entry) => {
                  const action = actionFor(entry);
                  return (
                    <CatalogEntryCard
                      key={entry.id}
                      entry={entry}
                      actionLabel={action.label}
                      isBusy={action.isBusy}
                      blockedReason={action.blockedReason}
                      onAction={() => setPanelId(entry.id)}
                    />
                  );
                })}
              </div>
            </div>
          )}
        </section>
      </div>

      {panelEntry && panelAction && (
        <MarketplaceEntryPanel
          entry={panelEntry}
          actionLabel={panelAction.label}
          blockedReason={panelAction.blockedReason}
          isBusy={panelAction.isBusy}
          onAction={() => {
            const { id } = panelEntry;
            // An install can finish after another entry's panel was opened.
            panelAction.onAction(() =>
              setPanelId((current) => (current === id ? null : current)),
            );
          }}
          onClose={() => setPanelId(null)}
        />
      )}

      {isFiltersModalOpen && (
        <SkillFiltersModal
          groups={groups}
          activeCount={activeFacets}
          onToggle={toggleFilter}
          onClearAll={clearFacets}
          onClose={() => setIsFiltersModalOpen(false)}
        />
      )}
    </>
  );
}
