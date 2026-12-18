import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React from "react";
import { useTranslation } from "react-i18next";
import { ChevronDown, ChevronRight } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import {
  extensionModuleCardGridClassName,
  extensionModuleCardGridContainerClassName,
} from "#/utils/extension-module-card-classes";
import {
  CATALOG_KINDS,
  type MarketplaceCardEntry,
  type MarketplaceSource,
} from "#/types/marketplaces";
import {
  CATALOG_KIND_LABEL_KEYS,
  MARKETPLACE_SCOPE_LABEL_KEYS,
} from "./catalog-kinds";
import { parseSourceRepository } from "./marketplace-entry-metadata";
import type { KindTab } from "./marketplace-filter";

interface SourceGroupBucket {
  sourceName: string;
  sourceRecord: MarketplaceSource | null;
  repoLabel: string;
  items: MarketplaceCardEntry[];
}

interface MarketplaceSourceGroupsProps {
  entries: readonly MarketplaceCardEntry[];
  sourcesByName: ReadonlyMap<string, MarketplaceSource>;
  activeKind: KindTab;
  renderCard: (entry: MarketplaceCardEntry) => React.ReactNode;
  onHideSource?: (name: string) => void;
}

/**
 * Collapsible "By Source" catalog grouping with per-kind counts, Collapse/Expand
 * All controls, and inline Hide source muting.
 */
export function MarketplaceSourceGroups({
  entries,
  sourcesByName,
  activeKind,
  renderCard,
  onHideSource,
}: MarketplaceSourceGroupsProps) {
  const { t } = useTranslation("openhands");
  const [collapsed, setCollapsed] = React.useState<Set<string>>(
    () => new Set(),
  );

  const groups = React.useMemo<SourceGroupBucket[]>(() => {
    const map = new Map<string, SourceGroupBucket>();
    for (const entry of entries) {
      let bucket = map.get(entry.marketplace);
      if (!bucket) {
        const record = sourcesByName.get(entry.marketplace) ?? null;
        bucket = {
          sourceName: entry.marketplace,
          sourceRecord: record,
          repoLabel: parseSourceRepository(
            record?.source ?? entry.install_source?.source,
            entry.marketplace,
          ).repoLabel,
          items: [],
        };
        map.set(entry.marketplace, bucket);
      }
      bucket.items.push(entry);
    }
    return Array.from(map.values()).sort((a, b) => {
      const aDefault = a.sourceRecord?.is_default ? 1 : 0;
      const bDefault = b.sourceRecord?.is_default ? 1 : 0;
      if (aDefault !== bDefault) return bDefault - aDefault;
      return (
        b.items.length - a.items.length ||
        a.sourceName.localeCompare(b.sourceName)
      );
    });
  }, [entries, sourcesByName]);

  const allCollapsed =
    groups.length > 0 && groups.every((g) => collapsed.has(g.sourceName));

  const toggleGroup = (name: string) => {
    setCollapsed((current) => {
      const next = new Set(current);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const toggleAll = () => {
    if (allCollapsed) {
      setCollapsed(new Set());
    } else {
      setCollapsed(new Set(groups.map((g) => g.sourceName)));
    }
  };

  return (
    <div
      data-testid="marketplace-source-groups"
      className="flex flex-col gap-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border-subtle bg-base-secondary px-3 py-2 text-xs">
        <span className="text-tertiary-light">
          {activeKind === "all"
            ? t(I18nKey.MARKETPLACES$GROUP_SOURCE_SUMMARY, {
                items: entries.length,
                sources: groups.length,
              })
            : t(I18nKey.MARKETPLACES$GROUP_SOURCE_KIND_SUMMARY, {
                items: entries.length,
                sources: groups.length,
                kind: t(CATALOG_KIND_LABEL_KEYS[activeKind]),
              })}
        </span>
        {groups.length > 1 ? (
          <button
            type="button"
            data-testid="marketplace-toggle-collapse-all"
            aria-expanded={!allCollapsed}
            onClick={toggleAll}
            className="cursor-pointer text-tertiary-light transition-colors hover:text-contrast hover:underline"
          >
            {t(
              allCollapsed
                ? I18nKey.MARKETPLACES$EXPAND_ALL_GROUPS
                : I18nKey.MARKETPLACES$COLLAPSE_ALL_GROUPS,
            )}
          </button>
        ) : null}
      </div>

      <div className="flex flex-col gap-4">
        {groups.map((group) => {
          const isCollapsed = collapsed.has(group.sourceName);
          return (
            <section
              key={group.sourceName}
              data-testid={`marketplace-source-group-${group.sourceName}`}
              className="overflow-hidden rounded-xl border border-border-subtle bg-canvas-base"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 bg-surface-deep px-3.5 py-2.5">
                <div className="flex min-w-0 flex-1 items-center gap-2">
                  <h3 className="min-w-0">
                    <button
                      type="button"
                      aria-expanded={!isCollapsed}
                      data-testid={`marketplace-source-group-toggle-${group.sourceName}`}
                      onClick={() => toggleGroup(group.sourceName)}
                      className="flex cursor-pointer items-center gap-2 text-left text-sm font-semibold text-foreground hover:text-contrast"
                    >
                      {isCollapsed ? (
                        <ChevronRight
                          className="size-4 shrink-0 text-tertiary-alt"
                          aria-hidden
                        />
                      ) : (
                        <ChevronDown
                          className="size-4 shrink-0 text-tertiary-alt"
                          aria-hidden
                        />
                      )}
                      <span className="truncate">
                        {group.sourceName === LOCAL_MARKETPLACE
                          ? t(I18nKey.SETTINGS$PLUGINS_FILTER_LOCAL)
                          : group.sourceName}
                      </span>
                    </button>
                  </h3>
                  {group.sourceRecord ? (
                    <span className="shrink-0 rounded-full border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
                      {group.sourceRecord.is_default
                        ? t(I18nKey.MARKETPLACES$DEFAULT_BADGE)
                        : t(
                            MARKETPLACE_SCOPE_LABEL_KEYS[
                              group.sourceRecord.scope
                            ],
                          )}
                    </span>
                  ) : null}
                  <span className="hidden truncate font-mono text-xs text-tertiary-alt sm:inline">
                    {group.sourceName !== LOCAL_MARKETPLACE && group.repoLabel}
                  </span>
                </div>

                <div className="flex shrink-0 items-center gap-3 text-xs">
                  <span className="text-tertiary-alt">
                    {t(I18nKey.MARKETPLACES$ITEM_COUNT, {
                      count: group.items.length,
                    })}
                  </span>
                  {onHideSource ? (
                    <button
                      type="button"
                      data-testid={`marketplace-source-group-hide-${group.sourceName}`}
                      onClick={() => onHideSource(group.sourceName)}
                      className="cursor-pointer text-tertiary-alt transition-colors hover:text-contrast"
                    >
                      {t(I18nKey.MARKETPLACES$HIDE_ACTION)}
                    </button>
                  ) : null}
                </div>
              </div>

              {!isCollapsed ? (
                <div className="p-3.5">
                  <div className={extensionModuleCardGridContainerClassName}>
                    <div className={extensionModuleCardGridClassName}>
                      {group.items.map((entry) => renderCard(entry))}
                    </div>
                  </div>
                </div>
              ) : null}
            </section>
          );
        })}
      </div>
    </div>
  );
}

interface MarketplaceKindGroupsProps {
  entries: readonly MarketplaceCardEntry[];
  renderCard: (entry: MarketplaceCardEntry) => React.ReactNode;
}

/** "By Kind" catalog grouping with per-kind source and item counts. */
export function MarketplaceKindGroups({
  entries,
  renderCard,
}: MarketplaceKindGroupsProps) {
  const { t } = useTranslation("openhands");

  return (
    <div data-testid="marketplace-kind-groups" className="flex flex-col gap-6">
      {CATALOG_KINDS.map((kind) => {
        const list = entries.filter((entry) => entry.kind === kind);
        if (list.length === 0) return null;
        const sourceCount = new Set(list.map((entry) => entry.marketplace))
          .size;
        return (
          <section
            key={kind}
            data-testid={`marketplace-kind-group-${kind}`}
            className="flex flex-col gap-3"
          >
            <div className="flex items-center justify-between border-b border-border-subtle pb-2">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-foreground">
                  {t(CATALOG_KIND_LABEL_KEYS[kind])}
                </h3>
                <span className="text-xs text-tertiary-alt">
                  {t(I18nKey.MARKETPLACES$FROM_SOURCES_COUNT, {
                    count: sourceCount,
                  })}
                </span>
              </div>
              <span className="text-xs text-tertiary-alt">
                {t(I18nKey.MARKETPLACES$ITEM_COUNT, { count: list.length })}
              </span>
            </div>
            <div className={extensionModuleCardGridContainerClassName}>
              <div className={extensionModuleCardGridClassName}>
                {list.map((entry) => renderCard(entry))}
              </div>
            </div>
          </section>
        );
      })}
    </div>
  );
}
