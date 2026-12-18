import React from "react";
import { useTranslation } from "react-i18next";
import { Plus, RefreshCw, Search, Trash2 } from "lucide-react";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import { ModalCloseButton } from "#/components/shared/modals/modal-close-button";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { ToggleSwitch } from "#/ui/toggle-switch";
import {
  formControlFieldClassName,
  formControlInlineInputClassName,
  formControlShellClassName,
} from "#/utils/form-control-classes";
import { modalTitleLgClassName } from "#/utils/modal-classes";
import { statusToneBadgeClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";
import {
  CATALOG_KINDS,
  LOCAL_MARKETPLACE,
  type CatalogKind,
  type MarketplaceCardEntry,
  type MarketplaceScope,
  type MarketplaceSource,
} from "#/types/marketplaces";
import {
  CATALOG_KIND_LABEL_KEYS,
  CATALOG_KIND_SINGULAR_KEYS,
  MARKETPLACE_SCOPE_LABEL_KEYS,
  marketplaceSourceLabel,
} from "./catalog-kinds";
import { parseSourceRepository } from "./marketplace-entry-metadata";

const DEFAULT_GIT_REF = "main";

type ScopeFilter = "all" | MarketplaceScope;
type KindProvidedFilter = "all" | CatalogKind;

export const LOCAL_SOURCE = {
  name: LOCAL_MARKETPLACE,
  scope: "personal",
} as const;

interface ManageSourcesModalProps {
  sources: readonly (MarketplaceSource | typeof LOCAL_SOURCE)[];
  entries: readonly MarketplaceCardEntry[];
  hiddenSources: ReadonlySet<string>;
  isBusy: boolean;
  onClose: () => void;
  onOpenAdd?: () => void;
  onBrowseSource: (name: string) => void;
  onToggleVisibility: (name: string) => void;
  onShowAllSources: () => void;
  onToggleTrusted?: (source: MarketplaceSource) => void;
  onRefreshSource?: (name: string) => void;
  onRemoveSource?: (source: MarketplaceSource) => void;
}

/**
 * Searchable modal for managing marketplace sources: filter by scope or provided
 * extension kind, toggle catalog visibility without uninstalling, manage trust,
 * refresh, or remove personal sources.
 */
export function ManageSourcesModal({
  sources,
  entries,
  hiddenSources,
  isBusy,
  onClose,
  onOpenAdd,
  onBrowseSource,
  onToggleVisibility,
  onShowAllSources,
  onToggleTrusted,
  onRefreshSource,
  onRemoveSource,
}: ManageSourcesModalProps) {
  const { t } = useTranslation("openhands");
  const [query, setQuery] = React.useState("");
  const [scopeFilter, setScopeFilter] = React.useState<ScopeFilter>("all");
  const [kindFilter, setKindFilter] = React.useState<KindProvidedFilter>("all");

  const statsBySource = React.useMemo(() => {
    const map = new Map<string, { total: number; kinds: Set<CatalogKind> }>();
    for (const entry of entries) {
      let bucket = map.get(entry.marketplace);
      if (!bucket) {
        bucket = { total: 0, kinds: new Set() };
        map.set(entry.marketplace, bucket);
      }
      bucket.total += 1;
      bucket.kinds.add(entry.kind);
    }
    return map;
  }, [entries]);

  const localLabel = t(I18nKey.SETTINGS$PLUGINS_FILTER_LOCAL);
  const localDescription = t(I18nKey.MARKETPLACES$LOCAL_SOURCE_DESCRIPTION);
  const filteredSources = React.useMemo(() => {
    const needle = query.trim().toLowerCase();
    return sources.filter((source) => {
      if (scopeFilter !== "all" && source.scope !== scopeFilter) return false;
      const stats = statsBySource.get(source.name);
      if (kindFilter !== "all" && !stats?.kinds.has(kindFilter)) return false;
      if (!needle) return true;
      if (!("source" in source)) {
        return [localLabel, localDescription, ".agents"].some((value) =>
          value.toLowerCase().includes(needle),
        );
      }
      const repo = parseSourceRepository(source.source, source.name).repoLabel;
      return (
        source.name.toLowerCase().includes(needle) ||
        repo.toLowerCase().includes(needle)
      );
    });
  }, [
    sources,
    scopeFilter,
    kindFilter,
    query,
    statsBySource,
    localLabel,
    localDescription,
  ]);

  const hiddenCount = React.useMemo(
    () => sources.filter((s) => hiddenSources.has(s.name)).length,
    [sources, hiddenSources],
  );

  return (
    <ModalBackdrop
      onClose={onClose}
      aria-label={t(I18nKey.MARKETPLACES$MANAGE_SOURCES_TITLE, {
        count: sources.length,
      })}
    >
      <div
        data-testid="manage-sources-modal"
        className="marketplace-manage-sources-dialog relative flex flex-col overflow-hidden rounded-2xl border border-border bg-base-secondary"
      >
        <ModalCloseButton
          onClose={onClose}
          testId="manage-sources-modal-close"
        />

        <header className="flex flex-shrink-0 flex-col gap-3 border-b border-border-subtle bg-surface-deep px-6 pb-4 pt-5">
          <div className="flex items-start justify-between gap-3 pr-8">
            <div className="min-w-0">
              <h2 className={modalTitleLgClassName}>
                {t(I18nKey.MARKETPLACES$MANAGE_SOURCES_TITLE, {
                  count: sources.length,
                })}
              </h2>
              <p className="mt-1 text-xs text-tertiary-light">
                {t(I18nKey.MARKETPLACES$MANAGE_SOURCES_SUBTITLE)}
              </p>
            </div>
            {onOpenAdd ? (
              <BrandButton
                type="button"
                variant="primary"
                testId="manage-sources-add-button"
                className="shrink-0"
                startContent={<Plus className="size-3.5" aria-hidden />}
                onClick={onOpenAdd}
              >
                {t(I18nKey.MARKETPLACES$ADD_SHORT)}
              </BrandButton>
            ) : null}
          </div>

          <div className="flex flex-col gap-2 sm:flex-row">
            <div
              className={cn(formControlShellClassName, "flex-1 bg-canvas-base")}
            >
              <Search
                className="ml-2.5 size-3.5 shrink-0 text-tertiary-alt"
                aria-hidden
              />
              <input
                data-testid="manage-sources-search"
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={t(
                  I18nKey.MARKETPLACES$SEARCH_SOURCES_PLACEHOLDER,
                  {
                    count: sources.length,
                  },
                )}
                aria-label={t(I18nKey.MARKETPLACES$SEARCH_SOURCES_PLACEHOLDER, {
                  count: sources.length,
                })}
                className={cn(
                  formControlInlineInputClassName,
                  "px-2 text-xs text-foreground",
                )}
              />
            </div>

            <select
              data-testid="manage-sources-scope-filter"
              aria-label={t(I18nKey.MARKETPLACES$FILTER_BY_SCOPE)}
              value={scopeFilter}
              onChange={(e) => setScopeFilter(e.target.value as ScopeFilter)}
              className={cn(
                formControlFieldClassName,
                "w-auto bg-canvas-base px-2.5 text-xs",
              )}
            >
              <option value="all">
                {t(I18nKey.MARKETPLACES$ALL_TYPES_COUNT, {
                  count: sources.length,
                })}
              </option>
              <option value="instance">
                {t(MARKETPLACE_SCOPE_LABEL_KEYS.instance)}
              </option>
              <option value="personal">
                {t(MARKETPLACE_SCOPE_LABEL_KEYS.personal)}
              </option>
            </select>

            <select
              data-testid="manage-sources-kind-filter"
              aria-label={t(I18nKey.MARKETPLACES$FILTER_BY_PROVIDED_KIND)}
              value={kindFilter}
              onChange={(e) =>
                setKindFilter(e.target.value as KindProvidedFilter)
              }
              className={cn(
                formControlFieldClassName,
                "w-auto bg-canvas-base px-2.5 text-xs",
              )}
            >
              <option value="all">
                {t(I18nKey.MARKETPLACES$PROVIDES_ANY_KIND)}
              </option>
              {CATALOG_KINDS.map((kind) => (
                <option key={kind} value={kind}>
                  {t(I18nKey.MARKETPLACES$PROVIDES_KIND, {
                    kind: t(CATALOG_KIND_LABEL_KEYS[kind]),
                  })}
                </option>
              ))}
            </select>
          </div>
        </header>

        <div className="min-h-0 flex-1 divide-y divide-border-subtle overflow-y-auto custom-scrollbar">
          {filteredSources.length === 0 ? (
            <div className="p-8 text-center text-xs text-tertiary-alt">
              {t(I18nKey.MARKETPLACES$NO_SOURCES_MATCH)}
            </div>
          ) : (
            filteredSources.map((source) => {
              const isVisible = !hiddenSources.has(source.name);
              const stats = statsBySource.get(source.name);
              const total = stats?.total ?? 0;
              const kinds = CATALOG_KINDS.filter((k) => stats?.kinds.has(k));
              const git = "source" in source ? source : null;
              const repoRefDisplay = git
                ? `${parseSourceRepository(git.source, git.name).repoLabel}@${git.ref ?? DEFAULT_GIT_REF}`
                : null;
              const isRemovable = git?.scope === "personal";
              const removeTooltip = isRemovable
                ? t(I18nKey.MARKETPLACES$REMOVE)
                : git?.is_default
                  ? t(I18nKey.MARKETPLACES$REMOVE_DISABLED_DEFAULT)
                  : t(I18nKey.MARKETPLACES$REMOVE_DISABLED_INSTANCE);

              return (
                <div
                  key={source.name}
                  data-testid={`manage-source-row-${source.name}`}
                  className={cn(
                    "flex flex-col gap-2 px-6 py-4 transition-opacity",
                    !isVisible && "bg-canvas-base/60 opacity-65",
                  )}
                >
                  {/* Line 1: Source title & badges (left) | Browse, Refresh, Delete (right, vertically aligned) */}
                  <div className="flex items-center justify-between gap-4">
                    <div className="flex min-w-0 flex-wrap items-center gap-2">
                      <span className="truncate text-sm font-semibold text-foreground">
                        {marketplaceSourceLabel(source.name, t)}
                      </span>
                      <span className="shrink-0 rounded-full border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
                        {git?.is_default
                          ? t(I18nKey.MARKETPLACES$DEFAULT_BADGE)
                          : t(MARKETPLACE_SCOPE_LABEL_KEYS[source.scope])}
                      </span>
                      {git?.token_secret ? (
                        <span className="shrink-0 rounded-full bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
                          {t(I18nKey.MARKETPLACES$TOKEN_BADGE, {
                            secret: git.token_secret,
                          })}
                        </span>
                      ) : null}
                      {git && git.error_count > 0 ? (
                        <span
                          className={cn(
                            "shrink-0 rounded-full px-2 py-0.5 text-2xs",
                            statusToneBadgeClassName.warning,
                          )}
                        >
                          {t(I18nKey.MARKETPLACES$ERRORS_COUNT, {
                            count: git.error_count,
                          })}
                        </span>
                      ) : null}
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      <button
                        type="button"
                        data-testid={`manage-source-browse-${source.name}`}
                        onClick={() => {
                          onBrowseSource(source.name);
                          onClose();
                        }}
                        className="cursor-pointer px-1.5 py-1 text-xs font-medium text-tertiary-light transition-colors hover:text-contrast hover:underline"
                      >
                        {t(I18nKey.MARKETPLACES$BROWSE_ACTION)}
                      </button>

                      {git && onRefreshSource ? (
                        <StyledTooltip
                          content={t(I18nKey.BUTTON$REFRESH)}
                          placement="top"
                        >
                          <span className="inline-flex">
                            <button
                              type="button"
                              data-testid={`manage-source-refresh-${source.name}`}
                              disabled={isBusy}
                              aria-label={t(I18nKey.BUTTON$REFRESH)}
                              onClick={() => onRefreshSource(source.name)}
                              className="flex size-7 cursor-pointer items-center justify-center rounded-md border border-border-subtle bg-canvas-base text-tertiary-light transition-colors hover:bg-surface-raised hover:text-contrast disabled:cursor-not-allowed disabled:opacity-40"
                            >
                              <RefreshCw className="size-3.5" aria-hidden />
                            </button>
                          </span>
                        </StyledTooltip>
                      ) : null}

                      {git && onRemoveSource ? (
                        <StyledTooltip content={removeTooltip} placement="top">
                          <span className="inline-flex">
                            <button
                              type="button"
                              data-testid={`manage-source-remove-${source.name}`}
                              disabled={isBusy || !isRemovable}
                              aria-label={removeTooltip}
                              onClick={() => isRemovable && onRemoveSource(git)}
                              className={cn(
                                "flex size-7 items-center justify-center rounded-md border border-border-subtle bg-canvas-base text-tertiary-light transition-colors",
                                isRemovable
                                  ? "cursor-pointer hover:border-danger/40 hover:text-feedback-error disabled:cursor-not-allowed disabled:opacity-40"
                                  : "cursor-not-allowed opacity-40",
                              )}
                            >
                              <Trash2 className="size-3.5" aria-hidden />
                            </button>
                          </span>
                        </StyledTooltip>
                      ) : null}
                    </div>
                  </div>

                  {/* Line 2: Repo@ref (left, single-line) | Trusted & Visible toggles (right, aligned columns) */}
                  <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                    {repoRefDisplay ? (
                      <span
                        title={repoRefDisplay}
                        className="min-w-0 truncate font-mono text-xs text-tertiary-light"
                      >
                        {repoRefDisplay}
                      </span>
                    ) : (
                      <span className="min-w-0 text-xs text-tertiary-light">
                        {localDescription}
                      </span>
                    )}

                    <div className="flex shrink-0 items-center gap-4">
                      {git && onToggleTrusted ? (
                        <label
                          data-testid={`manage-source-trust-${source.name}`}
                          className={cn(
                            "flex items-center gap-2 text-xs text-tertiary-light",
                            source.scope === "personal" &&
                              !isBusy &&
                              "cursor-pointer hover:text-contrast",
                          )}
                        >
                          <span>{t(I18nKey.MARKETPLACES$TRUSTED_BADGE)}</span>
                          <ToggleSwitch
                            enabled={git.trusted}
                            label={t(I18nKey.MARKETPLACES$TRUSTED_LABEL)}
                            disabled={isBusy || source.scope !== "personal"}
                            onToggle={() => onToggleTrusted(git)}
                          />
                        </label>
                      ) : null}

                      <label
                        data-testid={`manage-source-visibility-${source.name}`}
                        className="flex cursor-pointer items-center gap-2 text-xs text-tertiary-light hover:text-contrast"
                      >
                        <span>{t(I18nKey.MARKETPLACES$VISIBLE_STATE)}</span>
                        <ToggleSwitch
                          enabled={isVisible}
                          label={t(I18nKey.MARKETPLACES$VISIBLE_STATE)}
                          onToggle={() => onToggleVisibility(source.name)}
                        />
                      </label>
                    </div>
                  </div>

                  {/* Line 3: Stats & provided kinds */}
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-xs text-tertiary-alt">
                    <span>
                      {t(I18nKey.MARKETPLACES$ITEM_COUNT, { count: total })}
                    </span>
                    {git?.last_refreshed_at ? (
                      <>
                        <span aria-hidden>{"·"}</span>
                        <span>
                          {t(I18nKey.MARKETPLACES$LAST_REFRESHED, {
                            when: new Date(
                              git.last_refreshed_at,
                            ).toLocaleDateString(),
                          })}
                        </span>
                      </>
                    ) : null}
                    {kinds.length > 0 ? (
                      <div className="flex flex-wrap items-center gap-1">
                        {kinds.map((kind) => (
                          <span
                            key={kind}
                            className="rounded border border-border-subtle bg-surface-raised px-1.5 py-0.5 text-3xs text-tertiary-light"
                          >
                            {t(CATALOG_KIND_SINGULAR_KEYS[kind])}
                          </span>
                        ))}
                      </div>
                    ) : null}
                  </div>
                </div>
              );
            })
          )}
        </div>

        <footer className="flex flex-shrink-0 items-center justify-between gap-3 border-t border-border-subtle bg-surface-deep px-6 py-3.5 text-xs">
          <span className="text-tertiary-alt">
            {t(I18nKey.MARKETPLACES$SHOWING_SOURCES_COUNT, {
              shown: filteredSources.length,
              total: sources.length,
            })}
          </span>
          <div className="flex items-center gap-2">
            {hiddenCount > 0 ? (
              <BrandButton
                type="button"
                variant="secondary"
                testId="manage-sources-unhide-all"
                onClick={onShowAllSources}
              >
                {t(I18nKey.MARKETPLACES$UNHIDE_ALL)}
              </BrandButton>
            ) : null}
            <BrandButton
              type="button"
              variant="primary"
              testId="manage-sources-done"
              onClick={onClose}
            >
              {t(I18nKey.MARKETPLACES$DONE)}
            </BrandButton>
          </div>
        </footer>
      </div>
    </ModalBackdrop>
  );
}
