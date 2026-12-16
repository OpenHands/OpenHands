import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React, { type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { ArrowUpRight, Maximize2 } from "lucide-react";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import { ModalCloseButton } from "#/components/shared/modals/modal-close-button";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SkillCardPillRow } from "#/components/features/skills/skill-card-pill-row";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { modalTitleLgClassName } from "#/utils/modal-classes";
import { statusToneBannerClassName } from "#/utils/status-tone-classes";
import type {
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { CatalogEntryBadge } from "./catalog-entry-badge";
import { useCatalogEntryPills } from "./catalog-entry-card";
import { CATALOG_KIND_SINGULAR_KEYS } from "./catalog-kinds";
import {
  useEntryFiles,
  buildEntryHighlights,
  getEntryAccentColor,
  resolveGitProvenance,
  type EntryHighlight,
} from "./marketplace-entry-metadata";

export const HIGHLIGHT_LABEL_KEYS: Record<EntryHighlight["labelKey"], I18nKey> =
  {
    transport: I18nKey.MARKETPLACES$HIGHLIGHT_TRANSPORT,
    auth: I18nKey.MARKETPLACES$HIGHLIGHT_AUTH,
    requirements: I18nKey.MARKETPLACES$HIGHLIGHT_REQUIREMENTS,
    category: I18nKey.MARKETPLACES$HIGHLIGHT_CATEGORY,
    triggers: I18nKey.MARKETPLACES$HIGHLIGHT_TRIGGERS,
    license: I18nKey.MARKETPLACES$HIGHLIGHT_LICENSE,
    stage: I18nKey.MARKETPLACES$HIGHLIGHT_STAGE,
    surface: I18nKey.MARKETPLACES$HIGHLIGHT_SURFACE,
    version: I18nKey.MARKETPLACES$HIGHLIGHT_VERSION,
    setupTime: I18nKey.MARKETPLACES$HIGHLIGHT_SETUP_TIME,
    execution: I18nKey.MARKETPLACES$HIGHLIGHT_EXECUTION,
    source: I18nKey.MARKETPLACES$HIGHLIGHT_SOURCE,
  };

interface MarketplaceEntryPanelProps {
  entry: MarketplaceCardEntry;
  sourceRecord?: MarketplaceSource | null;
  actionLabel: string;
  /** Why it cannot be installed here; the action is disabled. */
  blockedReason?: string;
  isBusy: boolean;
  onAction: () => void;
  onOpenFullPage: (filePath?: string) => void;
  onClose: () => void;
}

/**
 * Rich Quick-Peek Modal opened when clicking any catalog card: shows subtle
 * icon-color accent bar, clean Git provenance, full description, 4 kind-aware
 * highlight tiles, clickable file chips that jump into the Full-Page Files tab,
 * and split footer with "Open full page" + primary action.
 */
export function MarketplaceEntryPanel({
  entry,
  sourceRecord,
  actionLabel,
  blockedReason,
  isBusy,
  onAction,
  onOpenFullPage,
  onClose,
}: MarketplaceEntryPanelProps) {
  const { t } = useTranslation("openhands");
  const pills = useCatalogEntryPills(entry, "marketplace-panel");
  const provenance = React.useMemo(
    () => resolveGitProvenance(entry, sourceRecord),
    [entry, sourceRecord],
  );
  const isLocal = entry.marketplace === LOCAL_MARKETPLACE;
  const highlights = React.useMemo(
    () =>
      buildEntryHighlights(
        entry,
        isLocal
          ? {
              ...provenance,
              repoLabel: t(I18nKey.SETTINGS$PLUGINS_FILTER_LOCAL),
            }
          : provenance,
      ),
    [entry, provenance, isLocal, t],
  );
  const files = useEntryFiles(entry, sourceRecord);
  const accentColor = React.useMemo(() => getEntryAccentColor(entry), [entry]);

  const refSuffix = provenance.shortCommit ?? provenance.ref;
  const repoDisplay = refSuffix
    ? `${provenance.repoLabel}@${refSuffix}`
    : provenance.repoLabel;

  return (
    <ModalBackdrop onClose={onClose} aria-label={entry.title}>
      <div
        data-testid="marketplace-entry-panel"
        className="marketplace-peek-dialog relative flex flex-col overflow-hidden rounded-2xl border border-border bg-base-secondary"
      >
        <div
          aria-hidden="true"
          className="marketplace-peek-accent-bar w-full shrink-0"
          style={{ "--marketplace-accent": accentColor } as CSSProperties}
        />

        <ModalCloseButton
          onClose={onClose}
          testId="marketplace-entry-panel-close"
        />

        <header className="flex flex-shrink-0 items-start gap-3.5 px-6 pb-4 pt-5">
          <CatalogEntryBadge entry={entry} size="md" />
          <div className="min-w-0 flex-1 pr-7">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className={cn("truncate", modalTitleLgClassName)}>
                {entry.title}
              </h2>
              <span className="shrink-0 rounded-md border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
                {t(CATALOG_KIND_SINGULAR_KEYS[entry.kind])}
              </span>
            </div>
            <p
              data-testid="marketplace-panel-source"
              className="mt-1 truncate text-xs text-tertiary-alt"
            >
              <span>
                {t(I18nKey.MARKETPLACES$FROM_SOURCE, {
                  source: isLocal
                    ? t(I18nKey.SETTINGS$PLUGINS_FILTER_LOCAL)
                    : entry.marketplace,
                })}
              </span>
              {!isLocal && (
                <>
                  <span>{" · "}</span>
                  <span className="font-mono">{repoDisplay}</span>
                </>
              )}
            </p>
          </div>
        </header>

        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-6 custom-scrollbar">
          {entry.description ? (
            <p className="text-sm leading-relaxed text-foreground">
              {entry.description}
            </p>
          ) : null}

          <div className="grid grid-cols-2 gap-2">
            {highlights.map((item) => (
              <div
                key={item.labelKey}
                className="rounded-lg border border-border-subtle bg-canvas-base px-3 py-2"
              >
                <div className="text-2xs text-tertiary-alt">
                  {t(HIGHLIGHT_LABEL_KEYS[item.labelKey])}
                </div>
                <div
                  title={item.value}
                  className="mt-0.5 truncate font-mono text-xs text-foreground"
                >
                  {item.value}
                </div>
              </div>
            ))}
          </div>

          {!files.length ? <p>{t(I18nKey.FILES$LOADING_FILES)}</p> : null}
          {files[0]?.synthetic ? (
            <p className="text-sm text-tertiary-light">
              {t(I18nKey.MARKETPLACES$CATALOG_PREVIEW)}
            </p>
          ) : null}
          {files.length > 0 ? (
            <div
              data-testid="marketplace-panel-files"
              className="flex flex-wrap gap-1.5"
            >
              {files.map((file) => (
                <button
                  key={file.path}
                  type="button"
                  data-testid={`marketplace-panel-file-${file.path}`}
                  onClick={() => onOpenFullPage(file.path)}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-border-subtle bg-canvas-base px-2.5 py-1 font-mono text-xs text-foreground transition-colors hover:border-contrast/40 hover:underline"
                >
                  <span className="break-all">{file.path}</span>
                  <ArrowUpRight className="size-3" aria-hidden />
                </button>
              ))}
            </div>
          ) : null}

          {pills.length > 0 ? (
            <SkillCardPillRow pills={pills} testId="marketplace-panel-pills" />
          ) : null}

          {entry.install_state === "other_source" ? (
            <p
              data-testid="marketplace-panel-other-source"
              className={cn(
                "rounded-lg px-3 py-2 text-xs",
                statusToneBannerClassName.warning,
              )}
            >
              {t(I18nKey.MARKETPLACES$INSTALLED_FROM_OTHER, {
                source: entry.installed_from,
              })}
            </p>
          ) : null}

          {blockedReason ? (
            <p
              data-testid="marketplace-panel-blocked"
              className={cn(
                "rounded-lg px-3 py-2 text-xs",
                statusToneBannerClassName.warning,
              )}
            >
              {blockedReason}
            </p>
          ) : null}
        </div>

        <footer className="flex flex-shrink-0 flex-wrap items-center justify-between gap-2 border-t border-border-subtle px-6 py-4 mt-4">
          <BrandButton
            type="button"
            variant="secondary"
            testId="marketplace-entry-panel-full-page"
            startContent={<Maximize2 className="size-3.5" aria-hidden />}
            onClick={() => onOpenFullPage()}
          >
            {t(I18nKey.MARKETPLACES$OPEN_FULL_PAGE)}
          </BrandButton>
          <div className="flex items-center gap-2">
            <BrandButton
              type="button"
              variant="secondary"
              onClick={onClose}
              testId="marketplace-entry-panel-dismiss"
            >
              {t(I18nKey.BUTTON$CLOSE)}
            </BrandButton>
            <BrandButton
              type="button"
              variant="primary"
              testId="marketplace-entry-panel-action"
              isDisabled={isBusy || blockedReason !== undefined}
              onClick={onAction}
            >
              {actionLabel}
            </BrandButton>
          </div>
        </footer>
      </div>
    </ModalBackdrop>
  );
}
