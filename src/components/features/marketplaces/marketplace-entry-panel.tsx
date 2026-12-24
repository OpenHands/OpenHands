import { useTranslation } from "react-i18next";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import { ModalCloseButton } from "#/components/shared/modals/modal-close-button";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SkillCardPillRow } from "#/components/features/skills/skill-card-pill-row";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { modalTitleLgClassName } from "#/utils/modal-classes";
import type { MarketplaceCardEntry } from "#/types/marketplaces";
import { CatalogEntryBadge } from "./catalog-entry-badge";
import { useCatalogEntryPills } from "./catalog-entry-card";
import { CATALOG_KIND_SINGULAR_KEYS } from "./catalog-kinds";

interface MarketplaceEntryPanelProps {
  entry: MarketplaceCardEntry;
  actionLabel: string;
  /** Why it cannot be installed here; the action is disabled. */
  blockedReason?: string;
  isBusy: boolean;
  onAction: () => void;
  onClose: () => void;
}

/**
 * What every card opens, whatever its kind: what the entry is, where it comes
 * from, whether it runs code, and the one action that installs, replaces, sets
 * up or manages it.
 */
export function MarketplaceEntryPanel({
  entry,
  actionLabel,
  blockedReason,
  isBusy,
  onAction,
  onClose,
}: MarketplaceEntryPanelProps) {
  const { t } = useTranslation("openhands");
  const pills = useCatalogEntryPills(entry, "marketplace-panel");
  const source = entry.install_source
    ? [entry.install_source.source, entry.install_source.repo_path]
        .filter(Boolean)
        .join(" · ")
    : null;

  return (
    <ModalBackdrop onClose={onClose} aria-label={entry.title}>
      <div
        data-testid="marketplace-entry-panel"
        className="relative flex w-130 extension-dialog-viewport flex-col rounded-xl border border-border bg-base-secondary"
      >
        <ModalCloseButton
          onClose={onClose}
          testId="marketplace-entry-panel-close"
        />

        <header className="flex flex-shrink-0 items-start gap-3 px-6 pb-4 pt-6">
          <CatalogEntryBadge entry={entry} />
          <div className="min-w-0 flex-1 pr-6">
            <h2 className={cn("truncate", modalTitleLgClassName)}>
              {entry.title}
            </h2>
            <p className="mt-0.5 truncate text-xs text-tertiary-alt">
              {[t(CATALOG_KIND_SINGULAR_KEYS[entry.kind]), entry.marketplace]
                .filter(Boolean)
                .join(" · ")}
            </p>
          </div>
        </header>

        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-6 custom-scrollbar">
          {entry.description ? (
            <p className="text-sm leading-relaxed text-tertiary-light">
              {entry.description}
            </p>
          ) : null}

          {pills.length > 0 ? (
            <SkillCardPillRow pills={pills} testId="marketplace-panel-pills" />
          ) : null}

          {source ? (
            <p
              data-testid="marketplace-panel-source"
              className="break-all text-xs text-tertiary-alt"
            >
              {t(I18nKey.MARKETPLACES$ENTRY_SOURCE, { source })}
            </p>
          ) : null}

          {entry.install_state === "other_source" ? (
            <p
              data-testid="marketplace-panel-other-source"
              className="text-xs text-warning"
            >
              {t(I18nKey.MARKETPLACES$INSTALLED_FROM_OTHER, {
                source: entry.installed_from,
              })}
            </p>
          ) : null}

          {blockedReason ? (
            <p
              data-testid="marketplace-panel-blocked"
              className="text-xs text-warning"
            >
              {blockedReason}
            </p>
          ) : null}
        </div>

        <footer className="flex flex-shrink-0 justify-end gap-2 px-6 pb-6 pt-4">
          <BrandButton
            type="button"
            variant="secondary"
            onClick={onClose}
            testId="marketplace-entry-panel-dismiss"
          >
            {t(I18nKey.BUTTON$CANCEL)}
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
        </footer>
      </div>
    </ModalBackdrop>
  );
}
