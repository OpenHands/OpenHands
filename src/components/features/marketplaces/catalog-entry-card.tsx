import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React from "react";
import { useTranslation } from "react-i18next";
import { ArrowUpRight, CheckCircle2, TerminalSquare } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { BrandButton } from "#/components/features/settings/brand-button";
import {
  SKILL_CARD_PILL_CLASS,
  SkillCardPillRow,
  type SkillCardPill,
} from "#/components/features/skills/skill-card-pill-row";
import { NavigationLink } from "#/components/shared/navigation-link";
import {
  extensionModuleCardInteractiveClassName,
  extensionModuleCardSurfaceClassName,
} from "#/utils/extension-module-card-classes";
import { statusToneBadgeClassName } from "#/utils/status-tone-classes";
import type {
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { CatalogEntryBadge } from "./catalog-entry-badge";
import { CATALOG_KIND_SINGULAR_KEYS } from "./catalog-kinds";
import { resolveGitProvenance } from "./marketplace-entry-metadata";

interface CatalogEntryCardProps {
  entry: MarketplaceCardEntry;
  sourceRecord?: MarketplaceSource | null;
  actionLabel: string;
  isBusy: boolean;
  /** Why it cannot be installed here; the Quick-Peek and detail page say so too. */
  blockedReason?: string;
  /** Canonical `/marketplace/:source/:kind/:name` URL for native link navigation. */
  fullPagePath: string;
  /** Clicking the card body opens Quick-Peek without losing catalog scroll. */
  onPeek: () => void;
  /** Clicking the primary CTA runs the direct install / manage / set-up action. */
  onDirectAction: () => void;
}

/**
 * The pills a card and Quick-Peek modal show: install state, whether it runs
 * code, what it requires, then optional tags. `prefix` keeps their test ids apart.
 */
export function useCatalogEntryPills(
  entry: MarketplaceCardEntry,
  prefix: string,
  { showTags = true } = {},
): SkillCardPill[] {
  const { t } = useTranslation("openhands");
  const testId = `${entry.kind}-${entry.name}`;
  return React.useMemo<SkillCardPill[]>(() => {
    const result: SkillCardPill[] = [];
    if (entry.installed) {
      result.push({
        id: "installed",
        node: (
          <span
            data-testid={`${prefix}-installed-${testId}`}
            className={cn(
              SKILL_CARD_PILL_CLASS,
              "gap-1",
              statusToneBadgeClassName.success,
            )}
          >
            <CheckCircle2 className="h-3 w-3" aria-hidden />
            {t(I18nKey.MARKETPLACES$STATUS_INSTALLED)}
          </span>
        ),
      });
    }
    if (entry.runs_code) {
      result.push({
        id: "runs-code",
        node: (
          <span
            data-testid={`${prefix}-runs-code-${testId}`}
            className={cn(
              SKILL_CARD_PILL_CLASS,
              "gap-1",
              statusToneBadgeClassName.warning,
            )}
            title={t(I18nKey.MARKETPLACES$RUNS_CODE_HELP)}
          >
            <TerminalSquare className="h-3 w-3" aria-hidden />
            {t(I18nKey.MARKETPLACES$RUNS_CODE)}
          </span>
        ),
      });
    }
    if (entry.requires.length > 0) {
      result.push({
        id: "requires",
        node: (
          <span className={SKILL_CARD_PILL_CLASS}>
            {t(I18nKey.MARKETPLACES$REQUIRES, {
              items: entry.requires.join(", "),
            })}
          </span>
        ),
      });
    }
    for (const tag of showTags ? entry.tags : []) {
      result.push({
        id: `tag-${tag}`,
        node: <span className={SKILL_CARD_PILL_CLASS}>{tag}</span>,
      });
    }
    return result;
  }, [entry, prefix, showTags, t, testId]);
}

/**
 * Clickable Marketplace card matching Canvas's Skills/MCP card chrome:
 * clicking the card opens Quick-Peek, the top-right CTA acts directly,
 * and "Full page" links via NavigationLink.
 */
export function CatalogEntryCard({
  entry,
  sourceRecord,
  actionLabel,
  isBusy,
  blockedReason,
  fullPagePath,
  onPeek,
  onDirectAction,
}: CatalogEntryCardProps) {
  const { t } = useTranslation("openhands");
  const testId = `${entry.kind}-${entry.name}`;
  const pills = useCatalogEntryPills(entry, "catalog-entry", {
    showTags: false,
  });
  const provenance = React.useMemo(
    () => resolveGitProvenance(entry, sourceRecord),
    [entry, sourceRecord],
  );

  const handleCardKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onPeek();
    }
  };

  return (
    <div
      data-testid={`catalog-entry-${testId}`}
      role="button"
      tabIndex={0}
      aria-label={t(I18nKey.MARKETPLACES$PEEK_CARD_ARIA, {
        title: entry.title,
      })}
      onClick={onPeek}
      onKeyDown={handleCardKeyDown}
      className={cn(
        "group flex min-h-36 flex-col justify-between gap-3 overflow-hidden p-4 text-left",
        extensionModuleCardSurfaceClassName,
        extensionModuleCardInteractiveClassName,
      )}
    >
      <div className="flex flex-col gap-2.5">
        <header className="flex items-start justify-between gap-3">
          <div className="flex min-w-0 flex-1 items-start gap-3">
            <CatalogEntryBadge entry={entry} size="md" />
            <div className="min-w-0 flex-1">
              <h3 className="truncate text-sm font-semibold text-contrast group-hover:underline">
                {entry.title}
              </h3>
              <p className="mt-0.5 truncate text-xs text-tertiary-alt">
                <span>{t(CATALOG_KIND_SINGULAR_KEYS[entry.kind])}</span>
                <span>{" · "}</span>
                <span className="font-mono">
                  {entry.marketplace === LOCAL_MARKETPLACE
                    ? t(I18nKey.SETTINGS$PLUGINS_FILTER_LOCAL)
                    : provenance.repoLabel}
                </span>
              </p>
            </div>
          </div>
          <BrandButton
            type="button"
            variant={entry.installed === false ? "primary" : "secondary"}
            testId={`catalog-entry-action-${testId}`}
            isDisabled={isBusy || blockedReason !== undefined}
            onClick={(event) => {
              event?.stopPropagation();
              onDirectAction();
            }}
          >
            {actionLabel}
          </BrandButton>
        </header>

        {entry.description ? (
          <p className="line-clamp-2 text-xs leading-relaxed text-tertiary-light">
            {entry.description}
          </p>
        ) : null}

        {blockedReason ? (
          <p
            data-testid={`catalog-entry-blocked-${testId}`}
            className="text-xs text-feedback-warning"
          >
            {blockedReason}
          </p>
        ) : null}
      </div>

      <div className="flex items-center justify-between gap-3 border-t border-border-subtle pt-2.5">
        <div className="min-w-0 flex-1">
          {pills.length > 0 ? (
            <SkillCardPillRow
              pills={pills}
              testId={`catalog-entry-pills-${testId}`}
            />
          ) : null}
        </div>
        <NavigationLink
          to={fullPagePath}
          data-testid={`catalog-entry-full-page-${testId}`}
          onClick={(event) => event.stopPropagation()}
          className="inline-flex shrink-0 items-center gap-0.5 text-2xs font-medium text-tertiary-light transition-colors hover:text-contrast hover:underline"
        >
          <span>{t(I18nKey.MARKETPLACES$FULL_PAGE_LINK)}</span>
          <ArrowUpRight className="h-3 w-3" aria-hidden />
        </NavigationLink>
      </div>
    </div>
  );
}
