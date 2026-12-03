import React from "react";
import { useTranslation } from "react-i18next";
import { CheckCircle2, TerminalSquare } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { BrandButton } from "#/components/features/settings/brand-button";
import {
  SKILL_CARD_PILL_CLASS,
  SkillCardPillRow,
  type SkillCardPill,
} from "#/components/features/skills/skill-card-pill-row";
import { extensionModuleCardSurfaceClassName } from "#/utils/extension-module-card-classes";
import type { MarketplaceCardEntry } from "#/types/marketplaces";
import { CatalogEntryBadge } from "./catalog-entry-badge";
import { CATALOG_KIND_SINGULAR_KEYS } from "./catalog-kinds";

interface CatalogEntryCardProps {
  entry: MarketplaceCardEntry;
  actionLabel: string;
  isBusy?: boolean;
  /** Why it cannot be installed here; the details panel says so too. */
  blockedReason?: string;
  onAction: () => void;
}

/**
 * The pills a card and the details panel show: install state, whether it runs
 * code, what it requires, then its tags. `prefix` keeps their test ids apart.
 */
export function useCatalogEntryPills(
  entry: MarketplaceCardEntry,
  prefix: string,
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
            className={cn(SKILL_CARD_PILL_CLASS, "gap-1 text-success")}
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
            className={cn(SKILL_CARD_PILL_CLASS, "gap-1 text-warning")}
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
    for (const tag of entry.tags) {
      result.push({
        id: `tag-${tag}`,
        node: <span className={SKILL_CARD_PILL_CLASS}>{tag}</span>,
      });
    }
    return result;
  }, [entry, prefix, t, testId]);
}

/**
 * One card for every kind, shaped like the MCP library and Skills cards: icon
 * badge, title and kind, the description and a pill row. Its button opens the
 * same details panel for every kind, where the entry is installed.
 */
export function CatalogEntryCard({
  entry,
  actionLabel,
  isBusy = false,
  blockedReason,
  onAction,
}: CatalogEntryCardProps) {
  const { t } = useTranslation("openhands");
  const testId = `${entry.kind}-${entry.name}`;

  const pills = useCatalogEntryPills(entry, "catalog-entry");

  return (
    <div
      data-testid={`catalog-entry-${testId}`}
      className={cn(
        "flex min-h-33 flex-col overflow-hidden p-4 text-left",
        extensionModuleCardSurfaceClassName,
      )}
    >
      <div className="flex items-start gap-3">
        <CatalogEntryBadge entry={entry} />
        <div className="flex min-w-0 flex-1 flex-col gap-3">
          <header className="flex items-start justify-between gap-3">
            <div className="min-w-0 flex-1">
              <h3 className="truncate text-sm font-semibold">{entry.title}</h3>
              <p className="mt-0.5 truncate text-xs text-tertiary-alt">
                {[t(CATALOG_KIND_SINGULAR_KEYS[entry.kind]), entry.marketplace]
                  .filter(Boolean)
                  .join(" · ")}
              </p>
            </div>
            <BrandButton
              type="button"
              variant={entry.installed === false ? "primary" : "secondary"}
              testId={`catalog-entry-action-${testId}`}
              isDisabled={isBusy}
              onClick={onAction}
            >
              {actionLabel}
            </BrandButton>
          </header>

          {entry.description ? (
            <p className="line-clamp-3 text-xs leading-relaxed text-tertiary-light">
              {entry.description}
            </p>
          ) : null}

          {blockedReason ? (
            <p
              data-testid={`catalog-entry-blocked-${testId}`}
              className="text-xs text-warning"
            >
              {blockedReason}
            </p>
          ) : null}

          {pills.length > 0 ? (
            <SkillCardPillRow
              pills={pills}
              testId={`catalog-entry-pills-${testId}`}
            />
          ) : null}
        </div>
      </div>
    </div>
  );
}
