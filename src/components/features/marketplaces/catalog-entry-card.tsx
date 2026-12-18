import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React from "react";
import { useTranslation } from "react-i18next";
import { ArrowRight, ArrowRightLeft, ArrowUpRight, Check } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import PlusIcon from "#/icons/u-plus.svg?react";
import { circleBadgeClassName } from "#/components/shared/buttons/circle-plus-check-toggle";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { hoverRevealActionClassName } from "#/utils/hover-reveal-classes";
import {
  SKILL_CARD_PILL_CLASS,
  SkillCardPillRow,
} from "#/components/features/skills/skill-card-pill-row";
import { NavigationLink } from "#/components/shared/navigation-link";
import {
  extensionModuleCardInteractiveClassName,
  extensionModuleCardSurfaceClassName,
} from "#/utils/extension-module-card-classes";
import type {
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { CatalogEntryBadge } from "./catalog-entry-badge";
import {
  catalogActionLabelKey,
  CATALOG_KIND_SINGULAR_KEYS,
} from "./catalog-kinds";
import { useQueryClient } from "@tanstack/react-query";
import {
  entryFileQuery,
  resolveGitProvenance,
} from "./marketplace-entry-metadata";

interface CatalogEntryCardProps {
  entry: MarketplaceCardEntry;
  sourceRecord?: MarketplaceSource | null;
  isBusy: boolean;
  /** Why it cannot be installed here; the detail page says so too. */
  blockedReason?: string;
  /** Canonical `/marketplace/:source/:kind/:name` URL for native link navigation. */
  fullPagePath: string;
  /** Clicking the card body opens its full page. */
  onOpen: () => void;
  /** Clicking the primary CTA runs the direct install / manage / set-up action. */
  onDirectAction: () => void;
}

export function CatalogEntryCard({
  entry,
  sourceRecord,
  isBusy,
  blockedReason,
  fullPagePath,
  onOpen,
  onDirectAction,
}: CatalogEntryCardProps) {
  const { t } = useTranslation("openhands");
  const testId = `${entry.kind}-${entry.name}`;
  const actionKey = catalogActionLabelKey(entry);
  const isInstall = actionKey === I18nKey.MARKETPLACES$ACTION_INSTALL;
  const actionLabel = isInstall
    ? t(I18nKey.MARKETPLACES$ACTION_INSTALL_NAMED, { name: entry.title })
    : t(actionKey);
  const ActionIcon = isInstall
    ? PlusIcon
    : actionKey === I18nKey.MARKETPLACES$ACTION_REPLACE
      ? ArrowRightLeft
      : actionKey === I18nKey.MARKETPLACES$ACTION_SET_UP
        ? ArrowRight
        : Check;
  const provenance = React.useMemo(
    () => resolveGitProvenance(entry, sourceRecord),
    [entry, sourceRecord],
  );

  const queryClient = useQueryClient();
  const preload = () => {
    const files = entryFileQuery(entry, sourceRecord);
    if (files.queryFn) void queryClient.prefetchQuery(files);
    void import("./marketplace-item-page").catch(() => undefined);
  };

  const handleCardKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onOpen();
    }
  };

  return (
    <div
      data-testid={`catalog-entry-${testId}`}
      role="link"
      tabIndex={0}
      aria-label={t(I18nKey.MARKETPLACES$OPEN_CARD_ARIA, {
        title: entry.title,
      })}
      onPointerEnter={preload}
      onFocus={preload}
      onClick={onOpen}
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
          <StyledTooltip
            content={
              actionKey === I18nKey.MARKETPLACES$ACTION_MANAGE
                ? t(I18nKey.MARKETPLACES$STATUS_INSTALLED)
                : actionLabel
            }
            placement="top"
          >
            <button
              type="button"
              aria-label={actionLabel}
              data-testid={`catalog-entry-action-${testId}`}
              disabled={isBusy || blockedReason !== undefined}
              onClick={(event) => {
                event.stopPropagation();
                onDirectAction();
              }}
              className={cn(
                circleBadgeClassName,
                hoverRevealActionClassName(),
                "cursor-pointer disabled:cursor-not-allowed disabled:text-tertiary-alt",
              )}
            >
              <ActionIcon
                aria-hidden
                className={isInstall ? "size-3" : "size-4"}
              />
            </button>
          </StyledTooltip>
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

      <div className="flex items-center justify-between gap-3 pt-2.5">
        <div className="min-w-0 flex-1">
          {entry.requires.length > 0 ? (
            <SkillCardPillRow
              pills={[
                {
                  id: "requires",
                  node: (
                    <span className={SKILL_CARD_PILL_CLASS}>
                      {t(I18nKey.MARKETPLACES$REQUIRES, {
                        items: entry.requires.join(", "),
                      })}
                    </span>
                  ),
                },
              ]}
              testId={`catalog-entry-pills-${testId}`}
            />
          ) : null}
        </div>
        <NavigationLink
          to={fullPagePath}
          data-testid={`catalog-entry-full-page-${testId}`}
          onClick={(event) => event.stopPropagation()}
          className={cn(
            hoverRevealActionClassName(),
            "inline-flex shrink-0 items-center gap-0.5 text-2xs font-medium text-tertiary-light transition-colors hover:text-contrast hover:underline",
          )}
        >
          <span>{t(I18nKey.MARKETPLACES$FULL_PAGE_LINK)}</span>
          <ArrowUpRight className="h-3 w-3" aria-hidden />
        </NavigationLink>
      </div>
    </div>
  );
}
