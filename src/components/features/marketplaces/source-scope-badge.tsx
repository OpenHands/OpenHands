import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { MarketplaceScope } from "#/types/marketplaces";
import { MARKETPLACE_SCOPE_LABEL_KEYS } from "./catalog-kinds";

interface SourceScopeBadgeProps {
  scope: MarketplaceScope;
  isDefault?: boolean;
}

/** A marketplace's pill: Default for the default catalog, else its scope. */
export function SourceScopeBadge({ scope, isDefault }: SourceScopeBadgeProps) {
  const { t } = useTranslation("openhands");
  return (
    <span className="shrink-0 rounded-full border border-border-subtle bg-surface-raised px-2 py-0.5 text-2xs text-tertiary-light">
      {isDefault
        ? t(I18nKey.MARKETPLACES$DEFAULT_BADGE)
        : t(MARKETPLACE_SCOPE_LABEL_KEYS[scope])}
    </span>
  );
}
