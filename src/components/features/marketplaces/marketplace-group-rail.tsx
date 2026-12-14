import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import type { MarketplaceGroupBy } from "./marketplace-url-state";

interface MarketplaceGroupRailProps {
  value: MarketplaceGroupBy;
  onChange: (value: MarketplaceGroupBy) => void;
}

const GROUP_OPTIONS: readonly {
  value: MarketplaceGroupBy;
  labelKey: I18nKey;
}[] = [
  { value: "none", labelKey: I18nKey.MARKETPLACES$GROUP_FLAT },
  { value: "source", labelKey: I18nKey.MARKETPLACES$GROUP_BY_SOURCE },
  { value: "kind", labelKey: I18nKey.MARKETPLACES$GROUP_BY_KIND },
];

/**
 * Left-rail radio facet for grouping catalog entries (Flat, By Source, By Kind)
 * when viewing the "All" tab. Matches SkillFacetRail geometry and states.
 */
export function MarketplaceGroupRail({
  value,
  onChange,
}: MarketplaceGroupRailProps) {
  const { t } = useTranslation("openhands");
  const titleId = "marketplace-group-rail-title";

  return (
    <div
      data-testid="marketplace-group-rail"
      role="radiogroup"
      aria-labelledby={titleId}
      className="flex flex-col gap-1.5"
    >
      <span
        id={titleId}
        className="px-1 text-2xs font-semibold uppercase tracking-wider text-tertiary-alt"
      >
        {t(I18nKey.MARKETPLACES$GROUP_HEADING)}
      </span>
      {GROUP_OPTIONS.map((option) => {
        const checked = value === option.value;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={checked}
            data-testid={`marketplace-group-${option.value}`}
            onClick={() => onChange(option.value)}
            className={cn(
              "flex w-full cursor-pointer items-center gap-2 rounded-md px-1.5 py-1 text-left text-sm hover:bg-surface-raised hover:text-contrast",
              checked ? "text-contrast" : "text-tertiary-light",
            )}
          >
            <span
              aria-hidden
              className={cn(
                "flex size-3.5 shrink-0 items-center justify-center rounded-full border",
                checked ? "border-contrast" : "border-border",
              )}
            >
              {checked ? (
                <span className="size-1.5 rounded-full bg-contrast" />
              ) : null}
            </span>
            <span className="min-w-0 flex-1 truncate">
              {t(option.labelKey)}
            </span>
          </button>
        );
      })}
    </div>
  );
}
