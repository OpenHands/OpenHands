import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricCardDisplay,
  MetricResult,
  MetricWindow,
} from "#/types/factory-cards";
import { formatMetric } from "#/utils/factory-cards/format-metric";
import type {
  ChangeTone,
  MetricChange,
} from "#/utils/factory-cards/metric-change";
import { cn } from "#/utils/utils";

const TONE_CLASS: Record<ChangeTone, string> = {
  good: "bg-success-soft text-success-soft-foreground",
  bad: "bg-danger-soft text-danger-soft-foreground",
  neutral: "bg-info-soft text-info-soft-foreground",
};

const ARROW = { up: "\u25B2", down: "\u25BC" } as const;

const COMPARE_LABEL = {
  hour: I18nKey.FACTORY_CARDS$COMPARE_HOUR,
  day: I18nKey.FACTORY_CARDS$COMPARE_DAY,
  week: I18nKey.FACTORY_CARDS$COMPARE_WEEK,
  "24h": I18nKey.FACTORY_CARDS$COMPARE_24H,
  "7d": I18nKey.FACTORY_CARDS$COMPARE_7D,
  "30d": I18nKey.FACTORY_CARDS$COMPARE_30D,
} satisfies Partial<Record<MetricWindow | "hour" | "day" | "week", I18nKey>>;

/** What the headline is compared with: the bucket before the last full one, or the window before this one. */
export function compareLabelKey(result: MetricResult): I18nKey | null {
  if (result.headline === "last_full_bucket" && result.bucket) {
    return COMPARE_LABEL[result.bucket.unit];
  }
  return result.window.label === "all"
    ? null
    : COMPARE_LABEL[result.window.label];
}

type DisplayFormat = Pick<
  MetricCardDisplay,
  "format" | "precision" | "currency"
>;

/**
 * The up or down arrow with the absolute and relative change, coloured by the
 * card's `direction`. A percent shows percentage points and no relative change.
 */
export function ChangeChip({
  change,
  display,
  value,
  title,
}: {
  change: Exclude<MetricChange, { kind: "no_prior" }>;
  display: DisplayFormat;
  /** The headline: a duration change is shown in the headline's unit. */
  value: number;
  title?: string;
}) {
  const { t, i18n } = useTranslation("openhands");
  const locale = i18n.language;
  const chipClass = "shrink-0 rounded px-1.5 py-0.5 text-xs font-medium";

  if (change.kind === "unchanged") {
    return (
      <span
        data-testid="metric-card-change"
        data-tone="neutral"
        title={title}
        className={cn(chipClass, TONE_CLASS.neutral)}
      >
        {t(I18nKey.FACTORY_CARDS$CHANGE_UNCHANGED)}
      </span>
    );
  }

  const absolute =
    display.format === "percent"
      ? t(I18nKey.FACTORY_CARDS$CHANGE_POINTS, {
          value: new Intl.NumberFormat(locale, {
            maximumFractionDigits: 1,
          }).format(change.absolute),
        })
      : formatMetric(change.absolute, display, locale, value);
  const relative =
    change.relative === null
      ? null
      : new Intl.NumberFormat(locale, {
          style: "percent",
          signDisplay: "always",
          maximumFractionDigits: Math.abs(change.relative) < 1 ? 1 : 0,
        }).format(change.relative);
  const isUp = change.kind === "up";
  const text = [absolute, relative].filter(Boolean).join(" \u00B7 ");

  return (
    <span
      data-testid="metric-card-change"
      data-tone={change.tone}
      title={title}
      aria-label={`${t(isUp ? I18nKey.FACTORY_CARDS$CHANGE_UP : I18nKey.FACTORY_CARDS$CHANGE_DOWN)} ${text}`}
      className={cn(chipClass, TONE_CLASS[change.tone])}
    >
      <span aria-hidden>{`${ARROW[change.kind]} ${text}`}</span>
    </span>
  );
}

/**
 * The change against the previous window: the chip, then the previous value
 * ("vs prev day · 1.21B"). With no prior value the chip is hidden.
 *
 * `row` sits under the headline. `inline` is for a small card with a chart,
 * where a row would squeeze the chart: the chip alone goes in the footer line
 * and the comparison moves to its tooltip.
 */
export function MetricChangeView({
  change,
  display,
  value,
  previousValue,
  compareLabel,
  placement,
}: {
  change: MetricChange;
  display: DisplayFormat;
  value: number;
  previousValue: number | null;
  compareLabel: string | null;
  placement: "row" | "inline";
}) {
  const { t, i18n } = useTranslation("openhands");
  const isInline = placement === "inline";
  const compare = [
    compareLabel,
    formatMetric(previousValue, display, i18n.language),
  ]
    .filter(Boolean)
    .join(" \u00B7 ");

  const content =
    change.kind === "no_prior" ? (
      <span
        data-testid="metric-card-compare"
        className="min-w-0 truncate text-xs text-text-dim"
      >
        {t(I18nKey.FACTORY_CARDS$CHANGE_NO_PRIOR)}
      </span>
    ) : (
      <>
        <ChangeChip
          change={change}
          display={display}
          value={value}
          title={isInline ? compare : undefined}
        />
        {isInline ? null : (
          <span
            data-testid="metric-card-compare"
            className="min-w-0 truncate text-xs text-muted"
          >
            {compare}
          </span>
        )}
      </>
    );
  if (isInline) return content;
  return (
    <div
      data-testid="metric-card-change-row"
      className="mt-1 flex min-w-0 items-center gap-2"
    >
      {content}
    </div>
  );
}
