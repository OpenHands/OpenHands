import { useTranslation } from "react-i18next";
import { ArrowDown, ArrowUp, Minus } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricCardDescriptor,
  MetricScalarRead,
} from "#/types/factory-metrics";
import {
  computeDelta,
  formatMetricValue,
  type DeltaTone,
} from "#/utils/factory-metrics/format-metric-value";
import { cn } from "#/utils/utils";

const TONE_CLASS: Record<DeltaTone, string> = {
  good: "text-success",
  bad: "text-danger",
  neutral: "text-muted",
};

function ArrowIcon({ arrow }: { arrow: "up" | "down" | "flat" }) {
  if (arrow === "up") return <ArrowUp aria-hidden size={12} />;
  if (arrow === "down") return <ArrowDown aria-hidden size={12} />;
  return <Minus aria-hidden size={12} />;
}

/** Shared by the stat card and the value line of a series card. */
export function MetricHeadline({
  card,
  read,
}: {
  card: MetricCardDescriptor;
  read: Pick<
    MetricScalarRead,
    "value" | "count" | "previous" | "numerator" | "denominator" | "window"
  >;
}) {
  const { t, i18n } = useTranslation();
  const locale = i18n.language;
  const { display } = card;
  const value = formatMetricValue(read.value, display, locale);
  const delta = read.previous
    ? computeDelta(read.value, read.previous.value, display, locale)
    : null;
  const unit =
    display?.unit && display.format !== "percent" && read.value !== null
      ? display.unit
      : null;

  let support: string | null = card.description ?? null;
  if (read.numerator !== undefined && read.denominator !== undefined) {
    support = t(I18nKey.FACTORY_METRICS$RATIO_SUPPORT, {
      numerator: formatMetricValue(read.numerator, undefined, locale),
      denominator: formatMetricValue(read.denominator, undefined, locale),
      unit: display?.unit ?? "",
    }).trim();
  } else if (display?.format === "currency" || display?.format === "duration") {
    support ??= t(I18nKey.FACTORY_METRICS$SAMPLE_SIZE, { count: read.count });
  }

  return (
    <div className="flex min-w-0 flex-col gap-1">
      <div className="flex items-baseline gap-1.5">
        <span
          data-testid="metric-value"
          className={cn(
            "metric-value-type font-semibold",
            read.value === null ? "text-text-dim" : "text-content",
          )}
        >
          {value}
        </span>
        {unit && <span className="text-sm text-muted">{unit}</span>}
      </div>
      {read.value === null && (
        <span className="text-xs text-text-dim">
          {t(I18nKey.FACTORY_METRICS$NO_DATA)}
        </span>
      )}
      {read.previous && read.value !== null && (
        <div
          data-testid="metric-delta"
          data-tone={delta?.tone ?? "neutral"}
          className="flex min-w-0 items-center gap-1.5 text-xs"
        >
          {delta ? (
            <span
              className={cn(
                "inline-flex shrink-0 items-center gap-0.5 font-medium",
                TONE_CLASS[delta.tone],
              )}
            >
              <ArrowIcon arrow={delta.arrow} />
              {delta.arrow === "flat"
                ? t(I18nKey.FACTORY_METRICS$NO_CHANGE)
                : [
                    display?.format === "percent"
                      ? t(I18nKey.FACTORY_METRICS$PERCENT_POINTS, {
                          value: delta.change,
                        })
                      : delta.change,
                    delta.relative,
                  ]
                    .filter(Boolean)
                    .join(" \u00b7 ")}
            </span>
          ) : (
            <span className="text-text-dim">
              {t(I18nKey.FACTORY_METRICS$NO_PRIOR_DATA)}
            </span>
          )}
          {delta && (
            <span className="truncate text-text-dim">
              {t(I18nKey.FACTORY_METRICS$VS_PREVIOUS, {
                window: read.previous.window.label,
                value: formatMetricValue(read.previous.value, display, locale),
              })}
            </span>
          )}
        </div>
      )}
      {support && read.value !== null && (
        <span className="truncate text-xs text-text-dim">{support}</span>
      )}
    </div>
  );
}

export function MetricStatBody({
  card,
  read,
}: {
  card: MetricCardDescriptor;
  read: MetricScalarRead;
}) {
  return (
    <div className="mt-auto">
      <MetricHeadline card={card} read={read} />
    </div>
  );
}
