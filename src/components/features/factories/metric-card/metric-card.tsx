import { ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricCardDeclaration,
  MetricCardRead,
  MetricCardView,
  MetricCardReadResult,
  MetricResult,
} from "#/types/factory-cards";
import { formatMetric } from "#/utils/factory-cards/format-metric";
import { metricChange } from "#/utils/factory-cards/metric-change";
import { cn } from "#/utils/utils";
import { compareLabelKey, MetricChangeView } from "./change-chip";
import { HeadlineLoading, HeadlineRow } from "./headline-row";
import { MetricChart } from "./metric-chart";
import { ShareBar, ShareCounts } from "./share-bar";
import { hasInlineDescription } from "./table-metric-card";

const DASH = "\u2014";

function isScalarMetricResult(
  result: MetricCardReadResult,
): result is MetricResult {
  return !("type" in result) || result.type !== "table";
}

export type MetricCardState =
  { status: "loading" } | { status: "read"; read: MetricCardRead };

function useLabels(declaration: MetricCardDeclaration, view: MetricCardView) {
  const { t, i18n } = useTranslation("openhands");
  const locale = i18n.language;
  const { display } = declaration;

  const windowLabel = (result: MetricResult) => {
    if (result.headline === "last_full_bucket" && result.headlineBucket) {
      const bucket = result.bucket?.unit;
      const at = new Date(result.headlineBucket);
      if (bucket === "hour") {
        const date = at.toLocaleDateString(locale, {
          month: "short",
          day: "numeric",
        });
        const hour = at.toLocaleTimeString(locale, {
          hour: "2-digit",
          minute: "2-digit",
          hourCycle: "h23",
        });
        return t(I18nKey.FACTORY_CARDS$HEADLINE_LAST_FULL_HOUR, { date, hour });
      }
      const date = at.toLocaleDateString(locale, {
        month: "short",
        day: "numeric",
        timeZone: "UTC",
      });
      return bucket === "week"
        ? t(I18nKey.FACTORY_CARDS$HEADLINE_LAST_FULL_WEEK, { date })
        : t(I18nKey.FACTORY_CARDS$HEADLINE_LAST_FULL_DAY, { date });
    }
    return null;
  };

  const footer = (result: MetricResult, asOf: string) => {
    if (view.footer === "none") return null;
    if (view.footer === "as_of") {
      return t(I18nKey.FACTORY_CARDS$FOOTER_AS_OF, {
        time: new Date(asOf).toLocaleTimeString(locale, {
          hour: "2-digit",
          minute: "2-digit",
          hourCycle: "h23",
        }),
      });
    }
    if (view.footer === "total") {
      return t(I18nKey.FACTORY_CARDS$FOOTER_TOTAL, {
        total: formatMetric(result.total, display, locale),
        window: t(WINDOW_LABEL[result.window.label]),
      });
    }
    const count = result.count.toLocaleString(locale);
    return [
      display.countUnit
        ? `${count} ${display.countUnit}`
        : t(I18nKey.FACTORY_CARDS$FOOTER_COUNT, { count }),
      t(WINDOW_LABEL[result.window.label]),
    ].join(" · ");
  };

  return { windowLabel, footer };
}

export const WINDOW_LABEL: Record<MetricResult["window"]["label"], I18nKey> = {
  "24h": I18nKey.FACTORY_CARDS$WINDOW_24H,
  "7d": I18nKey.FACTORY_CARDS$WINDOW_7D,
  "30d": I18nKey.FACTORY_CARDS$WINDOW_30D,
  all: I18nKey.FACTORY_CARDS$WINDOW_ALL,
};

/**
 * One Metric card's body, below the frame's title: headline, unit or window
 * label, link, description, chart and footer (sheet 01 of the Metric card sheet).
 */
export function MetricCard({
  declaration,
  view,
  title,
  state,
  testId,
  isSample = false,
}: {
  declaration: MetricCardDeclaration;
  view: MetricCardView;
  title: string;
  state: MetricCardState;
  /** The headline's test id. */
  testId?: string;
  /** The numbers are invented, not read from a factory. */
  isSample?: boolean;
}) {
  const { t, i18n } = useTranslation("openhands");
  const { display } = declaration;
  const { windowLabel, footer } = useLabels(declaration, view);

  if (state.status === "loading") {
    return <HeadlineLoading testId={testId} />;
  }

  const { read } = state;
  if ("error" in read) {
    return (
      <div className="mt-auto flex flex-col gap-1">
        <p
          data-testid={testId}
          className="text-3xl font-semibold text-text-dim"
        >
          {DASH}
        </p>
        <p
          data-testid="metric-card-error"
          title={read.error.message}
          className="truncate font-mono text-xs text-muted"
        >
          {t(I18nKey.FACTORY_CARDS$ERROR, { code: read.error.code })}
        </p>
      </div>
    );
  }

  const { result } = read;
  if (!isScalarMetricResult(result)) {
    return (
      <p data-testid="metric-card-error" className="mt-auto text-xs text-muted">
        {t(I18nKey.FACTORY_CARDS$ERROR, { code: "wrong_result_type" })}
      </p>
    );
  }
  const hasValue = result.value !== null;
  // A change row would squeeze a small card's sparkline, so it joins the footer line.
  const isChangeInFooter =
    view.size === "small" &&
    view.chart === "sparkline" &&
    (result.points?.length ?? 0) > 0;
  // A card with no footer still says which period its number covers.
  const periodLabel =
    view.footer === "none"
      ? t(
          result.window.label === "all"
            ? I18nKey.FACTORIES$OVERVIEW_ALL_TIME
            : WINDOW_LABEL[result.window.label],
        )
      : undefined;
  const unit =
    windowLabel(result) ??
    (hasValue ? (display.unit ?? periodLabel) : undefined);
  const footerText = hasValue ? footer(result, read.asOf) : null;
  const footnote = hasValue ? display.footnote : undefined;
  const descriptionInline =
    hasValue && !!display.description && hasInlineDescription(view.size);
  const points = result.points ?? [];
  const isShare = view.chart === "share" && result.value !== null;
  const showChart =
    view.chart !== "none" && view.chart !== "share" && points.length > 0;
  const previous =
    view.compare === "previous_window" && hasValue
      ? result.previous
      : undefined;
  const labelKey = compareLabelKey(result);
  const changeView =
    previous && result.value !== null ? (
      <MetricChangeView
        change={metricChange(
          result.value,
          previous.value,
          display.format,
          display.direction,
        )}
        display={display}
        value={result.value}
        previousValue={previous.value}
        compareLabel={labelKey ? t(labelKey) : null}
        placement={isChangeInFooter ? "inline" : "row"}
      />
    ) : null;

  return (
    <>
      <HeadlineRow
        value={formatMetric(result.value, display, i18n.language)}
        unit={unit}
        testId={testId}
        unitTestId="metric-card-unit"
        valueClassName={hasValue ? "text-content" : "text-text-dim"}
        inlineDescription={descriptionInline ? display.description : undefined}
      >
        {declaration.link ? (
          <ChevronRight
            aria-hidden
            className="ml-auto size-4 shrink-0 self-center text-muted"
          />
        ) : null}
      </HeadlineRow>
      {isShare && result.ratio ? (
        <ShareCounts
          ratio={result.ratio}
          denominatorUnit={display.denominatorUnit}
        />
      ) : null}
      {hasValue ? (
        display.description && !descriptionInline ? (
          <p
            data-testid="metric-card-description"
            className="mt-1 truncate text-xs text-muted"
          >
            {display.description}
          </p>
        ) : null
      ) : (
        <p className="mt-1 text-xs text-text-dim">
          {t(I18nKey.FACTORY_CARDS$NO_DATA)}
        </p>
      )}
      {isChangeInFooter ? null : changeView}
      {isShare && result.value !== null ? (
        <ShareBar value={result.value} title={title} />
      ) : showChart && view.chart !== "none" && view.chart !== "share" ? (
        <MetricChart
          chart={view.chart}
          points={points}
          display={display}
          asOf={read.asOf}
          title={title}
          bucketUnit={result.bucket?.unit}
        />
      ) : (
        <div className="flex-1" />
      )}
      {isSample ? (
        <p
          data-testid="metric-card-sample"
          className="mt-2 text-right text-xs font-medium text-muted"
        >
          {t(I18nKey.FACTORIES$CARD_SAMPLE)}
        </p>
      ) : null}
      {isChangeInFooter || footerText || footnote ? (
        <div
          className={cn(
            "flex min-w-0 items-center justify-between gap-2",
            isSample ? "mt-0.5" : "mt-2",
          )}
        >
          {isChangeInFooter ? changeView : null}
          {footerText || footnote ? (
            <p
              data-testid="metric-card-footer"
              className="min-w-0 flex-1 truncate text-right text-xs text-muted"
            >
              {[footnote, footerText].filter(Boolean).join(" · ")}
            </p>
          ) : null}
        </div>
      ) : null}
    </>
  );
}
