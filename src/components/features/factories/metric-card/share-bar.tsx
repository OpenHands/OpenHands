import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { MetricResult } from "#/types/factory-cards";
import { cn } from "#/utils/utils";

/** Fill colour. A target's tone (green when met, amber when not) joins this at build step 8. */
export type ShareTone = "neutral";

const FILL: Record<ShareTone, string> = { neutral: "bg-content" };

/** "3 of 20 merged PRs": the two counts behind a ratio headline. */
export function ShareCounts({
  ratio,
  denominatorUnit,
}: {
  ratio: NonNullable<MetricResult["ratio"]>;
  denominatorUnit?: string;
}) {
  const { t, i18n } = useTranslation("openhands");
  const text = t(I18nKey.FACTORY_CARDS$SHARE_OF, {
    numerator: ratio.numerator.toLocaleString(i18n.language),
    denominator: ratio.denominator.toLocaleString(i18n.language),
  });
  return (
    // Kept whole: the card gives up space under it before this line.
    <p
      data-testid="metric-share-counts"
      className="mt-1 shrink-0 truncate text-xs text-muted"
    >
      {denominatorUnit ? `${text} ${denominatorUnit}` : text}
    </p>
  );
}

/**
 * A share drawn as a 0 to 100% bar (build step 6, sheet 06 of the Metric card
 * sheet). It sits at the bottom of the space left, with no gap of its own, so a
 * small card still fits its counts line and a "Sample data" line.
 */
export function ShareBar({
  value,
  title,
  tone = "neutral",
}: {
  /** 0 to 1. A value outside that range is drawn clamped. */
  value: number;
  title: string;
  tone?: ShareTone;
}) {
  const percent = Math.min(1, Math.max(0, value)) * 100;
  return (
    <div className="flex flex-1 flex-col justify-end">
      <div
        role="meter"
        aria-label={title}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(percent)}
        data-testid="metric-share-bar"
        className="relative h-1.5 w-full rounded-full bg-tertiary"
      >
        <div
          className={cn(
            "absolute inset-y-0 left-0 w-(--share-width) rounded-full",
            FILL[tone],
          )}
          style={{ "--share-width": `${percent}%` } as CSSProperties}
        />
      </div>
    </div>
  );
}
