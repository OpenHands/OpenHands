import { SlidersHorizontal } from "lucide-react";
import { useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  choicesFor,
  resolveCardView,
  viewChanges,
  type ViewOption,
} from "#/components/features/factories/factory-card-options";
import {
  CARD_TITLE_MAX_LENGTH,
  type ConversationsFactoryCard,
  type MetricFactoryCard,
  type PlacedCard,
  type TableFactoryCard,
} from "#/components/features/factories/factory-cards";
import { WINDOW_LABEL } from "#/components/features/factories/metric-card/metric-card";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import type { FactoryLayout } from "#/hooks/use-factory-layout";
import { I18nKey } from "#/i18n/declaration";
import type { MetricCardView } from "#/types/factory-cards";
import { cn } from "#/utils/utils";

const OPTION_ORDER: ViewOption[] = [
  "headline",
  "window",
  "bucket",
  "chart",
  "footer",
];

const OPTION_LABEL: Record<ViewOption, I18nKey> = {
  headline: I18nKey.FACTORY_CARDS$OPTION_HEADLINE,
  window: I18nKey.FACTORY_CARDS$OPTION_WINDOW,
  bucket: I18nKey.FACTORY_CARDS$OPTION_BUCKET,
  chart: I18nKey.FACTORY_CARDS$OPTION_CHART,
  footer: I18nKey.FACTORY_CARDS$OPTION_FOOTER,
};

const VALUE_LABEL: Record<ViewOption, Record<string, I18nKey>> = {
  headline: {
    window_total: I18nKey.FACTORY_CARDS$HEADLINE_WINDOW_TOTAL,
    last_full_bucket: I18nKey.FACTORY_CARDS$HEADLINE_LAST_FULL_BUCKET,
    latest: I18nKey.FACTORY_CARDS$HEADLINE_LATEST,
  },
  window: WINDOW_LABEL,
  bucket: {
    auto: I18nKey.FACTORY_CARDS$BUCKET_AUTO,
    hour: I18nKey.FACTORY_CARDS$BUCKET_HOUR,
    day: I18nKey.FACTORY_CARDS$BUCKET_DAY,
    week: I18nKey.FACTORY_CARDS$BUCKET_WEEK,
  },
  chart: {
    none: I18nKey.FACTORY_CARDS$CHART_NONE,
    sparkline: I18nKey.FACTORY_CARDS$CHART_SPARKLINE,
    bars: I18nKey.FACTORY_CARDS$CHART_BARS,
    share: I18nKey.FACTORY_CARDS$CHART_SHARE,
  },
  footer: {
    count: I18nKey.FACTORY_CARDS$FOOTER_OPTION_COUNT,
    total: I18nKey.FACTORY_CARDS$FOOTER_OPTION_TOTAL,
    as_of: I18nKey.FACTORY_CARDS$FOOTER_OPTION_AS_OF,
    none: I18nKey.FACTORY_CARDS$FOOTER_OPTION_NONE,
  },
};

const FIELD_CLASS =
  "w-full rounded-lg border border-border bg-base-secondary px-2 py-1.5 text-sm text-content";

/**
 * The card's view options while the layout is edited. Only choices the card's
 * key allows are offered; Table and Conversations cards have their title only.
 */
export function FactoryCardOptionsPopover({
  card,
  placed,
  name,
  layout,
  controlClassName,
}: {
  card: MetricFactoryCard | TableFactoryCard | ConversationsFactoryCard;
  placed: PlacedCard;
  name: string;
  layout: FactoryLayout;
  controlClassName: string;
}) {
  const { t } = useTranslation("openhands");
  const id = useId();
  const [isOpen, setIsOpen] = useState(false);
  const [opensRight, setOpensRight] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useClickOutsideElement<HTMLDivElement>(
    () => setIsOpen(false),
    triggerRef,
  );
  useCloseOnEscape(isOpen, () => setIsOpen(false), triggerRef);

  // Table and Conversations cards have no metric view choices: their only option is the title.
  const metricView =
    card.kind === "metric"
      ? resolveCardView(card, placed.size, placed.view)
      : null;
  const choices =
    card.kind === "metric" && metricView
      ? choicesFor(
          card.declaration,
          placed.size,
          card.viewChoices,
          metricView.window,
          metricView,
        )
      : null;
  const options = choices
    ? OPTION_ORDER.filter((option) => choices[option].length > 1)
    : [];
  const label = t(I18nKey.FACTORY_CARDS$CARD_OPTIONS, { name });

  const set = <K extends ViewOption>(option: K, value: string) =>
    card.kind === "metric" &&
    layout.setView(
      placed.placementId,
      viewChanges(
        card,
        placed.size,
        placed.view,
        option,
        value as MetricCardView[K],
      ),
    );

  return (
    <div className="relative">
      <button
        ref={triggerRef}
        type="button"
        aria-label={label}
        title={label}
        aria-expanded={isOpen}
        aria-haspopup="dialog"
        aria-controls={isOpen ? id : undefined}
        data-testid={`factory-card-options-${placed.placementId}`}
        onClick={() => {
          // The popover is 16rem wide and hangs left of the trigger: open it
          // rightwards when the card's list has no room on that side.
          const trigger = triggerRef.current;
          const edge =
            trigger?.closest("ul")?.getBoundingClientRect().left ?? 0;
          setOpensRight(
            !!trigger && trigger.getBoundingClientRect().right - 256 < edge,
          );
          setIsOpen((open) => !open);
        }}
        className={cn(
          controlClassName,
          isOpen && "bg-surface-raised text-content",
        )}
      >
        <SlidersHorizontal className="size-4" aria-hidden />
      </button>
      {isOpen ? (
        <div
          ref={popoverRef}
          id={id}
          role="dialog"
          aria-label={label}
          data-testid="factory-card-options-popover"
          className={cn(
            "absolute top-8 z-20 flex w-64 flex-col gap-3 rounded-xl border border-border bg-base-secondary p-3 text-sm shadow-xl",
            opensRight ? "left-0" : "right-0",
          )}
        >
          <label className="flex flex-col gap-1">
            <span className="text-xs text-muted">
              {t(I18nKey.FACTORY_CARDS$OPTION_TITLE)}
            </span>
            <input
              type="text"
              data-testid="factory-card-option-title"
              value={placed.view?.title ?? ""}
              maxLength={CARD_TITLE_MAX_LENGTH}
              placeholder={name}
              onChange={(event) =>
                layout.setView(placed.placementId, {
                  title:
                    event.target.value === "" ? undefined : event.target.value,
                })
              }
              className={FIELD_CLASS}
            />
          </label>
          {options.map((option) => (
            <label key={option} className="flex flex-col gap-1">
              <span className="text-xs text-muted">
                {t(OPTION_LABEL[option])}
              </span>
              <select
                data-testid={`factory-card-option-${option}`}
                value={metricView?.[option]}
                onChange={(event) => set(option, event.target.value)}
                className={FIELD_CLASS}
              >
                {(choices?.[option] ?? []).map((value) => (
                  <option key={value} value={value}>
                    {t(VALUE_LABEL[option][value])}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <div className="flex justify-between gap-2 pt-1">
            <button
              type="button"
              data-testid="factory-card-options-reset"
              disabled={!placed.view}
              onClick={() => layout.resetView(placed.placementId)}
              className="cursor-pointer rounded-md px-2 py-1 text-xs text-muted hover:bg-interactive-hover hover:text-content disabled:cursor-default disabled:opacity-50 disabled:hover:bg-transparent"
            >
              {t(I18nKey.FACTORY_CARDS$OPTIONS_RESET)}
            </button>
            <button
              type="button"
              onClick={() => {
                setIsOpen(false);
                triggerRef.current?.focus();
              }}
              className="cursor-pointer rounded-md bg-surface-raised px-3 py-1 text-xs text-content hover:bg-interactive-hover"
            >
              {t(I18nKey.FACTORY_CARDS$OPTIONS_DONE)}
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
