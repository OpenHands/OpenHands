import { useTranslation } from "react-i18next";
import { MetricCardGrid } from "#/components/features/factories/metrics/metric-card";
import {
  SAMPLE_METRIC_CARDS,
  SAMPLE_METRIC_READS,
  SAMPLE_OUTCOME_KEYS,
} from "#/fixtures/factory-metric-cards/sample-cards";
import { I18nKey } from "#/i18n/declaration";
import { validateDescriptor } from "#/utils/factory-metrics/validate-descriptor";
import NotFoundRoute from "./not-found";

/** Off unless `VITE_FACTORY_METRIC_CARDS_PREVIEW=true`; the page shows fixtures only. */
export function isMetricCardsPreviewEnabled(): boolean {
  return import.meta.env.VITE_FACTORY_METRIC_CARDS_PREVIEW === "true";
}

export default function FactoryMetricCardsPreview() {
  const { t } = useTranslation();
  if (!isMetricCardsPreviewEnabled()) return <NotFoundRoute />;
  const problems = SAMPLE_METRIC_CARDS.flatMap((card) =>
    validateDescriptor(card, SAMPLE_OUTCOME_KEYS).map((problem) => ({
      card: card.id,
      ...problem,
    })),
  );
  return (
    <div className="relative flex h-full flex-col gap-6 overflow-auto p-6">
      <span
        data-testid="metric-cards-draft-badge"
        className="absolute top-3 right-4 rounded-md bg-info px-3 py-1.5 text-xs font-bold tracking-widest text-white"
      >
        {t(I18nKey.FACTORY_METRICS$DRAFT_BADGE)}
      </span>
      <header className="flex flex-col gap-1">
        <h1 className="text-lg font-semibold text-content">
          {t(I18nKey.FACTORY_METRICS$PREVIEW_TITLE)}
        </h1>
        <p className="text-sm text-muted">
          {t(I18nKey.FACTORY_METRICS$PREVIEW_DESCRIPTION)}
        </p>
      </header>
      <MetricCardGrid cards={SAMPLE_METRIC_CARDS} reads={SAMPLE_METRIC_READS} />
      {problems.length > 0 && (
        <section
          data-testid="metric-card-preflight"
          className="flex flex-col gap-2 rounded-xl border border-border bg-base-secondary p-4"
        >
          <h2 className="text-sm font-medium text-content">
            {t(I18nKey.FACTORY_METRICS$PREFLIGHT_PROBLEMS)}
          </h2>
          <pre className="overflow-auto text-xs text-muted">
            {JSON.stringify(problems, null, 2)}
          </pre>
        </section>
      )}
    </div>
  );
}
