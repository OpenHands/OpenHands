import { useTranslation } from "react-i18next";
import { TriangleAlert } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricCardDescriptor,
  MetricCardRead,
  MetricCardSize,
} from "#/types/factory-metrics";
import { MetricCardFrame } from "./metric-card-frame";
import { MetricSeriesBody } from "./metric-series-body";
import { MetricStatBody } from "./metric-stat-body";
import { MetricTableBody } from "./metric-table-body";

const DEFAULT_SIZE: Record<MetricCardDescriptor["type"], MetricCardSize> = {
  stat: "small",
  time_series: "large",
  table: "tall",
  event_table: "tall",
};

export function metricCardSize(card: MetricCardDescriptor): MetricCardSize {
  if (card.type === "time_series" && card.display?.chart === "sparkline") {
    return "small";
  }
  return card.dashboard_hint?.size ?? DEFAULT_SIZE[card.type];
}

function MetricCardError({ message }: { message: string }) {
  const { t } = useTranslation();
  return (
    <div role="alert" className="mt-auto flex flex-col gap-1">
      <span className="flex items-center gap-1.5 text-sm font-medium text-danger">
        <TriangleAlert aria-hidden size={14} />
        {t(I18nKey.FACTORY_METRICS$LOAD_ERROR)}
      </span>
      <span className="line-clamp-2 text-xs text-text-dim" title={message}>
        {message}
      </span>
    </div>
  );
}

function MetricCardBody({
  card,
  read,
}: {
  card: MetricCardDescriptor;
  read: MetricCardRead;
}) {
  if ("error" in read) return <MetricCardError message={read.error.message} />;
  const { result } = read;
  if (result.type === "time_series") {
    return <MetricSeriesBody card={card} read={result} />;
  }
  if (result.type === "table") return <MetricTableBody read={result} />;
  return <MetricStatBody card={card} read={result} />;
}

export function MetricCard({
  card,
  read,
}: {
  card: MetricCardDescriptor;
  read: MetricCardRead;
}) {
  return (
    <MetricCardFrame
      cardId={card.id}
      title={card.title}
      size={metricCardSize(card)}
      link={card.link}
    >
      <MetricCardBody card={card} read={read} />
    </MetricCardFrame>
  );
}

/** Cards in spec order hints until OHE-4444 supplies a saved layout. */
export function MetricCardGrid({
  cards,
  reads,
}: {
  cards: MetricCardDescriptor[];
  reads: MetricCardRead[];
}) {
  const byId = new Map(reads.map((read) => [read.card_id, read]));
  const ordered = [...cards].sort(
    (a, b) =>
      (a.dashboard_hint?.order ?? Number.MAX_SAFE_INTEGER) -
      (b.dashboard_hint?.order ?? Number.MAX_SAFE_INTEGER),
  );
  return (
    <div className="metric-card-grid" data-testid="metric-card-grid">
      {ordered.map((card) => {
        const read = byId.get(card.id);
        return read ? (
          <MetricCard key={card.id} card={card} read={read} />
        ) : null;
      })}
    </div>
  );
}
