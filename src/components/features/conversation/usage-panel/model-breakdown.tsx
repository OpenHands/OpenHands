import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { UsageBreakdownEntry } from "#/api/conversation-service/agent-server-conversation-service.types";
import { formatUsageCost } from "#/utils/conversation-metrics";
import { MetricRow } from "../metrics-modal/metric-row";

interface ModelBreakdownProps {
  entries: UsageBreakdownEntry[];
  /** Formats an entry's cost; US dollars by default. */
  formatCost?: (entry: UsageBreakdownEntry) => string;
}

const formatDollars = ({ accumulatedCost, usage }: UsageBreakdownEntry) =>
  formatUsageCost(
    accumulatedCost,
    usage.prompt_tokens + usage.completion_tokens,
  );

/** Per-model rows under Total Cost, so the total can be attributed. */
export function ModelBreakdown({
  entries,
  formatCost = formatDollars,
}: ModelBreakdownProps) {
  const { t } = useTranslation("openhands");

  if (entries.length === 0) {
    return null;
  }

  return (
    <div
      className="border-t border-divider pt-2"
      data-testid="usage-model-breakdown"
    >
      <span className="text-sm text-muted">
        {t(I18nKey.CONVERSATION$BY_MODEL)}
      </span>
      {entries.map((entry) => (
        <div key={entry.modelName} className="mt-1">
          <MetricRow label={entry.modelName} value={formatCost(entry)} />
          <div className="pl-4 text-sm text-muted">
            {t(I18nKey.CONVERSATION$INPUT)}{" "}
            {entry.usage.prompt_tokens.toLocaleString()} ·{" "}
            {t(I18nKey.CONVERSATION$OUTPUT)}{" "}
            {entry.usage.completion_tokens.toLocaleString()}
          </div>
        </div>
      ))}
    </div>
  );
}
