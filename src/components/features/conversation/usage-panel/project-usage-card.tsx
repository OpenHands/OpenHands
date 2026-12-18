import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { NavigationLink } from "#/components/shared/navigation-link";
import {
  projectIdKey,
  type ProjectConversationUsage,
  type ProjectSpend,
} from "#/api/projects-service/projects-service.api";
import {
  isUnsupportedProjectUsage,
  useProjectConversations,
  useProjectUsage,
} from "#/hooks/query/use-projects";
import type { UsageBreakdownEntry } from "#/api/conversation-service/agent-server-conversation-service.types";
import { formatUsageCost } from "#/utils/conversation-metrics";
import { ModelBreakdown } from "./model-breakdown";

const tokensOf = (spend: ProjectSpend | null) => ({
  input: spend?.accumulated_token_usage?.prompt_tokens ?? 0,
  output: spend?.accumulated_token_usage?.completion_tokens ?? 0,
});

/** Dollars as on every Usage card; another currency by its code. */
const withCurrency = (dollars: string, currency: string) =>
  currency === "USD" || !dollars.includes("$")
    ? dollars
    : `${dollars.replace("$", "")} ${currency}`;

const spentAnything = (spend: ProjectSpend) =>
  Object.values(spend.cost_by_currency).some((amount) => amount > 0);

/** Each currency's amount on its own, never added up: "2.0000 EUR + $1.0000". */
const costText = (spend: ProjectSpend | null) => {
  const { input, output } = tokensOf(spend);
  const amounts = Object.entries(spend?.cost_by_currency ?? {});
  if (amounts.length === 0) return formatUsageCost(0, input + output);
  return amounts
    .map(([currency, amount]) =>
      withCurrency(formatUsageCost(amount, input + output), currency),
    )
    .join(" + ");
};

const breakdownEntry = (model: ProjectSpend): UsageBreakdownEntry => ({
  modelName: model.model_name ?? "",
  accumulatedCost: model.cost ?? 0,
  usage: {
    prompt_tokens: model.accumulated_token_usage?.prompt_tokens ?? 0,
    completion_tokens: model.accumulated_token_usage?.completion_tokens ?? 0,
    cache_read_tokens: model.accumulated_token_usage?.cache_read_tokens ?? 0,
    cache_write_tokens: model.accumulated_token_usage?.cache_write_tokens ?? 0,
  },
});

function ConversationUsageRow({
  row,
  resolved,
}: {
  row: ProjectConversationUsage;
  resolved: boolean;
}) {
  const { t } = useTranslation("openhands");
  const id = projectIdKey(row.conversation_id);
  const { input, output } = tokensOf(row.usage);
  const title = row.coordinator
    ? t(I18nKey.PROJECTS$COORDINATOR)
    : row.title || id;
  return (
    <li>
      <NavigationLink
        to={`/conversations/${id}`}
        data-testid="project-usage-conversation"
        className="-mx-2 flex flex-col gap-0.5 rounded-md px-2 py-1.5 hover:bg-contrast/5"
      >
        <span className="flex items-baseline gap-2">
          <span className="min-w-0 flex-1 truncate text-sm text-foreground">
            {title}
          </span>
          <span className="shrink-0 text-sm tabular-nums">
            {row.usage ? costText(row.usage) : "—"}
          </span>
        </span>
        <span className="text-xs text-muted">
          {row.usage
            ? `${t(I18nKey.CONVERSATION$INPUT)} ${input.toLocaleString()} · ${t(I18nKey.CONVERSATION$OUTPUT)} ${output.toLocaleString()}`
            : t(I18nKey.PROJECT_USAGE$UNREADABLE)}
          {resolved ? ` · ${t(I18nKey.PROJECT_USAGE$RESOLVED)}` : null}
        </span>
      </NavigationLink>
    </li>
  );
}

/**
 * The project's spend on its coordinator's Usage tab: the total over every
 * member conversation, resolved and archived ones included, then a row per
 * conversation, each linking to it.
 */
export function ProjectUsageCard({ projectId }: { projectId: string }) {
  const { t } = useTranslation("openhands");
  const { data: usage, error } = useProjectUsage(projectId);
  const { data: board } = useProjectConversations(projectId);

  // A server older than the route: the tab stays the coordinator's own.
  if (isUnsupportedProjectUsage(error)) return null;
  if (error) {
    return (
      <p className="text-sm text-danger" data-testid="project-usage-error">
        {t(I18nKey.PROJECT_USAGE$LOAD_FAILED)}
      </p>
    );
  }
  if (!usage) return null;

  const resolved = new Set(
    (board?.conversations ?? [])
      .filter((conversation) => conversation.attention === "resolved")
      .map((conversation) => projectIdKey(conversation.conversation_id)),
  );
  const { input, output } = tokensOf(usage.total);
  const readable = usage.conversations.filter((row) => row.usage !== null);
  const unpriced = !usage.total.priced;
  // The measured total, zero included, only when every member was read and
  // priced. Otherwise a lower bound, or unknown when that bound is nothing.
  let headline = costText(usage.total);
  if (readable.length === 0) headline = "—";
  else if (!usage.complete || unpriced) {
    headline = spentAnything(usage.total)
      ? t(I18nKey.PROJECT_USAGE$AT_LEAST, { cost: headline })
      : "—";
  }
  const modelSpend = new Map(
    usage.models.map((model) => [model.model_name ?? "", model]),
  );
  const formatModelCost = (entry: UsageBreakdownEntry) =>
    costText(modelSpend.get(entry.modelName) ?? null);

  return (
    <section
      data-testid="project-usage"
      className="rounded-md border border-border bg-surface-raised p-3"
    >
      <div className="grid gap-3">
        <div className="flex items-baseline justify-between gap-2">
          <span className="text-lg font-semibold">
            {t(I18nKey.PROJECT_USAGE$TITLE)}
          </span>
          <span
            className="text-lg font-semibold tabular-nums"
            data-testid="project-usage-total"
          >
            {headline}
          </span>
        </div>
        <span className="-mt-2 text-xs text-muted">
          {t(I18nKey.CONVERSATION$INPUT)} {input.toLocaleString()} ·{" "}
          {t(I18nKey.CONVERSATION$OUTPUT)} {output.toLocaleString()}
        </span>
        <div className="border-t border-divider pt-2">
          <span className="text-sm text-muted">
            {t(I18nKey.PROJECT_USAGE$BY_CONVERSATION)}
          </span>
          <ul className="mt-1">
            {usage.conversations.map((row) => (
              <ConversationUsageRow
                key={row.conversation_id}
                row={row}
                resolved={resolved.has(projectIdKey(row.conversation_id))}
              />
            ))}
          </ul>
        </div>
        <ModelBreakdown
          entries={usage.models.map(breakdownEntry)}
          formatCost={formatModelCost}
        />
        {!usage.complete && (
          <span
            className="text-xs text-muted"
            data-testid="project-usage-incomplete"
          >
            {t(I18nKey.PROJECT_USAGE$INCOMPLETE)}
          </span>
        )}
        {unpriced && (
          <span
            className="text-xs text-muted"
            data-testid="project-usage-unpriced"
          >
            {t(I18nKey.CONVERSATION$NO_COST_DATA)}
          </span>
        )}
        <span className="text-xs text-muted">
          {t(I18nKey.CONVERSATION$COST_ESTIMATE_NOTE)}
        </span>
        {usage.complete && (
          <span className="text-xs text-muted">
            {t(I18nKey.PROJECT_USAGE$NOTE)}
          </span>
        )}
      </div>
    </section>
  );
}
