import { Gauge } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { ConversationTabEmptyState } from "#/components/features/conversation/conversation-tab-empty-state";
import { useLiveConversationMetrics } from "#/hooks/use-live-conversation-metrics";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useConversationProjectId } from "#/hooks/query/use-conversation-project";
import { useProject } from "#/hooks/query/use-projects";
import { projectIdKey } from "#/api/projects-service/projects-service.api";
import { CostSection } from "../metrics-modal/cost-section";
import { UsageSection } from "../metrics-modal/usage-section";
import { CompactContextButton } from "./compact-context-button";
import { ContextMeter } from "./context-meter";
import { ModelBreakdown } from "./model-breakdown";
import { ProjectUsageCard } from "./project-usage-card";
import { ProviderBalanceCard } from "./provider-balance-card";
import { getContextWindowUsagePercentage } from "#/utils/format-token-count";
import { isUnpricedUsage } from "#/utils/conversation-metrics";

/**
 * "Usage" right-panel tab: context-fill meter with a manual "Compact
 * context" action, accumulated token/cost stats, and the provider credit
 * balance (when the agent server reports one). On a project's coordinator,
 * the whole project's spend comes first.
 *
 * Metrics come from {@link useLiveConversationMetrics}: live WebSocket
 * updates plus a 30s REST poll while the tab is mounted.
 */
export function UsagePanel() {
  const { t } = useTranslation("openhands");
  const metrics = useLiveConversationMetrics();
  const { data: conversation } = useActiveConversation();
  // ACP conversations (e.g. Claude Code) draw on the CLI's own subscription
  // plan; the dollar figure is an API-equivalent estimate, not a bill.
  const isAcp = conversation?.agent_kind === "acp";
  const { data: project } = useProject(useConversationProjectId());
  const coordinatorOf =
    project?.coordinator_conversation_id &&
    conversation &&
    projectIdKey(project.coordinator_conversation_id) ===
      projectIdKey(conversation.id)
      ? project.id
      : null;

  const { usage } = metrics;
  const breakdown = metrics.usage_breakdown ?? [];
  const hasMetrics = metrics.cost !== null || usage !== null;

  if (!hasMetrics && !coordinatorOf) {
    return (
      <ConversationTabEmptyState icon={<Gauge />}>
        {t(I18nKey.CONVERSATION$NO_METRICS)}
      </ConversationTabEmptyState>
    );
  }

  return (
    <main
      data-testid="usage-panel"
      className="h-full overflow-y-auto custom-scrollbar-always flex flex-col gap-3 p-3"
    >
      {coordinatorOf && <ProjectUsageCard projectId={coordinatorOf} />}
      {usage !== null && (
        <div className="rounded-md border border-border bg-surface-raised p-3">
          <div className="grid gap-3">
            <ContextMeter
              perTurnToken={usage.per_turn_token}
              contextWindow={usage.context_window}
            />
            <CompactContextButton
              fillPercent={getContextWindowUsagePercentage(
                usage.per_turn_token,
                usage.context_window,
              )}
              perTurnToken={usage.per_turn_token}
            />
          </div>
        </div>
      )}

      {hasMetrics && (
        <div className="rounded-md border border-border bg-surface-raised p-3">
          <div className="grid gap-3">
            <div className="flex justify-between items-center pb-2">
              <span className="text-lg font-semibold">
                {t(
                  coordinatorOf
                    ? I18nKey.PROJECT_USAGE$THIS_CONVERSATION
                    : I18nKey.CONVERSATION$TOKEN_USAGE,
                )}
              </span>
            </div>
            {isAcp && (
              <span className="text-xs text-muted">
                {t(I18nKey.CONVERSATION$PLAN_USAGE_NOTE)}
              </span>
            )}
            {usage !== null && <UsageSection usage={usage} />}
            <CostSection
              cost={metrics.cost}
              maxBudget={metrics.maxBudget}
              usageTokens={
                usage !== null
                  ? usage.prompt_tokens + usage.completion_tokens
                  : null
              }
              hasUnpricedModel={breakdown.some((entry) =>
                isUnpricedUsage(
                  entry.accumulatedCost,
                  entry.usage.prompt_tokens + entry.usage.completion_tokens,
                ),
              )}
              showEstimateNote={!isAcp}
            />
            <ModelBreakdown entries={breakdown} />
          </div>
        </div>
      )}

      <ProviderBalanceCard />
    </main>
  );
}
