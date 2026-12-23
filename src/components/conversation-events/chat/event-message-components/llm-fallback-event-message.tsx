import { CheckCircle2, CircleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import { getLlmFallbackEventView } from "#/utils/llm-fallback-event";
import { statusToneTextClassName } from "#/utils/status-tone-classes";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

interface LlmFallbackEventMessageProps {
  event: OpenHandsEvent;
}

function formatModelAndProvider(
  model: string,
  provider: string | null,
): string {
  return provider ? `${model} (${provider})` : model;
}

function formatFallbackTarget(
  profile: string | null,
  model: string | null,
  provider: string | null,
): string {
  const parts = [profile, model].filter(
    (part, index, all): part is string =>
      Boolean(part) && all.indexOf(part) === index,
  );
  const target = parts.join(" · ");
  if (!target && !provider) return "—";
  return formatModelAndProvider(
    target || provider || "",
    target ? provider : null,
  );
}

/**
 * Renders an SDK `LLMFallbackEvent` as an informational note. It reports the
 * observed provider/model fallback attempt without pretending the agent itself
 * emitted a message or changed its state.
 */
export function LlmFallbackEventMessage({
  event,
}: LlmFallbackEventMessageProps) {
  const { t } = useTranslation("openhands");
  const view = getLlmFallbackEventView(event);
  if (!view) return null;

  const total = view.totalFallbacks || view.attempt || 1;
  const attempt = view.attempt || 1;
  const primary = formatModelAndProvider(
    view.primaryModel,
    view.primaryProvider,
  );
  const primaryError = view.primaryErrorType ?? "—";
  const target = formatFallbackTarget(
    view.fallbackProfile,
    view.fallbackModel,
    view.fallbackProvider,
  );

  let title: string;
  let detail: string;
  if (view.outcome === "succeeded") {
    title = t(I18nKey.LLM_FALLBACK$TITLE_SUCCEEDED);
    detail = t(I18nKey.LLM_FALLBACK$DETAIL_SUCCEEDED, {
      attempt,
      total,
      target,
      primary,
      error: primaryError,
    });
  } else if (view.outcome === "failed") {
    title = t(I18nKey.LLM_FALLBACK$TITLE_FAILED);
    detail = t(I18nKey.LLM_FALLBACK$DETAIL_FAILED, {
      attempt,
      total,
      target,
      error: view.errorType ?? "—",
      primary,
      primaryError,
    });
  } else {
    title = t(I18nKey.LLM_FALLBACK$TITLE_EXHAUSTED);
    detail = t(I18nKey.LLM_FALLBACK$DETAIL_EXHAUSTED, {
      primary,
      error: primaryError,
      total,
    });
  }

  const succeeded = view.outcome === "succeeded";
  const tone =
    view.outcome === "succeeded"
      ? "success"
      : view.outcome === "failed"
        ? "warning"
        : "danger";
  const Icon = succeeded ? CheckCircle2 : CircleAlert;

  return (
    <div
      role="note"
      data-testid="llm-fallback-event"
      data-outcome={view.outcome}
      className="my-1 flex w-full items-start gap-2 rounded-lg border border-border bg-surface-raised px-3 py-2 text-xs text-muted"
    >
      <Icon
        className={cn("mt-0.5 size-4 shrink-0", statusToneTextClassName[tone])}
        aria-hidden
      />
      <span className="flex min-w-0 flex-col gap-0.5">
        <span className="text-sm font-medium text-contrast">{title}</span>
        <span className="leading-5">{detail}</span>
        {view.pinnedForSession ? (
          <span
            data-testid="llm-fallback-pinned"
            className={cn("font-medium", statusToneTextClassName.success)}
          >
            {t(I18nKey.LLM_FALLBACK$PINNED_FOR_SESSION)}
          </span>
        ) : null}
      </span>
    </div>
  );
}
