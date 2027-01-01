import { AlertTriangle } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { KeyStatusIcon } from "#/components/features/settings/key-status-icon";
import { BrokenConnectionBadge } from "#/components/features/settings/llm-profiles/broken-connection-badge";
import type { LlmProfileSource } from "#/utils/llm-profile-source";

/**
 * Visible "the profile this conversation runs is gone" state. Rendered instead
 * of silently naming another profile whose model happens to match.
 */
export function MissingSourceBadge({
  compact = false,
  testId = "llm-profile-missing-source",
}: {
  compact?: boolean;
  testId?: string;
}) {
  const { t } = useTranslation("openhands");
  const explanation = t(I18nKey.LLM$PROFILE_SOURCE_MISSING_TOOLTIP);

  if (compact) {
    return (
      <span
        className="inline-flex shrink-0 items-center text-warning"
        title={explanation}
        aria-label={explanation}
        data-testid={testId}
      >
        <AlertTriangle className="h-3.5 w-3.5" aria-hidden />
      </span>
    );
  }

  return (
    <span
      className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full bg-warning px-2 py-0.5 text-xs font-medium text-on-warning dark:text-black"
      title={explanation}
      data-testid={testId}
    >
      <AlertTriangle className="h-3 w-3" aria-hidden />
      {t(I18nKey.LLM$PROFILE_SOURCE_MISSING)}
    </span>
  );
}

/**
 * Human label for a profile's provider/source: the hosted provider name derived
 * from the profile configuration, or a "local endpoint" marker, plus the
 * connection's display name when the model alone cannot tell two listed
 * profiles apart. Returns `null` when the profile identifies no source, so rows
 * without identifying data render unchanged.
 */
export function formatProfileSourceLabel(
  source: LlmProfileSource | undefined,
  translate: (key: I18nKey) => string,
): string | null {
  if (!source || source.missing) return null;

  const parts: string[] = [];
  if (source.kind === "local") {
    parts.push(translate(I18nKey.LLM$PROFILE_SOURCE_LOCAL));
  } else if (source.providerLabel) {
    parts.push(source.providerLabel);
  }
  if (source.showConnectionName && source.connectionName) {
    parts.push(source.connectionName);
  }
  return parts.length > 0 ? parts.join(" · ") : null;
}

/**
 * Provider/source line for one composer LLM-profile choice: the provider (or
 * local-endpoint marker), the disambiguating connection name, and the existing
 * broken-connection / missing-key indicators. Never renders credential values —
 * only the same set/unset indicator Settings shows.
 */
export function LlmProfileSourceMeta({
  source,
}: {
  source: LlmProfileSource | undefined;
}) {
  const { t } = useTranslation("openhands");
  if (!source) return null;

  const label = formatProfileSourceLabel(source, t);
  const showMissingKey = source.apiKeyMissing;
  if (!label && !source.connectionBroken && !showMissingKey) return null;

  return (
    <span className="flex min-w-0 flex-wrap items-center gap-1.5 text-xs leading-4 text-muted">
      {label && (
        <span
          className="min-w-0 truncate"
          title={label}
          data-testid={`llm-profile-source-${source.profileName}`}
        >
          {label}
        </span>
      )}
      {source.connectionBroken && <BrokenConnectionBadge />}
      {showMissingKey && (
        <span
          className="flex shrink-0 items-center"
          title={t(I18nKey.API$NO_KEY_AVAILABLE)}
          aria-label={t(I18nKey.API$NO_KEY_AVAILABLE)}
          data-testid={`llm-profile-missing-key-${source.profileName}`}
        >
          <KeyStatusIcon isSet={false} testId="llm-profile-key-status" />
        </span>
      )}
    </span>
  );
}
