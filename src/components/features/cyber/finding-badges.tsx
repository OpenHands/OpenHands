import { useTranslation } from "react-i18next";
import {
  Clock,
  ExternalLink,
  GitPullRequest,
  LoaderCircle,
} from "lucide-react";
import type {
  CyberConfidence,
  CyberFinding,
  CyberSeverity,
} from "#/api/cloud/cyber-service.api";
import { I18nKey } from "#/i18n/declaration";
import { statusToneBadgeClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

const PILL =
  "inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs";

export const SEVERITY_LABEL_KEYS: Record<CyberSeverity, I18nKey> = {
  critical: I18nKey.CYBER$SEVERITY_CRITICAL,
  high: I18nKey.CYBER$SEVERITY_HIGH,
  medium: I18nKey.CYBER$SEVERITY_MEDIUM,
  low: I18nKey.CYBER$SEVERITY_LOW,
  info: I18nKey.CYBER$SEVERITY_INFO,
};

// Five levels on the four tones the app has. The word is always shown:
// color never carries the level alone.
const SEVERITY_CLASS: Record<CyberSeverity, string> = {
  critical: "bg-danger text-danger-foreground font-medium",
  high: statusToneBadgeClassName.danger,
  medium: statusToneBadgeClassName.warning,
  low: statusToneBadgeClassName.info,
  info: "bg-tertiary text-muted",
};

const CONFIDENCE_LABEL_KEYS: Record<CyberConfidence, I18nKey> = {
  confirmed: I18nKey.CYBER$CONFIDENCE_CONFIRMED,
  likely: I18nKey.CYBER$CONFIDENCE_LIKELY,
  needs_review: I18nKey.CYBER$CONFIDENCE_NEEDS_REVIEW,
};

export function SeverityBadge({ severity }: { severity: CyberSeverity }) {
  const { t } = useTranslation("openhands");
  return (
    <span
      data-testid="cyber-finding-severity"
      className={cn(PILL, "w-18 justify-center", SEVERITY_CLASS[severity])}
    >
      {t(SEVERITY_LABEL_KEYS[severity])}
    </span>
  );
}

/** How sure the finding is. Neutral on purpose: it is not a second severity. */
export function ConfidenceBadge({
  confidence,
}: {
  confidence: CyberConfidence;
}) {
  const { t } = useTranslation("openhands");
  return (
    <span className={cn(PILL, "bg-tertiary text-muted whitespace-nowrap")}>
      {t(CONFIDENCE_LABEL_KEYS[confidence])}
    </span>
  );
}

/** Where the fix of a finding stands: waiting, an agent working, or a pull request. */
export function FixStatusBadge({
  fix,
  isQueued,
}: {
  fix: CyberFinding["fix"];
  isQueued: boolean;
}) {
  const { t } = useTranslation("openhands");

  if (fix?.status === "pull_request" && fix.pull_request_number)
    return (
      <span
        data-testid="cyber-fix-status"
        className={cn(
          PILL,
          "whitespace-nowrap",
          statusToneBadgeClassName.success,
        )}
      >
        <GitPullRequest className="size-3" aria-hidden />
        {t(I18nKey.CYBER$FIX_STATUS_PR, { number: fix.pull_request_number })}
        <ExternalLink className="size-3" aria-hidden />
      </span>
    );
  if (fix)
    return (
      <span
        data-testid="cyber-fix-status"
        className={cn(PILL, "whitespace-nowrap", statusToneBadgeClassName.info)}
      >
        <LoaderCircle
          className="size-3 animate-spin motion-reduce:animate-none"
          aria-hidden
        />
        {t(I18nKey.CYBER$FIX_STATUS_WORKING)}
      </span>
    );
  if (isQueued)
    return (
      <span
        data-testid="cyber-fix-status"
        className={cn(PILL, "bg-tertiary text-muted whitespace-nowrap")}
      >
        <Clock className="size-3" aria-hidden />
        {t(I18nKey.CYBER$FIX_STATUS_QUEUED)}
      </span>
    );
  return null;
}
